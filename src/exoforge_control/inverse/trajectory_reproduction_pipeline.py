# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Trajectory Reproduction Pipeline.

End-to-end pipeline for reproducing recorded Cartesian trajectories
via inverse kinematics + inverse dynamics + force distribution + control.

Pipeline Stages:
    1. **Inverse Kinematics**: Cartesian positions → Joint positions q
    2. **Trajectory Smoothing**: Spline fitting → q, q̇, q̈
    3. **Inverse Dynamics**: q, q̇, q̈ → Required torques τ, Moment matrix M
    4. **Force Distribution**: τ, M → Actuator forces f
    5. **Actuator Mapping**: f → Control signals u

Key Features:
    - Batch processing for efficiency using IKTarget with trajectory support
    - Controllability analysis (warns on under-controllable task-space)
    - Time-varying moment matrices (configuration-dependent)
    - Diagnostic output (IK errors, torque residuals, feasibility)

Example:
    >>> pipeline = TrajectoryReproductionPipeline(model, data)
    >>> result = pipeline.reproduce_trajectory(
    ...     target_positions=cartesian_trajectory,  # (T, 3)
    ...     target_site="end_effector",
    ...     timestamps=timestamps,
    ... )
    >>> controls = result.control_trajectory.controls  # (T, num_actuators)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

from exoforge_control.core.trajectory.mujoco_joint_trajectory import (
    create_mujoco_joint_trajectory,
)
from exoforge_control.core.trajectory.spline_trajectory import SplineType
from exoforge_control.inverse.analysis import (
    MuJoCoTaskSpaceAnalyzer,
    TaskSpaceAnalysisResult,
)
from exoforge_control.inverse.force_distribution import (
    SymmetryMode,
    TorqueWeights,
)
from exoforge_control.inverse.inverse_dynamics_pipeline import (
    ControlTrajectory,
    DistributorType,
    InverseDynamicsConfig,
    InverseDynamicsPipeline,
)
from exoforge_control.inverse.inverse_kinematics import (
    IKConfig,
    IKResult,
    IKTarget,
    MuJoCoIKSolver,
    MultiIKTarget,
)

logger = logging.getLogger(__name__)


@dataclass
class TrajectoryReproductionConfig:
    """Configuration for trajectory reproduction pipeline.

    This config aggregates settings for IK solving and inverse dynamics/force
    distribution. It reuses existing config dataclasses and enums for consistency.

    Attributes:
        ik_config: IK solver configuration (algorithm, tolerance, iterations, etc.).
            Use IKConfig dataclass directly or its presets (IKConfig.fast(), etc.).
        distributor_type: Type of force distributor (PSEUDO_INVERSE, QP, STATIC_OPT).
        actuator_weights: Weights for actuator force penalization.
            Can be a dict (name -> weight) or an NDArray directly.
            Higher weight = less preferred actuator.
        torque_weights: DOF prioritization for under-actuated systems.
            Can be a dict (name -> weight), a TorqueWeights instance directly,
            or use TorqueWeights factory methods for safe creation:
            TorqueWeights.from_names() - Name-based weight mapping;
            TorqueWeights.from_result() - Build from ID result (safest);
            TorqueWeights.prioritize() - Quick priority setting;
            TorqueWeights.uniform() - Equal weights.
            Higher weight = more important to match that DOF.
        torque_error_weight: Weight λ for torque error in under-actuated case.
            If None, computed automatically.
        typical_torque: Typical torque magnitude for automatic λ computation.
        relative_torque_tolerance: Acceptable relative torque error for auto λ.
        max_isometric_forces: Maximum forces for muscle actuators.
            Required when distributor_type is STATIC_OPTIMIZATION.
        regularization: Numerical regularization for pseudo-inverse solver.
        enable_symmetry: Enforce bilateral actuator symmetry.
        symmetry_pairs: Bilateral actuator pairs as (left_name, right_name) tuples.
        symmetry_mode: How to combine paired forces. Use SymmetryMode constants:
            AVERAGE, MAX, MIN, LEFT, RIGHT.
        warn_undercontrollable: Warn if task-space is under-controllable.
            Only active when analyze_controllability is True.
        analyze_controllability: Perform controllability analysis.

    Example:
        >>> # Basic config with custom IK settings
        >>> config = TrajectoryReproductionConfig(
        ...     ik_config=IKConfig.accurate(),
        ...     distributor_type=DistributorType.QUADRATIC_PROGRAM,
        ... )
        >>>
        >>> # Config for muscle-driven model with symmetry
        >>> config = TrajectoryReproductionConfig(
        ...     distributor_type=DistributorType.STATIC_OPTIMIZATION,
        ...     max_isometric_forces=np.array([100, 100, 150, 150]),
        ...     enable_symmetry=True,
        ...     symmetry_pairs=[("muscle_L", "muscle_R")],
        ...     symmetry_mode=SymmetryMode.AVERAGE,
        ... )
        >>>
        >>> # Using TorqueWeights for DOF prioritization
        >>> # (useful when model has more DOFs than controllable via actuators)
        >>> config = TrajectoryReproductionConfig(
        ...     torque_weights=TorqueWeights.prioritize(
        ...         num_dofs=3,
        ...         priority_indices=[0, 2],  # Prioritize DOFs 0 and 2
        ...     ),
        ... )
    """

    # IK settings (uses IKConfig dataclass)
    ik_config: IKConfig = field(default_factory=IKConfig)

    # Force distribution settings
    distributor_type: DistributorType = DistributorType.PSEUDO_INVERSE
    actuator_weights: dict[str, float] | NDArray[np.floating] | None = None
    torque_weights: dict[str, float] | TorqueWeights | None = None
    torque_error_weight: float | None = None
    typical_torque: float = 10.0
    relative_torque_tolerance: float = 0.01
    max_isometric_forces: NDArray[np.floating] | None = None
    regularization: float = 1e-8

    # For muscle models: clamp negative forces to zero (PSEUDO_INVERSE only)
    # Useful to prevent instability when torques cannot be achieved
    clamp_negative_forces: bool = False

    # For QP/StaticOpt: always use soft torque constraints instead of hard equality
    # Recommended for muscle systems where exact torque matching may be infeasible.
    # Default is True because muscle systems often cannot achieve exact torques due
    # to force constraints (muscles can only pull, not push).
    use_soft_constraints: bool = True

    # Solver settings for QP/StaticOpt distributors
    solver_max_iterations: int = 10000
    solver_tolerance: float = 1e-6
    solver_verbose: bool = False

    # Trajectory smoothing settings
    # Gaussian smoothing on joint positions AFTER IK to reduce spline acceleration spikes.
    # sigma is in number of samples. 0 = no smoothing.
    # Typical values: 3-5 for 100Hz data, 1-2 for 1000Hz data.
    smoothing_sigma: float = 0.0

    # Use quintic splines (C4 continuous) instead of cubic (C2) for smoother acceleration.
    # Quintic requires at least 6 waypoints; falls back to cubic if fewer.
    use_quintic_splines: bool = True

    # Symmetry settings
    enable_symmetry: bool = False
    symmetry_pairs: list[tuple[str, str]] | None = None
    symmetry_mode: str = SymmetryMode.AVERAGE

    # Controllability settings
    warn_undercontrollable: bool = True
    analyze_controllability: bool = True


@dataclass(slots=True)
class TrajectoryReproductionResult:
    """Complete result from trajectory reproduction pipeline.

    Attributes:
        control_trajectory: Resulting ControlTrajectory from ID pipeline.
        ik_result: IK solving results and diagnostics (IKResult).
        timestamps: Time values for the trajectory.
        joint_velocities: Computed joint velocities (num_points, num_dofs).
        joint_accelerations: Computed joint accelerations (num_points, num_dofs).
        controllability: Optional controllability diagnostics.
    """

    control_trajectory: ControlTrajectory
    ik_result: IKResult
    timestamps: NDArray[np.floating]
    joint_velocities: NDArray[np.floating]
    joint_accelerations: NDArray[np.floating]
    controllability: TaskSpaceAnalysisResult | None = None

    @property
    def is_feasible(self) -> bool:
        """Whether the reproduction is feasible (IK + torques)."""
        return self.ik_result.all_converged and self.control_trajectory.all_feasible

    @property
    def max_torque_error(self) -> float:
        """Maximum torque residual across trajectory."""
        errors = self.control_trajectory.torque_error_norm
        return float(np.max(errors)) if errors.size > 0 else 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "control_trajectory": self.control_trajectory.to_dict(),
            "ik_result": {
                "all_converged": self.ik_result.all_converged,
                "mean_position_error": self.ik_result.mean_position_error,
                "max_position_error": self.ik_result.max_position_error_overall,
            },
            "timestamps": self.timestamps.tolist(),
            "is_feasible": self.is_feasible,
            "max_torque_error": self.max_torque_error,
        }


class TrajectoryReproductionPipeline:
    """
    End-to-end pipeline for trajectory reproduction.

    Converts Cartesian trajectories to control signals through:
    1. Inverse kinematics (Cartesian → joint space)
    2. Trajectory smoothing (spline fitting)
    3. Inverse dynamics (motion → torques)
    4. Force distribution (torques → actuator forces)
    5. Actuator mapping (forces → controls)

    Example:
        >>> model = mujoco.MjModel.from_xml_path("model.xml")
        >>> data = mujoco.MjData(model)
        >>>
        >>> # Basic usage with single site
        >>> pipeline = TrajectoryReproductionPipeline(model, data)
        >>> result = pipeline.reproduce_trajectory(
        ...     target_positions=positions,  # (T, 3)
        ...     target_site="end_effector",
        ...     timestamps=timestamps,
        ... )
        >>>
        >>> # Using IKTarget directly for trajectory
        >>> trajectory = IKTarget.from_site_name(
        ...     model, "end_effector", positions, timestamps=timestamps
        ... )
        >>> result = pipeline.reproduce_trajectory_target(trajectory, timestamps)
        >>>
        >>> # With configuration
        >>> config = TrajectoryReproductionConfig(
        ...     ik_config=IKConfig.accurate(),
        ...     distributor_type=DistributorType.QUADRATIC_PROGRAM,
        ...     enable_symmetry=True,
        ...     symmetry_pairs=[("motor_left", "motor_right")],
        ... )
        >>> pipeline = TrajectoryReproductionPipeline(model, data, config=config)
        >>>
        >>> # Multi-target trajectory (e.g., bimanual)
        >>> left_traj = IKTarget.from_site_name(model, "left_hand", left_pos)
        >>> right_traj = IKTarget.from_site_name(model, "right_hand", right_pos)
        >>> result = pipeline.reproduce_multi_target_trajectory(
        ...     [left_traj, right_traj], timestamps
        ... )
        >>>
        >>> # Access results
        >>> controls = result.control_trajectory.controls
        >>> ik_errors = result.ik_result.position_errors
        >>> torque_residuals = result.control_trajectory.residual_torques
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        config: TrajectoryReproductionConfig | None = None,
    ):
        """
        Initialize trajectory reproduction pipeline.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            config: Pipeline configuration.
        """
        self._model = model
        self._data = data
        self._config = config or TrajectoryReproductionConfig()

        # Create inverse dynamics pipeline with all config parameters
        id_config = InverseDynamicsConfig(
            distributor_type=self._config.distributor_type,
            actuator_weights=self._config.actuator_weights,
            torque_weights=self._config.torque_weights,
            torque_error_weight=self._config.torque_error_weight,
            typical_torque=self._config.typical_torque,
            relative_torque_tolerance=self._config.relative_torque_tolerance,
            enable_symmetry=self._config.enable_symmetry,
            symmetry_pairs=self._config.symmetry_pairs,
            symmetry_mode=self._config.symmetry_mode,
            max_isometric_forces=self._config.max_isometric_forces,
            regularization=self._config.regularization,
            clamp_negative_forces=self._config.clamp_negative_forces,
            use_soft_constraints=self._config.use_soft_constraints,
            solver_max_iterations=self._config.solver_max_iterations,
            solver_tolerance=self._config.solver_tolerance,
            solver_verbose=self._config.solver_verbose,
        )
        self._id_pipeline = InverseDynamicsPipeline(model, data, config=id_config)

    def _smooth_positions(
        self, positions: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """Apply Gaussian smoothing to joint positions if configured.

        Args:
            positions: Joint positions (num_points, nq).

        Returns:
            Smoothed positions if smoothing_sigma > 0, else original.
        """
        if self._config.smoothing_sigma <= 0:
            return positions

        from scipy.ndimage import gaussian_filter1d

        # Apply Gaussian filter along time axis for each joint
        smoothed = gaussian_filter1d(
            positions, sigma=self._config.smoothing_sigma, axis=0, mode="nearest"
        )
        logger.debug(
            f"Applied Gaussian smoothing with sigma={self._config.smoothing_sigma}"
        )
        return smoothed

    def _create_trajectory(
        self,
        timestamps: NDArray[np.floating],
        positions: NDArray[np.floating],
    ):
        """Create joint trajectory with configured spline type and optional smoothing.

        Args:
            timestamps: Time values (num_points,).
            positions: Joint positions (num_points, nq). Will be smoothed if configured.

        Returns:
            SplineTrajectory or MuJoCoJointTrajectory.
        """
        # Apply smoothing if configured
        smoothed_positions = self._smooth_positions(positions)

        # Select spline type
        spline_type = (
            SplineType.QUINTIC
            if self._config.use_quintic_splines
            else SplineType.CUBIC
        )

        return create_mujoco_joint_trajectory(
            model=self._model,
            timestamps=timestamps,
            qpos_waypoints=smoothed_positions,
            spline_type=spline_type,
        )

    def reproduce_trajectory(
        self,
        target_positions: NDArray[np.floating],
        target_site: str,
        timestamps: NDArray[np.floating],
        target_orientations: NDArray[np.floating] | None = None,
        target_velocities: NDArray[np.floating] | None = None,
        target_angular_velocities: NDArray[np.floating] | None = None,
        target_accelerations: NDArray[np.floating] | None = None,
        target_angular_accelerations: NDArray[np.floating] | None = None,
        initial_q: NDArray[np.floating] | None = None,
    ) -> TrajectoryReproductionResult:
        """
        Reproduce a Cartesian trajectory via IK + ID.

        This method supports two modes for computing joint velocities and accelerations:

        **Mode 1: Spline fitting (default)**
            When no Cartesian derivatives are provided, joint positions are computed
            via position-level IK, then velocities and accelerations are computed
            via quintic spline fitting using create_mujoco_joint_trajectory.

        **Mode 2: Differential IK**
            When target_velocities and/or target_accelerations are provided,
            joint derivatives are computed directly using differential IK:
            - Velocity-level: q̇ = J⁺ẋ
            - Acceleration-level: q̈ = J⁺(ẍ - J̇q̇)

        Warning:
            Differential IK (Mode 2) is sensitive to noise in the input data.
            The pseudoinverse amplifies measurement noise, especially near
            singularities. Ensure Cartesian derivatives are properly filtered
            or smoothed before providing them. If your data is noisy, prefer
            Mode 1 (spline fitting) which provides natural smoothing.

        Note:
            If only target_velocities is provided without target_accelerations,
            accelerations will be computed via spline fitting on the velocity-IK
            results, with a warning about potential inconsistency.

        Args:
            target_positions: Target Cartesian positions (num_points, 3).
            target_site: Name of MuJoCo site to control.
            timestamps: Time values (num_points,).
            target_orientations: Optional target orientations (num_points, 4) quaternions.
            target_velocities: Optional Cartesian linear velocities (num_points, 3).
                If provided, uses velocity-level IK: q̇ = J⁺ẋ.
            target_angular_velocities: Optional angular velocities (num_points, 3).
                Only used if target_velocities is also provided.
            target_accelerations: Optional Cartesian linear accelerations (num_points, 3).
                If provided, uses acceleration-level IK: q̈ = J⁺(ẍ - J̇q̇).
            target_angular_accelerations: Optional angular accelerations (num_points, 3).
                Only used if target_accelerations is also provided.
            initial_q: Initial joint configuration for IK warm-start.

        Returns:
            TrajectoryReproductionResult with controls and diagnostics.
        """
        num_points = len(timestamps)
        if target_positions.shape[0] != num_points:
            raise ValueError(
                f"target_positions has {target_positions.shape[0]} points, "
                f"but timestamps has {num_points}"
            )

        # Step 1: Solve IK for trajectory (includes differential IK if vel/acc provided)
        logger.info(f"Solving IK for {num_points} waypoints...")
        ik_result = self._solve_ik_trajectory(
            target_positions=target_positions,
            target_site=target_site,
            target_orientations=target_orientations,
            initial_q=initial_q,
            num_points=num_points,
            target_velocities=target_velocities,
            target_angular_velocities=target_angular_velocities,
            target_accelerations=target_accelerations,
            target_angular_accelerations=target_angular_accelerations,
        )

        if not ik_result.all_converged:
            n_failed = np.sum(~ik_result.converged)
            warnings.warn(
                f"IK failed to converge for {n_failed}/{num_points} timesteps. "
                f"Max position error: {ik_result.max_position_error_overall:.4f}",
                RuntimeWarning,
            )

        # Step 2: Compute joint velocities and accelerations
        velocities, accelerations = self._compute_joint_derivatives(
            ik_result=ik_result,
            timestamps=timestamps,
        )

        # Step 3: Controllability analysis (optional)
        controllability = None
        if self._config.analyze_controllability:
            controllability = self._analyze_controllability(
                target_site, ik_result.joint_positions[0]
            )

        if self._config.warn_undercontrollable and controllability is not None:
            if not controllability.is_fully_controllable:
                warnings.warn(
                    f"Task-space may be under-controllable: "
                    f"{controllability.task_rank}/{controllability.task_dim} "
                    f"DOFs controllable. Condition number: {controllability.condition_number:.2e}",
                    RuntimeWarning,
                )

        # Step 4: Inverse dynamics pipeline (ID + force distribution + mapping)
        logger.info("Running inverse dynamics pipeline...")
        control_trajectory = self._id_pipeline.compute_controls_for_trajectory(
            positions=ik_result.joint_positions,
            timestamps=timestamps,
            velocities=velocities,
            accelerations=accelerations,
        )

        return TrajectoryReproductionResult(
            control_trajectory=control_trajectory,
            ik_result=ik_result,
            timestamps=timestamps.copy(),
            joint_velocities=velocities,
            joint_accelerations=accelerations,
            controllability=controllability,
        )

    def reproduce_trajectory_target(
        self,
        target: IKTarget,
        timestamps: NDArray[np.floating],
        initial_q: NDArray[np.floating] | None = None,
    ) -> TrajectoryReproductionResult:
        """
        Reproduce a trajectory using an IKTarget directly.

        This method provides the most efficient interface when you already have
        trajectory data in IKTarget format.

        Args:
            target: IKTarget with positions (T, 3) and optionally
                orientations (T, 4) for a single site/body/geom.
            timestamps: Time values (num_points,).
            initial_q: Initial joint configuration for IK warm-start.

        Returns:
            TrajectoryReproductionResult with controls and diagnostics.

        Example:
            >>> trajectory = IKTarget.from_site_name(
            ...     model, "end_effector", positions, orientations
            ... )
            >>> result = pipeline.reproduce_trajectory_target(trajectory, timestamps)
        """
        num_points = len(timestamps)
        if target.num_timesteps != num_points:
            raise ValueError(
                f"target has {target.num_timesteps} points, "
                f"but timestamps has {num_points}"
            )

        # Use single-target method via multi-target implementation
        # This leverages the efficient indexing of IKTarget
        return self.reproduce_multi_target_trajectory(
            targets=[target],
            timestamps=timestamps,
            initial_q=initial_q,
        )

    def reproduce_multi_target_trajectory(
        self,
        targets: list[IKTarget],
        timestamps: NDArray[np.floating],
        initial_q: NDArray[np.floating] | None = None,
    ) -> TrajectoryReproductionResult:
        """
        Reproduce trajectory with multiple Cartesian targets.

        Uses IKTarget for efficient vectorized storage and processing.

        Args:
            targets: List of IKTarget specifications, each containing
                positions (T, 3) and optionally orientations (T, 4) for a site.
            timestamps: Time values (num_points,).
            initial_q: Initial joint configuration for IK warm-start.

        Returns:
            TrajectoryReproductionResult with controls and diagnostics.

        Example:
            >>> left_traj = IKTarget.from_site_name(
            ...     model, "left_hand", left_positions, left_orientations
            ... )
            >>> right_traj = IKTarget.from_site_name(
            ...     model, "right_hand", right_positions, right_orientations
            ... )
            >>> result = pipeline.reproduce_multi_target_trajectory(
            ...     [left_traj, right_traj], timestamps
            ... )
        """
        num_points = len(timestamps)

        # Validate targets
        for target in targets:
            if target.num_timesteps != num_points:
                raise ValueError(
                    f"Target '{target.name}' has "
                    f"{target.num_timesteps} points, "
                    f"but timestamps has {num_points}"
                )

        # Step 1: Solve IK for multi-target trajectory
        logger.info(
            f"Solving multi-target IK for {num_points} waypoints, "
            f"{len(targets)} targets..."
        )
        ik_result = self._solve_multi_target_ik_trajectory(
            targets=targets,
            initial_q=initial_q,
            num_points=num_points,
        )

        if not ik_result.all_converged:
            n_failed = np.sum(~ik_result.converged)
            warnings.warn(
                f"IK failed to converge for {n_failed}/{num_points} timesteps. "
                f"Max position error: {ik_result.max_position_error_overall:.4f}",
                RuntimeWarning,
            )

        # Step 2: Compute derivatives with proper quaternion handling
        # Apply smoothing and use configured spline type
        joint_traj = self._create_trajectory(
            timestamps=timestamps,
            positions=ik_result.joint_positions,
        )
        traj_seq = joint_traj.evaluate_batch(timestamps)

        velocities = traj_seq.velocities
        accelerations = traj_seq.accelerations

        # Step 3: Inverse dynamics pipeline
        control_trajectory = self._id_pipeline.compute_controls_for_trajectory(
            positions=ik_result.joint_positions,
            timestamps=timestamps,
            velocities=velocities,
            accelerations=accelerations,
        )

        return TrajectoryReproductionResult(
            control_trajectory=control_trajectory,
            ik_result=ik_result,
            timestamps=timestamps.copy(),
            joint_velocities=velocities,
            joint_accelerations=accelerations,
            controllability=None,
        )

    def _compute_joint_derivatives(
        self, ik_result: IKResult, timestamps: NDArray[np.floating]
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Compute joint velocities and accelerations.

        This method implements the logic for computing joint derivatives.
        Priority order:
        1. Use joint velocities/accelerations from IKResult if available
           (computed via differential IK in solve())
        2. Fall back to spline fitting if not available

        Args:
            ik_result: Result from IK solving (may include velocities/accelerations).
            timestamps: Time values.
            target_site: Name of target site (unused if ik_result has derivatives).
            target_velocities: Optional Cartesian velocities (for warning messages).
            target_angular_velocities: Optional angular velocities (unused).
            target_accelerations: Optional Cartesian accelerations (for warning messages).
            target_angular_accelerations: Optional angular accelerations (unused).

        Returns:
            Tuple of (velocities, accelerations) in qvel-space.
        """
        # Check if differential IK already computed the derivatives
        has_ik_velocities = ik_result.has_velocities
        has_ik_accelerations = ik_result.has_accelerations

        if has_ik_velocities and has_ik_accelerations:
            # Full differential IK was used - use results directly
            logger.info("Using joint velocities/accelerations from differential IK.")
            assert ik_result.joint_velocities is not None
            assert ik_result.joint_accelerations is not None
            return ik_result.joint_velocities, ik_result.joint_accelerations

        if has_ik_velocities and not has_ik_accelerations:
            # Velocity IK was used but not acceleration IK
            # Compute accelerations via spline fitting on velocity-IK results
            logger.info(
                "Using velocities from differential IK, "
                "computing accelerations via spline fitting..."
            )
            warnings.warn(
                "Using velocity-level differential IK for joint velocities but "
                "falling back to spline fitting for accelerations. This may cause "
                "inconsistencies between velocity and acceleration. Consider either "
                "providing both target_velocities and target_accelerations for full "
                "differential IK, or omitting both for consistent spline fitting.",
                RuntimeWarning,
            )
            joint_traj = self._create_trajectory(
                timestamps=timestamps,
                positions=ik_result.joint_positions,
            )
            traj_seq = joint_traj.evaluate_batch(timestamps)
            assert ik_result.joint_velocities is not None
            return ik_result.joint_velocities, traj_seq.accelerations

        if not has_ik_velocities and has_ik_accelerations:
            # Only acceleration IK was used (unusual case)
            # Compute velocities via spline fitting
            logger.info(
                "Using accelerations from differential IK, "
                "computing velocities via spline fitting..."
            )
            joint_traj = self._create_trajectory(
                timestamps=timestamps,
                positions=ik_result.joint_positions,
            )
            traj_seq = joint_traj.evaluate_batch(timestamps)
            assert ik_result.joint_accelerations is not None
            return traj_seq.velocities, ik_result.joint_accelerations

        # Default: no differential IK was used, compute everything via spline fitting
        # MuJoCoJointTrajectory uses rotation vectors + splines for quaternion DOFs
        # giving smooth angular velocity and acceleration (unlike SLERP which gives α=0)
        logger.info(
            "Computing trajectory derivatives via create_mujoco_joint_trajectory..."
        )

        joint_traj = self._create_trajectory(
            timestamps=timestamps,
            positions=ik_result.joint_positions,
        )
        traj_seq = joint_traj.evaluate_batch(timestamps)
        return traj_seq.velocities, traj_seq.accelerations

    def _solve_ik_trajectory(
        self,
        target_positions: NDArray[np.floating],
        target_site: str,
        target_orientations: NDArray[np.floating] | None,
        initial_q: NDArray[np.floating] | None,
        num_points: int,
        target_velocities: NDArray[np.floating] | None = None,
        target_angular_velocities: NDArray[np.floating] | None = None,
        target_accelerations: NDArray[np.floating] | None = None,
        target_angular_accelerations: NDArray[np.floating] | None = None,
    ) -> IKResult:
        """Solve IK for each trajectory point with warm-starting.

        Uses IKTarget trajectory mode (num_timesteps > 1) for efficient
        processing with automatic warm-starting.

        If velocity/acceleration data is provided, differential IK is used
        to compute joint velocities/accelerations in the same loop.
        """
        # Create trajectory target with efficient vectorized storage
        trajectory_target = IKTarget.from_site_name(
            model=self._model,
            site_name=target_site,
            position=target_positions,
            orientation=target_orientations,
        )

        # Add velocity/acceleration data for differential IK if provided
        if target_velocities is not None or target_angular_velocities is not None:
            trajectory_target = trajectory_target.with_velocities(
                linear=target_velocities,
                angular=target_angular_velocities,
            )
        if target_accelerations is not None or target_angular_accelerations is not None:
            trajectory_target = trajectory_target.with_accelerations(
                linear=target_accelerations,
                angular=target_angular_accelerations,
            )

        # Create IK solver with configured IKConfig
        ik_solver = MuJoCoIKSolver(
            self._model,
            self._data,
            config=self._config.ik_config,
        )

        # Use efficient trajectory solving with built-in warm-starting
        # If target has velocity/acceleration data, solver computes them in same loop
        return ik_solver.solve(
            targets=trajectory_target,
            initial_qpos=initial_q,
            warm_start=True,
        )

    def _solve_multi_target_ik_trajectory(
        self,
        targets: list[IKTarget],
        initial_q: NDArray[np.floating] | None,
        num_points: int,
    ) -> IKResult:
        """Solve IK for multiple targets at each trajectory point.

        Uses IKTarget indexing to efficiently extract single-timestep
        targets for building MultiIKTarget at each timestep.
        """
        # Create IK solver with configured IKConfig
        ik_solver = MuJoCoIKSolver(
            self._model,
            self._data,
            config=self._config.ik_config,
        )

        # Allocate result arrays
        joint_positions = np.zeros((num_points, self._model.nq))
        converged = np.zeros(num_points, dtype=bool)
        position_errors = np.zeros((num_points, len(targets)))
        orientation_errors = np.zeros((num_points, len(targets)))
        iterations = np.zeros(num_points, dtype=np.int32)

        # Initialize
        if initial_q is not None:
            current_q = initial_q.copy()
        else:
            current_q = self._data.qpos.copy()

        for i in range(num_points):
            self._data.qpos[:] = current_q
            mujoco.mj_fwdPosition(self._model, self._data)

            # Build IK targets for this timestep using trajectory indexing
            # IKTarget[i] returns an IKTarget for timestep i
            ik_targets: list[IKTarget] = [traj[i] for traj in targets]

            # Solve multi-target IK
            if len(ik_targets) == 1:
                result = ik_solver.solve(ik_targets[0])
            else:
                multi_target = MultiIKTarget(targets=ik_targets)
                result = ik_solver.solve(multi_target)

            joint_positions[i] = result.joint_positions
            converged[i] = result.converged
            position_errors[i] = result.position_errors.flatten()
            orientation_errors[i] = result.orientation_errors.flatten()
            iterations[i] = result.iterations

            current_q = result.joint_positions

        return IKResult(
            joint_positions=joint_positions,
            position_errors=position_errors,
            orientation_errors=orientation_errors,
            converged=converged,
            iterations=iterations,
            joint_names=ik_solver.joint_names,
            target_names=[t.name for t in targets],
        )

    def _analyze_controllability(
        self,
        target_site: str,
        q: NDArray[np.floating],
    ) -> TaskSpaceAnalysisResult | None:
        """Analyze task-space controllability at given configuration."""
        try:
            # Set configuration
            self._data.qpos[:] = q
            mujoco.mj_fwdPosition(self._model, self._data)

            # Get moment matrix by computing ID at this configuration
            # Use zero velocity/acceleration to just get the moment matrix
            id_result = self._id_pipeline._id_solver.compute_required_joint_torques(
                q=q,
                qvel=np.zeros(self._model.nv),
                qacc=np.zeros(self._model.nv),
            )
            moment_matrix = id_result.actuator_moment_matrix

            # Create analyzer for the target site (position-only task space)
            analyzer = MuJoCoTaskSpaceAnalyzer(
                self._model,
                self._data,
                site_name=target_site,
                task_dims=[True, True, True, False, False, False],  # Position only
            )

            # Analyze and return result directly
            return analyzer.analyze_at_config(q=q, moment_matrix=moment_matrix)
        except Exception as e:
            logger.warning(f"Controllability analysis failed: {e}")
            return None

    @property
    def id_pipeline(self) -> InverseDynamicsPipeline:
        """Access to underlying inverse dynamics pipeline."""
        return self._id_pipeline

    @property
    def actuator_names(self) -> list[str]:
        """Get actuator names."""
        return self._id_pipeline.actuator_names

    @property
    def joint_names(self) -> list[str]:
        """Get joint names."""
        return self._id_pipeline.joint_names

    @property
    def dof_names(self) -> list[str]:
        """Get DOF names."""
        return self._id_pipeline.dof_names


def reproduce_trajectory(
    model: MjModel,
    data: MjData,
    target_positions: NDArray[np.floating],
    target_site: str,
    timestamps: NDArray[np.floating],
    target_orientations: NDArray[np.floating] | None = None,
    ik_config: IKConfig | None = None,
    distributor_type: DistributorType = DistributorType.PSEUDO_INVERSE,
    actuator_weights: dict[str, float] | NDArray[np.floating] | None = None,
    torque_weights: dict[str, float] | TorqueWeights | None = None,
    enable_symmetry: bool = False,
    symmetry_pairs: list[tuple[str, str]] | None = None,
    symmetry_mode: str = SymmetryMode.AVERAGE,
) -> TrajectoryReproductionResult:
    """
    Convenience function to reproduce a Cartesian trajectory.

    For full control over all parameters, create a TrajectoryReproductionConfig
    directly and use TrajectoryReproductionPipeline.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        target_positions: Target Cartesian positions (num_points, 3).
        target_site: Name of MuJoCo site to control.
        timestamps: Time values (num_points,).
        target_orientations: Optional target orientations (num_points, 4) quaternions.
        ik_config: IK solver configuration. Defaults to IKConfig().
        distributor_type: Type of force distributor.
        actuator_weights: Weights for actuator force penalization.
            Can be a dict (name -> weight) or NDArray directly.
        torque_weights: DOF prioritization for under-actuated systems.
            Can be a dict (name -> weight) or TorqueWeights instance.
            Use TorqueWeights factory methods (from_names, prioritize, uniform).
        enable_symmetry: Enforce bilateral actuator symmetry.
        symmetry_pairs: Bilateral actuator pairs (name pairs).
        symmetry_mode: How to combine paired forces (SymmetryMode.AVERAGE, etc.).

    Returns:
        TrajectoryReproductionResult with controls and diagnostics.

    Example:
        >>> model = mujoco.MjModel.from_xml_path("robot.xml")
        >>> data = mujoco.MjData(model)
        >>>
        >>> # Reproduce a recorded trajectory
        >>> result = reproduce_trajectory(
        ...     model, data,
        ...     target_positions=recorded_positions,
        ...     target_site="end_effector",
        ...     timestamps=timestamps,
        ... )
        >>>
        >>> # Apply first control
        >>> data.ctrl[:] = result.control_trajectory.controls[0]
    """
    config = TrajectoryReproductionConfig(
        ik_config=ik_config or IKConfig(),
        distributor_type=distributor_type,
        actuator_weights=actuator_weights,
        torque_weights=torque_weights,
        enable_symmetry=enable_symmetry,
        symmetry_pairs=symmetry_pairs,
        symmetry_mode=symmetry_mode,
    )

    pipeline = TrajectoryReproductionPipeline(model, data, config=config)
    return pipeline.reproduce_trajectory(
        target_positions=target_positions,
        target_site=target_site,
        timestamps=timestamps,
        target_orientations=target_orientations,
    )
