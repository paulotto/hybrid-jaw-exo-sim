# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Inverse Dynamics Pipeline.

High-level orchestration of inverse dynamics computation, including
trajectory derivative computation, inverse dynamics solving,
force distribution, and actuator force-to-control mapping.

Pipeline Stages:
    1. **Trajectory Derivatives**: Compute q, qvel, qacc from positions via splines
    2. **Inverse Dynamics**: Compute required joint torques τ and moment matrix M
    3. **Force Distribution**: Solve τ = M @ f for actuator forces f
    4. **Actuator Mapping**: Convert forces to control signals (invert actuator model)

Supports all actuation scenarios:
    - **Over-actuated**: min ||W_f @ f||² s.t. M @ f = τ
    - **Fully-actuated**: f = M⁻¹ @ τ
    - **Under-actuated**: min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

from exoforge_control.core.trajectory.mujoco_joint_trajectory import (
    create_mujoco_joint_trajectory,
)
from exoforge_control.inverse.actuator_mapping.actuator_mapper_abc import (
    ActuatorForceToControlMapper,
    ActuatorState,
)
from exoforge_control.inverse.actuator_mapping.mapper_factory import (
    create_all_actuator_mappers,
)
from exoforge_control.inverse.force_distribution import (
    ActuationCase,
    ActuatorConstraints,
    BilateralSymmetryWrapper,
    ForceDistributor,
    PseudoInverseDistributor,
    QuadraticProgramDistributor,
    StaticOptimizationDistributor,
    SymmetryMode,
    TorqueWeights,
    compute_torque_error_weight,
)
from exoforge_control.inverse.inverse_dynamics.inverse_dynamics_solver_abc import (
    InverseDynamicsSolver,
)
from exoforge_control.inverse.inverse_dynamics.mujoco_inverse_dynamics import (
    MuJoCoInverseDynamicsSolver,
)

logger = logging.getLogger(__name__)


class DistributorType(Enum):
    """Type of force distributor to use."""

    PSEUDO_INVERSE = "pseudo_inverse"
    QUADRATIC_PROGRAM = "quadratic_program"
    STATIC_OPTIMIZATION = "static_optimization"


@dataclass(slots=True)
class ControlTrajectory:
    """
    Result of inverse dynamics pipeline: control signals over time.

    Attributes:
        timestamps: Time values (num_points,).
        controls: Control signals (num_points, num_actuators).
        actuator_forces: Actuator forces before mapping (num_points, num_actuators).
        joint_torques: Required joint torques (num_points, num_dofs).
        actuator_names: Names of actuators in order.
        joint_names: Names of joints in order.
        dof_names: Names of DOFs (expanded for multi-DOF joints).
        residual_torques: Torque tracking errors (num_points, num_dofs).
        feasibility: Per-timestep feasibility flags.
        actuation_case: Classification of actuation scenario.
    """

    timestamps: NDArray[np.floating]
    controls: NDArray[np.floating]
    actuator_forces: NDArray[np.floating]
    joint_torques: NDArray[np.floating]
    actuator_names: list[str]
    joint_names: list[str]
    dof_names: list[str] = field(default_factory=list)
    residual_torques: NDArray[np.floating] = field(default_factory=lambda: np.array([]))
    feasibility: NDArray[np.bool_] = field(default_factory=lambda: np.array([]))
    actuation_case: ActuationCase | None = None

    @property
    def num_points(self) -> int:
        """Number of trajectory points."""
        return len(self.timestamps)

    @property
    def num_actuators(self) -> int:
        """Number of actuators."""
        return self.controls.shape[1] if self.controls.ndim > 1 else len(self.controls)

    @property
    def num_dofs(self) -> int:
        """Number of degrees of freedom."""
        return (
            self.joint_torques.shape[1]
            if self.joint_torques.ndim > 1
            else len(self.joint_torques)
        )

    @property
    def duration(self) -> float:
        """Total trajectory duration."""
        return float(self.timestamps[-1] - self.timestamps[0])

    @property
    def all_feasible(self) -> bool:
        """Whether all timesteps are feasible."""
        return bool(np.all(self.feasibility)) if self.feasibility.size > 0 else True

    @property
    def torque_error_norm(self) -> NDArray[np.floating]:
        """L2 norm of residual torques per timestep."""
        if self.residual_torques.size == 0:
            return np.array([])
        return np.linalg.norm(self.residual_torques, axis=1)

    def get_control_at_time(self, t: float) -> NDArray[np.floating]:
        """Get control signal at specific time via interpolation."""
        result = np.zeros(self.num_actuators)
        for i in range(self.num_actuators):
            result[i] = np.interp(t, self.timestamps, self.controls[:, i])
        return result

    def __getitem__(self, idx: int) -> "ControlTrajectory":
        """Get single timestep as ControlTrajectory."""
        return ControlTrajectory(
            timestamps=np.array([self.timestamps[idx]]),
            controls=self.controls[idx : idx + 1],
            actuator_forces=self.actuator_forces[idx : idx + 1],
            joint_torques=self.joint_torques[idx : idx + 1],
            actuator_names=self.actuator_names,
            joint_names=self.joint_names,
            dof_names=self.dof_names,
            residual_torques=self.residual_torques[idx : idx + 1]
            if self.residual_torques.size > 0
            else np.array([]),
            feasibility=self.feasibility[idx : idx + 1]
            if self.feasibility.size > 0
            else np.array([]),
            actuation_case=self.actuation_case,
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "timestamps": self.timestamps.tolist(),
            "controls": self.controls.tolist(),
            "actuator_forces": self.actuator_forces.tolist(),
            "joint_torques": self.joint_torques.tolist(),
            "actuator_names": self.actuator_names,
            "joint_names": self.joint_names,
            "dof_names": self.dof_names,
            "residual_torques": self.residual_torques.tolist(),
            "feasibility": self.feasibility.tolist(),
            "actuation_case": self.actuation_case.value
            if self.actuation_case
            else None,
        }


@dataclass
class InverseDynamicsConfig:
    """
    Configuration for inverse dynamics pipeline.

    Attributes:
        distributor_type: Type of force distributor to use.
        actuator_weights: Weights for actuator force penalization.
            Can be either:
            - dict[str, float]: Name -> weight mapping (converted internally)
            - NDArray: Direct weight array matching actuator order
            Higher weight = less preferred actuator.
        torque_weights: DOF prioritization for under-actuated systems.
            Can be either:
            - dict[str, float]: DOF name -> weight mapping (converted via TorqueWeights.from_names)
            - TorqueWeights: Pre-built weights (use TorqueWeights.from_result() for safety)
            Higher weight = more important to match that DOF.
        torque_error_weight: Weight λ for torque error in under-actuated case.
            If None, computed automatically using compute_torque_error_weight().
        typical_torque: Typical torque magnitude for automatic λ computation.
        relative_torque_tolerance: Acceptable relative torque error for auto λ.
        symmetry_pairs: Bilateral actuator pairs for symmetry constraint.
        enable_symmetry: Whether to enforce bilateral symmetry.
        symmetry_mode: How to combine paired forces. Use SymmetryMode constants:
            AVERAGE, MAX, MIN, LEFT, RIGHT.
        max_isometric_forces: Maximum forces for muscle actuators (for StaticOpt).
            Can also use ActuatorConstraints.for_muscles() to build constraints.
        regularization: Numerical regularization for pseudo-inverse.

    Example:
        >>> # Simple config with dict-based weights
        >>> config = InverseDynamicsConfig(
        ...     torque_weights={"hip_flexion": 10.0, "knee_flexion": 5.0},
        ... )
        >>>
        >>> # Using TorqueWeights directly for more control
        >>> weights = TorqueWeights.prioritize(num_dofs=3, priority_indices=[0, 1])
        >>> config = InverseDynamicsConfig(torque_weights=weights)
        >>>
        >>> # Or from an ID result for guaranteed DOF alignment
        >>> id_result = solver.compute_required_joint_torques(q, qvel, qacc)
        >>> weights = TorqueWeights.from_result(id_result, {"knee": 10.0})
        >>> config = InverseDynamicsConfig(torque_weights=weights)
    """

    distributor_type: DistributorType = DistributorType.PSEUDO_INVERSE
    actuator_weights: dict[str, float] | NDArray[np.floating] | None = None
    torque_weights: dict[str, float] | TorqueWeights | None = None
    torque_error_weight: float | None = None
    typical_torque: float = 10.0
    relative_torque_tolerance: float = 0.01
    symmetry_pairs: list[tuple[str, str]] | None = None
    enable_symmetry: bool = False
    symmetry_mode: str = SymmetryMode.AVERAGE
    max_isometric_forces: NDArray[np.floating] | None = None
    regularization: float = 1e-8
    # For muscle models: clamp negative forces to zero (pseudo_inverse only)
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


class InverseDynamicsPipeline:
    """
    High-level pipeline for inverse dynamics computation.

    Orchestrates:
    1. Trajectory derivative computation (spline fitting)
    2. Inverse dynamics (qacc -> joint torques + moment matrix)
    3. Force distribution (joint torques -> actuator forces)
    4. Force-to-control mapping (forces -> control signals)

    The pipeline uses batch processing for efficiency: inverse dynamics
    and force distribution are computed for the entire trajectory at once
    with time-varying moment matrices.

    Example:
        >>> model = mujoco.MjModel.from_xml_path("model.xml")
        >>> data = mujoco.MjData(model)
        >>>
        >>> # Basic usage
        >>> pipeline = InverseDynamicsPipeline(model, data)
        >>> control_traj = pipeline.compute_controls_for_trajectory(
        ...     positions=q_trajectory,
        ...     timestamps=timestamps,
        ... )
        >>>
        >>> # With configuration
        >>> config = InverseDynamicsConfig(
        ...     distributor_type=DistributorType.QUADRATIC_PROGRAM,
        ...     torque_weights={"hip_flexion": 10.0, "knee_flexion": 5.0},
        ...     enable_symmetry=True,
        ...     symmetry_pairs=[("motor_left", "motor_right")],
        ... )
        >>> pipeline = InverseDynamicsPipeline(model, data, config=config)
        >>> control_traj = pipeline.compute_controls_for_trajectory(positions, timestamps)
        >>>
        >>> # Apply controls
        >>> data.ctrl[:] = control_traj.controls[0]
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        config: InverseDynamicsConfig | None = None,
        inverse_dynamics_solver: InverseDynamicsSolver | None = None,
        force_distributor: ForceDistributor | None = None,
        actuator_mappers: dict[int, ActuatorForceToControlMapper] | None = None,
    ):
        """
        Initialize inverse dynamics pipeline.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            config: Pipeline configuration.
            inverse_dynamics_solver: Custom ID solver (auto-created if None).
            force_distributor: Custom distributor (auto-created if None).
            actuator_mappers: Custom mappers dict (auto-created if None).
        """
        self._model = model
        self._data = data
        self._config = config or InverseDynamicsConfig()

        # Create or use provided inverse dynamics solver
        self._id_solver = inverse_dynamics_solver or MuJoCoInverseDynamicsSolver(
            model, data
        )

        # Cache dimensions
        self._num_dofs = self._id_solver.num_dofs
        self._num_actuators = self._id_solver.num_actuators

        # Create actuator mappers
        if actuator_mappers is not None:
            self._mappers = actuator_mappers
        else:
            self._mappers = create_all_actuator_mappers(model, skip_unsupported=True)

        # Build actuator constraints from config
        self._constraints = self._build_actuator_constraints()

        # Create force distributor
        if force_distributor is not None:
            self._distributor = force_distributor
        else:
            self._distributor = self._create_distributor()

    def _build_actuator_constraints(self) -> ActuatorConstraints:
        """Build ActuatorConstraints from config and actuator mappers."""
        actuator_names = self._id_solver.actuator_names

        # Build weight array from config (supports dict or direct array)
        weights = None
        if self._config.actuator_weights is not None:
            if isinstance(self._config.actuator_weights, dict):
                weights = np.array(
                    [
                        self._config.actuator_weights.get(name, 1.0)
                        for name in actuator_names
                    ]
                )
            else:
                # Direct NDArray provided
                weights = np.asarray(self._config.actuator_weights)

        # Get force limits from mappers
        force_min = np.array(
            [
                self._mappers[aid].get_force_limits()[0]
                for aid in sorted(self._mappers.keys())
            ]
        )
        force_max = np.array(
            [
                self._mappers[aid].get_force_limits()[1]
                for aid in sorted(self._mappers.keys())
            ]
        )

        # Handle infinite limits (use large but finite values)
        force_min = np.where(np.isinf(force_min), -1e9, force_min)
        force_max = np.where(np.isinf(force_max), 1e9, force_max)

        return ActuatorConstraints(
            force_min=force_min,
            force_max=force_max,
            weights=weights,
        )

    def _create_distributor(self) -> ForceDistributor:
        """Create force distributor based on config."""
        # Compute torque error weight if not specified
        torque_error_weight = self._config.torque_error_weight
        if torque_error_weight is None:
            torque_error_weight = compute_torque_error_weight(
                num_actuators=self._num_actuators,
                num_dofs=self._num_dofs,
                typical_torque=self._config.typical_torque,
                relative_torque_tolerance=self._config.relative_torque_tolerance,
            )
            logger.debug(
                f"Auto-computed torque_error_weight: {torque_error_weight:.2f}"
            )

        # Create base distributor
        if self._config.distributor_type == DistributorType.PSEUDO_INVERSE:
            base_distributor: ForceDistributor = PseudoInverseDistributor(
                regularization=self._config.regularization,
                torque_error_weight=torque_error_weight,
                clamp_negative_forces=self._config.clamp_negative_forces,
            )
        elif self._config.distributor_type == DistributorType.QUADRATIC_PROGRAM:
            base_distributor = QuadraticProgramDistributor(
                tolerance=self._config.solver_tolerance,
                max_iterations=self._config.solver_max_iterations,
                torque_error_weight=torque_error_weight,
                use_soft_constraints=self._config.use_soft_constraints,
                verbose=self._config.solver_verbose,
            )
        elif self._config.distributor_type == DistributorType.STATIC_OPTIMIZATION:
            if self._config.max_isometric_forces is None:
                raise ValueError(
                    "max_isometric_forces required for STATIC_OPTIMIZATION distributor"
                )
            base_distributor = StaticOptimizationDistributor(
                max_forces=self._config.max_isometric_forces,
                tolerance=self._config.solver_tolerance,
                max_iterations=self._config.solver_max_iterations,
                torque_error_weight=torque_error_weight,
                use_soft_constraints=self._config.use_soft_constraints,
                verbose=self._config.solver_verbose,
            )
        else:
            raise ValueError(
                f"Unknown distributor type: {self._config.distributor_type}"
            )

        # Wrap with symmetry if enabled
        if self._config.enable_symmetry and self._config.symmetry_pairs:
            actuator_names = self._id_solver.actuator_names
            name_to_idx = {name: i for i, name in enumerate(actuator_names)}
            index_pairs = [
                (name_to_idx[left], name_to_idx[right])
                for left, right in self._config.symmetry_pairs
                if left in name_to_idx and right in name_to_idx
            ]
            if index_pairs:
                return BilateralSymmetryWrapper(
                    wrapped_distributor=base_distributor,
                    actuator_pairs=index_pairs,
                    mode=self._config.symmetry_mode,
                )
            else:
                logger.warning(
                    "No valid symmetry pairs found in actuator names, "
                    "symmetry wrapper not applied."
                )

        return base_distributor

    def _build_torque_weights(self, dof_names: list[str]) -> TorqueWeights | None:
        """Build TorqueWeights from config if torque_weights specified.

        Accepts either a TorqueWeights instance directly or a dict mapping
        DOF names to weights, which will be converted using TorqueWeights.from_names().
        """
        if not self._config.torque_weights:
            return None

        # If already a TorqueWeights instance, return directly
        if isinstance(self._config.torque_weights, TorqueWeights):
            return self._config.torque_weights

        # Otherwise convert from dict
        return TorqueWeights.from_names(
            dof_names=dof_names,
            weight_map=self._config.torque_weights,
            default_weight=1.0,
        )

    def compute_controls_for_trajectory(
        self,
        positions: NDArray[np.floating],
        timestamps: NDArray[np.floating],
        velocities: NDArray[np.floating] | None = None,
        accelerations: NDArray[np.floating] | None = None,
    ) -> ControlTrajectory:
        """
        Compute control signals for a joint position trajectory.

        If velocities/accelerations not provided, computes them via
        spline fitting and analytical derivatives.

        The pipeline uses batch processing for efficiency:
        1. Inverse dynamics computed for entire trajectory (returns per-timestep M)
        2. Force distribution computed for trajectory (handles time-varying M)
        3. Actuator mapping requires per-timestep forward kinematics

        Args:
            positions: Joint positions (num_points, num_qpos) or (num_points, num_dofs).
            timestamps: Time values (num_points,).
            velocities: Joint velocities (optional, computed if None).
            accelerations: Joint accelerations (optional, computed if None).

        Returns:
            ControlTrajectory with control signals over time.
        """
        # Step 0: Compute derivatives if not provided
        positions, velocities, accelerations = self._ensure_derivatives(
            positions, timestamps, velocities, accelerations
        )

        # Step 1: Batch inverse dynamics
        id_result = self._id_solver.compute_required_joint_torques(
            positions, velocities, accelerations
        )

        # Build torque weights for under-actuated case
        torque_weights = self._build_torque_weights(id_result.dof_names)

        # Step 2: Force distribution for trajectory
        # Moment matrix shape: (num_points, num_dofs, num_actuators)
        distribution_result = self._distributor.distribute(
            required_torques=id_result.joint_torques,
            moment_matrix=id_result.actuator_moment_matrix,
            constraints=self._constraints,
            torque_weights=torque_weights,
        )

        # Step 3: Map forces to controls (requires per-timestep forward kinematics)
        controls = self._map_forces_to_controls_trajectory(
            positions=positions,
            velocities=velocities,
            actuator_forces=distribution_result.actuator_forces,
        )

        return ControlTrajectory(
            timestamps=timestamps.copy(),
            controls=controls,
            actuator_forces=distribution_result.actuator_forces,
            joint_torques=id_result.joint_torques,
            actuator_names=id_result.actuator_names,
            joint_names=id_result.joint_names,
            dof_names=id_result.dof_names,
            residual_torques=distribution_result.residual_torque,
            feasibility=np.atleast_1d(distribution_result.feasible),
            actuation_case=distribution_result.actuation_case,
        )

    def _ensure_derivatives(
        self,
        positions: NDArray[np.floating],
        timestamps: NDArray[np.floating],
        velocities: NDArray[np.floating] | None,
        accelerations: NDArray[np.floating] | None,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
        """Ensure velocities and accelerations are available via spline fitting.

        Uses `create_mujoco_joint_trajectory` which automatically selects:
        - **SplineTrajectory**: For models with only hinge/slide joints (nq == nv)
        - **MuJoCoJointTrajectory**: For models with ball/free joints (nq != nv)

        The MuJoCo-aware trajectory properly handles quaternion joints by:
        1. Converting quaternions to rotation vectors for smooth interpolation
        2. Computing angular velocity (ω) and acceleration (α) from spline derivatives
        3. Returning velocities/accelerations in qvel-space (nv dimensions)

        This ensures smooth inverse dynamics computation even for models with
        free or ball joints.
        """
        if velocities is not None and accelerations is not None:
            return positions, velocities, accelerations

        logger.info(
            "Computing trajectory derivatives via create_mujoco_joint_trajectory..."
        )
        # MuJoCoJointTrajectory uses rotation vectors + splines for quaternion DOFs
        # giving smooth angular velocity and acceleration (unlike SLERP which gives α=0)
        joint_traj = create_mujoco_joint_trajectory(
            model=self._model,
            timestamps=timestamps,
            qpos_waypoints=positions,
        )
        traj_seq = joint_traj.evaluate_batch(timestamps)

        return traj_seq.positions, traj_seq.velocities, traj_seq.accelerations

    def _map_forces_to_controls_trajectory(
        self,
        positions: NDArray[np.floating],
        velocities: NDArray[np.floating],
        actuator_forces: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Map actuator forces to control signals for entire trajectory.

        This requires per-timestep forward kinematics to get actuator
        lengths/velocities for state-dependent actuator models (e.g., muscles).

        CRITICAL: For actuators with activation dynamics (muscles), this method
        propagates activation state forward sequentially. The activation at
        timestep t+1 depends on the control computed at timestep t. Without
        this propagation, the dynamics inversion would assume a "cold start"
        at every timestep, leading to incorrect control signals and oscillations.

        Logs warnings when computed controls are clipped to bounds, indicating
        potential saturation issues (e.g., forces exceeding muscle capacity at
        the current operating point due to force-length-velocity effects).
        """
        num_points = len(positions)
        num_actuators = len(self._mappers)
        controls = np.zeros((num_points, num_actuators))

        # Get sorted actuator IDs for consistent ordering
        sorted_aids = sorted(self._mappers.keys())
        actuator_names = self._id_solver.actuator_names

        # Track saturation for warnings
        saturation_counts = {name: {"low": 0, "high": 0} for name in actuator_names}

        # Initialize activation state for each actuator with dynamics
        # Start from the initial state in data.act (usually 0 or from reset)
        current_activations: dict[int, float] = {}
        for aid in sorted_aids:
            if self._mappers[aid].has_activation_dynamics:
                if self._data.act.size > aid:
                    current_activations[aid] = float(self._data.act[aid])
                else:
                    current_activations[aid] = 0.0

        for t in range(num_points):
            # Forward kinematics to get actuator state (length, velocity)
            self._data.qpos[self._id_solver.qpos_indices] = positions[t]
            self._data.qvel[self._id_solver.qvel_indices] = velocities[t]
            mujoco.mj_fwdPosition(self._model, self._data)
            mujoco.mj_fwdVelocity(self._model, self._data)

            # Map each actuator
            for j, aid in enumerate(sorted_aids):
                mapper = self._mappers[aid]
                force = actuator_forces[t, j]

                # Use propagated activation for actuators with dynamics,
                # otherwise use 0.0 (doesn't matter for dyntype=none)
                if aid in current_activations:
                    activation = current_activations[aid]
                else:
                    activation = 0.0

                state = ActuatorState(
                    length=float(self._data.actuator_length[aid]),
                    velocity=float(self._data.actuator_velocity[aid]),
                    activation=activation,
                )
                ctrl = mapper.map_forces_to_control(force, state)
                controls[t, j] = ctrl

                # Propagate activation forward for next timestep
                if aid in current_activations:
                    current_activations[aid] = mapper.forward_activation_dynamics(
                        ctrl, activation
                    )

                # Check for saturation (clipping to bounds)
                # For muscles: ctrl_range is typically [0, 1]
                ctrl_lo, ctrl_hi = mapper.get_control_limits()
                if ctrl <= ctrl_lo + 1e-6:
                    saturation_counts[actuator_names[j]]["low"] += 1
                elif ctrl >= ctrl_hi - 1e-6:
                    saturation_counts[actuator_names[j]]["high"] += 1

        # Log warnings for actuators with significant saturation
        saturated_actuators = []
        for name, counts in saturation_counts.items():
            total_saturation = counts["low"] + counts["high"]
            if total_saturation > num_points * 0.1:  # >10% of timesteps saturated
                pct = 100 * total_saturation / num_points
                saturated_actuators.append(f"{name}({pct:.0f}%)")

        if saturated_actuators:
            logger.warning(
                f"Control saturation detected in {len(saturated_actuators)} actuators: "
                f"{', '.join(saturated_actuators[:5])}"
                f"{f' and {len(saturated_actuators) - 5} more' if len(saturated_actuators) > 5 else ''}. "
                f"This may indicate forces exceed muscle capacity at current operating "
                f"point (force-length-velocity effects)."
            )

        return controls

    def compute_controls_at_point(
        self,
        q: NDArray[np.floating],
        qvel: NDArray[np.floating],
        qacc: NDArray[np.floating],
    ) -> tuple[NDArray[np.floating], NDArray[np.floating], bool]:
        """
        Compute control signals for a single point.

        Args:
            q: Joint positions (num_qpos,).
            qvel: Joint velocities (num_qvel,).
            qacc: Joint accelerations (num_qvel,).

        Returns:
            Tuple of (controls, actuator_forces, torque_achievable).
        """
        # Inverse dynamics
        id_result = self._id_solver.compute_required_joint_torques(q, qvel, qacc)

        # Build torque weights
        torque_weights = self._build_torque_weights(id_result.dof_names)

        # Force distribution
        distribution_result = self._distributor.distribute(
            required_torques=id_result.joint_torques,
            moment_matrix=id_result.actuator_moment_matrix,
            constraints=self._constraints,
            torque_weights=torque_weights,
        )

        # Map to controls
        self._data.qpos[self._id_solver.qpos_indices] = q
        self._data.qvel[self._id_solver.qvel_indices] = qvel
        mujoco.mj_fwdPosition(self._model, self._data)
        mujoco.mj_fwdVelocity(self._model, self._data)

        controls = np.zeros(len(self._mappers))
        for j, aid in enumerate(sorted(self._mappers.keys())):
            mapper = self._mappers[aid]
            force = distribution_result.actuator_forces[j]
            state = ActuatorState(
                length=float(self._data.actuator_length[aid]),
                velocity=float(self._data.actuator_velocity[aid]),
                activation=float(self._data.act[aid])
                if self._data.act.size > aid
                else 0.0,
            )
            controls[j] = mapper.map_forces_to_control(force, state)

        return (
            controls,
            distribution_result.actuator_forces,
            bool(distribution_result.torque_achievable),
        )

    @property
    def actuator_names(self) -> list[str]:
        """Get actuator names."""
        return self._id_solver.actuator_names

    @property
    def joint_names(self) -> list[str]:
        """Get joint names."""
        return self._id_solver.joint_names

    @property
    def dof_names(self) -> list[str]:
        """Get DOF names (expanded for multi-DOF joints)."""
        return self._id_solver.dof_names

    @property
    def num_dofs(self) -> int:
        """Number of DOFs."""
        return self._num_dofs

    @property
    def num_actuators(self) -> int:
        """Number of actuators."""
        return self._num_actuators

    @property
    def qpos_indices(self) -> NDArray[np.intp]:
        """Indices into qpos for controlled joints."""
        return self._id_solver.qpos_indices

    @property
    def qvel_indices(self) -> NDArray[np.intp]:
        """Indices into qvel for controlled DOFs."""
        return self._id_solver.qvel_indices


def compute_inverse_controls(
    model: MjModel,
    data: MjData,
    positions: NDArray[np.floating],
    timestamps: NDArray[np.floating],
    actuator_weights: dict[str, float] | None = None,
    torque_weights: dict[str, float] | None = None,
    symmetry_pairs: list[tuple[str, str]] | None = None,
    enable_symmetry: bool = False,
    distributor_type: DistributorType = DistributorType.PSEUDO_INVERSE,
) -> ControlTrajectory:
    """
    Convenience function to compute inverse controls in one call.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        positions: Joint position trajectory (num_points, num_dofs).
        timestamps: Time values (num_points,).
        actuator_weights: Optional weights for force distribution.
        torque_weights: Optional DOF prioritization for under-actuated case.
        symmetry_pairs: Optional bilateral actuator pairs.
        enable_symmetry: Whether to enforce bilateral symmetry.
        distributor_type: Type of force distributor to use.

    Returns:
        ControlTrajectory with computed control signals.

    Example:
        >>> model = mujoco.MjModel.from_xml_path("jaw_exo.xml")
        >>> data = mujoco.MjData(model)
        >>>
        >>> controls = compute_inverse_controls(
        ...     model, data,
        ...     positions=ik_positions,
        ...     timestamps=timestamps,
        ...     enable_symmetry=True,
        ...     symmetry_pairs=[("motor_open_left", "motor_open_right")],
        ... )
    """
    config = InverseDynamicsConfig(
        distributor_type=distributor_type,
        actuator_weights=actuator_weights,
        torque_weights=torque_weights,
        symmetry_pairs=symmetry_pairs,
        enable_symmetry=enable_symmetry,
    )

    pipeline = InverseDynamicsPipeline(model, data, config)
    return pipeline.compute_controls_for_trajectory(positions, timestamps)
