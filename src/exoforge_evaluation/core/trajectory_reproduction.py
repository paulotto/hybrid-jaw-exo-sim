#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Trajectory Reproduction Validator
=================================

Validates trajectory reproduction pipeline by loading recorded trajectories,
computing actuator control signals via inverse kinematics + inverse dynamics,
and executing feedforward/feedback control in simulation.

Supports any MuJoCo model with actuators, including:
    - Muscle-driven models (Hill-type muscles, tendon units)
    - Motor/torque-driven models (direct torque actuators)
    - Cable-driven models (tendon routing)
    - Hybrid models (combining multiple actuator types)

Architecture:
    ValidationConfig: Configuration dataclass
        - Composes TrajectoryReproductionConfig (from exoforge_control)
        - Composes SimulationConfig (from visualization)
        - Composes ControllerConfig (from exoforge_control/pid)
        - Adds paths and target site

    ValidationResults: Results container
        - Wraps TrajectoryReproductionResult (from exoforge_control)
        - Adds actual_positions, tracking_errors, timing_stats

    TrajectoryReproductionValidator: Main orchestrator
        - Loads trajectory from H5 via TrajectoryLoader
        - Computes controls via TrajectoryReproductionPipeline
        - Runs feedforward/feedback simulation
        - Computes tracking metrics

Validation Pipeline:
    1. Load MuJoCo model (with any actuator type)
    2. Load H5 trajectory via TrajectoryLoader
    3. Compute actuator control signals:
       a. IK: Cartesian trajectory → joint positions
       b. Spline fitting: joint positions → velocities, accelerations
       c. ID: joint motion → required torques
       d. Force distribution: torques → actuator forces
       e. Actuator mapping: forces → control signals
    4. Run simulation with feedforward/feedback control:
       a. Initialize at first trajectory point
       b. For each timestep:
          - Apply feedforward control (+ optional PID feedback)
          - Step simulation
          - Record actual positions
       c. Compute tracking errors
    5. Aggregate results

Example:
    >>> from exoforge_evaluation.core.trajectory_reproduction import (
    ...     TrajectoryReproductionValidator,
    ...     ValidationConfig,
    ... )
    >>> # Works with any MuJoCo model (muscle, motor, or hybrid)
    >>> config = ValidationConfig(
    ...     model_path=Path("my_robot.xml"),
    ...     trajectory_path=Path("recorded_motion.h5"),
    ...     tracking_site="end_effector",
    ... )
    >>> validator = TrajectoryReproductionValidator(config)
    >>> results = validator.run()
    >>> print(f"Mean tracking error: {results.mean_tracking_error:.4f} m")

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

    from exoforge_control.inverse import TrajectoryReproductionResult
    from exoforge_evaluation.core.trajectory_loader import TrajectoryData

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class ValidationConfig:
    """Configuration for trajectory reproduction validation.

    Composes existing config dataclasses from exoforge_control and
    exoforge_evaluation for comprehensive validation setup.

    Works with any MuJoCo model containing actuators (muscles, motors,
    cables, or hybrid configurations).

    Attributes:
        model_path: Path to MuJoCo XML model file.
        trajectory_path: Path to H5 trajectory file.
        trajectory_group: Group name within H5 file (None for first group).
        tracking_site: MuJoCo site name to track (e.g., "end_effector").
        reproduction_config: IK/ID pipeline configuration.
            Uses TrajectoryReproductionConfig from exoforge_control.
        simulation_config: Simulation execution configuration.
            Uses SimulationConfig from visualization module.
        controller_config: Controller configuration for feedback control.
            Uses ControllerConfig from pid module.
        auto_extract_actuator_limits: If True, automatically extract actuator
            force limits from model. For muscle models, extracts max isometric
            forces; for other actuators, uses gear ratios and force ranges.
        unit_conversion: Scale factor for trajectory translations (default: mm→m).
        coordinate_transform: Optional axis remapping for trajectory coordinates.
            Tuple of (i, j, k) where model_X=traj[i], model_Y=traj[j], model_Z=traj[k].
            Example: (2, 0, 1) maps trajectory (X,Y,Z) to model (Z,X,Y).

    Example:
        >>> from exoforge_control.inverse import (
        ...     TrajectoryReproductionConfig,
        ...     DistributorType,
        ... )
        >>> from exoforge_evaluation.visualization import SimulationConfig
        >>> from exoforge_control.pid import ControllerConfig
        >>>
        >>> # Muscle-driven model
        >>> config = ValidationConfig(
        ...     model_path=Path("jaw_model_rigid.xml"),
        ...     trajectory_path=Path("jaw_motion.h5"),
        ...     tracking_site="incisal_point",
        ...     auto_extract_actuator_limits=True,
        ... )
        >>>
        >>> # Motor-driven robot
        >>> config = ValidationConfig(
        ...     model_path=Path("robot_arm.xml"),
        ...     trajectory_path=Path("arm_trajectory.h5"),
        ...     tracking_site="gripper",
        ...     reproduction_config=TrajectoryReproductionConfig(
        ...         distributor_type=DistributorType.PSEUDO_INVERSE,
        ...     ),
        ... )
    """

    # Required paths (str paths are converted to Path in __post_init__)
    model_path: Path | str
    trajectory_path: Path | str | None = None
    tracking_site: str = ""

    # Optional trajectory settings
    trajectory_group: str | None = None
    unit_conversion: float = 1.0

    # Coordinate transformation (for trajectory -> model axis remapping)
    # Format: [traj_axis_for_model_X, traj_axis_for_model_Y, traj_axis_for_model_Z]
    # Example: [2, 0, 1] means model_X=traj_Z, model_Y=traj_X, model_Z=traj_Y
    coordinate_transform: tuple[int, int, int] | None = None

    # Position offset applied to trajectory after coordinate transformation (in meters)
    # Format: [offset_x, offset_y, offset_z] - added to all trajectory points
    trajectory_offset: tuple[float, float, float] | None = None

    # Trajectory slicing (select a portion of the loaded trajectory)
    # Both are in seconds, relative to the start of the trajectory
    trajectory_start_time: float | None = (
        None  # Start time in seconds (None = beginning)
    )
    trajectory_end_time: float | None = None  # End time in seconds (None = end)

    # IK failure handling
    skip_ik_failures: bool = True  # Skip trajectory points where IK fails to converge
    ik_position_error_threshold: float | None = (
        None  # Max position error to accept (None = use IK tolerance)
    )

    # Pipeline initialization
    init_from_trajectory_start: bool = True  # Solve IK for first target before full trajectory

    # Direct actuator mode (bypass muscle dynamics for testing)
    # When True: sets dyntype=0, gaintype=0, biastype=0 so ctrl=force directly
    use_direct_actuators: bool = False

    # Diagnostic mode (step-by-step validation with early stopping)
    diagnostic_mode: bool = False

    # Composed configs (lazy imports to avoid circular dependencies)
    reproduction_config: Any = None  # TrajectoryReproductionConfig
    simulation_config: Any = None  # SimulationConfig
    controller_config: Any = None  # ControllerConfig

    # Auto-configuration (works for muscles, motors, and hybrid models)
    auto_extract_actuator_limits: bool = True

    def __post_init__(self) -> None:
        """Initialize default configs and convert paths."""
        # Convert string paths to Path objects
        if isinstance(self.model_path, str):
            self.model_path = Path(self.model_path)
        if self.trajectory_path is not None and isinstance(self.trajectory_path, str):
            self.trajectory_path = Path(self.trajectory_path)

        # Initialize default configs if not provided
        if self.reproduction_config is None:
            from exoforge_control.inverse import TrajectoryReproductionConfig

            self.reproduction_config = TrajectoryReproductionConfig()

        if self.simulation_config is None:
            from exoforge_evaluation.visualization import SimulationConfig

            self.simulation_config = SimulationConfig()

        if self.controller_config is None:
            from exoforge_control.pid import ControllerConfig

            self.controller_config = ControllerConfig.feedforward_only()

    @classmethod
    def from_yaml(cls, filepath: str | Path) -> ValidationConfig:
        """Load configuration from YAML file.

        Args:
            filepath: Path to YAML configuration file.

        Returns:
            ValidationConfig instance.
        """
        import yaml

        filepath = Path(filepath)
        with open(filepath) as f:
            data = yaml.safe_load(f)

        # Convert nested dicts to config objects
        reproduction_config = None
        if "reproduction_config" in data:
            from exoforge_control.inverse import TrajectoryReproductionConfig

            reproduction_config = TrajectoryReproductionConfig(
                **data.pop("reproduction_config")
            )

        simulation_config = None
        if "simulation_config" in data:
            from exoforge_evaluation.visualization import SimulationConfig

            simulation_config = SimulationConfig(**data.pop("simulation_config"))

        controller_config = None
        if "controller_config" in data:
            from exoforge_control.pid import ControllerConfig, TrajectoryControlMode

            ctrl_data = data.pop("controller_config")
            if "mode" in ctrl_data and isinstance(ctrl_data["mode"], str):
                ctrl_data["mode"] = TrajectoryControlMode[ctrl_data["mode"]]
            controller_config = ControllerConfig(**ctrl_data)

        return cls(
            **data,
            reproduction_config=reproduction_config,
            simulation_config=simulation_config,
            controller_config=controller_config,
        )

    def to_yaml(self, filepath: str | Path) -> None:
        """Save configuration to YAML file.

        Args:
            filepath: Path to output YAML file.
        """
        import yaml

        filepath = Path(filepath)

        data = {
            "model_path": str(self.model_path),
            "trajectory_path": str(self.trajectory_path)
            if self.trajectory_path
            else None,
            "tracking_site": self.tracking_site,
            "trajectory_group": self.trajectory_group,
            "unit_conversion": self.unit_conversion,
            "auto_extract_actuator_limits": self.auto_extract_actuator_limits,
        }

        # Add nested configs as dicts (simplified serialization)
        if self.reproduction_config is not None:
            # Only serialize non-default values
            data["reproduction_config"] = {
                "distributor_type": self.reproduction_config.distributor_type.name,
            }

        if self.simulation_config is not None:
            data["simulation_config"] = {
                "max_duration": self.simulation_config.max_duration,
                "viz_fps": self.simulation_config.viz_fps,
            }

        if self.controller_config is not None:
            data["controller_config"] = {
                "mode": self.controller_config.mode.name,
            }

        with open(filepath, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)


@dataclass
class ValidationResults:
    """Results from trajectory reproduction validation.

    Wraps TrajectoryReproductionResult from exoforge_control and adds
    simulation-specific tracking metrics.

    Attributes:
        reproduction_result: Result from IK/ID pipeline.
        actual_positions: Actual Cartesian positions during simulation (T, 3).
        actual_joint_positions: Actual joint positions during simulation (T, nq).
        tracking_errors: Position tracking errors per timestep (T,).
        simulation_timestamps: Actual simulation timestamps (T,).
        timing_stats: Timing statistics dict.
        config: Configuration used for validation.
    """

    reproduction_result: Any  # TrajectoryReproductionResult
    actual_positions: NDArray[np.floating]
    actual_joint_positions: NDArray[np.floating]
    tracking_errors: NDArray[np.floating]
    simulation_timestamps: NDArray[np.floating]
    target_positions: NDArray[np.floating]  # (T, 3) target positions
    timing_stats: dict[str, float] = field(default_factory=dict)
    config: ValidationConfig | None = None
    # IK failure filtering stats
    ik_filtering_stats: dict[str, Any] = field(default_factory=dict)

    @property
    def controls(self) -> NDArray[np.floating]:
        """Computed control signals (T, nu)."""
        return self.reproduction_result.control_trajectory.controls

    @property
    def mean_tracking_error(self) -> float:
        """Mean position tracking error in meters."""
        return float(np.mean(self.tracking_errors))

    @property
    def max_tracking_error(self) -> float:
        """Maximum position tracking error in meters."""
        return float(np.max(self.tracking_errors))

    @property
    def rms_tracking_error(self) -> float:
        """Root-mean-square position tracking error in meters."""
        return float(np.sqrt(np.mean(self.tracking_errors**2)))

    @property
    def is_successful(self) -> bool:
        """Whether reproduction was successful (IK converged, reasonable tracking)."""
        return (
            self.reproduction_result.ik_result.all_converged
            and self.max_tracking_error < 0.01  # 1cm threshold
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "reproduction_result": self.reproduction_result.to_dict(),
            "actual_positions": self.actual_positions.tolist(),
            "tracking_errors": self.tracking_errors.tolist(),
            "mean_tracking_error": self.mean_tracking_error,
            "max_tracking_error": self.max_tracking_error,
            "rms_tracking_error": self.rms_tracking_error,
            "is_successful": self.is_successful,
            "timing_stats": self.timing_stats,
            "ik_filtering_stats": self.ik_filtering_stats,
        }

    def to_json(self, filepath: str | Path) -> None:
        """Save results to JSON file."""
        import json

        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# =============================================================================
# Pipeline Diagnostics
# =============================================================================


class PipelineValidationError(Exception):
    """Raised when a pipeline validation step fails in diagnostic mode."""

    def __init__(self, step: str, message: str, details: dict[str, Any] | None = None):
        self.step = step
        self.details = details or {}
        super().__init__(f"[{step}] {message}")


@dataclass
class StepDiagnostics:
    """Diagnostics for a single pipeline step."""

    step_name: str
    passed: bool
    message: str
    metrics: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class PipelineDiagnostics:
    """Comprehensive diagnostics for the trajectory reproduction pipeline.

    Tracks validation results for each step:
    1. IK: Cartesian → joint positions (site matches target within tolerance)
    2. Spline: joint positions → velocities, accelerations (bounded values)
    3. ID: motion → torques (within actuator capacity)
    4. Force distribution: torques → forces (M @ f ≈ τ)
    5. Actuator mapping: forces → controls (within ctrlrange)
    """

    # Step diagnostics
    ik_step: StepDiagnostics | None = None
    spline_step: StepDiagnostics | None = None
    id_step: StepDiagnostics | None = None
    force_distribution_step: StepDiagnostics | None = None
    actuator_mapping_step: StepDiagnostics | None = None
    forward_simulation_step: StepDiagnostics | None = None

    # Overall metrics
    total_points: int = 0
    valid_points: int = 0
    mean_ik_error: float = 0.0
    mean_torque_residual: float = 0.0
    control_saturation_pct: float = 0.0
    mean_tracking_error: float = 0.0

    @property
    def all_passed(self) -> bool:
        """Whether all validation steps passed."""
        steps = [
            self.ik_step,
            self.spline_step,
            self.id_step,
            self.force_distribution_step,
            self.actuator_mapping_step,
        ]
        return all(s.passed for s in steps if s is not None)

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            "=" * 70,
            "PIPELINE DIAGNOSTICS SUMMARY",
            "=" * 70,
            f"Total points: {self.total_points}, Valid: {self.valid_points}",
            "",
        ]

        for step in [
            self.ik_step,
            self.spline_step,
            self.id_step,
            self.force_distribution_step,
            self.actuator_mapping_step,
            self.forward_simulation_step,
        ]:
            if step is not None:
                status = "✓ PASS" if step.passed else "✗ FAIL"
                lines.append(f"[{status}] {step.step_name}: {step.message}")
                for key, val in step.metrics.items():
                    lines.append(f"         {key}: {val:.4f}")
                for warn in step.warnings:
                    lines.append(f"         ⚠ {warn}")
                for err in step.errors:
                    lines.append(f"         ✗ {err}")

        lines.append("=" * 70)
        return "\n".join(lines)


# =============================================================================
# Validator
# =============================================================================


class TrajectoryReproductionValidator:
    """Orchestrates trajectory reproduction validation.

    Loads trajectories, computes actuator control signals via IK/ID pipeline,
    and runs feedforward/feedback simulation to validate tracking.

    Supports any MuJoCo model with actuators (muscles, motors, cables, etc.).

    Attributes:
        config: Validation configuration.
        model: Loaded MuJoCo model.
        data: MuJoCo data instance.

    Example:
        >>> # Muscle-driven model
        >>> config = ValidationConfig(
        ...     model_path=Path("jaw_model_rigid.xml"),
        ...     trajectory_path=Path("jaw_motion.h5"),
        ...     tracking_site="incisal_point",
        ... )
        >>> validator = TrajectoryReproductionValidator(config)
        >>> results = validator.run()
        >>> print(f"Mean error: {results.mean_tracking_error:.4f} m")

        >>> # Motor-driven robot
        >>> config = ValidationConfig(
        ...     model_path=Path("robot_arm.xml"),
        ...     trajectory_path=Path("arm_trajectory.h5"),
        ...     tracking_site="gripper",
        ... )
        >>> validator = TrajectoryReproductionValidator(config)
        >>> results = validator.run()

        >>> # With visualization callback
        >>> def my_callback(model, data, step):
        ...     print(f"Step {step}: q = {data.qpos[:3]}")
        >>> results = validator.run(viewer_callback=my_callback)
    """

    def __init__(
        self,
        config: ValidationConfig,
        model: MjModel | None = None,
    ):
        """Initialize validator with configuration.

        Args:
            config: Validation configuration.
            model: Optional pre-loaded MuJoCo model. If None, loads from
                config.model_path.
        """
        import mujoco

        self.config = config

        # Load model or use provided
        if model is not None:
            self._model = model
            self._data = mujoco.MjData(model)
        else:
            logger.info(f"Loading model from {config.model_path}")
            self._model = mujoco.MjModel.from_xml_path(str(config.model_path))
            self._data = mujoco.MjData(self._model)

        # Ensure configs are initialized
        if config.reproduction_config is None:
            from exoforge_control.inverse import TrajectoryReproductionConfig

            config.reproduction_config = TrajectoryReproductionConfig()

        if config.simulation_config is None:
            from exoforge_evaluation.visualization import SimulationConfig

            config.simulation_config = SimulationConfig()

        if config.controller_config is None:
            from exoforge_control.pid import ControllerConfig

            config.controller_config = ControllerConfig.feedforward_only()

        # Auto-extract actuator limits if requested
        if config.auto_extract_actuator_limits:
            self._setup_actuator_limits()

        # Apply direct actuator mode if requested (bypass muscle dynamics)
        if config.use_direct_actuators:
            self._setup_direct_actuators()

        # Internal state
        self._trajectory_data: TrajectoryData | None = None
        self._reproduction_result: TrajectoryReproductionResult | None = None
        self._target_positions: NDArray[np.floating] | None = None
        self._sim_timestamps: NDArray[np.floating] | None = None
        self._ik_filtering_stats: dict[str, Any] = {}  # IK failure filtering info
        self._diagnostics: PipelineDiagnostics | None = None

    @property
    def model(self) -> MjModel:
        """MuJoCo model instance."""
        return self._model

    @property
    def data(self) -> MjData:
        """MuJoCo data instance."""
        return self._data

    def _setup_actuator_limits(self) -> None:
        """Extract and configure actuator force limits from model.

        For muscle actuators, extracts max isometric forces.
        For other actuators, uses gear ratios and force ranges.
        """
        from exoforge_control.inverse.force_distribution import extract_muscle_forces

        max_forces = extract_muscle_forces(self._model)

        if np.any(max_forces > 1.0):  # Has actual force limits
            logger.info(
                f"Auto-extracted actuator force limits for {self._model.nu} actuators"
            )
            # Update reproduction config
            if self.config.reproduction_config.max_isometric_forces is None:
                self.config.reproduction_config.max_isometric_forces = max_forces

    def _setup_direct_actuators(self) -> None:
        """Convert muscle actuators to direct force control for testing.

        Modifies the model in-place to bypass muscle dynamics:
        - dyntype = 0 (mjDYN_NONE): no activation dynamics
        - gaintype = 0 (mjGAIN_FIXED): fixed gain = 1.0
        - biastype = 0 (mjBIAS_NONE): no passive force

        After this, ctrl directly specifies the actuator force.
        This is useful for isolating pipeline logic from muscle complexity.
        """
        # MuJoCo enum values (avoid import for pyright)
        mjDYN_NONE = 0  # noqa: N806
        mjGAIN_FIXED = 0  # noqa: N806
        mjBIAS_NONE = 0  # noqa: N806

        num_actuators = self._model.nu
        logger.info(
            f"Setting up direct actuator mode for {num_actuators} actuators "
            "(bypassing muscle dynamics)"
        )

        # Store original values for potential restoration
        self._original_dyntype = self._model.actuator_dyntype.copy()
        self._original_gaintype = self._model.actuator_gaintype.copy()
        self._original_biastype = self._model.actuator_biastype.copy()
        self._original_gainprm = self._model.actuator_gainprm.copy()

        # Set all actuators to direct force control
        self._model.actuator_dyntype[:] = mjDYN_NONE
        self._model.actuator_gaintype[:] = mjGAIN_FIXED
        self._model.actuator_biastype[:] = mjBIAS_NONE

        # Set gain to -1.0 (negative because muscle forces are pulling/negative)
        # This means ctrl=1.0 → force=-1.0 (scaled by max force in force distribution)
        self._model.actuator_gainprm[:, 0] = -1.0

        # Update control ranges to match force ranges
        # With direct mode, ctrl values become force values directly
        # Keep ctrlrange as [0, 1] for normalized activation-like interface
        # The force distribution will handle scaling by max_isometric_forces

        logger.info(
            "Direct actuator mode enabled: ctrl → force directly (no dynamics)"
        )

    def load_trajectory(self) -> TrajectoryData:
        """Load trajectory from H5 file.

        Returns:
            TrajectoryData with positions, rotations, sample_rate.
        """
        from exoforge_evaluation.core.trajectory_loader import TrajectoryLoader

        loader = TrajectoryLoader(unit_conversion=self.config.unit_conversion)
        self._trajectory_data = loader.load(
            self.config.trajectory_path,
            group_name=self.config.trajectory_group,
        )

        logger.info(
            f"Loaded trajectory: {self._trajectory_data.num_frames} frames "
            f"@ {self._trajectory_data.sample_rate} Hz "
            f"({self._trajectory_data.duration:.2f}s)"
        )

        return self._trajectory_data

    def _init_from_trajectory_start(
        self,
        first_target: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """Initialize model to trajectory start position via single-point IK.

        Solves IK for the first target position, sets model state, and returns
        the initial joint configuration to be used for the full trajectory.

        Args:
            first_target: First target position in Cartesian coordinates (3,).

        Returns:
            Initial joint configuration (nq,).

        Raises:
            PipelineValidationError: If IK fails to converge in diagnostic mode.
        """
        import mujoco

        from exoforge_control.inverse.inverse_kinematics import (
            IKConfig,
            IKTarget,
            MuJoCoIKSolver,
        )

        logger.info(
            f"Initializing model from trajectory start: "
            f"[{first_target[0]:.4f}, {first_target[1]:.4f}, {first_target[2]:.4f}]m"
        )

        # Create IK solver with accurate config for initial position
        ik_config = IKConfig(
            max_iterations=500,
            tolerance=1e-4,
            line_search=True,
            track_best=True,
        )
        ik_solver = MuJoCoIKSolver(self._model, self._data, config=ik_config)

        # Solve IK for first target
        target = IKTarget.from_site_name(
            self._model,
            self.config.tracking_site,
            position=first_target,
        )
        result = ik_solver.solve(target)

        # Get the IK solution
        initial_q = result.joint_positions[0] if result.joint_positions.ndim > 1 else result.joint_positions

        # Check convergence
        position_error = float(result.position_errors[0]) if result.position_errors.ndim > 0 else float(result.position_errors)
        converged = bool(result.converged) if isinstance(result.converged, (bool, np.bool_)) else bool(result.converged[0])

        if not converged:
            error_mm = position_error * 1000
            msg = (
                f"IK failed to converge for trajectory start position. "
                f"Error: {error_mm:.2f}mm"
            )
            logger.warning(msg)
            if self.config.diagnostic_mode:
                raise PipelineValidationError(
                    step="init_from_trajectory_start",
                    message=msg,
                    details={"position_error_m": position_error, "target": first_target.tolist()},
                )
        else:
            logger.info(
                f"IK converged for trajectory start. "
                f"Position error: {position_error * 1000:.3f}mm"
            )

        # Set model state to IK solution
        self._data.qpos[:] = initial_q
        self._data.qvel[:] = 0.0
        mujoco.mj_forward(self._model, self._data)

        # Verify site position matches target
        site_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_SITE, self.config.tracking_site
        )
        actual_pos = self._data.site_xpos[site_id].copy()
        verification_error = np.linalg.norm(actual_pos - first_target)

        logger.info(
            f"Verification: site at [{actual_pos[0]:.4f}, {actual_pos[1]:.4f}, {actual_pos[2]:.4f}]m, "
            f"error: {verification_error * 1000:.3f}mm"
        )

        if verification_error > 0.001 and self.config.diagnostic_mode:  # 1mm threshold
            raise PipelineValidationError(
                step="init_from_trajectory_start",
                message=f"Site position verification failed. Error: {verification_error * 1000:.2f}mm",
                details={
                    "target": first_target.tolist(),
                    "actual": actual_pos.tolist(),
                    "error_m": verification_error,
                },
            )

        return initial_q

    def compute_controls(
        self,
        trajectory_data: TrajectoryData | None = None,
    ) -> TrajectoryReproductionResult:
        """Compute control signals via IK/ID pipeline.

        Resamples trajectory to simulation timestep using spline interpolation
        to ensure proper synchronization between recorded data and simulation.
        Orientations from the loaded trajectory are ignored (position-only IK).

        If skip_ik_failures is enabled in config, trajectory points where IK fails
        to converge are removed from subsequent calculations. The filtering stats
        are stored in self._ik_filtering_stats.

        Args:
            trajectory_data: Trajectory to reproduce. If None, uses
                previously loaded trajectory.

        Returns:
            TrajectoryReproductionResult with controls and diagnostics.
        """
        from exoforge_control.core.trajectory import SplineTrajectory, SplineType
        from exoforge_control.inverse import TrajectoryReproductionPipeline

        if trajectory_data is None:
            if self._trajectory_data is None:
                self.load_trajectory()
            trajectory_data = self._trajectory_data

        # Apply coordinate transformation if specified
        # Note: Orientations are ignored - we only track position
        target_positions = trajectory_data.translations
        if self.config.coordinate_transform is not None:
            i, j, k = self.config.coordinate_transform
            target_positions = np.column_stack(
                [
                    target_positions[:, i],
                    target_positions[:, j],
                    target_positions[:, k],
                ]
            )
            logger.info(
                f"Applied coordinate transform: model (X,Y,Z) = traj ({i},{j},{k})"
            )

        # Apply position offset if specified
        if self.config.trajectory_offset is not None:
            offset = np.array(self.config.trajectory_offset)
            target_positions = target_positions + offset
            logger.info(
                f"Applied trajectory offset: [{offset[0]:.4f}, {offset[1]:.4f}, {offset[2]:.4f}] m"
            )

        # Generate original timestamps from trajectory sample rate
        original_timestamps = (
            np.arange(trajectory_data.num_frames) / trajectory_data.sample_rate
        )
        full_duration = original_timestamps[-1]

        # Apply trajectory slicing if specified
        start_time = self.config.trajectory_start_time or 0.0
        end_time = self.config.trajectory_end_time or full_duration

        # Validate slice bounds
        if start_time < 0:
            logger.warning(f"trajectory_start_time ({start_time}) < 0, clamping to 0")
            start_time = 0.0
        if end_time > full_duration:
            logger.warning(
                f"trajectory_end_time ({end_time}) > trajectory duration "
                f"({full_duration:.2f}s), clamping to end"
            )
            end_time = full_duration
        if start_time >= end_time:
            raise ValueError(
                f"trajectory_start_time ({start_time}) must be < "
                f"trajectory_end_time ({end_time})"
            )

        # Slice trajectory to selected time range
        slice_mask = (original_timestamps >= start_time) & (
            original_timestamps <= end_time
        )
        target_positions = target_positions[slice_mask]
        sliced_timestamps = (
            original_timestamps[slice_mask] - start_time
        )  # Normalize to start at 0
        trajectory_duration = sliced_timestamps[-1]

        if start_time > 0 or end_time < full_duration:
            logger.info(
                f"Trajectory sliced: {start_time:.2f}s - {end_time:.2f}s "
                f"({len(sliced_timestamps)} of {len(original_timestamps)} points, "
                f"duration: {trajectory_duration:.2f}s)"
            )

        # Compute simulation timestep and resample if different from trajectory
        sim_dt = self._model.opt.timestep
        traj_dt = 1.0 / trajectory_data.sample_rate

        # Check if resampling is needed (allow small tolerance for floating point)
        needs_resampling = abs(sim_dt - traj_dt) > 1e-9

        if needs_resampling:
            logger.info(
                f"Resampling trajectory: {trajectory_data.sample_rate:.1f} Hz "
                f"({traj_dt * 1000:.3f} ms) → {1 / sim_dt:.1f} Hz ({sim_dt * 1000:.3f} ms)"
            )

            # Create spline trajectory for smooth interpolation (position only)
            position_spline = SplineTrajectory(
                positions=target_positions,
                timestamps=sliced_timestamps,
                spline_type=SplineType.QUINTIC,  # C4 continuous for smooth acceleration
            )

            # Generate new timestamps at simulation rate
            num_sim_steps = int(np.ceil(trajectory_duration / sim_dt)) + 1
            sim_timestamps = np.linspace(0, trajectory_duration, num_sim_steps)

            # Resample positions using spline
            resampled_sequence = position_spline.evaluate_batch(sim_timestamps)
            resampled_positions = resampled_sequence.positions

            logger.info(
                f"Resampled: {len(sliced_timestamps)} → {len(sim_timestamps)} points "
                f"(duration: {trajectory_duration:.2f}s)"
            )

            # Use resampled data
            target_positions = resampled_positions
            timestamps = sim_timestamps
        else:
            logger.info(
                f"Trajectory sample rate matches simulation timestep "
                f"({trajectory_data.sample_rate:.1f} Hz), no resampling needed"
            )
            timestamps = sliced_timestamps

        # Store transformed/resampled target positions for simulation
        self._target_positions = target_positions
        self._sim_timestamps = timestamps

        # Initialize from trajectory start position if enabled
        initial_q = None
        if self.config.init_from_trajectory_start:
            initial_q = self._init_from_trajectory_start(target_positions[0])

        # Create and run pipeline
        logger.info("Computing controls via trajectory reproduction pipeline...")
        pipeline = TrajectoryReproductionPipeline(
            self.model,
            self.data,
            config=self.config.reproduction_config,
        )

        self._reproduction_result = pipeline.reproduce_trajectory(
            target_positions=target_positions,
            target_site=self.config.tracking_site,
            timestamps=timestamps,
            initial_q=initial_q,
        )

        # Initialize IK filtering stats
        ik_result = self._reproduction_result.ik_result
        total_points = len(timestamps)
        converged_mask = (
            ik_result.converged
            if isinstance(ik_result.converged, np.ndarray)
            else np.array([ik_result.converged])
        )

        # Determine which points to keep based on IK convergence and position error
        if self.config.skip_ik_failures:
            # Start with convergence mask
            valid_mask = converged_mask.copy()

            # Also check position error threshold if specified
            if self.config.ik_position_error_threshold is not None:
                # Get position errors (sum across all targets if multi-target)
                if ik_result.position_errors.ndim == 1:
                    pos_errors = ik_result.position_errors
                else:
                    pos_errors = np.max(ik_result.position_errors, axis=1)
                error_mask = pos_errors <= self.config.ik_position_error_threshold
                valid_mask = valid_mask & error_mask

            n_valid = np.sum(valid_mask)
            n_failed = total_points - n_valid

            if n_failed > 0:
                # Find contiguous valid segments
                failed_indices = np.where(~valid_mask)[0]

                # Log which points failed
                logger.warning(
                    f"IK failed for {n_failed}/{total_points} points "
                    f"({100 * n_failed / total_points:.1f}%). "
                    f"Filtering out failed points for simulation."
                )

                # Log sample of failed indices (first 10 and last 10)
                if len(failed_indices) <= 20:
                    failed_str = ", ".join(map(str, failed_indices))
                else:
                    first_10 = ", ".join(map(str, failed_indices[:10]))
                    last_10 = ", ".join(map(str, failed_indices[-10:]))
                    failed_str = f"{first_10}, ... , {last_10}"
                logger.info(f"Failed point indices: [{failed_str}]")

                # Get corresponding timestamps for failed points
                failed_times = timestamps[failed_indices]
                if len(failed_times) <= 10:
                    times_str = ", ".join(f"{t:.3f}s" for t in failed_times)
                else:
                    first_5 = ", ".join(f"{t:.3f}s" for t in failed_times[:5])
                    last_5 = ", ".join(f"{t:.3f}s" for t in failed_times[-5:])
                    times_str = f"{first_5}, ... , {last_5}"
                logger.info(f"Failed at times: [{times_str}]")

                # Store filtering stats
                self._ik_filtering_stats = {
                    "total_points": total_points,
                    "valid_points": int(n_valid),
                    "failed_points": int(n_failed),
                    "failure_rate": float(n_failed / total_points),
                    "failed_indices": failed_indices.tolist(),
                    "failed_timestamps": failed_times.tolist(),
                }

                # Filter all trajectory data to keep only valid points
                self._target_positions = self._target_positions[valid_mask]
                self._sim_timestamps = self._sim_timestamps[valid_mask]

                # Create filtered reproduction result
                # We need to rebuild the result with only valid points
                self._reproduction_result = self._filter_reproduction_result(
                    self._reproduction_result, valid_mask
                )

                logger.info(
                    f"Filtered trajectory: {n_valid} valid points remaining "
                    f"(duration: {self._sim_timestamps[-1]:.2f}s)"
                )
            else:
                self._ik_filtering_stats = {
                    "total_points": total_points,
                    "valid_points": total_points,
                    "failed_points": 0,
                    "failure_rate": 0.0,
                    "failed_indices": [],
                    "failed_timestamps": [],
                }
        else:
            # No filtering - just record stats
            n_failed = int(np.sum(~converged_mask))
            self._ik_filtering_stats = {
                "total_points": total_points,
                "valid_points": total_points,  # All points kept even if IK failed
                "failed_points": n_failed,
                "failure_rate": float(n_failed / total_points)
                if total_points > 0
                else 0.0,
                "failed_indices": np.where(~converged_mask)[0].tolist()
                if n_failed > 0
                else [],
                "failed_timestamps": timestamps[~converged_mask].tolist()
                if n_failed > 0
                else [],
                "filtering_disabled": True,
            }

        logger.info(
            f"IK converged: {self._reproduction_result.ik_result.all_converged}, "
            f"Max torque error: {self._reproduction_result.max_torque_error:.4f}"
        )

        return self._reproduction_result

    def _filter_reproduction_result(
        self,
        result: TrajectoryReproductionResult,
        valid_mask: NDArray[np.bool_],
    ) -> TrajectoryReproductionResult:
        """Filter reproduction result to keep only valid points.

        Args:
            result: Original reproduction result.
            valid_mask: Boolean mask of valid points to keep.

        Returns:
            New TrajectoryReproductionResult with only valid points.
        """
        from exoforge_control.inverse.inverse_dynamics_pipeline import ControlTrajectory
        from exoforge_control.inverse.inverse_kinematics import IKResult
        from exoforge_control.inverse.trajectory_reproduction_pipeline import (
            TrajectoryReproductionResult,
        )

        # Filter IK result
        ik = result.ik_result
        filtered_ik = IKResult(
            joint_positions=ik.joint_positions[valid_mask],
            position_errors=ik.position_errors[valid_mask]
            if ik.position_errors.ndim > 1
            else ik.position_errors,
            orientation_errors=ik.orientation_errors[valid_mask]
            if ik.orientation_errors.ndim > 1
            else ik.orientation_errors,
            converged=ik.converged[valid_mask]
            if isinstance(ik.converged, np.ndarray)
            else ik.converged,
            iterations=ik.iterations[valid_mask]
            if isinstance(ik.iterations, np.ndarray)
            else ik.iterations,
            joint_names=ik.joint_names,
            target_names=ik.target_names,
            joint_velocities=ik.joint_velocities[valid_mask]
            if ik.joint_velocities is not None
            else None,
            joint_accelerations=ik.joint_accelerations[valid_mask]
            if ik.joint_accelerations is not None
            else None,
        )

        # Filter control trajectory
        ctrl = result.control_trajectory
        num_points = len(valid_mask)

        # Handle residual_torques - only filter if it has the right shape
        if len(ctrl.residual_torques) == num_points:
            filtered_residual_torques = ctrl.residual_torques[valid_mask]
        else:
            filtered_residual_torques = ctrl.residual_torques

        # Handle feasibility - only filter if it has the right shape
        if len(ctrl.feasibility) == num_points:
            filtered_feasibility = ctrl.feasibility[valid_mask]
        else:
            filtered_feasibility = ctrl.feasibility

        filtered_ctrl = ControlTrajectory(
            timestamps=ctrl.timestamps[valid_mask],
            controls=ctrl.controls[valid_mask],
            actuator_forces=ctrl.actuator_forces[valid_mask],
            joint_torques=ctrl.joint_torques[valid_mask],
            actuator_names=ctrl.actuator_names,
            joint_names=ctrl.joint_names,
            dof_names=ctrl.dof_names,
            residual_torques=filtered_residual_torques,
            feasibility=filtered_feasibility,
            actuation_case=ctrl.actuation_case,
        )

        return TrajectoryReproductionResult(
            control_trajectory=filtered_ctrl,
            ik_result=filtered_ik,
            timestamps=result.timestamps[valid_mask],
            joint_velocities=result.joint_velocities[valid_mask],
            joint_accelerations=result.joint_accelerations[valid_mask],
            controllability=result.controllability,
        )

    def run_simulation(
        self,
        reproduction_result: TrajectoryReproductionResult | None = None,
        viewer_callback: Callable[[MjModel, MjData, int], None] | None = None,
    ) -> ValidationResults:
        """Run simulation with computed controls.

        Args:
            reproduction_result: Result from compute_controls(). If None,
                uses previously computed result.
            viewer_callback: Optional callback called each simulation step.
                Signature: (model, data, step_index) -> None.

        Returns:
            ValidationResults with actual positions and tracking errors.
        """
        import mujoco

        from exoforge_control.pid import (
            ControllerConfig,
            TrajectoryControlMode,
        )

        if reproduction_result is None:
            if self._reproduction_result is None:
                self.compute_controls()
            reproduction_result = self._reproduction_result

        # Get control trajectory
        controls = reproduction_result.control_trajectory.controls
        timestamps = reproduction_result.timestamps
        num_steps = len(timestamps)

        # Get target site ID
        site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, self.config.tracking_site
        )
        if site_id < 0:
            raise ValueError(f"Site '{self.config.tracking_site}' not found in model")

        # Initialize storage
        actual_positions = np.zeros((num_steps, 3))
        actual_joint_positions = np.zeros((num_steps, self.model.nq))
        tracking_errors = np.zeros(num_steps)

        # Setup controller based on mode
        controller_config: ControllerConfig = self.config.controller_config
        joint_pid: PIDController | None = None
        moment_matrix_pinv: np.ndarray | None = None

        if controller_config.mode != TrajectoryControlMode.FEEDFORWARD:
            # For muscle-actuated systems, we need joint-space PID that outputs
            # ctrl corrections via the moment arm matrix pseudoinverse.
            #
            # The mapping is:
            #   joint_torque = moment_matrix.T @ actuator_force
            #   actuator_force ≈ moment_matrix_pinv.T @ joint_torque_correction
            #
            # Since muscles can only pull (force <= 0), the ctrl correction
            # should be clipped to [0, 1] after combining with feedforward.

            from exoforge_control.pid.pid_controller import PIDController

            # Create joint-space PID (tracks nq joint positions)
            joint_pid = PIDController(
                num_joints=self.model.nq,
                gains=controller_config.pid_gains,
                control_limits=None,  # We'll clip the combined ctrl later
                joint_names=[
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                    for i in range(self.model.njnt)
                ],
            )

            # Compute initial moment matrix pseudoinverse for ctrl mapping
            # This maps joint torque corrections to actuator ctrl corrections
            # Note: The moment matrix changes with configuration, so we could
            # update this each timestep for better accuracy
            mujoco.mj_forward(self.model, self.data)
            # actuator_moment is (nu * nv) flattened, reshape to (nu, nv)
            moment_matrix = self.data.actuator_moment.reshape(
                self.model.nu, self.model.nv
            )
            # We need M^+ such that: ctrl_correction ≈ M^+ @ torque_correction
            # Since torque = M.T @ force, and ctrl ∝ force for muscles,
            # we use pinv(M.T) to go from torque to ctrl
            moment_matrix_pinv = np.linalg.pinv(moment_matrix.T)  # (nu, nv)

            logger.info(
                f"Joint-space PID initialized: tracking {self.model.nq} joints, "
                f"outputting {self.model.nu} ctrl corrections"
            )

        # Reset simulation to initial state
        mujoco.mj_resetData(self.model, self.data)

        # Set initial joint positions from IK result
        initial_qpos = reproduction_result.ik_result.joint_positions[0]
        self.data.qpos[:] = initial_qpos
        mujoco.mj_forward(self.model, self.data)

        # Run simulation
        logger.info(f"Running simulation for {num_steps} steps...")
        start_time = time.perf_counter()

        dt = self.model.opt.timestep
        sim_timestamps = []

        for i in range(num_steps):
            # Get feedforward control for this timestep
            ff_control = controls[i]

            # Apply control based on mode
            if controller_config.mode == TrajectoryControlMode.FEEDFORWARD:
                # Pure feedforward
                self.data.ctrl[:] = ff_control

            elif controller_config.mode == TrajectoryControlMode.FEEDFORWARD_PID:
                # Feedforward + joint-space PID feedback
                if joint_pid is not None and moment_matrix_pinv is not None:
                    # Get desired and actual joint positions
                    desired_qpos = reproduction_result.ik_result.joint_positions[i]
                    actual_qpos = self.data.qpos.copy()

                    # Compute joint velocity from data (for derivative term)
                    actual_qvel = self.data.qvel.copy()
                    # Get desired velocity from spline if available
                    desired_qvel = reproduction_result.joint_velocities[i]

                    # Compute PID output in joint torque space
                    pid_result = joint_pid.compute(
                        position_actual=actual_qpos,
                        position_desired=desired_qpos,
                        velocity_actual=actual_qvel,
                        velocity_desired=desired_qvel,
                        dt=dt,
                    )

                    # Map joint torque correction to ctrl correction
                    # pid_result.control is in "torque" units (from PD on joint error)
                    ctrl_correction = moment_matrix_pinv @ pid_result.control

                    # Combine feedforward + feedback and clip to [0, 1]
                    combined_ctrl = ff_control + ctrl_correction
                    self.data.ctrl[:] = np.clip(combined_ctrl, 0.0, 1.0)

            elif controller_config.mode == TrajectoryControlMode.CLOSED_LOOP_PID:
                # Pure PID (no feedforward)
                if joint_pid is not None and moment_matrix_pinv is not None:
                    desired_qpos = reproduction_result.ik_result.joint_positions[i]
                    actual_qpos = self.data.qpos.copy()
                    actual_qvel = self.data.qvel.copy()
                    desired_qvel = reproduction_result.joint_velocities[i]

                    pid_result = joint_pid.compute(
                        position_actual=actual_qpos,
                        position_desired=desired_qpos,
                        velocity_actual=actual_qvel,
                        velocity_desired=desired_qvel,
                        dt=dt,
                    )

                    ctrl_correction = moment_matrix_pinv @ pid_result.control
                    self.data.ctrl[:] = np.clip(ctrl_correction, 0.0, 1.0)

            # Step simulation
            mujoco.mj_step(self.model, self.data)

            # Record actual state
            actual_positions[i] = self.data.site_xpos[site_id].copy()
            actual_joint_positions[i] = self.data.qpos.copy()
            sim_timestamps.append(self.data.time)

            # Compute tracking error
            target_pos = self._target_positions[i]
            tracking_errors[i] = np.linalg.norm(actual_positions[i] - target_pos)

            # Call viewer callback if provided
            if viewer_callback is not None:
                viewer_callback(self.model, self.data, i)

        elapsed_time = time.perf_counter() - start_time
        simulated_time = timestamps[-1] - timestamps[0]

        timing_stats = {
            "elapsed_time": elapsed_time,
            "simulated_time": simulated_time,
            "realtime_factor": simulated_time / elapsed_time if elapsed_time > 0 else 0,
            "steps_per_second": num_steps / elapsed_time if elapsed_time > 0 else 0,
        }

        logger.info(
            f"Simulation complete: {elapsed_time:.2f}s elapsed, "
            f"{timing_stats['realtime_factor']:.1f}x realtime"
        )

        return ValidationResults(
            reproduction_result=reproduction_result,
            actual_positions=actual_positions,
            actual_joint_positions=actual_joint_positions,
            tracking_errors=tracking_errors,
            simulation_timestamps=np.array(sim_timestamps),
            target_positions=self._target_positions,
            timing_stats=timing_stats,
            config=self.config,
            ik_filtering_stats=self._ik_filtering_stats,
        )

    def run(
        self,
        viewer_callback: Callable[[MjModel, MjData, int], None] | None = None,
    ) -> ValidationResults:
        """Run complete validation pipeline.

        Convenience method that runs load_trajectory(), compute_controls(),
        and run_simulation() in sequence.

        Args:
            viewer_callback: Optional callback for each simulation step.

        Returns:
            ValidationResults with all metrics.
        """
        start_time = time.perf_counter()

        # Load trajectory
        t0 = time.perf_counter()
        self.load_trajectory()
        load_time = time.perf_counter() - t0

        # Compute controls
        t0 = time.perf_counter()
        self.compute_controls()
        compute_time = time.perf_counter() - t0

        # Run simulation
        t0 = time.perf_counter()
        results = self.run_simulation(viewer_callback=viewer_callback)
        sim_time = time.perf_counter() - t0

        # Update timing stats
        results.timing_stats.update(
            {
                "total_time": time.perf_counter() - start_time,
                "trajectory_load_time": load_time,
                "control_compute_time": compute_time,
                "simulation_time": sim_time,
            }
        )

        logger.info(
            f"Validation complete: "
            f"mean_error={results.mean_tracking_error:.4f}m, "
            f"max_error={results.max_tracking_error:.4f}m"
        )

        return results

    def run_with_visualization(
        self,
        visualize_metrics: bool = False,
    ) -> ValidationResults:
        """Run validation with MuJoCo viewer visualization.

        Uses SyncedSimulation for live visualization during simulation.

        Args:
            visualize_metrics: If True, also show metric visualization windows.

        Returns:
            ValidationResults with all metrics.
        """
        import mujoco
        import mujoco.viewer

        # First compute controls
        self.load_trajectory()
        reproduction_result = self.compute_controls()

        controls = reproduction_result.control_trajectory.controls
        num_steps = len(controls)

        # Get target site ID
        site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, self.config.tracking_site
        )

        # Storage
        actual_positions = np.zeros((num_steps, 3))
        actual_joint_positions = np.zeros((num_steps, self.model.nq))
        tracking_errors = np.zeros(num_steps)
        sim_timestamps = []

        # Reset simulation
        mujoco.mj_resetData(self.model, self.data)
        initial_qpos = reproduction_result.ik_result.joint_positions[0]
        self.data.qpos[:] = initial_qpos
        mujoco.mj_forward(self.model, self.data)

        step_index = [0]  # Mutable container for closure
        last_wall_time = [time.perf_counter()]

        def step_callback() -> None:
            """Callback executed each simulation step."""
            i = step_index[0]
            if i >= num_steps:
                return

            # Apply feedforward control
            self.data.ctrl[:] = controls[i]

            # Step physics FIRST so controls take effect
            mujoco.mj_step(self.model, self.data)

            # THEN record state after physics step
            actual_positions[i] = self.data.site_xpos[site_id].copy()
            actual_joint_positions[i] = self.data.qpos.copy()
            sim_timestamps.append(self.data.time)

            # Compute tracking error
            target_pos = self._target_positions[i]
            tracking_errors[i] = np.linalg.norm(actual_positions[i] - target_pos)

            step_index[0] += 1

        # Get timing parameters
        sim_config = self.config.simulation_config
        dt = self.model.opt.timestep
        realtime_factor = sim_config.realtime_factor if sim_config else 1.0

        # Run with viewer
        logger.info(f"Running visualization for {num_steps} steps...")
        start_time = time.perf_counter()

        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running() and step_index[0] < num_steps:
                # Time at start of this iteration
                wall_time = time.perf_counter()
                
                step_callback()
                viewer.sync()
                
                # Timing control for realtime playback
                elapsed = time.perf_counter() - wall_time
                target_dt = dt / realtime_factor
                sleep_time = target_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        elapsed_time = time.perf_counter() - start_time
        timestamps = reproduction_result.timestamps
        simulated_time = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0

        timing_stats = {
            "elapsed_time": elapsed_time,
            "simulated_time": simulated_time,
            "realtime_factor": simulated_time / elapsed_time if elapsed_time > 0 else 0,
        }

        return ValidationResults(
            reproduction_result=reproduction_result,
            actual_positions=actual_positions,
            actual_joint_positions=actual_joint_positions,
            tracking_errors=tracking_errors,
            simulation_timestamps=np.array(sim_timestamps),
            target_positions=self._target_positions,
            timing_stats=timing_stats,
            config=self.config,
            ik_filtering_stats=self._ik_filtering_stats,
        )
