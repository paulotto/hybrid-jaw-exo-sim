#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Trajectory Reproduction Validation CLI.

Command-line interface for validating trajectory reproduction pipeline
with MuJoCo muscle-driven models.

Usage:
    # Basic validation with feedforward control
    exoforge-validate-reproduction \\
        --model jaw_model_rigid.xml \\
        --trajectory jaw_motion.h5 \\
        --site incisal_point

    # With YAML config file
    exoforge-validate-reproduction --config validation_config.yaml

    # With visualization
    exoforge-validate-reproduction \\
        --model jaw_model_rigid.xml \\
        --trajectory jaw_motion.h5 \\
        --site incisal_point \\
        --visualize

    # With PID feedback control
    exoforge-validate-reproduction \\
        --model jaw_model_rigid.xml \\
        --trajectory jaw_motion.h5 \\
        --site incisal_point \\
        --controller-mode feedforward_pid \\
        --kp 100 --ki 10 --kd 20

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from exoforge_evaluation.core.trajectory_reproduction import ValidationResults

logger = logging.getLogger(__name__)


# =============================================================================
# Programmatic API (Full Parameter Control)
# =============================================================================


def validate_trajectory_reproduction(
    # Required paths
    model_path: Path | str,
    trajectory_path: Path | str,
    tracking_site: str,
    # Trajectory settings
    trajectory_group: str | None = None,
    unit_conversion: float = 1.0,
    coordinate_transform: tuple[int, int, int] | None = None,
    trajectory_offset: tuple[float, float, float] | None = None,
    trajectory_start_time: float | None = None,
    trajectory_end_time: float | None = None,
    # IK settings
    ik_algorithm: str = "DLS",
    ik_max_iterations: int = 100,
    ik_tolerance: float = 1e-4,
    ik_orientation_tolerance: float = 1e-3,
    ik_damping: float = 1e-4,
    ik_svd_threshold: float = 1e-3,
    ik_step_scale: float = 1.0,
    ik_line_search: bool = True,
    ik_track_best: bool = True,
    ik_null_space_scale: float = 0.1,
    # IK failure handling
    skip_ik_failures: bool = True,
    ik_position_error_threshold: float | None = None,
    # Force distribution settings
    distributor_type: str = "static_optimization",
    actuator_weights: dict[str, float] | NDArray[np.floating] | None = None,
    torque_weights: dict[str, float] | None = None,
    max_isometric_forces: NDArray[np.floating] | None = None,
    regularization: float = 1e-8,
    clamp_negative_forces: bool = False,
    use_soft_constraints: bool = False,
    # Solver settings for QP/static_optimization distributors
    solver_max_iterations: int = 10000,
    solver_tolerance: float = 1e-6,
    solver_verbose: bool = False,
    # Symmetry settings
    enable_symmetry: bool = False,
    symmetry_pairs: list[tuple[str, str]] | None = None,
    symmetry_mode: str = "average",
    # Controller settings
    controller_mode: str = "feedforward",
    kp: float = 100.0,
    ki: float = 10.0,
    kd: float = 20.0,
    anti_windup_limit: float = 10.0,
    control_timestep: float | None = None,
    # Simulation settings
    viz_fps: float = 30.0,
    max_steps: int | None = None,
    max_duration: float | None = None,
    realtime_factor: float = 1.0,
    # Recording settings
    record_path: Path | str | None = None,
    record_fps: int = 30,
    record_resolution: tuple[int, int] = (640, 480),
    # Execution settings
    auto_extract_actuator_limits: bool = True,
    visualize: bool = False,
    verbose: bool = False,
    # Pipeline initialization and testing options
    init_from_trajectory_start: bool = True,
    use_direct_actuators: bool = False,
    diagnostic_mode: bool = False,
) -> "ValidationResults":
    """Validate trajectory reproduction with full parameter control.

    This function exposes all configurable parameters of the trajectory
    reproduction pipeline for programmatic use without CLI parsing overhead.

    Args:
        model_path: Path to MuJoCo XML model file.
        trajectory_path: Path to H5 trajectory file.
        tracking_site: MuJoCo site name to track (e.g., 'incisal_point').

        trajectory_group: Group name within H5 file (None for first group).
        unit_conversion: Scale factor for trajectory translations (default: 1.0).
        coordinate_transform: Axis remapping as (i, j, k) where model coords are
            trajectory[i], trajectory[j], trajectory[k]. E.g., (2, 0, 1) maps
            trajectory (X,Y,Z) to model (Z,X,Y).

        ik_algorithm: IK algorithm ('DLS', 'SDLS', 'SVD_SMOOTH', 'LBFGSB').
        ik_max_iterations: Maximum IK iterations per solve.
        ik_tolerance: Position error tolerance for convergence (meters).
        ik_orientation_tolerance: Orientation error tolerance (radians).
        ik_damping: Damping factor λ for DLS algorithm.
        ik_svd_threshold: Activation threshold for SVD_SMOOTH algorithm.
        ik_step_scale: Joint update scale factor.
        ik_line_search: Enable automatic line search to prevent overshooting.
        ik_track_best: Track best solution during iteration.
        ik_null_space_scale: Scale factor for null-space component.

        distributor_type: Force distributor type:
            'pseudo_inverse' - Direct pseudo-inverse (fast, no constraints)
            'qp' - Quadratic program (force limits)
            'static_optimization' - Static optimization (muscles, activation limits)
        actuator_weights: Weights for actuator force penalization.
        torque_weights: DOF prioritization weights for under-actuated systems.
        max_isometric_forces: Maximum forces for muscle actuators.
        regularization: Numerical regularization for pseudo-inverse solver.
        clamp_negative_forces: Clamp negative forces to zero (pseudo_inverse only).
            Useful for muscle models where negative forces are non-physical.
        use_soft_constraints: Use soft torque constraints instead of hard equality
            constraints (QP/static_optimization only). Recommended for muscle systems
            where exact torque matching may be infeasible due to force bounds.
        solver_max_iterations: Maximum QP solver iterations (QP/static_optimization).
        solver_tolerance: Solver convergence tolerance (QP/static_optimization).
        solver_verbose: Enable verbose output from QP solver for debugging.

        enable_symmetry: Enforce bilateral actuator symmetry.
        symmetry_pairs: Bilateral actuator pairs as (left_name, right_name) tuples.
        symmetry_mode: How to combine paired forces ('average', 'max', 'min').

        controller_mode: Control mode:
            'feedforward' - Pure feedforward (no feedback)
            'feedforward_pid' - Feedforward + PID feedback
            'closed_loop_pid' - Pure PID feedback (no feedforward)
        kp: Proportional gain for PID modes.
        ki: Integral gain for PID modes.
        kd: Derivative gain for PID modes.
        anti_windup_limit: Maximum integral term magnitude.
        control_timestep: Control update timestep (None for model timestep).

        viz_fps: Visualization update rate (frames per second).
        max_steps: Maximum simulation steps (None for unlimited).
        max_duration: Maximum simulation duration in seconds (None for full trajectory).
        realtime_factor: Target wall-clock to simulation time ratio.

        record_path: Path to save video recording (None to disable).
        record_fps: Recording frame rate.
        record_resolution: Recording resolution (width, height).

        auto_extract_actuator_limits: Auto-extract actuator force limits from model.
        visualize: Show MuJoCo viewer during simulation.
        verbose: Enable verbose logging.

    Returns:
        ValidationResults containing tracking errors, timing stats, and diagnostics.

    Example:
        >>> # Basic feedforward validation
        >>> results = validate_trajectory_reproduction(
        ...     model_path="jaw_model_rigid.xml",
        ...     trajectory_path="jaw_motion.h5",
        ...     tracking_site="incisal_point",
        ... )
        >>> print(f"Mean error: {results.mean_tracking_error * 1000:.2f} mm")

        >>> # Full control with custom IK and force distribution
        >>> results = validate_trajectory_reproduction(
        ...     model_path="jaw_model_rigid.xml",
        ...     trajectory_path="jaw_motion.h5",
        ...     tracking_site="incisal_point",
        ...     trajectory_group="T_model_origin_mand_landmark_t_smooth",
        ...     unit_conversion=1.0,  # Already in meters
        ...     coordinate_transform=(2, 0, 1),  # Remap axes
        ...     # IK settings
        ...     ik_algorithm="LBFGSB",
        ...     ik_max_iterations=200,
        ...     ik_tolerance=1e-5,
        ...     # Force distribution
        ...     distributor_type="pseudo_inverse",
        ...     regularization=1e-6,
        ...     # Controller
        ...     controller_mode="feedforward_pid",
        ...     kp=150.0,
        ...     ki=15.0,
        ...     kd=30.0,
        ...     # Simulation
        ...     max_duration=10.0,
        ...     visualize=True,
        ... )

        >>> # With video recording
        >>> results = validate_trajectory_reproduction(
        ...     model_path="robot.xml",
        ...     trajectory_path="motion.h5",
        ...     tracking_site="end_effector",
        ...     distributor_type="qp",
        ...     record_path="validation.mp4",
        ...     record_fps=60,
        ...     record_resolution=(1920, 1080),
        ... )
    """
    # Setup logging
    if verbose:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )

    # Import dependencies
    from exoforge_control.inverse import (
        DistributorType,
        IKAlgorithm,
        IKConfig,
        SymmetryMode,
        TorqueWeights,
        TrajectoryReproductionConfig,
    )
    from exoforge_control.pid import (
        ControllerConfig,
        PIDConfig,
        TrajectoryControlMode,
    )
    from exoforge_evaluation.core.trajectory_reproduction import (
        TrajectoryReproductionValidator,
        ValidationConfig,
    )
    from exoforge_evaluation.visualization import SimulationConfig

    # Build IK config
    algorithm_map = {
        "DLS": IKAlgorithm.DLS,
        "SDLS": IKAlgorithm.SDLS,
        "SVD_SMOOTH": IKAlgorithm.SVD_SMOOTH,
        "LBFGSB": IKAlgorithm.LBFGSB,
    }
    ik_config = IKConfig(
        algorithm=algorithm_map.get(ik_algorithm.upper(), IKAlgorithm.DLS),
        max_iterations=ik_max_iterations,
        tolerance=ik_tolerance,
        orientation_tolerance=ik_orientation_tolerance,
        damping=ik_damping,
        svd_threshold=ik_svd_threshold,
        step_scale=ik_step_scale,
        line_search=ik_line_search,
        track_best=ik_track_best,
        null_space_scale=ik_null_space_scale,
    )

    # Build distributor config
    distributor_map = {
        "pseudo_inverse": DistributorType.PSEUDO_INVERSE,
        "qp": DistributorType.QUADRATIC_PROGRAM,
        "static_optimization": DistributorType.STATIC_OPTIMIZATION,
    }
    symmetry_mode_map = {
        "average": SymmetryMode.AVERAGE,
        "max": SymmetryMode.MAX,
        "min": SymmetryMode.MIN,
        "left": SymmetryMode.LEFT,
        "right": SymmetryMode.RIGHT,
    }

    # Convert torque_weights dict to TorqueWeights if provided
    torque_weights_obj = None
    if torque_weights is not None:
        torque_weights_obj = TorqueWeights.from_dict(torque_weights)

    reproduction_config = TrajectoryReproductionConfig(
        ik_config=ik_config,
        distributor_type=distributor_map.get(
            distributor_type.lower(), DistributorType.PSEUDO_INVERSE
        ),
        clamp_negative_forces=clamp_negative_forces,
        use_soft_constraints=use_soft_constraints,
        solver_max_iterations=solver_max_iterations,
        solver_tolerance=solver_tolerance,
        solver_verbose=solver_verbose,
        actuator_weights=actuator_weights,
        torque_weights=torque_weights_obj,
        max_isometric_forces=max_isometric_forces,
        regularization=regularization,
        enable_symmetry=enable_symmetry,
        symmetry_pairs=symmetry_pairs,
        symmetry_mode=symmetry_mode_map.get(
            symmetry_mode.lower(), SymmetryMode.AVERAGE
        ),
        analyze_controllability=False,  # TODO: expose as parameter
    )

    # Build controller config
    mode_map = {
        "feedforward": TrajectoryControlMode.FEEDFORWARD,
        "feedforward_pid": TrajectoryControlMode.FEEDFORWARD_PID,
        "closed_loop_pid": TrajectoryControlMode.CLOSED_LOOP_PID,
    }
    ctrl_mode = mode_map.get(controller_mode.lower(), TrajectoryControlMode.FEEDFORWARD)

    if ctrl_mode != TrajectoryControlMode.FEEDFORWARD:
        ctrl_config = ControllerConfig(
            mode=ctrl_mode,
            pid_config=PIDConfig(
                kp=kp, ki=ki, kd=kd, anti_windup_limit=anti_windup_limit
            ),
            control_timestep=control_timestep,
        )
    else:
        ctrl_config = ControllerConfig.feedforward_only()
        if control_timestep is not None:
            ctrl_config.control_timestep = control_timestep

    # Build simulation config
    sim_config = SimulationConfig(
        viz_fps=viz_fps,
        max_steps=max_steps,
        max_duration=max_duration,
        realtime_factor=realtime_factor,
        record_path=Path(record_path) if record_path else None,
        record_fps=record_fps,
        record_resolution=record_resolution,
    )

    # Build validation config
    config = ValidationConfig(
        model_path=Path(model_path),
        trajectory_path=Path(trajectory_path),
        tracking_site=tracking_site,
        trajectory_group=trajectory_group,
        unit_conversion=unit_conversion,
        coordinate_transform=coordinate_transform,
        trajectory_offset=trajectory_offset,
        trajectory_start_time=trajectory_start_time,
        trajectory_end_time=trajectory_end_time,
        skip_ik_failures=skip_ik_failures,
        ik_position_error_threshold=ik_position_error_threshold,
        init_from_trajectory_start=init_from_trajectory_start,
        use_direct_actuators=use_direct_actuators,
        diagnostic_mode=diagnostic_mode,
        reproduction_config=reproduction_config,
        simulation_config=sim_config,
        controller_config=ctrl_config,
        auto_extract_actuator_limits=auto_extract_actuator_limits,
    )

    # Create validator and run
    validator = TrajectoryReproductionValidator(config)

    if visualize:
        results = validator.run_with_visualization()
    else:
        results = validator.run()

    return results


def test_validate_trajectory_reproduction():
    """Example showing all available parameters with typical values.

    Uses repo-relative paths via ``_repo_paths`` (override with
    ``HYBRID_JAW_EXO_SIM_ROOT``). Prefer the CLI (``main`` / argparse) for
    production runs — model and trajectory are required there.
    """
    from exoforge_evaluation.scripts._repo_paths import data_jaw, mjcf_jaw

    model_path = mjcf_jaw() / "jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml"
    trajectory_path = data_jaw() / "jaw_motion_pm_sub.h5"

    results = validate_trajectory_reproduction(
        # Required paths (repo-relative defaults for local development)
        model_path=str(model_path),
        trajectory_path=str(trajectory_path),
        tracking_site="_incisal_point",
        # Trajectory settings
        trajectory_group="T_model_origin_mand_landmark_t_smooth",
        unit_conversion=1.0,  # 1.0 for meters, 0.001 for mm->m
        coordinate_transform=None,  # (2, 0, 1),  # Remap axes if needed
        trajectory_offset=None,  # (x, y, z) offset in meters (None = no offset)
        trajectory_start_time=None,  # Start time in seconds (None = beginning)
        trajectory_end_time=10.0,  # End time in seconds (None = end of trajectory)
        # IK settings
        ik_algorithm="DLS",  # Options: "DLS", "SDLS", "SVD_SMOOTH", "LBFGSB"
        ik_max_iterations=500,
        ik_tolerance=1e-3,
        ik_orientation_tolerance=1e-3,
        ik_damping=1e-4,
        ik_svd_threshold=1e-3,
        ik_step_scale=1.0,
        ik_line_search=True,
        ik_track_best=True,
        ik_null_space_scale=0.1,
        # IK failure handling
        skip_ik_failures=True,  # Remove trajectory points where IK fails
        ik_position_error_threshold=None,  # Additional error threshold (None = use IK tolerance)
        # Force distribution settings
        distributor_type="pseudo_inverse",  # Options: "pseudo_inverse", "qp", "static_optimization"
        actuator_weights=None,  # Optional dict or array of weights
        torque_weights=None,  # Optional dict for DOF prioritization
        max_isometric_forces=None,  # Auto-extracted if auto_extract_actuator_limits=True
        regularization=1e-8,
        clamp_negative_forces=True,
        use_soft_constraints=True,
        # Solver settings for QP/static_optimization distributors
        solver_max_iterations=int(1e3),
        solver_tolerance=1e-6,
        solver_verbose=True,
        # Symmetry settings
        enable_symmetry=False,
        symmetry_pairs=None,  # e.g., [("muscle_L", "muscle_R")]
        symmetry_mode="average",  # Options: "average", "max", "min", "left", "right"
        # Controller settings
        controller_mode="feedforward",  # Options: "feedforward", "feedforward_pid", "closed_loop_pid"
        kp=100.0,
        ki=10.0,
        kd=20.0,
        anti_windup_limit=10.0,
        control_timestep=None,  # None uses model timestep
        # Simulation settings
        viz_fps=30.0,
        max_steps=None,
        max_duration=None,  # Full trajectory duration
        realtime_factor=1.0,  # Slow down to 0.5x for better observation
        # Recording settings
        record_path=None,  # Set to "output.mp4" to record
        record_fps=30,
        record_resolution=(640, 480),
        # Execution settings
        auto_extract_actuator_limits=True,
        visualize=True,  # Enable visualization to debug motion
        verbose=True,
        # Pipeline initialization and testing options
        init_from_trajectory_start=True,  # Initialize model to first trajectory point
        use_direct_actuators=False,  # Bypass muscle dynamics (for testing)
        diagnostic_mode=True,  # Enable step-by-step validation
    )
    
    print('='*60)
    print('RESULTS')
    print('='*60)
    print(f'Mean tracking error: {results.mean_tracking_error * 1000:.2f} mm')
    print(f'Max tracking error: {results.max_tracking_error * 1000:.2f} mm')

    # Print IK filtering stats
    if results.ik_filtering_stats:
        stats = results.ik_filtering_stats
        print("\n" + "-" * 60)
        print("IK Filtering Statistics:")
        print(f"  Total points: {stats.get('total_points', 0)}")
        print(f"  Valid points: {stats.get('valid_points', 0)}")
        print(f"  Failed points: {stats.get('failed_points', 0)}")
        print(f"  Failure rate: {stats.get('failure_rate', 0) * 100:.1f}%")
        print("-" * 60)


# =============================================================================
# CLI Interface
# =============================================================================


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        args: Command-line arguments (None for sys.argv).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="exoforge-validate-reproduction",
        description="Validate trajectory reproduction pipeline with MuJoCo models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic feedforward validation
    exoforge-validate-reproduction -m model.xml -t trajectory.h5 -s site_name

    # With YAML config
    exoforge-validate-reproduction --config config.yaml

    # With visualization and output
    exoforge-validate-reproduction -m model.xml -t traj.h5 -s site -v -o results.json
        """,
    )

    # Config file option (mutually exclusive with direct args)
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        help="Path to YAML configuration file. If provided, other options are ignored.",
    )

    # Required arguments (if no config file)
    parser.add_argument(
        "--model",
        "-m",
        type=Path,
        help="Path to MuJoCo XML model file.",
    )
    parser.add_argument(
        "--trajectory",
        "-t",
        type=Path,
        help="Path to H5 trajectory file.",
    )
    parser.add_argument(
        "--site",
        "-s",
        type=str,
        help="MuJoCo site name to track (e.g., 'incisal_point').",
    )

    # Optional trajectory settings
    parser.add_argument(
        "--trajectory-group",
        type=str,
        default=None,
        help="Group name within H5 file (default: first group).",
    )
    parser.add_argument(
        "--unit-conversion",
        type=float,
        default=1.0,
        help="Scale factor for trajectory translations (default: 1.0 for no scaling).",
    )
    parser.add_argument(
        "--coordinate-transform",
        type=str,
        default=None,
        help=(
            "Axis remapping as comma-separated indices, e.g., '2,0,1' maps "
            "trajectory (X,Y,Z) to model (Z,X,Y). For jaw tracking data use '2,0,1'."
        ),
    )
    parser.add_argument(
        "--offset",
        type=str,
        default=None,
        help=(
            "Position offset as comma-separated values in meters, e.g., '0.0,0.0,0.1'. "
            "Applied to all trajectory points after coordinate transformation."
        ),
    )
    parser.add_argument(
        "--start-time",
        type=float,
        default=None,
        help="Start time in seconds to use from trajectory (default: beginning).",
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=None,
        help="End time in seconds to use from trajectory (default: end).",
    )

    # IK failure handling
    parser.add_argument(
        "--skip-ik-failures",
        action="store_true",
        default=True,
        help="Skip trajectory points where IK fails to converge (default: True).",
    )
    parser.add_argument(
        "--no-skip-ik-failures",
        action="store_false",
        dest="skip_ik_failures",
        help="Keep all trajectory points even if IK fails (for debugging).",
    )
    parser.add_argument(
        "--ik-error-threshold",
        type=float,
        default=None,
        help="Maximum IK position error to accept (meters). Points exceeding this are skipped.",
    )

    # Controller settings
    parser.add_argument(
        "--controller-mode",
        type=str,
        choices=["feedforward", "feedforward_pid", "closed_loop_pid"],
        default="feedforward",
        help="Control mode (default: feedforward).",
    )
    parser.add_argument(
        "--kp",
        type=float,
        default=100.0,
        help="Proportional gain for PID modes (default: 100.0).",
    )
    parser.add_argument(
        "--ki",
        type=float,
        default=10.0,
        help="Integral gain for PID modes (default: 10.0).",
    )
    parser.add_argument(
        "--kd",
        type=float,
        default=20.0,
        help="Derivative gain for PID modes (default: 20.0).",
    )

    # Distributor settings
    parser.add_argument(
        "--distributor",
        type=str,
        choices=["pseudo_inverse", "qp", "static_optimization"],
        default="static_optimization",
        help="Force distributor type (default: static_optimization for muscles).",
    )
    parser.add_argument(
        "--clamp-negative-forces",
        action="store_true",
        help="Clamp negative forces to zero (pseudo_inverse only). For muscle models.",
    )
    parser.add_argument(
        "--use-soft-constraints",
        action="store_true",
        help=(
            "Use soft torque constraints instead of hard equality constraints "
            "(QP/static_optimization). Recommended for muscle systems where "
            "exact torque matching may be infeasible due to force bounds."
        ),
    )

    # Simulation settings
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Maximum simulation duration in seconds (default: full trajectory).",
    )

    # Visualization and output
    parser.add_argument(
        "--visualize",
        "-v",
        action="store_true",
        help="Show MuJoCo viewer during simulation.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output path for results JSON file.",
    )

    # Logging
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress non-error output.",
    )

    return parser.parse_args(args)


def main(args: list[str] | None = None) -> int:
    """Main entry point for CLI.

    Args:
        args: Command-line arguments (None for sys.argv).

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    parsed = parse_args(args)

    # Setup logging
    if parsed.quiet:
        log_level = logging.ERROR
    elif parsed.verbose:
        log_level = logging.DEBUG
    else:
        log_level = logging.INFO

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    try:
        # Import here to avoid slow startup for --help
        from exoforge_control.inverse import (
            DistributorType,
            TrajectoryReproductionConfig,
        )
        from exoforge_control.pid import (
            ControllerConfig,
            PIDConfig,
            TrajectoryControlMode,
        )
        from exoforge_evaluation.core.trajectory_reproduction import (
            TrajectoryReproductionValidator,
            ValidationConfig,
        )
        from exoforge_evaluation.visualization import SimulationConfig

        # Build config
        if parsed.config is not None:
            # Load from YAML
            config = ValidationConfig.from_yaml(parsed.config)
            logger.info(f"Loaded config from {parsed.config}")
        else:
            # Build from CLI arguments
            if not all([parsed.model, parsed.trajectory, parsed.site]):
                logger.error(
                    "Either --config or all of --model, --trajectory, --site required"
                )
                return 1

            # Map distributor string to enum
            distributor_map = {
                "pseudo_inverse": DistributorType.PSEUDO_INVERSE,
                "qp": DistributorType.QUADRATIC_PROGRAM,
                "static_optimization": DistributorType.STATIC_OPTIMIZATION,
            }

            # Map controller mode string to enum
            mode_map = {
                "feedforward": TrajectoryControlMode.FEEDFORWARD,
                "feedforward_pid": TrajectoryControlMode.FEEDFORWARD_PID,
                "closed_loop_pid": TrajectoryControlMode.CLOSED_LOOP_PID,
            }

            # Build controller config
            controller_mode = mode_map[parsed.controller_mode]
            if controller_mode != TrajectoryControlMode.FEEDFORWARD:
                controller_config = ControllerConfig(
                    mode=controller_mode,
                    pid_config=PIDConfig(kp=parsed.kp, ki=parsed.ki, kd=parsed.kd),
                )
            else:
                controller_config = ControllerConfig.feedforward_only()

            # Parse coordinate transform if specified
            coord_transform = None
            if parsed.coordinate_transform:
                coord_transform = tuple(
                    int(x.strip()) for x in parsed.coordinate_transform.split(",")
                )
                if len(coord_transform) != 3:
                    raise ValueError(
                        f"coordinate-transform must have 3 values, got {len(coord_transform)}"
                    )

            # Parse offset if specified
            traj_offset = None
            if parsed.offset:
                traj_offset = tuple(float(x.strip()) for x in parsed.offset.split(","))
                if len(traj_offset) != 3:
                    raise ValueError(
                        f"offset must have 3 values, got {len(traj_offset)}"
                    )

            config = ValidationConfig(
                model_path=parsed.model,
                trajectory_path=parsed.trajectory,
                tracking_site=parsed.site,
                trajectory_group=parsed.trajectory_group,
                unit_conversion=parsed.unit_conversion,
                coordinate_transform=coord_transform,
                trajectory_offset=traj_offset,
                trajectory_start_time=parsed.start_time,
                trajectory_end_time=parsed.end_time,
                skip_ik_failures=parsed.skip_ik_failures,
                ik_position_error_threshold=parsed.ik_error_threshold,
                reproduction_config=TrajectoryReproductionConfig(
                    distributor_type=distributor_map[parsed.distributor],
                    clamp_negative_forces=parsed.clamp_negative_forces,
                    use_soft_constraints=parsed.use_soft_constraints,
                ),
                simulation_config=SimulationConfig(
                    max_duration=parsed.max_duration,
                ),
                controller_config=controller_config,
            )

        # Create validator
        validator = TrajectoryReproductionValidator(config)

        # Run validation
        if parsed.visualize:
            results = validator.run_with_visualization()
        else:
            results = validator.run()

        # Print summary
        print("\n" + "=" * 60)
        print("Trajectory Reproduction Validation Results")
        print("=" * 60)
        print(f"Model: {config.model_path}")
        print(f"Trajectory: {config.trajectory_path}")
        print(f"Target site: {config.tracking_site}")
        print(f"Controller mode: {config.controller_config.mode.name}")
        print("-" * 60)

        # IK filtering stats
        stats = results.ik_filtering_stats
        if stats:
            print("IK Results:")
            print(f"  Total trajectory points: {stats.get('total_points', 0)}")
            print(f"  Valid points (IK converged): {stats.get('valid_points', 0)}")
            n_failed = stats.get("failed_points", 0)
            if n_failed > 0:
                pct = stats.get("failure_rate", 0) * 100
                print(f"  Failed points (filtered): {n_failed} ({pct:.1f}%)")
            print(
                f"  All IK converged: {results.reproduction_result.ik_result.all_converged}"
            )
        else:
            print(
                f"IK converged: {results.reproduction_result.ik_result.all_converged}"
            )

        print("-" * 60)
        print("Tracking Results:")
        print(f"  Mean tracking error: {results.mean_tracking_error * 1000:.2f} mm")
        print(f"  Max tracking error: {results.max_tracking_error * 1000:.2f} mm")
        print(f"  RMS tracking error: {results.rms_tracking_error * 1000:.2f} mm")
        print("-" * 60)
        print("Timing:")
        print(
            f"  Simulated time: {results.timing_stats.get('simulated_time', 0):.2f} s"
        )
        print(f"  Wall-clock time: {results.timing_stats.get('elapsed_time', 0):.2f} s")
        print(
            f"  Realtime factor: {results.timing_stats.get('realtime_factor', 0):.1f}x"
        )
        print("=" * 60)

        # Save results if requested
        if parsed.output is not None:
            results.to_json(parsed.output)
            print(f"\nResults saved to: {parsed.output}")

        return 0 if results.is_successful else 1

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1
    except ImportError as e:
        logger.error(f"Import error: {e}")
        logger.error("Make sure all dependencies are installed")
        return 1
    except Exception as e:
        logger.exception(f"Validation failed: {e}")
        return 1


if __name__ == "__main__":
    import sys

    # CLI requires --model / --trajectory (or --config). For a local smoke test
    # with repo defaults, call test_validate_trajectory_reproduction() instead.
    sys.exit(main())
