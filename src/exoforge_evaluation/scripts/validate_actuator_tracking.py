#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Actuator Length Tracking Validation Script.

Validates the actuator length tracking approach for trajectory reproduction:
1. Generate actuator length references from Cartesian trajectory (offline)
2. Track references with PID control (online simulation)
3. Compute and report tracking metrics

This approach bypasses inverse dynamics by directly controlling actuator lengths,
providing a simpler and more robust alternative for trajectory reproduction.

Usage:
    # Generate references and run tracking
    python validate_actuator_tracking.py \\
        --model jaw_model_rigid.xml \\
        --trajectory jaw_motion.h5 \\
        --site incisal_point \\
        --visualize

    # With custom PID gains
    python validate_actuator_tracking.py \\
        --model jaw_model_rigid.xml \\
        --trajectory jaw_motion.h5 \\
        --site incisal_point \\
        --kp 50 --ki 5 --kd 10

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import mujoco
import mujoco.viewer
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from exoforge_control.tracking import (
        ActuatorLengthReference,
        ActuatorLengthTracker,
        TrackingResult,
    )

from exoforge_control.pid import PIDConfig
from exoforge_control.tracking import (
    IKFailureStrategy,
    ReferenceGeneratorConfig,
    TrackerConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class ValidationConfig:
    """Configuration for actuator tracking validation.

    Composes existing configuration classes to avoid duplication:
    - Uses ReferenceGeneratorConfig for IK and trajectory settings
    - Uses TrackerConfig for tracker and PID controller settings

    Attributes:
        model_path: Path to MuJoCo XML model file.
        trajectory_path: Path to H5 trajectory file. Can be None if loading
            reference from reference_input_path.
        tracking_site: MuJoCo site name to track (e.g., "incisal_point").
        reference_config: Configuration for reference generation (IK settings,
            trajectory filtering, failure handling). If None, uses defaults.
        tracker_config: Configuration for actuator length tracker (PID settings,
            interpolation, history recording). If None, uses defaults.
        max_duration: Maximum simulation duration in seconds. If None, uses
            full trajectory duration.
        realtime_factor: Simulation speed factor (1.0 = realtime, 0 = fast as possible).
        reference_input_path: Path to load pre-generated reference H5 file. If provided,
            skips reference generation and loads from this file instead.
        reference_output_path: Path to save generated reference H5 file. If None,
            reference is not saved.
        results_output_path: Path to save validation results. If None, not saved.
        visualize: Show MuJoCo viewer during simulation.
        verbose: Enable verbose logging output.

    Example:
        >>> # Using defaults
        >>> config = ValidationConfig(
        ...     model_path=Path("jaw_model.xml"),
        ...     trajectory_path=Path("jaw_motion.h5"),
        ...     tracking_site="incisal_point",
        ... )
        >>>
        >>> # Load pre-generated reference
        >>> config = ValidationConfig(
        ...     model_path=Path("jaw_model.xml"),
        ...     trajectory_path=None,  # Not needed when loading reference
        ...     tracking_site="incisal_point",
        ...     reference_input_path=Path("saved_reference.h5"),
        ... )
        >>>
        >>> # With custom configurations
        >>> config = ValidationConfig(
        ...     model_path=Path("jaw_model.xml"),
        ...     trajectory_path=Path("jaw_motion.h5"),
        ...     tracking_site="incisal_point",
        ...     reference_config=ReferenceGeneratorConfig(
        ...         ik_tolerance=1e-3,
        ...         ik_failure_strategy=IKFailureStrategy.INTERPOLATE,
        ...         start_time=0.0,
        ...         end_time=5.0,
        ...     ),
        ...     tracker_config=TrackerConfig(
        ...         pid_config=PIDConfig(kp=50.0, ki=5.0, kd=10.0),
        ...         interpolation_kind="cubic",
        ...         record_history=True,
        ...     ),
        ... )
    """

    # Required paths
    model_path: Path
    trajectory_path: Optional[Path]
    tracking_site: str

    # Composed configurations
    reference_config: Optional[ReferenceGeneratorConfig] = None
    tracker_config: Optional[TrackerConfig] = None

    # Simulation settings
    max_duration: Optional[float] = None
    realtime_factor: float = 1.0

    # Input/Output settings
    reference_input_path: Optional[Path] = None
    reference_output_path: Optional[Path] = None
    results_output_path: Optional[Path] = None
    visualize: bool = False
    verbose: bool = False
    # Initialization/alignment strategy
    init_alignment: str = "ramp"  # one of {"teleport", "skip", "ramp"}
    ramp_duration: float = 0.3  # seconds used when init_alignment == "ramp"
    # Actuator selection (mutually exclusive - if both None, use all actuators)
    actuator_names: Optional[list[str]] = None  # Specific actuator names
    actuator_prefix: Optional[str] = None  # Prefix to match (e.g., "muscle_")

    def __post_init__(self) -> None:
        """Initialize default configs if not provided."""
        if self.reference_config is None:
            self.reference_config = ReferenceGeneratorConfig()
        if self.tracker_config is None:
            self.tracker_config = TrackerConfig()
        # Validate: need either trajectory_path or reference_input_path
        if self.trajectory_path is None and self.reference_input_path is None:
            raise ValueError(
                "Either trajectory_path or reference_input_path must be provided"
            )


@dataclass
class ValidationResults:
    """Results from actuator tracking validation."""

    # Tracking metrics
    mean_length_error: float
    max_length_error: float
    rms_length_error: float

    # Cartesian tracking (if site tracked)
    mean_position_error: Optional[float] = None
    max_position_error: Optional[float] = None
    rms_position_error: Optional[float] = None

    # Timing
    simulated_time: float = 0.0
    wall_clock_time: float = 0.0

    # Reference generation stats
    ik_success_rate: float = 1.0
    num_frames_generated: int = 0
    num_frames_tracked: int = 0

    def print_summary(self) -> None:
        """Print summary to console."""
        print("\n" + "=" * 60)
        print("Actuator Length Tracking Validation Results")
        print("=" * 60)
        print("\nLength Tracking:")
        print(f"  Mean error:  {self.mean_length_error * 1000:.3f} mm")
        print(f"  Max error:   {self.max_length_error * 1000:.3f} mm")
        print(f"  RMS error:   {self.rms_length_error * 1000:.3f} mm")

        if self.mean_position_error is not None:
            print("\nCartesian Tracking (Site Position):")
            print(f"  Mean error:  {self.mean_position_error * 1000:.2f} mm")
            if self.max_position_error is not None:
                print(f"  Max error:   {self.max_position_error * 1000:.2f} mm")
            if self.rms_position_error is not None:
                print(f"  RMS error:   {self.rms_position_error * 1000:.2f} mm")

        print("\nTiming:")
        print(f"  Simulated:   {self.simulated_time:.2f} s")
        print(f"  Wall-clock:  {self.wall_clock_time:.2f} s")
        print(
            f"  Realtime:    {self.simulated_time / max(self.wall_clock_time, 1e-6):.1f}x"
        )

        print("\nReference Generation:")
        print(f"  IK success:  {self.ik_success_rate * 100:.1f}%")
        print(
            f"  Frames:      {self.num_frames_generated} generated, {self.num_frames_tracked} tracked"
        )
        print("=" * 60)


def validate_actuator_tracking(config: ValidationConfig) -> ValidationResults:
    """Run actuator length tracking validation.

    Validates the actuator length tracking approach by:
    1. Generating actuator length references from trajectory via IK (offline)
    2. Tracking references with PID control (online simulation)
    3. Computing and returning tracking metrics

    Args:
        config: Validation configuration containing model path, trajectory path,
            tracking site, and optional ReferenceGeneratorConfig and PIDConfig.

    Returns:
        ValidationResults with length and position tracking metrics.
    """
    from exoforge_control.tracking import (
        ActuatorLengthReferenceGenerator,
        ActuatorLengthTracker,
    )

    # Setup logging
    if config.verbose:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
    else:
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s: %(message)s",
        )

    logger.info(f"Loading model: {config.model_path}")
    model = mujoco.MjModel.from_xml_path(str(config.model_path))
    data = mujoco.MjData(model)

    # =========================================================================
    # Step 1: Generate or load actuator length references
    # =========================================================================
    if config.reference_input_path is not None:
        # Load pre-generated reference
        from exoforge_control.tracking import ActuatorLengthReference

        logger.info(f"Loading reference from: {config.reference_input_path}")
        reference = ActuatorLengthReference.load(config.reference_input_path)
        ik_success_rate = 1.0  # Assume success when loading
        logger.info(
            f"Loaded {reference.num_frames} reference frames "
            f"({reference.num_actuators} actuators)"
        )
    else:
        # Generate reference from trajectory
        logger.info("Generating actuator length references...")

        assert config.trajectory_path is not None  # Validated in __post_init__
        # Use composed reference config (already initialized in __post_init__)
        assert config.reference_config is not None  # For type checker

        # Create generator with appropriate actuator selection
        if config.actuator_names is not None:
            generator = ActuatorLengthReferenceGenerator.from_actuator_names(
                model, data, config.actuator_names, config.reference_config
            )
            logger.info(f"Using {len(config.actuator_names)} specified actuators")
        elif config.actuator_prefix is not None:
            generator = ActuatorLengthReferenceGenerator.from_actuator_prefix(
                model, data, config.actuator_prefix, config.reference_config
            )
            logger.info(f"Using actuators matching prefix '{config.actuator_prefix}'")
        else:
            generator = ActuatorLengthReferenceGenerator.for_all_actuators(
                model, data, config.reference_config
            )
            logger.info(f"Using all {model.nu} actuators")
        reference = generator.from_trajectory(
            trajectory_path=config.trajectory_path,
            tracking_site=config.tracking_site,
            config=config.reference_config,
        )

        # Calculate IK success rate
        if reference.ik_errors is not None:
            converged_mask = (
                reference.ik_errors < config.reference_config.ik_tolerance * 10
            )  # Allow 10x tolerance
            ik_success_rate = float(np.mean(converged_mask))
        else:
            ik_success_rate = 1.0

        logger.info(
            f"Generated {reference.num_frames} reference frames "
            f"(IK success: {ik_success_rate * 100:.1f}%)"
        )

        # Save reference if requested
        if config.reference_output_path:
            reference.save(config.reference_output_path)
            logger.info(f"Saved reference to: {config.reference_output_path}")

    # =========================================================================
    # Step 2: Initialization / alignment to reference start
    # =========================================================================
    logger.info(f"Initialization alignment strategy: {config.init_alignment}")

    # Ensure state is in a known forward-consistent configuration first
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    # Optionally create a warm-up ramp to avoid teleport spikes (useful for flex models)
    if config.init_alignment not in {"teleport", "skip", "ramp"}:
        logger.warning("Unknown init_alignment option. Falling back to 'teleport'.")
        config.init_alignment = "teleport"

    if config.init_alignment == "teleport":
        initialized = False
        if reference.joint_positions is not None and len(reference.joint_positions) > 0:
            initial_qpos = reference.joint_positions[0]
            data.qpos[: len(initial_qpos)] = initial_qpos
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            initialized = True
            logger.info("Teleported model to trajectory start (from joint_positions)")
        else:
            logger.warning(
                "Reference has no joint_positions - starting from default model pose."
            )
        if not initialized:
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            logger.info("Starting from default model pose")

    elif config.init_alignment == "skip":
        # Do not change qpos; keep model's initial pose to avoid large internal corrections
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        logger.info("Skipping alignment to reference start; using model's initial pose")

    elif config.init_alignment == "ramp":
        # Build and prepend a smooth ramp segment from current state to reference start
        from exoforge_control.tracking import ActuatorLengthReference as _Ref

        # Compute current actuator lengths at the model's present configuration
        mujoco.mj_forward(model, data)
        current_lengths = np.array(data.actuator_length, dtype=np.float64)

        sample_rate = getattr(reference, "sample_rate", 100.0) or 100.0
        n_steps = max(1, int(config.ramp_duration * float(sample_rate)))
        t_ramp = (
            np.linspace(
                0.0,
                max(config.ramp_duration, 1.0 / sample_rate),
                num=n_steps,
                endpoint=False,
            )
            if n_steps > 1
            else np.array([0.0])
        )

        target_lengths0 = reference.lengths[0]
        ramp_lengths = np.zeros(
            (len(t_ramp), reference.num_actuators), dtype=np.float64
        )
        for i, _ in enumerate(t_ramp):
            alpha = float((i + 1) / len(t_ramp))
            ramp_lengths[i] = (1.0 - alpha) * current_lengths + alpha * target_lengths0

        # Prepare joint position ramp if available for better Cartesian metrics
        ramp_qpos = None
        if reference.joint_positions is not None and len(reference.joint_positions) > 0:
            initial_qpos = reference.joint_positions[0]
            current_qpos = np.array(data.qpos[: len(initial_qpos)], dtype=np.float64)
            ramp_qpos = np.zeros((len(t_ramp), len(initial_qpos)), dtype=np.float64)
            for i in range(len(t_ramp)):
                alpha = float((i + 1) / len(t_ramp))
                ramp_qpos[i] = (1.0 - alpha) * current_qpos + alpha * initial_qpos

        # Concatenate ramp with original reference (shift original times by ramp duration)
        new_times = np.concatenate(
            [t_ramp, reference.times + (t_ramp[-1] + (1.0 / sample_rate))]
        )
        new_lengths = np.vstack([ramp_lengths, reference.lengths])

        new_joint_positions = None
        if reference.joint_positions is not None and ramp_qpos is not None:
            new_joint_positions = np.vstack([ramp_qpos, reference.joint_positions])

        new_ik_errors = None
        if reference.ik_errors is not None:
            pad_shape = (len(t_ramp),) + tuple(reference.ik_errors.shape[1:])
            pad = np.full(pad_shape, np.nan, dtype=np.float64)
            new_ik_errors = np.concatenate([pad, reference.ik_errors], axis=0)

        reference = _Ref(
            times=new_times,
            lengths=new_lengths,
            actuator_names=reference.actuator_names.copy(),
            joint_positions=new_joint_positions
            if new_joint_positions is not None
            else reference.joint_positions,
            ik_errors=new_ik_errors
            if new_ik_errors is not None
            else reference.ik_errors,
            sample_rate=sample_rate,
            metadata=getattr(reference, "metadata", {}),
        )

        logger.info(
            f"Prepended ramp of {config.ramp_duration:.3f}s ({len(t_ramp)} steps) to align smoothly with reference start"
        )
        # Keep the model in its current pose (no teleport) for ramp start
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)

    # =========================================================================
    # Step 3: Setup tracker with PID control (after any reference modification)
    # =========================================================================
    logger.info("Setting up actuator length tracker...")

    assert config.tracker_config is not None  # For type checker

    tracker = ActuatorLengthTracker.from_reference(
        model,
        data,
        reference,
        config.tracker_config,
        tracking_site=config.tracking_site,
    )

    # =========================================================================
    # Step 4: Run simulation
    # =========================================================================
    max_time = config.max_duration or reference.duration
    logger.info(f"Running simulation for {max_time:.2f}s...")

    start_wall_time = time.perf_counter()

    if config.visualize:
        # Run with visualization
        results = _run_with_visualization(
            model, data, tracker, max_time, config.realtime_factor
        )
    else:
        # Run headless
        with tracker:
            while data.time < max_time:
                mujoco.mj_step(model, data)

        results = tracker.get_results()

    wall_clock_time = time.perf_counter() - start_wall_time

    # =========================================================================
    # Step 5: Compute Cartesian tracking error (if positions recorded)
    # =========================================================================
    mean_pos_error = None
    max_pos_error = None
    rms_pos_error = None

    if (
        results.tracking_site_positions is not None
        and reference.joint_positions is not None
    ):
        # Get reference Cartesian positions by forward kinematics
        ref_positions = _compute_reference_positions(
            model, data, reference, config.tracking_site, results.times
        )

        if ref_positions is not None:
            pos_errors = np.linalg.norm(
                results.tracking_site_positions - ref_positions, axis=1
            )
            mean_pos_error = float(np.mean(pos_errors))
            max_pos_error = float(np.max(pos_errors))
            rms_pos_error = float(np.sqrt(np.mean(pos_errors**2)))

    # =========================================================================
    # Step 6: Compile results
    # =========================================================================
    validation_results = ValidationResults(
        mean_length_error=results.mean_length_error,
        max_length_error=results.max_length_error,
        rms_length_error=results.rms_length_error,
        mean_position_error=mean_pos_error,
        max_position_error=max_pos_error,
        rms_position_error=rms_pos_error,
        simulated_time=float(data.time),
        wall_clock_time=wall_clock_time,
        ik_success_rate=ik_success_rate,
        num_frames_generated=reference.num_frames,
        num_frames_tracked=results.num_frames,
    )

    # Save results if requested
    if config.results_output_path:
        import json

        results_dict = {
            "mean_length_error": validation_results.mean_length_error,
            "max_length_error": validation_results.max_length_error,
            "rms_length_error": validation_results.rms_length_error,
            "mean_position_error": validation_results.mean_position_error,
            "max_position_error": validation_results.max_position_error,
            "rms_position_error": validation_results.rms_position_error,
            "simulated_time": validation_results.simulated_time,
            "wall_clock_time": validation_results.wall_clock_time,
            "ik_success_rate": validation_results.ik_success_rate,
            "num_frames_generated": validation_results.num_frames_generated,
            "num_frames_tracked": validation_results.num_frames_tracked,
        }
        config.results_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config.results_output_path, "w") as f:
            json.dump(results_dict, f, indent=2)
        logger.info(f"Saved validation results to: {config.results_output_path}")

    return validation_results


def _run_with_visualization(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tracker: ActuatorLengthTracker,
    max_time: float,
    realtime_factor: float,
) -> TrackingResult:
    """Run simulation with MuJoCo viewer."""
    with mujoco.viewer.launch_passive(model, data) as viewer:
        tracker.install()
        try:
            last_render_time = time.perf_counter()

            while viewer.is_running() and data.time < max_time:
                step_start = time.perf_counter()

                mujoco.mj_step(model, data)

                # Sync viewer at ~60 FPS
                current_time = time.perf_counter()
                if current_time - last_render_time > 1.0 / 60.0:
                    viewer.sync()
                    last_render_time = current_time

                # Realtime pacing
                if realtime_factor > 0:
                    target_step_time = model.opt.timestep / realtime_factor
                    elapsed = time.perf_counter() - step_start
                    if elapsed < target_step_time:
                        time.sleep(target_step_time - elapsed)

        finally:
            tracker.uninstall()

    return tracker.get_results()


def _compute_reference_positions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    reference: ActuatorLengthReference,
    tracking_site: str,
    times: NDArray[np.floating],
) -> Optional[NDArray[np.floating]]:
    """Compute reference Cartesian positions via FK on reference joint positions."""
    from scipy.interpolate import interp1d

    if reference.joint_positions is None:
        return None

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tracking_site)
    if site_id < 0:
        return None

    # Interpolate joint positions to match tracking times
    qpos_interp = interp1d(
        reference.times,
        reference.joint_positions,
        axis=0,
        kind="linear",
        bounds_error=False,
        fill_value=(reference.joint_positions[0], reference.joint_positions[-1]),  # type: ignore[arg-type]
    )

    positions = np.zeros((len(times), 3))

    for i, t in enumerate(times):
        data.qpos[:] = qpos_interp(t)
        mujoco.mj_kinematics(model, data)
        positions[i] = data.site_xpos[site_id]

    return positions


def _parse_tuple_int(s: str) -> tuple[int, int, int]:
    """Parse comma-separated string into tuple of 3 integers."""
    parts = [int(x.strip()) for x in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated integers, got {len(parts)}")
    return (parts[0], parts[1], parts[2])


def _parse_tuple_float(s: str) -> tuple[float, float]:
    """Parse comma-separated string into tuple of 2 floats."""
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 2 comma-separated floats, got {len(parts)}")
    return (parts[0], parts[1])


def parse_args() -> ValidationConfig:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Validate actuator length tracking for trajectory reproduction."
    )

    parser.add_argument(
        "--model", "-m", type=Path, required=True, help="Path to MuJoCo XML model file."
    )
    parser.add_argument(
        "--trajectory",
        "-t",
        type=Path,
        required=True,
        help="Path to H5 trajectory file.",
    )
    parser.add_argument(
        "--site",
        "-s",
        type=str,
        required=True,
        help="MuJoCo site name to track (e.g., 'incisal_point').",
    )

    # Trajectory/IK settings
    parser.add_argument(
        "--trajectory-group", type=str, default=None, help="Group name within H5 file."
    )
    parser.add_argument(
        "--unit-conversion",
        type=float,
        default=1.0,
        help="Scale factor for trajectory translations.",
    )
    parser.add_argument(
        "--start-time", type=float, default=None, help="Start time in seconds."
    )
    parser.add_argument(
        "--end-time", type=float, default=None, help="End time in seconds."
    )
    parser.add_argument(
        "--ik-max-iterations",
        type=int,
        default=500,
        help="Maximum IK solver iterations.",
    )
    parser.add_argument(
        "--ik-tolerance",
        type=float,
        default=1e-4,
        help="IK convergence tolerance (meters).",
    )
    parser.add_argument(
        "--ik-damping",
        type=float,
        default=1e-4,
        help="Damping factor for DLS IK algorithm.",
    )
    parser.add_argument(
        "--ik-failure-strategy",
        type=str,
        default="interpolate",
        choices=["skip", "interpolate", "use_best"],
        help="How to handle IK failures (skip, interpolate, use_best).",
    )
    parser.add_argument(
        "--coordinate-transform",
        type=_parse_tuple_int,
        default=None,
        help="Optional axis remapping as comma-separated indices (e.g., '0,1,2').",
    )

    # PID settings
    parser.add_argument("--kp", type=float, default=50.0, help="Proportional gain.")
    parser.add_argument("--ki", type=float, default=5.0, help="Integral gain.")
    parser.add_argument("--kd", type=float, default=10.0, help="Derivative gain.")
    parser.add_argument(
        "--anti-windup",
        type=float,
        default=None,
        help="Anti-windup limit for integral term. If None, auto-calculated from output_limits/ki.",
    )
    parser.add_argument(
        "--derivative-filter-tau",
        type=float,
        default=0.0,
        help="Time constant for derivative low-pass filter (0 = disabled).",
    )
    parser.add_argument(
        "--error-deadband",
        type=float,
        default=0.0,
        help="Error magnitude below which no control is applied (0 = disabled).",
    )
    parser.add_argument(
        "--output-limits",
        type=_parse_tuple_float,
        default=None,
        help="Output limits as comma-separated min,max (e.g., '0.0,1.0'). Default: no limits.",
    )

    # Tracker settings
    parser.add_argument(
        "--interpolation-kind",
        type=str,
        default="linear",
        choices=["linear", "cubic", "quadratic", "previous", "next"],
        help="Interpolation method for reference trajectory.",
    )
    parser.add_argument(
        "--loop-trajectory",
        action="store_true",
        help="Loop trajectory when time exceeds duration.",
    )
    parser.add_argument(
        "--no-record-history",
        action="store_true",
        help="Disable recording of tracking history.",
    )
    parser.add_argument(
        "--history-downsample",
        type=int,
        default=1,
        help="Downsample factor for history recording (1 = every step).",
    )

    # Simulation settings
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Maximum simulation duration in seconds.",
    )
    parser.add_argument(
        "--realtime",
        type=float,
        default=1.0,
        help="Realtime factor (1.0 = realtime, 0.5 = half speed).",
    )
    parser.add_argument(
        "--init-alignment",
        type=str,
        choices=["teleport", "skip", "ramp"],
        default="ramp",
        help="How to align the model to the trajectory start: teleport (default), skip (keep pose), or ramp (smooth warm-up).",
    )
    parser.add_argument(
        "--ramp-duration",
        type=float,
        default=0.3,
        help="Duration in seconds for the warm-up ramp when --init-alignment=ramp.",
    )

    # Output
    parser.add_argument(
        "--load-reference",
        type=Path,
        default=None,
        help="Path to load pre-generated reference H5 file (skips IK generation).",
    )
    parser.add_argument(
        "--save-reference",
        type=Path,
        default=None,
        help="Path to save generated reference H5 file.",
    )
    parser.add_argument(
        "--results-output-path",
        type=Path,
        default=None,
        help="Path to save validation results.",
    )
    parser.add_argument(
        "--visualize",
        "-v",
        action="store_true",
        help="Show MuJoCo viewer during simulation.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable verbose logging."
    )

    # Actuator selection (mutually exclusive)
    actuator_group = parser.add_mutually_exclusive_group()
    actuator_group.add_argument(
        "--actuators",
        type=str,
        default=None,
        help="Comma-separated list of actuator names to track (e.g., 'muscle1,muscle2').",
    )
    actuator_group.add_argument(
        "--actuator-prefix",
        type=str,
        default=None,
        help="Track only actuators whose names start with this prefix (e.g., 'muscle_').",
    )

    args = parser.parse_args()

    # Build composed configs from CLI args
    reference_config = ReferenceGeneratorConfig(
        ik_max_iterations=args.ik_max_iterations,
        ik_tolerance=args.ik_tolerance,
        ik_damping=args.ik_damping,
        ik_failure_strategy=args.ik_failure_strategy,
        unit_conversion=args.unit_conversion,
        trajectory_group=args.trajectory_group,
        coordinate_transform=args.coordinate_transform,
        start_time=args.start_time,
        end_time=args.end_time,
    )

    # Parse output limits
    output_limits = args.output_limits
    if output_limits is None:
        output_limits = (-np.inf, np.inf)

    pid_config = PIDConfig(
        kp=args.kp,
        ki=args.ki,
        kd=args.kd,
        anti_windup_limit=args.anti_windup,
        derivative_filter_tau=args.derivative_filter_tau,
        error_deadband=args.error_deadband,
        output_limits=output_limits,
        invert_error=True,  # Actuator mode: error = current - target
    )

    tracker_config = TrackerConfig(
        pid_config=pid_config,
        interpolation_kind=args.interpolation_kind,
        loop_trajectory=args.loop_trajectory,
        record_history=not args.no_record_history,
        history_downsample=args.history_downsample,
    )

    # Parse actuator selection
    actuator_names = None
    if args.actuators:
        actuator_names = [name.strip() for name in args.actuators.split(",")]

    return ValidationConfig(
        model_path=args.model,
        trajectory_path=args.trajectory if args.load_reference is None else None,
        tracking_site=args.site,
        reference_config=reference_config,
        tracker_config=tracker_config,
        max_duration=args.max_duration,
        realtime_factor=args.realtime,
        reference_input_path=args.load_reference,
        reference_output_path=args.save_reference,
        results_output_path=args.results_output_path,
        visualize=args.visualize,
        verbose=args.verbose,
        init_alignment=args.init_alignment,
        ramp_duration=args.ramp_duration,
        actuator_names=actuator_names,
        actuator_prefix=args.actuator_prefix,
    )


def test_validate_actuator_tracking():
    """Test function with hardcoded paths for development.

    Demonstrates using composed ReferenceGeneratorConfig and TrackerConfig,
    as well as selective actuator tracking via actuator_prefix.
    """
    muscle_list = [
        "posterior_temporalis_left",
        "posterior_temporalis_right",
        "medial_temporalis_left",
        "medial_temporalis_right",
        "anterior_temporalis_left",
        "anterior_temporalis_right",
        "medial_pterygoid_left",
        "medial_pterygoid_right",
        "superior_lateral_pterygoid_left",
        "superior_lateral_pterygoid_right",
        "inferior_lateral_pterygoid_left",
        "inferior_lateral_pterygoid_right",
        "superficial_masseter_left",
        "superficial_masseter_right",
        "deep_masseter_left",
        "deep_masseter_right",
        "geniohyoid_left",
        "geniohyoid_right",
        "anterior_digastric_left",
        "anterior_digastric_right",
        "posterior_mylohyoid_left",
        "posterior_mylohyoid_right",
        "anterior_mylohyoid_left",
        "anterior_mylohyoid_right",
    ]
    actuator_list = [
        "motor_close_left",
        "motor_close_right",
        "motor_open_left",
        "motor_open_right",
    ]

    from exoforge_evaluation.scripts._repo_paths import data_jaw, mjcf_jaw

    data_path = data_jaw()
    mjcf_path = mjcf_jaw()

    reference_output_path = data_path / "jaw_ref_sub_skip_y_hinge_32_deg_ik_best_.h5"
    reference_input_path = data_path / "jaw_exo_ref_sub_skip.h5"

    # Prefer exo wo-flex model shipped in this repo; anatomical jaw is optional.
    exo_model_path = mjcf_path / "jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml"
    jaw_model_path = (
        data_path.parent.parent
        / "assets"
        / "mjcf"
        / "anatomical"
        / "jaw"
        / "jaw_model_rigid.xml"
    )
    model_path = exo_model_path if exo_model_path.exists() else jaw_model_path

    # Prefer repo data/jaw trajectory; override via CLI for external JTS exports.
    trajectory_path = data_path / "jaw_motion_pm_sub.h5"

    config = ValidationConfig(
        model_path=model_path,
        trajectory_path=trajectory_path,
        tracking_site="_incisal_point",
        reference_config=ReferenceGeneratorConfig(
            trajectory_group="T_model_origin_mand_landmark_t_smooth",
            unit_conversion=1.0,
            start_time=None,
            end_time=None,
            ik_max_iterations=1000,
            ik_tolerance=1e-4,
            ik_failure_strategy=IKFailureStrategy.USE_BEST,
        ),
        tracker_config=TrackerConfig(
            pid_config=PIDConfig(
                kp=1.0e3,
                ki=200.0,
                kd=20.0,
                anti_windup_limit=None,
                derivative_filter_tau=0.01,
                output_limits=(0, 1),
                invert_error=True,  # Actuator/Tendon mode
            ),
            interpolation_kind="linear",
            record_history=True,
        ),
        max_duration=None,
        realtime_factor=1.0,
        # reference_input_path=reference_input_path,
        reference_output_path=reference_output_path,
        visualize=True,
        verbose=True,
        init_alignment="skip",
        ramp_duration=0.5,
        # Actuator selection examples (uncomment one to test):
        actuator_names=muscle_list,  # actuator_list + ["_" + m for m in muscle_list],  # Specific actuators
        # actuator_prefix="masseter",  # All actuators starting with "masseter"
        # actuator_prefix=None,  # None = use all actuators (default)
    )

    results = validate_actuator_tracking(config)
    results.print_summary()
    return results


def main():
    """Main entry point."""
    config = parse_args()
    results = validate_actuator_tracking(config)
    results.print_summary()
    return 0 if results.mean_length_error < 0.01 else 1  # Success if < 10mm error


if __name__ == "__main__":
    # For testing during development:
    # test_validate_actuator_tracking()

    # For CLI usage:
    import sys

    sys.exit(main())
