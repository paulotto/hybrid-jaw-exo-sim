#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Record and Evaluate - Combined Simulation Recording and Evaluation.

This module combines SimulationRecorder and EvaluationRunner into a single
pipeline for recording PID-controlled simulations and computing metrics.

All parameters are exposed as module-level variables for easy configuration.
Import this module, modify the variables, then call `run_pipeline()`.

For library use (no module state), prefer the explicit-config API in
``exoforge_evaluation.pipeline`` (``PipelineConfig`` + ``run_pipeline(config)``);
the functions here are thin wrappers that snapshot the module variables via
``PipelineConfig.from_module``.

Usage:
    from exoforge_evaluation.scripts import record_and_evaluate as re

    # Configure paths
    re.MODEL_PATH = Path("path/to/model.xml")
    re.REFERENCE_PATH = Path("path/to/reference.h5")
    re.RECORDING_OUTPUT_PATH = Path("path/to/recording.npz")
    re.EVALUATION_OUTPUT_PATH = Path("path/to/results.json")

    # Configure PID
    re.PID_CONFIG = re.PIDConfig(kp=75.0, ki=8.0, kd=15.0, invert_error=True)

    # Configure metrics
    re.METRICS_TO_COMPUTE = ["tracking_error", "actuator_force", "contact_force"]

    # Run
    results = re.run_pipeline()

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import mujoco

# =============================================================================
# Re-export all configuration classes for convenience
# =============================================================================
# PID configuration
from exoforge_control.pid import (
    PIDConfig as PIDConfig,
    PIDController as PIDController,
    PIDResult as PIDResult,
)
from exoforge_control.pid.presets import (
    joint_position_aggressive as joint_position_aggressive,
    joint_position_conservative as joint_position_conservative,
    joint_position_moderate as joint_position_moderate,
    muscle_aggressive as muscle_aggressive,
    muscle_conservative as muscle_conservative,
    muscle_moderate as muscle_moderate,
)

# Tracker configuration
from exoforge_control.tracking import (
    ActuatorLengthReference as ActuatorLengthReference,
    ActuatorLengthReferenceGenerator as ActuatorLengthReferenceGenerator,
    ActuatorLengthTracker as ActuatorLengthTracker,
    IKFailureStrategy as IKFailureStrategy,
    ReferenceGeneratorConfig as ReferenceGeneratorConfig,
    TrackerConfig as TrackerConfig,
    TrackingResult as TrackingResult,
)
from exoforge_evaluation import pipeline as _pipeline

# Evaluation configuration
from exoforge_evaluation.core.evaluation_runner import (
    EvaluationConfig as EvaluationConfig,
    EvaluationResults as EvaluationResults,
    EvaluationRunner as EvaluationRunner,
    MetricCategory as MetricCategory,
    MetricSpec as MetricSpec,
    MetricTimeSeries as MetricTimeSeries,
    RecordingReader as RecordingReader,
    evaluate_recording as evaluate_recording,
)

# Recording configuration
from exoforge_evaluation.core.simulation_recorder import (
    RecordingConfig as RecordingConfig,
    RecordingResult as RecordingResult,
    SimulationRecorder as SimulationRecorder,
    run_recorded_simulation as run_recorded_simulation,
)

# State extraction components
from exoforge_evaluation.core.state_extractor import (
    DEFAULT_COMPONENTS as DEFAULT_COMPONENTS,
    EVALUATION_COMPONENTS as EVALUATION_COMPONENTS,
    FULL_REPLAY_COMPONENTS as FULL_REPLAY_COMPONENTS,
    TRACKING_COMPONENTS as TRACKING_COMPONENTS,
    Precision as Precision,
    extract_state as extract_state,
)

# Actuation metrics and filters
from exoforge_evaluation.metrics.actuation_metrics import (
    ActuatorFilter as ActuatorFilter,
)

# Unit definitions
from exoforge_evaluation.metrics.deformation_metrics import (
    EnergyUnit as EnergyUnit,
    LengthUnit as LengthUnit,
    StrainUnit as StrainUnit,
    StressUnit as StressUnit,
)

# Kinematic metrics and filters
from exoforge_evaluation.metrics.kinematic_metrics import (
    JointFilter as JointFilter,
    JointFilterType as JointFilterType,
    ROMMetric as ROMMetric,
    SiteFilter as SiteFilter,
)

# Explicit-config pipeline (preferred for library use)
from exoforge_evaluation.pipeline import PipelineConfig as PipelineConfig

logger = logging.getLogger(__name__)


# =============================================================================
# PUBLIC API
# =============================================================================

__all__ = [
    # Re-exported classes
    "PIDConfig",
    "PIDController",
    "PIDResult",
    "TrackerConfig",
    "TrackingResult",
    "ActuatorLengthReference",
    "ActuatorLengthReferenceGenerator",
    "ActuatorLengthTracker",
    "IKFailureStrategy",
    "ReferenceGeneratorConfig",
    "SimulationRecorder",
    "RecordingConfig",
    "RecordingResult",
    "EvaluationRunner",
    "EvaluationConfig",
    "EvaluationResults",
    "MetricSpec",
    "MetricTimeSeries",
    "MetricCategory",
    "RecordingReader",
    "Precision",
    # Re-exported functions
    "run_recorded_simulation",
    "evaluate_recording",
    "extract_state",
    # Re-exported presets
    "muscle_conservative",
    "muscle_moderate",
    "muscle_aggressive",
    "joint_position_conservative",
    "joint_position_moderate",
    "joint_position_aggressive",
    # Re-exported component sets
    "TRACKING_COMPONENTS",
    "EVALUATION_COMPONENTS",
    "DEFAULT_COMPONENTS",
    "FULL_REPLAY_COMPONENTS",
    # Configuration variables (paths)
    "MODEL_PATH",
    "IK_MODEL_PATH",
    "FK_MODEL_PATH",
    "REFERENCE_PATH",
    "RECORDING_OUTPUT_PATH",
    "EVALUATION_OUTPUT_PATH",
    "TRAJECTORY_PATH",
    # Configuration variables (model & simulation)
    "TRACKING_SITE",
    "ACTUATOR_IDS",
    "ACTUATOR_NAMES",
    "MAX_DURATION",
    # Configuration variables (PID)
    "PID_CONFIG",
    "PID_KP",
    "PID_KI",
    "PID_KD",
    "PID_ANTI_WINDUP_LIMIT",
    "PID_DERIVATIVE_FILTER_TAU",
    "PID_ERROR_DEADBAND",
    "PID_OUTPUT_LIMITS",
    "PID_INVERT_ERROR",
    # Configuration variables (tracker)
    "TRACKER_CONFIG",
    "INTERPOLATION_KIND",
    "LOOP_TRAJECTORY",
    "RECORD_TRACKER_HISTORY",
    "TRACKER_HISTORY_DOWNSAMPLE",
    # Configuration variables (recording)
    "RECORDING_COMPONENTS",
    "RECORDING_BUFFER_SIZE",
    "RECORDING_PRECISION",
    "RECORD_TRACKING_DATA",
    "RECORD_INTERVAL",
    "RECORDING_METADATA",
    "RECORDING_START_FRAME",
    "RECORDING_END_FRAME",
    # Configuration variables (evaluation)
    "METRICS_TO_COMPUTE",
    "EVALUATION_DOWNSAMPLE",
    "EVALUATION_START_FRAME",
    "EVALUATION_END_FRAME",
    # Configuration variables (ROM metric)
    "ROM_SITE_FILTER",
    "ROM_JOINT_FILTER",
    "ROM_COMPUTE_THEORETICAL",
    "ROM_THEORETICAL_SAMPLES",
    "ROM_LENGTH_UNIT",
    # Configuration variables (tracking error metric)
    "TRACKING_ERROR_SITE_FILTER",
    "TRACKING_ERROR_LENGTH_UNIT",
    # Configuration variables (IK-achievable tracking error metric)
    "IK_ACHIEVABLE_TRACKING_ERROR_SITE_FILTER",
    "IK_ACHIEVABLE_TRACKING_ERROR_LENGTH_UNIT",
    "IK_ACHIEVABLE_TRACKING_ERROR_DAMPING_OVERRIDE",
    "IK_ACHIEVABLE_TRACKING_ERROR_REFERENCE_PATH",
    "IK_ACHIEVABLE_TRACKING_ERROR_IK_MODEL_PATH",
    "IK_ACHIEVABLE_TRACKING_ERROR_FK_MODEL_PATH",
    # Configuration variables (deformation metrics)
    "DEFORMATION_FLEX_NAME",
    "DEFORMATION_LENGTH_UNIT",
    # Configuration variables (stress metrics)
    "STRESS_YOUNGS_MODULUS",
    "STRESS_POISSON_RATIO",
    "STRESS_UNIT",
    # Configuration variables (strain metrics)
    "STRAIN_UNIT",
    # Configuration variables (energy metrics)
    "ENERGY_YOUNGS_MODULUS",
    "ENERGY_UNIT",
    # Configuration variables (pressure distribution metric)
    "PRESSURE_FORCE_PERCENTILE_CAP",
    # Re-exported metric classes and filters
    "ROMMetric",
    "JointFilter",
    "JointFilterType",
    "SiteFilter",
    "ActuatorFilter",
    "LengthUnit",
    "StressUnit",
    "StrainUnit",
    "EnergyUnit",
    # Configuration variables (actuator force metric)
    "ACTUATOR_FORCE_SELECTED_ACTUATORS",
    # Configuration variables (reference generation)
    "IK_MAX_ITERATIONS",
    "IK_TOLERANCE",
    "IK_DAMPING",
    "IK_FAILURE_STRATEGY",
    "TRAJECTORY_UNIT_CONVERSION",
    "TRAJECTORY_GROUP",
    "COORDINATE_TRANSFORM",
    "TRAJECTORY_START_TIME",
    "TRAJECTORY_END_TIME",
    # Configuration variables (pipeline control)
    "SKIP_RECORDING_IF_EXISTS",
    "SKIP_EVALUATION_IF_EXISTS",
    "VERBOSE",
    "VISUALIZE",
    "VISUALIZE_FRAMERATE",
    # Configuration variables (crash recovery)
    "RESUME_FROM_RECORDING",
    "VALIDATE_RESUME",
    "INSTALL_SIGNAL_HANDLERS",
    # Helper functions
    "build_pid_config",
    "build_tracker_config",
    "build_recording_config",
    "build_evaluation_config",
    "build_reference_generator_config",
    "build_metric_config_metadata",
    "module_config",
    "PipelineConfig",
    "load_model",
    "load_reference",
    "generate_reference",
    # Main pipeline functions
    "run_recording",
    "run_evaluation",
    "run_pipeline",
]


# =============================================================================
# CONVENIENCE DEFINITIONS
# =============================================================================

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


# =============================================================================
# PATH CONFIGURATION
# =============================================================================
# Paths are relative to the repo root (override with HYBRID_JAW_EXO_SIM_ROOT).

from exoforge_evaluation.scripts._repo_paths import data_jaw, mjcf_jaw, repo_root

ROOT_PATH: Path = repo_root()
DATA_PATH: Path = data_jaw()
MJCF_PATH: Path = ROOT_PATH / "assets" / "mjcf"

JAW_MODEL_PATH: Path = MJCF_PATH / "anatomical/jaw/jaw_model_rigid.xml"
JAW_EXO_MODEL_PATH: Path = (
    mjcf_jaw() / "jaw_exo_model_rigid_skin_sep_compiled.xml"
)
JAW_EXO_WO_FLEX_MODEL_PATH: Path = (
    mjcf_jaw() / "jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml"
)

#: Path to MuJoCo XML model file
MODEL_PATH: Optional[Path] = JAW_MODEL_PATH

#: Path to simpler model for IK computations (e.g., without flexcomp).
#: Use this when MODEL_PATH is a flex model - IK is MUCH faster on rigid models.
#: Set to None to use MODEL_PATH for IK (slow for flex models).
#: NOTE: Only used if IK_ACHIEVABLE_TRACKING_ERROR_REFERENCE_PATH is None. 
IK_MODEL_PATH: Optional[Path] = JAW_EXO_WO_FLEX_MODEL_PATH

#: Path to simpler model for FK computations (e.g., without flexcomp).
#: Use this when MODEL_PATH is a flex model - FK is faster on rigid models.
#: Set to None to use MODEL_PATH for FK.
FK_MODEL_PATH: Optional[Path] = JAW_EXO_WO_FLEX_MODEL_PATH

#: Path to reference trajectory H5 file (input)
REFERENCE_PATH: Optional[Path] = (
    DATA_PATH / "jaw_ref_sub_skip_y_hinge_32_deg_ik_best.h5"
)

#: Path to save simulation recording (NPZ output)
RECORDING_OUTPUT_PATH: Path = (
    DATA_PATH / "sim_recording" / "simulation_recording_jaw_y_hinge_32_deg.npz"
)

#: Path to save evaluation results (JSON output)
EVALUATION_OUTPUT_PATH: Optional[Path] = (
    DATA_PATH / "evaluation_results" / "evaluation_results_jaw_y_hinge_32_deg.json"
)

#: Path to trajectory H5 file (for generating reference, optional)
TRAJECTORY_PATH: Optional[Path] = DATA_PATH / "jaw_motion_pm_sub.h5"


# =============================================================================
# MODEL & SIMULATION CONFIGURATION
# =============================================================================

#: Name of tracking site in model (for Cartesian position tracking)
TRACKING_SITE: Optional[str] = "incisal_point"

#: Actuator IDs to control (None = all actuators)
ACTUATOR_IDS: Optional[Sequence[int]] = None

#: Actuator names to control (alternative to ACTUATOR_IDS)
ACTUATOR_NAMES: Optional[Sequence[str]] = actuator_list

#: Maximum simulation duration in seconds (None = use reference duration)
MAX_DURATION: Optional[float] = None


# =============================================================================
# PID CONTROLLER CONFIGURATION
# =============================================================================

#: PID controller configuration (use PIDConfig dataclass)
#: Example: PIDConfig(kp=50.0, ki=5.0, kd=10.0, invert_error=True)
PID_CONFIG: Optional[PIDConfig] = None  # muscle_moderate()

#: Individual PID gains (alternative to PID_CONFIG, used if PID_CONFIG is None)
#: Proportional gain - higher = faster response, risk of oscillation
PID_KP: float = 1.0e3

#: Integral gain - reduces steady-state error, risk of overshoot
PID_KI: float = 200.0

#: Derivative gain - dampens oscillations, sensitive to noise
PID_KD: float = 20.0

#: Maximum magnitude for integral term (anti-windup)
PID_ANTI_WINDUP_LIMIT: Optional[float] = None

#: Time constant for derivative low-pass filter (0 = disabled)
PID_DERIVATIVE_FILTER_TAU: float = 0.01

#: Error magnitude below which no control is applied (0 = disabled)
PID_ERROR_DEADBAND: float = 0.0

#: Control output limits (min, max)
PID_OUTPUT_LIMITS: tuple[float, float] = (0.0, 1.0)

#: Invert error direction (True for muscles/tendons: positive activation shortens)
PID_INVERT_ERROR: bool = True


# =============================================================================
# TRACKER CONFIGURATION
# =============================================================================

#: Full tracker configuration (includes PID config)
#: If None, will be built from PID_CONFIG and other settings
TRACKER_CONFIG: Optional[TrackerConfig] = None

#: Interpolation method for reference trajectory ('linear', 'cubic', etc.)
INTERPOLATION_KIND: str = "linear"

#: Whether to loop trajectory when time exceeds duration
LOOP_TRAJECTORY: bool = False

#: Whether to record tracking history in tracker
RECORD_TRACKER_HISTORY: bool = True

#: Downsample factor for tracker history (1 = every step)
TRACKER_HISTORY_DOWNSAMPLE: int = 1


# =============================================================================
# RECORDING CONFIGURATION
# =============================================================================

#: State components to record (use predefined sets or custom list)
#: Options:
#:   - EVALUATION_COMPONENTS (default): Sufficient for metric computation
#:   - FULL_REPLAY_COMPONENTS: Required for pure visual playback (zero MuJoCo
#:     computation). Includes all visual transforms (xpos, xmat, geom_xpos,
#:     geom_xmat, etc.) needed for rendering without any mj_* calls.
#:   - TRACKING_COMPONENTS: Minimal set for basic playback
#:   - DEFAULT_COMPONENTS: Basic simulation state
#:
#: For pure visual playback (--pure-visual), set:
#:   RECORDING_COMPONENTS = list(FULL_REPLAY_COMPONENTS)
RECORDING_COMPONENTS: list[str] = list(FULL_REPLAY_COMPONENTS)

#: Buffer size for recording (frames to buffer before flush)
RECORDING_BUFFER_SIZE: int = 100

#: Precision for recording storage ("float32" or "float64")
RECORDING_PRECISION: str = "float32"

#: Whether to record tracking-specific data (targets, errors, controls)
RECORD_TRACKING_DATA: bool = True

#: Record every N simulation steps (1 = every step, 10 = every 10th step)
#: Use this to downsample recordings when using small timesteps (e.g., 5e-5).
#: The effective recording timestep becomes model.opt.timestep * RECORD_INTERVAL.
#: Example: timestep=5e-5, RECORD_INTERVAL=20 -> recording at 1ms intervals
RECORD_INTERVAL: int = 1

#: Additional metadata to store in recording
RECORDING_METADATA: dict[str, Any] = {}

#: First simulation step to start recording (0-indexed)
#: Use this to skip initial transient/settling time in recordings.
#: The simulation still runs from step 0, but recording only starts at this step.
RECORDING_START_FRAME: int = 0

#: Last simulation step to record (None = end of reference duration)
#: Use this to stop recording early, e.g., to capture only a portion of the trajectory.
RECORDING_END_FRAME: Optional[int] = None


# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================

#: Metrics to compute (list of names or MetricSpec objects)
#: Available metrics:
#:   Kinematic: "rom", "tracking_error", "ik_achievable_tracking_error", "jaw_velocity"
#:   Actuation: "actuator_force", "actuator_power", "actuator_efficiency"
#:   Comfort: "contact_force", "pressure_distribution", "comfort_score"
#:   Deformation: "displacement", "edge_strain", "edge_stress",
#:                "element_strain", "element_stress", "deformation_energy"
#:   Stability: "constraint_violation", "simulation_stability", "contact_stability"
METRICS_TO_COMPUTE: list[Union[MetricSpec, str]] = [
    # "rom",
    "tracking_error",
    "ik_achievable_tracking_error",
    "actuator_force",
    # "contact_force",
    # "pressure_distribution",
    # "comfort_score",
    # "edge_strain",
    # "edge_stress",
    # "element_strain",
    # "element_stress",
    # "deformation_energy",
    "simulation_stability",
]

#: Evaluate every N frames (1 = every frame)
EVALUATION_DOWNSAMPLE: int = 1

#: First frame to evaluate (0-indexed)
EVALUATION_START_FRAME: int = 0

#: Last frame to evaluate (None = end)
EVALUATION_END_FRAME: Optional[int] = None


# =============================================================================
# ROM METRIC CONFIGURATION
# =============================================================================

#: Site filter for ROM site tracking (tracks Cartesian position range)
#: Set to None to disable site ROM tracking, or use SiteFilter.from_name("site_name")
ROM_SITE_FILTER: Optional[SiteFilter] = SiteFilter.from_name(TRACKING_SITE)

#: Joint filter for ROM joint tracking
#: Set to None for default TMJ joints, or use JointFilter.from_prefix("joint_")
ROM_JOINT_FILTER: Optional[JointFilter] = None

#: Whether to compute theoretical ROM by sampling joint limits
#: This estimates the maximum possible site ROM based on joint limits
ROM_COMPUTE_THEORETICAL: bool = True

#: Number of random samples for theoretical ROM estimation
#: Higher values give more accurate estimates but take longer
ROM_THEORETICAL_SAMPLES: int = 1000

#: Length unit for site ROM output (LengthUnit.MILLIMETERS or LengthUnit.METERS)
ROM_LENGTH_UNIT: LengthUnit = LengthUnit.MILLIMETERS


# =============================================================================
# TRACKING ERROR METRIC CONFIGURATION
# =============================================================================

#: Site filter for tracking error metric (matches the site being tracked)
#: Should typically match TRACKING_SITE so the metric tracks the same site
TRACKING_ERROR_SITE_FILTER: Optional[SiteFilter] = SiteFilter.from_name(TRACKING_SITE)

#: Length unit for tracking error output (LengthUnit.MILLIMETERS or LengthUnit.METERS)
TRACKING_ERROR_LENGTH_UNIT: LengthUnit = LengthUnit.MILLIMETERS


# =============================================================================
# IK-ACHIEVABLE TRACKING ERROR METRIC CONFIGURATION
# =============================================================================
# This metric computes tracking error against the IK-achievable trajectory
# (what the mechanism could actually reach) rather than the raw target trajectory.
# Separates kinematic limitations from controller/dynamics limitations.
#
# TODO: In the future, IK-achievable positions should be computed once at
# reference generation time and stored in the recording, rather than
# re-computing at evaluation time. This is a temporary solution.

#: Site filter for IK-achievable tracking error metric
#: Should typically match TRACKING_SITE
IK_ACHIEVABLE_TRACKING_ERROR_SITE_FILTER: Optional[SiteFilter] = SiteFilter.from_name(
    TRACKING_SITE
)

#: Length unit for IK-achievable tracking error output
IK_ACHIEVABLE_TRACKING_ERROR_LENGTH_UNIT: LengthUnit = LengthUnit.MILLIMETERS

#: Override IK damping factor (recording metadata may not contain it)
#: Set to None to use default (1e-4)
IK_ACHIEVABLE_TRACKING_ERROR_DAMPING_OVERRIDE: Optional[float] = None

#: Path to pre-computed reference trajectory (H5 file with IK-solved positions).
#: If set, uses the reference trajectory directly instead of re-computing IK.
#: This is MUCH faster and avoids redundant IK computation.
#: Defaults to REFERENCE_PATH.
IK_ACHIEVABLE_TRACKING_ERROR_REFERENCE_PATH: Optional[Path] = REFERENCE_PATH

#: Path to model for IK when computing IK-achievable tracking error.
#: Use a simpler model (e.g., without flexcomp) for MUCH faster IK computation.
#: Defaults to IK_MODEL_PATH if set, otherwise uses the simulation model.
#: NOTE: Only used if IK_ACHIEVABLE_TRACKING_ERROR_REFERENCE_PATH is None.
IK_ACHIEVABLE_TRACKING_ERROR_IK_MODEL_PATH: Optional[Path] = IK_MODEL_PATH

#: Path to model for FK when computing IK-achievable tracking error.
#: Use a simpler model (e.g., without flexcomp) for faster FK computation.
#: Defaults to FK_MODEL_PATH if set, otherwise uses the simulation model.
IK_ACHIEVABLE_TRACKING_ERROR_FK_MODEL_PATH: Optional[Path] = FK_MODEL_PATH


# =============================================================================
# DEFORMATION METRIC CONFIGURATION
# =============================================================================

#: Flex body name for deformation metrics (displacement, edge_strain, edge_stress,
#: element_strain, element_stress, deformation_energy)
#: Set to None to skip deformation metrics, or specify the flex body name in your model
DEFORMATION_FLEX_NAME: Optional[str] = "jaw_exo_mask_flexcomp"

#: Length unit for deformation metric output (LengthUnit.MILLIMETERS or LengthUnit.METERS)
DEFORMATION_LENGTH_UNIT: LengthUnit = LengthUnit.MILLIMETERS


# =============================================================================
# STRESS METRIC CONFIGURATION
# =============================================================================

#: Young's modulus (elastic modulus) for stress metrics (edge_stress, element_stress)
#: Units: Pascals (Pa). Typical values:
#:   - Silicone rubber: 1e6 - 10e6 Pa (1 - 10 MPa)
#:   - Soft tissue: 1e4 - 1e6 Pa
#:   - PDMS: 0.5e6 - 3e6 Pa
STRESS_YOUNGS_MODULUS: float = 5e6

#: Poisson's ratio for stress metrics (element_stress)
#: Dimensionless, typically 0 < ν < 0.5. Common values:
#:   - Rubber/silicone: 0.45-0.49 (nearly incompressible)
#:   - Soft tissue: 0.45-0.49
#:   - General polymers: 0.3-0.4
STRESS_POISSON_RATIO: float = 0.3

#: Output unit for stress metrics (StressUnit.PASCAL, KILOPASCAL, or MEGAPASCAL)
STRESS_UNIT: StressUnit = StressUnit.KILOPASCAL


# =============================================================================
# STRAIN METRIC CONFIGURATION
# =============================================================================

#: Output unit for strain metrics (edge_strain, element_strain)
#: StrainUnit.PERCENT for percentage (%), StrainUnit.DIMENSIONLESS for raw values
STRAIN_UNIT: StrainUnit = StrainUnit.PERCENT


# =============================================================================
# ENERGY METRIC CONFIGURATION
# =============================================================================

#: Young's modulus for deformation energy metric
#: Can differ from stress metrics if using different material assumptions
ENERGY_YOUNGS_MODULUS: float = 5e6

#: Output unit for deformation energy (EnergyUnit.JOULES or MILLIJOULES)
ENERGY_UNIT: EnergyUnit = EnergyUnit.JOULES


# =============================================================================
# PRESSURE DISTRIBUTION METRIC CONFIGURATION
# =============================================================================

#: Force percentile cap for outlier reduction in pressure distribution (0-100)
#: Forces above this percentile are clamped to the threshold value.
#: Reduces impact of extreme outliers on pressure calculations.
#: Example: 99.0 caps forces at the 99th percentile value.
#: Set to None to disable capping (use all forces as-is).
PRESSURE_FORCE_PERCENTILE_CAP: Optional[float] = None


# =============================================================================
# ACTUATOR FORCE METRIC CONFIGURATION
# =============================================================================

#: Selected actuator groups for aggregated force tracking as subsets
#: In addition to the default "actuator_force" metric (which tracks ALL actuators),
#: you can specify multiple subsets of actuator names to create additional aggregated
#: metrics. Each inner list creates a separate "actuator_force_selected_N" metric.
#:
#: Example:
#:   ACTUATOR_FORCE_SELECTED_ACTUATORS = [
#:       ["motor_close_left", "motor_close_right"],  # closing motors
#:       ["motor_open_left", "motor_open_right"],    # opening motors
#:   ]
#:
#: This creates:
#:   - "actuator_force": Aggregated metrics for ALL actuators (default)
#:   - "actuator_force_selected_0": Aggregated metrics for closing motors
#:   - "actuator_force_selected_1": Aggregated metrics for opening motors
#:
#: Set to None or empty list to only compute the default all-actuators metric.
ACTUATOR_FORCE_SELECTED_ACTUATORS: Optional[list[list[str]]] = [
    ["motor_close_left", "motor_close_right"],
    ["motor_open_left", "motor_open_right"],
    actuator_list,
    muscle_list,
]


# =============================================================================
# REFERENCE GENERATION CONFIGURATION (if generating from trajectory)
# =============================================================================

#: IK maximum iterations
IK_MAX_ITERATIONS: int = 500

#: IK convergence tolerance (meters)
IK_TOLERANCE: float = 1e-4

#: IK damping factor
IK_DAMPING: float = 1e-4

#: IK failure handling strategy (IKFailureStrategy.SKIP, INTERPOLATE, USE_BEST)
IK_FAILURE_STRATEGY: str = IKFailureStrategy.USE_BEST

#: Unit conversion for trajectory (e.g., 0.001 for mm to m)
TRAJECTORY_UNIT_CONVERSION: float = 1.0

#: Group name within H5 trajectory file
TRAJECTORY_GROUP: Optional[str] = "T_model_origin_mand_landmark_t_smooth"

#: Coordinate transform for trajectory (i, j, k) axis indices
#: Example: (2, 0, 1) to remap trajectory XYZ to model axes
COORDINATE_TRANSFORM: Optional[tuple[int, int, int]] = None

#: Time range for trajectory (start, end in seconds)
TRAJECTORY_START_TIME: Optional[float] = None
TRAJECTORY_END_TIME: Optional[float] = None


# =============================================================================
# PIPELINE CONTROL
# =============================================================================

#: Skip recording if recording file already exists
SKIP_RECORDING_IF_EXISTS: bool = True

SKIP_EVALUATION: bool = False
#: Skip evaluation if evaluation file already exists
SKIP_EVALUATION_IF_EXISTS: bool = False

#: Enable verbose logging
VERBOSE: bool = True

#: Enable MuJoCo visualization during recording
#: Note: Visualization significantly slows down simulation (runs at ~real-time
#: instead of 10-100x faster). Useful for debugging but not for batch processing.
VISUALIZE: bool = False

#: Visualization frame rate (Hz) - only used if VISUALIZE=True
#: Lower values = faster simulation but choppier visualization
VISUALIZE_FRAMERATE: int = 60


# =============================================================================
# CRASH RECOVERY CONFIGURATION
# =============================================================================

#: Path to existing recording to resume from (None = start fresh)
#: Set to a recording NPZ file to continue from the last recorded frame.
#: The recorder will restore MuJoCo state and continue tracking from that point.
RESUME_FROM_RECORDING: Optional[Path] = None

#: Validate model/reference consistency when resuming (default: True)
#: Checks that the current model matches the model used in the original recording.
#: Set to False to skip validation (use with caution).
VALIDATE_RESUME: bool = True

#: Install signal handlers for graceful interruption (SIGINT/SIGTERM)
#: When True, Ctrl+C saves partial recording instead of losing data.
INSTALL_SIGNAL_HANDLERS: bool = True


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
# Thin wrappers over exoforge_evaluation.pipeline that read the module
# variables above. New code should build a PipelineConfig and call
# exoforge_evaluation.pipeline directly.


def module_config() -> PipelineConfig:
    """Snapshot the module variables of this module as a PipelineConfig."""
    return PipelineConfig.from_module(sys.modules[__name__])


def build_pid_config() -> PIDConfig:
    """Build PIDConfig from module-level settings.

    If PID_CONFIG is set, returns it directly. Otherwise, builds from
    individual PID_* parameters.
    """
    return _pipeline.build_pid_config(module_config())


def build_tracker_config() -> TrackerConfig:
    """Build TrackerConfig from module-level settings."""
    return _pipeline.build_tracker_config(module_config())


def build_recording_config(
    output_path: Optional[Path] = None, model_path: Optional[Path] = None
) -> RecordingConfig:
    """Build RecordingConfig from module-level settings.

    Args:
        output_path: Optional override for recording output path.
        model_path: Optional path to the MuJoCo model XML file.
    """
    return _pipeline.build_recording_config(
        module_config(), output_path=output_path, model_path=model_path
    )


def build_evaluation_config(
    recording_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
) -> EvaluationConfig:
    """Build EvaluationConfig from module-level settings.

    Args:
        recording_path: Optional override for recording path.
        output_path: Optional override for output path.
        model_path: Optional path to the MuJoCo model XML file.
    """
    return _pipeline.build_evaluation_config(
        module_config(),
        recording_path=recording_path,
        output_path=output_path,
        model_path=model_path,
    )


def build_metric_config_metadata() -> dict[str, Any]:
    """Build metadata dictionary containing all metric configuration parameters."""
    return _pipeline.build_metric_config_metadata(module_config())


def build_reference_generator_config() -> ReferenceGeneratorConfig:
    """Build ReferenceGeneratorConfig from module-level settings."""
    return _pipeline.build_reference_generator_config(module_config())


def load_model(
    model_path: Optional[Path] = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a MuJoCo model (default: MODEL_PATH)."""
    model_path = model_path or MODEL_PATH
    if model_path is None:
        raise ValueError("MODEL_PATH must be set")
    return _pipeline.load_model(model_path)


def load_reference(reference_path: Optional[Path] = None) -> ActuatorLengthReference:
    """Load reference trajectory (default: REFERENCE_PATH)."""
    reference_path = reference_path or REFERENCE_PATH
    if reference_path is None:
        raise ValueError("REFERENCE_PATH must be set")
    return ActuatorLengthReference.load(reference_path)


def generate_reference(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> ActuatorLengthReference:
    """Generate reference trajectory from TRAJECTORY_PATH."""
    return _pipeline.generate_reference(module_config(), model, data)


# =============================================================================
# MAIN PIPELINE FUNCTIONS
# =============================================================================


def run_recording(
    model: Optional[mujoco.MjModel] = None,
    data: Optional[mujoco.MjData] = None,
    reference: Optional[ActuatorLengthReference] = None,
) -> RecordingResult:
    """Run simulation recording with the module-level settings.

    Supports resuming from a partial recording if RESUME_FROM_RECORDING is set.
    """
    return _pipeline.run_recording(module_config(), model, data, reference)


def run_evaluation(
    model: Optional[mujoco.MjModel] = None,
    recording_path: Optional[Path] = None,
) -> EvaluationResults:
    """Run evaluation on recorded simulation with the module-level settings."""
    return _pipeline.run_evaluation(module_config(), model, recording_path)


def run_pipeline(
    model: Optional[mujoco.MjModel] = None,
    data: Optional[mujoco.MjData] = None,
    reference: Optional[ActuatorLengthReference] = None,
) -> tuple[RecordingResult, EvaluationResults | None]:
    """Run complete record + evaluate pipeline with the module-level settings."""
    return _pipeline.run_pipeline(module_config(), model, data, reference)


def main():
    run_pipeline()


if __name__ == "__main__":
    main()
    print("Record and Evaluate Module - Import and configure to use")
