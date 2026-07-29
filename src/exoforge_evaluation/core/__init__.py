# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Core evaluation components.

This module exports core classes for evaluation metrics, trajectory loading,
pose evaluation, trajectory reproduction validation, and flex body data access.

Simulation Recording and Evaluation (NEW):
    SimulationRecorder: Record PID-controlled simulations with state and tracking data.
    RecordingConfig: Configuration for simulation recording.
    RecordingResult: Results from a recording session.
    EvaluationRunner: Compute metrics from recorded simulations.
    EvaluationConfig: Configuration for evaluation run.
    EvaluationResults: Results from evaluation with metrics and aggregates.

State Extraction:
    TRACKING_COMPONENTS: Minimal state for tracking analysis.
    EVALUATION_COMPONENTS: Complete state for metric computation.
    DEFAULT_COMPONENTS: Core state for replay and basic metrics.
    FULL_REPLAY_COMPONENTS: Complete state to avoid recomputation.

Flex Data Access (flexcomp_data module):
    FlexcompData: Shared accessor for compiled flex body data from MuJoCo's
        flex_* and flexvert_* arrays. Named "Flexcomp" to align with MJCF
        source file terminology (``<flexcomp>``), but operates on compiled
        ``<flex>`` representations.

    FlexFilter: Filter for selecting flex bodies by name, prefix, or all.
    FlexFilterType: Enum of filter matching modes (NAME, PREFIX, ALL).
    FlexcompInfo: Metadata container for a matched flex body.

    Assumption verification classes for lattice-to-continuum mapping:
        VerificationFlags, AssumptionCheck, AssumptionReport, AssumptionStatus,
        MeshQuality

Trajectory Reproduction Validation (trajectory_reproduction module):
    ValidationConfig: Configuration for trajectory reproduction validation.
    ValidationResults: Results from validation with tracking metrics.
    TrajectoryReproductionValidator: Orchestrator for validation pipeline.
"""

from exoforge_evaluation.core.base_metric import (
    BaseMetric,
    MetricResult,
    RecordingArrays,
)
from exoforge_evaluation.core.evaluation_runner import (
    EvaluationConfig,
    EvaluationResults,
    EvaluationRunner,
    MetricCategory,
    MetricSpec,
    MetricTimeSeries,
    RecordingReader,
    evaluate_recording,
)
from exoforge_evaluation.core.flexcomp_data import (
    # Assumption verification types
    AssumptionCheck,
    AssumptionReport,
    AssumptionStatus,
    FlexcompData,
    # Flex body filter types
    FlexcompInfo,
    FlexFilter,
    FlexFilterType,
    MeshQuality,
    VerificationFlags,
)
from exoforge_evaluation.core.pose_evaluator import (
    EvaluationConfig as PoseEvaluationConfig,
    EvaluationResults as PoseEvaluationResults,
    PoseEvaluator,
)
from exoforge_evaluation.core.protocols import (
    ScalarFieldData,
    ScalarFieldType,
    VisualizableMetric,
)
from exoforge_evaluation.core.simulation_recorder import (
    RecordingConfig,
    RecordingResult,
    SimulationRecorder,
    run_recorded_simulation,
)
from exoforge_evaluation.core.state_extractor import (
    DEFAULT_COMPONENTS,
    EVALUATION_COMPONENTS,
    FULL_REPLAY_COMPONENTS,
    TRACKING_COMPONENTS,
    extract_state,
)
from exoforge_evaluation.core.state_recorder import StateRecorder
from exoforge_evaluation.core.trajectory_loader import (
    TrajectoryData,
    TrajectoryLoader,
)
from exoforge_evaluation.core.trajectory_reproduction import (
    TrajectoryReproductionValidator,
    ValidationConfig,
    ValidationResults,
)

__all__ = [
    "BaseMetric",
    "MetricResult",
    "RecordingArrays",
    "TrajectoryData",
    "TrajectoryLoader",
    # Pose evaluation (renamed to avoid conflict)
    "PoseEvaluationConfig",
    "PoseEvaluationResults",
    "PoseEvaluator",
    # Trajectory reproduction validation
    "TrajectoryReproductionValidator",
    "ValidationConfig",
    "ValidationResults",
    # Visualization protocols
    "ScalarFieldData",
    "ScalarFieldType",
    "VisualizableMetric",
    # Flex body data access
    "FlexcompData",
    "FlexcompInfo",
    "FlexFilter",
    "FlexFilterType",
    # Assumption verification
    "AssumptionCheck",
    "AssumptionReport",
    "AssumptionStatus",
    "MeshQuality",
    "VerificationFlags",
    # State extraction
    "DEFAULT_COMPONENTS",
    "FULL_REPLAY_COMPONENTS",
    "TRACKING_COMPONENTS",
    "EVALUATION_COMPONENTS",
    "extract_state",
    "StateRecorder",
    # Simulation recording
    "SimulationRecorder",
    "RecordingConfig",
    "RecordingResult",
    "run_recorded_simulation",
    # Evaluation
    "EvaluationRunner",
    "EvaluationConfig",
    "EvaluationResults",
    "MetricSpec",
    "MetricTimeSeries",
    "MetricCategory",
    "RecordingReader",
    "evaluate_recording",
]
