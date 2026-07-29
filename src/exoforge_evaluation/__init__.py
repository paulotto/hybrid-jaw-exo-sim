# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Exoforge Evaluation Package.

Provides metrics and visualization tools for evaluating jaw exoskeleton designs.
"""

__version__ = "0.1.0"

from exoforge_evaluation.core.base_metric import BaseMetric, MetricResult
from exoforge_evaluation.core.flexcomp_data import (
    # Assumption verification types
    AssumptionCheck,
    AssumptionReport,
    AssumptionStatus,
    FlexcompData,
    MeshQuality,
    VerificationFlags,
)
from exoforge_evaluation.core.pose_evaluator import (
    EvaluationConfig,
    EvaluationResults,
    PoseEvaluator,
)
from exoforge_evaluation.core.protocols import (
    ScalarFieldData,
    ScalarFieldType,
    VisualizableMetric,
)
from exoforge_evaluation.core.trajectory_loader import (
    TrajectoryData,
    TrajectoryLoader,
)
from exoforge_evaluation.visualization.flexcomp_viz import (
    FlexcompVisualizer,
    create_flexcomp_displacement_visualizer,
)
from exoforge_evaluation.visualization.mesh_visualizer import MeshVisualizer

__all__ = [
    # Core
    "BaseMetric",
    "MetricResult",
    "TrajectoryData",
    "TrajectoryLoader",
    "EvaluationConfig",
    "EvaluationResults",
    "PoseEvaluator",
    "FlexcompData",
    "ScalarFieldData",
    "ScalarFieldType",
    "VisualizableMetric",
    # Assumption verification
    "AssumptionCheck",
    "AssumptionReport",
    "AssumptionStatus",
    "MeshQuality",
    "VerificationFlags",
    # Visualization
    "FlexcompVisualizer",
    "create_flexcomp_displacement_visualizer",
    "MeshVisualizer",
]
