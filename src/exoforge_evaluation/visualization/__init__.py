# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Visualization tools for evaluation results."""

from exoforge_evaluation.visualization.flexcomp_viz import (
    create_displacement_animation,
    create_scalar_field,
    quick_show_displacement,
    quick_show_strain,
    visualize_comparison,
)
from exoforge_evaluation.visualization.frame_pacer import FramePacer, VariableRatePacer
from exoforge_evaluation.visualization.key_handler import (
    KEY_LEFT,
    KEY_Q,
    KEY_R,
    KEY_RIGHT,
    KEY_S,
    KEY_SPACE,
    KEY_V,
    KeyHandler,
    PlaybackState,
)
from exoforge_evaluation.visualization.mesh_visualizer import MeshVisualizer
from exoforge_evaluation.visualization.metric_viewer import (
    FlexcompWireframeSource,
    GeomWireframeSource,
    MetricViewer,
    MetricWindow,
    WireframeSource,
)

try:
    from exoforge_evaluation.visualization.synced_simulation import (
        SimulationConfig,
        SyncedPlayback,
        SyncedSimulation,
        VideoLayout,
        VideoRecorder,
    )
except ImportError:  # pragma: no cover - optional qtpy for playback UI
    SimulationConfig = None  # type: ignore[misc, assignment]
    SyncedPlayback = None  # type: ignore[misc, assignment]
    SyncedSimulation = None  # type: ignore[misc, assignment]
    VideoLayout = None  # type: ignore[misc, assignment]
    VideoRecorder = None  # type: ignore[misc, assignment]

__all__ = [
    # Core visualizer
    "MeshVisualizer",
    # Synchronized visualization
    "MetricViewer",
    "MetricWindow",
    "WireframeSource",
    "FlexcompWireframeSource",
    "GeomWireframeSource",
    "SimulationConfig",
    "SyncedPlayback",
    "SyncedSimulation",
    "VideoLayout",
    "VideoRecorder",
    # Utilities
    "KeyHandler",
    "PlaybackState",
    "FramePacer",
    "VariableRatePacer",
    # Key constants
    "KEY_SPACE",
    "KEY_RIGHT",
    "KEY_LEFT",
    "KEY_R",
    "KEY_Q",
    "KEY_V",
    "KEY_S",
    # Convenience functions
    "quick_show_displacement",
    "quick_show_strain",
    "create_displacement_animation",
    "visualize_comparison",
    "create_scalar_field",
]
