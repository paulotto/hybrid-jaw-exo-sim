#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Playback Controller Widget
===========================

Provides a video-player-style Qt controller for SyncedPlayback with:
- Timeline slider for frame navigation
- Transport buttons (first, step-back, play/pause, step-forward, last)
- Speed control spinbox
- In/Out markers for export range selection
- Export and Screenshot buttons

The controller uses an internal QTimer for autonomous UI sync with
PlaybackState, avoiding tight coupling with the main playback loop.

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Optional

from qtpy.QtCore import (
    Qt,
    QTimer,
    Signal as QtSignal,  # type: ignore[attr-defined]
)
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from exoforge_evaluation.visualization.key_handler import PlaybackState

logger = logging.getLogger(__name__)


# Resolution presets: name -> (width, height)
RESOLUTION_PRESETS = {
    "720p (1280×720)": (1280, 720),
    "1080p (1920×1080)": (1920, 1080),
    "4K (3840×2160)": (3840, 2160),
    "Custom": None,
}

# Common colormaps for metric visualization (ordered by scientific utility)
COLORMAPS = [
    # Sequential - perceptually uniform (recommended for positive-only metrics)
    "plasma",  # Brighter low-end than viridis, good for deformation
    "viridis",  # Classic perceptually uniform, colorblind-safe
    "inferno",  # High contrast, good for energy metrics
    "magma",  # Similar to inferno but more muted
    "cividis",  # Colorblind-optimized blue→yellow
    # Sequential - heat mapping (good for pressure/force)
    "YlOrRd",  # Yellow→Orange→Red, intuitive for pressure
    "hot",  # Black→Red→Yellow→White, high contrast
    "Reds",  # White→Red, simple sequential
    "OrRd",  # Orange→Red, warm tones
    # Diverging (for signed data centered at zero)
    "coolwarm",  # Blue→White→Red, symmetric
    "RdBu",  # Red→Blue diverging
    "RdYlBu",  # Red→Yellow→Blue
    "Spectral",  # Full spectrum diverging
    # Other
    "turbo",  # Improved rainbow-like
    "jet",  # Classic rainbow (not perceptually uniform)
    "batlow",  # Scientific colormap by Crameri
]

# Background color presets: name -> (R, G, B) 0-1 range
BACKGROUND_PRESETS = {
    "White": (1.0, 1.0, 1.0),
    "Light Gray": (0.9, 0.9, 0.9),
    "Gray": (0.5, 0.5, 0.5),
    "Dark Gray": (0.2, 0.2, 0.2),
    "Black": (0.0, 0.0, 0.0),
    "Light Blue": (0.9, 0.95, 1.0),
}

# Text color presets for scalar bar labels: name -> (R, G, B) 0-1 range
TEXT_COLOR_PRESETS = {
    "Black": (0.0, 0.0, 0.0),
    "White": (1.0, 1.0, 1.0),
    "Dark Gray": (0.2, 0.2, 0.2),
    "Light Gray": (0.8, 0.8, 0.8),
    "Red": (1.0, 0.0, 0.0),
    "Blue": (0.0, 0.0, 1.0),
}

# Layout mode options
LAYOUT_MODES = ["horizontal", "vertical", "grid", "separate"]


@dataclass
class ExportConfig:
    """Configuration for video export.

    Attributes:
        output_path: Output video file path (.mp4, .gif).
        fps: Frames per second in output video.
        resolution: Video resolution (width, height).
        layout: VideoLayout configuration for frame stitching.
        speed: Playback speed multiplier (>1 = faster, <1 = slower).
        start_frame: First frame to export (0-indexed).
        end_frame: Last frame to export (exclusive). None = all frames.
        progress_callback: Called with progress 0.0-1.0 during export.
    """

    output_path: Path
    fps: int = 30
    resolution: tuple[int, int] = (1920, 1080)
    layout_mode: str = "horizontal"
    speed: float = 1.0
    start_frame: int = 0
    end_frame: Optional[int] = None
    progress_callback: Optional[Callable[[float], None]] = None

    def __post_init__(self) -> None:
        """Convert output_path to Path if string."""
        if isinstance(self.output_path, str):
            self.output_path = Path(self.output_path)


@dataclass
class ScreenshotConfig:
    """Configuration for screenshot export.

    Attributes:
        output_template: Output path template with {frame} placeholder.
            E.g., "output/frame_{frame:05d}.png"
        resolution: Screenshot resolution (width, height).
        layout_mode: Layout mode for combining MuJoCo + metrics.
        frame_indices: List of frame indices to export. None = current only.
        include_mujoco: Whether to include MuJoCo viewer in screenshot.
        include_metrics: Whether to include metric windows in screenshot.
        progress_callback: Called with progress 0.0-1.0 during export.
    """

    output_template: str
    resolution: tuple[int, int] = (1920, 1080)
    layout_mode: str = "horizontal"
    frame_indices: Optional[List[int]] = None
    include_mujoco: bool = True
    include_metrics: bool = True
    progress_callback: Optional[Callable[[float], None]] = None

    def get_output_path(self, frame_index: int) -> Path:
        """Get output path for a specific frame.

        Args:
            frame_index: Frame index to format into template.

        Returns:
            Path with frame index substituted.
        """
        return Path(self.output_template.format(frame=frame_index))


class PlaybackController(QWidget):
    """Video-player-style playback controller widget.

    Provides transport controls, timeline slider, speed adjustment,
    and export functionality for SyncedPlayback.

    Signals:
        export_requested: Emitted when user clicks Export with config.
        screenshot_requested: Emitted when user clicks Screenshot with config.
        frame_changed: Emitted when user changes frame via slider.

    Attributes:
        state: PlaybackState being controlled.
        timestep: Simulation timestep for time display.
        max_frames: Total number of frames in recording.

    Example:
        controller = PlaybackController(state, timestep=0.001, max_frames=1000)
        controller.export_requested.connect(handle_export)
        controller.show()
    """

    # Signals
    export_requested = QtSignal(object)  # ExportConfig
    screenshot_requested = QtSignal(object)  # ScreenshotConfig
    frame_changed = QtSignal(int)  # frame_index
    colormap_changed = QtSignal(str)  # colormap name (global, applies to all)
    per_metric_colormap_changed = QtSignal(
        str, int, bool
    )  # (cmap, window_index, inverted)
    clim_changed = QtSignal(
        float, float, int
    )  # (min, max, window_index) for fixed clim
    auto_clim_changed = QtSignal(
        int, bool
    )  # (window_index, is_auto) for auto-scaling toggle
    background_changed = QtSignal(tuple)  # (R, G, B) tuple
    text_color_changed = QtSignal(tuple)  # (R, G, B) tuple
    font_scale_changed = QtSignal(float)  # font scale factor
    save_view_requested = QtSignal(str)  # filepath to save camera views
    load_view_requested = QtSignal(str)  # filepath to load camera views
    sync_views_requested = QtSignal(str)  # source metric name to sync all views from
    colormap_settings_changed = (
        QtSignal()
    )  # emitted when colormap settings are loaded from file
    trajectory_settings_changed = QtSignal(
        dict
    )  # emitted when trajectory visualization settings change

    def __init__(
        self,
        state: PlaybackState,
        timestep: float = 0.001,
        max_frames: int = 1,
        parent: Optional[QWidget] = None,
    ) -> None:
        """Initialize playback controller.

        Args:
            state: PlaybackState to control.
            timestep: Simulation timestep for time display.
            max_frames: Total number of frames in recording.
            parent: Parent widget.
        """
        super().__init__(parent)
        self._state = state
        self._timestep = timestep
        self._max_frames = max(1, max_frames)

        # In/Out markers for export range
        self._in_marker: Optional[int] = None
        self._out_marker: Optional[int] = None

        # Prevent recursive updates
        self._updating_from_state = False
        self._updating_from_slider = False

        self._setup_ui()
        self._connect_signals()
        self._start_sync_timer()

        # Set window properties
        self.setWindowTitle("Playback Controller")
        self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)

    def _setup_ui(self) -> None:
        """Create and arrange UI widgets."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Frame info and time display
        self._frame_label = QLabel("Frame 0 / 0 • 0.000s")
        self._frame_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._frame_label)

        # Timeline slider
        self._slider = QSlider(Qt.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(max(0, self._max_frames - 1))
        self._slider.setValue(0)
        self._slider.setTickPosition(QSlider.TicksBelow)
        self._slider.setTickInterval(max(1, self._max_frames // 20))
        layout.addWidget(self._slider)

        # Transport controls row
        transport_layout = QHBoxLayout()
        transport_layout.setSpacing(4)

        # First frame button
        self._btn_first = QPushButton("⏮")
        self._btn_first.setFixedWidth(40)
        self._btn_first.setToolTip("Go to first frame")
        transport_layout.addWidget(self._btn_first)

        # Step back button
        self._btn_step_back = QPushButton("◀◀")
        self._btn_step_back.setFixedWidth(40)
        self._btn_step_back.setToolTip("Step backward")
        transport_layout.addWidget(self._btn_step_back)

        # Play/Pause button
        self._btn_play_pause = QPushButton("▶")
        self._btn_play_pause.setFixedWidth(50)
        self._btn_play_pause.setToolTip("Play/Pause")
        transport_layout.addWidget(self._btn_play_pause)

        # Step forward button
        self._btn_step_forward = QPushButton("▶▶")
        self._btn_step_forward.setFixedWidth(40)
        self._btn_step_forward.setToolTip("Step forward")
        transport_layout.addWidget(self._btn_step_forward)

        # Last frame button
        self._btn_last = QPushButton("⏭")
        self._btn_last.setFixedWidth(40)
        self._btn_last.setToolTip("Go to last frame")
        transport_layout.addWidget(self._btn_last)

        transport_layout.addStretch()

        # Speed control
        transport_layout.addWidget(QLabel("Speed:"))
        self._speed_spinbox = QDoubleSpinBox()
        self._speed_spinbox.setRange(0.1, 10.0)
        self._speed_spinbox.setSingleStep(0.25)
        self._speed_spinbox.setValue(self._state.speed)
        self._speed_spinbox.setSuffix("×")
        self._speed_spinbox.setFixedWidth(80)
        transport_layout.addWidget(self._speed_spinbox)

        layout.addLayout(transport_layout)

        # Markers and export row
        marker_layout = QHBoxLayout()
        marker_layout.setSpacing(4)

        # In marker button
        self._btn_mark_in = QPushButton("[ In")
        self._btn_mark_in.setFixedWidth(50)
        self._btn_mark_in.setToolTip("Set in-point at current frame")
        marker_layout.addWidget(self._btn_mark_in)

        # Out marker button
        self._btn_mark_out = QPushButton("Out ]")
        self._btn_mark_out.setFixedWidth(50)
        self._btn_mark_out.setToolTip("Set out-point at current frame")
        marker_layout.addWidget(self._btn_mark_out)

        # Clear markers button
        self._btn_clear_markers = QPushButton("Clear")
        self._btn_clear_markers.setFixedWidth(50)
        self._btn_clear_markers.setToolTip("Clear in/out markers")
        marker_layout.addWidget(self._btn_clear_markers)

        # Marker info label
        self._marker_label = QLabel("")
        self._marker_label.setStyleSheet("color: gray;")
        marker_layout.addWidget(self._marker_label)

        marker_layout.addStretch()

        # Screenshot button
        self._btn_screenshot = QPushButton("📷 Screenshot")
        self._btn_screenshot.setToolTip("Take screenshot of current frame")
        marker_layout.addWidget(self._btn_screenshot)

        # Export button
        self._btn_export = QPushButton("🎬 Export...")
        self._btn_export.setToolTip("Export video or screenshot sequence")
        marker_layout.addWidget(self._btn_export)

        layout.addLayout(marker_layout)

        # Export status row (hidden by default)
        self._export_status_widget = QWidget()
        export_status_layout = QHBoxLayout(self._export_status_widget)
        export_status_layout.setContentsMargins(0, 0, 0, 0)
        export_status_layout.setSpacing(8)

        self._export_status_label = QLabel("Exporting...")
        self._export_status_label.setStyleSheet("color: #0066cc; font-weight: bold;")
        export_status_layout.addWidget(self._export_status_label)

        self._export_progress_bar = QProgressBar()
        self._export_progress_bar.setRange(0, 100)
        self._export_progress_bar.setValue(0)
        self._export_progress_bar.setTextVisible(True)
        export_status_layout.addWidget(self._export_progress_bar, stretch=1)

        self._export_status_widget.setVisible(False)
        layout.addWidget(self._export_status_widget)

        # Visualization settings row (collapsible)
        self._viz_settings_group = QGroupBox("Visualization Settings")
        self._viz_settings_group.setCheckable(True)
        self._viz_settings_group.setChecked(False)  # Collapsed by default
        viz_layout = QHBoxLayout()
        viz_layout.setSpacing(10)

        # Colormap selector
        viz_layout.addWidget(QLabel("Colormap:"))
        self._colormap_combo = QComboBox()
        self._colormap_combo.addItems(COLORMAPS)
        self._colormap_combo.setCurrentText("viridis")
        self._colormap_combo.setToolTip("Colormap for metric visualization")
        self._colormap_combo.setFixedWidth(100)
        viz_layout.addWidget(self._colormap_combo)

        viz_layout.addSpacing(20)

        # Background color selector
        viz_layout.addWidget(QLabel("Background:"))
        self._background_combo = QComboBox()
        self._background_combo.addItems(BACKGROUND_PRESETS.keys())
        self._background_combo.setCurrentText("White")
        self._background_combo.setToolTip("Background color for metric windows")
        self._background_combo.setFixedWidth(100)
        viz_layout.addWidget(self._background_combo)

        viz_layout.addSpacing(20)

        # Text color selector
        viz_layout.addWidget(QLabel("Text:"))
        self._text_color_combo = QComboBox()
        self._text_color_combo.addItems(TEXT_COLOR_PRESETS.keys())
        self._text_color_combo.setCurrentText("Black")
        self._text_color_combo.setToolTip("Text color for metric scalar bars")
        self._text_color_combo.setFixedWidth(100)
        viz_layout.addWidget(self._text_color_combo)

        viz_layout.addSpacing(20)

        # Font scale control
        viz_layout.addWidget(QLabel("Font:"))
        self._font_scale_spinbox = QDoubleSpinBox()
        self._font_scale_spinbox.setRange(0.5, 3.0)
        self._font_scale_spinbox.setSingleStep(0.1)
        self._font_scale_spinbox.setValue(1.0)
        self._font_scale_spinbox.setSuffix("×")
        self._font_scale_spinbox.setToolTip(
            "Font scale for scalar bar text (1.0 = default)"
        )
        self._font_scale_spinbox.setFixedWidth(70)
        viz_layout.addWidget(self._font_scale_spinbox)

        viz_layout.addSpacing(20)

        # Save/Load camera view buttons
        self._btn_save_view = QPushButton("💾 Save View")
        self._btn_save_view.setToolTip("Save camera views to file")
        viz_layout.addWidget(self._btn_save_view)

        self._btn_load_view = QPushButton("📂 Load View")
        self._btn_load_view.setToolTip("Load camera views from file")
        viz_layout.addWidget(self._btn_load_view)

        viz_layout.addSpacing(20)

        # Sync views from selected metric
        viz_layout.addWidget(QLabel("Sync from:"))
        self._sync_view_combo = QComboBox()
        self._sync_view_combo.setToolTip(
            "Select metric window to copy camera view from"
        )
        self._sync_view_combo.setFixedWidth(120)
        self._sync_view_combo.setEnabled(False)  # Disabled until metrics are set
        viz_layout.addWidget(self._sync_view_combo)

        self._btn_sync_views = QPushButton("📷 Apply to All")
        self._btn_sync_views.setToolTip(
            "Apply selected metric's camera view to all other metric windows"
        )
        self._btn_sync_views.setEnabled(False)  # Disabled until metrics are set
        viz_layout.addWidget(self._btn_sync_views)

        viz_layout.addStretch()

        self._viz_settings_group.setLayout(viz_layout)
        layout.addWidget(self._viz_settings_group)

        # Per-metric colormap settings (expandable section)
        self._per_metric_group = QGroupBox("Per-Metric Colormaps")
        self._per_metric_group.setCheckable(True)
        self._per_metric_group.setChecked(False)  # Collapsed by default
        self._per_metric_layout = QVBoxLayout()
        self._per_metric_layout.setSpacing(5)

        # Placeholder label (shown when no metrics are set)
        self._per_metric_placeholder = QLabel("No metrics configured")
        self._per_metric_placeholder.setStyleSheet("color: gray; font-style: italic;")
        self._per_metric_layout.addWidget(self._per_metric_placeholder)

        self._per_metric_group.setLayout(self._per_metric_layout)
        layout.addWidget(self._per_metric_group)

        # Storage for per-metric controls (populated when set_metric_titles is called)
        self._per_metric_colormap_combos: list[QComboBox] = []
        self._per_metric_invert_checkboxes: list[QCheckBox] = []
        self._per_metric_labels: list[QLabel] = []
        self._per_metric_rows: list[QWidget] = []
        self._per_metric_clim_min_spins: list[QDoubleSpinBox] = []
        self._per_metric_clim_max_spins: list[QDoubleSpinBox] = []
        self._per_metric_auto_checkboxes: list[QCheckBox] = []

        # Trajectory visualization settings (collapsible)
        self._trajectory_group = QGroupBox("Trajectory Visualization")
        self._trajectory_group.setCheckable(True)
        self._trajectory_group.setChecked(False)  # Collapsed by default
        traj_layout = QVBoxLayout()
        traj_layout.setSpacing(8)

        # Enable trajectory checkbox (main toggle)
        self._trajectory_enabled_checkbox = QCheckBox("Enable trajectory overlay")
        self._trajectory_enabled_checkbox.setChecked(False)
        self._trajectory_enabled_checkbox.setToolTip(
            "Show reference and actual trajectory paths in the viewer"
        )
        traj_layout.addWidget(self._trajectory_enabled_checkbox)

        # First row: Reference and Actual toggles
        traj_row1 = QHBoxLayout()
        traj_row1.setSpacing(15)

        self._trajectory_show_reference = QCheckBox("Show reference path")
        self._trajectory_show_reference.setChecked(True)
        self._trajectory_show_reference.setToolTip("Show target/desired trajectory (cyan)")
        traj_row1.addWidget(self._trajectory_show_reference)

        self._trajectory_show_actual = QCheckBox("Show actual path")
        self._trajectory_show_actual.setChecked(True)
        self._trajectory_show_actual.setToolTip("Show recorded/tracked trajectory (green)")
        traj_row1.addWidget(self._trajectory_show_actual)

        self._trajectory_show_actual_complete = QCheckBox("Complete")
        self._trajectory_show_actual_complete.setChecked(False)
        self._trajectory_show_actual_complete.setToolTip(
            "Show complete trajectory statically (all frames, like reference). "
            "When unchecked, shows sliding window trail."
        )
        traj_row1.addWidget(self._trajectory_show_actual_complete)

        self._trajectory_show_markers = QCheckBox("Show markers")
        self._trajectory_show_markers.setChecked(True)
        self._trajectory_show_markers.setToolTip("Show sphere markers at current positions")
        traj_row1.addWidget(self._trajectory_show_markers)

        traj_row1.addStretch()
        traj_layout.addLayout(traj_row1)

        # Second row: Numeric parameters
        traj_row2 = QHBoxLayout()
        traj_row2.setSpacing(10)

        traj_row2.addWidget(QLabel("Trail length:"))
        self._trajectory_trail_length = QSpinBox()
        self._trajectory_trail_length.setRange(1, 1000)
        self._trajectory_trail_length.setValue(100)
        self._trajectory_trail_length.setToolTip("Number of frames in actual trajectory trail")
        self._trajectory_trail_length.setFixedWidth(70)
        traj_row2.addWidget(self._trajectory_trail_length)

        traj_row2.addSpacing(15)

        traj_row2.addWidget(QLabel("Ref. subsample:"))
        self._trajectory_ref_subsample = QSpinBox()
        self._trajectory_ref_subsample.setRange(1, 100)
        self._trajectory_ref_subsample.setValue(5)
        self._trajectory_ref_subsample.setToolTip("LOD: show every Nth point of reference path")
        self._trajectory_ref_subsample.setFixedWidth(60)
        traj_row2.addWidget(self._trajectory_ref_subsample)

        traj_row2.addSpacing(15)

        traj_row2.addWidget(QLabel("Line width:"))
        self._trajectory_line_width = QDoubleSpinBox()
        self._trajectory_line_width.setRange(0.5, 10.0)
        self._trajectory_line_width.setSingleStep(0.5)
        self._trajectory_line_width.setDecimals(1)
        self._trajectory_line_width.setValue(2.0)
        self._trajectory_line_width.setToolTip("Line width in pixels")
        self._trajectory_line_width.setFixedWidth(60)
        traj_row2.addWidget(self._trajectory_line_width)

        traj_row2.addSpacing(15)

        traj_row2.addWidget(QLabel("Marker size:"))
        self._trajectory_marker_size = QDoubleSpinBox()
        self._trajectory_marker_size.setRange(0.001, 0.02)
        self._trajectory_marker_size.setSingleStep(0.001)
        self._trajectory_marker_size.setDecimals(3)
        self._trajectory_marker_size.setValue(0.003)
        self._trajectory_marker_size.setToolTip("Marker sphere radius in meters")
        self._trajectory_marker_size.setFixedWidth(80)
        traj_row2.addWidget(self._trajectory_marker_size)

        traj_row2.addStretch()
        traj_layout.addLayout(traj_row2)

        self._trajectory_group.setLayout(traj_layout)
        layout.addWidget(self._trajectory_group)

        # Set minimum size
        self.setMinimumWidth(500)

    def _connect_signals(self) -> None:
        """Connect widget signals to handlers."""
        # Slider
        self._slider.valueChanged.connect(self._on_slider_changed)

        # Transport buttons
        self._btn_first.clicked.connect(self._on_first_clicked)
        self._btn_step_back.clicked.connect(self._on_step_back_clicked)
        self._btn_play_pause.clicked.connect(self._on_play_pause_clicked)
        self._btn_step_forward.clicked.connect(self._on_step_forward_clicked)
        self._btn_last.clicked.connect(self._on_last_clicked)

        # Speed spinbox
        self._speed_spinbox.valueChanged.connect(self._on_speed_changed)

        # Markers
        self._btn_mark_in.clicked.connect(self._on_mark_in_clicked)
        self._btn_mark_out.clicked.connect(self._on_mark_out_clicked)
        self._btn_clear_markers.clicked.connect(self._on_clear_markers_clicked)

        # Export buttons
        self._btn_screenshot.clicked.connect(self._on_screenshot_clicked)
        self._btn_export.clicked.connect(self._on_export_clicked)

        # Visualization settings
        self._colormap_combo.currentTextChanged.connect(self._on_colormap_changed)
        self._background_combo.currentTextChanged.connect(self._on_background_changed)
        self._text_color_combo.currentTextChanged.connect(self._on_text_color_changed)
        self._font_scale_spinbox.valueChanged.connect(self._on_font_scale_changed)
        self._btn_save_view.clicked.connect(self._on_save_view_clicked)
        self._btn_load_view.clicked.connect(self._on_load_view_clicked)
        self._btn_sync_views.clicked.connect(self._on_sync_views_clicked)

        # Trajectory visualization settings
        self._trajectory_enabled_checkbox.stateChanged.connect(
            self._on_trajectory_settings_changed
        )
        self._trajectory_show_reference.stateChanged.connect(
            self._on_trajectory_settings_changed
        )
        self._trajectory_show_actual.stateChanged.connect(
            self._on_trajectory_settings_changed
        )
        self._trajectory_show_actual_complete.stateChanged.connect(
            self._on_trajectory_settings_changed
        )
        self._trajectory_show_markers.stateChanged.connect(
            self._on_trajectory_settings_changed
        )
        self._trajectory_trail_length.valueChanged.connect(
            self._on_trajectory_settings_changed
        )
        self._trajectory_ref_subsample.valueChanged.connect(
            self._on_trajectory_settings_changed
        )
        self._trajectory_line_width.valueChanged.connect(
            self._on_trajectory_settings_changed
        )
        self._trajectory_marker_size.valueChanged.connect(
            self._on_trajectory_settings_changed
        )

    def _start_sync_timer(self) -> None:
        """Start timer for periodic UI sync from PlaybackState."""
        self._sync_timer = QTimer(self)
        self._sync_timer.timeout.connect(self._sync_from_state)
        self._sync_timer.start(50)  # 50ms = 20 Hz

    def _sync_from_state(self) -> None:
        """Synchronize UI from PlaybackState (called by timer)."""
        if self._updating_from_slider:
            return

        self._updating_from_state = True
        try:
            # Update slider
            if self._slider.value() != self._state.frame_index:
                self._slider.setValue(self._state.frame_index)

            # Update frame label
            frame = self._state.frame_index
            time_s = frame * self._timestep
            self._frame_label.setText(
                f"Frame {frame} / {self._max_frames - 1} • {time_s:.3f}s"
            )

            # Update play/pause button
            self._btn_play_pause.setText("⏸" if not self._state.paused else "▶")

            # Update speed spinbox
            if abs(self._speed_spinbox.value() - self._state.speed) > 0.01:
                self._speed_spinbox.setValue(self._state.speed)

        finally:
            self._updating_from_state = False

    def sync_from_state(self) -> None:
        """Public method to force immediate UI sync from PlaybackState."""
        self._sync_from_state()

    def _update_marker_label(self) -> None:
        """Update the marker info label."""
        parts = []
        if self._in_marker is not None:
            parts.append(f"In: {self._in_marker}")
        if self._out_marker is not None:
            parts.append(f"Out: {self._out_marker}")

        if parts:
            self._marker_label.setText(" | ".join(parts))
        else:
            self._marker_label.setText("")

    # --- Slot handlers ---

    def _on_slider_changed(self, value: int) -> None:
        """Handle slider value change."""
        if self._updating_from_state:
            return

        self._updating_from_slider = True
        try:
            self._state.frame_index = value
            self.frame_changed.emit(value)
        finally:
            self._updating_from_slider = False

    def _on_first_clicked(self) -> None:
        """Go to first frame."""
        self._state.frame_index = 0
        self.frame_changed.emit(0)

    def _on_step_back_clicked(self) -> None:
        """Step back one frame."""
        if self._state.frame_index > 0:
            self._state.frame_index -= 1
            self.frame_changed.emit(self._state.frame_index)

    def _on_play_pause_clicked(self) -> None:
        """Toggle play/pause."""
        self._state.toggle_pause()

    def _on_step_forward_clicked(self) -> None:
        """Step forward one frame."""
        if self._state.frame_index < self._max_frames - 1:
            self._state.frame_index += 1
            self.frame_changed.emit(self._state.frame_index)

    def _on_last_clicked(self) -> None:
        """Go to last frame."""
        self._state.frame_index = self._max_frames - 1
        self.frame_changed.emit(self._state.frame_index)

    def _on_speed_changed(self, value: float) -> None:
        """Handle speed spinbox change."""
        if not self._updating_from_state:
            self._state.speed = value

    def _on_mark_in_clicked(self) -> None:
        """Set in-point at current frame."""
        self._in_marker = self._state.frame_index
        # Ensure in <= out
        if self._out_marker is not None and self._in_marker > self._out_marker:
            self._out_marker = None
        self._update_marker_label()

    def _on_mark_out_clicked(self) -> None:
        """Set out-point at current frame."""
        self._out_marker = self._state.frame_index
        # Ensure in <= out
        if self._in_marker is not None and self._out_marker < self._in_marker:
            self._in_marker = None
        self._update_marker_label()

    def _on_clear_markers_clicked(self) -> None:
        """Clear in/out markers."""
        self._in_marker = None
        self._out_marker = None
        self._update_marker_label()

    def _on_screenshot_clicked(self) -> None:
        """Handle screenshot button click."""
        # Open file dialog for single screenshot
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Screenshot",
            f"screenshot_frame_{self._state.frame_index:05d}.png",
            "PNG Images (*.png);;JPEG Images (*.jpg *.jpeg)",
        )
        if path:
            config = ScreenshotConfig(
                output_template=path,
                frame_indices=[self._state.frame_index],
                layout_mode="separate",  # Save each window as separate file
            )
            self.screenshot_requested.emit(config)

    def _on_export_clicked(self) -> None:
        """Handle export button click - open export dialog."""
        dialog = ExportDialog(
            max_frames=self._max_frames,
            in_marker=self._in_marker,
            out_marker=self._out_marker,
            current_frame=self._state.frame_index,
            parent=self,
        )
        if dialog.exec_() == QDialog.Accepted:
            export_type = dialog.get_export_type()
            if export_type == "video":
                config = dialog.get_video_config()
                self.export_requested.emit(config)
            else:
                config = dialog.get_screenshot_config()
                self.screenshot_requested.emit(config)

    def _on_colormap_changed(self, colormap: str) -> None:
        """Handle global colormap selection change.

        Updates all per-metric controls to match the global selection
        and emits the colormap_changed signal.
        """
        # Update all per-metric combo boxes to the global colormap
        for combo in self._per_metric_colormap_combos:
            combo.blockSignals(True)
            combo.setCurrentText(colormap)
            combo.blockSignals(False)

        # Reset all invert checkboxes
        for cb in self._per_metric_invert_checkboxes:
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)

        logger.debug(
            "Global colormap changed to '%s', updated %d metrics",
            colormap,
            len(self._per_metric_colormap_combos),
        )
        self.colormap_changed.emit(colormap)

    def _on_background_changed(self, preset_name: str) -> None:
        """Handle background color selection change."""
        color = BACKGROUND_PRESETS.get(preset_name, (1.0, 1.0, 1.0))
        self.background_changed.emit(color)

    def _on_text_color_changed(self, preset_name: str) -> None:
        """Handle text color selection change."""
        color = TEXT_COLOR_PRESETS.get(preset_name, (0.0, 0.0, 0.0))
        self.text_color_changed.emit(color)

    def _on_font_scale_changed(self, value: float) -> None:
        """Handle font scale spinbox value change."""
        self.font_scale_changed.emit(value)

    def _on_save_view_clicked(self) -> None:
        """Handle save view button click."""
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Save Camera Views",
            "",
            "JSON Files (*.json);;All Files (*)",
        )
        if filepath:
            # Ensure .json extension
            if not filepath.endswith(".json"):
                filepath += ".json"
            self.save_view_requested.emit(filepath)

    def _on_load_view_clicked(self) -> None:
        """Handle load view button click."""
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Load Camera Views",
            "",
            "JSON Files (*.json);;All Files (*)",
        )
        if filepath:
            self.load_view_requested.emit(filepath)

    def _on_sync_views_clicked(self) -> None:
        """Handle sync views button click."""
        source_title = self._sync_view_combo.currentText()
        if source_title:
            self.sync_views_requested.emit(source_title)

    def _on_trajectory_settings_changed(self, _: int = 0) -> None:
        """Handle trajectory settings change (any control)."""
        settings = {
            "enabled": self._trajectory_enabled_checkbox.isChecked(),
            "show_reference": self._trajectory_show_reference.isChecked(),
            "show_actual": self._trajectory_show_actual.isChecked(),
            "show_actual_complete": self._trajectory_show_actual_complete.isChecked(),
            "show_markers": self._trajectory_show_markers.isChecked(),
            "trail_length": self._trajectory_trail_length.value(),
            "reference_subsample": self._trajectory_ref_subsample.value(),
            "line_width": self._trajectory_line_width.value(),
            "marker_size": self._trajectory_marker_size.value(),
        }
        self.trajectory_settings_changed.emit(settings)

    def get_trajectory_settings(self) -> dict:
        """Get current trajectory visualization settings.

        Returns:
            Dictionary with all trajectory settings.
        """
        return {
            "enabled": self._trajectory_enabled_checkbox.isChecked(),
            "show_reference": self._trajectory_show_reference.isChecked(),
            "show_actual": self._trajectory_show_actual.isChecked(),
            "show_markers": self._trajectory_show_markers.isChecked(),
            "trail_length": self._trajectory_trail_length.value(),
            "reference_subsample": self._trajectory_ref_subsample.value(),
            "line_width": self._trajectory_line_width.value(),
            "marker_size": self._trajectory_marker_size.value(),
        }

    def set_trajectory_settings(
        self,
        enabled: bool = False,
        show_reference: bool = True,
        show_actual: bool = True,
        show_actual_complete: bool = False,
        show_markers: bool = True,
        trail_length: int = 100,
        reference_subsample: int = 5,
        line_width: float = 0.002,
        marker_size: float = 0.003,
    ) -> None:
        """Set trajectory visualization settings (without emitting signal).

        Use this to initialize controller with config file values.

        Args:
            enabled: Enable trajectory overlay.
            show_reference: Show reference/target trajectory.
            show_actual: Show actual/recorded trajectory.
            show_actual_complete: Show complete trajectory statically (all frames, like reference).
            show_markers: Show current position markers.
            trail_length: Frames in actual trail (when show_actual_complete=False).
            reference_subsample: LOD for reference path.
            line_width: Line width in meters.
            marker_size: Marker radius in meters.
        """
        # Block signals to avoid triggering changes
        self._trajectory_enabled_checkbox.blockSignals(True)
        self._trajectory_show_reference.blockSignals(True)
        self._trajectory_show_actual.blockSignals(True)
        self._trajectory_show_actual_complete.blockSignals(True)
        self._trajectory_show_markers.blockSignals(True)
        self._trajectory_trail_length.blockSignals(True)
        self._trajectory_ref_subsample.blockSignals(True)
        self._trajectory_line_width.blockSignals(True)
        self._trajectory_marker_size.blockSignals(True)

        self._trajectory_enabled_checkbox.setChecked(enabled)
        self._trajectory_show_reference.setChecked(show_reference)
        self._trajectory_show_actual.setChecked(show_actual)
        self._trajectory_show_actual_complete.setChecked(show_actual_complete)
        self._trajectory_show_markers.setChecked(show_markers)
        self._trajectory_trail_length.setValue(trail_length)
        self._trajectory_ref_subsample.setValue(reference_subsample)
        self._trajectory_line_width.setValue(line_width)
        self._trajectory_marker_size.setValue(marker_size)

        # Unblock signals
        self._trajectory_enabled_checkbox.blockSignals(False)
        self._trajectory_show_reference.blockSignals(False)
        self._trajectory_show_actual.blockSignals(False)
        self._trajectory_show_actual_complete.blockSignals(False)
        self._trajectory_show_markers.blockSignals(False)
        self._trajectory_trail_length.blockSignals(False)
        self._trajectory_ref_subsample.blockSignals(False)
        self._trajectory_line_width.blockSignals(False)
        self._trajectory_marker_size.blockSignals(False)

    def set_metric_titles(
        self,
        titles: list[str],
        default_colormaps: Optional[list[str]] = None,
        default_clims: Optional[list[Optional[tuple[float, float]]]] = None,
    ) -> None:
        """Set available metric titles for view sync combo box and per-metric controls.

        Args:
            titles: List of metric window titles.
            default_colormaps: Optional list of default colormap names per metric.
            default_clims: Optional list of clim tuples per metric (None = auto).
        """
        self._sync_view_combo.blockSignals(True)
        self._sync_view_combo.clear()
        self._sync_view_combo.addItems(titles)
        self._sync_view_combo.blockSignals(False)

        # Enable/disable based on whether we have metrics
        has_metrics = len(titles) > 0
        self._sync_view_combo.setEnabled(has_metrics)
        self._btn_sync_views.setEnabled(has_metrics)

        # Update per-metric colormap controls
        self._update_per_metric_controls(titles, default_colormaps, default_clims)

    def _update_per_metric_controls(
        self,
        titles: list[str],
        default_colormaps: Optional[list[str]] = None,
        default_clims: Optional[list[Optional[tuple[float, float]]]] = None,
    ) -> None:
        """Update per-metric colormap controls for the given metric titles.

        Args:
            titles: List of metric window titles.
            default_colormaps: Optional list of default colormap names per metric.
            default_clims: Optional list of clim tuples per metric (None = auto).
        """
        # Clear existing controls
        for row in self._per_metric_rows:
            self._per_metric_layout.removeWidget(row)
            row.deleteLater()
        self._per_metric_rows.clear()
        self._per_metric_colormap_combos.clear()
        self._per_metric_invert_checkboxes.clear()
        self._per_metric_labels.clear()
        self._per_metric_clim_min_spins.clear()
        self._per_metric_clim_max_spins.clear()
        self._per_metric_auto_checkboxes.clear()

        # Show/hide placeholder
        if not titles:
            self._per_metric_placeholder.setVisible(True)
            return

        self._per_metric_placeholder.setVisible(False)

        # Create controls for each metric
        for i, title in enumerate(titles):
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)

            # Metric label
            label = QLabel(f"{title}:")
            label.setFixedWidth(120)
            row_layout.addWidget(label)
            self._per_metric_labels.append(label)

            # Colormap combo
            combo = QComboBox()
            combo.addItems(COLORMAPS)
            # Use passed default colormap, or 'viridis' as fallback
            default_cmap = (
                default_colormaps[i]
                if default_colormaps and i < len(default_colormaps)
                else "viridis"
            )
            combo.setCurrentText(default_cmap)
            combo.setFixedWidth(90)
            combo.setToolTip(f"Colormap for {title}")
            row_layout.addWidget(combo)
            self._per_metric_colormap_combos.append(combo)

            # Invert checkbox
            invert_cb = QCheckBox("Inv")
            invert_cb.setToolTip(f"Invert colormap for {title}")
            row_layout.addWidget(invert_cb)
            self._per_metric_invert_checkboxes.append(invert_cb)

            row_layout.addSpacing(10)

            # Clim controls: Auto checkbox + min/max spinboxes
            auto_cb = QCheckBox("Auto")
            auto_cb.setToolTip(f"Auto-scale color limits for {title}")
            row_layout.addWidget(auto_cb)
            self._per_metric_auto_checkboxes.append(auto_cb)

            # Get default clim for this metric
            default_clim = (
                default_clims[i]
                if default_clims
                and i < len(default_clims)
                and default_clims[i] is not None
                else None
            )

            # Min spinbox
            min_spin = QDoubleSpinBox()
            min_spin.setRange(-1e9, 1e9)
            min_spin.setDecimals(3)
            min_spin.setSingleStep(0.1)
            min_spin.setFixedWidth(75)
            min_spin.setToolTip(f"Minimum color limit for {title}")
            row_layout.addWidget(min_spin)
            self._per_metric_clim_min_spins.append(min_spin)

            row_layout.addWidget(QLabel("-"))

            # Max spinbox
            max_spin = QDoubleSpinBox()
            max_spin.setRange(-1e9, 1e9)
            max_spin.setDecimals(3)
            max_spin.setSingleStep(0.1)
            max_spin.setFixedWidth(75)
            max_spin.setToolTip(f"Maximum color limit for {title}")
            row_layout.addWidget(max_spin)
            self._per_metric_clim_max_spins.append(max_spin)

            # Set clim values and auto state
            if default_clim is not None:
                min_spin.setValue(default_clim[0])
                max_spin.setValue(default_clim[1])
                auto_cb.setChecked(False)
                min_spin.setEnabled(True)
                max_spin.setEnabled(True)
            else:
                min_spin.setValue(0.0)
                max_spin.setValue(1.0)
                auto_cb.setChecked(True)
                min_spin.setEnabled(False)
                max_spin.setEnabled(False)

            row_layout.addStretch()

            # Connect signals with index capture
            # Use lambda with default argument to capture current index
            combo.currentTextChanged.connect(
                lambda cmap, idx=i: self._on_per_metric_colormap_changed(idx, cmap)
            )
            invert_cb.toggled.connect(
                lambda checked, idx=i: self._on_per_metric_invert_changed(idx, checked)
            )
            auto_cb.toggled.connect(
                lambda checked, idx=i: self._on_per_metric_auto_changed(idx, checked)
            )
            min_spin.valueChanged.connect(
                lambda val, idx=i: self._on_per_metric_clim_changed(idx)
            )
            max_spin.valueChanged.connect(
                lambda val, idx=i: self._on_per_metric_clim_changed(idx)
            )

            self._per_metric_layout.addWidget(row_widget)
            self._per_metric_rows.append(row_widget)

        logger.debug("Created per-metric controls for %d metrics", len(titles))

    def _on_per_metric_colormap_changed(self, index: int, colormap: str) -> None:
        """Handle per-metric colormap change.

        Args:
            index: Metric window index.
            colormap: New colormap name.
        """
        inverted = False
        if index < len(self._per_metric_invert_checkboxes):
            inverted = self._per_metric_invert_checkboxes[index].isChecked()
        logger.debug(
            "Per-metric colormap changed: index=%d, cmap=%s, inverted=%s",
            index,
            colormap,
            inverted,
        )
        self.per_metric_colormap_changed.emit(colormap, index, inverted)

    def _on_per_metric_invert_changed(self, index: int, inverted: bool) -> None:
        """Handle per-metric invert checkbox change.

        Args:
            index: Metric window index.
            inverted: New inversion state.
        """
        colormap = "viridis"  # fallback
        if index < len(self._per_metric_colormap_combos):
            colormap = self._per_metric_colormap_combos[index].currentText()
        logger.debug(
            "Per-metric invert changed: index=%d, cmap=%s, inverted=%s",
            index,
            colormap,
            inverted,
        )
        self.per_metric_colormap_changed.emit(colormap, index, inverted)

    def _on_per_metric_auto_changed(self, index: int, is_auto: bool) -> None:
        """Handle per-metric auto-scale checkbox change.

        Args:
            index: Metric window index.
            is_auto: Whether auto-scaling is enabled.
        """
        # Enable/disable min/max spinboxes based on auto state
        if index < len(self._per_metric_clim_min_spins):
            self._per_metric_clim_min_spins[index].setEnabled(not is_auto)
        if index < len(self._per_metric_clim_max_spins):
            self._per_metric_clim_max_spins[index].setEnabled(not is_auto)

        logger.debug("Per-metric auto-scale changed: index=%d, auto=%s", index, is_auto)
        self.auto_clim_changed.emit(index, is_auto)

    def _on_per_metric_clim_changed(self, index: int) -> None:
        """Handle per-metric clim spinbox change.

        Args:
            index: Metric window index.
        """
        # Don't emit if auto-scaling is enabled
        if index < len(self._per_metric_auto_checkboxes):
            if self._per_metric_auto_checkboxes[index].isChecked():
                return

        min_val = 0.0
        max_val = 1.0
        if index < len(self._per_metric_clim_min_spins):
            min_val = self._per_metric_clim_min_spins[index].value()
        if index < len(self._per_metric_clim_max_spins):
            max_val = self._per_metric_clim_max_spins[index].value()

        # Ensure min < max
        if min_val >= max_val:
            return

        logger.debug(
            "Per-metric clim changed: index=%d, clim=(%.3f, %.3f)",
            index,
            min_val,
            max_val,
        )
        self.clim_changed.emit(min_val, max_val, index)

    def update_colormap_settings(self, settings: list[tuple[str, bool]]) -> None:
        """Update per-metric colormap controls to reflect current settings.

        Called when colormap settings are loaded from a file.

        Args:
            settings: List of (colormap, inverted) tuples, one per metric.
        """
        for i, (cmap, inverted) in enumerate(settings):
            if i < len(self._per_metric_colormap_combos):
                self._per_metric_colormap_combos[i].blockSignals(True)
                self._per_metric_colormap_combos[i].setCurrentText(cmap)
                self._per_metric_colormap_combos[i].blockSignals(False)
            if i < len(self._per_metric_invert_checkboxes):
                self._per_metric_invert_checkboxes[i].blockSignals(True)
                self._per_metric_invert_checkboxes[i].setChecked(inverted)
                self._per_metric_invert_checkboxes[i].blockSignals(False)

        self.colormap_settings_changed.emit()

    def update_clim_settings(
        self, settings: list[Optional[tuple[float, float]]]
    ) -> None:
        """Update per-metric clim controls to reflect current settings.

        Called when clim settings are loaded from a file or reset.

        Args:
            settings: List of clim tuples (min, max) or None for auto, one per metric.
        """
        for i, clim in enumerate(settings):
            if i < len(self._per_metric_auto_checkboxes):
                self._per_metric_auto_checkboxes[i].blockSignals(True)
                self._per_metric_auto_checkboxes[i].setChecked(clim is None)
                self._per_metric_auto_checkboxes[i].blockSignals(False)

            if i < len(self._per_metric_clim_min_spins):
                self._per_metric_clim_min_spins[i].blockSignals(True)
                self._per_metric_clim_min_spins[i].setValue(clim[0] if clim else 0.0)
                self._per_metric_clim_min_spins[i].setEnabled(clim is not None)
                self._per_metric_clim_min_spins[i].blockSignals(False)

            if i < len(self._per_metric_clim_max_spins):
                self._per_metric_clim_max_spins[i].blockSignals(True)
                self._per_metric_clim_max_spins[i].setValue(clim[1] if clim else 1.0)
                self._per_metric_clim_max_spins[i].setEnabled(clim is not None)
                self._per_metric_clim_max_spins[i].blockSignals(False)

    def set_colormap(self, colormap: str) -> None:
        """Set the colormap combo box value (without emitting signal).

        Args:
            colormap: Colormap name.
        """
        self._colormap_combo.blockSignals(True)
        if colormap in COLORMAPS:
            self._colormap_combo.setCurrentText(colormap)
        self._colormap_combo.blockSignals(False)

    def set_background_preset(self, preset_name: str) -> None:
        """Set the background combo box value (without emitting signal).

        Args:
            preset_name: Background preset name (e.g., 'White', 'Black').
        """
        self._background_combo.blockSignals(True)
        if preset_name in BACKGROUND_PRESETS:
            self._background_combo.setCurrentText(preset_name)
        self._background_combo.blockSignals(False)

    def set_text_color_preset(self, preset_name: str) -> None:
        """Set the text color combo box value (without emitting signal).

        Args:
            preset_name: Text color preset name (e.g., 'Black', 'White').
        """
        self._text_color_combo.blockSignals(True)
        if preset_name in TEXT_COLOR_PRESETS:
            self._text_color_combo.setCurrentText(preset_name)
        self._text_color_combo.blockSignals(False)

    def set_font_scale(self, scale: float) -> None:
        """Set the font scale spinbox value (without emitting signal).

        Args:
            scale: Font scale factor (1.0 = default).
        """
        self._font_scale_spinbox.blockSignals(True)
        self._font_scale_spinbox.setValue(scale)
        self._font_scale_spinbox.blockSignals(False)

    def get_export_range(self) -> tuple[int, int]:
        """Get the export frame range based on markers.

        Returns:
            Tuple of (start_frame, end_frame) where end_frame is exclusive.
            Uses full range if markers not set.
        """
        start = self._in_marker if self._in_marker is not None else 0
        end = (
            (self._out_marker + 1) if self._out_marker is not None else self._max_frames
        )
        return start, end

    @property
    def in_marker(self) -> Optional[int]:
        """In-point marker frame index."""
        return self._in_marker

    @property
    def out_marker(self) -> Optional[int]:
        """Out-point marker frame index."""
        return self._out_marker

    def position_bottom_center(self) -> None:
        """Position the controller at bottom-center of the primary screen."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return

        geometry = screen.availableGeometry()
        self.adjustSize()

        x = geometry.x() + (geometry.width() - self.width()) // 2
        y = geometry.y() + geometry.height() - self.height() - 50  # 50px margin

        self.move(x, y)

    def closeEvent(self, event) -> None:
        """Handle close event - stop sync timer."""
        self._sync_timer.stop()
        super().closeEvent(event)

    # --- Export status methods ---

    def start_export(self, export_type: str, output_path: str) -> None:
        """Show export status UI when export begins.

        Args:
            export_type: Type of export ('video' or 'screenshot').
            output_path: Path to output file/template.
        """
        self._export_status_label.setText(f"Exporting {export_type}: {output_path}")
        self._export_progress_bar.setValue(0)
        self._export_status_widget.setVisible(True)

        # Disable export buttons during export
        self._btn_export.setEnabled(False)
        self._btn_screenshot.setEnabled(False)

        # Force UI update
        QApplication.processEvents()

    def update_export_progress(self, progress: float) -> None:
        """Update export progress bar.

        Args:
            progress: Progress value from 0.0 to 1.0.
        """
        self._export_progress_bar.setValue(int(progress * 100))
        QApplication.processEvents()

    def finish_export(self, success: bool = True, message: str = "") -> None:
        """Hide export status UI when export completes.

        Args:
            success: Whether export completed successfully.
            message: Optional completion message.
        """
        if success:
            self._export_status_label.setText(f"✓ Export complete! {message}")
            self._export_status_label.setStyleSheet(
                "color: #009900; font-weight: bold;"
            )
        else:
            self._export_status_label.setText(f"✗ Export failed: {message}")
            self._export_status_label.setStyleSheet(
                "color: #cc0000; font-weight: bold;"
            )

        self._export_progress_bar.setValue(100 if success else 0)

        # Re-enable export buttons
        self._btn_export.setEnabled(True)
        self._btn_screenshot.setEnabled(True)

        # Reset status after delay
        QTimer.singleShot(5000, self._reset_export_status)

        QApplication.processEvents()

    def _reset_export_status(self) -> None:
        """Reset export status UI to hidden state."""
        self._export_status_widget.setVisible(False)
        self._export_status_label.setStyleSheet("color: #0066cc; font-weight: bold;")


class ExportDialog(QDialog):
    """Dialog for video/screenshot export configuration.

    Provides tabs for:
    - Video export: resolution, fps, speed, layout, frame range
    - Screenshot export: resolution, frame range (sequence), layout

    Example:
        dialog = ExportDialog(max_frames=1000, parent=self)
        if dialog.exec_() == QDialog.Accepted:
            if dialog.get_export_type() == "video":
                config = dialog.get_video_config()
            else:
                config = dialog.get_screenshot_config()
    """

    def __init__(
        self,
        max_frames: int = 1,
        in_marker: Optional[int] = None,
        out_marker: Optional[int] = None,
        current_frame: int = 0,
        parent: Optional[QWidget] = None,
    ) -> None:
        """Initialize export dialog.

        Args:
            max_frames: Total number of frames.
            in_marker: In-point marker, or None.
            out_marker: Out-point marker, or None.
            current_frame: Current frame index.
            parent: Parent widget.
        """
        super().__init__(parent)
        self._max_frames = max_frames
        self._in_marker = in_marker
        self._out_marker = out_marker
        self._current_frame = current_frame

        self.setWindowTitle("Export")
        self.setMinimumWidth(450)

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Create and arrange UI widgets."""
        layout = QVBoxLayout(self)

        # Tab widget for Video / Screenshot
        self._tabs = QTabWidget()
        layout.addWidget(self._tabs)

        # Video tab
        self._video_tab = QWidget()
        self._setup_video_tab()
        self._tabs.addTab(self._video_tab, "Video")

        # Screenshot tab
        self._screenshot_tab = QWidget()
        self._setup_screenshot_tab()
        self._tabs.addTab(self._screenshot_tab, "Screenshot")

        # Progress bar (hidden initially)
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        # Dialog buttons
        self._button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        self._button_box.accepted.connect(self.accept)
        self._button_box.rejected.connect(self.reject)
        layout.addWidget(self._button_box)

    def _setup_video_tab(self) -> None:
        """Setup the video export tab."""
        layout = QFormLayout(self._video_tab)

        # Output path
        path_layout = QHBoxLayout()
        self._video_path_edit = QLineEdit()
        self._video_path_edit.setPlaceholderText("output.mp4")
        path_layout.addWidget(self._video_path_edit)
        self._video_browse_btn = QPushButton("Browse...")
        self._video_browse_btn.clicked.connect(self._browse_video_path)
        path_layout.addWidget(self._video_browse_btn)
        layout.addRow("Output:", path_layout)

        # Resolution
        res_layout = QHBoxLayout()
        self._video_res_combo = QComboBox()
        self._video_res_combo.addItems(RESOLUTION_PRESETS.keys())
        self._video_res_combo.setCurrentText("1080p (1920×1080)")
        res_layout.addWidget(self._video_res_combo)

        self._video_width_spin = QSpinBox()
        self._video_width_spin.setRange(320, 7680)
        self._video_width_spin.setValue(1920)
        self._video_width_spin.setEnabled(False)
        res_layout.addWidget(self._video_width_spin)
        res_layout.addWidget(QLabel("×"))
        self._video_height_spin = QSpinBox()
        self._video_height_spin.setRange(240, 4320)
        self._video_height_spin.setValue(1080)
        self._video_height_spin.setEnabled(False)
        res_layout.addWidget(self._video_height_spin)
        layout.addRow("Resolution:", res_layout)

        # FPS
        self._video_fps_spin = QSpinBox()
        self._video_fps_spin.setRange(15, 120)
        self._video_fps_spin.setValue(30)
        layout.addRow("FPS:", self._video_fps_spin)

        # Speed
        self._video_speed_spin = QDoubleSpinBox()
        self._video_speed_spin.setRange(0.25, 4.0)
        self._video_speed_spin.setSingleStep(0.25)
        self._video_speed_spin.setValue(1.0)
        self._video_speed_spin.setSuffix("×")
        layout.addRow("Speed:", self._video_speed_spin)

        # Layout mode
        self._video_layout_combo = QComboBox()
        self._video_layout_combo.addItems(LAYOUT_MODES)
        layout.addRow("Layout:", self._video_layout_combo)

        # Frame range
        range_group = QGroupBox("Frame Range")
        range_layout = QVBoxLayout(range_group)

        self._video_range_full = QRadioButton("Full recording")
        self._video_range_full.setChecked(True)
        range_layout.addWidget(self._video_range_full)

        markers_text = "In/Out markers"
        if self._in_marker is not None or self._out_marker is not None:
            start = self._in_marker if self._in_marker is not None else 0
            end = (
                self._out_marker
                if self._out_marker is not None
                else self._max_frames - 1
            )
            markers_text = f"In/Out markers ({start} - {end})"
        self._video_range_markers = QRadioButton(markers_text)
        self._video_range_markers.setEnabled(
            self._in_marker is not None or self._out_marker is not None
        )
        range_layout.addWidget(self._video_range_markers)

        custom_layout = QHBoxLayout()
        self._video_range_custom = QRadioButton("Custom:")
        custom_layout.addWidget(self._video_range_custom)
        self._video_start_spin = QSpinBox()
        self._video_start_spin.setRange(0, self._max_frames - 1)
        self._video_start_spin.setValue(0)
        self._video_start_spin.setEnabled(False)
        custom_layout.addWidget(self._video_start_spin)
        custom_layout.addWidget(QLabel("to"))
        self._video_end_spin = QSpinBox()
        self._video_end_spin.setRange(0, self._max_frames - 1)
        self._video_end_spin.setValue(self._max_frames - 1)
        self._video_end_spin.setEnabled(False)
        custom_layout.addWidget(self._video_end_spin)
        range_layout.addLayout(custom_layout)

        layout.addRow(range_group)

    def _setup_screenshot_tab(self) -> None:
        """Setup the screenshot export tab."""
        layout = QFormLayout(self._screenshot_tab)

        # Output path template
        path_layout = QHBoxLayout()
        self._screenshot_path_edit = QLineEdit()
        self._screenshot_path_edit.setPlaceholderText("frame_{frame:05d}.png")
        self._screenshot_path_edit.setToolTip(
            "Use {frame} or {frame:05d} for frame number"
        )
        path_layout.addWidget(self._screenshot_path_edit)
        self._screenshot_browse_btn = QPushButton("Browse...")
        self._screenshot_browse_btn.clicked.connect(self._browse_screenshot_path)
        path_layout.addWidget(self._screenshot_browse_btn)
        layout.addRow("Output:", path_layout)

        # Resolution
        res_layout = QHBoxLayout()
        self._screenshot_res_combo = QComboBox()
        self._screenshot_res_combo.addItems(RESOLUTION_PRESETS.keys())
        self._screenshot_res_combo.setCurrentText("1080p (1920×1080)")
        res_layout.addWidget(self._screenshot_res_combo)

        self._screenshot_width_spin = QSpinBox()
        self._screenshot_width_spin.setRange(320, 7680)
        self._screenshot_width_spin.setValue(1920)
        self._screenshot_width_spin.setEnabled(False)
        res_layout.addWidget(self._screenshot_width_spin)
        res_layout.addWidget(QLabel("×"))
        self._screenshot_height_spin = QSpinBox()
        self._screenshot_height_spin.setRange(240, 4320)
        self._screenshot_height_spin.setValue(1080)
        self._screenshot_height_spin.setEnabled(False)
        res_layout.addWidget(self._screenshot_height_spin)
        layout.addRow("Resolution:", res_layout)

        # Layout mode
        self._screenshot_layout_combo = QComboBox()
        self._screenshot_layout_combo.addItems(LAYOUT_MODES)
        layout.addRow("Layout:", self._screenshot_layout_combo)

        # Include options
        self._screenshot_include_mujoco = QCheckBox("Include MuJoCo viewer")
        self._screenshot_include_mujoco.setChecked(True)
        layout.addRow("", self._screenshot_include_mujoco)

        self._screenshot_include_metrics = QCheckBox("Include metric windows")
        self._screenshot_include_metrics.setChecked(True)
        layout.addRow("", self._screenshot_include_metrics)

        # Frame selection
        range_group = QGroupBox("Frames")
        range_layout = QVBoxLayout(range_group)

        self._screenshot_current = QRadioButton(
            f"Current frame ({self._current_frame})"
        )
        self._screenshot_current.setChecked(True)
        range_layout.addWidget(self._screenshot_current)

        markers_text = "In/Out markers"
        if self._in_marker is not None or self._out_marker is not None:
            start = self._in_marker if self._in_marker is not None else 0
            end = (
                self._out_marker
                if self._out_marker is not None
                else self._max_frames - 1
            )
            markers_text = f"In/Out markers ({start} - {end})"
        self._screenshot_markers = QRadioButton(markers_text)
        self._screenshot_markers.setEnabled(
            self._in_marker is not None or self._out_marker is not None
        )
        range_layout.addWidget(self._screenshot_markers)

        custom_layout = QHBoxLayout()
        self._screenshot_custom = QRadioButton("Custom range:")
        custom_layout.addWidget(self._screenshot_custom)
        self._screenshot_start_spin = QSpinBox()
        self._screenshot_start_spin.setRange(0, self._max_frames - 1)
        self._screenshot_start_spin.setValue(0)
        self._screenshot_start_spin.setEnabled(False)
        custom_layout.addWidget(self._screenshot_start_spin)
        custom_layout.addWidget(QLabel("to"))
        self._screenshot_end_spin = QSpinBox()
        self._screenshot_end_spin.setRange(0, self._max_frames - 1)
        self._screenshot_end_spin.setValue(self._max_frames - 1)
        self._screenshot_end_spin.setEnabled(False)
        custom_layout.addWidget(self._screenshot_end_spin)
        range_layout.addLayout(custom_layout)

        layout.addRow(range_group)

    def _connect_signals(self) -> None:
        """Connect widget signals."""
        # Video resolution preset
        self._video_res_combo.currentTextChanged.connect(self._on_video_res_changed)

        # Video custom range
        self._video_range_custom.toggled.connect(self._on_video_range_custom_toggled)

        # Screenshot resolution preset
        self._screenshot_res_combo.currentTextChanged.connect(
            self._on_screenshot_res_changed
        )

        # Screenshot custom range
        self._screenshot_custom.toggled.connect(self._on_screenshot_custom_toggled)

    def _on_video_res_changed(self, text: str) -> None:
        """Handle video resolution preset change."""
        preset = RESOLUTION_PRESETS.get(text)
        if preset is None:
            self._video_width_spin.setEnabled(True)
            self._video_height_spin.setEnabled(True)
        else:
            self._video_width_spin.setEnabled(False)
            self._video_height_spin.setEnabled(False)
            self._video_width_spin.setValue(preset[0])
            self._video_height_spin.setValue(preset[1])

    def _on_video_range_custom_toggled(self, checked: bool) -> None:
        """Handle video custom range toggle."""
        self._video_start_spin.setEnabled(checked)
        self._video_end_spin.setEnabled(checked)

    def _on_screenshot_res_changed(self, text: str) -> None:
        """Handle screenshot resolution preset change."""
        preset = RESOLUTION_PRESETS.get(text)
        if preset is None:
            self._screenshot_width_spin.setEnabled(True)
            self._screenshot_height_spin.setEnabled(True)
        else:
            self._screenshot_width_spin.setEnabled(False)
            self._screenshot_height_spin.setEnabled(False)
            self._screenshot_width_spin.setValue(preset[0])
            self._screenshot_height_spin.setValue(preset[1])

    def _on_screenshot_custom_toggled(self, checked: bool) -> None:
        """Handle screenshot custom range toggle."""
        self._screenshot_start_spin.setEnabled(checked)
        self._screenshot_end_spin.setEnabled(checked)

    def _browse_video_path(self) -> None:
        """Open file dialog for video output path."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Video",
            "export.mp4",
            "MP4 Video (*.mp4);;GIF Animation (*.gif)",
        )
        if path:
            self._video_path_edit.setText(path)

    def _browse_screenshot_path(self) -> None:
        """Open file dialog for screenshot output path."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Screenshot(s)",
            "frame_{frame:05d}.png",
            "PNG Images (*.png);;JPEG Images (*.jpg)",
        )
        if path:
            self._screenshot_path_edit.setText(path)

    def get_export_type(self) -> str:
        """Get the currently selected export type.

        Returns:
            'video' or 'screenshot'
        """
        return "video" if self._tabs.currentIndex() == 0 else "screenshot"

    def get_video_config(self) -> ExportConfig:
        """Get video export configuration from dialog.

        Returns:
            ExportConfig with current dialog settings.
        """
        # Resolution
        width = self._video_width_spin.value()
        height = self._video_height_spin.value()

        # Frame range
        if self._video_range_markers.isChecked():
            start = self._in_marker if self._in_marker is not None else 0
            end = (
                (self._out_marker + 1)
                if self._out_marker is not None
                else self._max_frames
            )
        elif self._video_range_custom.isChecked():
            start = self._video_start_spin.value()
            end = self._video_end_spin.value() + 1
        else:
            start = 0
            end = self._max_frames

        return ExportConfig(
            output_path=Path(self._video_path_edit.text() or "export.mp4"),
            fps=self._video_fps_spin.value(),
            resolution=(width, height),
            layout_mode=self._video_layout_combo.currentText(),
            speed=self._video_speed_spin.value(),
            start_frame=start,
            end_frame=end,
        )

    def get_screenshot_config(self) -> ScreenshotConfig:
        """Get screenshot export configuration from dialog.

        Returns:
            ScreenshotConfig with current dialog settings.
        """
        # Resolution
        width = self._screenshot_width_spin.value()
        height = self._screenshot_height_spin.value()

        # Frame indices
        if self._screenshot_current.isChecked():
            frame_indices = [self._current_frame]
        elif self._screenshot_markers.isChecked():
            start = self._in_marker if self._in_marker is not None else 0
            end = (
                (self._out_marker + 1)
                if self._out_marker is not None
                else self._max_frames
            )
            frame_indices = list(range(start, end))
        else:
            start = self._screenshot_start_spin.value()
            end = self._screenshot_end_spin.value() + 1
            frame_indices = list(range(start, end))

        template = self._screenshot_path_edit.text() or "frame_{frame:05d}.png"

        return ScreenshotConfig(
            output_template=template,
            resolution=(width, height),
            layout_mode=self._screenshot_layout_combo.currentText(),
            frame_indices=frame_indices,
            include_mujoco=self._screenshot_include_mujoco.isChecked(),
            include_metrics=self._screenshot_include_metrics.isChecked(),
        )

    def set_progress(self, value: float) -> None:
        """Set export progress (0.0 to 1.0).

        Args:
            value: Progress value between 0.0 and 1.0.
        """
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(int(value * 100))
