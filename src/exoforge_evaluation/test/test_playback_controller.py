#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for Playback Controller Widget
=====================================

Unit tests for PlaybackController, ExportDialog, ExportConfig,
and ScreenshotConfig using pytest-qt.

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Skip all tests if qtpy / pytest-qt are not available
pytest.importorskip("qtpy")
pytest.importorskip("pytestqt")  # provides qtbot fixture

from qtpy.QtCore import Qt

from exoforge_evaluation.visualization.key_handler import PlaybackState
from exoforge_evaluation.visualization.playback_controller import (
    ExportConfig,
    ExportDialog,
    PlaybackController,
    ScreenshotConfig,
)

# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------


@pytest.fixture
def playback_state() -> PlaybackState:
    """Create a PlaybackState for testing."""
    return PlaybackState(max_frames=1000, paused=True)


@pytest.fixture
def controller(qtbot, playback_state) -> PlaybackController:
    """Create a PlaybackController widget for testing."""
    widget = PlaybackController(
        state=playback_state,
        timestep=0.001,
        max_frames=1000,
    )
    qtbot.addWidget(widget)
    return widget


@pytest.fixture
def export_dialog(qtbot) -> ExportDialog:
    """Create an ExportDialog for testing."""
    dialog = ExportDialog(
        max_frames=1000,
        in_marker=100,
        out_marker=500,
        current_frame=250,
    )
    qtbot.addWidget(dialog)
    return dialog


# ----------------------------------------------------------------------------
# ExportConfig Tests
# ----------------------------------------------------------------------------


class TestExportConfig:
    """Tests for ExportConfig dataclass."""

    def test_basic_creation(self):
        """Test basic ExportConfig creation."""
        config = ExportConfig(
            output_path="test.mp4",
            fps=30,
            resolution=(1920, 1080),
        )
        assert config.output_path == Path("test.mp4")
        assert config.fps == 30
        assert config.resolution == (1920, 1080)
        assert config.layout_mode == "horizontal"
        assert config.speed == 1.0
        assert config.start_frame == 0
        assert config.end_frame is None

    def test_path_conversion(self):
        """Test that string paths are converted to Path objects."""
        config = ExportConfig(output_path="/path/to/video.mp4")
        assert isinstance(config.output_path, Path)
        assert config.output_path == Path("/path/to/video.mp4")

    def test_with_progress_callback(self):
        """Test ExportConfig with progress callback."""
        callback = MagicMock()
        config = ExportConfig(
            output_path="test.mp4",
            progress_callback=callback,
        )
        assert config.progress_callback is callback


# ----------------------------------------------------------------------------
# ScreenshotConfig Tests
# ----------------------------------------------------------------------------


class TestScreenshotConfig:
    """Tests for ScreenshotConfig dataclass."""

    def test_basic_creation(self):
        """Test basic ScreenshotConfig creation."""
        config = ScreenshotConfig(
            output_template="frame_{frame:05d}.png",
            resolution=(1920, 1080),
        )
        assert config.output_template == "frame_{frame:05d}.png"
        assert config.resolution == (1920, 1080)
        assert config.layout_mode == "horizontal"
        assert config.frame_indices is None
        assert config.include_mujoco is True
        assert config.include_metrics is True

    def test_get_output_path(self):
        """Test output path generation from template."""
        config = ScreenshotConfig(output_template="output/frame_{frame:05d}.png")

        assert config.get_output_path(0) == Path("output/frame_00000.png")
        assert config.get_output_path(42) == Path("output/frame_00042.png")
        assert config.get_output_path(12345) == Path("output/frame_12345.png")

    def test_simple_template(self):
        """Test simple template without format specifier."""
        config = ScreenshotConfig(output_template="frame_{frame}.png")
        assert config.get_output_path(123) == Path("frame_123.png")


# ----------------------------------------------------------------------------
# PlaybackController Tests
# ----------------------------------------------------------------------------


class TestPlaybackController:
    """Tests for PlaybackController widget."""

    def test_initialization(self, controller, playback_state):
        """Test controller initialization."""
        assert controller._state is playback_state
        assert controller._timestep == 0.001
        assert controller._max_frames == 1000

    def test_slider_range(self, controller):
        """Test that slider has correct range."""
        assert controller._slider.minimum() == 0
        assert controller._slider.maximum() == 999  # max_frames - 1

    def test_slider_changes_state(self, qtbot, controller, playback_state):
        """Test that slider changes update PlaybackState."""
        controller._slider.setValue(500)
        assert playback_state.frame_index == 500

    def test_play_pause_button(self, qtbot, controller, playback_state):
        """Test play/pause button toggles pause state."""
        assert playback_state.paused is True

        qtbot.mouseClick(controller._btn_play_pause, Qt.LeftButton)
        assert playback_state.paused is False

        qtbot.mouseClick(controller._btn_play_pause, Qt.LeftButton)
        assert playback_state.paused is True

    def test_first_button(self, qtbot, controller, playback_state):
        """Test first frame button."""
        playback_state.frame_index = 500
        qtbot.mouseClick(controller._btn_first, Qt.LeftButton)
        assert playback_state.frame_index == 0

    def test_last_button(self, qtbot, controller, playback_state):
        """Test last frame button."""
        playback_state.frame_index = 0
        qtbot.mouseClick(controller._btn_last, Qt.LeftButton)
        assert playback_state.frame_index == 999  # max_frames - 1

    def test_step_forward(self, qtbot, controller, playback_state):
        """Test step forward button."""
        playback_state.frame_index = 100
        qtbot.mouseClick(controller._btn_step_forward, Qt.LeftButton)
        assert playback_state.frame_index == 101

    def test_step_backward(self, qtbot, controller, playback_state):
        """Test step backward button."""
        playback_state.frame_index = 100
        qtbot.mouseClick(controller._btn_step_back, Qt.LeftButton)
        assert playback_state.frame_index == 99

    def test_step_forward_at_end(self, qtbot, controller, playback_state):
        """Test step forward at last frame does nothing."""
        playback_state.frame_index = 999
        qtbot.mouseClick(controller._btn_step_forward, Qt.LeftButton)
        assert playback_state.frame_index == 999

    def test_step_backward_at_start(self, qtbot, controller, playback_state):
        """Test step backward at first frame does nothing."""
        playback_state.frame_index = 0
        qtbot.mouseClick(controller._btn_step_back, Qt.LeftButton)
        assert playback_state.frame_index == 0

    def test_speed_spinbox(self, qtbot, controller, playback_state):
        """Test speed spinbox changes state."""
        controller._speed_spinbox.setValue(2.0)
        assert playback_state.speed == 2.0

    def test_mark_in(self, qtbot, controller, playback_state):
        """Test in-point marker."""
        playback_state.frame_index = 100
        qtbot.mouseClick(controller._btn_mark_in, Qt.LeftButton)
        assert controller.in_marker == 100

    def test_mark_out(self, qtbot, controller, playback_state):
        """Test out-point marker."""
        playback_state.frame_index = 500
        qtbot.mouseClick(controller._btn_mark_out, Qt.LeftButton)
        assert controller.out_marker == 500

    def test_clear_markers(self, qtbot, controller, playback_state):
        """Test clearing markers."""
        playback_state.frame_index = 100
        qtbot.mouseClick(controller._btn_mark_in, Qt.LeftButton)
        playback_state.frame_index = 500
        qtbot.mouseClick(controller._btn_mark_out, Qt.LeftButton)

        qtbot.mouseClick(controller._btn_clear_markers, Qt.LeftButton)
        assert controller.in_marker is None
        assert controller.out_marker is None

    def test_get_export_range_no_markers(self, controller):
        """Test export range without markers."""
        start, end = controller.get_export_range()
        assert start == 0
        assert end == 1000  # max_frames

    def test_get_export_range_with_markers(self, qtbot, controller, playback_state):
        """Test export range with markers."""
        playback_state.frame_index = 200
        qtbot.mouseClick(controller._btn_mark_in, Qt.LeftButton)
        playback_state.frame_index = 800
        qtbot.mouseClick(controller._btn_mark_out, Qt.LeftButton)

        start, end = controller.get_export_range()
        assert start == 200
        assert end == 801  # out_marker + 1 (exclusive end)

    def test_sync_from_state(self, controller, playback_state):
        """Test UI sync from PlaybackState."""
        playback_state.frame_index = 500
        playback_state.speed = 2.0
        playback_state.paused = False

        controller.sync_from_state()

        assert controller._slider.value() == 500
        assert controller._speed_spinbox.value() == 2.0
        assert controller._btn_play_pause.text() == "⏸"

    def test_frame_label_format(self, controller, playback_state):
        """Test frame label shows correct format."""
        playback_state.frame_index = 500
        controller.sync_from_state()

        label_text = controller._frame_label.text()
        assert "500" in label_text
        assert "999" in label_text  # max frame
        assert "0.500s" in label_text  # 500 * 0.001

    def test_export_requested_signal(self, qtbot, controller):
        """Test export_requested signal emission."""
        signals_received = []
        controller.export_requested.connect(signals_received.append)

        # Mock the dialog to return immediately
        with patch.object(ExportDialog, "exec_", return_value=1):  # QDialog.Accepted
            with patch.object(ExportDialog, "get_export_type", return_value="video"):
                with patch.object(
                    ExportDialog,
                    "get_video_config",
                    return_value=ExportConfig(output_path="test.mp4"),
                ):
                    qtbot.mouseClick(controller._btn_export, Qt.LeftButton)

        assert len(signals_received) == 1
        assert signals_received[0].output_path == Path("test.mp4")

    def test_screenshot_requested_signal(self, qtbot, controller, playback_state):
        """Test screenshot_requested signal emission."""
        signals_received = []
        controller.screenshot_requested.connect(signals_received.append)

        playback_state.frame_index = 123

        # Mock file dialog to return a path
        with patch(
            "exoforge_evaluation.visualization.playback_controller.QFileDialog.getSaveFileName",
            return_value=("test_screenshot.png", "PNG Images (*.png)"),
        ):
            qtbot.mouseClick(controller._btn_screenshot, Qt.LeftButton)

        assert len(signals_received) == 1
        config = signals_received[0]
        assert config.output_template == "test_screenshot.png"
        assert config.frame_indices == [123]


# ----------------------------------------------------------------------------
# ExportDialog Tests
# ----------------------------------------------------------------------------


class TestExportDialog:
    """Tests for ExportDialog."""

    def test_initialization(self, export_dialog):
        """Test dialog initialization."""
        assert export_dialog._max_frames == 1000
        assert export_dialog._in_marker == 100
        assert export_dialog._out_marker == 500
        assert export_dialog._current_frame == 250

    def test_tabs_exist(self, export_dialog):
        """Test that Video and Screenshot tabs exist."""
        assert export_dialog._tabs.count() == 2
        assert export_dialog._tabs.tabText(0) == "Video"
        assert export_dialog._tabs.tabText(1) == "Screenshot"

    def test_get_export_type_video(self, export_dialog):
        """Test get_export_type returns 'video' for first tab."""
        export_dialog._tabs.setCurrentIndex(0)
        assert export_dialog.get_export_type() == "video"

    def test_get_export_type_screenshot(self, export_dialog):
        """Test get_export_type returns 'screenshot' for second tab."""
        export_dialog._tabs.setCurrentIndex(1)
        assert export_dialog.get_export_type() == "screenshot"

    def test_video_config_defaults(self, export_dialog):
        """Test video config with default values."""
        export_dialog._video_path_edit.setText("output.mp4")
        config = export_dialog.get_video_config()

        assert config.output_path == Path("output.mp4")
        assert config.fps == 30
        assert config.resolution == (1920, 1080)  # 1080p default
        assert config.speed == 1.0
        assert config.layout_mode == "horizontal"

    def test_video_config_full_range(self, export_dialog):
        """Test video config with full range selected."""
        export_dialog._video_range_full.setChecked(True)
        config = export_dialog.get_video_config()

        assert config.start_frame == 0
        assert config.end_frame == 1000

    def test_video_config_markers_range(self, export_dialog):
        """Test video config with markers range selected."""
        export_dialog._video_range_markers.setChecked(True)
        config = export_dialog.get_video_config()

        assert config.start_frame == 100  # in_marker
        assert config.end_frame == 501  # out_marker + 1

    def test_video_config_custom_range(self, export_dialog):
        """Test video config with custom range."""
        export_dialog._video_range_custom.setChecked(True)
        export_dialog._video_start_spin.setValue(200)
        export_dialog._video_end_spin.setValue(400)
        config = export_dialog.get_video_config()

        assert config.start_frame == 200
        assert config.end_frame == 401  # end + 1

    def test_screenshot_config_current_frame(self, export_dialog):
        """Test screenshot config for current frame."""
        export_dialog._tabs.setCurrentIndex(1)
        export_dialog._screenshot_current.setChecked(True)
        export_dialog._screenshot_path_edit.setText("frame_{frame:05d}.png")
        config = export_dialog.get_screenshot_config()

        assert config.frame_indices == [250]  # current_frame
        assert config.output_template == "frame_{frame:05d}.png"

    def test_screenshot_config_markers(self, export_dialog):
        """Test screenshot config with markers range."""
        export_dialog._tabs.setCurrentIndex(1)
        export_dialog._screenshot_markers.setChecked(True)
        config = export_dialog.get_screenshot_config()

        # Should be frames 100 to 500 inclusive
        assert config.frame_indices == list(range(100, 501))

    def test_screenshot_config_include_flags(self, export_dialog):
        """Test screenshot include flags."""
        export_dialog._screenshot_include_mujoco.setChecked(False)
        export_dialog._screenshot_include_metrics.setChecked(True)
        config = export_dialog.get_screenshot_config()

        assert config.include_mujoco is False
        assert config.include_metrics is True

    def test_resolution_preset_1080p(self, export_dialog):
        """Test 1080p resolution preset."""
        export_dialog._video_res_combo.setCurrentText("1080p (1920×1080)")
        config = export_dialog.get_video_config()

        assert config.resolution == (1920, 1080)

    def test_resolution_preset_720p(self, export_dialog):
        """Test 720p resolution preset."""
        export_dialog._video_res_combo.setCurrentText("720p (1280×720)")
        config = export_dialog.get_video_config()

        assert config.resolution == (1280, 720)

    def test_resolution_preset_4k(self, export_dialog):
        """Test 4K resolution preset."""
        export_dialog._video_res_combo.setCurrentText("4K (3840×2160)")
        config = export_dialog.get_video_config()

        assert config.resolution == (3840, 2160)

    def test_resolution_custom(self, export_dialog):
        """Test custom resolution."""
        export_dialog._video_res_combo.setCurrentText("Custom")
        export_dialog._video_width_spin.setValue(1600)
        export_dialog._video_height_spin.setValue(900)
        config = export_dialog.get_video_config()

        assert config.resolution == (1600, 900)

    def test_progress_bar_hidden_initially(self, export_dialog):
        """Test that progress bar is hidden initially."""
        assert not export_dialog._progress_bar.isVisible()

    def test_set_progress(self, export_dialog, qtbot):
        """Test set_progress shows and updates progress bar."""
        # Show the dialog to make visibility changes effective
        export_dialog.show()
        qtbot.waitExposed(export_dialog)

        export_dialog.set_progress(0.5)
        assert export_dialog._progress_bar.isVisible()
        assert export_dialog._progress_bar.value() == 50

    def test_layout_modes_video(self, export_dialog):
        """Test layout mode options in video tab."""
        assert export_dialog._video_layout_combo.count() == 4
        export_dialog._video_layout_combo.setCurrentText("grid")
        config = export_dialog.get_video_config()
        assert config.layout_mode == "grid"

    def test_layout_modes_screenshot(self, export_dialog):
        """Test layout mode options in screenshot tab."""
        export_dialog._screenshot_layout_combo.setCurrentText("vertical")
        config = export_dialog.get_screenshot_config()
        assert config.layout_mode == "vertical"


# ----------------------------------------------------------------------------
# Integration Tests
# ----------------------------------------------------------------------------


class TestControllerStateSync:
    """Test synchronization between controller and PlaybackState."""

    def test_bidirectional_frame_sync(self, qtbot, controller, playback_state):
        """Test that frame changes propagate both ways."""
        # Controller -> State
        controller._slider.setValue(300)
        assert playback_state.frame_index == 300

        # State -> Controller (via sync timer callback)
        playback_state.frame_index = 600
        controller._sync_from_state()
        assert controller._slider.value() == 600

    def test_bidirectional_speed_sync(self, qtbot, controller, playback_state):
        """Test that speed changes propagate both ways."""
        # Controller -> State
        controller._speed_spinbox.setValue(3.0)
        assert playback_state.speed == 3.0

        # State -> Controller
        playback_state.speed = 0.5
        controller._sync_from_state()
        assert abs(controller._speed_spinbox.value() - 0.5) < 0.01

    def test_pause_button_updates_ui(self, qtbot, controller, playback_state):
        """Test that pause state updates button text."""
        playback_state.paused = False
        controller._sync_from_state()
        assert controller._btn_play_pause.text() == "⏸"

        playback_state.paused = True
        controller._sync_from_state()
        assert controller._btn_play_pause.text() == "▶"
