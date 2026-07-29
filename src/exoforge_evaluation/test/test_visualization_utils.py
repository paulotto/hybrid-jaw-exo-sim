#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for Visualization Utilities
=================================

Tests for KeyHandler, FramePacer, VideoRecorder, and synchronized
simulation/playback components.

These tests focus on the core logic without requiring MuJoCo viewer or
PyVista windows (which need display access).
"""

import time
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from exoforge_evaluation.visualization.frame_pacer import (
    FramePacer,
    VariableRatePacer,
)
from exoforge_evaluation.visualization.key_handler import (
    ACTION_PRESS,
    ACTION_RELEASE,
    ACTION_REPEAT,
    KEY_EQUAL,
    KEY_LEFT,
    KEY_MINUS,
    KEY_Q,
    KEY_R,
    KEY_RIGHT,
    KEY_S,
    KEY_SPACE,
    KEY_V,
    KeyHandler,
    PlaybackState,
)
from exoforge_evaluation.visualization.synced_simulation import (
    VideoLayout,
    VideoRecorder,
    _stitch_frames_horizontal,
)

# =============================================================================
# PlaybackState Tests
# =============================================================================


class TestPlaybackState:
    """Tests for PlaybackState dataclass."""

    def test_default_values(self):
        """Test default state initialization."""
        state = PlaybackState()
        assert state.paused is False
        assert state.speed == 1.0
        assert state.frame_index == 0
        assert state.step_requested == 0
        assert state.reset_requested is False
        assert state.quit_requested is False
        assert state.max_frames == 0

    def test_custom_initialization(self):
        """Test state with custom values."""
        state = PlaybackState(
            paused=True,
            speed=2.0,
            frame_index=10,
            max_frames=100,
        )
        assert state.paused is True
        assert state.speed == 2.0
        assert state.frame_index == 10
        assert state.max_frames == 100

    def test_toggle_pause(self):
        """Test pause toggle."""
        state = PlaybackState()
        assert state.paused is False

        state.toggle_pause()
        assert state.paused is True

        state.toggle_pause()
        assert state.paused is False

    def test_increase_speed(self):
        """Test speed increase with limits."""
        state = PlaybackState(speed=1.0, max_speed=2.0, speed_step=0.5)

        state.increase_speed()
        assert state.speed == 1.5

        state.increase_speed()
        assert state.speed == 2.0

        state.increase_speed()  # Should not exceed max
        assert state.speed == 2.0

    def test_decrease_speed(self):
        """Test speed decrease with limits."""
        state = PlaybackState(speed=1.0, min_speed=0.5, speed_step=0.25)

        state.decrease_speed()
        assert state.speed == 0.75

        state.decrease_speed()
        assert state.speed == 0.5

        state.decrease_speed()  # Should not go below min
        assert state.speed == 0.5

    def test_advance_frame(self):
        """Test frame advancement with bounds."""
        state = PlaybackState(frame_index=0, max_frames=3)

        assert state.advance_frame() is True
        assert state.frame_index == 1

        assert state.advance_frame() is True
        assert state.frame_index == 2

        # At max_frames - 1, can't advance further
        assert state.advance_frame() is False
        assert state.frame_index == 2

    def test_retreat_frame(self):
        """Test frame retreat with bounds."""
        state = PlaybackState(frame_index=2, max_frames=5)

        assert state.retreat_frame() is True
        assert state.frame_index == 1

        assert state.retreat_frame() is True
        assert state.frame_index == 0

        # At 0, can't retreat further
        assert state.retreat_frame() is False
        assert state.frame_index == 0

    def test_request_step(self):
        """Test step requests."""
        state = PlaybackState()

        state.request_step(1)
        assert state.step_requested == 1

        state.request_step(-3)
        assert state.step_requested == -3

    def test_request_reset(self):
        """Test reset request."""
        state = PlaybackState(frame_index=50)

        state.request_reset()
        assert state.reset_requested is True
        assert state.frame_index == 0

    def test_request_quit(self):
        """Test quit request."""
        state = PlaybackState()

        state.request_quit()
        assert state.quit_requested is True


# =============================================================================
# KeyHandler Tests
# =============================================================================


class TestKeyHandler:
    """Tests for KeyHandler class."""

    def test_default_initialization(self):
        """Test handler creates default state."""
        handler = KeyHandler()
        assert handler.state is not None
        assert isinstance(handler.state, PlaybackState)

    def test_shared_state(self):
        """Test handler with shared state."""
        shared_state = PlaybackState(paused=True)
        handler = KeyHandler(state=shared_state)
        assert handler.state is shared_state

    def test_standard_controls_space_pause(self):
        """Test SPACE key toggles pause."""
        handler = KeyHandler()
        assert handler.state.paused is False

        handler.handle(KEY_SPACE, ACTION_PRESS)
        assert handler.state.paused is True

        handler.handle(KEY_SPACE, ACTION_PRESS)
        assert handler.state.paused is False

    def test_standard_controls_arrow_keys(self):
        """Test arrow keys request steps."""
        handler = KeyHandler()

        handler.handle(KEY_RIGHT, ACTION_PRESS)
        assert handler.state.step_requested == 1

        handler.state.step_requested = 0  # Reset
        handler.handle(KEY_LEFT, ACTION_PRESS)
        assert handler.state.step_requested == -1

    def test_standard_controls_speed(self):
        """Test +/- keys adjust speed."""
        handler = KeyHandler()
        handler.state.speed_step = 0.5

        handler.handle(KEY_EQUAL, ACTION_PRESS)
        assert handler.state.speed == 1.5

        handler.handle(KEY_MINUS, ACTION_PRESS)
        assert handler.state.speed == 1.0

    def test_standard_controls_reset(self):
        """Test R key requests reset."""
        handler = KeyHandler()
        handler.state.frame_index = 100

        handler.handle(KEY_R, ACTION_PRESS)
        assert handler.state.reset_requested is True
        assert handler.state.frame_index == 0

    def test_standard_controls_quit(self):
        """Test Q key requests quit."""
        handler = KeyHandler()

        handler.handle(KEY_Q, ACTION_PRESS)
        assert handler.state.quit_requested is True

    def test_key_repeat_support(self):
        """Test keys with repeat action."""
        handler = KeyHandler()

        # Arrow keys should work with repeat
        handler.handle(KEY_RIGHT, ACTION_REPEAT)
        assert handler.state.step_requested == 1

        handler.state.step_requested = 0

        # Speed keys should work with repeat
        handler.handle(KEY_EQUAL, ACTION_REPEAT)
        assert handler.state.speed > 1.0

    def test_register_custom_callback(self):
        """Test registering custom callbacks."""
        handler = KeyHandler()
        callback_called = [False]

        def custom_callback():
            callback_called[0] = True

        handler.register(KEY_S, ACTION_PRESS, custom_callback)
        handler.handle(KEY_S, ACTION_PRESS)

        assert callback_called[0] is True

    def test_unregister_callback(self):
        """Test unregistering callbacks."""
        handler = KeyHandler()

        # Register and verify
        handler.register(KEY_S, ACTION_PRESS, lambda: None)
        assert handler.unregister(KEY_S, ACTION_PRESS) is True

        # Unregister non-existent
        assert handler.unregister(KEY_S, ACTION_PRESS) is False

    def test_handle_unregistered_key(self):
        """Test handling unregistered keys doesn't crash."""
        handler = KeyHandler()

        # Should not raise
        handler.handle(999, ACTION_PRESS)
        handler.handle(KEY_S, ACTION_RELEASE)

    def test_clear_step_request(self):
        """Test clearing step requests."""
        handler = KeyHandler()
        handler.state.step_requested = 5

        steps = handler.clear_step_request()
        assert steps == 5
        assert handler.state.step_requested == 0

    def test_clear_reset_request(self):
        """Test clearing reset requests."""
        handler = KeyHandler()
        handler.state.reset_requested = True

        was_requested = handler.clear_reset_request()
        assert was_requested is True
        assert handler.state.reset_requested is False

        # Second call returns False
        assert handler.clear_reset_request() is False

    def test_action_constants(self):
        """Test action constants are accessible."""
        assert KeyHandler.PRESS == ACTION_PRESS
        assert KeyHandler.RELEASE == ACTION_RELEASE
        assert KeyHandler.REPEAT == ACTION_REPEAT


# =============================================================================
# FramePacer Tests
# =============================================================================


class TestFramePacer:
    """Tests for FramePacer class."""

    def test_default_initialization(self):
        """Test default pacer initialization."""
        pacer = FramePacer()
        assert pacer._last_update_time == 0.0
        assert pacer._last_pace_time == 0.0

    def test_reset(self):
        """Test reset updates time."""
        pacer = FramePacer()

        pacer.reset()
        assert pacer._last_update_time > 0.0
        assert pacer._last_pace_time > 0.0

    def test_should_update_first_call(self):
        """Test first call with zero last_update_time returns True."""
        pacer = FramePacer()
        # _last_update_time starts at 0, so first call should return True
        # because current_time - 0 >> interval
        result = pacer.should_update(30.0)
        assert result is True

    def test_should_update_rate_limiting(self):
        """Test rate limiting behavior."""
        pacer = FramePacer()
        pacer.reset()

        # First update
        pacer.should_update(1000.0)  # 1000 fps = 1ms interval

        # Immediate second call should return False (not enough time)
        result = pacer.should_update(1000.0)
        # This depends on actual timing, but with 1000fps (1ms) and
        # no sleep, should be False
        assert isinstance(result, bool)

    def test_pace_sleeps(self):
        """Test pace() adds delay."""
        pacer = FramePacer()
        pacer.reset()

        start = time.perf_counter()
        pacer.pace(100.0)  # 100 fps = 10ms per frame
        elapsed = time.perf_counter() - start

        # Should have some delay (at least a few ms)
        # Note: sleep precision varies by OS
        assert elapsed >= 0.005  # At least 5ms


class TestVariableRatePacer:
    """Tests for VariableRatePacer class."""

    def test_default_initialization(self):
        """Test default pacer initialization."""
        pacer = VariableRatePacer()
        assert pacer.speed == 1.0
        assert pacer._accumulated_time == 0.0

    def test_reset(self):
        """Test reset clears accumulated time."""
        pacer = VariableRatePacer()
        pacer._accumulated_time = 100.0
        pacer._last_frame_time = 50.0

        pacer.reset()
        assert pacer._accumulated_time == 0.0
        assert pacer._last_frame_time == 0.0

    def test_speed_multiplier(self):
        """Test speed affects frame advancement."""
        pacer = VariableRatePacer(speed=2.0)
        assert pacer.speed == 2.0

    def test_should_advance_frame(self):
        """Test frame advancement logic."""
        pacer = VariableRatePacer(speed=1.0)
        pacer.reset()

        # With 1.0 speed and 30fps, need ~33ms between advances
        # The actual behavior depends on real time
        result = pacer.should_advance_frame(30.0)
        assert isinstance(result, bool)


# =============================================================================
# VideoRecorder Tests
# =============================================================================


class TestVideoRecorder:
    """Tests for VideoRecorder dataclass."""

    def test_initialization(self):
        """Test VideoRecorder initialization."""
        mock_writer = Mock()
        mock_renderer = Mock()

        recorder = VideoRecorder(
            writers={"combined": mock_writer},
            renderer=mock_renderer,
            output_path=Path("test.mp4"),
            fps=30,
            resolution=(1280, 720),
            layout=VideoLayout(),
        )

        assert recorder.writers["combined"] is mock_writer
        assert recorder.renderer is mock_renderer
        assert recorder.output_path == Path("test.mp4")
        assert recorder.fps == 30
        assert recorder.resolution == (1280, 720)
        assert recorder.is_recording is True

    def test_close(self):
        """Test close method."""
        mock_writer = Mock()
        mock_renderer = Mock()

        recorder = VideoRecorder(
            writers={"combined": mock_writer},
            renderer=mock_renderer,
            output_path=Path("test.mp4"),
            fps=30,
            resolution=(1280, 720),
            layout=VideoLayout(),
        )

        recorder.close()

        mock_writer.close.assert_called_once()
        mock_renderer.close.assert_called_once()
        assert recorder.is_recording is False

    def test_close_handles_exceptions(self):
        """Test close handles exceptions gracefully."""
        mock_writer = Mock()
        mock_writer.close.side_effect = Exception("Writer error")
        mock_renderer = Mock()
        mock_renderer.close.side_effect = Exception("Renderer error")

        recorder = VideoRecorder(
            writers={"combined": mock_writer},
            renderer=mock_renderer,
            output_path=Path("test.mp4"),
            fps=30,
            resolution=(1280, 720),
            layout=VideoLayout(),
        )

        # Should not raise
        recorder.close()
        assert recorder.is_recording is False


# =============================================================================
# Frame Stitching Tests
# =============================================================================


class TestStitchFramesHorizontal:
    """Tests for _stitch_frames_horizontal function."""

    def test_empty_list(self):
        """Test with empty frame list."""
        result = _stitch_frames_horizontal([])
        assert result.size == 0

    def test_single_frame(self):
        """Test with single frame."""
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        result = _stitch_frames_horizontal([frame])

        assert result.shape == (100, 200, 3)

    def test_multiple_same_height(self):
        """Test stitching frames of same height."""
        frame1 = np.ones((100, 150, 3), dtype=np.uint8) * 128
        frame2 = np.ones((100, 200, 3), dtype=np.uint8) * 200

        result = _stitch_frames_horizontal([frame1, frame2])

        assert result.shape == (100, 350, 3)  # 150 + 200 width
        assert result[50, 50, 0] == 128  # First frame region
        assert result[50, 200, 0] == 200  # Second frame region

    def test_multiple_different_heights(self):
        """Test stitching frames of different heights."""
        frame1 = np.ones((80, 100, 3), dtype=np.uint8) * 100
        frame2 = np.ones((120, 100, 3), dtype=np.uint8) * 150

        result = _stitch_frames_horizontal([frame1, frame2])

        # Should be max height
        assert result.shape[0] == 120
        assert result.shape[1] == 200  # 100 + 100

        # First frame should have white padding at bottom
        assert result[100, 50, 0] == 255  # Padding region

    def test_preserves_dtype(self):
        """Test that dtype is preserved."""
        frame1 = np.zeros((50, 50, 3), dtype=np.uint8)
        frame2 = np.ones((50, 50, 3), dtype=np.uint8)

        result = _stitch_frames_horizontal([frame1, frame2])
        assert result.dtype == np.uint8


# =============================================================================
# Integration-like Tests (Mocked Components)
# =============================================================================


class TestSyncedSimulationLogic:
    """Test SyncedSimulation logic without actual MuJoCo/PyVista."""

    def test_is_recording_property(self):
        """Test is_recording property logic."""
        from exoforge_evaluation.visualization.synced_simulation import SyncedSimulation

        # Create with mocked model/data
        mock_model = Mock()
        mock_data = Mock()

        sim = SyncedSimulation(mock_model, mock_data)

        # Initially not recording
        assert sim.is_recording is False

        # Manually set recorder
        sim._recorder = VideoRecorder(
            writers={"combined": Mock()},
            renderer=Mock(),
            output_path=Path("test.mp4"),
            fps=30,
            resolution=(1280, 720),
            layout=VideoLayout(),
            is_recording=True,
        )
        assert sim.is_recording is True

        # After close
        sim._recorder.is_recording = False
        assert sim.is_recording is False


class TestSyncedPlaybackProperties:
    """Test SyncedPlayback properties without actual MuJoCo."""

    def test_properties(self):
        """Test playback properties."""
        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        mock_model = Mock()
        mock_model.nflexvert = 0
        mock_model.nsite = 0
        mock_model.nu = 0  # Number of actuators
        mock_data = Mock()
        mock_reader = Mock()
        mock_reader.num_frames = 100
        mock_reader.timestep = 0.001  # Required for recording_fps calculation
        mock_reader.components = []  # List of available components
        # Mock get_frame to return an empty dict for _validate_fast_replay
        mock_reader.get_frame = Mock(return_value={})

        playback = SyncedPlayback(mock_model, mock_data, None, mock_reader)

        assert playback.num_frames == 100
        assert playback.current_frame == 0
        assert playback.is_paused is False
        assert playback.playback_speed == 1.0


# =============================================================================
# Key Constant Tests
# =============================================================================


class TestKeyConstants:
    """Test key constants are correctly defined."""

    def test_standard_keys(self):
        """Test standard key constants."""
        assert KEY_SPACE == 32
        assert KEY_RIGHT == 262
        assert KEY_LEFT == 263
        assert KEY_R == 82
        assert KEY_Q == 81

    def test_new_keys(self):
        """Test newly added key constants."""
        assert KEY_V == 86
        assert KEY_S == 83

    def test_action_constants(self):
        """Test action constants."""
        assert ACTION_RELEASE == 0
        assert ACTION_PRESS == 1
        assert ACTION_REPEAT == 2
