#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for Playback Performance
==============================

Tests for playback timing, frame rate correlation, loop responsiveness,
and garbage collection pressure during playback.

Author: Paul-Otto Müller
License: Apache-2.0
"""

import gc
import time
from pathlib import Path
from typing import List

import numpy as np
import pytest


class TestTimestepFpsCorrelation:
    """Tests for correct correlation between recording timestep and display FPS."""

    def test_frame_advance_matches_timestep_ratio_1000hz_30fps(self) -> None:
        """Test VariableRatePacer calculates correct frame skip for 1000Hz at 30fps."""
        from exoforge_evaluation.visualization.frame_pacer import VariableRatePacer

        # 1000 Hz recording (1ms timestep)
        pacer = VariableRatePacer(speed=1.0, recording_fps=1000.0)

        frame_advance = pacer.get_frame_advance(display_fps=30.0)

        # 1000 / 30 ≈ 33 frames
        assert frame_advance == 33

    def test_frame_advance_matches_timestep_ratio_100hz_30fps(self) -> None:
        """Test VariableRatePacer calculates correct frame skip for 100Hz at 30fps."""
        from exoforge_evaluation.visualization.frame_pacer import VariableRatePacer

        # 100 Hz recording (10ms timestep)
        pacer = VariableRatePacer(speed=1.0, recording_fps=100.0)

        frame_advance = pacer.get_frame_advance(display_fps=30.0)

        # 100 / 30 ≈ 3 frames
        assert frame_advance == 3

    def test_frame_advance_matches_timestep_ratio_60hz_60fps(self) -> None:
        """Test VariableRatePacer with matching recording and display FPS."""
        from exoforge_evaluation.visualization.frame_pacer import VariableRatePacer

        # 60 Hz recording matching 60fps display
        pacer = VariableRatePacer(speed=1.0, recording_fps=60.0)

        frame_advance = pacer.get_frame_advance(display_fps=60.0)

        # Should advance 1 frame per display update
        assert frame_advance == 1

    def test_frame_advance_minimum_is_one(self) -> None:
        """Test that frame advance is always at least 1."""
        from exoforge_evaluation.visualization.frame_pacer import VariableRatePacer

        # 30 Hz recording at 60fps display - recording is slower than display
        pacer = VariableRatePacer(speed=1.0, recording_fps=30.0)

        frame_advance = pacer.get_frame_advance(display_fps=60.0)

        # Can't display faster than recorded, so still advance 1 frame
        assert frame_advance == 1

    def test_frame_advance_with_speed_multiplier(self) -> None:
        """Test that speed multiplier affects frame advance correctly."""
        from exoforge_evaluation.visualization.frame_pacer import VariableRatePacer

        # 1000 Hz recording at 30fps display with 2x speed
        pacer = VariableRatePacer(speed=2.0, recording_fps=1000.0)

        frame_advance = pacer.get_frame_advance(display_fps=30.0)

        # At 2x speed, should skip twice as many frames
        # 1000 / 30 * 2 ≈ 66 frames
        assert frame_advance == 66

    def test_playback_duration_estimation(self) -> None:
        """Test that total playback duration is correctly estimated."""
        from exoforge_evaluation.visualization.frame_pacer import VariableRatePacer

        # 20,990 frames at 1000Hz = 20.99 seconds of recording
        num_frames = 20990
        recording_fps = 1000.0
        display_fps = 30.0

        pacer = VariableRatePacer(speed=1.0, recording_fps=recording_fps)
        frame_skip = pacer.get_frame_advance(display_fps)

        # Number of display updates needed
        display_updates = num_frames / frame_skip

        # Time to play at display_fps
        playback_duration = display_updates / display_fps

        # Recording duration
        recording_duration = num_frames / recording_fps

        # At 1x speed, playback duration should match recording duration
        assert playback_duration == pytest.approx(recording_duration, rel=0.1)


class TestLoopTiming:
    """Tests for playback loop timing and responsiveness."""

    def test_frame_pacer_pace_limits_rate(self) -> None:
        """Test that FramePacer.pace() limits loop rate correctly."""
        from exoforge_evaluation.visualization.frame_pacer import FramePacer

        pacer = FramePacer()
        target_fps = 60.0

        # Run several iterations
        times: List[float] = []
        for _ in range(10):
            start = time.perf_counter()
            pacer.pace(target_fps)
            times.append(time.perf_counter() - start)

        # Skip first iteration (warmup)
        avg_time = np.mean(times[1:])

        # Each iteration should take approximately 1/60 seconds
        expected_time = 1.0 / target_fps
        assert avg_time >= expected_time * 0.8  # Allow 20% tolerance

    def test_loop_iteration_responsive(self) -> None:
        """Test that loop iterations complete in reasonable time."""
        from exoforge_evaluation.visualization.frame_pacer import FramePacer

        pacer = FramePacer()
        target_fps = 60.0

        # Simulate 100 loop iterations (without actual rendering)
        start = time.perf_counter()
        for _ in range(100):
            # Simulate minimal work
            _ = np.zeros(1000)
            pacer.pace(target_fps)
        total_time = time.perf_counter() - start

        # 100 iterations at 60fps should take ~1.67 seconds
        # Allow some tolerance
        expected_time = 100 / target_fps
        assert total_time >= expected_time * 0.8
        assert total_time < expected_time * 2.0  # Should not be way too slow

    def test_variable_rate_pacer_reset(self) -> None:
        """Test that VariableRatePacer.reset() works correctly."""
        from exoforge_evaluation.visualization.frame_pacer import VariableRatePacer

        pacer = VariableRatePacer(speed=1.0, recording_fps=1000.0)

        # Get some frame advances
        _ = pacer.get_frame_advance(30.0)

        # Reset
        pacer.reset()

        # Internal state should be reset
        assert pacer._last_frame_time == 0.0
        assert pacer._accumulated_time == 0.0


class TestGetFrameGCPressure:
    """Tests for garbage collection pressure from get_frame() calls."""

    @pytest.fixture
    def sample_recording(self, temp_dir: Path) -> Path:
        """Create a sample recording for GC tests."""
        npz_path = temp_dir / "gc_test.npz"

        metadata = '{"timestep": 0.001, "uniform_time": true}'
        qpos = np.random.randn(1000, 7).astype(np.float32)

        np.savez(npz_path, metadata=metadata, format_version=1, qpos=qpos)
        return npz_path

    def test_no_gc_pressure_with_preloaded_buffer(self, sample_recording: Path) -> None:
        """Test that get_frame with preloaded buffer doesn't create new objects."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            # Preload all frames we'll access
            indices = np.arange(0, 100, 3)  # Every 3rd frame
            reader.preload_frames(indices)

            # Force GC before test
            gc.collect()

            # Disable automatic GC
            gc.disable()
            try:
                initial_objects = len(gc.get_objects())

                # Access frames many times
                for i in range(1000):
                    idx = indices[i % len(indices)]
                    frame = reader.get_frame(idx)
                    _ = frame["qpos"]

                final_objects = len(gc.get_objects())

                # Object count should not grow significantly
                # Allow some growth for normal Python overhead
                growth = final_objects - initial_objects
                assert growth < 1000  # Much less than 1000 iterations

            finally:
                gc.enable()
                gc.collect()

    def test_buffer_reuse_avoids_allocations(self, sample_recording: Path) -> None:
        """Test that buffer reuse minimizes memory allocations."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            indices = np.array([0, 10, 20])
            reader.preload_frames(indices)

            # Get initial dict
            frame1 = reader.get_frame(0)
            dict_id = id(frame1)

            # Access multiple times
            for _ in range(100):
                frame = reader.get_frame(10)

                # Should always be the same dict object
                assert id(frame) == dict_id

    def test_direct_load_differs_from_buffered(self, sample_recording: Path) -> None:
        """Test that direct load behavior differs from preloaded buffer mode."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            # No preloading - direct NPZ access
            frame1 = reader.get_frame(0)
            frame1_data = frame1["qpos"].copy()

            frame2 = reader.get_frame(1)
            frame2_data = frame2["qpos"].copy()

            # Data should be different between frames
            assert not np.array_equal(frame1_data, frame2_data)

            # Without preloading, _reusable_frame should not be populated
            assert len(reader._reusable_frame) == 0


class TestPlaybackStateManagement:
    """Tests for playback state tracking and frame management."""

    def test_playback_state_frame_bounds(self) -> None:
        """Test that PlaybackState respects frame bounds."""
        from exoforge_evaluation.visualization.key_handler import PlaybackState

        state = PlaybackState(max_frames=100)

        # Initial state
        assert state.frame_index == 0

        # Advance within bounds
        state.advance_frame()
        assert state.frame_index == 1

        # Jump to end
        state._frame_index = 99
        state.advance_frame()
        # Should wrap or stay at end depending on implementation
        assert state.frame_index >= 0
        assert state.frame_index < 100

    def test_playback_state_pause_toggle(self) -> None:
        """Test that pause state toggles correctly."""
        from exoforge_evaluation.visualization.key_handler import PlaybackState

        state = PlaybackState(max_frames=100)

        assert not state.paused

        state.toggle_pause()
        assert state.paused

        state.toggle_pause()
        assert not state.paused

    def test_playback_state_speed_adjustment(self) -> None:
        """Test that speed can be adjusted."""
        from exoforge_evaluation.visualization.key_handler import PlaybackState

        state = PlaybackState(max_frames=100)

        initial_speed = state.speed

        state.increase_speed()
        assert state.speed > initial_speed

        state.decrease_speed()
        assert state.speed == pytest.approx(initial_speed)


class TestIntegration:
    """Integration tests for playback timing with real recording."""

    @pytest.fixture
    def recorded_states_file(self, simple_model, simple_data, temp_dir: Path) -> Path:
        """Create a real recorded states file."""
        from exoforge_evaluation.core.state_extractor import extract_state
        from exoforge_evaluation.core.state_recorder import StateRecorder

        record_path = temp_dir / "timing_test.npz"

        # Record 1000 frames at 1ms timestep
        with StateRecorder(
            record_path,
            timestep=0.001,  # 1ms = 1000 Hz
        ) as recorder:
            for i in range(1000):
                state = extract_state(
                    simple_model,
                    simple_data,
                    components=["qpos", "qvel"],
                )
                recorder.append(state)

        return record_path

    def test_sparse_loading_with_timing(self, recorded_states_file: Path) -> None:
        """Test that sparse loading works with timing calculations."""
        from exoforge_evaluation.core.state_reader import StateReader
        from exoforge_evaluation.visualization.frame_pacer import VariableRatePacer

        with StateReader.load(recorded_states_file) as reader:
            # Verify timestep
            assert reader.timestep == pytest.approx(0.001)

            # Calculate recording FPS
            recording_fps = 1.0 / reader.timestep
            assert recording_fps == pytest.approx(1000.0)

            # Setup pacer
            pacer = VariableRatePacer(speed=1.0, recording_fps=recording_fps)

            # Calculate frame skip for 30fps display
            frame_skip = pacer.get_frame_advance(display_fps=30.0)
            assert frame_skip == 33

            # Compute display indices
            indices = reader.compute_display_indices(display_fps=30.0)

            # Should have ~30 frames for 1 second of recording
            assert len(indices) == pytest.approx(30, abs=2)

            # Preload sparse frames
            reader.preload_frames(indices)

            # Verify all display frames are accessible
            for idx in indices:
                frame = reader.get_frame(idx)
                assert "qpos" in frame
