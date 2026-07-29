#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for Sparse Frame Loading
==============================

Tests for StateReader's sparse frame loading capabilities including
display index calculation, frame preloading, buffer reuse, and
memory efficiency.

Author: Paul-Otto Müller
License: Apache-2.0
"""

import gc
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pytest


class TestComputeDisplayIndices:
    """Tests for StateReader.compute_display_indices()."""

    @pytest.fixture
    def high_fps_recording(self, temp_dir: Path) -> Path:
        """Create a recording at 1000 Hz (0.001s timestep)."""
        npz_path = temp_dir / "high_fps_recording.npz"

        metadata = '{"timestep": 0.001, "uniform_time": true}'
        qpos = np.random.randn(1000, 7).astype(np.float32)

        np.savez(npz_path, metadata=metadata, format_version=1, qpos=qpos)
        return npz_path

    @pytest.fixture
    def medium_fps_recording(self, temp_dir: Path) -> Path:
        """Create a recording at 100 Hz (0.01s timestep)."""
        npz_path = temp_dir / "medium_fps_recording.npz"

        metadata = '{"timestep": 0.01, "uniform_time": true}'
        qpos = np.random.randn(300, 7).astype(np.float32)

        np.savez(npz_path, metadata=metadata, format_version=1, qpos=qpos)
        return npz_path

    def test_compute_display_indices_1000hz_30fps(
        self, high_fps_recording: Path
    ) -> None:
        """Test index calculation for 1000Hz recording at 30fps display."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(high_fps_recording) as reader:
            indices = reader.compute_display_indices(display_fps=30.0)

            # 1000Hz / 30fps = ~33 frame skip
            expected_skip = 33
            expected_indices = np.arange(0, 1000, expected_skip)

            np.testing.assert_array_equal(indices, expected_indices)

    def test_compute_display_indices_1000hz_60fps(
        self, high_fps_recording: Path
    ) -> None:
        """Test index calculation for 1000Hz recording at 60fps display."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(high_fps_recording) as reader:
            indices = reader.compute_display_indices(display_fps=60.0)

            # 1000Hz / 60fps = ~16 frame skip
            expected_skip = 16
            expected_indices = np.arange(0, 1000, expected_skip)

            np.testing.assert_array_equal(indices, expected_indices)

    def test_compute_display_indices_100hz_30fps(
        self, medium_fps_recording: Path
    ) -> None:
        """Test index calculation for 100Hz recording at 30fps display."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(medium_fps_recording) as reader:
            indices = reader.compute_display_indices(display_fps=30.0)

            # 100Hz / 30fps = ~3 frame skip
            expected_skip = 3
            expected_indices = np.arange(0, 300, expected_skip)

            np.testing.assert_array_equal(indices, expected_indices)

    def test_compute_display_indices_same_fps(self, medium_fps_recording: Path) -> None:
        """Test that display_fps >= recording_fps returns every frame."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(medium_fps_recording) as reader:
            # 100Hz recording at 100fps display - every frame
            indices = reader.compute_display_indices(display_fps=100.0)

            expected_indices = np.arange(0, 300, 1)
            np.testing.assert_array_equal(indices, expected_indices)

    def test_compute_display_indices_higher_fps(
        self, medium_fps_recording: Path
    ) -> None:
        """Test that display_fps > recording_fps still returns all frames."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(medium_fps_recording) as reader:
            # 100Hz recording at 200fps display - can't show more than recorded
            indices = reader.compute_display_indices(display_fps=200.0)

            # Should return all frames (skip = 1)
            expected_indices = np.arange(0, 300, 1)
            np.testing.assert_array_equal(indices, expected_indices)


class TestPreloadFrames:
    """Tests for StateReader.preload_frames()."""

    @pytest.fixture
    def sample_recording(self, temp_dir: Path) -> Path:
        """Create a sample recording for preloading tests."""
        npz_path = temp_dir / "preload_test.npz"

        metadata = '{"timestep": 0.001, "uniform_time": true}'
        qpos = np.random.randn(100, 7).astype(np.float32)
        qvel = np.random.randn(100, 6).astype(np.float32)

        np.savez(npz_path, metadata=metadata, format_version=1, qpos=qpos, qvel=qvel)
        return npz_path

    def test_preload_frames_subset(self, sample_recording: Path) -> None:
        """Test that preload_frames loads only specified indices."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            indices = np.array([0, 10, 20, 30])
            reader.preload_frames(indices)

            # Check buffer contains only specified indices
            assert set(reader._frame_buffer.keys()) == {0, 10, 20, 30}
            assert len(reader._frame_buffer) == 4

    def test_preload_frames_enables_buffer(self, sample_recording: Path) -> None:
        """Test that preload_frames enables buffer usage."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            assert not reader._use_frame_buffer

            reader.preload_frames(np.array([0, 1, 2]))

            assert reader._use_frame_buffer

    def test_preload_frames_progress_callback(self, sample_recording: Path) -> None:
        """Test that preload_frames calls progress callback."""
        from exoforge_evaluation.core.state_reader import StateReader

        progress_values = []

        def track_progress(p: float) -> None:
            progress_values.append(p)

        with StateReader.load(sample_recording) as reader:
            indices = np.array([0, 25, 50, 75])
            reader.preload_frames(indices, progress_callback=track_progress)

        # Should have 4 progress updates
        assert len(progress_values) == 4
        assert progress_values == pytest.approx([0.25, 0.5, 0.75, 1.0])

    def test_clear_frame_buffer(self, sample_recording: Path) -> None:
        """Test that clear_frame_buffer releases memory."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            reader.preload_frames(np.array([0, 1, 2, 3, 4]))

            assert len(reader._frame_buffer) == 5
            assert reader._use_frame_buffer

            reader.clear_frame_buffer()

            assert len(reader._frame_buffer) == 0
            assert not reader._use_frame_buffer


class TestGetFrameBufferReuse:
    """Tests for get_frame() buffer reuse behavior."""

    @pytest.fixture
    def sample_recording(self, temp_dir: Path) -> Path:
        """Create a sample recording."""
        npz_path = temp_dir / "buffer_test.npz"

        metadata = '{"timestep": 0.001, "uniform_time": true}'
        qpos = np.arange(100 * 7, dtype=np.float32).reshape(100, 7)

        np.savez(npz_path, metadata=metadata, format_version=1, qpos=qpos)
        return npz_path

    def test_get_frame_reuses_buffer_with_preload(self, sample_recording: Path) -> None:
        """Test that get_frame returns same dict object when using preloaded buffer."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            reader.preload_frames(np.array([0, 1, 2]))

            frame1 = reader.get_frame(0)
            frame2 = reader.get_frame(1)

            # Should be the same dict object (reused)
            assert frame1 is frame2

    def test_get_frame_data_correct_with_buffer(self, sample_recording: Path) -> None:
        """Test that get_frame returns correct data when using buffer."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            reader.preload_frames(np.array([0, 50]))

            frame0 = reader.get_frame(0)
            qpos0 = frame0["qpos"].copy()  # Copy before next call

            frame50 = reader.get_frame(50)
            qpos50 = frame50["qpos"]

            # Data should be different
            assert not np.array_equal(qpos0, qpos50)

            # Frame 0 qpos should start with 0
            assert qpos0[0] == pytest.approx(0.0)

            # Frame 50 qpos should start with 50*7 = 350
            assert qpos50[0] == pytest.approx(350.0)

    def test_get_frame_without_preload_returns_new_dict(
        self, sample_recording: Path
    ) -> None:
        """Test that get_frame without preload returns different dicts."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            # No preload - direct NPZ access
            frame1 = reader.get_frame(0)
            frame2 = reader.get_frame(1)

            # Should be different dict objects
            assert frame1 is not frame2

    def test_get_frame_falls_back_for_non_preloaded(
        self, sample_recording: Path
    ) -> None:
        """Test that get_frame loads directly for non-preloaded indices."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(sample_recording) as reader:
            # Only preload frames 0 and 10
            reader.preload_frames(np.array([0, 10]))

            # Access preloaded frame - uses buffer
            frame0 = reader.get_frame(0)
            assert "qpos" in frame0

            # Access non-preloaded frame - direct load
            frame5 = reader.get_frame(5)
            assert "qpos" in frame5

            # Non-preloaded should still work correctly
            assert frame5["qpos"][0] == pytest.approx(5 * 7.0)


class TestSparseLoadingMemory:
    """Tests for memory efficiency of sparse loading."""

    @pytest.fixture
    def large_recording(self, temp_dir: Path) -> Path:
        """Create a larger recording for memory tests."""
        npz_path = temp_dir / "large_recording.npz"

        metadata = '{"timestep": 0.001, "uniform_time": true}'
        # 1000 frames with large arrays
        qpos = np.random.randn(1000, 7).astype(np.float32)
        flexvert_xpos = np.random.randn(1000, 500, 3).astype(np.float32)

        np.savez(
            npz_path,
            metadata=metadata,
            format_version=1,
            qpos=qpos,
            flexvert_xpos=flexvert_xpos,
        )
        return npz_path

    def test_preload_reduces_buffer_size(self, large_recording: Path) -> None:
        """Test that sparse preloading uses less memory than full preload."""
        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(large_recording) as reader:
            # Sparse preload: only 30 frames (for 30fps display of 1000Hz recording)
            sparse_indices = reader.compute_display_indices(display_fps=30.0)
            reader.preload_frames(sparse_indices)

            sparse_buffer_size = len(reader._frame_buffer)

            # Should be ~30 frames (1000 / 33 ≈ 30)
            assert sparse_buffer_size < 35
            assert sparse_buffer_size == len(sparse_indices)

            reader.clear_frame_buffer()

            # Full preload would be 1000 frames
            # (we don't actually do it to save test time)
            full_frame_count = reader.num_frames
            assert full_frame_count == 1000

            # Sparse loading uses ~3% of frames
            ratio = sparse_buffer_size / full_frame_count
            assert ratio < 0.05  # Less than 5%

    def test_frame_buffer_contains_copies(self, temp_dir: Path) -> None:
        """Test that preloaded frames contain copies, not views."""
        npz_path = temp_dir / "copy_test.npz"

        metadata = '{"timestep": 0.001, "uniform_time": true}'
        original_data = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)

        np.savez(npz_path, metadata=metadata, format_version=1, qpos=original_data)

        from exoforge_evaluation.core.state_reader import StateReader

        with StateReader.load(npz_path) as reader:
            reader.preload_frames(np.array([0]))

            # Modify the buffer data
            reader._frame_buffer[0]["qpos"][0] = 999.0

            # Original file data should be unchanged
            fresh_reader = StateReader.load(npz_path)
            fresh_frame = fresh_reader.get_frame(0)
            assert fresh_frame["qpos"][0] == pytest.approx(1.0)
            fresh_reader.close()
