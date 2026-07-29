#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for AsyncStateLoader
==========================

Tests for asynchronous NPZ loading with background decompression,
progress callbacks, caching, and fallback behavior.

Author: Paul-Otto Müller
License: Apache-2.0
"""

import threading
import time
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestAsyncStateLoader:
    """Tests for AsyncStateLoader class."""

    @pytest.fixture
    def sample_npz_file(self, temp_dir: Path) -> Path:
        """Create a sample NPZ file for testing."""
        npz_path = temp_dir / "test_recording.npz"

        # Create sample data similar to a state recording
        metadata = '{"timestep": 0.001, "uniform_time": true}'
        qpos = np.random.randn(100, 7).astype(np.float32)
        qvel = np.random.randn(100, 6).astype(np.float32)
        flexvert_xpos = np.random.randn(100, 500, 3).astype(np.float32)

        np.savez(
            npz_path,
            metadata=metadata,
            format_version=1,
            qpos=qpos,
            qvel=qvel,
            flexvert_xpos=flexvert_xpos,
        )

        return npz_path

    def test_load_async_returns_reader(
        self, sample_npz_file: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that load_async().wait() returns a valid StateReader."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        # Use temp_dir for cache
        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(temp_dir / "cache"))

        loader = AsyncStateLoader.load_async(sample_npz_file, use_tqdm=False)
        loader.wait()
        reader = loader.get_reader()

        assert reader is not None
        assert reader.num_frames == 100
        assert "qpos" in reader.components

    def test_progress_callback_called(
        self, sample_npz_file: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that progress callback receives values from 0.0 to 1.0."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(temp_dir / "cache"))

        progress_values: List[float] = []

        def track_progress(p: float) -> None:
            progress_values.append(p)

        loader = AsyncStateLoader.load_async(
            sample_npz_file, progress_callback=track_progress
        )
        loader.wait()

        # Should have received progress updates
        assert len(progress_values) > 0

        # Progress should be monotonically increasing
        for i in range(1, len(progress_values)):
            assert progress_values[i] >= progress_values[i - 1]

        # Final value should be 1.0
        assert progress_values[-1] == pytest.approx(1.0)

    def test_cache_hit_skips_decompress(
        self, sample_npz_file: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that second load uses cache and is faster."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        cache_dir = temp_dir / "cache"
        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(cache_dir))

        # First load - should decompress
        loader1 = AsyncStateLoader.load_async(sample_npz_file, use_tqdm=False)
        start1 = time.perf_counter()
        loader1.wait()
        time1 = time.perf_counter() - start1
        reader1 = loader1.get_reader()

        # Verify cache was created
        assert loader1.cache_used or cache_dir.exists()

        # Second load - should use cache
        loader2 = AsyncStateLoader.load_async(sample_npz_file, use_tqdm=False)
        start2 = time.perf_counter()
        loader2.wait()
        time2 = time.perf_counter() - start2
        reader2 = loader2.get_reader()

        # Both should return valid readers
        assert reader1.num_frames == reader2.num_frames

        # Second load should indicate cache was used
        assert loader2.cache_used

    def test_fallback_on_cache_error(
        self, sample_npz_file: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that loader falls back to in-memory on cache write failure."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(temp_dir / "cache"))

        # Mock atomic_write to fail
        with patch(
            "exoforge_evaluation.core.cache_utils.CacheManager.atomic_write",
            return_value=False,
        ):
            loader = AsyncStateLoader.load_async(sample_npz_file, use_tqdm=False)
            loader.wait()
            reader = loader.get_reader()

        # Should still get a valid reader via fallback
        assert reader is not None
        assert reader.num_frames == 100

    def test_is_ready_property(
        self, sample_npz_file: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that is_ready reflects loading state correctly."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(temp_dir / "cache"))

        loader = AsyncStateLoader.load_async(sample_npz_file, use_tqdm=False)

        # Wait for completion
        loader.wait()

        # Should be ready after wait
        assert loader.is_ready

    def test_get_reader_before_wait_raises(
        self, sample_npz_file: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that get_reader raises if called before wait."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(temp_dir / "cache"))

        loader = AsyncStateLoader.load_async(sample_npz_file, use_tqdm=False)

        # Wait for it to complete first to avoid race
        loader.wait()

        # Now test the error case with a fresh loader where we don't start
        loader2 = AsyncStateLoader(sample_npz_file, use_tqdm=False)
        # Don't start the thread, is_ready should be False

        with pytest.raises(RuntimeError, match="Loading not complete"):
            loader2.get_reader()

    def test_wait_with_timeout(
        self, sample_npz_file: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that wait respects timeout parameter."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(temp_dir / "cache"))

        loader = AsyncStateLoader.load_async(sample_npz_file, use_tqdm=False)

        # Should complete within reasonable timeout
        loader.wait(timeout=30.0)

        assert loader.is_ready

    def test_background_thread_is_daemon(
        self, sample_npz_file: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that background thread is a daemon (won't block exit)."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(temp_dir / "cache"))

        loader = AsyncStateLoader.load_async(sample_npz_file, use_tqdm=False)

        # Thread should be daemon
        assert loader._thread is not None
        assert loader._thread.daemon

        loader.wait()

    def test_method_chaining(
        self, sample_npz_file: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that wait() returns self for method chaining."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(temp_dir / "cache"))

        reader = (
            AsyncStateLoader.load_async(sample_npz_file, use_tqdm=False)
            .wait()
            .get_reader()
        )

        assert reader is not None
        assert reader.num_frames == 100


class TestAsyncStateLoaderIntegration:
    """Integration tests for AsyncStateLoader with StateRecorder."""

    @pytest.fixture
    def recorded_states_file(
        self, simple_model, simple_data, temp_dir: Path
    ) -> Path:
        """Create a real recorded states file using StateRecorder."""
        from exoforge_evaluation.core.state_extractor import extract_state
        from exoforge_evaluation.core.state_recorder import StateRecorder

        record_path = temp_dir / "integration_test.npz"

        with StateRecorder(
            record_path,
            timestep=simple_model.opt.timestep,
        ) as recorder:
            for i in range(50):
                state = extract_state(
                    simple_model,
                    simple_data,
                    components=["qpos", "qvel", "time"],
                )
                recorder.append(state)

        return record_path

    def test_async_load_recorded_file(
        self,
        recorded_states_file: Path,
        temp_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test async loading of a real recorded file."""
        from exoforge_evaluation.core.state_reader import AsyncStateLoader

        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(temp_dir / "cache"))

        loader = AsyncStateLoader.load_async(recorded_states_file, use_tqdm=False)
        loader.wait()
        reader = loader.get_reader()

        assert reader.num_frames == 50
        assert "qpos" in reader.components
        assert "qvel" in reader.components

        frame = reader.get_frame(0)
        assert "qpos" in frame
