#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for Cache Utilities
=========================

Tests for the CacheManager class including cleanup, cache path hashing,
atomic writes, environment variable override, and error handling.

Author: Paul-Otto Müller
License: Apache-2.0
"""

import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


class TestCacheManager:
    """Tests for CacheManager class."""

    def test_cleanup_removes_old_files(self, temp_dir: Path) -> None:
        """Test that cleanup removes files older than max_age_days."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        # Create cache manager with test directory
        cache = CacheManager(cache_dir=temp_dir, max_age_days=2, cleanup_on_init=False)

        # Create a file and set its mtime to 3 days ago
        old_file = temp_dir / "old_cache_entry.npy"
        old_file.touch()
        old_mtime = time.time() - (3 * 24 * 60 * 60)  # 3 days ago
        os.utime(old_file, (old_mtime, old_mtime))

        assert old_file.exists()

        # Run cleanup
        removed = cache.cleanup(max_age_days=2)

        assert removed == 1
        assert not old_file.exists()

    def test_cleanup_keeps_recent_files(self, temp_dir: Path) -> None:
        """Test that cleanup keeps files newer than max_age_days."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, max_age_days=2, cleanup_on_init=False)

        # Create a file and set its mtime to 1 day ago
        recent_file = temp_dir / "recent_cache_entry.npy"
        recent_file.touch()
        recent_mtime = time.time() - (1 * 24 * 60 * 60)  # 1 day ago
        os.utime(recent_file, (recent_mtime, recent_mtime))

        assert recent_file.exists()

        # Run cleanup
        removed = cache.cleanup(max_age_days=2)

        assert removed == 0
        assert recent_file.exists()

    def test_cache_path_hash_includes_mtime(self, temp_dir: Path) -> None:
        """Test that cache path hash changes when source file mtime changes."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, cleanup_on_init=False)

        # Create a source file
        source_file = temp_dir / "source.npz"
        source_file.touch()

        # Get cache path
        path1 = cache.get_cache_path(source_file)

        # Modify the file's mtime
        time.sleep(0.01)  # Ensure different mtime
        new_mtime = time.time() + 1
        os.utime(source_file, (new_mtime, new_mtime))

        # Get cache path again
        path2 = cache.get_cache_path(source_file)

        # Paths should be different due to different mtime
        assert path1 != path2

    def test_cache_path_same_for_unchanged_file(self, temp_dir: Path) -> None:
        """Test that cache path is consistent for unchanged source file."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, cleanup_on_init=False)

        source_file = temp_dir / "source.npz"
        source_file.touch()

        path1 = cache.get_cache_path(source_file)
        path2 = cache.get_cache_path(source_file)

        assert path1 == path2

    def test_atomic_write_creates_file(self, temp_dir: Path) -> None:
        """Test that atomic_write successfully creates cache files."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, cleanup_on_init=False)

        cache_path = temp_dir / "test_cache.npy"
        test_data = np.array([1.0, 2.0, 3.0])

        success = cache.atomic_write(cache_path, test_data)

        assert success
        assert cache_path.exists()

        # Verify data can be loaded
        loaded = np.load(cache_path)
        np.testing.assert_array_equal(loaded, test_data)

    def test_atomic_write_no_temp_file_on_success(self, temp_dir: Path) -> None:
        """Test that atomic_write leaves no temp files on success."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, cleanup_on_init=False)

        cache_path = temp_dir / "test_cache.npy"
        test_data = np.array([1.0, 2.0, 3.0])

        cache.atomic_write(cache_path, test_data)

        # Check no .tmp files remain
        tmp_files = list(temp_dir.glob("*.tmp"))
        assert len(tmp_files) == 0

    def test_atomic_write_returns_false_on_permission_error(
        self, temp_dir: Path
    ) -> None:
        """Test that atomic_write returns False on permission errors."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, cleanup_on_init=False)
        cache_path = temp_dir / "test_cache.npy"

        # Mock os.replace to raise PermissionError
        with patch("os.replace", side_effect=PermissionError("No permission")):
            with patch("os.unlink"):  # Don't actually try to delete
                success = cache.atomic_write(cache_path, np.array([1.0]))

        # Should return False, not raise
        assert success is False

    def test_env_var_override(self, temp_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that EXOFORGE_CACHE_DIR environment variable is respected."""
        from exoforge_evaluation.core.cache_utils import get_cache_dir

        custom_path = temp_dir / "custom_cache"
        monkeypatch.setenv("EXOFORGE_CACHE_DIR", str(custom_path))

        result = get_cache_dir()

        assert result == custom_path

    def test_default_cache_dir_without_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test default cache directory when env var is not set."""
        from exoforge_evaluation.core.cache_utils import get_cache_dir

        monkeypatch.delenv("EXOFORGE_CACHE_DIR", raising=False)

        result = get_cache_dir()

        assert result == Path.home() / ".cache" / "exoforge"

    def test_get_cache_subdir(self, temp_dir: Path) -> None:
        """Test that get_cache_subdir returns a directory path."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, cleanup_on_init=False)

        source_file = temp_dir / "source.npz"
        source_file.touch()

        subdir = cache.get_cache_subdir(source_file)

        assert subdir.parent == temp_dir
        assert "source" in subdir.name  # Contains original filename

    def test_is_cached(self, temp_dir: Path) -> None:
        """Test is_cached returns correct status."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, cleanup_on_init=False)

        source_file = temp_dir / "source.npz"
        source_file.touch()

        # Initially not cached
        assert not cache.is_cached(source_file, ".npy")

        # Create cache file
        cache_path = cache.get_cache_path(source_file, ".npy")
        cache.atomic_write(cache_path, np.array([1.0]))

        # Now cached
        assert cache.is_cached(source_file, ".npy")

    def test_clear_removes_all_entries(self, temp_dir: Path) -> None:
        """Test that clear() removes all cache entries."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, cleanup_on_init=False)

        # Create some cache files
        for i in range(3):
            (temp_dir / f"cache_{i}.npy").touch()

        # Create a subdirectory with files
        subdir = temp_dir / "subdir"
        subdir.mkdir()
        (subdir / "nested.npy").touch()

        removed = cache.clear()

        assert removed == 4  # 3 files + 1 directory
        assert list(temp_dir.iterdir()) == []

    def test_cleanup_handles_directories(self, temp_dir: Path) -> None:
        """Test that cleanup handles old directories correctly."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        cache = CacheManager(cache_dir=temp_dir, max_age_days=2, cleanup_on_init=False)

        # Create an old directory
        old_dir = temp_dir / "old_cache_dir"
        old_dir.mkdir()
        (old_dir / "file.npy").touch()

        old_mtime = time.time() - (3 * 24 * 60 * 60)  # 3 days ago
        os.utime(old_dir, (old_mtime, old_mtime))

        removed = cache.cleanup(max_age_days=2)

        assert removed == 1
        assert not old_dir.exists()

    def test_cleanup_on_init_true(self, temp_dir: Path) -> None:
        """Test that cleanup runs on init when cleanup_on_init=True."""
        from exoforge_evaluation.core.cache_utils import CacheManager

        # Create an old file before initializing cache manager
        old_file = temp_dir / "old_file.npy"
        old_file.touch()
        old_mtime = time.time() - (3 * 24 * 60 * 60)
        os.utime(old_file, (old_mtime, old_mtime))

        # Initialize with cleanup_on_init=True
        CacheManager(cache_dir=temp_dir, max_age_days=2, cleanup_on_init=True)

        # Old file should be removed
        assert not old_file.exists()
