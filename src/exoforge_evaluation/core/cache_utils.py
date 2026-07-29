#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Cache Utilities for Exoforge Evaluation
========================================

Provides file-system caching utilities for expensive operations like
NPZ decompression. Caches are stored in ~/.cache/exoforge by default,
configurable via EXOFORGE_CACHE_DIR environment variable.

Features:
    - 2-day automatic cleanup of stale cache entries
    - Atomic file writes to prevent corruption
    - Hash-based cache keys including file modification time
    - Graceful fallback on permission/disk errors

Usage:
    from exoforge_evaluation.core.cache_utils import CacheManager

    cache = CacheManager()
    cache_path = cache.get_cache_path(source_file)
    if not cache_path.exists():
        cache.atomic_write(cache_path, data)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

# Default cache location
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "exoforge"

# Maximum age in days before cache entries are cleaned up
DEFAULT_MAX_AGE_DAYS = 2


def get_cache_dir() -> Path:
    """Get the cache directory path.

    Returns the path from EXOFORGE_CACHE_DIR environment variable if set,
    otherwise returns ~/.cache/exoforge.

    Returns:
        Path to the cache directory.
    """
    env_path = os.environ.get("EXOFORGE_CACHE_DIR")
    if env_path:
        return Path(env_path)
    return DEFAULT_CACHE_DIR


class CacheManager:
    """Manages file-system cache for expensive operations.

    Handles cache directory creation, cleanup of stale entries,
    atomic writes, and hash-based cache key generation.

    Attributes:
        cache_dir: Path to the cache directory.
        max_age_days: Maximum age in days before cleanup.
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        max_age_days: float = DEFAULT_MAX_AGE_DAYS,
        cleanup_on_init: bool = True,
    ):
        """Initialize the cache manager.

        Args:
            cache_dir: Cache directory path. Uses get_cache_dir() if None.
            max_age_days: Maximum age in days for cache entries.
            cleanup_on_init: Whether to run cleanup on initialization.
        """
        self.cache_dir = cache_dir or get_cache_dir()
        self.max_age_days = max_age_days
        self._initialized = False

        if cleanup_on_init:
            self._ensure_initialized()

    def _ensure_initialized(self) -> bool:
        """Ensure cache directory exists and run cleanup.

        Returns:
            True if initialization succeeded, False on error.
        """
        if self._initialized:
            return True

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.cleanup()
            self._initialized = True
            return True
        except (OSError, PermissionError) as e:
            logger.warning(f"Failed to initialize cache directory: {e}")
            return False

    def cleanup(self, max_age_days: Optional[float] = None) -> int:
        """Remove cache entries older than max_age_days.

        Args:
            max_age_days: Override default max age. Uses self.max_age_days if None.

        Returns:
            Number of entries removed.
        """
        if max_age_days is None:
            max_age_days = self.max_age_days

        if not self.cache_dir.exists():
            return 0

        max_age_seconds = max_age_days * 24 * 60 * 60
        now = time.time()
        removed = 0

        try:
            for entry in self.cache_dir.iterdir():
                try:
                    mtime = entry.stat().st_mtime
                    age = now - mtime

                    if age > max_age_seconds:
                        if entry.is_dir():
                            shutil.rmtree(entry)
                        else:
                            entry.unlink()
                        removed += 1
                        logger.debug(f"Removed stale cache entry: {entry.name}")
                except (OSError, PermissionError) as e:
                    logger.warning(f"Failed to remove cache entry {entry}: {e}")
        except (OSError, PermissionError) as e:
            logger.warning(f"Failed to iterate cache directory: {e}")

        if removed > 0:
            logger.info(f"Cleaned up {removed} stale cache entries")

        return removed

    def get_cache_path(
        self,
        source_path: Union[str, Path],
        suffix: str = "",
    ) -> Path:
        """Generate a cache path for a source file.

        The cache key is a SHA256 hash of the source path and its
        modification time, ensuring cache invalidation when the
        source file changes.

        Args:
            source_path: Path to the source file.
            suffix: Optional suffix for the cache path (e.g., ".npy").

        Returns:
            Path to the cache location (may not exist yet).
        """
        source_path = Path(source_path).resolve()

        # Get modification time for cache invalidation
        try:
            mtime = source_path.stat().st_mtime
        except (OSError, FileNotFoundError):
            # File doesn't exist yet or inaccessible - use 0
            mtime = 0

        # Create hash of path + mtime
        key_string = f"{source_path}:{mtime}"
        hash_digest = hashlib.sha256(key_string.encode()).hexdigest()[:16]

        # Use first 16 chars of hash + original filename for readability
        cache_name = f"{hash_digest}_{source_path.stem}{suffix}"

        return self.cache_dir / cache_name

    def get_cache_subdir(self, source_path: Union[str, Path]) -> Path:
        """Get a cache subdirectory for a source file.

        Creates a subdirectory named by the hash of the source file,
        useful for storing multiple cache files per source.

        Args:
            source_path: Path to the source file.

        Returns:
            Path to the cache subdirectory (may not exist yet).
        """
        source_path = Path(source_path).resolve()

        try:
            mtime = source_path.stat().st_mtime
        except (OSError, FileNotFoundError):
            mtime = 0

        key_string = f"{source_path}:{mtime}"
        hash_digest = hashlib.sha256(key_string.encode()).hexdigest()[:16]

        return self.cache_dir / f"{hash_digest}_{source_path.stem}"

    def atomic_write(
        self,
        path: Path,
        data: np.ndarray,
    ) -> bool:
        """Atomically write numpy array to cache path.

        Writes to a temporary file first, then atomically renames
        to the target path. This prevents partial/corrupt files.

        Args:
            path: Target cache path (should end with .npy).
            data: Numpy array to write.

        Returns:
            True if write succeeded, False on error.
        """
        if not self._ensure_initialized():
            return False

        try:
            # Ensure parent directory exists
            path.parent.mkdir(parents=True, exist_ok=True)

            # Write to temp file in same directory (for same-filesystem rename)
            # Use .npy extension to match what np.save expects
            fd, tmp_path = tempfile.mkstemp(
                suffix=".npy",
                prefix=path.stem + "_",
                dir=path.parent,
            )
            try:
                os.close(fd)
                # np.save with .npy extension won't add another extension
                np.save(tmp_path, data)

                # Atomic rename
                os.replace(tmp_path, path)
                logger.debug(f"Wrote cache file: {path.name}")
                return True
            except Exception:
                # Clean up temp file on error
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise

        except (OSError, PermissionError) as e:
            logger.warning(f"Failed to write cache file {path}: {e}")
            return False

    def atomic_write_bytes(
        self,
        path: Path,
        data: bytes,
    ) -> bool:
        """Atomically write raw bytes to cache path.

        Args:
            path: Target cache path.
            data: Bytes to write.

        Returns:
            True if write succeeded, False on error.
        """
        if not self._ensure_initialized():
            return False

        try:
            path.parent.mkdir(parents=True, exist_ok=True)

            fd, tmp_path = tempfile.mkstemp(
                suffix=".tmp",
                prefix=path.stem + "_",
                dir=path.parent,
            )
            try:
                os.close(fd)
                with open(tmp_path, "wb") as f:
                    f.write(data)

                os.replace(tmp_path, path)
                logger.debug(f"Wrote cache file: {path.name}")
                return True
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise

        except (OSError, PermissionError) as e:
            logger.warning(f"Failed to write cache file {path}: {e}")
            return False

    def is_cached(self, source_path: Union[str, Path], suffix: str = "") -> bool:
        """Check if a source file has a valid cache entry.

        Args:
            source_path: Path to the source file.
            suffix: Cache file suffix.

        Returns:
            True if cache exists and is valid.
        """
        cache_path = self.get_cache_path(source_path, suffix)
        return cache_path.exists()

    def clear(self) -> int:
        """Remove all cache entries.

        Returns:
            Number of entries removed.
        """
        if not self.cache_dir.exists():
            return 0

        removed = 0
        try:
            for entry in self.cache_dir.iterdir():
                try:
                    if entry.is_dir():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()
                    removed += 1
                except (OSError, PermissionError) as e:
                    logger.warning(f"Failed to remove cache entry {entry}: {e}")
        except (OSError, PermissionError) as e:
            logger.warning(f"Failed to iterate cache directory: {e}")

        return removed


# Module-level singleton for convenience
_default_cache: Optional[CacheManager] = None


def get_default_cache() -> CacheManager:
    """Get the default cache manager singleton.

    Returns:
        The default CacheManager instance.
    """
    global _default_cache
    if _default_cache is None:
        _default_cache = CacheManager()
    return _default_cache
