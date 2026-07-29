#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
State Reader - Load and Analyze Recorded States
================================================

Reads NPZ files created by StateRecorder and provides convenient access
to frame data, including utilities for generating contact heatmaps.

Supports FORMAT_VERSION 1 (structured contact arrays with offset indexing).

Features:
    - Lazy loading: Only loads requested data
    - Frame iteration: Efficient sequential access
    - Contact heatmaps: Convert sparse contacts to dense per-vertex arrays
    - Force type selection: Normal, tangent, total, or magnitude
    - Metadata access: Model info, trajectory details
    - Time reconstruction: Compute from metadata if uniform timestep

Usage:
    from exoforge_evaluation.core.state_reader import StateReader

    reader = StateReader.load(Path("states.npz"))

    # Access metadata
    print(reader.metadata)
    print(f"Recorded {reader.num_frames} frames")

    # Get single frame
    state = reader.get_frame(0)
    print(state["qpos"])

    # Iterate frames
    for i, state in enumerate(reader.iter_frames()):
        process(state)

    # Generate contact heatmap with force type selection
    heatmap = reader.get_contact_heatmap(
        flex_id=0,
        frame_range=(0, 100),
        n_verts=1000,
        aggregation="max",
        force_type=ForceType.NORMAL,
    )

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Optional, Union

import numpy as np

from exoforge_evaluation.core.state_extractor import FORMAT_VERSION, ForceType
from exoforge_evaluation.core.state_recorder import to_dense_contacts

# Optional tqdm import with graceful fallback
try:
    from tqdm import tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    tqdm = None  # type: ignore[misc, assignment]

logger = logging.getLogger(__name__)


class StateReader:
    """Reads and analyzes recorded simulation states.

    Provides efficient access to state data stored in NPZ format
    by StateRecorder, including contact heatmap generation.

    Supports FORMAT_VERSION 1 with structured contact arrays.

    Attributes:
        path: Path to NPZ file.
        metadata: Metadata dict stored with recording.
        num_frames: Total number of recorded frames.
        components: List of recorded state components.
        format_version: Storage format version.
    """

    def __init__(self, npz_file: np.lib.npyio.NpzFile, path: Path):
        """Initialize reader with open NPZ file.

        Use StateReader.load() instead of calling this directly.

        Args:
            npz_file: Open NPZ file handle.
            path: Path to the NPZ file.
        """
        self._npz = npz_file
        self.path = path

        # Read format version (default to 1 for new format)
        if "format_version" in self._npz:
            self.format_version = int(self._npz["format_version"])
        else:
            self.format_version = 1

        # Validate format version
        if self.format_version > FORMAT_VERSION:
            raise ValueError(
                f"Unsupported format version {self.format_version}. "
                f"Maximum supported: {FORMAT_VERSION}"
            )

        # Parse metadata
        if "metadata" in self._npz:
            self.metadata = json.loads(str(self._npz["metadata"]))
        else:
            self.metadata = {}

        # Extract time-related metadata
        self._uniform_time = self.metadata.get("uniform_time", False)
        self._timestep = self.metadata.get("timestep", None)

        # Determine components (exclude internal keys)
        internal_keys = {
            "metadata",
            "format_version",
            "contacts",
            "contact_offsets",
            "full_contacts",
            "full_contacts_offsets",
            "efc_force",
            "efc_force_offsets",
            "efc_pos",
            "efc_pos_offsets",
        }
        self.components = [k for k in self._npz.files if k not in internal_keys]

        # Add contacts_per_vertex to components if contact data exists
        if "contacts" in self._npz:
            self.components.append("contacts_per_vertex")

        # Add variable-length components if their data exists
        if "full_contacts" in self._npz:
            self.components.append("full_contacts")
        if "efc_force" in self._npz:
            self.components.append("efc_force")
        if "efc_pos" in self._npz:
            self.components.append("efc_pos")

        # Get frame count from contact_offsets or first array component
        self.num_frames = 0
        if "contact_offsets" in self._npz:
            self.num_frames = len(self._npz["contact_offsets"]) - 1
        else:
            for comp in self.components:
                if comp not in ("contacts_per_vertex",):
                    arr = self._npz[comp]
                    self.num_frames = arr.shape[0]
                    break

        # Lazy-loaded caches
        self._contacts_cache: Optional[np.ndarray] = None
        self._offsets_cache: Optional[np.ndarray] = None
        self._full_contacts_cache: Optional[np.ndarray] = None
        self._full_contacts_offsets_cache: Optional[np.ndarray] = None
        self._efc_force_cache: Optional[np.ndarray] = None
        self._efc_force_offsets_cache: Optional[np.ndarray] = None
        self._efc_pos_cache: Optional[np.ndarray] = None
        self._efc_pos_offsets_cache: Optional[np.ndarray] = None

        # Sparse frame support
        self._frame_buffer: dict[int, dict[str, Any]] = {}
        self._reusable_frame: dict[str, Any] = {}
        self._use_frame_buffer: bool = False

    @property
    def timestep(self) -> Optional[float]:
        """Recording timestep in seconds, or None if not available.

        This is the time interval between recorded frames. For recordings
        made with record_interval > 1, this is the effective timestep
        (model.opt.timestep * record_interval).

        Returns:
            Timestep in seconds, or None if metadata unavailable.
        """
        return self._timestep

    @classmethod
    def load(cls, path: Union[str, Path]) -> "StateReader":
        """Load state recording from NPZ file.

        Args:
            path: Path to NPZ file created by StateRecorder.

        Returns:
            StateReader instance.

        Raises:
            FileNotFoundError: If file doesn't exist.
            ValueError: If file format is invalid.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"State file not found: {path}")

        npz_file = np.load(path, allow_pickle=True)
        return cls(npz_file, path)

    @classmethod
    def _from_cached_arrays(
        cls, path: Union[str, Path], arrays: dict[str, np.ndarray]
    ) -> "StateReader":
        """Create StateReader from pre-loaded (memory-mapped) arrays.

        This is used by AsyncStateLoader to create a reader from cached
        .npy files with memory-mapped access, avoiding NPZ decompression.

        Args:
            path: Original path (for reference only).
            arrays: Dict of component name -> numpy array (typically mmap'd).

        Returns:
            StateReader instance using the provided arrays.
        """
        # Create a fake NPZ-like object that wraps the dict
        class CachedArrayDict:
            """Wrapper that makes a dict look like an NPZ file."""

            def __init__(self, arrays: dict[str, np.ndarray]):
                self._arrays = arrays
                self.files = list(arrays.keys())

            def __getitem__(self, key: str) -> np.ndarray:
                return self._arrays[key]

            def __contains__(self, key: str) -> bool:
                return key in self._arrays

            def get(self, key: str, default: Any = None) -> Any:
                return self._arrays.get(key, default)

            def close(self) -> None:
                # Memory-mapped arrays are automatically cleaned up
                self._arrays.clear()

        fake_npz = CachedArrayDict(arrays)
        return cls(fake_npz, Path(path))  # type: ignore[arg-type]

    def close(self) -> None:
        """Close the NPZ file handle."""
        self._npz.close()

    def __enter__(self) -> "StateReader":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()

    def get_frame(self, index: int) -> dict[str, Any]:
        """Get state data for a single frame.

        If preload_frames() was called and this index is in the buffer,
        returns data from the buffer. Otherwise loads directly from NPZ.

        When using preloaded frames, the same dict object is reused to
        avoid per-call allocations (data is copied into the dict).

        Args:
            index: Frame index (0-based).

        Returns:
            Dictionary with state components for the frame.

        Raises:
            IndexError: If index out of range.
        """
        if index < 0 or index >= self.num_frames:
            raise IndexError(f"Frame index {index} out of range [0, {self.num_frames})")

        # Check frame buffer first (sparse preloaded frames)
        if self._use_frame_buffer and index in self._frame_buffer:
            cached = self._frame_buffer[index]
            # Copy into reusable dict to avoid allocations
            for key, value in cached.items():
                self._reusable_frame[key] = value
            return self._reusable_frame

        # Direct load from NPZ
        state: dict[str, Any] = {}

        for comp in self.components:
            if comp == "contacts_per_vertex":
                state[comp] = self._get_frame_contacts(index)
            elif comp == "full_contacts":
                state[comp] = self._get_frame_full_contacts(index)
            elif comp == "efc_force":
                state[comp] = self._get_frame_efc_force(index)
            elif comp == "efc_pos":
                state[comp] = self._get_frame_efc_pos(index)
            elif comp == "time" and self._uniform_time:
                # Reconstruct time from timestep
                state[comp] = index * self._timestep if self._timestep else float(index)
            else:
                state[comp] = self._npz[comp][index]

        # Add time if uniform and not in components
        if "time" not in state and self._uniform_time and self._timestep:
            state["time"] = index * self._timestep

        return state

    def compute_display_indices(self, display_fps: float) -> np.ndarray:
        """Compute frame indices needed for playback at a given display FPS.

        For a recording at 1000Hz displayed at 30fps, only frames
        0, 33, 66, 99, ... are needed. This reduces data access by ~97%.

        Args:
            display_fps: Target display frame rate in Hz.

        Returns:
            Array of frame indices needed for playback.
        """
        if self._timestep is None or self._timestep <= 0:
            # No timestep info - return all frames
            return np.arange(self.num_frames)

        recording_fps = 1.0 / self._timestep
        frame_skip = max(1, int(recording_fps / display_fps))

        indices = np.arange(0, self.num_frames, frame_skip)
        return indices

    def preload_frames(
        self,
        indices: np.ndarray,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> None:
        """Preload specific frame indices into the frame buffer.

        After calling this, get_frame() will return data from the buffer
        for preloaded indices, avoiding per-call NPZ decompression.

        Args:
            indices: Array of frame indices to preload.
            progress_callback: Optional callback receiving progress 0.0 to 1.0.
        """
        self._frame_buffer.clear()
        total = len(indices)

        for i, idx in enumerate(indices):
            # Load frame data directly (bypassing buffer check)
            state: dict[str, Any] = {}

            for comp in self.components:
                if comp == "contacts_per_vertex":
                    state[comp] = self._get_frame_contacts(idx)
                elif comp == "full_contacts":
                    state[comp] = self._get_frame_full_contacts(idx)
                elif comp == "efc_force":
                    state[comp] = self._get_frame_efc_force(idx)
                elif comp == "efc_pos":
                    state[comp] = self._get_frame_efc_pos(idx)
                elif comp == "time" and self._uniform_time:
                    state[comp] = idx * self._timestep if self._timestep else float(idx)
                else:
                    state[comp] = self._npz[comp][idx].copy()

            if "time" not in state and self._uniform_time and self._timestep:
                state["time"] = idx * self._timestep

            self._frame_buffer[idx] = state

            if progress_callback is not None and total > 0:
                progress_callback((i + 1) / total)

        self._use_frame_buffer = True
        logger.debug(f"Preloaded {len(indices)} frames into buffer")

    def clear_frame_buffer(self) -> None:
        """Clear the preloaded frame buffer to free memory."""
        self._frame_buffer.clear()
        self._reusable_frame.clear()
        self._use_frame_buffer = False

    def iter_frames(
        self,
        start: int = 0,
        end: Optional[int] = None,
        step: int = 1,
    ) -> Iterator[dict[str, Any]]:
        """Iterate over frames in the recording.

        Args:
            start: Starting frame index (inclusive).
            end: Ending frame index (exclusive). None for all frames.
            step: Step size between frames.

        Yields:
            State dictionary for each frame.
        """
        if end is None:
            end = self.num_frames

        for i in range(start, end, step):
            yield self.get_frame(i)

    def get_component(self, name: str) -> np.ndarray:
        """Get full array for a component across all frames.

        Args:
            name: Component name (e.g., "qpos", "flexvert_xpos").

        Returns:
            Array with shape (num_frames, ...).

        Raises:
            KeyError: If component not in recording.
        """
        if name not in self.components and name != "time":
            raise KeyError(
                f"Component '{name}' not found. Available: {self.components}"
            )

        if name == "contacts_per_vertex":
            # Return structured array of all contacts
            return self._get_all_contacts()

        if name == "time" and self._uniform_time:
            # Reconstruct time array from timestep
            if self._timestep:
                return np.arange(self.num_frames) * self._timestep
            return np.arange(self.num_frames, dtype=np.float64)

        return self._npz[name]

    def get_contact_heatmap(
        self,
        n_verts: int,
        flex_id: Optional[int] = None,
        frame_range: Optional[tuple[int, int]] = None,
        aggregation: Literal["sum", "max", "mean"] = "max",
        force_type: ForceType = ForceType.TOTAL,
    ) -> np.ndarray:
        """Generate contact force heatmap across frames.

        Converts sparse per-vertex contacts to dense array and aggregates
        across the specified frame range.

        Args:
            n_verts: Number of vertices in the flexcomp.
            flex_id: Flexcomp ID to filter contacts. None for all.
            frame_range: (start, end) frame indices. None for all frames.
            aggregation: How to aggregate across frames:
                - "sum": Total force at each vertex
                - "max": Maximum force magnitude at each vertex
                - "mean": Average force at each vertex
            force_type: Which force component to use:
                - NORMAL: Normal force only
                - TANGENT: Tangent/friction force only
                - TOTAL: Sum of normal + tangent (default)
                - MAGNITUDE: Force magnitude (always returns 1D)

        Returns:
            Array (n_verts, 3) with aggregated force vectors, or
            (n_verts,) with force magnitudes if aggregation is "max" or
            force_type is MAGNITUDE.
        """
        start = 0 if frame_range is None else frame_range[0]
        end = self.num_frames if frame_range is None else frame_range[1]

        # Determine output dtype from stored contacts
        contacts = self._get_all_contacts()
        if len(contacts) > 0 and contacts.dtype.names:
            float_dtype = contacts.dtype["normal_force"].base
        else:
            float_dtype = np.float32

        # For max aggregation or MAGNITUDE force_type, track magnitudes
        use_magnitude = aggregation == "max" or force_type == ForceType.MAGNITUDE

        if use_magnitude:
            result = np.zeros(n_verts, dtype=float_dtype)
        else:
            result = np.zeros((n_verts, 3), dtype=float_dtype)

        count = end - start

        for frame_idx in range(start, end):
            frame_contacts = self._get_frame_contacts(frame_idx)

            if use_magnitude:
                dense = to_dense_contacts(
                    frame_contacts, n_verts, flex_id, ForceType.MAGNITUDE
                )
                if aggregation == "max":
                    result = np.maximum(result, dense)
                else:
                    result += dense
            else:
                dense = to_dense_contacts(frame_contacts, n_verts, flex_id, force_type)
                result += dense

        # Apply aggregation
        if aggregation == "mean" and count > 0:
            result /= count

        return result

    def _get_frame_contacts(self, frame_idx: int) -> np.ndarray:
        """Get contacts for a specific frame using offset indexing."""
        if self._contacts_cache is None:
            self._contacts_cache = self._npz.get("contacts", np.array([]))
        if self._offsets_cache is None:
            self._offsets_cache = self._npz.get(
                "contact_offsets", np.zeros(self.num_frames + 1, dtype=np.int64)
            )

        start = self._offsets_cache[frame_idx]
        end = self._offsets_cache[frame_idx + 1]

        return self._contacts_cache[start:end]

    def _get_frame_full_contacts(self, frame_idx: int) -> np.ndarray:
        """Get full contacts for a specific frame using offset indexing (lazy)."""
        if self._full_contacts_cache is None:
            self._full_contacts_cache = self._npz.get("full_contacts", np.array([]))
        if self._full_contacts_offsets_cache is None:
            self._full_contacts_offsets_cache = self._npz.get(
                "full_contacts_offsets", np.zeros(self.num_frames + 1, dtype=np.int64)
            )

        start = self._full_contacts_offsets_cache[frame_idx]
        end = self._full_contacts_offsets_cache[frame_idx + 1]

        return self._full_contacts_cache[start:end]

    def _get_frame_efc_force(self, frame_idx: int) -> np.ndarray:
        """Get efc_force for a specific frame using offset indexing (lazy)."""
        if self._efc_force_cache is None:
            self._efc_force_cache = self._npz.get("efc_force", np.array([]))
        if self._efc_force_offsets_cache is None:
            self._efc_force_offsets_cache = self._npz.get(
                "efc_force_offsets", np.zeros(self.num_frames + 1, dtype=np.int64)
            )

        start = self._efc_force_offsets_cache[frame_idx]
        end = self._efc_force_offsets_cache[frame_idx + 1]

        return self._efc_force_cache[start:end]

    def _get_frame_efc_pos(self, frame_idx: int) -> np.ndarray:
        """Get efc_pos for a specific frame using offset indexing (lazy)."""
        if self._efc_pos_cache is None:
            self._efc_pos_cache = self._npz.get("efc_pos", np.array([]))
        if self._efc_pos_offsets_cache is None:
            self._efc_pos_offsets_cache = self._npz.get(
                "efc_pos_offsets", np.zeros(self.num_frames + 1, dtype=np.int64)
            )

        start = self._efc_pos_offsets_cache[frame_idx]
        end = self._efc_pos_offsets_cache[frame_idx + 1]

        return self._efc_pos_cache[start:end]

    def _get_all_contacts(self) -> np.ndarray:
        """Get all contacts across all frames."""
        if self._contacts_cache is None:
            self._contacts_cache = self._npz.get("contacts", np.array([]))
        return self._contacts_cache

    def get_time_array(self) -> np.ndarray:
        """Get array of simulation times for all frames.

        If uniform_time was used during recording, reconstructs
        the time array from timestep metadata.

        Returns:
            Array (num_frames,) of simulation times.
        """
        if self._uniform_time and self._timestep:
            return np.arange(self.num_frames, dtype=np.float64) * self._timestep
        if "time" in self._npz.files:
            return self._npz["time"]
        return np.arange(self.num_frames, dtype=np.float64)

    def __len__(self) -> int:
        """Return number of frames."""
        return self.num_frames

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"StateReader(path={self.path}, "
            f"num_frames={self.num_frames}, "
            f"components={self.components})"
        )


class AsyncStateLoader:
    """Asynchronous NPZ loader with background decompression and caching.

    Decompresses NPZ files in a background thread while providing progress
    feedback. Writes decompressed arrays to ~/.cache/exoforge for fast
    subsequent loads via memory-mapping.

    Features:
        - Background thread decompression
        - tqdm progress bar by default (graceful fallback if unavailable)
        - File-system caching with 2-day automatic cleanup
        - Memory-mapped access for cached files
        - Fallback to in-memory loading on cache errors

    Usage:
        loader = AsyncStateLoader.load_async(path)
        loader.wait()  # Shows progress bar
        reader = loader.get_reader()

        # Or with custom progress callback:
        loader = AsyncStateLoader.load_async(path, progress_callback=my_callback)
    """

    def __init__(
        self,
        path: Path,
        progress_callback: Optional[Callable[[float], None]] = None,
        use_tqdm: bool = True,
    ):
        """Initialize the async loader.

        Use AsyncStateLoader.load_async() instead of calling this directly.

        Args:
            path: Path to the NPZ file.
            progress_callback: Optional callback receiving progress 0.0 to 1.0.
            use_tqdm: Whether to use tqdm for default progress display.
        """
        self.path = Path(path).resolve()
        self._progress_callback = progress_callback
        self._use_tqdm = use_tqdm and HAS_TQDM and progress_callback is None

        self._reader: Optional[StateReader] = None
        self._error: Optional[Exception] = None
        self._ready_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cache_used = False

    @classmethod
    def load_async(
        cls,
        path: Union[str, Path],
        progress_callback: Optional[Callable[[float], None]] = None,
        use_tqdm: bool = True,
    ) -> "AsyncStateLoader":
        """Start asynchronous loading of an NPZ file.

        Args:
            path: Path to the NPZ file.
            progress_callback: Optional callback receiving progress 0.0 to 1.0.
                If None and use_tqdm is True, displays a tqdm progress bar.
            use_tqdm: Whether to use tqdm when no callback is provided.

        Returns:
            AsyncStateLoader instance. Call wait() to get the reader.
        """
        loader = cls(Path(path), progress_callback, use_tqdm)
        loader._start()
        return loader

    def _start(self) -> None:
        """Start the background loading thread."""
        self._thread = threading.Thread(
            target=self._decompress_thread,
            name="AsyncStateLoader",
            daemon=True,
        )
        self._thread.start()

    def _decompress_thread(self) -> None:
        """Background thread that decompresses NPZ to cache."""
        try:
            from exoforge_evaluation.core.cache_utils import CacheManager

            cache = CacheManager(cleanup_on_init=True)
            cache_dir = cache.get_cache_subdir(self.path)

            # Check if already cached
            marker_file = cache_dir / ".complete"
            if marker_file.exists():
                logger.debug(f"Using cached decompression: {cache_dir}")
                self._cache_used = True
                self._reader = self._load_from_cache(cache_dir)
                self._ready_event.set()
                return

            # Need to decompress - open NPZ file
            npz = np.load(self.path, allow_pickle=True)
            arrays = list(npz.files)
            total = len(arrays)

            logger.debug(f"Decompressing {total} arrays to cache: {cache_dir}")

            # Setup progress tracking
            pbar = None
            if self._use_tqdm:
                pbar = tqdm(
                    total=total,
                    desc="Loading recording",
                    unit="array",
                    leave=False,
                )

            try:
                # Create cache directory
                cache_dir.mkdir(parents=True, exist_ok=True)

                for i, name in enumerate(arrays):
                    # Load and save array
                    arr = npz[name]
                    cache_path = cache_dir / f"{name}.npy"

                    if not cache.atomic_write(cache_path, arr):
                        # Cache write failed - fall back to in-memory
                        logger.warning(
                            f"Cache write failed for {name}, falling back to in-memory"
                        )
                        self._reader = StateReader.load(self.path)
                        self._ready_event.set()
                        return

                    # Update progress
                    progress = (i + 1) / total
                    if self._progress_callback is not None:
                        self._progress_callback(progress)
                    if pbar is not None:
                        pbar.update(1)

                # Write completion marker
                marker_file.touch()

            finally:
                if pbar is not None:
                    pbar.close()
                npz.close()

            # Load from cache
            self._cache_used = True
            self._reader = self._load_from_cache(cache_dir)

        except Exception as e:
            logger.warning(f"Async loading failed, falling back to sync: {e}")
            self._error = e
            # Fallback to synchronous loading
            try:
                self._reader = StateReader.load(self.path)
            except Exception as fallback_error:
                self._error = fallback_error

        finally:
            self._ready_event.set()

    def _load_from_cache(self, cache_dir: Path) -> StateReader:
        """Load StateReader from cached .npy files using memory mapping.

        Args:
            cache_dir: Directory containing cached .npy files.

        Returns:
            StateReader with memory-mapped data access for fast frame loading.
        """
        # Load all cached .npy files into a memory-mapped dict
        mmap_arrays: dict[str, np.ndarray] = {}
        
        for npy_file in cache_dir.glob("*.npy"):
            name = npy_file.stem
            # Use memory mapping for zero-copy access
            mmap_arrays[name] = np.load(npy_file, mmap_mode="r")
        
        logger.debug(f"Loaded {len(mmap_arrays)} arrays via memory-mapping from cache")
        
        # Create a StateReader with the mmap'd arrays
        return StateReader._from_cached_arrays(self.path, mmap_arrays)

    @property
    def is_ready(self) -> bool:
        """Check if loading is complete."""
        return self._ready_event.is_set()

    def wait(self, timeout: Optional[float] = None) -> "AsyncStateLoader":
        """Wait for loading to complete.

        Args:
            timeout: Maximum seconds to wait. None for infinite.

        Returns:
            Self for method chaining.

        Raises:
            TimeoutError: If timeout is reached before loading completes.
        """
        if not self._ready_event.wait(timeout):
            raise TimeoutError("Async loading did not complete in time")
        return self

    def get_reader(self) -> StateReader:
        """Get the loaded StateReader.

        Must call wait() first or check is_ready.

        Returns:
            The loaded StateReader instance.

        Raises:
            RuntimeError: If loading is not complete or failed.
        """
        if not self._ready_event.is_set():
            raise RuntimeError("Loading not complete. Call wait() first.")
        if self._reader is None:
            if self._error is not None:
                raise RuntimeError(f"Loading failed: {self._error}") from self._error
            raise RuntimeError("Loading failed with unknown error")
        return self._reader

    @property
    def cache_used(self) -> bool:
        """Whether the cache was used for this load."""
        return self._cache_used

