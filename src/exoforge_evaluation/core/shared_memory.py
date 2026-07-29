#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Shared Memory Utilities for Parallel Metric Evaluation.

Provides zero-copy data sharing between worker processes for efficient
parallel computation of evaluation metrics.

Architecture:
    SharedRecordingData: Wraps RecordingReader arrays in shared memory
    SharedArrayHandle: Lightweight handle for passing to worker processes

The shared memory approach avoids serialization overhead when distributing
work to multiple processes. Each worker accesses the same memory region,
making it efficient for large recordings with many frames.

Usage:
    # Main process: create shared data
    shared_data = SharedRecordingData.from_reader(reader)

    # In worker process: reconstruct arrays
    arrays = shared_data.reconstruct()
    qpos = arrays["qpos"]

    # Cleanup when done
    shared_data.cleanup()

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from exoforge_evaluation.core.evaluation_runner import RecordingReader

logger = logging.getLogger(__name__)


@dataclass
class SharedArrayHandle:
    """Handle for a shared memory array.

    Lightweight dataclass that can be pickled and sent to worker processes.
    Contains all information needed to reconstruct the numpy array.

    Attributes:
        name: Shared memory block name.
        shape: Array shape.
        dtype: Numpy dtype string (e.g., 'float64').
    """

    name: str
    shape: tuple[int, ...]
    dtype: str

    def reconstruct(self, shm: Optional[shared_memory.SharedMemory] = None) -> NDArray:
        """Reconstruct numpy array from shared memory.

        Args:
            shm: Optional existing SharedMemory object. If None, creates new.

        Returns:
            Numpy array view into shared memory (no copy).
        """
        if shm is None:
            shm = shared_memory.SharedMemory(name=self.name)
        return np.ndarray(self.shape, dtype=self.dtype, buffer=shm.buf)


@dataclass
class SharedRecordingData:
    """Shared memory wrapper for recording data arrays.

    Enables zero-copy data sharing across worker processes for parallel
    metric evaluation. Each array is stored in a separate shared memory
    block identified by name.

    Attributes:
        handles: Dict mapping array names to SharedArrayHandle.
        metadata: Recording metadata (JSON-serializable).
        timestep: Simulation timestep.
        num_frames: Number of frames in recording.
        _shm_blocks: Internal list of SharedMemory objects (for cleanup).
    """

    handles: dict[str, SharedArrayHandle]
    metadata: dict[str, Any]
    timestep: float
    num_frames: int
    _shm_blocks: list[shared_memory.SharedMemory] = field(
        default_factory=list, repr=False
    )

    @classmethod
    def from_reader(
        cls,
        reader: RecordingReader,
        prefix: str = "exoforge_eval_",
    ) -> SharedRecordingData:
        """Create shared recording data from RecordingReader.

        Copies all recording arrays into shared memory blocks. The arrays
        become accessible to worker processes via their shared memory names.

        Args:
            reader: RecordingReader with loaded recording data.
            prefix: Prefix for shared memory block names (for uniqueness).

        Returns:
            SharedRecordingData with handles to all arrays.
        """
        handles: dict[str, SharedArrayHandle] = {}
        shm_blocks: list[shared_memory.SharedMemory] = []

        # Arrays to share (must match RecordingReader.get_frame() keys)
        array_keys = [
            "qpos",
            "qvel",
            "qacc",
            "ctrl",
            "act",
            "site_xpos",
            "flexvert_xpos",
            "actuator_force",
            "actuator_velocity",
            "qfrc_actuator",
            "qfrc_bias",
            "xfrc_applied",
            "sensordata",
            "ncon",
            "nefc",
            "time",
            # Tracking data
            "tracking_targets",
            "tracking_actuals",
            "tracking_errors",
            "tracking_controls",
            "target_site_positions",
        ]

        # Access reader's internal data dict
        if reader._data is None:
            raise ValueError("RecordingReader has no loaded data")

        for key in array_keys:
            if key not in reader._data:
                continue

            arr = reader._data[key]
            if arr is None or not isinstance(arr, np.ndarray):
                continue

            # Create shared memory block
            shm_name = f"{prefix}{key}"
            try:
                # Try to create new, or unlink existing and recreate
                try:
                    shm = shared_memory.SharedMemory(
                        name=shm_name, create=True, size=arr.nbytes
                    )
                except FileExistsError:
                    # Unlink existing and recreate
                    old_shm = shared_memory.SharedMemory(name=shm_name)
                    old_shm.close()
                    old_shm.unlink()
                    shm = shared_memory.SharedMemory(
                        name=shm_name, create=True, size=arr.nbytes
                    )

                # Copy data into shared memory
                shared_arr = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
                shared_arr[:] = arr

                handles[key] = SharedArrayHandle(
                    name=shm_name,
                    shape=arr.shape,
                    dtype=str(arr.dtype),
                )
                shm_blocks.append(shm)

                logger.debug(f"Shared array '{key}': {arr.shape} ({arr.nbytes} bytes)")

            except Exception as e:
                logger.warning(f"Failed to create shared memory for '{key}': {e}")

        # Also share times array
        times = reader.get_times()
        times_name = f"{prefix}times"
        try:
            try:
                times_shm = shared_memory.SharedMemory(
                    name=times_name, create=True, size=times.nbytes
                )
            except FileExistsError:
                old_shm = shared_memory.SharedMemory(name=times_name)
                old_shm.close()
                old_shm.unlink()
                times_shm = shared_memory.SharedMemory(
                    name=times_name, create=True, size=times.nbytes
                )

            shared_times = np.ndarray(
                times.shape, dtype=times.dtype, buffer=times_shm.buf
            )
            shared_times[:] = times

            handles["times"] = SharedArrayHandle(
                name=times_name,
                shape=times.shape,
                dtype=str(times.dtype),
            )
            shm_blocks.append(times_shm)

        except Exception as e:
            logger.warning(f"Failed to create shared memory for times: {e}")

        logger.info(f"Created {len(handles)} shared memory arrays")

        return cls(
            handles=handles,
            metadata=reader.metadata,
            timestep=reader.timestep,
            num_frames=reader.num_frames,
            _shm_blocks=shm_blocks,
        )

    def reconstruct_arrays(self) -> dict[str, NDArray]:
        """Reconstruct all arrays from shared memory.

        Call this in worker processes to get numpy array views.

        Returns:
            Dict mapping array names to numpy arrays (views, no copy).

        Note:
            The returned arrays are views into shared memory. The caller should
            not store these arrays beyond immediate use, as the underlying
            shared memory may be cleaned up.
        """
        arrays: dict[str, NDArray] = {}
        self._temp_shm_handles: list[shared_memory.SharedMemory] = []
        for key, handle in self.handles.items():
            try:
                shm = shared_memory.SharedMemory(name=handle.name)
                self._temp_shm_handles.append(shm)
                arrays[key] = np.ndarray(
                    handle.shape, dtype=handle.dtype, buffer=shm.buf
                )
            except Exception as e:
                logger.warning(f"Failed to reconstruct array '{key}': {e}")
        return arrays

    def close_temp_handles(self) -> None:
        """Close temporary shared memory handles opened by reconstruct_arrays.

        Call this after you're done using arrays from reconstruct_arrays().
        """
        if hasattr(self, "_temp_shm_handles"):
            for shm in self._temp_shm_handles:
                try:
                    shm.close()
                except Exception:
                    pass
            self._temp_shm_handles = []

    def get_frame_data(self, idx: int) -> dict[str, Any]:
        """Get state dict for a single frame.

        Similar to RecordingReader.get_frame() but from shared memory.
        Returns copies of the data so they remain valid after cleanup.

        Args:
            idx: Frame index (0-based).

        Returns:
            Dict with state components for the frame (copies, not views).
        """
        arrays = self.reconstruct_arrays()
        frame: dict[str, Any] = {}

        # Fixed-shape components: index first axis (copy to detach from shared memory)
        for key in [
            "qpos",
            "qvel",
            "qacc",
            "ctrl",
            "act",
            "site_xpos",
            "flexvert_xpos",
            "actuator_force",
            "actuator_velocity",
            "qfrc_actuator",
            "qfrc_bias",
            "xfrc_applied",
            "sensordata",
            "ncon",
            "nefc",
        ]:
            if key in arrays:
                frame[key] = np.copy(arrays[key][idx])

        # Time
        if "times" in arrays:
            frame["time"] = float(arrays["times"][idx])

        # Close temporary handles
        self.close_temp_handles()

        return frame

    def cleanup(self) -> None:
        """Release all shared memory blocks.

        Must be called when done to avoid memory leaks.
        Should be called from the main process that created the shared memory.
        """
        # Close any temporary handles first
        self.close_temp_handles()

        for shm in self._shm_blocks:
            try:
                shm.close()
                shm.unlink()
            except Exception as e:
                logger.debug(f"Error cleaning up shared memory: {e}")

        self._shm_blocks.clear()
        self.handles.clear()
        logger.debug("Cleaned up shared memory")

    def __enter__(self) -> SharedRecordingData:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - cleanup shared memory."""
        self.cleanup()


@dataclass
class ParallelEvaluationConfig:
    """Configuration for parallel metric evaluation.

    Attributes:
        enabled: Whether to use parallel evaluation.
        max_workers: Maximum number of worker processes (None = CPU count).
        chunk_size: Number of frames per work unit (None = auto).
        shared_memory_prefix: Prefix for shared memory block names.
    """

    enabled: bool = True
    max_workers: Optional[int] = None
    chunk_size: Optional[int] = None
    shared_memory_prefix: str = "exoforge_eval_"

    def get_chunk_size(self, num_frames: int, num_workers: int) -> int:
        """Calculate optimal chunk size for given workload.

        Args:
            num_frames: Total number of frames to process.
            num_workers: Number of worker processes.

        Returns:
            Frames per chunk, balanced for parallelism vs overhead.
        """
        if self.chunk_size is not None:
            return self.chunk_size

        # Target ~10-20 chunks per worker for good load balancing
        # but at least 10 frames per chunk to amortize overhead
        ideal = max(10, num_frames // (num_workers * 15))
        return min(ideal, 1000)  # Cap at 1000 frames per chunk
