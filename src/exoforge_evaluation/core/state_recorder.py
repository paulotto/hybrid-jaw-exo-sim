#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
State Recorder - Stream MuJoCo States to Disk
==============================================

Records simulation states to NPZ files with streaming writes for memory
efficiency on long trajectories. Uses buffer + temp file approach to
avoid keeping all frames in memory.

Architecture:
    - Buffer: Accumulates N frames in memory (default 100)
    - Temp files: When buffer full, flush to numbered .npy temp files
    - Checkpoint: After each flush, write checkpoint.json for recovery
    - Finalize: Merge all temp files into single .npz, clean up

Recovery:
    If recording is interrupted, checkpoints allow recovery:
    - checkpoint.json contains progress state and configuration
    - pending_buffer.npz contains unflushed data (written on graceful interrupt)
    - Use recover_from_checkpoint() to reconstruct partial recording

Storage Format (NPZ) - FORMAT_VERSION 1:
    format_version: Storage format version (int)
    metadata: JSON-serialized metadata dict
    time: (n_frames,) simulation times (optional if uniform timestep)
    qpos: (n_frames, nq) joint positions
    qvel: (n_frames, nv) joint velocities
    qacc: (n_frames, nv) joint accelerations
    ctrl: (n_frames, nu) control inputs
    act: (n_frames, na) actuator activations
    site_xpos: (n_frames, nsite, 3) site positions
    flexvert_xpos: (n_frames, nflexvert, 3) vertex positions
    contacts: Structured array with all contacts across all frames
    contact_offsets: (n_frames + 1,) offsets into contacts array per frame

    Extended (FULL_REPLAY_COMPONENTS):
    actuator_force: (n_frames, nu) actuator forces after gain/bias
    actuator_velocity: (n_frames, nu) actuator velocities
    qfrc_actuator: (n_frames, nv) joint-space actuator forces
    qfrc_bias: (n_frames, nv) Coriolis + gravity forces
    xfrc_applied: (n_frames, nbody, 6) external forces on bodies
    sensordata: (n_frames, nsensordata) sensor readings

    Variable-Length Components (stored with frame boundary offsets):
    ncon: (n_frames,) number of contacts per frame
    nefc: (n_frames,) number of constraint rows per frame
    efc_force: Flat array of all constraint forces, use nefc for frame boundaries
    efc_force_offsets: (n_frames + 1,) offsets into efc_force per frame
    efc_pos: Flat array of all constraint position errors
    efc_pos_offsets: (n_frames + 1,) offsets into efc_pos per frame
    full_contacts: Structured array with all full contact data
    full_contacts_offsets: (n_frames + 1,) offsets into full_contacts per frame

Contact Storage (Structured Array):
    Each contact is stored as a structured record:
    - flex_id: int16 (flex body ID)
    - vert_idx: int32 (vertex index within flex)
    - position: float32[3] (contact position in world frame)
    - normal_force: float32[3] (normal force vector in world frame)
    - tangent_force: float32[3] (tangent/friction force vector)

    Offset-based indexing: contacts_offsets[i:i+1] gives slice for frame i
    This avoids pickle overhead (~42 bytes/contact vs ~200 bytes with pickle)

Usage:
    from exoforge_evaluation.core.state_extractor import (
        extract_state,
        FULL_REPLAY_COMPONENTS,
    )

    # Default components (includes ctrl and qacc)
    recorder = StateRecorder(Path("states.npz"), metadata={"model": "jaw"})
    for frame in trajectory:
        state = extract_state(model, data)
        recorder.append(state)
    recorder.finalize()  # Must call to write final NPZ

    # Full replay (all components)
    with StateRecorder(Path("full_states.npz")) as recorder:
        for frame in trajectory:
            recorder.append(extract_state(model, data, FULL_REPLAY_COMPONENTS))

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

from exoforge_evaluation.core.state_extractor import (
    DEFAULT_PRECISION,
    FORMAT_VERSION,
    ForceType,
    Precision,
    _get_contact_dtype,
    _get_full_contact_dtype,
)

# Checkpoint format version for recovery compatibility
CHECKPOINT_VERSION = 1

logger = logging.getLogger(__name__)


def to_dense_contacts(
    frame_contacts: np.ndarray,
    n_verts: int,
    flex_id: Optional[int] = None,
    force_type: ForceType = ForceType.TOTAL,
) -> np.ndarray:
    """Convert sparse contact array to dense per-vertex array.

    Args:
        frame_contacts: Structured array with contact data (from state_extractor).
            Fields: flex_id, vert_idx, position, normal_force, tangent_force.
        n_verts: Total number of vertices to create array for.
        flex_id: If provided, only include contacts for this flex.
                 If None, include all contacts (may have overlapping indices).
        force_type: Which force component to extract:
            - NORMAL: Normal force vectors only
            - TANGENT: Tangent/friction force vectors only
            - TOTAL: Sum of normal + tangent (default)
            - MAGNITUDE: Force magnitude (returns 1D array)

    Returns:
        Dense array (n_verts, 3) with force vectors at each vertex, or
        (n_verts,) if force_type is MAGNITUDE.
        Vertices without contacts have zero force.
    """
    # Determine output dtype from input if structured array
    if len(frame_contacts) > 0 and frame_contacts.dtype.names:
        float_dtype = frame_contacts.dtype["normal_force"].base
    else:
        float_dtype = np.float32

    if force_type == ForceType.MAGNITUDE:
        forces = np.zeros(n_verts, dtype=float_dtype)
    else:
        forces = np.zeros((n_verts, 3), dtype=float_dtype)

    # Handle empty or non-structured arrays
    if len(frame_contacts) == 0:
        return forces

    for contact in frame_contacts:
        fid = contact["flex_id"]
        vert_idx = contact["vert_idx"]

        if flex_id is not None and fid != flex_id:
            continue
        if not 0 <= vert_idx < n_verts:
            continue

        if force_type == ForceType.NORMAL:
            force_vec = contact["normal_force"]
        elif force_type == ForceType.TANGENT:
            force_vec = contact["tangent_force"]
        elif force_type == ForceType.TOTAL:
            force_vec = contact["normal_force"] + contact["tangent_force"]
        else:  # MAGNITUDE
            total = contact["normal_force"] + contact["tangent_force"]
            forces[vert_idx] += np.linalg.norm(total)
            continue

        forces[vert_idx] += force_vec

    return forces


class StateRecorder:
    """Records simulation states with streaming writes.

    Buffers frames in memory and periodically flushes to temp files.
    Call finalize() to merge into final NPZ file.

    Attributes:
        path: Output NPZ file path.
        metadata: Optional metadata dict stored in NPZ.
        buffer_size: Number of frames to buffer before flushing.
        precision: Default float precision for storage.
        uniform_time: If True and timestep provided, don't store time array.
    """

    def __init__(
        self,
        path: Path,
        metadata: Optional[dict[str, Any]] = None,
        buffer_size: int = 100,
        precision: Precision = DEFAULT_PRECISION,
        uniform_time: bool = True,
        timestep: Optional[float] = None,
    ):
        """Initialize state recorder.

        Args:
            path: Output path for NPZ file.
            metadata: Optional metadata to store (model info, config, etc.).
            buffer_size: Frames to buffer before flushing to temp file.
            precision: Default float precision ("float32" or "float64").
            uniform_time: If True, store timestep in metadata instead of time array.
                         Time can be reconstructed as frame_idx * timestep.
            timestep: Simulation timestep (required if uniform_time=True).
        """
        self.path = Path(path)
        self.metadata = metadata or {}
        self.buffer_size = buffer_size
        self.precision = precision
        self.uniform_time = uniform_time
        self.timestep = timestep

        # Store precision in metadata for reader
        self.metadata["precision"] = precision
        if uniform_time and timestep is not None:
            self.metadata["timestep"] = timestep
            self.metadata["uniform_time"] = True

        # Create temp directory for streaming
        self._temp_dir = Path(tempfile.mkdtemp(prefix="state_recorder_"))
        self._chunk_idx = 0
        self._total_frames = 0

        # Buffers for each component (filled until buffer_size, then flushed)
        self._buffers: dict[str, list[Any]] = {}
        self._buffer_count = 0

        # Contact offsets (number of contacts per frame)
        self._contact_counts: list[int] = []

        # Variable-length component counts for frame boundary reconstruction
        self._efc_force_counts: list[int] = []
        self._efc_pos_counts: list[int] = []
        self._full_contacts_counts: list[int] = []

        # Track which components we're recording (set on first append)
        self._components: Optional[list[str]] = None

        self._finalized = False
        self._contact_dtype = _get_contact_dtype(precision)
        self._full_contact_dtype = _get_full_contact_dtype(precision)

    def __enter__(self) -> "StateRecorder":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - finalize if not already done."""
        if not self._finalized:
            if exc_type is None:
                self.finalize()
            else:
                # Exception occurred, clean up temp files
                self._cleanup_temp()

    def append(self, state: dict[str, Any]) -> None:
        """Append a state frame to the recording.

        Args:
            state: State dict from extract_state().

        Raises:
            RuntimeError: If recorder already finalized.
            ValueError: If state components don't match previous frames.
        """
        if self._finalized:
            raise RuntimeError("Recorder already finalized")

        # Initialize components on first frame
        if self._components is None:
            self._components = list(state.keys())
            for comp in self._components:
                self._buffers[comp] = []

        # Validate components match
        if set(state.keys()) != set(self._components):
            raise ValueError(
                f"State components {set(state.keys())} don't match "
                f"expected {set(self._components)}"
            )

        # Add to buffers
        for comp in self._components:
            value = state[comp]

            # Track contact counts for offset computation
            if comp == "contacts_per_vertex":
                self._contact_counts.append(len(value))

            # Track variable-length component counts for frame boundaries
            if comp == "efc_force":
                self._efc_force_counts.append(len(value))
            if comp == "efc_pos":
                self._efc_pos_counts.append(len(value))
            if comp == "full_contacts":
                self._full_contacts_counts.append(len(value))

            # Skip time if uniform
            if comp == "time" and self.uniform_time:
                continue

            # Skip scalar counts (ncon, nefc) - stored separately
            if comp in ("ncon", "nefc"):
                self._buffers[comp].append(value)
                continue

            self._buffers[comp].append(value)

        self._buffer_count += 1
        self._total_frames += 1

        # Flush if buffer full
        if self._buffer_count >= self.buffer_size:
            self._flush_buffer()

    def _flush_buffer(self) -> None:
        """Flush current buffer to temp files."""
        if self._buffer_count == 0:
            return

        for comp in self._components:
            # Skip time if uniform
            if comp == "time" and self.uniform_time:
                continue

            if comp not in self._buffers or not self._buffers[comp]:
                continue

            chunk_path = self._temp_dir / f"{comp}_{self._chunk_idx:06d}.npy"

            if comp == "contacts_per_vertex":
                # Concatenate structured contact arrays for this chunk
                contact_arrays = self._buffers[comp]
                if any(len(arr) > 0 for arr in contact_arrays):
                    concatenated = np.concatenate(
                        [arr for arr in contact_arrays if len(arr) > 0]
                    )
                else:
                    concatenated = np.array([], dtype=self._contact_dtype)
                np.save(chunk_path, concatenated)
            elif comp == "full_contacts":
                # Concatenate structured full contact arrays for this chunk
                contact_arrays = self._buffers[comp]
                if any(len(arr) > 0 for arr in contact_arrays):
                    concatenated = np.concatenate(
                        [arr for arr in contact_arrays if len(arr) > 0]
                    )
                else:
                    concatenated = np.array([], dtype=self._full_contact_dtype)
                np.save(chunk_path, concatenated)
            elif comp in ("efc_force", "efc_pos"):
                # Concatenate variable-length float arrays
                arrays = self._buffers[comp]
                if any(len(arr) > 0 for arr in arrays):
                    concatenated = np.concatenate(
                        [arr for arr in arrays if len(arr) > 0]
                    )
                else:
                    concatenated = np.array([], dtype=np.float32)
                np.save(chunk_path, concatenated)
            elif comp in ("ncon", "nefc"):
                # Stack scalar values into 1D array
                stacked = np.array(self._buffers[comp], dtype=np.int32)
                np.save(chunk_path, stacked)
            else:
                # Stack arrays and save as npy
                stacked = np.stack(self._buffers[comp], axis=0)
                np.save(chunk_path, stacked)

            # Clear buffer
            self._buffers[comp] = []

        self._chunk_idx += 1
        self._buffer_count = 0

        # Save checkpoint after each flush for recovery
        self._save_checkpoint()

    def _save_checkpoint(self) -> None:
        """Save checkpoint file for crash recovery.

        Writes checkpoint.json with current progress state. Called after
        each buffer flush. On interruption, this allows recovery of all
        data up to the last flush.
        """
        checkpoint = {
            "version": CHECKPOINT_VERSION,
            "output_path": str(self.path),
            "total_frames": self._total_frames,
            "chunk_idx": self._chunk_idx,
            "buffer_count": self._buffer_count,
            "components": self._components,
            "precision": self.precision,
            "uniform_time": self.uniform_time,
            "timestep": self.timestep,
            "buffer_size": self.buffer_size,
            "metadata": self.metadata,
            "offset_counts": {
                "contact": self._contact_counts,
                "efc_force": self._efc_force_counts,
                "efc_pos": self._efc_pos_counts,
                "full_contacts": self._full_contacts_counts,
            },
        }
        checkpoint_path = self._temp_dir / "checkpoint.json"
        with open(checkpoint_path, "w") as f:
            json.dump(checkpoint, f)

    def _save_pending_buffer(self) -> None:
        """Save unflushed buffer data for recovery.

        Called on graceful interruption to persist any buffered frames
        that haven't been flushed yet. Saves to pending_buffer.npz.
        """
        if self._buffer_count == 0:
            return

        pending_data: dict[str, Any] = {}
        for comp in self._components or []:
            if comp == "time" and self.uniform_time:
                continue
            if comp not in self._buffers or not self._buffers[comp]:
                continue

            if comp == "contacts_per_vertex":
                contact_arrays = self._buffers[comp]
                if any(len(arr) > 0 for arr in contact_arrays):
                    pending_data[comp] = np.concatenate(
                        [arr for arr in contact_arrays if len(arr) > 0]
                    )
                else:
                    pending_data[comp] = np.array([], dtype=self._contact_dtype)
            elif comp == "full_contacts":
                contact_arrays = self._buffers[comp]
                if any(len(arr) > 0 for arr in contact_arrays):
                    pending_data[comp] = np.concatenate(
                        [arr for arr in contact_arrays if len(arr) > 0]
                    )
                else:
                    pending_data[comp] = np.array([], dtype=self._full_contact_dtype)
            elif comp in ("efc_force", "efc_pos"):
                arrays = self._buffers[comp]
                if any(len(arr) > 0 for arr in arrays):
                    pending_data[comp] = np.concatenate(
                        [arr for arr in arrays if len(arr) > 0]
                    )
                else:
                    pending_data[comp] = np.array([], dtype=np.float32)
            elif comp in ("ncon", "nefc"):
                pending_data[comp] = np.array(self._buffers[comp], dtype=np.int32)
            else:
                pending_data[comp] = np.stack(self._buffers[comp], axis=0)

        pending_path = self._temp_dir / "pending_buffer.npz"
        np.savez(pending_path, **pending_data)
        logger.debug(f"Saved {self._buffer_count} pending frames to {pending_path}")

    @property
    def temp_dir(self) -> Path:
        """Path to temporary directory containing chunks and checkpoints."""
        return self._temp_dir

    @classmethod
    def recover_from_checkpoint(
        cls,
        checkpoint_path: Path,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Recover partial recording from checkpoint.

        Reconstructs NPZ file from temp chunks and pending buffer.

        Args:
            checkpoint_path: Path to checkpoint.json file.
            output_path: Override output path (default: from checkpoint).

        Returns:
            Path to recovered NPZ file.

        Raises:
            FileNotFoundError: If checkpoint or temp dir not found.
            ValueError: If checkpoint format is incompatible.
        """
        checkpoint_path = Path(checkpoint_path)
        temp_dir = checkpoint_path.parent

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        with open(checkpoint_path) as f:
            checkpoint = json.load(f)

        # Validate version
        version = checkpoint.get("version", 0)
        if version != CHECKPOINT_VERSION:
            raise ValueError(
                f"Incompatible checkpoint version {version}, expected {CHECKPOINT_VERSION}"
            )

        # Get configuration from checkpoint
        final_path = Path(output_path or checkpoint["output_path"])
        components = checkpoint["components"]
        precision = checkpoint["precision"]
        metadata = checkpoint["metadata"]
        offset_counts = checkpoint["offset_counts"]

        # Get frame counts from checkpoint
        # total_frames includes all recorded frames (flushed + buffered at checkpoint time)
        # buffer_count is how many frames were in the buffer when checkpoint was saved
        total_frames_at_checkpoint = checkpoint["total_frames"]
        buffer_count_at_checkpoint = checkpoint.get("buffer_count", 0)

        # Flushed frames = total - buffer (frames written to chunk files)
        flushed_frames = total_frames_at_checkpoint - buffer_count_at_checkpoint

        # Load pending buffer if exists
        pending_path = temp_dir / "pending_buffer.npz"
        pending_data: dict[str, Any] = {}
        pending_frames = 0
        if pending_path.exists():
            pending_npz = np.load(pending_path, allow_pickle=True)
            pending_data = dict(pending_npz)
            # Count frames from first regular array
            for comp in components:
                if comp in pending_data and comp not in (
                    "contacts_per_vertex",
                    "full_contacts",
                    "efc_force",
                    "efc_pos",
                ):
                    pending_frames = pending_data[comp].shape[0]
                    break

        # Total frames to recover = flushed (in chunks) + pending (in buffer file)
        total_frames = flushed_frames + pending_frames

        # Merge chunks with pending data
        contact_dtype = _get_contact_dtype(precision)
        full_contact_dtype = _get_full_contact_dtype(precision)
        merged: dict[str, Any] = {}

        for comp in components:
            if comp == "time" and checkpoint.get("uniform_time", True):
                continue

            # Load flushed chunks
            chunks = sorted(temp_dir.glob(f"{comp}_*.npy"))
            chunk_arrays = [np.load(chunk_path) for chunk_path in chunks]

            # Add pending data if exists
            if comp in pending_data:
                chunk_arrays.append(pending_data[comp])

            if not chunk_arrays:
                continue

            # Concatenate based on component type
            if comp in ("contacts_per_vertex", "full_contacts"):
                non_empty = [arr for arr in chunk_arrays if len(arr) > 0]
                if non_empty:
                    merged[comp] = np.concatenate(non_empty)
                else:
                    dtype = (
                        contact_dtype
                        if comp == "contacts_per_vertex"
                        else full_contact_dtype
                    )
                    merged[comp] = np.array([], dtype=dtype)
            elif comp in ("efc_force", "efc_pos"):
                non_empty = [arr for arr in chunk_arrays if len(arr) > 0]
                if non_empty:
                    merged[comp] = np.concatenate(non_empty)
                else:
                    merged[comp] = np.array([], dtype=np.float32)
            else:
                merged[comp] = np.concatenate(chunk_arrays, axis=0)

        # Build NPZ data
        npz_data: dict[str, Any] = {}
        npz_data["format_version"] = np.array(FORMAT_VERSION, dtype=np.int32)

        # Mark as partial recovery in metadata
        metadata["partial_recovery"] = True
        metadata["recovered_frames"] = total_frames
        npz_data["metadata"] = np.array(json.dumps(metadata))

        # Store components with offset computation
        # total_frames now correctly accounts for flushed + pending frames
        for comp, data in merged.items():
            if comp == "contacts_per_vertex":
                npz_data["contacts"] = data
                offsets = np.zeros(total_frames + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(offset_counts["contact"][:total_frames])
                npz_data["contact_offsets"] = offsets
            elif comp == "full_contacts":
                npz_data["full_contacts"] = data
                offsets = np.zeros(total_frames + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(offset_counts["full_contacts"][:total_frames])
                npz_data["full_contacts_offsets"] = offsets
            elif comp == "efc_force":
                npz_data["efc_force"] = data
                offsets = np.zeros(total_frames + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(offset_counts["efc_force"][:total_frames])
                npz_data["efc_force_offsets"] = offsets
            elif comp == "efc_pos":
                npz_data["efc_pos"] = data
                offsets = np.zeros(total_frames + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(offset_counts["efc_pos"][:total_frames])
                npz_data["efc_pos_offsets"] = offsets
            else:
                npz_data[comp] = data

        # Write recovered NPZ
        final_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(final_path, **npz_data)
        logger.info(f"Recovered {total_frames} frames to {final_path}")

        return final_path

    def finalize(self) -> Path:
        """Finalize recording and write NPZ file.

        Merges all temp chunks into final NPZ file and cleans up.

        Returns:
            Path to the final NPZ file.

        Raises:
            RuntimeError: If no frames were recorded.
        """
        if self._finalized:
            return self.path

        if self._total_frames == 0:
            self._cleanup_temp()
            raise RuntimeError("No frames recorded")

        # Flush any remaining buffered data
        self._flush_buffer()

        # Merge chunks
        merged: dict[str, Any] = {}

        for comp in self._components:
            # Skip time if uniform
            if comp == "time" and self.uniform_time:
                continue

            chunks = sorted(self._temp_dir.glob(f"{comp}_*.npy"))

            if not chunks:
                continue

            if comp == "contacts_per_vertex":
                # Load and concatenate structured contact arrays
                arrays = [np.load(chunk_path) for chunk_path in chunks]
                non_empty = [arr for arr in arrays if len(arr) > 0]
                if non_empty:
                    merged[comp] = np.concatenate(non_empty)
                else:
                    merged[comp] = np.array([], dtype=self._contact_dtype)
            elif comp == "full_contacts":
                # Load and concatenate structured full contact arrays
                arrays = [np.load(chunk_path) for chunk_path in chunks]
                non_empty = [arr for arr in arrays if len(arr) > 0]
                if non_empty:
                    merged[comp] = np.concatenate(non_empty)
                else:
                    merged[comp] = np.array([], dtype=self._full_contact_dtype)
            elif comp in ("efc_force", "efc_pos"):
                # Load and concatenate variable-length arrays
                arrays = [np.load(chunk_path) for chunk_path in chunks]
                non_empty = [arr for arr in arrays if len(arr) > 0]
                if non_empty:
                    merged[comp] = np.concatenate(non_empty)
                else:
                    merged[comp] = np.array([], dtype=np.float32)
            else:
                # Load and concatenate numpy arrays
                arrays = [np.load(chunk_path) for chunk_path in chunks]
                merged[comp] = np.concatenate(arrays, axis=0)

        # Prepare NPZ data
        npz_data: dict[str, Any] = {}

        # Store format version
        npz_data["format_version"] = np.array(FORMAT_VERSION, dtype=np.int32)

        # Store metadata as JSON string
        npz_data["metadata"] = np.array(json.dumps(self.metadata))

        # Store each component
        for comp, data in merged.items():
            if comp == "contacts_per_vertex":
                # Store contacts and offsets separately
                npz_data["contacts"] = data

                # Compute contact offsets from counts
                offsets = np.zeros(self._total_frames + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(self._contact_counts)
                npz_data["contact_offsets"] = offsets
            elif comp == "full_contacts":
                # Store full contacts and offsets separately
                npz_data["full_contacts"] = data

                # Compute full_contacts offsets from counts
                offsets = np.zeros(self._total_frames + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(self._full_contacts_counts)
                npz_data["full_contacts_offsets"] = offsets
            elif comp == "efc_force":
                # Store efc_force and offsets separately
                npz_data["efc_force"] = data

                # Compute efc_force offsets from counts
                offsets = np.zeros(self._total_frames + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(self._efc_force_counts)
                npz_data["efc_force_offsets"] = offsets
            elif comp == "efc_pos":
                # Store efc_pos and offsets separately
                npz_data["efc_pos"] = data

                # Compute efc_pos offsets from counts
                offsets = np.zeros(self._total_frames + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(self._efc_pos_counts)
                npz_data["efc_pos_offsets"] = offsets
            else:
                npz_data[comp] = data

        # Write NPZ
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, **npz_data)

        logger.info(f"Saved {self._total_frames} frames to {self.path}")

        # Clean up
        self._cleanup_temp()
        self._finalized = True

        return self.path

    def _cleanup_temp(self) -> None:
        """Remove temporary directory and files."""
        if self._temp_dir.exists():
            shutil.rmtree(self._temp_dir)

    @property
    def num_frames(self) -> int:
        """Number of frames recorded so far."""
        return self._total_frames
