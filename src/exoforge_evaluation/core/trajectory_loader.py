#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Trajectory Loading for Jaw Exoskeleton
=======================================

Provides utilities for loading jaw motion trajectories from HDF5 files
(via jaw-tracking-system).

Components:
    TrajectoryData: Container for loaded trajectory data
        - translations: (N, 3) mandible translations in meters
        - rotations: (N, 3, 3) or (N, 4) rotation matrices/quaternions
        - sample_rate: Recording sample rate in Hz
        - num_frames: Number of trajectory frames

    TrajectoryLoader: HDF5 trajectory file loader
        - Reads JTS HDF5 files with h5py (jaw-tracking-system not required)
        - Uses jts.helper.load_hdf5_transformations() if requested/installed
        - Handles unit conversion (mm -> m)
        - Supports loading multiple trajectories

    load_jts_hdf5: Plain h5py reader for JTS HDF5 files.

HDF5 Format (from jaw-tracking-system):
    /group_name/  (e.g. T_model_origin_mand_landmark_t[_smooth])
        translations: (N, 3) float64 dataset (unit in group attr "unit")
        rotations: (N, 4) quaternions [w, x, y, z] or (N, 3, 3) matrices
        attrs: sample_rate (Hz), unit, metadata, config

Usage:
    # Load trajectory
    loader = TrajectoryLoader(unit_conversion=0.001)  # mm -> m
    trajectory = loader.load("jaw_motion.h5")

    # Use with IK solver from exoforge_control
    from exoforge_control.inverse import MuJoCoIKSolver, IKTarget
    solver = MuJoCoIKSolver(model, data, joint_names=["j1", "j2", ...])
    traj_target = IKTarget.from_site_name(
        model, "incisal_point", trajectory.translations
    )
    result = solver.solve(traj_target)

Dependencies:
    - numpy, h5py, scipy
    - jaw-tracking-system (optional; used only with backend="jts")

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Union

import h5py
import numpy as np

#: Whether jaw-tracking-system is installed (imported lazily when used).
HAS_JTS = importlib.util.find_spec("jts") is not None

Backend = Literal["auto", "h5py", "jts"]


def load_jts_hdf5(
    filepath: Union[str, Path],
    group_name: Optional[str] = None,
    as_matrices: bool = True,
) -> dict[str, dict[str, Any]]:
    """Read a JTS trajectory HDF5 file with h5py only.

    Mirrors ``jts.helper.load_hdf5_transformations`` for the fields used here
    (``translations``, ``rotations``, ``sample_rate``, ``unit``,
    ``metadata``).

    Args:
        filepath: Path to the HDF5 file.
        group_name: Group to read (None = all groups, in h5py key order).
        as_matrices: Convert (N, 4) wxyz quaternions to (N, 3, 3) matrices.

    Returns:
        ``{group_name: {"translations", "rotations", "sample_rate", "unit",
        "metadata"}}``.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If ``group_name`` is not in the file.
        ValueError: If a group lacks ``translations`` or ``rotations``.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"HDF5 file not found: {filepath}")

    results: dict[str, dict[str, Any]] = {}
    with h5py.File(filepath, "r") as f:
        if group_name is not None and group_name not in f:
            raise KeyError(
                f"Group '{group_name}' not found in {filepath}. "
                f"Available: {list(f.keys())}"
            )
        group_names = [group_name] if group_name else list(f.keys())

        for gname in group_names:
            group = f[gname]
            if not isinstance(group, h5py.Group):
                continue
            for required in ("translations", "rotations"):
                if required not in group:
                    raise ValueError(
                        f"Group '{gname}' does not contain '{required}' dataset"
                    )

            translations = np.asarray(group["translations"][:])
            rotations = np.asarray(group["rotations"][:])
            if as_matrices and rotations.ndim == 2 and rotations.shape[1] == 4:
                from scipy.spatial.transform import Rotation

                # JTS stores scalar-first [w, x, y, z]; scipy wants [x, y, z, w]
                rotations = Rotation.from_quat(rotations[:, [1, 2, 3, 0]]).as_matrix()

            sample_rate = group.attrs.get("sample_rate", f.attrs.get("sample_rate"))
            results[gname] = {
                "translations": translations,
                "rotations": rotations,
                "sample_rate": sample_rate,
                "unit": group.attrs.get("unit", "mm"),
                "metadata": group.attrs.get("metadata", ""),
            }

    return results


@dataclass
class TrajectoryData:
    """Container for loaded trajectory data.

    Attributes:
        translations: (N, 3) array of mandible translations in meters.
        rotations: (N, 3, 3) or (N, 4) rotation matrices or quaternions.
        sample_rate: Sample rate in Hz.
        num_frames: Number of frames.
        name: Optional trajectory name/identifier.
    """

    translations: np.ndarray
    rotations: np.ndarray
    sample_rate: float
    num_frames: int
    name: str = ""

    @property
    def duration(self) -> float:
        """Duration in seconds."""
        return self.num_frames / self.sample_rate


class TrajectoryLoader:
    """Load jaw trajectories from HDF5 files.

    Reads JTS HDF5 files with h5py; jaw-tracking-system is not required.

    Example:
        loader = TrajectoryLoader()
        traj = loader.load("jaw_motion.h5", group_name="T_model_origin_mand_landmark_t_smooth")
        print(f"Loaded {traj.num_frames} frames at {traj.sample_rate} Hz")
    """

    def __init__(self, unit_conversion: float = 0.001, backend: Backend = "auto"):
        """Initialize loader.

        Args:
            unit_conversion: Scale factor for translations (default: mm -> m).
            backend: "h5py" (built-in reader), "jts" (jaw-tracking-system's
                loader, must be installed) or "auto" (jts if installed, else
                h5py). Both read the same data.

        Raises:
            ImportError: If backend="jts" and jaw-tracking-system is missing.
        """
        if backend not in ("auto", "h5py", "jts"):
            raise ValueError(f"Unknown backend: {backend!r}")
        if backend == "jts" and not HAS_JTS:
            raise ImportError(
                "jaw-tracking-system package not found. "
                "Install with: pip install jaw-tracking-system, "
                "or use backend='h5py'."
            )
        self.unit_conversion = unit_conversion
        self.backend: Backend = backend

    def _read(
        self, filepath: Path, group_name: Optional[str], as_matrices: bool
    ) -> dict[str, dict[str, Any]]:
        if self.backend == "jts" or (self.backend == "auto" and HAS_JTS):
            import jts.helper as jts_helper

            return jts_helper.load_hdf5_transformations(
                filepath, group_name=group_name, as_matrices=as_matrices
            )
        return load_jts_hdf5(filepath, group_name=group_name, as_matrices=as_matrices)

    def load(
        self,
        filepath: Union[str, Path],
        group_name: Optional[str] = None,
        as_matrices: bool = True,
    ) -> TrajectoryData:
        """Load trajectory from HDF5 file.

        Args:
            filepath: Path to HDF5 file.
            group_name: Specific group to load (None = first group).
            as_matrices: Convert quaternions to rotation matrices.

        Returns:
            TrajectoryData with loaded trajectory.
        """
        filepath = Path(filepath)

        data = self._read(filepath, group_name, as_matrices)

        # Get first group if not specified
        if group_name is None:
            group_name = list(data.keys())[0]

        group_data = data[group_name]

        translations = group_data["translations"] * self.unit_conversion
        rotations = group_data["rotations"]
        sample_rate = group_data["sample_rate"]

        return TrajectoryData(
            translations=translations,
            rotations=rotations,
            sample_rate=sample_rate,
            num_frames=len(translations),
            name=group_name,
        )

    def load_multiple(
        self,
        filepaths: list[Union[str, Path]],
        group_name: Optional[str] = None,
    ) -> list[TrajectoryData]:
        """Load multiple trajectories from HDF5 files.

        Args:
            filepaths: List of paths to HDF5 files.
            group_name: Group name to load from each file.

        Returns:
            List of TrajectoryData.
        """
        return [self.load(fp, group_name) for fp in filepaths]
