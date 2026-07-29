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
        - Wraps jts.helper.load_hdf5_transformations()
        - Handles unit conversion (mm -> m)
        - Supports loading multiple trajectories

HDF5 Format (from jaw-tracking-system):
    /group_name/
        translations: (N, 3) float64, millimeters
        rotations: (N, 3, 3) or (N, 4) float64, rotation matrices or quaternions
        sample_rate: float64, Hz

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
    - numpy
    - jaw-tracking-system (optional, for HDF5 loading)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

# Optional: jaw tracking system for HDF5 loading
try:
    import jts.helper as jts_helper

    HAS_JTS = True
except ImportError:
    HAS_JTS = False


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

    Wraps jts.helper functions for HDF5 trajectory loading.

    Example:
        loader = TrajectoryLoader()
        traj = loader.load("jaw_motion.h5", group_name="T_model_origin_mand_landmark_t_smooth")
        print(f"Loaded {traj.num_frames} frames at {traj.sample_rate} Hz")
    """

    def __init__(self, unit_conversion: float = 0.001):
        """Initialize loader.

        Args:
            unit_conversion: Scale factor for translations (default: mm -> m).
        """
        if not HAS_JTS:
            raise ImportError(
                "jaw-tracking-system package not found. "
                "Install with: pip install jaw-tracking-system"
            )
        self.unit_conversion = unit_conversion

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

        data = jts_helper.load_hdf5_transformations(
            filepath, group_name=group_name, as_matrices=as_matrices
        )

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
