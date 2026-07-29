#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Kinematic Metrics for Exoskeleton Evaluation
=============================================

Evaluates kinematic performance of exoskeleton during motion execution.
Supports flexible joint and site selection via modular filter system.

Modular Filter System:
    JointFilter: Flexible joint selection for arbitrary models
        - JointFilterType.NAMES: Filter by exact joint names
        - JointFilterType.PREFIX: Filter by name prefix
        - JointFilterType.TYPE: Filter by joint type (hinge, slide, ball, etc.)
        - JointFilterType.ALL: Match all joints in model

    Factory methods:
        - JointFilter.from_names(["joint_a", "joint_b"])
        - JointFilter.from_prefix("arm_")
        - JointFilter.hinges_only()
        - JointFilter.slides_only()
        - JointFilter.all()

    SiteFilter: Flexible site selection
        - Filter by exact names or prefixes
        - Factory methods: from_name(), from_prefix()

Metrics Provided:
    ROMMetric: Range of Motion analysis
        - Uses JointFilter for flexible joint selection
        - Uses SiteFilter for site position tracking
        - Tracks min/max joint positions and site positions during trajectory
        - Computes theoretical ROM by sampling joint limits
        - Reports: per-joint ROM, site ROM (achieved/theoretical), utilization %

    TrackingErrorMetric: IK tracking accuracy
        - Uses SiteFilter for flexible site selection
        - Records position error at each frame
        - Reports: max/mean/p95 error in mm

    JawVelocityMetric: Movement velocity analysis
        - Uses JointFilter for flexible joint selection
        - Tracks instantaneous and average velocities

Usage:
    # Range of motion with joint filter
    rom = ROMMetric(
        model, data, joint_filter=JointFilter.hinges_only()
    )
    rom.reset()
    for frame in trajectory:
        apply_ik(data, frame)
        rom.update()
    result = rom.compute()

    # Range of motion with site tracking and theoretical ROM
    rom = ROMMetric(
        model, data,
        site_filter=SiteFilter.from_name("end_effector"),
        compute_theoretical=True,
        theoretical_samples=2000,
    )
    rom.reset()
    for frame in trajectory:
        apply_ik(data, frame)
        rom.update()
    result = rom.compute()
    # Result includes: site_rom_achieved, site_rom_theoretical, site_rom_utilization

    # Tracking error with filter
    tracking = TrackingErrorMetric(
        model, data, site_filter=SiteFilter.from_name("end_effector")
    )
    tracking.reset()
    for target_pos in targets:
        tracking.record_error(target_pos)
    result = tracking.compute()

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import mujoco
import numpy as np
from numpy.typing import NDArray

from exoforge_evaluation.core.base_metric import (
    BaseMetric,
    MetricResult,
    RecordingArrays,
)
from exoforge_evaluation.metrics.deformation_metrics import LengthUnit

logger = logging.getLogger(__name__)


class JointFilterType(Enum):
    """Types of joint filtering criteria."""

    NAMES = "names"  # Filter by exact names
    PREFIX = "prefix"  # Filter by name prefix
    TYPE = "type"  # Filter by joint type (hinge, slide, ball, free)
    ALL = "all"  # Match all joints


@dataclass
class JointFilter:
    """Configurable filter for selecting joints.

    Supports filtering by exact names, prefixes, joint types, or all.

    Attributes:
        filter_type: Type of filtering (NAMES, PREFIX, TYPE, ALL).
        names: Exact joint names to match.
        prefixes: Name prefixes to match.
        joint_types: MuJoCo joint types to match (0=free, 1=ball, 2=slide, 3=hinge).

    Example:
        # Match specific joints
        filter = JointFilter.from_names(["joint_a", "joint_b"])

        # Match all hinge joints
        filter = JointFilter.from_type(joint_type=3)  # hinge

        # Match joints by prefix
        filter = JointFilter.from_prefix("tmj_")
    """

    filter_type: JointFilterType = JointFilterType.NAMES
    names: list[str] = field(default_factory=list)
    prefixes: list[str] = field(default_factory=list)
    joint_types: list[int] = field(default_factory=list)  # MuJoCo joint types

    def get_matching_joints(
        self, model: mujoco.MjModel
    ) -> tuple[list[int], list[str], list[int]]:
        """Get all joints matching this filter.

        Args:
            model: MuJoCo model.

        Returns:
            Tuple of (joint_ids, joint_names, qpos_indices).
        """
        joint_ids = []
        joint_names = []
        qpos_indices = []

        for jid in range(model.njnt):
            name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                or f"joint_{jid}"
            )
            jnt_type = model.jnt_type[jid]

            matched = False

            if self.filter_type == JointFilterType.ALL:
                matched = True
            elif self.filter_type == JointFilterType.NAMES:
                if name in self.names:
                    matched = True
            elif self.filter_type == JointFilterType.PREFIX:
                for prefix in self.prefixes:
                    if name.startswith(prefix) or prefix.lower() in name.lower():
                        matched = True
                        break
            elif self.filter_type == JointFilterType.TYPE:
                if jnt_type in self.joint_types:
                    matched = True

            if matched:
                joint_ids.append(jid)
                joint_names.append(name)
                qpos_indices.append(model.jnt_qposadr[jid])

        return joint_ids, joint_names, qpos_indices

    @classmethod
    def from_names(cls, names: list[str]) -> "JointFilter":
        """Create filter matching specific joint names."""
        return cls(filter_type=JointFilterType.NAMES, names=names)

    @classmethod
    def from_prefix(cls, prefix: str) -> "JointFilter":
        """Create filter matching joints by name prefix."""
        return cls(filter_type=JointFilterType.PREFIX, prefixes=[prefix])

    @classmethod
    def from_type(cls, joint_type: int) -> "JointFilter":
        """Create filter matching joints by type (0=free, 1=ball, 2=slide, 3=hinge)."""
        return cls(filter_type=JointFilterType.TYPE, joint_types=[joint_type])

    @classmethod
    def all(cls) -> "JointFilter":
        """Create filter matching all joints."""
        return cls(filter_type=JointFilterType.ALL)

    @classmethod
    def hinges_only(cls) -> "JointFilter":
        """Create filter matching only hinge joints."""
        return cls(filter_type=JointFilterType.TYPE, joint_types=[3])

    @classmethod
    def slides_only(cls) -> "JointFilter":
        """Create filter matching only slide joints."""
        return cls(filter_type=JointFilterType.TYPE, joint_types=[2])


@dataclass
class SiteFilter:
    """Configurable filter for selecting sites.

    Attributes:
        names: Exact site names to match.
        prefixes: Name prefixes to match.

    Example:
        filter = SiteFilter.from_name("end_effector")
        filter = SiteFilter.from_prefix("target_")
    """

    names: list[str] = field(default_factory=list)
    prefixes: list[str] = field(default_factory=list)

    def get_matching_sites(self, model: mujoco.MjModel) -> tuple[list[int], list[str]]:
        """Get all sites matching this filter.

        Args:
            model: MuJoCo model.

        Returns:
            Tuple of (site_ids, site_names).
        """
        site_ids = []
        site_names = []

        for sid in range(model.nsite):
            name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid) or f"site_{sid}"
            )

            matched = False
            if name in self.names:
                matched = True
            for prefix in self.prefixes:
                if name.startswith(prefix) or prefix.lower() in name.lower():
                    matched = True
                    break

            if matched:
                site_ids.append(sid)
                site_names.append(name)

        return site_ids, site_names

    @classmethod
    def from_name(cls, name: str) -> "SiteFilter":
        """Create filter matching a specific site name."""
        return cls(names=[name])

    @classmethod
    def from_prefix(cls, prefix: str) -> "SiteFilter":
        """Create filter matching sites by prefix."""
        return cls(prefixes=[prefix])


class ROMMetric(BaseMetric):
    """Range of Motion metric for joints and sites.

    Measures the range of motion achieved during trajectory execution.
    Supports flexible joint selection via JointFilter and site tracking
    via SiteFilter.

    Features:
        - Joint ROM: Track angular/linear range for selected joints
        - Site ROM: Track Cartesian position range for selected sites
        - Theoretical ROM: Compute maximum possible site ROM from joint limits
        - Utilization: Compare achieved vs theoretical ROM

    Example (offline - preferred):
        metric = ROMMetric(model, data, joint_filter=JointFilter.hinges_only())
        result = metric.compute_from_recording(model, arrays)

    Example (online - instantaneous):
        metric = ROMMetric(model, data)
        result = metric.compute()  # Current positions only
    """

    name = "range_of_motion"
    description = "Joint and site range of motion"
    units = "mixed"

    @property
    def requires_simulation(self) -> bool:
        return True if self._compute_theoretical and self.site_ids else False

    # Default TMJ joints for backward compatibility
    DEFAULT_JOINT_NAMES = [
        "tmj_slide_xz",
        "tmj_slide_y",
        "tmj_hinge_x",
        "tmj_hinge_y",
        "tmj_hinge_z",
    ]

    # Default site for jaw tracking
    DEFAULT_SITE_NAME = "_incisal_point"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        joint_filter: Optional[JointFilter] = None,
        site_filter: Optional[SiteFilter] = None,
        compute_theoretical: bool = True,
        theoretical_samples: int = 1000,
        length_unit: LengthUnit = LengthUnit.MILLIMETERS,
    ):
        """Initialize ROM metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            joint_filter: JointFilter for flexible joint selection.
                          If None, defaults to TMJ joints or all joints.
            site_filter: SiteFilter for site position tracking.
                         If None, tries default site or skips site tracking.
            compute_theoretical: Whether to compute theoretical ROM by
                                 sampling joint space. Only applies if
                                 site_filter is set.
            theoretical_samples: Number of random joint samples for
                                 theoretical ROM estimation.
            length_unit: Output unit for site ROM (default: mm).
        """
        self.model = model
        self.data = data
        self._length_unit = length_unit
        self._compute_theoretical = compute_theoretical
        self._theoretical_samples = theoretical_samples

        # =====================================================================
        # Resolve joints to monitor
        # =====================================================================
        if joint_filter is not None:
            self.joint_filter = joint_filter
        else:
            # Default: try TMJ joints, fall back to all if not found
            self.joint_filter = JointFilter.from_names(self.DEFAULT_JOINT_NAMES)

        # Get matching joints
        self.joint_ids, self.joint_names, self.qpos_indices = (
            self.joint_filter.get_matching_joints(model)
        )

        # If no joints found with default names, try all joints
        if not self.joint_ids and joint_filter is None:
            self.joint_filter = JointFilter.all()
            self.joint_ids, self.joint_names, self.qpos_indices = (
                self.joint_filter.get_matching_joints(model)
            )

        # =====================================================================
        # Resolve sites to monitor
        # =====================================================================
        self.site_filter = site_filter
        self.site_ids: list[int] = []
        self.site_names: list[str] = []

        if site_filter is not None:
            self.site_ids, self.site_names = site_filter.get_matching_sites(model)
        else:
            # Try default site
            default_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, self.DEFAULT_SITE_NAME
            )
            if default_id >= 0:
                self.site_ids = [default_id]
                self.site_names = [self.DEFAULT_SITE_NAME]

        # =====================================================================
        # Site tracking (per site: min/max xyz) - for compute_theoretical_rom
        self._min_site_pos: dict[str, np.ndarray] = {}
        self._max_site_pos: dict[str, np.ndarray] = {}

        # Theoretical ROM (computed once during init if requested)
        self._theoretical_site_rom: dict[str, dict[str, float]] = {}

        # Pre-compute theoretical ROM if requested
        if self._compute_theoretical and self.site_ids:
            self._compute_theoretical_rom()

    def _compute_theoretical_rom(self) -> None:
        """Compute theoretical ROM by sampling joint space.

        Randomly samples joint positions within limits and records
        the resulting site positions to estimate maximum possible ROM.
        """
        # Save current state
        qpos_backup = self.data.qpos.copy()
        qvel_backup = self.data.qvel.copy()

        # Get joint limits
        jnt_limited = self.model.jnt_limited
        jnt_range = self.model.jnt_range  # (njnt, 2) - [lower, upper]

        # Initialize min/max for each site
        site_min: dict[str, np.ndarray] = {}
        site_max: dict[str, np.ndarray] = {}

        for site_name in self.site_names:
            site_min[site_name] = np.full(3, np.inf)
            site_max[site_name] = np.full(3, -np.inf)

        # Sample joint space
        rng = np.random.default_rng(42)  # Reproducible sampling

        for _ in range(self._theoretical_samples):
            # Set random joint positions within limits
            for jid in range(self.model.njnt):
                qpos_adr = self.model.jnt_qposadr[jid]
                jnt_type = self.model.jnt_type[jid]

                if jnt_limited[jid]:
                    lower, upper = jnt_range[jid]
                    if jnt_type == 0:  # Free joint (7 DoF)
                        # Random position and quaternion
                        self.data.qpos[qpos_adr : qpos_adr + 3] = rng.uniform(
                            lower, upper, 3
                        )
                        # Random unit quaternion
                        q = rng.standard_normal(4)
                        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = (
                            q / np.linalg.norm(q)
                        )
                    elif jnt_type == 1:  # Ball joint (4 DoF quaternion)
                        q = rng.standard_normal(4)
                        self.data.qpos[qpos_adr : qpos_adr + 4] = q / np.linalg.norm(q)
                    else:  # Slide (1 DoF) or Hinge (1 DoF)
                        self.data.qpos[qpos_adr] = rng.uniform(lower, upper)

            # Forward kinematics
            mujoco.mj_forward(self.model, self.data)

            # Record site positions
            for site_id, site_name in zip(self.site_ids, self.site_names):
                pos = self.data.site_xpos[site_id].copy()
                site_min[site_name] = np.minimum(site_min[site_name], pos)
                site_max[site_name] = np.maximum(site_max[site_name], pos)

        # Store theoretical ROM
        for site_name in self.site_names:
            rom = site_max[site_name] - site_min[site_name]
            rom_scaled = rom * self._length_unit.factor
            unit = self._length_unit.symbol

            self._theoretical_site_rom[site_name] = {
                f"x_{unit}": float(rom_scaled[0]),
                f"y_{unit}": float(rom_scaled[1]),
                f"z_{unit}": float(rom_scaled[2]),
                f"total_{unit}": float(np.linalg.norm(rom_scaled)),
                f"min_x_{unit}": float(
                    site_min[site_name][0] * self._length_unit.factor
                ),
                f"max_x_{unit}": float(
                    site_max[site_name][0] * self._length_unit.factor
                ),
                f"min_y_{unit}": float(
                    site_min[site_name][1] * self._length_unit.factor
                ),
                f"max_y_{unit}": float(
                    site_max[site_name][1] * self._length_unit.factor
                ),
                f"min_z_{unit}": float(
                    site_min[site_name][2] * self._length_unit.factor
                ),
                f"max_z_{unit}": float(
                    site_max[site_name][2] * self._length_unit.factor
                ),
            }

        # Restore state
        self.data.qpos[:] = qpos_backup
        self.data.qvel[:] = qvel_backup
        mujoco.mj_forward(self.model, self.data)

    def compute(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        **kwargs,
    ) -> MetricResult:
        """Compute instantaneous position values (for online monitoring).

        Args:
            model: MuJoCo model (optional, uses self.model if not provided).
            data: MuJoCo data (optional, uses self.data if not provided).

        Returns:
            MetricResult with current joint positions and site positions.
        """
        data = data or self.data
        unit = self._length_unit.symbol
        result_value: dict[str, Any] = {}

        # Current joint positions
        if self.qpos_indices:
            joint_positions = {}
            for i, name in enumerate(self.joint_names):
                jnt_type = self.model.jnt_type[self.joint_ids[i]]
                qpos_val = float(data.qpos[self.qpos_indices[i]])
                if jnt_type == 3:  # Hinge
                    joint_positions[name] = float(np.degrees(qpos_val))
                else:
                    joint_positions[name] = qpos_val * self._length_unit.factor
            result_value["joint_positions"] = joint_positions

        # Current site positions
        if self.site_ids:
            site_positions = {}
            for site_id, site_name in zip(self.site_ids, self.site_names):
                pos = data.site_xpos[site_id] * self._length_unit.factor
                site_positions[site_name] = {
                    f"x_{unit}": float(pos[0]),
                    f"y_{unit}": float(pos[1]),
                    f"z_{unit}": float(pos[2]),
                }
            result_value["site_positions"] = site_positions

        return MetricResult(
            name=self.name,
            value=result_value,
            units=self.units,
            description=self.description,
        )

    def compute_from_recording(
        self,
        model: mujoco.MjModel,
        arrays: RecordingArrays,
        frame_indices: Optional[NDArray[np.integer]] = None,
    ) -> MetricResult:
        """Compute ROM from recorded arrays (vectorized).

        Computes range of motion by finding min/max of joint positions
        and site positions across all frames.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with qpos and site_xpos.
            frame_indices: Optional frame indices to evaluate.

        Returns:
            MetricResult with joint ROM, site ROM, and utilization.
        """
        result_value: dict[str, Any] = {}
        unit = self._length_unit.symbol

        # Get frame range
        if frame_indices is not None:
            qpos = arrays.qpos[frame_indices]
            site_xpos = (
                arrays.site_xpos[frame_indices]
                if arrays.site_xpos is not None
                else None
            )
        else:
            qpos = arrays.qpos
            site_xpos = arrays.site_xpos

        # =====================================================================
        # Joint ROM (vectorized min/max across all frames)
        # =====================================================================
        if self.qpos_indices and len(qpos) > 0:
            # Extract joint positions: (num_frames, num_joints)
            joint_qpos = qpos[:, self.qpos_indices]
            min_qpos = np.min(joint_qpos, axis=0)
            max_qpos = np.max(joint_qpos, axis=0)
            rom = max_qpos - min_qpos

            # Convert to degrees for hinge joints
            joint_rom = {}
            for i, name in enumerate(self.joint_names):
                jnt_type = model.jnt_type[self.joint_ids[i]]
                if jnt_type == 3:  # Hinge
                    joint_rom[name] = float(np.degrees(rom[i]))
                else:
                    joint_rom[name] = float(rom[i] * self._length_unit.factor)

            result_value["joint_rom"] = joint_rom
            result_value["total_joint_rom_deg"] = float(
                np.sum(
                    [
                        v
                        for k, v in joint_rom.items()
                        if model.jnt_type[self.joint_ids[self.joint_names.index(k)]]
                        == 3
                    ]
                )
            )

        # =====================================================================
        # Site ROM (vectorized min/max across all frames)
        # =====================================================================
        site_rom_achieved: dict[str, dict[str, float]] = {}

        if site_xpos is not None and self.site_ids and len(site_xpos) > 0:
            for site_id, site_name in zip(self.site_ids, self.site_names):
                # Extract site positions: (num_frames, 3)
                site_pos = site_xpos[:, site_id, :]
                min_pos = np.min(site_pos, axis=0)
                max_pos = np.max(site_pos, axis=0)
                rom = max_pos - min_pos
                rom_scaled = rom * self._length_unit.factor

                site_rom_achieved[site_name] = {
                    f"x_{unit}": float(rom_scaled[0]),
                    f"y_{unit}": float(rom_scaled[1]),
                    f"z_{unit}": float(rom_scaled[2]),
                    f"total_{unit}": float(np.linalg.norm(rom_scaled)),
                    f"min_x_{unit}": float(min_pos[0] * self._length_unit.factor),
                    f"max_x_{unit}": float(max_pos[0] * self._length_unit.factor),
                    f"min_y_{unit}": float(min_pos[1] * self._length_unit.factor),
                    f"max_y_{unit}": float(max_pos[1] * self._length_unit.factor),
                    f"min_z_{unit}": float(min_pos[2] * self._length_unit.factor),
                    f"max_z_{unit}": float(max_pos[2] * self._length_unit.factor),
                }

        if site_rom_achieved:
            result_value["site_rom_achieved"] = site_rom_achieved

        # =====================================================================
        # Theoretical ROM and utilization
        # =====================================================================
        if self._theoretical_site_rom:
            result_value["site_rom_theoretical"] = self._theoretical_site_rom

            # Compute utilization percentages
            utilization: dict[str, dict[str, float]] = {}

            for site_name in self.site_names:
                if (
                    site_name in site_rom_achieved
                    and site_name in self._theoretical_site_rom
                ):
                    achieved = site_rom_achieved[site_name]
                    theoretical = self._theoretical_site_rom[site_name]

                    util_site: dict[str, float] = {}
                    for axis in ["x", "y", "z", "total"]:
                        key = f"{axis}_{unit}"
                        if theoretical.get(key, 0) > 0:
                            util_site[f"{axis}_percent"] = float(
                                100.0 * achieved.get(key, 0) / theoretical[key]
                            )
                        else:
                            util_site[f"{axis}_percent"] = 0.0
                    utilization[site_name] = util_site

            if utilization:
                result_value["site_rom_utilization"] = utilization

        # Handle empty case
        if not result_value:
            result_value = {"error": "No qpos or site_xpos data in recording"}

        return MetricResult(
            name=self.name,
            value=result_value,
            units=self.units,
            description=self.description,
            metadata={
                "joint_names": self.joint_names,
                "site_names": self.site_names,
                "length_unit": self._length_unit.symbol,
                "theoretical_samples": self._theoretical_samples
                if self._compute_theoretical
                else 0,
                "computation_mode": "vectorized",
                "n_frames": len(qpos) if len(qpos) > 0 else 0,
            },
        )


class TrackingErrorMetric(BaseMetric):
    """Site position tracking error metric.

    Measures the Euclidean distance between target positions and actual
    site positions during trajectory execution. Works with any controller
    (PID, IK, feedforward, etc.).

    Usage:
        Call `record_error(target_pos)` at each timestep to record the
        error between the target and current site position. Then call
        `compute()` to get aggregate statistics.

    Example (by name):
        metric = TrackingErrorMetric(
            model, data, site_filter=SiteFilter.from_name("end_effector")
        )
        metric.reset()
        for target in trajectory:
            # Apply control to reach target...
            metric.record_error(target)
        result = metric.compute()

    Example (by prefix):
        metric = TrackingErrorMetric(
            model, data,
            site_filter=SiteFilter.from_prefix("target_")
        )

    Example (SI units):
        metric = TrackingErrorMetric(
            model, data, length_unit=LengthUnit.METERS
        )
    """

    name = "tracking_error"
    description = "Site position tracking error"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        site_filter: Optional[SiteFilter] = None,
        length_unit: LengthUnit = LengthUnit.MILLIMETERS,
    ):
        """Initialize tracking error metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            site_filter: SiteFilter for flexible site selection.
                         If None, defaults to "incisal_point" or first site.
            length_unit: Output unit for errors (default: mm).
        """
        self.model = model
        self.data = data
        self._length_unit = length_unit

        # Resolve site(s) to track
        if site_filter is not None:
            self.site_filter = site_filter
            site_ids, site_names = site_filter.get_matching_sites(model)
            if site_ids:
                self.site_id = site_ids[0]
                self.site_name = site_names[0]
            else:
                raise ValueError(f"No sites matched filter: {site_filter}")
        else:
            # Default: try common incisal point variants, fall back to first site
            # Try both with and without underscore prefix (common naming conventions)
            default_names = ["incisal_point", "_incisal_point"]
            found = False
            for default_name in default_names:
                self.site_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_SITE, default_name
                )
                if self.site_id >= 0:
                    self.site_name = default_name
                    found = True
                    break

            if not found:
                if model.nsite > 0:
                    self.site_id = 0
                    self.site_name = (
                        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, 0)
                        or "site_0"
                    )
                else:
                    raise ValueError("No sites found in model")

    @property
    def units(self) -> str:
        """Get current output units."""
        return self._length_unit.symbol

    def compute(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        target_pos: Optional[np.ndarray] = None,
        **kwargs,
    ) -> MetricResult:
        """Compute instantaneous tracking error from current state.

        Args:
            model: MuJoCo model (optional, uses self.model if not provided).
            data: MuJoCo data (optional, uses self.data if not provided).
            target_pos: Target position in world frame. Required for error computation.

        Returns:
            MetricResult with current tracking error.
        """
        data = data or self.data

        if target_pos is None:
            return MetricResult(
                name=self.name,
                value={"error": "No target position provided"},
                units=self.units,
                description=self.description,
            )

        current_pos = data.site_xpos[self.site_id]
        error = float(np.linalg.norm(target_pos - current_pos))
        error_scaled = error * self._length_unit.factor
        unit = self._length_unit.symbol

        return MetricResult(
            name=self.name,
            value={
                f"error_{unit}": error_scaled,
            },
            units=self.units,
            description=self.description,
            metadata={
                "site_name": self.site_name,
            },
        )

    def compute_from_recording(
        self,
        model: mujoco.MjModel,
        arrays: RecordingArrays,
        frame_indices: Optional[NDArray[np.integer]] = None,
    ) -> MetricResult:
        """Compute tracking error from recorded arrays (vectorized).

        Computes Euclidean distance between target positions and recorded
        site positions for all frames in a single vectorized operation.

        Args:
            model: MuJoCo model (for metadata).
            arrays: RecordingArrays with site_xpos and target_site_positions.
            frame_indices: Optional frame indices to evaluate.

        Returns:
            MetricResult with error statistics.
        """
        # Validate required arrays
        if arrays.site_xpos is None:
            return MetricResult(
                name=self.name,
                value={"error": "site_xpos not recorded"},
                units=self.units,
                description=self.description,
            )

        if arrays.target_site_positions is None:
            return MetricResult(
                name=self.name,
                value={"error": "target_site_positions not recorded"},
                units=self.units,
                description=self.description,
            )

        # Get frame range
        if frame_indices is not None:
            site_positions = arrays.site_xpos[frame_indices, self.site_id, :]
            target_positions = arrays.target_site_positions[frame_indices, :]
        else:
            site_positions = arrays.site_xpos[:, self.site_id, :]
            target_positions = arrays.target_site_positions

        # Vectorized error computation: (num_frames,)
        errors = np.linalg.norm(target_positions - site_positions, axis=-1)

        # Scale to output units
        errors_scaled = errors * self._length_unit.factor
        unit = self._length_unit.symbol

        return MetricResult(
            name=self.name,
            value={
                f"max_error_{unit}": float(np.max(errors_scaled)),
                f"mean_error_{unit}": float(np.mean(errors_scaled)),
                f"std_error_{unit}": float(np.std(errors_scaled)),
                f"p95_error_{unit}": float(np.percentile(errors_scaled, 95)),
                f"p99_error_{unit}": float(np.percentile(errors_scaled, 99)),
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_samples": len(errors_scaled),
                "site_name": self.site_name,
                "computation_mode": "vectorized",
            },
        )


class IKAchievableTrackingErrorMetric(BaseMetric):
    """Tracking error against IK-achievable trajectory.

    Computes the Euclidean error between actual site positions and the
    IK-achievable reference positions (what the IK solver could achieve,
    not the raw target positions).

    This metric uses IK parameters from the recording metadata to re-run
    the IK solver on the raw target positions, then performs FK to get the
    achievable site positions. The error is then computed against these
    IK-achievable positions.

    This separates two sources of error:
    1. Kinematic limitation: target vs IK-achievable (mechanism can't reach)
    2. Controller/dynamics limitation: IK-achievable vs actual (tracking error)

    This metric computes #2 (controller/dynamics error).

    TODO: In the future, IK-achievable positions should be computed once at
    reference generation time and stored in the recording, rather than
    re-computing at evaluation time. This is a temporary solution.

    Example:
        metric = IKAchievableTrackingErrorMetric(
            model, data, site_filter=SiteFilter.from_name("end_effector")
        )
        result = metric.compute_from_recording(model, arrays, metadata=recording_metadata)
    """

    name = "ik_achievable_tracking_error"
    description = "Tracking error vs IK-achievable trajectory"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        site_filter: Optional[SiteFilter] = None,
        length_unit: LengthUnit = LengthUnit.MILLIMETERS,
        ik_damping_override: Optional[float] = None,
        fk_model_path: Optional[str] = None,
        reference_path: Optional[str] = None,
    ):
        """Initialize IK-achievable tracking error metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            site_filter: SiteFilter for flexible site selection.
                         If None, defaults to "incisal_point" or first site.
            length_unit: Output unit for errors (default: mm).
            ik_damping_override: Override IK damping (metadata may not contain it).
                                 Default: 1e-4 if not in metadata.
            fk_model_path: Optional path to a different model to use for forward
                           kinematics. Useful when the simulation model differs
                           from the reference model (e.g., with exoskeleton).
            reference_path: Optional path to pre-computed reference H5 file with
                            IK-solved joint positions. If provided, FK is computed
                            from the stored joint_positions instead of re-computing
                            IK. This is much faster since IK is already done.
        """
        self.model = model
        self.data = data
        self._length_unit = length_unit
        self._ik_damping_override = ik_damping_override
        self._fk_model_path = fk_model_path
        self._reference_path = reference_path

        # Load FK model if specified
        self._fk_model: Optional[mujoco.MjModel] = None
        self._fk_data: Optional[mujoco.MjData] = None
        if fk_model_path is not None:
            logger.info(f"Loading FK model from: {fk_model_path}")
            self._fk_model = mujoco.MjModel.from_xml_path(fk_model_path)
            self._fk_data = mujoco.MjData(self._fk_model)

        # Resolve site(s) to track (same logic as TrackingErrorMetric)
        if site_filter is not None:
            self.site_filter = site_filter
            site_ids, site_names = site_filter.get_matching_sites(model)
            if site_ids:
                self.site_id = site_ids[0]
                self.site_name = site_names[0]
            else:
                raise ValueError(f"No sites matched filter: {site_filter}")
        else:
            default_names = ["incisal_point", "_incisal_point"]
            found = False
            for default_name in default_names:
                self.site_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_SITE, default_name
                )
                if self.site_id >= 0:
                    self.site_name = default_name
                    found = True
                    break

            if not found:
                if model.nsite > 0:
                    self.site_id = 0
                    self.site_name = (
                        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, 0)
                        or "site_0"
                    )
                else:
                    raise ValueError("No sites found in model")

    @property
    def units(self) -> str:
        """Get current output units."""
        return self._length_unit.symbol

    def compute(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        **kwargs,
    ) -> MetricResult:
        """Compute method - not supported for this metric.

        This metric requires recording data with IK metadata.
        Use compute_from_recording() instead.
        """
        return MetricResult(
            name=self.name,
            value={"error": "Use compute_from_recording() for this metric"},
            units=self.units,
            description=self.description,
        )

    def _compute_ik_achievable_positions(
        self,
        target_positions: np.ndarray,
        ik_tolerance: float,
        ik_max_iterations: int,
        ik_damping: float,
    ) -> np.ndarray:
        """Compute IK-achievable site positions from target positions.

        Runs IK solver for each target position, then FK to get achievable
        site position. If fk_model_path was specified, uses that model for
        FK instead of the simulation model.

        Args:
            target_positions: Raw target positions (n_frames, 3).
            ik_tolerance: IK convergence tolerance.
            ik_max_iterations: Maximum IK iterations.
            ik_damping: IK damping factor.

        Returns:
            IK-achievable positions (n_frames, 3).
        """
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None  # type: ignore

        # Import IK solver
        try:
            from exoforge_control.inverse.inverse_kinematics import (
                IKConfig,
                IKTarget,
                MuJoCoIKSolver,
            )
        except ImportError:
            # Fallback - return target positions with warning
            logger.warning(
                "IK solver not available (exoforge_control.inverse.inverse_kinematics). "
                "Returning raw target positions as fallback."
            )
            return target_positions.copy()

        n_frames = len(target_positions)
        ik_achievable = np.zeros((n_frames, 3), dtype=np.float64)

        # Determine which model/data to use for IK and FK
        # If fk_model_path is provided, use it for BOTH IK and FK
        # This is important for performance: flex models are much slower for IK
        if self._fk_model is not None and self._fk_data is not None:
            ik_fk_model = self._fk_model
            ik_fk_data = self._fk_data
            # Get site ID in IK/FK model
            ik_fk_site_id = mujoco.mj_name2id(
                ik_fk_model, mujoco.mjtObj.mjOBJ_SITE, self.site_name
            )
            if ik_fk_site_id < 0:
                logger.warning(
                    f"Site '{self.site_name}' not found in FK model. "
                    "Using simulation model for IK/FK (will be slow for flex models!)."
                )
                ik_fk_model = self.model
                ik_fk_data = self.data
                ik_fk_site_id = self.site_id
            else:
                logger.info(
                    f"Using FK model for IK and FK (site '{self.site_name}'). "
                    "This is faster than using the simulation model."
                )
        else:
            ik_fk_model = self.model
            ik_fk_data = self.data
            ik_fk_site_id = self.site_id

        # Store initial state
        ik_fk_initial_qpos = ik_fk_data.qpos.copy()
        ik_fk_initial_qvel = ik_fk_data.qvel.copy()

        # Configure IK solver (uses IK/FK model - non-flex if provided)
        ik_config = IKConfig(
            max_iterations=ik_max_iterations,
            tolerance=ik_tolerance,
            damping=ik_damping,
            line_search=True,
            track_best=True,
        )
        solver = MuJoCoIKSolver(ik_fk_model, ik_fk_data, config=ik_config)

        # Progress bar
        iterator = range(n_frames)
        if tqdm is not None:
            iterator = tqdm(
                iterator,
                desc="Computing IK-achievable positions",
                unit="frames",
            )

        for i in iterator:
            target = IKTarget.from_site_name(
                ik_fk_model, self.site_name, position=target_positions[i]
            )
            result = solver.solve(target)

            # Apply solved joint positions and run FK
            ik_fk_data.qpos[: len(result.joint_positions)] = result.joint_positions[
                : len(ik_fk_data.qpos)
            ]
            mujoco.mj_forward(ik_fk_model, ik_fk_data)
            ik_achievable[i] = ik_fk_data.site_xpos[ik_fk_site_id].copy()

        # Restore initial state
        ik_fk_data.qpos[:] = ik_fk_initial_qpos
        ik_fk_data.qvel[:] = ik_fk_initial_qvel
        mujoco.mj_forward(ik_fk_model, ik_fk_data)

        return ik_achievable

    def _load_ik_achievable_from_reference(
        self,
        n_frames: int,
        frame_indices: Optional[NDArray[np.integer]] = None,
        metadata: Optional[dict] = None,
    ) -> Optional[np.ndarray]:
        """Load IK-achievable positions from pre-computed reference file.

        Loads joint_positions from the reference H5 file, interpolates to match
        the recording sample rate, and computes FK to get the IK-achievable site
        positions. This is much faster than re-computing IK since the IK solutions
        are already stored.

        The interpolation handles the sample rate mismatch between the reference
        trajectory (typically 200 Hz) and the recording (typically 1000 Hz).

        Args:
            n_frames: Expected number of frames in the recording.
            frame_indices: Optional frame indices to select (if None, use all).
            metadata: Recording metadata containing timestep information.

        Returns:
            IK-achievable site positions (n_frames, 3) or None if loading fails.
        """
        if self._reference_path is None:
            return None

        try:
            import h5py
            from scipy.interpolate import interp1d
        except ImportError as e:
            logger.warning(f"Required package not available: {e}")
            return None

        try:
            with h5py.File(self._reference_path, "r") as f:
                if "joint_positions" not in f:
                    logger.warning(
                        f"Reference file '{self._reference_path}' does not contain "
                        "'joint_positions'. Falling back to IK computation."
                    )
                    return None

                if "times" not in f:
                    logger.warning(
                        f"Reference file '{self._reference_path}' does not contain "
                        "'times'. Cannot interpolate to recording rate."
                    )
                    return None

                ref_joint_positions = np.asarray(f["joint_positions"])
                ref_times = np.asarray(f["times"])
                ref_sample_rate = float(f.attrs.get("sample_rate", 200.0))

                logger.info(
                    f"Loaded {len(ref_joint_positions)} joint positions from reference "
                    f"(sample_rate={ref_sample_rate} Hz): {self._reference_path}"
                )
        except Exception as e:
            logger.warning(f"Failed to load reference file: {e}")
            return None

        # Get recording timestep from metadata
        recording_timestep = None
        if metadata is not None:
            # Try different locations in metadata
            recording_timestep = metadata.get("recording_timestep_s")
            if recording_timestep is None:
                recording_timestep = metadata.get("timestep")
            if recording_timestep is None:
                sim_meta = metadata.get("simulation", {})
                recording_timestep = sim_meta.get("recording_timestep_s")

        if recording_timestep is None:
            # Estimate from reference duration and expected frames
            ref_duration = ref_times[-1] - ref_times[0]
            recording_timestep = ref_duration / max(n_frames - 1, 1)
            logger.warning(
                f"Recording timestep not in metadata, estimated from duration: "
                f"{recording_timestep*1000:.3f} ms"
            )

        # Generate recording times
        recording_times = np.arange(n_frames) * recording_timestep

        # Apply frame indices if specified
        if frame_indices is not None:
            recording_times = recording_times[frame_indices]

        # Clamp recording times to reference time range to avoid extrapolation issues
        ref_t_min, ref_t_max = ref_times[0], ref_times[-1]
        recording_times_clamped = np.clip(recording_times, ref_t_min, ref_t_max)

        logger.info(
            f"Interpolating {len(ref_joint_positions)} reference frames to "
            f"{len(recording_times)} recording frames "
            f"(ref: {ref_sample_rate} Hz, rec: {1/recording_timestep:.1f} Hz)"
        )

        # Build interpolator for joint positions (vectorized)
        # interp1d with axis=0 interpolates all joints simultaneously
        qpos_interpolator = interp1d(
            ref_times,
            ref_joint_positions,
            axis=0,
            kind="linear",
            bounds_error=False,
            fill_value=(ref_joint_positions[0], ref_joint_positions[-1]),
        )

        # Interpolate joint positions to recording times (vectorized operation)
        interpolated_qpos = qpos_interpolator(recording_times_clamped)
        logger.info(f"Interpolated joint positions: {interpolated_qpos.shape}")

        # Compute FK for each interpolated joint position
        if self._fk_model is not None and self._fk_data is not None:
            fk_model = self._fk_model
            fk_data = self._fk_data
            fk_site_id = mujoco.mj_name2id(
                fk_model, mujoco.mjtObj.mjOBJ_SITE, self.site_name
            )
            if fk_site_id < 0:
                logger.warning(
                    f"Site '{self.site_name}' not found in FK model. "
                    "Using simulation model for FK."
                )
                fk_model = self.model
                fk_data = self.data
                fk_site_id = self.site_id
        else:
            fk_model = self.model
            fk_data = self.data
            fk_site_id = self.site_id

        # Store initial state
        initial_qpos = fk_data.qpos.copy()
        initial_qvel = fk_data.qvel.copy()

        n_result = len(interpolated_qpos)
        ik_achievable = np.zeros((n_result, 3), dtype=np.float64)

        logger.info(f"Computing FK for {n_result} interpolated frames...")

        # FK computation (unfortunately not vectorizable - MuJoCo requires sequential calls)
        for i in range(n_result):
            qpos = interpolated_qpos[i]
            n_copy = min(len(qpos), len(fk_data.qpos))
            fk_data.qpos[:n_copy] = qpos[:n_copy]
            mujoco.mj_forward(fk_model, fk_data)
            ik_achievable[i] = fk_data.site_xpos[fk_site_id].copy()

        # Restore initial state
        fk_data.qpos[:] = initial_qpos
        fk_data.qvel[:] = initial_qvel
        mujoco.mj_forward(fk_model, fk_data)

        logger.info(
            "Loaded IK-achievable positions from reference with interpolation "
            "(skipped IK computation)."
        )
        return ik_achievable

    def compute_from_recording(
        self,
        model: mujoco.MjModel,
        arrays: RecordingArrays,
        frame_indices: Optional[NDArray[np.integer]] = None,
        metadata: Optional[dict] = None,
    ) -> MetricResult:
        """Compute IK-achievable tracking error from recorded arrays.

        If reference_path was provided at initialization, loads IK-achievable
        positions from the reference file (much faster). Otherwise, computes
        IK for each frame.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with site_xpos and target_site_positions.
            frame_indices: Optional frame indices to evaluate.
            metadata: Recording metadata containing IK parameters.

        Returns:
            MetricResult with error statistics.
        """
        # Validate required arrays
        if arrays.site_xpos is None:
            return MetricResult(
                name=self.name,
                value={"error": "site_xpos not recorded"},
                units=self.units,
                description=self.description,
            )

        if arrays.target_site_positions is None:
            return MetricResult(
                name=self.name,
                value={"error": "target_site_positions not recorded"},
                units=self.units,
                description=self.description,
            )

        # Get target and actual positions
        if frame_indices is not None:
            target_positions = arrays.target_site_positions[frame_indices, :]
            site_positions = arrays.site_xpos[frame_indices, self.site_id, :]
        else:
            target_positions = arrays.target_site_positions
            site_positions = arrays.site_xpos[:, self.site_id, :]

        n_frames = len(target_positions)

        # Try to load IK-achievable positions from reference file first
        ik_achievable = self._load_ik_achievable_from_reference(
            n_frames, frame_indices, metadata
        )
        computation_mode = "reference_loaded"

        if ik_achievable is None:
            # No reference file provided or loading failed - compute IK
            # Extract IK parameters from metadata
            ref_metadata = {}
            if metadata is not None:
                ref_metadata = metadata.get("reference", {}).get("metadata", {})

            ik_tolerance = ref_metadata.get("ik_tolerance", 1e-4)
            ik_max_iterations = ref_metadata.get("ik_max_iterations", 500)
            # ik_damping is not stored in metadata - use override or default
            ik_damping = self._ik_damping_override or 1e-4

            logger.info(
                f"Computing IK-achievable positions with: "
                f"tolerance={ik_tolerance}, max_iter={ik_max_iterations}, damping={ik_damping}"
            )

            # Compute IK-achievable positions
            ik_achievable = self._compute_ik_achievable_positions(
                target_positions, ik_tolerance, ik_max_iterations, ik_damping
            )
            computation_mode = "ik_recomputed"

        # Ensure frame counts match
        if len(ik_achievable) != len(site_positions):
            logger.warning(
                f"IK-achievable has {len(ik_achievable)} frames but site_positions has "
                f"{len(site_positions)}. Using minimum."
            )
            min_len = min(len(ik_achievable), len(site_positions), len(target_positions))
            ik_achievable = ik_achievable[:min_len]
            site_positions = site_positions[:min_len]
            target_positions = target_positions[:min_len]

        # Compute errors against IK-achievable positions
        errors = np.linalg.norm(ik_achievable - site_positions, axis=-1)
        errors_scaled = errors * self._length_unit.factor
        unit = self._length_unit.symbol

        # Also compute kinematic limitation error (target vs IK-achievable)
        kinematic_errors = np.linalg.norm(target_positions - ik_achievable, axis=-1)
        kinematic_errors_scaled = kinematic_errors * self._length_unit.factor

        return MetricResult(
            name=self.name,
            value={
                # Controller/dynamics error (IK-achievable vs actual)
                f"max_error_{unit}": float(np.max(errors_scaled)),
                f"mean_error_{unit}": float(np.mean(errors_scaled)),
                f"std_error_{unit}": float(np.std(errors_scaled)),
                f"p95_error_{unit}": float(np.percentile(errors_scaled, 95)),
                f"p99_error_{unit}": float(np.percentile(errors_scaled, 99)),
                # Kinematic limitation error (target vs IK-achievable)
                f"kinematic_max_error_{unit}": float(np.max(kinematic_errors_scaled)),
                f"kinematic_mean_error_{unit}": float(np.mean(kinematic_errors_scaled)),
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_samples": len(errors_scaled),
                "site_name": self.site_name,
                "fk_model_path": self._fk_model_path,
                "reference_path": self._reference_path,
                "computation_mode": computation_mode,
            },
        )


class JawVelocityMetric(BaseMetric):
    """Movement velocity metric.

    Measures velocities during movement. Supports flexible joint selection via JointFilter.

    Example (offline - preferred):
        metric = JawVelocityMetric(model, data, joint_filter=JointFilter.all())
        result = metric.compute_from_recording(model, arrays)

    Example (online - instantaneous):
        result = metric.compute()  # Current velocities
    """

    name = "jaw_velocity"
    description = "Movement velocities"
    units = "rad/s"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        joint_filter: Optional[JointFilter] = None,
    ):
        """Initialize velocity metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            joint_filter: JointFilter for flexible joint selection.
                          If None, defaults to all joints.
        """
        self.model = model
        self.data = data

        # Resolve joints
        if joint_filter is not None:
            self.joint_filter = joint_filter
        else:
            self.joint_filter = JointFilter.all()

        self.joint_ids, self.joint_names, self.qpos_indices = (
            self.joint_filter.get_matching_joints(model)
        )

        # Get qvel indices
        self.qvel_indices = [model.jnt_dofadr[jid] for jid in self.joint_ids]

    def compute(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        **kwargs,
    ) -> MetricResult:
        """Compute instantaneous velocity values.

        Args:
            model: MuJoCo model (optional).
            data: MuJoCo data (optional, uses self.data if not provided).

        Returns:
            MetricResult with current velocities.
        """
        data = data or self.data

        if not self.qvel_indices:
            return MetricResult(
                name=self.name,
                value={"error": "No joints matched filter"},
                units=self.units,
                description=self.description,
            )

        velocities = np.array([data.qvel[i] for i in self.qvel_indices])

        return MetricResult(
            name=self.name,
            value={
                "max_velocity": float(np.max(np.abs(velocities))),
                "per_joint_velocity": {
                    name: float(velocities[i])
                    for i, name in enumerate(self.joint_names)
                },
            },
            units=self.units,
            description=self.description,
        )

    def compute_from_recording(
        self,
        model: mujoco.MjModel,
        arrays: RecordingArrays,
        frame_indices: Optional[NDArray[np.integer]] = None,
    ) -> MetricResult:
        """Compute velocity statistics from recorded arrays (vectorized).

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with qvel.
            frame_indices: Optional frame indices to evaluate.

        Returns:
            MetricResult with velocity statistics.
        """
        if arrays.qvel is None or len(arrays.qvel) == 0:
            return MetricResult(
                name=self.name,
                value={"error": "qvel not recorded"},
                units=self.units,
                description=self.description,
            )

        # Get frame range
        if frame_indices is not None:
            qvel = arrays.qvel[frame_indices]
        else:
            qvel = arrays.qvel

        if not self.qvel_indices:
            return MetricResult(
                name=self.name,
                value={"error": "No joints matched filter"},
                units=self.units,
                description=self.description,
            )

        # Extract joint velocities: (num_frames, num_joints)
        joint_qvel = qvel[:, self.qvel_indices]

        # Compute statistics
        max_vel_per_joint = np.max(np.abs(joint_qvel), axis=0)
        mean_vel_per_joint = np.mean(np.abs(joint_qvel), axis=0)

        return MetricResult(
            name=self.name,
            value={
                "max_velocity": float(np.max(max_vel_per_joint)),
                "mean_velocity": float(np.mean(mean_vel_per_joint)),
                "per_joint_max_velocity": {
                    name: float(max_vel_per_joint[i])
                    for i, name in enumerate(self.joint_names)
                },
                "per_joint_mean_velocity": {
                    name: float(mean_vel_per_joint[i])
                    for i, name in enumerate(self.joint_names)
                },
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_frames": len(qvel),
                "joint_names": self.joint_names,
                "computation_mode": "vectorized",
            },
        )
