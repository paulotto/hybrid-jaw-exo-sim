#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Actuation Metrics for Exoskeleton Evaluation
=============================================

Evaluates actuator performance for exoskeleton designs. Supports flexible
actuator selection via modular filter system for various actuator
configurations (cable-driven, pneumatic, motor, etc.).

Modular Filter System:
    ActuatorFilter: Flexible actuator selection for arbitrary models
        - ActuatorFilterType.NAMES: Filter by exact actuator names
        - ActuatorFilterType.PREFIX: Filter by name prefix
        - ActuatorFilterType.TYPE: Filter by transmission type
        - ActuatorFilterType.ALL: Match all actuators in model

    Factory methods:
        - ActuatorFilter.from_names(["motor_1", "motor_2"])
        - ActuatorFilter.from_prefix("arm_")
        - ActuatorFilter.tendons_only()
        - ActuatorFilter.joints_only()
        - ActuatorFilter.all()

Metrics Provided:
    ActuatorForceMetric: Force/torque requirements
        - Uses ActuatorFilter for flexible actuator selection
        - Tracks data.actuator_force during trajectory
        - Reports: max/mean force per actuator

    ActuatorPowerMetric: Power consumption estimation
        - Computes P = F × v from force and velocity
        - Integrates for total energy expenditure

    ActuatorEfficiencyMetric: Efficiency estimation
        - Compares useful work to input energy
        - Requires actuator model for accurate computation

MuJoCo Actuator Data:
    model.nu: Number of actuators
    model.actuator_forcerange: Force limits [min, max]
    model.actuator_ctrlrange: Control input limits
    model.actuator_trntype: Transmission types
        - 0 = joint, 1 = tendon, 2 = site, 3 = body, etc.

    data.ctrl: (nu,) control inputs
    data.actuator_force: (nu,) actuator forces/torques
    data.actuator_velocity: (nu,) actuator velocities
    data.actuator_length: (nu,) actuator lengths (for tendons)

Usage:
    # Online evaluation - instantaneous force
    force_metric = ActuatorForceMetric(
        model, data, actuator_filter=ActuatorFilter.tendons_only()
    )
    result = force_metric.compute()

    # Offline evaluation - aggregate from recording
    result = force_metric.compute_from_recording(model, arrays)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import mujoco
import numpy as np
from numpy.typing import NDArray

from exoforge_control.model_names import find_name
from exoforge_evaluation.core.base_metric import (
    BaseMetric,
    MetricResult,
    RecordingArrays,
)


class ActuatorFilterType(Enum):
    """Types of actuator filtering criteria."""

    NAMES = "names"  # Filter by exact names
    PREFIX = "prefix"  # Filter by name prefix
    TYPE = "type"  # Filter by actuator transmission type
    ALL = "all"  # Match all actuators


@dataclass
class ActuatorFilter:
    """Configurable filter for selecting actuators.

    Supports filtering by exact names, prefixes, or actuator types.

    Attributes:
        filter_type: Type of filtering (NAMES, PREFIX, TYPE, ALL).
        names: Exact actuator names to match.
        prefixes: Name prefixes to match.
        trntype: MuJoCo transmission types to match (0=joint, 1=tendon, etc.).

    Example:
        # Match specific actuators
        filter = ActuatorFilter.from_names(["motor_1", "motor_2"])

        # Match all tendon actuators
        filter = ActuatorFilter.from_type(trntype=1)  # tendon

        # Match actuators by prefix
        filter = ActuatorFilter.from_prefix("arm_")
    """

    filter_type: ActuatorFilterType = ActuatorFilterType.NAMES
    names: list[str] = field(default_factory=list)
    prefixes: list[str] = field(default_factory=list)
    trntypes: list[int] = field(default_factory=list)

    def get_matching_actuators(
        self, model: mujoco.MjModel
    ) -> tuple[list[int], list[str]]:
        """Get all actuators matching this filter.

        Args:
            model: MuJoCo model.

        Returns:
            Tuple of (actuator_ids, actuator_names).
        """
        actuator_ids = []
        actuator_names = []

        # Exact names, or their "_"-prefixed / unprefixed variant
        wanted_names = {
            resolved
            for n in self.names
            if (resolved := find_name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n))
        }

        for aid in range(model.nu):
            name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
                or f"actuator_{aid}"
            )
            trntype = model.actuator_trntype[aid]

            matched = False

            if self.filter_type == ActuatorFilterType.ALL:
                matched = True
            elif self.filter_type == ActuatorFilterType.NAMES:
                if name in wanted_names:
                    matched = True
            elif self.filter_type == ActuatorFilterType.PREFIX:
                for prefix in self.prefixes:
                    if name.startswith(prefix) or prefix.lower() in name.lower():
                        matched = True
                        break
            elif self.filter_type == ActuatorFilterType.TYPE:
                if trntype in self.trntypes:
                    matched = True

            if matched:
                actuator_ids.append(aid)
                actuator_names.append(name)

        return actuator_ids, actuator_names

    @classmethod
    def from_names(cls, names: list[str]) -> "ActuatorFilter":
        """Create filter matching specific actuator names."""
        return cls(filter_type=ActuatorFilterType.NAMES, names=names)

    @classmethod
    def from_prefix(cls, prefix: str) -> "ActuatorFilter":
        """Create filter matching actuators by name prefix."""
        return cls(filter_type=ActuatorFilterType.PREFIX, prefixes=[prefix])

    @classmethod
    def from_type(cls, trntype: int) -> "ActuatorFilter":
        """Create filter matching actuators by transmission type.

        Transmission types:
            0 = joint, 1 = tendon, 2 = site, 3 = body, etc.
        """
        return cls(filter_type=ActuatorFilterType.TYPE, trntypes=[trntype])

    @classmethod
    def all(cls) -> "ActuatorFilter":
        """Create filter matching all actuators."""
        return cls(filter_type=ActuatorFilterType.ALL)

    @classmethod
    def tendons_only(cls) -> "ActuatorFilter":
        """Create filter matching only tendon actuators."""
        return cls(filter_type=ActuatorFilterType.TYPE, trntypes=[1])

    @classmethod
    def joints_only(cls) -> "ActuatorFilter":
        """Create filter matching only joint actuators."""
        return cls(filter_type=ActuatorFilterType.TYPE, trntypes=[0])


class ActuatorForceMetric(BaseMetric):
    """Measure actuator forces during movement.

    Tracks forces required by actuators to achieve desired motions.
    Supports flexible actuator selection via ActuatorFilter.

    Example (by names):
        metric = ActuatorForceMetric(
            model, data, actuator_filter=ActuatorFilter.from_names(["motor_1"])
        )

    Example (with filter):
        # Track all tendon actuators
        metric = ActuatorForceMetric(
            model, data,
            actuator_filter=ActuatorFilter.tendons_only()
        )

    Example (by prefix):
        metric = ActuatorForceMetric(
            model, data,
            actuator_filter=ActuatorFilter.from_prefix("arm_")
        )
    """

    _default_name: str = "actuator_force"
    description = "Actuator force requirements"
    units = "N"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        actuator_filter: Optional[ActuatorFilter] = None,
        display_name: Optional[str] = None,
    ):
        """Initialize actuator force metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            actuator_filter: ActuatorFilter for flexible actuator selection.
                             If None, defaults to all actuators.
            display_name: Optional custom display name for this metric instance.
                         Useful when creating multiple instances for different
                         actuator groups (e.g., "actuator_force_motors").
        """
        self.model = model
        self.data = data
        self._display_name = display_name

        # Resolve actuators to monitor
        if actuator_filter is not None:
            self.actuator_filter = actuator_filter
        else:
            # Default: all actuators
            self.actuator_filter = ActuatorFilter.all()

        self.actuator_ids, self.actuator_names = (
            self.actuator_filter.get_matching_actuators(model)
        )

    @property
    def name(self) -> str:
        """Return display name if set, otherwise default name."""
        return self._display_name or self._default_name

    def compute(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        **kwargs,
    ) -> MetricResult:
        """Compute instantaneous actuator force metrics from current state.

        Args:
            model: MuJoCo model (optional, uses self.model if not provided).
            data: MuJoCo data (optional, uses self.data if not provided).

        Returns:
            MetricResult with current force values.
        """
        data = data or self.data

        if not self.actuator_ids:
            return MetricResult(
                name=self.name,
                value={"note": "No actuators matched filter"},
                units=self.units,
                description=self.description,
            )

        forces = data.actuator_force[self.actuator_ids]

        return MetricResult(
            name=self.name,
            value={
                "max_force_N": float(np.max(np.abs(forces))),
                "mean_force_N": float(np.mean(np.abs(forces))),
                "per_actuator_force": {
                    name: float(forces[i]) for i, name in enumerate(self.actuator_names)
                },
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_actuators": len(self.actuator_ids),
                "actuator_names": self.actuator_names,
            },
        )

    def compute_from_recording(
        self,
        model: mujoco.MjModel,
        arrays: RecordingArrays,
        frame_indices: Optional[NDArray[np.integer]] = None,
    ) -> MetricResult:
        """Compute actuator force metrics from recorded arrays (vectorized).

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with actuator_force.
            frame_indices: Optional frame indices to evaluate.

        Returns:
            MetricResult with force statistics.
        """
        if arrays.actuator_force is None:
            return MetricResult(
                name=self.name,
                value={"error": "actuator_force not recorded"},
                units=self.units,
                description=self.description,
            )

        # Get frame range
        if frame_indices is not None:
            forces = arrays.actuator_force[frame_indices][:, self.actuator_ids]
        else:
            forces = arrays.actuator_force[:, self.actuator_ids]

        # Vectorized computation
        abs_forces = np.abs(forces)
        return MetricResult(
            name=self.name,
            value={
                "max_force_N": float(np.max(abs_forces)),
                "mean_force_N": float(np.mean(abs_forces)),
                "std_force_N": float(np.std(abs_forces)),
                "p95_force_N": float(np.percentile(abs_forces, 95)),
                "p99_force_N": float(np.percentile(abs_forces, 99)),
                "per_actuator_max": {
                    name: float(np.max(np.abs(forces[:, i])))
                    for i, name in enumerate(self.actuator_names)
                    if i < forces.shape[1]
                },
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_actuators": len(self.actuator_ids),
                "n_samples": forces.shape[0],
                "actuator_names": self.actuator_names,
                "computation_mode": "vectorized",
            },
        )


class ActuatorPowerMetric(BaseMetric):
    """Estimate actuator power consumption.

    Computes power = force × velocity for energy analysis.
    Supports flexible actuator selection via ActuatorFilter.

    Example:
        # Online evaluation - instantaneous power
        metric = ActuatorPowerMetric(model, data)
        result = metric.compute()

        # Offline evaluation - power statistics from recording
        result = metric.compute_from_recording(model, arrays)
    """

    name = "actuator_power"
    description = "Actuator power consumption"
    units = "W"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        actuator_filter: Optional[ActuatorFilter] = None,
    ):
        """Initialize power metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            actuator_filter: ActuatorFilter for flexible actuator selection.
        """
        self.model = model
        self.data = data

        if actuator_filter is not None:
            self.actuator_filter = actuator_filter
            self.actuator_ids, self.actuator_names = (
                actuator_filter.get_matching_actuators(model)
            )
        else:
            self.actuator_filter = ActuatorFilter.all()
            self.actuator_ids = list(range(model.nu))
            self.actuator_names = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                or f"actuator_{i}"
                for i in self.actuator_ids
            ]

    def compute(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        **kwargs,
    ) -> MetricResult:
        """Compute instantaneous power consumption from current state.

        Args:
            model: MuJoCo model (optional, uses self.model if not provided).
            data: MuJoCo data (optional, uses self.data if not provided).

        Returns:
            MetricResult with current power values.
        """
        model = model or self.model
        data = data or self.data

        if model.nu == 0:
            return MetricResult(
                name=self.name,
                value={"note": "No actuators in model"},
                units=self.units,
                description=self.description,
            )

        # Power = force × velocity
        forces = data.actuator_force
        velocities = data.actuator_velocity
        power = float(np.sum(np.abs(forces * velocities)))

        return MetricResult(
            name=self.name,
            value={
                "power_W": power,
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_actuators": model.nu,
            },
        )

    def compute_from_recording(
        self,
        model: mujoco.MjModel,
        arrays: RecordingArrays,
        frame_indices: Optional[NDArray[np.integer]] = None,
    ) -> MetricResult:
        """Compute actuator power metrics from recorded arrays (vectorized).

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with actuator_force and actuator_velocity.
            frame_indices: Optional frame indices to evaluate.

        Returns:
            MetricResult with power statistics.
        """
        if arrays.actuator_force is None or arrays.actuator_velocity is None:
            return MetricResult(
                name=self.name,
                value={"error": "actuator_force or actuator_velocity not recorded"},
                units=self.units,
                description=self.description,
            )

        # Get frame range
        if frame_indices is not None:
            forces = arrays.actuator_force[frame_indices]
            velocities = arrays.actuator_velocity[frame_indices]
        else:
            forces = arrays.actuator_force
            velocities = arrays.actuator_velocity

        # Vectorized power computation: (num_frames,)
        # Power = sum(|force * velocity|) for each frame
        power_per_frame = np.sum(np.abs(forces * velocities), axis=1)

        return MetricResult(
            name=self.name,
            value={
                "max_power_W": float(np.max(power_per_frame)),
                "mean_power_W": float(np.mean(power_per_frame)),
                "total_energy_J": float(np.sum(power_per_frame) * arrays.timestep),
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_samples": len(power_per_frame),
                "computation_mode": "vectorized",
            },
        )


class ActuatorEfficiencyMetric(BaseMetric):
    """Estimate actuator efficiency.

    Compares useful work output to input energy.

    Note: Stub implementation - to be expanded.
    """

    name = "actuator_efficiency"
    description = "Actuator efficiency estimate"
    units = "%"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ):
        """Initialize efficiency metric."""
        self.model = model
        self.data = data

    def compute(self, **kwargs) -> MetricResult:
        """Compute efficiency metrics.

        Note: Stub - returns placeholder values.
        """
        return MetricResult(
            name=self.name,
            value={
                "efficiency_percent": 0.0,
                "note": "Stub implementation - to be expanded with actuator model",
            },
            units=self.units,
            description=self.description,
        )

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute efficiency from recorded arrays.

        Note: Stub - returns placeholder values.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with actuator data.

        Returns:
            MetricResult with efficiency (stub values).
        """
        return MetricResult(
            name=self.name,
            value={
                "efficiency_percent": 0.0,
                "note": "Stub implementation - to be expanded with actuator model",
            },
            units=self.units,
            description=self.description,
            metadata={
                "mode": "vectorized",
                "frames": arrays.num_frames,
            },
        )
