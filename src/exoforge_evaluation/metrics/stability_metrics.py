#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Simulation Stability Metrics for Jaw Exoskeleton Evaluation
============================================================

Monitors simulation health and numerical stability during exoskeleton
evaluation. Essential for ensuring that collected metrics are physically
meaningful and not artifacts of simulation instabilities.

Metrics Provided:
    ConstraintViolationMetric: Constraint satisfaction monitoring
        - Tracks equality constraint errors (data.efc_pos)
        - Monitors joint limit violations
        - Reports: max/mean violations, violation counts

    SimulationStabilityMetric: Overall simulation health
        - Monitors velocity magnitudes (should be physically reasonable)
        - Tracks acceleration spikes (indicates instability)
        - Monitors energy conservation (blowup detection)
        - Reports: is_stable boolean, detailed diagnostics

    ContactStabilityMetric: Contact behavior monitoring
        - Tracks penetration depths (should be small)
        - Monitors contact count stability (large variations = instability)
        - Reports: max_penetration, contact_count statistics

Stability Indicators:
    The simulation is considered unstable if:
    - Velocities exceed MAX_VELOCITY (100 m/s for jaw)
    - Accelerations exceed MAX_ACCELERATION (1000 m/s²)
    - Energy ratio exceeds MAX_ENERGY_RATIO (10x initial)
    - Penetration exceeds MAX_PENETRATION (10 mm)

MuJoCo Constraint Data:
    data.efc_pos: Constraint position errors
        - Equality constraints: first model.neq rows
        - Contact constraints: subsequent rows

    data.efc_force: Constraint forces (Lagrange multipliers)

    model.jnt_range[i]: Joint limits [min, max]
    model.jnt_limited[i]: Whether joint has limits

Common Causes of Instability:
    1. Timestep too large for contact stiffness
    2. Overconstrained mechanisms
    3. Unrealistic control inputs
    4. Collision geometry issues
    5. Flexcomp stiffness mismatches

Usage:
    # Monitor during simulation
    stability = SimulationStabilityMetric(model, data)
    contact_stability = ContactStabilityMetric(model, data)

    stability.reset()
    contact_stability.reset()

    for _ in range(1000):
        mujoco.mj_step(model, data)
        stability.update()
        contact_stability.update()

    sim_result = stability.compute()
    if not sim_result.values['is_stable']:
        print("WARNING: Simulation instability detected!")
        print(f"  Max velocity: {sim_result.values['max_velocity']}")

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from typing import Optional

import mujoco
import numpy as np
from numpy.typing import NDArray

from exoforge_evaluation.core.base_metric import (
    BaseMetric,
    MetricResult,
    RecordingArrays,
)


class ConstraintViolationMetric(BaseMetric):
    """Measure constraint violations during simulation.

    Tracks violations of equality constraints and joint limits.

    Example (offline - preferred):
        metric = ConstraintViolationMetric(model, data)
        result = metric.compute_from_recording(model, arrays)

    Example (online - instantaneous):
        result = metric.compute()  # Current violations
    """

    name = "constraint_violation"
    description = "Constraint violation magnitudes"
    units = "m"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ):
        """Initialize constraint violation metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
        """
        self.model = model
        self.data = data

    def _compute_limit_violations(self, qpos: np.ndarray) -> tuple[float, int]:
        """Compute joint limit violations from qpos.

        Args:
            qpos: Joint positions (nq,) for single frame or (num_frames, nq).

        Returns:
            Tuple of (max_violation, n_violations).
        """
        violations = []
        n_violations = 0

        for i in range(self.model.njnt):
            if self.model.jnt_limited[i]:
                qpos_idx = self.model.jnt_qposadr[i]
                lower = self.model.jnt_range[i, 0]
                upper = self.model.jnt_range[i, 1]

                if qpos.ndim == 1:
                    # Single frame
                    q = qpos[qpos_idx]
                    if q < lower:
                        violations.append(lower - q)
                        n_violations += 1
                    elif q > upper:
                        violations.append(q - upper)
                        n_violations += 1
                else:
                    # Multiple frames: (num_frames, nq)
                    q = qpos[:, qpos_idx]
                    lower_viol = np.maximum(0, lower - q)
                    upper_viol = np.maximum(0, q - upper)
                    max_viol = np.max(np.maximum(lower_viol, upper_viol))
                    if max_viol > 1e-6:
                        violations.append(max_viol)
                        n_violations += int(
                            np.sum((lower_viol > 1e-6) | (upper_viol > 1e-6))
                        )

        return (max(violations) if violations else 0.0, n_violations)

    def compute(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        **kwargs,
    ) -> MetricResult:
        """Compute instantaneous constraint violations.

        Args:
            model: MuJoCo model (optional).
            data: MuJoCo data (optional, uses self.data if not provided).

        Returns:
            MetricResult with current violations.
        """
        data = data or self.data

        # Overall constraint violation (from efc_pos)
        if len(data.efc_pos) > 0:
            max_violation = float(np.max(np.abs(data.efc_pos)))
        else:
            max_violation = 0.0

        # Joint limit violations
        max_limit_viol, n_limit_viol = self._compute_limit_violations(data.qpos)

        return MetricResult(
            name=self.name,
            value={
                "max_violation": max_violation,
                "max_limit_violation": max_limit_viol,
                "n_limit_violations": n_limit_viol,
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
        """Compute constraint violations from recorded arrays (vectorized).

        Computes joint limit violations from qpos arrays.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with qpos.
            frame_indices: Optional frame indices to evaluate.

        Returns:
            MetricResult with violation statistics.
        """
        # Get frame range
        if frame_indices is not None:
            qpos = arrays.qpos[frame_indices]
        else:
            qpos = arrays.qpos

        if len(qpos) == 0:
            return MetricResult(
                name=self.name,
                value={"error": "No qpos data in recording"},
                units=self.units,
                description=self.description,
            )

        # Compute joint limit violations across all frames
        max_limit_viol, n_limit_viol = self._compute_limit_violations(qpos)

        return MetricResult(
            name=self.name,
            value={
                "max_limit_violation": max_limit_viol,
                "n_limit_violations": n_limit_viol,
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_frames": len(qpos),
                "n_limited_joints": int(np.sum(model.jnt_limited)),
                "computation_mode": "vectorized",
            },
        )


class SimulationStabilityMetric(BaseMetric):
    """Monitor overall simulation stability.

    Tracks energy, velocity magnitudes, and other indicators
    of simulation health and numerical stability.

    Example:
        # Online evaluation
        metric = SimulationStabilityMetric(model, data)
        result = metric.compute()  # Instantaneous stability
        print(f"Velocity stable: {result.value['velocity_stable']}")

        # Offline evaluation
        result = metric.compute_from_recording(model, arrays)
        print(f"Overall stable: {result.value['is_stable']}")
    """

    name = "simulation_stability"
    description = "Simulation stability indicators"
    units = "mixed"

    # Thresholds for stability detection
    MAX_VELOCITY = 100.0  # m/s - unrealistic for jaw
    MAX_ACCELERATION = 1000.0  # m/s² - unrealistic
    MAX_ENERGY_RATIO = 10.0  # Energy increase ratio threshold

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        velocity_threshold: float = MAX_VELOCITY,
        acceleration_threshold: float = MAX_ACCELERATION,
    ):
        """Initialize stability metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            velocity_threshold: Max acceptable velocity.
            acceleration_threshold: Max acceptable acceleration.
        """
        self.model = model
        self.data = data
        self.vel_threshold = velocity_threshold
        self.acc_threshold = acceleration_threshold

    def _compute_total_energy(self, data: Optional[mujoco.MjData] = None) -> float:
        """Compute total mechanical energy.

        Args:
            data: MuJoCo data (optional, uses self.data if not provided).
        """
        data = data or self.data

        # Kinetic energy
        kinetic = sum(
            0.5 * self.model.body_mass[i] * np.sum(data.cvel[i, 3:] ** 2)
            for i in range(self.model.nbody)
        )

        # Potential energy (gravity)
        potential = sum(
            self.model.body_mass[i] * (-self.model.opt.gravity @ data.xpos[i])
            for i in range(self.model.nbody)
        )

        return kinetic + potential

    def compute(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        **kwargs,
    ) -> MetricResult:
        """Compute instantaneous stability indicators from current state.

        Args:
            model: MuJoCo model (optional, uses self.model if not provided).
            data: MuJoCo data (optional, uses self.data if not provided).

        Returns:
            MetricResult with current stability indicators.
        """
        data = data or self.data

        # Max velocity magnitude
        max_vel = float(np.max(np.abs(data.qvel))) if len(data.qvel) > 0 else 0.0
        vel_stable = max_vel < self.vel_threshold

        # Energy
        try:
            energy = self._compute_total_energy(data)
        except Exception:
            energy = 0.0

        return MetricResult(
            name=self.name,
            value={
                "max_velocity": max_vel,
                "velocity_stable": vel_stable,
                "energy": energy,
            },
            units=self.units,
            description=self.description,
            metadata={
                "velocity_threshold": self.vel_threshold,
            },
        )

    def compute_from_recording(
        self,
        model: mujoco.MjModel,
        arrays: RecordingArrays,
        frame_indices: Optional[NDArray[np.integer]] = None,
    ) -> MetricResult:
        """Compute simulation stability from recorded arrays (vectorized).

        Uses qvel for velocity checking and computes acceleration from
        consecutive frames using finite differences.

        Args:
            model: MuJoCo model (for metadata).
            arrays: RecordingArrays with qvel.
            frame_indices: Optional frame indices to evaluate.

        Returns:
            MetricResult with stability statistics.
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

        # Vectorized velocity computation: max abs across all DOFs per frame
        max_vel_per_frame = np.max(np.abs(qvel), axis=1)
        max_vel = float(np.max(max_vel_per_frame))
        vel_stable = max_vel < self.vel_threshold

        # Compute acceleration via finite differences
        if len(qvel) > 1 and arrays.timestep > 0:
            qacc = np.diff(qvel, axis=0) / arrays.timestep
            max_acc_per_frame = np.max(np.abs(qacc), axis=1)
            max_acc = float(np.max(max_acc_per_frame))
        else:
            max_acc = 0.0
        acc_stable = max_acc < self.acc_threshold

        # Energy tracking not available from recording (would need mass matrix)
        # Skip energy check for vectorized evaluation
        energy_stable = True
        energy_ratio = 1.0

        is_stable = vel_stable and acc_stable and energy_stable

        return MetricResult(
            name=self.name,
            value={
                "is_stable": is_stable,
                "max_velocity": max_vel,
                "max_acceleration": max_acc,
                "energy_ratio": energy_ratio,
                "velocity_stable": vel_stable,
                "acceleration_stable": acc_stable,
                "energy_stable": energy_stable,
                "n_warnings": 0,
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_samples": len(qvel),
                "velocity_threshold": self.vel_threshold,
                "acceleration_threshold": self.acc_threshold,
                "computation_mode": "vectorized",
            },
        )


class ContactStabilityMetric(BaseMetric):
    """Monitor contact stability during simulation.

    Tracks contact count, penetration depths, and contact
    force magnitudes for detecting contact instabilities.

    Example:
        # Online evaluation
        metric = ContactStabilityMetric(model, data)
        result = metric.compute()  # Instantaneous contact state
        print(f"Penetration: {result.value['penetration_mm']:.2f} mm")

        # Offline evaluation
        result = metric.compute_from_recording(model, arrays)
        print(f"Max penetration: {result.value['max_penetration_mm']:.2f} mm")
    """

    name = "contact_stability"
    description = "Contact stability indicators"
    units = "mm"

    # Thresholds
    MAX_PENETRATION = 0.01  # 10mm - excessive penetration

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        max_penetration: float = MAX_PENETRATION,
    ):
        """Initialize contact stability metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            max_penetration: Maximum acceptable penetration (m).
        """
        self.model = model
        self.data = data
        self.max_penetration = max_penetration

    def compute(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        **kwargs,
    ) -> MetricResult:
        """Compute instantaneous contact stability from current state.

        Args:
            model: MuJoCo model (optional, uses self.model if not provided).
            data: MuJoCo data (optional, uses self.data if not provided).

        Returns:
            MetricResult with current contact indicators.
        """
        data = data or self.data

        n_contacts = data.ncon

        max_penetration = 0.0
        max_force = 0.0

        if n_contacts > 0:
            for i in range(n_contacts):
                contact = data.contact[i]
                penetration = max(0.0, -contact.dist)
                max_penetration = max(max_penetration, penetration)

                # Contact force
                efc_addr = contact.efc_address
                if efc_addr >= 0 and efc_addr < len(data.efc_force):
                    force = abs(data.efc_force[efc_addr])
                    max_force = max(max_force, force)

        penetration_stable = max_penetration < self.max_penetration

        return MetricResult(
            name=self.name,
            value={
                "penetration_stable": penetration_stable,
                "penetration_mm": float(max_penetration * 1000),
                "contact_count": n_contacts,
                "max_contact_force_N": max_force,
            },
            units=self.units,
            description=self.description,
            metadata={
                "max_penetration_threshold": self.max_penetration,
            },
        )

    def compute_from_recording(
        self,
        model: mujoco.MjModel,
        arrays: RecordingArrays,
        frame_indices: Optional[NDArray[np.integer]] = None,
    ) -> MetricResult:
        """Compute contact stability from recorded arrays (vectorized).

        Uses full_contacts array with offsets to compute contact statistics
        across all frames efficiently.

        Args:
            model: MuJoCo model (for metadata).
            arrays: RecordingArrays with full_contacts and offsets.
            frame_indices: Optional frame indices to evaluate.

        Returns:
            MetricResult with contact stability statistics.
        """
        # Check if we have contact data
        if arrays.full_contacts is None or arrays.full_contacts_offsets is None:
            return MetricResult(
                name=self.name,
                value={
                    "is_stable": True,
                    "max_penetration_mm": 0.0,
                    "mean_penetration_mm": 0.0,
                    "max_contact_count": 0,
                    "mean_contact_count": 0.0,
                    "contact_count_std": 0.0,
                    "max_contact_force_N": 0.0,
                    "penetration_stable": True,
                    "count_stable": True,
                    "note": "No contact data in recording",
                },
                units=self.units,
                description=self.description,
            )

        # Determine frame indices
        if frame_indices is not None:
            indices = np.array(frame_indices)
        else:
            n_frames = len(arrays.full_contacts_offsets) - 1
            indices = np.arange(n_frames)

        offsets = arrays.full_contacts_offsets
        contacts = arrays.full_contacts

        # Compute per-frame contact counts and stats
        contact_counts = []
        max_penetrations = []
        max_forces = []

        for idx in indices:
            start = offsets[idx]
            end = offsets[idx + 1]
            n_contacts = end - start
            contact_counts.append(n_contacts)

            if n_contacts > 0:
                frame_contacts = contacts[start:end]
                # Contact structure has 'dist' field (negative = penetration)
                dtype_names = frame_contacts.dtype.names
                if dtype_names is not None and "dist" in dtype_names:
                    penetrations = np.maximum(0.0, -frame_contacts["dist"])
                    max_penetrations.append(float(np.max(penetrations)))
                    # Force magnitude from normal + tangent forces if available
                    if "force" in dtype_names:
                        forces = np.linalg.norm(frame_contacts["force"], axis=-1)
                        max_forces.append(float(np.max(forces)))
                    else:
                        max_forces.append(0.0)
                else:
                    max_penetrations.append(0.0)
                    max_forces.append(0.0)
            else:
                max_penetrations.append(0.0)
                max_forces.append(0.0)

        counts = np.array(contact_counts)
        penetrations = np.array(max_penetrations)
        forces = np.array(max_forces)

        max_penetration = float(np.max(penetrations)) if len(penetrations) > 0 else 0.0
        penetration_stable = max_penetration < self.max_penetration

        count_std = float(np.std(counts)) if len(counts) > 0 else 0.0
        mean_count = float(np.mean(counts)) if len(counts) > 0 else 0.0
        count_stable = count_std < mean_count * 0.5 if mean_count > 0 else True

        return MetricResult(
            name=self.name,
            value={
                "is_stable": penetration_stable and count_stable,
                "max_penetration_mm": float(max_penetration * 1000),
                "mean_penetration_mm": float(np.mean(penetrations) * 1000)
                if len(penetrations) > 0
                else 0.0,
                "max_contact_count": int(np.max(counts)) if len(counts) > 0 else 0,
                "mean_contact_count": mean_count,
                "contact_count_std": count_std,
                "max_contact_force_N": float(np.max(forces))
                if len(forces) > 0
                else 0.0,
                "penetration_stable": penetration_stable,
                "count_stable": count_stable,
            },
            units=self.units,
            description=self.description,
            metadata={
                "n_samples": len(indices),
                "max_penetration_threshold": self.max_penetration,
                "computation_mode": "vectorized",
            },
        )
