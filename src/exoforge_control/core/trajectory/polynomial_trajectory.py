# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Polynomial Trajectory Generators.

Provides trajectory generators using polynomial interpolation
between waypoints with specified boundary conditions.
"""

from typing import Optional

import numpy as np

from exoforge_control.core.trajectory.trajectory_generator_abc import (
    TrajectoryGenerator,
    TrajectoryPoint,
    TrajectorySequence,
)


class PolynomialTrajectory(TrajectoryGenerator):
    """
    Polynomial trajectory using quintic interpolation.

    Generates smooth point-to-point trajectories using 5th order polynomial
    interpolation with specified boundary conditions (position, velocity,
    and optionally acceleration).

    Properties:
    - C2 continuous (smooth acceleration)
    - Zero acceleration at boundaries (by default)
    - Guaranteed to pass through start/end positions
    - Guaranteed to match start/end velocities

    Example:
        >>> traj = PolynomialTrajectory(
        ...     start_position=np.array([0, 0]),
        ...     end_position=np.array([1, 1]),
        ...     duration=2.0,
        ... )
        >>> point = traj.evaluate(1.0)
        >>> print(point.position, point.velocity, point.acceleration)
    """

    def __init__(
        self,
        start_position: np.ndarray,
        end_position: np.ndarray,
        duration: float,
        start_velocity: Optional[np.ndarray] = None,
        end_velocity: Optional[np.ndarray] = None,
        t_start: float = 0.0,
    ):
        """
        Initialize quintic polynomial trajectory.

        Args:
            start_position: Starting position (num_dofs,).
            end_position: Ending position (num_dofs,).
            duration: Duration of trajectory.
            start_velocity: Starting velocity (default: zero).
            end_velocity: Ending velocity (default: zero).
            t_start: Start time of trajectory (default: 0).
        """
        self._start_pos = np.asarray(start_position)
        self._end_pos = np.asarray(end_position)
        self._duration = float(duration)
        self._t_start = float(t_start)
        self._num_dofs = len(self._start_pos)

        self._start_vel = (
            np.asarray(start_velocity)
            if start_velocity is not None
            else np.zeros(self._num_dofs)
        )
        self._end_vel = (
            np.asarray(end_velocity)
            if end_velocity is not None
            else np.zeros(self._num_dofs)
        )

        # Precompute polynomial coefficients for each DOF
        # p(s) = a0 + a1*s + a2*s^2 + a3*s^3 + a4*s^4 + a5*s^5
        # where s = (t - t_start) / duration is normalized time [0, 1]
        self._coeffs = self._compute_coefficients()

    def _compute_coefficients(self) -> np.ndarray:
        """
        Compute quintic polynomial coefficients.

        Uses normalized time s ∈ [0, 1] for numerical stability.
        Coefficients are scaled to account for duration.
        """
        T = self._duration
        coeffs = np.zeros((self._num_dofs, 6))

        for i in range(self._num_dofs):
            p0, pf = self._start_pos[i], self._end_pos[i]
            # Scale velocities by duration for normalized time
            v0, vf = self._start_vel[i] * T, self._end_vel[i] * T

            # Boundary conditions: p(0)=p0, p(1)=pf, p'(0)=v0, p'(1)=vf,
            # p''(0)=0, p''(1)=0 (zero acceleration at boundaries)
            coeffs[i, 0] = p0
            coeffs[i, 1] = v0
            coeffs[i, 2] = 0  # Zero start acceleration
            coeffs[i, 3] = 10 * (pf - p0) - 6 * v0 - 4 * vf
            coeffs[i, 4] = -15 * (pf - p0) + 8 * v0 + 7 * vf
            coeffs[i, 5] = 6 * (pf - p0) - 3 * v0 - 3 * vf

        return coeffs

    def evaluate(self, t: float) -> TrajectoryPoint:
        """
        Evaluate trajectory at time t.

        Args:
            t: Time to evaluate at.

        Returns:
            TrajectoryPoint with position, velocity, acceleration.
        """
        # Normalize time to [0, 1]
        s = np.clip((t - self._t_start) / self._duration, 0.0, 1.0)
        t_clamped = self._t_start + s * self._duration

        # Powers of s
        s2, s3, s4, s5 = s * s, s * s * s, s**4, s**5

        position = np.empty(self._num_dofs)
        velocity = np.empty(self._num_dofs)
        acceleration = np.empty(self._num_dofs)

        for i in range(self._num_dofs):
            c = self._coeffs[i]
            # Position: p(s)
            position[i] = (
                c[0] + c[1] * s + c[2] * s2 + c[3] * s3 + c[4] * s4 + c[5] * s5
            )
            # Velocity: dp/dt = (dp/ds) / T
            velocity[i] = (
                c[1] + 2 * c[2] * s + 3 * c[3] * s2 + 4 * c[4] * s3 + 5 * c[5] * s4
            ) / self._duration
            # Acceleration: d2p/dt2 = (d2p/ds2) / T^2
            acceleration[i] = (
                2 * c[2] + 6 * c[3] * s + 12 * c[4] * s2 + 20 * c[5] * s3
            ) / (self._duration * self._duration)

        return TrajectoryPoint(
            time=t_clamped,
            position=position,
            velocity=velocity,
            acceleration=acceleration,
        )

    def evaluate_batch(self, times: np.ndarray) -> TrajectorySequence:
        """
        Efficiently evaluate trajectory at multiple times (vectorized).

        Args:
            times: Array of times to evaluate at.

        Returns:
            TrajectorySequence with positions, velocities, accelerations.
        """
        times = np.asarray(times)
        n = len(times)

        # Normalize times to [0, 1]
        s = np.clip((times - self._t_start) / self._duration, 0.0, 1.0)

        # Powers of s (vectorized)
        s2 = s * s
        s3 = s2 * s
        s4 = s3 * s
        s5 = s4 * s

        positions = np.empty((n, self._num_dofs))
        velocities = np.empty((n, self._num_dofs))
        accelerations = np.empty((n, self._num_dofs))

        for i in range(self._num_dofs):
            c = self._coeffs[i]
            positions[:, i] = (
                c[0] + c[1] * s + c[2] * s2 + c[3] * s3 + c[4] * s4 + c[5] * s5
            )
            velocities[:, i] = (
                c[1] + 2 * c[2] * s + 3 * c[3] * s2 + 4 * c[4] * s3 + 5 * c[5] * s4
            ) / self._duration
            accelerations[:, i] = (
                2 * c[2] + 6 * c[3] * s + 12 * c[4] * s2 + 20 * c[5] * s3
            ) / (self._duration * self._duration)

        return TrajectorySequence(
            timestamps=times,
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
        )

    @property
    def duration(self) -> float:
        """Total duration of trajectory."""
        return self._duration

    @property
    def num_dofs(self) -> int:
        """Number of degrees of freedom."""
        return self._num_dofs

    @property
    def time_bounds(self) -> tuple[float, float]:
        """Start and end times of trajectory."""
        return (self._t_start, self._t_start + self._duration)


class ConstantTrajectory(TrajectoryGenerator):
    """
    Constant (stationary) trajectory at a fixed position.

    Useful for hold-position control or as a baseline trajectory.

    Example:
        >>> traj = ConstantTrajectory(position=np.array([1.0, 0.5]))
        >>> point = traj.evaluate(10.0)  # Same position at any time
    """

    def __init__(
        self,
        position: np.ndarray,
        duration: float = float("inf"),
    ):
        """
        Initialize constant trajectory.

        Args:
            position: Fixed position (num_dofs,).
            duration: Duration (default: infinite).
        """
        self._position = np.asarray(position)
        self._duration = duration
        self._num_dofs = len(self._position)

        # Preallocate zero arrays
        self._zero_vel = np.zeros(self._num_dofs)
        self._zero_acc = np.zeros(self._num_dofs)

    def evaluate(self, t: float) -> TrajectoryPoint:
        """Evaluate trajectory (always returns same position)."""
        return TrajectoryPoint(
            time=t,
            position=self._position.copy(),
            velocity=self._zero_vel.copy(),
            acceleration=self._zero_acc.copy(),
        )

    def evaluate_batch(self, times: np.ndarray) -> TrajectorySequence:
        """Efficiently evaluate at multiple times."""
        times = np.asarray(times)
        n = len(times)

        return TrajectorySequence(
            timestamps=times,
            positions=np.tile(self._position, (n, 1)),
            velocities=np.zeros((n, self._num_dofs)),
            accelerations=np.zeros((n, self._num_dofs)),
        )

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def num_dofs(self) -> int:
        return self._num_dofs


class LinearTrajectory(TrajectoryGenerator):
    """
    Linear interpolation trajectory between two positions.

    Simple trajectory with constant velocity and zero acceleration
    (except at boundaries where it's discontinuous).

    Example:
        >>> traj = LinearTrajectory(
        ...     start_position=np.array([0, 0]),
        ...     end_position=np.array([1, 1]),
        ...     duration=2.0,
        ... )
    """

    def __init__(
        self,
        start_position: np.ndarray,
        end_position: np.ndarray,
        duration: float,
        t_start: float = 0.0,
    ):
        """
        Initialize linear trajectory.

        Args:
            start_position: Starting position (num_dofs,).
            end_position: Ending position (num_dofs,).
            duration: Duration of trajectory.
            t_start: Start time (default: 0).
        """
        self._start_pos = np.asarray(start_position)
        self._end_pos = np.asarray(end_position)
        self._duration = float(duration)
        self._t_start = float(t_start)
        self._num_dofs = len(self._start_pos)

        # Precompute constant velocity
        self._velocity = (self._end_pos - self._start_pos) / self._duration
        self._zero_acc = np.zeros(self._num_dofs)

    def evaluate(self, t: float) -> TrajectoryPoint:
        """Evaluate trajectory at time t."""
        alpha = np.clip((t - self._t_start) / self._duration, 0.0, 1.0)
        t_clamped = self._t_start + alpha * self._duration

        position = self._start_pos + alpha * (self._end_pos - self._start_pos)

        return TrajectoryPoint(
            time=t_clamped,
            position=position,
            velocity=self._velocity.copy(),
            acceleration=self._zero_acc.copy(),
        )

    def evaluate_batch(self, times: np.ndarray) -> TrajectorySequence:
        """Efficiently evaluate at multiple times."""
        times = np.asarray(times)
        n = len(times)

        alpha = np.clip((times - self._t_start) / self._duration, 0.0, 1.0)
        positions = (
            self._start_pos[np.newaxis, :]
            + alpha[:, np.newaxis] * (self._end_pos - self._start_pos)[np.newaxis, :]
        )

        return TrajectorySequence(
            timestamps=times,
            positions=positions,
            velocities=np.tile(self._velocity, (n, 1)),
            accelerations=np.zeros((n, self._num_dofs)),
        )

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def num_dofs(self) -> int:
        return self._num_dofs

    @property
    def time_bounds(self) -> tuple[float, float]:
        return (self._t_start, self._t_start + self._duration)


# Backward compatibility alias
# PolynomialTrajectoryGenerator = PolynomialTrajectory
# PointToPointTrajectoryGenerator = PolynomialTrajectory
