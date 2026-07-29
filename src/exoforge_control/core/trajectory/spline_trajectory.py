# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Spline Trajectory Generator.

Provides trajectory generation using various spline interpolation methods
with analytical computation of position, velocity, and acceleration.

Supported spline types:
- Cubic: Standard cubic spline (C2 continuous)
- Quintic: 5th order spline (C4 continuous, smoother acceleration)
- Hermite: Cubic Hermite spline (specify position and velocity at knots)
- Akima: Akima spline (reduces oscillation with outliers)
- PCHIP: Piecewise Cubic Hermite Interpolating Polynomial (monotonic)
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Optional, Union

import numpy as np

from exoforge_control.core.trajectory.trajectory_generator_abc import (
    TrajectoryGenerator,
    TrajectoryPoint,
    TrajectorySequence,
)

# Scipy is optional but commonly available
try:
    from scipy import interpolate as scipy_interpolate

    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

if TYPE_CHECKING:
    from scipy.interpolate import PPoly


class SplineType(Enum):
    """Available spline interpolation types."""

    CUBIC = "cubic"  # Standard cubic spline (C2)
    QUINTIC = "quintic"  # 5th order spline (C4)
    AKIMA = "akima"  # Akima spline (reduced oscillation)
    PCHIP = "pchip"  # Monotonic preserving


class BoundaryCondition(Enum):
    """Boundary conditions for spline fitting."""

    NATURAL = "natural"  # Second derivative = 0 at boundaries
    CLAMPED = "clamped"  # First derivative specified at boundaries
    NOT_A_KNOT = "not-a-knot"  # Third derivative continuous at 2nd/last-1 knots
    PERIODIC = "periodic"  # Periodic boundary conditions


class SplineTrajectory(TrajectoryGenerator):
    """
    Spline-based trajectory with analytical derivative computation.

    Fits splines to position waypoints and computes velocity and acceleration
    analytically. Supports multiple spline types for different smoothness
    and continuity requirements.

    All spline evaluations are vectorized for efficiency when evaluating
    at multiple time points.

    Example:
        >>> # Create from waypoints
        >>> positions = np.array([[0, 0], [1, 2], [2, 1], [3, 0]])
        >>> timestamps = np.array([0, 1, 2, 3])
        >>> traj = SplineTrajectory(positions, timestamps)
        >>>
        >>> # Evaluate at single time
        >>> point = traj.evaluate(0.5)
        >>> print(point.position, point.velocity, point.acceleration)
        >>>
        >>> # Efficient batch evaluation
        >>> sequence = traj.sample(dt=0.01)
        >>>
        >>> # Different spline types
        >>> traj_smooth = SplineTrajectory(positions, timestamps, spline_type=SplineType.QUINTIC)
        >>> traj_monotonic = SplineTrajectory(positions, timestamps, spline_type=SplineType.PCHIP)
    """

    def __init__(
        self,
        positions: np.ndarray,
        timestamps: np.ndarray,
        spline_type: Union[SplineType, str] = SplineType.CUBIC,
        boundary_condition: Union[BoundaryCondition, str] = BoundaryCondition.NATURAL,
        boundary_velocities: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ):
        """
        Initialize spline trajectory.

        Args:
            positions: Position waypoints (num_points, num_dofs) or (num_points,) for 1 DOF.
            timestamps: Time at each waypoint (num_points,).
            spline_type: Type of spline interpolation.
            boundary_condition: Boundary condition for spline fitting.
                Only applies to CUBIC splines.
            boundary_velocities: Tuple of (start_velocity, end_velocity) for CLAMPED
                boundary condition. Required if boundary_condition is CLAMPED.

        Raises:
            ImportError: If scipy is not installed.
            ValueError: If input shapes are inconsistent or invalid parameters.
        """
        if not SCIPY_AVAILABLE:
            raise ImportError(
                "scipy is required for SplineTrajectory. "
                "Install with: pip install scipy"
            )

        # Normalize inputs
        positions = np.asarray(positions)
        timestamps = np.asarray(timestamps)

        if positions.ndim == 1:
            positions = positions.reshape(-1, 1)

        if len(timestamps) != len(positions):
            raise ValueError(
                f"Number of timestamps ({len(timestamps)}) must match "
                f"number of positions ({len(positions)})"
            )

        if len(timestamps) < 2:
            raise ValueError("At least 2 waypoints required for spline fitting")

        # Convert string to enum if needed
        if isinstance(spline_type, str):
            spline_type = SplineType(spline_type.lower())
        if isinstance(boundary_condition, str):
            boundary_condition = BoundaryCondition(boundary_condition.lower())

        self._positions = positions
        self._timestamps = timestamps
        self._num_dofs = positions.shape[1]
        self._spline_type = spline_type
        self._boundary_condition = boundary_condition
        self._boundary_velocities = boundary_velocities

        # Fit splines for each DOF
        self._splines: list[PPoly] = []
        self._fit_splines()

    def _fit_splines(self) -> None:
        """Fit spline interpolators for each DOF."""
        self._splines = []

        for dof in range(self._num_dofs):
            y = self._positions[:, dof]
            spline = self._create_spline(self._timestamps, y, dof)
            self._splines.append(spline)

    def _create_spline(self, x: np.ndarray, y: np.ndarray, dof: int) -> PPoly:
        """Create a single spline interpolator."""
        if self._spline_type == SplineType.CUBIC:
            bc_type = self._get_scipy_bc_type(dof)
            # scipy CubicSpline accepts both str and tuple for bc_type
            return scipy_interpolate.CubicSpline(x, y, bc_type=bc_type)  # type: ignore[arg-type]

        elif self._spline_type == SplineType.QUINTIC:
            # Use make_interp_spline with k=5 for quintic
            return scipy_interpolate.make_interp_spline(x, y, k=5)

        elif self._spline_type == SplineType.AKIMA:
            return scipy_interpolate.Akima1DInterpolator(x, y)

        elif self._spline_type == SplineType.PCHIP:
            return scipy_interpolate.PchipInterpolator(x, y)

        else:
            raise ValueError(f"Unknown spline type: {self._spline_type}")

    def _get_scipy_bc_type(
        self, dof: int
    ) -> str | tuple[tuple[int, float], tuple[int, float]]:
        """Convert boundary condition to scipy format."""
        if self._boundary_condition == BoundaryCondition.NATURAL:
            return "natural"
        elif self._boundary_condition == BoundaryCondition.NOT_A_KNOT:
            return "not-a-knot"
        elif self._boundary_condition == BoundaryCondition.PERIODIC:
            return "periodic"
        elif self._boundary_condition == BoundaryCondition.CLAMPED:
            if self._boundary_velocities is None:
                # Default to zero velocity at boundaries
                return ((1, 0.0), (1, 0.0))
            else:
                v_start, v_end = self._boundary_velocities
                return ((1, v_start[dof]), (1, v_end[dof]))
        else:
            return "natural"

    def evaluate(self, t: float) -> TrajectoryPoint:
        """
        Evaluate trajectory at a single time.

        Args:
            t: Time to evaluate at.

        Returns:
            TrajectoryPoint with position, velocity, acceleration.
        """
        t_clamped = float(np.clip(t, self._timestamps[0], self._timestamps[-1]))

        position = np.empty(self._num_dofs)
        velocity = np.empty(self._num_dofs)
        acceleration = np.empty(self._num_dofs)

        for dof, spline in enumerate(self._splines):
            position[dof] = float(spline(t_clamped))
            velocity[dof] = float(spline(t_clamped, 1))
            acceleration[dof] = float(spline(t_clamped, 2))

        return TrajectoryPoint(
            time=t_clamped,
            position=position,
            velocity=velocity,
            acceleration=acceleration,
        )

    def evaluate_batch(self, times: Union[np.ndarray, list]) -> TrajectorySequence:
        """
        Efficiently evaluate trajectory at multiple times (vectorized).

        Args:
            times: Array of times to evaluate at.

        Returns:
            TrajectorySequence with positions, velocities, accelerations.
        """
        times = np.asarray(times)
        times_clamped = np.clip(times, self._timestamps[0], self._timestamps[-1])
        n = len(times)

        positions = np.empty((n, self._num_dofs))
        velocities = np.empty((n, self._num_dofs))
        accelerations = np.empty((n, self._num_dofs))

        # Vectorized evaluation for each DOF
        for dof, spline in enumerate(self._splines):
            positions[:, dof] = spline(times_clamped)
            velocities[:, dof] = spline(times_clamped, 1)
            accelerations[:, dof] = spline(times_clamped, 2)

        return TrajectorySequence(
            timestamps=times,
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
        )

    @property
    def duration(self) -> float:
        """Total duration of trajectory."""
        return float(self._timestamps[-1] - self._timestamps[0])

    @property
    def num_dofs(self) -> int:
        """Number of degrees of freedom."""
        return self._num_dofs

    @property
    def time_bounds(self) -> tuple[float, float]:
        """Start and end times of trajectory."""
        return (float(self._timestamps[0]), float(self._timestamps[-1]))

    @property
    def spline_type(self) -> SplineType:
        """Type of spline interpolation used."""
        return self._spline_type

    @property
    def num_waypoints(self) -> int:
        """Number of waypoints used to fit the spline."""
        return len(self._timestamps)

    # =========================================================================
    # Factory methods
    # =========================================================================

    @classmethod
    def from_sample_rate(
        cls,
        positions: np.ndarray,
        sample_rate: float,
        t_start: float = 0.0,
        **kwargs,
    ) -> SplineTrajectory:
        """
        Create trajectory from positions and sample rate.

        Args:
            positions: Position data (num_points, num_dofs).
            sample_rate: Sample rate in Hz.
            t_start: Start time (default 0).
            **kwargs: Additional arguments passed to constructor.

        Returns:
            SplineTrajectory instance.
        """
        positions = np.asarray(positions)
        num_points = len(positions)
        dt = 1.0 / sample_rate
        timestamps = t_start + np.arange(num_points) * dt

        return cls(positions=positions, timestamps=timestamps, **kwargs)

    @classmethod
    def from_waypoints_with_velocities(
        cls,
        positions: np.ndarray,
        velocities: np.ndarray,
        timestamps: np.ndarray,
    ) -> SplineTrajectory:
        """
        Create Hermite-like trajectory with specified velocities at waypoints.

        Uses clamped cubic splines fitted to match velocities at endpoints
        and passes through position waypoints.

        Args:
            positions: Position waypoints (num_points, num_dofs).
            velocities: Velocity at each waypoint (num_points, num_dofs).
            timestamps: Time at each waypoint (num_points,).

        Returns:
            SplineTrajectory with specified velocities at boundaries.
        """
        positions = np.asarray(positions)
        velocities = np.asarray(velocities)

        return cls(
            positions=positions,
            timestamps=timestamps,
            spline_type=SplineType.CUBIC,
            boundary_condition=BoundaryCondition.CLAMPED,
            boundary_velocities=(velocities[0], velocities[-1]),
        )
