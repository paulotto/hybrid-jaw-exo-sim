# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Abstract Base Classes for Trajectory Generators.

Defines the unified interfaces that all trajectory generators must implement:

1. **TrajectoryGenerator**: Standard trajectory with same dimensions for
   position, velocity, and acceleration (num_dofs).

2. **JointSpaceTrajectory**: Trajectory for robot joint space where position
   dimension (nq) may differ from velocity dimension (nv). This is common
   for joints with quaternion representations (ball, free joints).

All trajectories provide position, velocity, and acceleration at any time point.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class TrajectoryPoint:
    """
    Single point along a trajectory with derivatives.

    Attributes:
        time: Time of this point.
        position: Position/configuration (num_dofs,).
        velocity: Velocity (num_dofs,).
        acceleration: Acceleration (num_dofs,).
    """

    time: float
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    def to_state(self, include_velocity: bool = True) -> np.ndarray:
        """
        Convert to state vector for MPC-style usage.

        Args:
            include_velocity: If True, returns [position, velocity].
                              If False, returns position only.

        Returns:
            State vector.
        """
        if include_velocity:
            return np.concatenate([self.position, self.velocity])
        return self.position.copy()


@dataclass(slots=True)
class TrajectorySequence:
    """
    Sequence of trajectory points.

    Attributes:
        timestamps: Time values (num_points,).
        positions: Position trajectory (num_points, num_dofs).
        velocities: Velocity trajectory (num_points, num_dofs).
        accelerations: Acceleration trajectory (num_points, num_dofs).
    """

    timestamps: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray

    @property
    def num_points(self) -> int:
        """Number of trajectory points."""
        return len(self.timestamps)

    @property
    def num_dofs(self) -> int:
        """Number of degrees of freedom."""
        return self.positions.shape[1] if self.positions.ndim > 1 else 1

    @property
    def duration(self) -> float:
        """Total trajectory duration."""
        return float(self.timestamps[-1] - self.timestamps[0])

    @property
    def timestep(self) -> float:
        """Average timestep (for uniform sampling, this is exact)."""
        if len(self.timestamps) > 1:
            return float(np.mean(np.diff(self.timestamps)))
        return 0.0

    def to_states(self, include_velocity: bool = True) -> np.ndarray:
        """
        Convert to state matrix for MPC-style usage.

        Args:
            include_velocity: If True, returns [positions, velocities].
                              If False, returns positions only.

        Returns:
            State matrix (num_points, num_states).
        """
        if include_velocity:
            return np.hstack([self.positions, self.velocities])
        return self.positions.copy()

    def __getitem__(self, idx: int) -> TrajectoryPoint:
        """Get a single trajectory point by index."""
        return TrajectoryPoint(
            time=float(self.timestamps[idx]),
            position=self.positions[idx],
            velocity=self.velocities[idx],
            acceleration=self.accelerations[idx],
        )

    def __len__(self) -> int:
        return self.num_points


# =============================================================================
# Joint Space Trajectory Data Classes
# =============================================================================


@dataclass(slots=True)
class JointSpaceTrajectoryPoint:
    """Single point on a joint-space trajectory with nq ≠ nv.

    Unlike TrajectoryPoint, this has positions in qpos-space (nq dimensions)
    and velocities/accelerations in qvel-space (nv dimensions).

    This is necessary for joints with quaternion representations where
    the configuration space dimension differs from the tangent space dimension.

    Attributes:
        time: Time at this point.
        position: Joint positions in qpos-space (nq,).
        velocity: Joint velocities in qvel-space (nv,).
        acceleration: Joint accelerations in qvel-space (nv,).
    """

    time: float
    position: NDArray[np.floating]  # (nq,)
    velocity: NDArray[np.floating]  # (nv,)
    acceleration: NDArray[np.floating]  # (nv,)


@dataclass(slots=True)
class JointSpaceTrajectorySequence:
    """Trajectory sequence with qpos positions and qvel velocities/accelerations.

    Unlike TrajectorySequence where all arrays have the same second dimension,
    this class supports different dimensions for positions (nq) vs
    velocities/accelerations (nv).

    Attributes:
        timestamps: Time values (N,).
        positions: Joint positions in qpos-space (N, nq).
        velocities: Joint velocities in qvel-space (N, nv).
        accelerations: Joint accelerations in qvel-space (N, nv).
    """

    timestamps: NDArray[np.floating]
    positions: NDArray[np.floating]  # (N, nq)
    velocities: NDArray[np.floating]  # (N, nv)
    accelerations: NDArray[np.floating]  # (N, nv)

    @property
    def num_points(self) -> int:
        """Number of trajectory points."""
        return len(self.timestamps)

    @property
    def nq(self) -> int:
        """Number of position coordinates (qpos dimension)."""
        return self.positions.shape[1]

    @property
    def nv(self) -> int:
        """Number of velocity coordinates (qvel dimension)."""
        return self.velocities.shape[1]

    @property
    def duration(self) -> float:
        """Total trajectory duration."""
        if self.num_points < 2:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0])

    @property
    def timestep(self) -> float:
        """Average timestep between samples."""
        if self.num_points < 2:
            return 0.0
        return self.duration / (self.num_points - 1)

    def __getitem__(self, idx: int) -> JointSpaceTrajectoryPoint:
        """Get a single trajectory point by index."""
        return JointSpaceTrajectoryPoint(
            time=float(self.timestamps[idx]),
            position=self.positions[idx].copy(),
            velocity=self.velocities[idx].copy(),
            acceleration=self.accelerations[idx].copy(),
        )

    def __len__(self) -> int:
        return self.num_points


# =============================================================================
# Abstract Base Classes
# =============================================================================


class TrajectoryGenerator(ABC):
    """
    Abstract base class for trajectory generators.

    Trajectory generators produce reference trajectories with position,
    velocity, and acceleration for control algorithms. All implementations
    provide a unified interface for evaluating trajectories.

    The core methods are:
    - `evaluate(t)`: Get trajectory state at a single time
    - `evaluate_batch(times)`: Efficiently evaluate at multiple times
    - `sample(dt)`: Generate uniformly sampled trajectory

    Example:
    >>> class MyTrajectory(TrajectoryGenerator):
        >>> def evaluate(self, t: float) -> TrajectoryPoint:
        >>>     # Compute position, velocity, acceleration at time t
        >>>     ...
        >>>
        >>> @property
        >>> def duration(self) -> float:
        >>>     ...
        >>>
        >>> @property
        >>> def num_dofs(self) -> int:
        >>>     ...
    """

    @abstractmethod
    def evaluate(self, t: float) -> TrajectoryPoint:
        """
        Evaluate trajectory at a single time.

        Args:
            t: Time to evaluate at. Times outside the trajectory bounds
               are clamped to the nearest valid time.

        Returns:
            TrajectoryPoint with position, velocity, acceleration.
        """
        pass

    def evaluate_batch(self, times: Union[np.ndarray, list]) -> TrajectorySequence:
        """
        Evaluate trajectory at multiple times.

        Override this method for efficient vectorized implementations.
        Default implementation calls evaluate() in a loop.

        Args:
            times: Array of times to evaluate at.

        Returns:
            TrajectorySequence with positions, velocities, accelerations.
        """
        times = np.asarray(times)
        n = len(times)
        num_dofs = self.num_dofs

        positions = np.empty((n, num_dofs))
        velocities = np.empty((n, num_dofs))
        accelerations = np.empty((n, num_dofs))

        for i, t in enumerate(times):
            point = self.evaluate(t)
            positions[i] = point.position
            velocities[i] = point.velocity
            accelerations[i] = point.acceleration

        return TrajectorySequence(
            timestamps=times,
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
        )

    def sample(
        self,
        dt: float,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
    ) -> TrajectorySequence:
        """
        Sample trajectory at uniform timesteps.

        Args:
            dt: Timestep between samples.
            t_start: Start time (default: trajectory start).
            t_end: End time (default: trajectory end).

        Returns:
            TrajectorySequence with uniformly sampled points.
        """
        t0, t1 = self.time_bounds
        start = t0 if t_start is None else t_start
        end = t1 if t_end is None else t_end

        num_points = int(np.ceil((end - start) / dt)) + 1
        times = np.linspace(start, end, num_points)

        return self.evaluate_batch(times)

    @property
    @abstractmethod
    def duration(self) -> float:
        """Total duration of trajectory."""
        pass

    @property
    @abstractmethod
    def num_dofs(self) -> int:
        """Number of degrees of freedom."""
        pass

    @property
    def time_bounds(self) -> tuple[float, float]:
        """Start and end times of trajectory. Override if not starting at 0."""
        return (0.0, self.duration)


class JointSpaceTrajectoryABC(ABC):
    """
    Abstract base class for joint-space trajectories with nq ≠ nv.

    This ABC is for trajectories where the configuration space dimension (nq)
    differs from the tangent/velocity space dimension (nv). This occurs with:
    - Ball joints: 4 qpos (quaternion) → 3 qvel (angular velocity)
    - Free joints: 7 qpos (pos + quat) → 6 qvel (lin vel + ang vel)

    Implementations should:
    1. Store positions in qpos-space (nq dimensions)
    2. Compute velocities and accelerations in qvel-space (nv dimensions)
    3. Handle quaternion interpolation appropriately (SLERP or rotation vectors)

    The core methods mirror TrajectoryGenerator but return JointSpaceTrajectory*
    types instead of regular Trajectory* types.

    Example:
    >>> class MuJoCoJointTrajectory(JointSpaceTrajectoryABC):
        >>> def evaluate(self, t: float) -> JointSpaceTrajectoryPoint:
        >>>     # Compute qpos position, qvel velocity/acceleration
        >>>     ...
        >>>
        >>> @property
        >>> def nq(self) -> int:
        ...      return self._model.nq
        >>>
        >>> @property
        >>> def nv(self) -> int:
        ...      return self._model.nv
    """

    @abstractmethod
    def evaluate(self, t: float) -> JointSpaceTrajectoryPoint:
        """
        Evaluate trajectory at a single time.

        Args:
            t: Time to evaluate at. Times outside bounds are clamped.

        Returns:
            JointSpaceTrajectoryPoint with:
            - position in qpos-space (nq,)
            - velocity in qvel-space (nv,)
            - acceleration in qvel-space (nv,)
        """
        pass

    @abstractmethod
    def evaluate_batch(
        self, times: Union[np.ndarray, list]
    ) -> JointSpaceTrajectorySequence:
        """
        Evaluate trajectory at multiple times (vectorized).

        Args:
            times: Array of times to evaluate at.

        Returns:
            JointSpaceTrajectorySequence with:
            - positions (N, nq)
            - velocities (N, nv)
            - accelerations (N, nv)
        """
        pass

    def sample(
        self,
        dt: float,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
    ) -> JointSpaceTrajectorySequence:
        """
        Sample trajectory at uniform timesteps.

        Args:
            dt: Timestep between samples.
            t_start: Start time (default: trajectory start).
            t_end: End time (default: trajectory end).

        Returns:
            JointSpaceTrajectorySequence with uniformly sampled points.
        """
        t0, t1 = self.time_bounds
        start = t0 if t_start is None else t_start
        end = t1 if t_end is None else t_end

        # Clamp to valid bounds
        start = max(start, t0)
        end = min(end, t1)

        num_points = int(np.ceil((end - start) / dt)) + 1
        times = np.linspace(start, end, num_points)

        return self.evaluate_batch(times)

    @property
    @abstractmethod
    def duration(self) -> float:
        """Total duration of trajectory."""
        pass

    @property
    @abstractmethod
    def nq(self) -> int:
        """Number of position coordinates (qpos dimension)."""
        pass

    @property
    @abstractmethod
    def nv(self) -> int:
        """Number of velocity coordinates (qvel dimension)."""
        pass

    @property
    @abstractmethod
    def time_bounds(self) -> tuple[float, float]:
        """Start and end times of trajectory."""
        pass

    @property
    def has_quaternion_joints(self) -> bool:
        """Check if trajectory has quaternion joints (nq != nv)."""
        return self.nq != self.nv
