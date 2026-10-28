# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Inverse Kinematics Target Definitions.

Defines target specifications for IK: position-only or full 6-DOF pose,
with support for MuJoCo sites, bodies, and geoms as end-effectors.

The unified IKTarget class handles both single-point and trajectory targets
by storing positions as (T, 3) arrays where T=1 for single points.

Position-Only vs Full Pose IK:
    - **Position-only**: Don't provide ``orientation`` parameter, or set
      ``orientation_weight=0.0``. The solver will only minimize position error.
    - **Full pose**: Provide both position and orientation. The solver
      minimizes both position and orientation errors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, List, Optional, Union, overload

import mujoco
import numpy as np

if TYPE_CHECKING:
    from mujoco import MjModel


class TargetType(Enum):
    """Type of MuJoCo object being tracked."""

    SITE = auto()
    BODY = auto()
    GEOM = auto()


@dataclass
class IKTarget:
    """
    Unified target specification for inverse kinematics.

    Handles both single-point and trajectory targets by storing positions
    as (T, 3) arrays, where T=1 for single points. This unified approach
    simplifies the API and allows treating scalars and trajectories uniformly.

    Position-Only IK:
        To solve for position without orientation constraints, either:
        1. Don't provide ``orientation`` - leave it as None (default)
        2. Set ``orientation_weight=0.0`` to disable orientation tracking

    Attributes:
        target_positions: Desired positions in world frame, shape (T, 3).
            Single points are stored as (1, 3).
        target_type: Type of MuJoCo object (SITE, BODY, or GEOM).
        object_id: MuJoCo ID of the tracked object.
        name: Human-readable name for the target.
        target_orientations: Desired orientations as unit quaternions [w,x,y,z],
            shape (T, 4). None for position-only IK.
        position_weight: Weight for position error (default 1.0).
        orientation_weight: Weight for orientation error (default 1.0).
            Set to 0.0 to disable orientation tracking even if orientation provided.
        timestamps: Optional time values for each pose, shape (T,).

    Example:
        >>> # Position-only target (no orientation constraint)
        >>> target = IKTarget.from_site_name(model, "end_effector", [0.1, 0.2, 0.3])
        >>> assert target.has_orientation is False
        >>>
        >>> # Position-only trajectory
        >>> positions = [[0.1, 0.2, 0.3], [0.2, 0.2, 0.3], [0.3, 0.2, 0.3]]
        >>> traj = IKTarget.from_site_name(model, "end_effector", positions)
        >>>
        >>> # Full 6-DOF pose target
        >>> target = IKTarget.from_site_name(
        ...     model, "gripper",
        ...     position=[0.5, 0.0, 0.3],
        ...     orientation=[1, 0, 0, 0],  # Identity quaternion [w,x,y,z]
        ...     position_weight=1.0,
        ...     orientation_weight=0.5,  # Prioritize position over orientation
        ... )
    """

    target_positions: np.ndarray  # (T, 3)
    target_type: TargetType
    object_id: int
    name: str = ""
    target_orientations: Optional[np.ndarray] = None  # (T, 4)
    position_weight: float = 1.0
    orientation_weight: float = 1.0
    timestamps: Optional[np.ndarray] = None  # (T,)
    # Differential IK fields (for computing joint velocities/accelerations)
    target_velocities: Optional[np.ndarray] = None  # (T, 3) linear velocities
    target_angular_velocities: Optional[np.ndarray] = None  # (T, 3) angular velocities
    target_accelerations: Optional[np.ndarray] = None  # (T, 3) linear accelerations
    target_angular_accelerations: Optional[np.ndarray] = None  # (T, 3) angular accel

    def __post_init__(self) -> None:
        """Validate and normalize inputs."""
        self.target_positions = np.asarray(self.target_positions, dtype=np.float64)

        # Ensure 2D: (3,) → (1, 3)
        if self.target_positions.ndim == 1:
            if self.target_positions.shape[0] != 3:
                raise ValueError(
                    f"target_positions must have 3 elements for single point, "
                    f"got {self.target_positions.shape[0]}"
                )
            self.target_positions = self.target_positions.reshape(1, 3)
        elif self.target_positions.ndim != 2 or self.target_positions.shape[1] != 3:
            raise ValueError(
                f"target_positions must have shape (T, 3), got {self.target_positions.shape}"
            )

        num_timesteps = self.target_positions.shape[0]

        if self.target_orientations is not None:
            self.target_orientations = np.asarray(
                self.target_orientations, dtype=np.float64
            )
            # Ensure 2D: (4,) → (1, 4)
            if self.target_orientations.ndim == 1:
                if self.target_orientations.shape[0] != 4:
                    raise ValueError(
                        f"target_orientations must have 4 elements for single point, "
                        f"got {self.target_orientations.shape[0]}"
                    )
                self.target_orientations = self.target_orientations.reshape(1, 4)
            elif (
                self.target_orientations.ndim != 2
                or self.target_orientations.shape[1] != 4
            ):
                raise ValueError(
                    f"target_orientations must have shape (T, 4), "
                    f"got {self.target_orientations.shape}"
                )

            if self.target_orientations.shape[0] != num_timesteps:
                raise ValueError(
                    f"target_orientations has {self.target_orientations.shape[0]} timesteps, "
                    f"but target_positions has {num_timesteps}"
                )
            # Normalize quaternions
            norms = np.linalg.norm(self.target_orientations, axis=1, keepdims=True)
            if np.any(norms < 1e-10):
                raise ValueError(
                    "target_orientations contains near-zero norm quaternion"
                )
            self.target_orientations = self.target_orientations / norms

        if self.timestamps is not None:
            self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
            if self.timestamps.ndim == 0:
                self.timestamps = self.timestamps.reshape(1)
            if self.timestamps.shape != (num_timesteps,):
                raise ValueError(
                    f"timestamps must have shape ({num_timesteps},), "
                    f"got {self.timestamps.shape}"
                )

        # Validate differential IK fields
        self._validate_velocity_field(
            self.target_velocities, "target_velocities", num_timesteps
        )
        self._validate_velocity_field(
            self.target_angular_velocities, "target_angular_velocities", num_timesteps
        )
        self._validate_velocity_field(
            self.target_accelerations, "target_accelerations", num_timesteps
        )
        self._validate_velocity_field(
            self.target_angular_accelerations,
            "target_angular_accelerations",
            num_timesteps,
        )

        if self.position_weight < 0:
            raise ValueError(
                f"position_weight must be >= 0, got {self.position_weight}"
            )
        if self.orientation_weight < 0:
            raise ValueError(
                f"orientation_weight must be >= 0, got {self.orientation_weight}"
            )

    def _validate_velocity_field(
        self,
        field_value: Optional[np.ndarray],
        field_name: str,
        num_timesteps: int,
    ) -> None:
        """Validate and normalize a velocity/acceleration field."""
        if field_value is None:
            return

        field_value = np.asarray(field_value, dtype=np.float64)

        # Ensure 2D: (3,) → (1, 3)
        if field_value.ndim == 1:
            if field_value.shape[0] != 3:
                raise ValueError(
                    f"{field_name} must have 3 elements for single point, "
                    f"got {field_value.shape[0]}"
                )
            field_value = field_value.reshape(1, 3)
        elif field_value.ndim != 2 or field_value.shape[1] != 3:
            raise ValueError(
                f"{field_name} must have shape (T, 3), got {field_value.shape}"
            )

        if field_value.shape[0] != num_timesteps:
            raise ValueError(
                f"{field_name} has {field_value.shape[0]} timesteps, "
                f"but target_positions has {num_timesteps}"
            )

        # Store normalized field
        setattr(self, field_name, field_value)

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def num_timesteps(self) -> int:
        """Number of timesteps (1 for single point)."""
        return self.target_positions.shape[0]

    @property
    def is_single_point(self) -> bool:
        """Whether this is a single-point target (T=1)."""
        return self.num_timesteps == 1

    @property
    def has_orientation(self) -> bool:
        """Whether this target includes orientation constraint."""
        return self.target_orientations is not None

    @property
    def has_velocities(self) -> bool:
        """Whether this target includes velocity data for differential IK.

        Returns True if either linear velocities or angular velocities are provided.
        """
        return (
            self.target_velocities is not None
            or self.target_angular_velocities is not None
        )

    @property
    def has_accelerations(self) -> bool:
        """Whether this target includes acceleration data for differential IK.

        Returns True if either linear accelerations or angular accelerations are provided.
        """
        return (
            self.target_accelerations is not None
            or self.target_angular_accelerations is not None
        )

    @property
    def error_dimension(self) -> int:
        """Dimension of error vector per timestep (3 for position-only, 6 for pose)."""
        return 6 if self.has_orientation else 3

    @property
    def duration(self) -> Optional[float]:
        """Total duration if timestamps provided, else None."""
        if self.timestamps is None:
            return None
        return float(self.timestamps[-1] - self.timestamps[0])

    # =========================================================================
    # Single-Point Accessors (for convenience when T=1)
    # =========================================================================

    @property
    def target_position(self) -> np.ndarray:
        """Position for single-point target. Shape (3,).

        For trajectories, use target_positions or get_position(idx).
        """
        return self.target_positions[0]

    @property
    def target_orientation(self) -> Optional[np.ndarray]:
        """Orientation for single-point target. Shape (4,) or None.

        For trajectories, use target_orientations or get_orientation(idx).
        """
        if self.target_orientations is None:
            return None
        return self.target_orientations[0]

    # =========================================================================
    # Indexing and Slicing
    # =========================================================================

    def __len__(self) -> int:
        """Number of timesteps."""
        return self.num_timesteps

    @overload
    def __getitem__(self, idx: int) -> IKTarget: ...

    @overload
    def __getitem__(self, idx: slice) -> IKTarget: ...

    def __getitem__(self, idx: Union[int, slice]) -> IKTarget:
        """Get IKTarget for a specific timestep or slice the trajectory.

        Args:
            idx: Integer index for single timestep, or slice for sub-trajectory.

        Returns:
            IKTarget for the specified timestep(s).

        Raises:
            IndexError: If index out of range.
        """
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.num_timesteps)
            if step != 1:
                raise ValueError(
                    f"Slice step must be 1 (contiguous data assumed), got {step}"
                )
            return self._slice(start, stop)
        return self._get_single(idx)

    def _get_single(self, idx: int) -> IKTarget:
        """Get single-timestep IKTarget at given index."""
        if idx < 0:
            idx = self.num_timesteps + idx
        if idx < 0 or idx >= self.num_timesteps:
            raise IndexError(
                f"Index {idx} out of range for target of length {self.num_timesteps}"
            )

        # Use object.__new__ to bypass __post_init__ (already validated)
        result = object.__new__(IKTarget)
        result.target_positions = self.target_positions[idx : idx + 1]  # Keep 2D
        result.target_type = self.target_type
        result.object_id = self.object_id
        result.name = self.name
        result.target_orientations = (
            self.target_orientations[idx : idx + 1]
            if self.target_orientations is not None
            else None
        )
        result.position_weight = self.position_weight
        result.orientation_weight = self.orientation_weight
        result.timestamps = (
            self.timestamps[idx : idx + 1] if self.timestamps is not None else None
        )
        # Differential IK fields
        result.target_velocities = (
            self.target_velocities[idx : idx + 1]
            if self.target_velocities is not None
            else None
        )
        result.target_angular_velocities = (
            self.target_angular_velocities[idx : idx + 1]
            if self.target_angular_velocities is not None
            else None
        )
        result.target_accelerations = (
            self.target_accelerations[idx : idx + 1]
            if self.target_accelerations is not None
            else None
        )
        result.target_angular_accelerations = (
            self.target_angular_accelerations[idx : idx + 1]
            if self.target_angular_accelerations is not None
            else None
        )
        return result

    def _slice(self, start: int, stop: int) -> IKTarget:
        """Return a slice as a view (shares memory with original)."""
        result = object.__new__(IKTarget)
        result.target_positions = self.target_positions[start:stop]
        result.target_type = self.target_type
        result.object_id = self.object_id
        result.name = self.name
        result.target_orientations = (
            self.target_orientations[start:stop]
            if self.target_orientations is not None
            else None
        )
        result.position_weight = self.position_weight
        result.orientation_weight = self.orientation_weight
        result.timestamps = (
            self.timestamps[start:stop] if self.timestamps is not None else None
        )
        # Differential IK fields
        result.target_velocities = (
            self.target_velocities[start:stop]
            if self.target_velocities is not None
            else None
        )
        result.target_angular_velocities = (
            self.target_angular_velocities[start:stop]
            if self.target_angular_velocities is not None
            else None
        )
        result.target_accelerations = (
            self.target_accelerations[start:stop]
            if self.target_accelerations is not None
            else None
        )
        result.target_angular_accelerations = (
            self.target_angular_accelerations[start:stop]
            if self.target_angular_accelerations is not None
            else None
        )
        return result

    def slice(self, start: int, stop: int, copy: bool = True) -> IKTarget:
        """Return a slice of this target.

        Args:
            start: Start index (inclusive).
            stop: Stop index (exclusive).
            copy: If True (default), return independent copy.
                If False, return view that shares memory.

        Returns:
            IKTarget for the specified range.
        """
        if not copy:
            return self._slice(start, stop)

        return IKTarget(
            target_positions=self.target_positions[start:stop].copy(),
            target_type=self.target_type,
            object_id=self.object_id,
            name=self.name,
            target_orientations=(
                self.target_orientations[start:stop].copy()
                if self.target_orientations is not None
                else None
            ),
            position_weight=self.position_weight,
            orientation_weight=self.orientation_weight,
            timestamps=(
                self.timestamps[start:stop].copy()
                if self.timestamps is not None
                else None
            ),
            target_velocities=(
                self.target_velocities[start:stop].copy()
                if self.target_velocities is not None
                else None
            ),
            target_angular_velocities=(
                self.target_angular_velocities[start:stop].copy()
                if self.target_angular_velocities is not None
                else None
            ),
            target_accelerations=(
                self.target_accelerations[start:stop].copy()
                if self.target_accelerations is not None
                else None
            ),
            target_angular_accelerations=(
                self.target_angular_accelerations[start:stop].copy()
                if self.target_angular_accelerations is not None
                else None
            ),
        )

    # =========================================================================
    # Efficient Array Access (no object creation)
    # =========================================================================

    def get_position(self, idx: int) -> np.ndarray:
        """Get target position at timestep (no object creation). Shape (3,)."""
        return self.target_positions[idx]

    def get_orientation(self, idx: int) -> Optional[np.ndarray]:
        """Get target orientation at timestep (no object creation). Shape (4,) or None."""
        if self.target_orientations is None:
            return None
        return self.target_orientations[idx]

    # =========================================================================
    # Mutation Methods
    # =========================================================================

    def with_position(
        self, position: Union[np.ndarray, List[float], List[List[float]]]
    ) -> IKTarget:
        """Return copy with updated target position(s)."""
        return IKTarget(
            target_positions=np.asarray(position),
            target_type=self.target_type,
            object_id=self.object_id,
            name=self.name,
            target_orientations=self.target_orientations,
            position_weight=self.position_weight,
            orientation_weight=self.orientation_weight,
            timestamps=self.timestamps,
            target_velocities=self.target_velocities,
            target_angular_velocities=self.target_angular_velocities,
            target_accelerations=self.target_accelerations,
            target_angular_accelerations=self.target_angular_accelerations,
        )

    def with_orientation(
        self,
        orientation: Optional[Union[np.ndarray, List[float], List[List[float]]]],
    ) -> IKTarget:
        """Return copy with updated target orientation(s)."""
        return IKTarget(
            target_positions=self.target_positions,
            target_type=self.target_type,
            object_id=self.object_id,
            name=self.name,
            target_orientations=(
                np.asarray(orientation) if orientation is not None else None
            ),
            position_weight=self.position_weight,
            orientation_weight=self.orientation_weight,
            timestamps=self.timestamps,
            target_velocities=self.target_velocities,
            target_angular_velocities=self.target_angular_velocities,
            target_accelerations=self.target_accelerations,
            target_angular_accelerations=self.target_angular_accelerations,
        )

    def with_velocities(
        self,
        linear: Optional[Union[np.ndarray, List[float], List[List[float]]]] = None,
        angular: Optional[Union[np.ndarray, List[float], List[List[float]]]] = None,
    ) -> IKTarget:
        """Return copy with updated target velocities.

        Args:
            linear: Linear velocities shape (3,) or (T, 3), or None to clear.
            angular: Angular velocities shape (3,) or (T, 3), or None to clear.

        Returns:
            New IKTarget with updated velocity fields.
        """
        return IKTarget(
            target_positions=self.target_positions,
            target_type=self.target_type,
            object_id=self.object_id,
            name=self.name,
            target_orientations=self.target_orientations,
            position_weight=self.position_weight,
            orientation_weight=self.orientation_weight,
            timestamps=self.timestamps,
            target_velocities=(
                np.asarray(linear) if linear is not None else None
            ),
            target_angular_velocities=(
                np.asarray(angular) if angular is not None else None
            ),
            target_accelerations=self.target_accelerations,
            target_angular_accelerations=self.target_angular_accelerations,
        )

    def with_accelerations(
        self,
        linear: Optional[Union[np.ndarray, List[float], List[List[float]]]] = None,
        angular: Optional[Union[np.ndarray, List[float], List[List[float]]]] = None,
    ) -> IKTarget:
        """Return copy with updated target accelerations.

        Args:
            linear: Linear accelerations shape (3,) or (T, 3), or None to clear.
            angular: Angular accelerations shape (3,) or (T, 3), or None to clear.

        Returns:
            New IKTarget with updated acceleration fields.
        """
        return IKTarget(
            target_positions=self.target_positions,
            target_type=self.target_type,
            object_id=self.object_id,
            name=self.name,
            target_orientations=self.target_orientations,
            position_weight=self.position_weight,
            orientation_weight=self.orientation_weight,
            timestamps=self.timestamps,
            target_velocities=self.target_velocities,
            target_angular_velocities=self.target_angular_velocities,
            target_accelerations=(
                np.asarray(linear) if linear is not None else None
            ),
            target_angular_accelerations=(
                np.asarray(angular) if angular is not None else None
            ),
        )

    # =========================================================================
    # Factory Methods
    # =========================================================================

    @classmethod
    def from_site_name(
        cls,
        model: MjModel,
        site_name: str,
        position: Union[np.ndarray, List[float], List[List[float]]],
        orientation: Optional[Union[np.ndarray, List[float], List[List[float]]]] = None,
        position_weight: float = 1.0,
        orientation_weight: float = 1.0,
        timestamps: Optional[Union[np.ndarray, List[float]]] = None,
    ) -> IKTarget:
        """
        Create IK target from MuJoCo site name.

        Args:
            model: MuJoCo model.
            site_name: Name of site to track.
            position: Target position(s). Shape (3,) for single point or (T, 3) for trajectory.
            orientation: Target quaternion(s) [w, x, y, z]. Shape (4,) or (T, 4), or None.
            position_weight: Weight for position error.
            orientation_weight: Weight for orientation error.
            timestamps: Optional time values, shape (T,).

        Returns:
            IKTarget configured for the site.

        Raises:
            ValueError: If site not found in model.

        Note:
            To add velocity/acceleration data for differential IK, chain with
            ``.with_velocities()`` and ``.with_accelerations()`` methods.
        """
        from exoforge_control.model_names import resolve_site

        # Accepts "incisal_point" or "_incisal_point" (attach prefix)
        site_id, site_name = resolve_site(model, site_name)

        return cls(
            target_positions=np.asarray(position),
            target_type=TargetType.SITE,
            object_id=site_id,
            name=site_name,
            target_orientations=(
                np.asarray(orientation) if orientation is not None else None
            ),
            position_weight=position_weight,
            orientation_weight=orientation_weight,
            timestamps=np.asarray(timestamps) if timestamps is not None else None,
        )

    @classmethod
    def from_body_name(
        cls,
        model: MjModel,
        body_name: str,
        position: Union[np.ndarray, List[float], List[List[float]]],
        orientation: Optional[Union[np.ndarray, List[float], List[List[float]]]] = None,
        position_weight: float = 1.0,
        orientation_weight: float = 1.0,
        timestamps: Optional[Union[np.ndarray, List[float]]] = None,
    ) -> IKTarget:
        """
        Create IK target from MuJoCo body name.

        Args:
            model: MuJoCo model.
            body_name: Name of body to track.
            position: Target position(s). Shape (3,) for single point or (T, 3) for trajectory.
            orientation: Target quaternion(s) [w, x, y, z]. Shape (4,) or (T, 4), or None.
            position_weight: Weight for position error.
            orientation_weight: Weight for orientation error.
            timestamps: Optional time values, shape (T,).

        Returns:
            IKTarget configured for the body.

        Raises:
            ValueError: If body not found in model.
        """
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Body '{body_name}' not found in model")

        return cls(
            target_positions=np.asarray(position),
            target_type=TargetType.BODY,
            object_id=body_id,
            name=body_name,
            target_orientations=(
                np.asarray(orientation) if orientation is not None else None
            ),
            position_weight=position_weight,
            orientation_weight=orientation_weight,
            timestamps=np.asarray(timestamps) if timestamps is not None else None,
        )

    @classmethod
    def from_geom_name(
        cls,
        model: MjModel,
        geom_name: str,
        position: Union[np.ndarray, List[float], List[List[float]]],
        orientation: Optional[Union[np.ndarray, List[float], List[List[float]]]] = None,
        position_weight: float = 1.0,
        orientation_weight: float = 1.0,
        timestamps: Optional[Union[np.ndarray, List[float]]] = None,
    ) -> IKTarget:
        """
        Create IK target from MuJoCo geom name.

        Args:
            model: MuJoCo model.
            geom_name: Name of geom to track.
            position: Target position(s). Shape (3,) for single point or (T, 3) for trajectory.
            orientation: Target quaternion(s) [w, x, y, z]. Shape (4,) or (T, 4), or None.
            position_weight: Weight for position error.
            orientation_weight: Weight for orientation error.
            timestamps: Optional time values, shape (T,).

        Returns:
            IKTarget configured for the geom.

        Raises:
            ValueError: If geom not found in model.
        """
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if geom_id < 0:
            raise ValueError(f"Geom '{geom_name}' not found in model")

        return cls(
            target_positions=np.asarray(position),
            target_type=TargetType.GEOM,
            object_id=geom_id,
            name=geom_name,
            target_orientations=(
                np.asarray(orientation) if orientation is not None else None
            ),
            position_weight=position_weight,
            orientation_weight=orientation_weight,
            timestamps=np.asarray(timestamps) if timestamps is not None else None,
        )


@dataclass
class MultiIKTarget:
    """
    Container for multiple simultaneous IK targets.

    Use when tracking multiple end-effectors simultaneously at the same timestep
    (e.g., bimanual manipulation). Each target should be a single-point IKTarget.

    For sequential waypoints of a single end-effector, use IKTarget with T>1 instead.

    Attributes:
        targets: List of individual IK targets (each should have T=1).

    Example:
        >>> left_target = IKTarget.from_site_name(model, "left_hand", [0.3, 0.2, 0.5])
        >>> right_target = IKTarget.from_site_name(model, "right_hand", [0.3, -0.2, 0.5])
        >>> multi = MultiIKTarget([left_target, right_target])
    """

    targets: List[IKTarget] = field(default_factory=list)

    @property
    def num_targets(self) -> int:
        """Number of targets."""
        return len(self.targets)

    @property
    def total_error_dimension(self) -> int:
        """Total dimension of stacked error vector."""
        return sum(t.error_dimension for t in self.targets)

    @property
    def target_names(self) -> List[str]:
        """Names of all targets."""
        return [t.name for t in self.targets]

    def __iter__(self):
        """Iterate over targets."""
        return iter(self.targets)

    def __len__(self) -> int:
        """Number of targets."""
        return len(self.targets)

    def __getitem__(self, idx: int) -> IKTarget:
        """Get target by index."""
        return self.targets[idx]
