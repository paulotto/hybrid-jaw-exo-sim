# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
MuJoCo Joint-Space Trajectory with proper quaternion handling.

This module provides a joint-space trajectory implementation for MuJoCo models
that correctly handles different joint types, including quaternion-based joints
(ball, free) where nq ≠ nv.

Key Features:
- Converts quaternion joints to rotation vectors for smooth spline interpolation
- Provides smooth angular velocity (ω) and acceleration (α) via spline derivatives
- Falls back to standard SplineTrajectory for models without quaternion joints
- Supports both incremental and absolute rotation vector representations

The rotation vector approach ensures:
- Continuous second derivatives (unlike SLERP which has zero acceleration)
- Proper inverse dynamics computation including M(q)·q̈ term
- Singularity handling via incremental rotation vectors

Example:
    >>> from exoforge_control.core.trajectory import (
    ...     create_mujoco_joint_trajectory,
    ...     SplineType,
    ... )
    >>> traj = create_mujoco_joint_trajectory(
    ...     model=mj_model,
    ...     timestamps=times,
    ...     qpos_waypoints=waypoints,
    ...     spline_type=SplineType.QUINTIC,
    ... )
    >>> point = traj.evaluate(0.5)
    >>> print(point.position.shape)  # (nq,)
    >>> print(point.velocity.shape)  # (nv,)
"""

from __future__ import annotations

import warnings
from typing import Union

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import make_interp_spline

from exoforge_control.core.math.mujoco_joints import (
    ModelJointInfo,
    build_model_joint_info,
    has_quaternion_joints,
    qpos_to_qvel_space,
    qvel_space_to_qpos,
)
from exoforge_control.core.math.quaternion import (
    detect_large_rotation,
    rotvec_to_angular_velocity,
)
from exoforge_control.core.trajectory.spline_trajectory import (
    SplineTrajectory,
    SplineType,
)
from exoforge_control.core.trajectory.trajectory_generator_abc import (
    JointSpaceTrajectoryABC,
    JointSpaceTrajectoryPoint,
    JointSpaceTrajectorySequence,
)


class MuJoCoJointTrajectory(JointSpaceTrajectoryABC):
    """Joint-space trajectory for MuJoCo models with quaternion joints.

    This class handles the conversion between qpos-space (which includes
    quaternions for ball/free joints) and qvel-space (which uses angular
    velocities). It uses rotation vectors internally for smooth spline
    interpolation.

    The trajectory workflow:
        1. Converts input qpos waypoints to qvel-space (quaternions → rotation vectors)
        2. Fits splines in qvel-space for smooth derivatives
        3. Converts back to qpos-space for output positions
        4. Velocity and acceleration come directly from spline derivatives

    Attributes:
        nq: Number of position coordinates (qpos dimension).
        nv: Number of velocity coordinates (qvel dimension).
        duration: Total duration of trajectory.
        time_bounds: Start and end times as tuple.
        joint_info: Joint mapping information (ModelJointInfo).
        has_quaternion_joints: Always True for this class.

    Example:
        >>> traj = MuJoCoJointTrajectory(
        ...     model=mj_model,
        ...     timestamps=np.array([0, 1, 2, 3, 4, 5]),
        ...     qpos_waypoints=waypoints,  # shape (6, nq)
        ...     spline_type=SplineType.QUINTIC,
        ... )
        >>> point = traj.evaluate(0.5)
        >>> print(point.position.shape)  # (nq,)
        >>> print(point.velocity.shape)  # (nv,)
    """

    __slots__ = (
        "_model",
        "_joint_info",
        "_spline",
        "_timestamps",
        "_reference_quats",
        "_spline_type",
    )

    def __init__(
        self,
        model: mujoco.MjModel,
        timestamps: NDArray[np.floating],
        qpos_waypoints: NDArray[np.floating],
        *,
        spline_type: SplineType = SplineType.QUINTIC,
        warn_large_rotation: bool = True,
    ) -> None:
        """Initialize MuJoCo joint trajectory.

        Args:
            model: MuJoCo model defining the joint structure.
            timestamps: Time values for waypoints, shape (N,). Must be monotonically
                increasing.
            qpos_waypoints: Joint positions in qpos-space, shape (N, nq). Each row
                is a configuration with quaternions in (w, x, y, z) format.
            spline_type: Type of spline interpolation. Default is QUINTIC which
                provides C4 continuity (smooth acceleration), recommended for
                inverse dynamics. CUBIC provides C2 continuity and requires
                fewer waypoints.
            warn_large_rotation: If True (default), warns about rotations > 170°
                between consecutive waypoints, which may cause interpolation issues.

        Raises:
            ValueError: If timestamps and waypoints have mismatched lengths.
            ValueError: If waypoints don't match model's nq.
            ValueError: If fewer than 2 waypoints are provided.

        Note:
            The spline type is automatically reduced if there aren't enough
            waypoints (QUINTIC requires 6+, CUBIC requires 4+ waypoints).
        """
        timestamps = np.asarray(timestamps, dtype=np.float64)
        qpos_waypoints = np.asarray(qpos_waypoints, dtype=np.float64)

        if timestamps.ndim != 1:
            raise ValueError(f"timestamps must be 1D, got shape {timestamps.shape}")
        if qpos_waypoints.ndim != 2:
            raise ValueError(
                f"qpos_waypoints must be 2D (N, nq), got shape {qpos_waypoints.shape}"
            )
        if len(timestamps) != len(qpos_waypoints):
            raise ValueError(
                f"timestamps ({len(timestamps)}) and waypoints ({len(qpos_waypoints)}) "
                "must have same length"
            )
        if qpos_waypoints.shape[1] != model.nq:
            raise ValueError(
                f"waypoints have {qpos_waypoints.shape[1]} columns, expected nq={model.nq}"
            )

        # Map SplineType to scipy spline order (k parameter)
        spline_order_map = {
            SplineType.CUBIC: 3,
            SplineType.QUINTIC: 5,
        }
        spline_order = spline_order_map.get(spline_type, 5)

        # Automatically reduce spline order if too few waypoints
        # scipy requires k <= n_points - 1
        n_points = len(timestamps)
        if n_points < 2:
            raise ValueError(
                f"Need at least 2 waypoints for trajectory, got {n_points}"
            )
        max_order = n_points - 1
        if spline_order > max_order:
            spline_order = max(1, max_order)
            # Adjust stored spline_type to reflect actual order used
            if spline_order >= 5:
                spline_type = SplineType.QUINTIC
            else:
                spline_type = SplineType.CUBIC

        self._model = model
        self._timestamps = timestamps
        self._spline_type = spline_type
        self._joint_info = build_model_joint_info(model)

        # Convert qpos to qvel-space for spline fitting
        # Uses cumulative (absolute) rotation vectors for proper interpolation
        qvel_space, reference_quats = qpos_to_qvel_space(
            qpos_waypoints,
            self._joint_info,
            use_incremental=False,
        )
        self._reference_quats = reference_quats

        # Check for large rotations between consecutive waypoints
        if warn_large_rotation:
            qvel_incremental, _ = qpos_to_qvel_space(
                qpos_waypoints,
                self._joint_info,
                use_incremental=True,
            )
            for joint in self._joint_info.joints:
                if joint.joint_type in (0, 1):  # FREE or BALL
                    qvel_start = joint.qvel_start
                    if joint.joint_type == 0:  # FREE
                        rotvecs = qvel_incremental[:, qvel_start + 3 : qvel_start + 6]
                    else:  # BALL
                        rotvecs = qvel_incremental[:, qvel_start : qvel_start + 3]

                    has_large, large_indices = detect_large_rotation(
                        rotvecs, threshold_deg=170.0
                    )
                    if has_large:
                        warnings.warn(
                            f"Large rotation detected in joint '{joint.joint_name}' "
                            f"at waypoint indices {large_indices.tolist()}. "
                            "Consider adding intermediate waypoints for smoother "
                            "interpolation.",
                            UserWarning,
                            stacklevel=2,
                        )

        # Create spline in qvel-space
        self._spline = make_interp_spline(
            timestamps, qvel_space, k=spline_order, axis=0
        )

    def evaluate(self, t: float) -> JointSpaceTrajectoryPoint:
        """
        Evaluate trajectory at a single time.

        Args:
            t: Time to evaluate at. Clamped to valid bounds.

        Returns:
            JointSpaceTrajectoryPoint with qpos position, qvel velocity/acceleration.
        """
        # Clamp time to valid range
        t = float(np.clip(t, self._timestamps[0], self._timestamps[-1]))

        # Evaluate spline in qvel-space
        qvel_space_pos = self._spline(t)
        qvel_space_vel = self._spline(t, 1)  # First derivative
        qvel_space_acc = self._spline(t, 2)  # Second derivative

        # Convert position back to qpos-space (rotation vectors → quaternions)
        # Always use non-incremental since we store cumulative rotation vectors
        qpos = qvel_space_to_qpos(
            qvel_space_pos.reshape(1, -1),
            self._joint_info,
            use_incremental=False,
            reference_quats=self._reference_quats,
        )[0]

        # Velocity and acceleration come directly from spline derivatives
        # For rotation vector joints: rotvec_dot = ω (angular velocity)
        # The spline derivative gives us ω and α directly in qvel-space
        qvel = self._convert_derivatives_to_qvel(
            qvel_space_pos, qvel_space_vel, order=1
        )
        qacc = self._convert_derivatives_to_qvel(
            qvel_space_pos, qvel_space_acc, order=2
        )

        return JointSpaceTrajectoryPoint(
            time=t, position=qpos, velocity=qvel, acceleration=qacc
        )

    def evaluate_batch(
        self, times: Union[np.ndarray, list]
    ) -> JointSpaceTrajectorySequence:
        """
        Evaluate trajectory at multiple times (vectorized).

        Args:
            times: Array of times to evaluate at.

        Returns:
            JointSpaceTrajectorySequence with positions (N, nq),
            velocities (N, nv), accelerations (N, nv).
        """
        times = np.asarray(times, dtype=np.float64)
        times_clamped = np.clip(times, self._timestamps[0], self._timestamps[-1])

        n = len(times)

        # Batch evaluate spline
        qvel_space_pos = self._spline(times_clamped)
        qvel_space_vel = self._spline(times_clamped, 1)
        qvel_space_acc = self._spline(times_clamped, 2)

        # Convert positions back to qpos-space
        # Always use non-incremental since we store cumulative rotation vectors
        qpos = qvel_space_to_qpos(
            qvel_space_pos,
            self._joint_info,
            use_incremental=False,
            reference_quats=self._reference_quats,
        )

        # Convert derivatives to qvel
        qvel = np.empty((n, self._model.nv), dtype=np.float64)
        qacc = np.empty((n, self._model.nv), dtype=np.float64)

        for i in range(n):
            qvel[i] = self._convert_derivatives_to_qvel(
                qvel_space_pos[i], qvel_space_vel[i], order=1
            )
            qacc[i] = self._convert_derivatives_to_qvel(
                qvel_space_pos[i], qvel_space_acc[i], order=2
            )

        return JointSpaceTrajectorySequence(
            timestamps=times, positions=qpos, velocities=qvel, accelerations=qacc
        )

    def _convert_derivatives_to_qvel(
        self,
        qvel_space_pos: NDArray[np.floating],
        qvel_space_deriv: NDArray[np.floating],
        order: int,
    ) -> NDArray[np.floating]:
        """
        Convert qvel-space derivatives to proper qvel values.

        For hinge/slide joints: derivative is already the velocity/acceleration.
        For rotation vectors: apply the rotation vector to angular velocity correction.

        Args:
            qvel_space_pos: Current position in qvel-space (nv,).
            qvel_space_deriv: Derivative in qvel-space (nv,).
            order: Derivative order (1 for velocity, 2 for acceleration).

        Returns:
            qvel array (nv,).
        """
        qvel = qvel_space_deriv.copy()

        # For rotation vector joints, apply the correction term
        # ω = rotvec_to_angular_velocity(rotvec, rotvec_dot)
        for joint in self._joint_info.joints:
            if joint.joint_type == 0:  # FREE joint
                # Translation part: derivative is velocity/acceleration directly
                # Rotation part: needs correction
                rot_start = joint.qvel_start + 3
                rotvec = qvel_space_pos[rot_start : rot_start + 3]
                rotvec_deriv = qvel_space_deriv[rot_start : rot_start + 3]

                if order == 1:
                    # First derivative: rotvec_dot → ω
                    omega = rotvec_to_angular_velocity(
                        rotvec.reshape(1, -1), rotvec_deriv.reshape(1, -1)
                    )[0]
                    qvel[rot_start : rot_start + 3] = omega
                else:
                    # Second derivative: we need d/dt(ω)
                    # For now, approximate as the raw derivative
                    # A more accurate version would compute d/dt of the correction
                    qvel[rot_start : rot_start + 3] = rotvec_deriv

            elif joint.joint_type == 1:  # BALL joint
                rot_start = joint.qvel_start
                rotvec = qvel_space_pos[rot_start : rot_start + 3]
                rotvec_deriv = qvel_space_deriv[rot_start : rot_start + 3]

                if order == 1:
                    omega = rotvec_to_angular_velocity(
                        rotvec.reshape(1, -1), rotvec_deriv.reshape(1, -1)
                    )[0]
                    qvel[rot_start : rot_start + 3] = omega
                else:
                    qvel[rot_start : rot_start + 3] = rotvec_deriv

        return qvel

    @property
    def duration(self) -> float:
        """Total duration of trajectory."""
        return float(self._timestamps[-1] - self._timestamps[0])

    @property
    def nq(self) -> int:
        """Number of position coordinates (qpos dimension)."""
        return self._model.nq

    @property
    def nv(self) -> int:
        """Number of velocity coordinates (qvel dimension)."""
        return self._model.nv

    @property
    def time_bounds(self) -> tuple[float, float]:
        """Start and end times of trajectory."""
        return (float(self._timestamps[0]), float(self._timestamps[-1]))

    @property
    def joint_info(self) -> ModelJointInfo:
        """Joint mapping information."""
        return self._joint_info

    @property
    def spline_type(self) -> SplineType:
        """Spline type used for interpolation."""
        return self._spline_type


def create_mujoco_joint_trajectory(
    model: mujoco.MjModel,
    timestamps: NDArray[np.floating],
    qpos_waypoints: NDArray[np.floating],
    *,
    spline_type: SplineType = SplineType.QUINTIC,
    warn_large_rotation: bool = True,
) -> Union[SplineTrajectory, MuJoCoJointTrajectory]:
    """Create appropriate trajectory for a MuJoCo model.

    Factory function that automatically selects the right trajectory class:

    - **SplineTrajectory**: For models with only hinge/slide joints (nq == nv).
      More efficient since no quaternion conversion is needed.
    - **MuJoCoJointTrajectory**: For models with ball/free joints (nq != nv).
      Handles quaternion-to-rotation-vector conversion internally.

    Args:
        model: MuJoCo model defining the joint structure.
        timestamps: Time values for waypoints, shape (N,). Must be monotonically
            increasing.
        qpos_waypoints: Joint positions in qpos-space, shape (N, nq).
        spline_type: Type of spline interpolation. Default is QUINTIC for smooth
            acceleration (C4 continuity). Use CUBIC (C2) if fewer waypoints are
            available or smoothness is less critical.
        warn_large_rotation: If True (default), warns about rotations > 170°
            between consecutive waypoints.

    Returns:
        SplineTrajectory for hinge/slide-only models, MuJoCoJointTrajectory otherwise.

    Example:
        >>> # For a model with only hinge joints:
        >>> traj = create_mujoco_joint_trajectory(model, times, waypoints)
        >>> isinstance(traj, SplineTrajectory)  # True
        >>>
        >>> # For a model with a ball joint:
        >>> traj = create_mujoco_joint_trajectory(ball_model, times, waypoints)
        >>> isinstance(traj, MuJoCoJointTrajectory)  # True
    """
    if has_quaternion_joints(model):
        return MuJoCoJointTrajectory(
            model=model,
            timestamps=timestamps,
            qpos_waypoints=qpos_waypoints,
            spline_type=spline_type,
            warn_large_rotation=warn_large_rotation,
        )
    else:
        # For simple hinge-only models, use standard SplineTrajectory
        # Adjust spline type if not enough waypoints
        n_points = len(timestamps)
        actual_spline_type = spline_type

        # QUINTIC requires 6+ points, CUBIC requires 4+ points
        if spline_type == SplineType.QUINTIC and n_points < 6:
            actual_spline_type = SplineType.CUBIC if n_points >= 4 else SplineType.CUBIC

        return SplineTrajectory(
            positions=qpos_waypoints,
            timestamps=timestamps,
            spline_type=actual_spline_type,
        )
