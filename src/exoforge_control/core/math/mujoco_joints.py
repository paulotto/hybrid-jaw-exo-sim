# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo joint utilities for qpos/qvel space conversions.

This module provides MuJoCo-specific utilities for handling the relationship
between configuration space (qpos) and velocity space (qvel), particularly
for joints with quaternion representations (ball and free joints).

MuJoCo Joint Types:
    - FREE (type=0): 7 qpos (xyz + quaternion), 6 qvel (linear + angular velocity)
    - BALL (type=1): 4 qpos (quaternion), 3 qvel (angular velocity)
    - SLIDE (type=2): 1 qpos, 1 qvel
    - HINGE (type=3): 1 qpos, 1 qvel

Key Concept:
    For quaternion joints, nq ≠ nv. This module provides utilities to:
    1. Build index mappings between qpos and qvel spaces
    2. Convert qpos arrays to "qvel-space" representation (quaternions → rotation vectors)
    3. Convert back from qvel-space to qpos (rotation vectors → quaternions)

This enables using standard Euclidean interpolation (splines) on the
qvel-space representation, then converting back to qpos for simulation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from exoforge_control.core.math.quaternion import (
    detect_large_rotation,
    ensure_quat_continuity,
    quat_multiply,
    quat_normalize,
    quat_to_angular_velocity,
    quat_to_rotvec,
    rotvec_incremental,
    rotvec_to_quat,
)

if TYPE_CHECKING:
    from mujoco import MjModel


# =============================================================================
# Joint Type Constants
# =============================================================================

MJJNT_FREE = 0
MJJNT_BALL = 1
MJJNT_SLIDE = 2
MJJNT_HINGE = 3


# =============================================================================
# Data Classes
# =============================================================================


@dataclass(frozen=True, slots=True)
class JointInfo:
    """Information about a single joint's qpos/qvel mapping.

    Attributes:
        joint_id: Index of joint in model.
        joint_name: Name of joint.
        joint_type: MuJoCo joint type (0=FREE, 1=BALL, 2=SLIDE, 3=HINGE).
        qpos_start: Start index in qpos array.
        qpos_len: Number of qpos elements (7 for FREE, 4 for BALL, 1 otherwise).
        qvel_start: Start index in qvel array.
        qvel_len: Number of qvel elements (6 for FREE, 3 for BALL, 1 otherwise).
        has_quaternion: Whether joint uses quaternion representation.
        quat_offset: Offset of quaternion within qpos (3 for FREE, 0 for BALL).
    """

    joint_id: int
    joint_name: str
    joint_type: int
    qpos_start: int
    qpos_len: int
    qvel_start: int
    qvel_len: int
    has_quaternion: bool
    quat_offset: int = 0


@dataclass(frozen=True, slots=True)
class ModelJointInfo:
    """Complete joint mapping information for a MuJoCo model.

    Attributes:
        joints: List of JointInfo for each joint.
        nq: Total qpos dimension.
        nv: Total qvel dimension.
        has_quaternion_joints: Whether model has any quaternion joints.
        quaternion_joint_ids: Indices of joints with quaternions.
        euclidean_qpos_indices: qpos indices for Euclidean DOFs.
        euclidean_qvel_indices: qvel indices for Euclidean DOFs.
    """

    joints: tuple[JointInfo, ...]
    nq: int
    nv: int
    has_quaternion_joints: bool
    quaternion_joint_ids: tuple[int, ...]
    euclidean_qpos_indices: NDArray[np.intp]
    euclidean_qvel_indices: NDArray[np.intp]


# =============================================================================
# Joint Mapping Functions
# =============================================================================


def build_model_joint_info(model: "MjModel") -> ModelJointInfo:
    """Build complete joint mapping information for a MuJoCo model.

    This function extracts all joint information needed to convert between
    qpos and qvel representations.

    Args:
        model: MuJoCo model.

    Returns:
        ModelJointInfo containing complete mapping information.
    """
    joints = []
    quat_joint_ids = []
    euclidean_qpos = []
    euclidean_qvel = []

    for jid in range(model.njnt):
        jnt_type = int(model.jnt_type[jid])
        qpos_adr = int(model.jnt_qposadr[jid])
        qvel_adr = int(model.jnt_dofadr[jid])
        jnt_name = model.joint(jid).name

        if jnt_type == MJJNT_FREE:
            qpos_len, qvel_len = 7, 6
            has_quat = True
            quat_offset = 3
            # Translation is Euclidean
            euclidean_qpos.extend(range(qpos_adr, qpos_adr + 3))
            euclidean_qvel.extend(range(qvel_adr, qvel_adr + 3))
        elif jnt_type == MJJNT_BALL:
            qpos_len, qvel_len = 4, 3
            has_quat = True
            quat_offset = 0
        else:  # HINGE or SLIDE
            qpos_len, qvel_len = 1, 1
            has_quat = False
            quat_offset = 0
            euclidean_qpos.append(qpos_adr)
            euclidean_qvel.append(qvel_adr)

        if has_quat:
            quat_joint_ids.append(jid)

        joints.append(
            JointInfo(
                joint_id=jid,
                joint_name=jnt_name,
                joint_type=jnt_type,
                qpos_start=qpos_adr,
                qpos_len=qpos_len,
                qvel_start=qvel_adr,
                qvel_len=qvel_len,
                has_quaternion=has_quat,
                quat_offset=quat_offset,
            )
        )

    return ModelJointInfo(
        joints=tuple(joints),
        nq=model.nq,
        nv=model.nv,
        has_quaternion_joints=len(quat_joint_ids) > 0,
        quaternion_joint_ids=tuple(quat_joint_ids),
        euclidean_qpos_indices=np.array(euclidean_qpos, dtype=np.intp),
        euclidean_qvel_indices=np.array(euclidean_qvel, dtype=np.intp),
    )


def has_quaternion_joints(model: "MjModel") -> bool:
    """Check if model has any ball or free joints.

    Args:
        model: MuJoCo model.

    Returns:
        True if model contains ball or free joints.
    """
    for jid in range(model.njnt):
        if int(model.jnt_type[jid]) in (MJJNT_FREE, MJJNT_BALL):
            return True
    return False


# =============================================================================
# QPos/QVel Space Conversions
# =============================================================================


def qpos_to_qvel_space(
    qpos: NDArray[np.floating],
    model_info: ModelJointInfo,
    *,
    use_incremental: bool = True,
    warn_large_rotation: bool = True,
) -> tuple[NDArray[np.floating], dict[int, NDArray[np.floating]] | None]:
    """Convert qpos array(s) to qvel-space representation.

    This function converts quaternions to rotation vectors so that standard
    Euclidean interpolation (splines) can be used. The result has the same
    dimension as qvel (nv).

    For ball joints: quaternion (4D) → rotation vector (3D)
    For free joints: translation (3D) + quaternion (4D) → translation (3D) + rotation vector (3D)
    For hinge/slide: direct copy

    Args:
        qpos: Joint positions (N, nq) or (nq,).
        model_info: ModelJointInfo from build_model_joint_info().
        use_incremental: If True, use incremental rotation vectors (relative to
            previous frame) to avoid singularities. If False, use absolute
            rotation vectors (may have issues near θ=π). Defaults to True.
        warn_large_rotation: If True, warn about large rotations that may cause
            numerical issues.

    Returns:
        Tuple of:
        - qvel_space: qvel-space representation (N, nv) or (nv,).
        - reference_quats: Dict mapping joint_id -> initial quaternion for
            incremental mode reconstruction. None if no quaternion joints.

    Raises:
        ValueError: If qpos shape doesn't match model.
    """
    qpos = np.asarray(qpos, dtype=np.float64)
    single = qpos.ndim == 1
    if single:
        qpos = qpos.reshape(1, -1)

    n_timesteps, nq = qpos.shape
    if nq != model_info.nq:
        raise ValueError(f"qpos has {nq} columns, expected {model_info.nq} (model.nq)")

    # If no quaternion joints, nq == nv, just copy
    if not model_info.has_quaternion_joints:
        result = qpos.flatten() if single else qpos.copy()
        return result, None

    # Allocate output in qvel-space
    result = np.zeros((n_timesteps, model_info.nv), dtype=np.float64)
    reference_quats: dict[int, NDArray[np.floating]] = {}

    # Copy Euclidean DOFs directly
    if len(model_info.euclidean_qpos_indices) > 0:
        result[:, model_info.euclidean_qvel_indices] = qpos[
            :, model_info.euclidean_qpos_indices
        ]

    # Convert quaternion joints to rotation vectors
    for jid in model_info.quaternion_joint_ids:
        info = model_info.joints[jid]
        quat_start = info.qpos_start + info.quat_offset

        # Extract quaternions
        quats = qpos[:, quat_start : quat_start + 4]
        quats = quat_normalize(quats)
        quats = ensure_quat_continuity(quats)

        # Store reference quaternion for reconstruction
        reference_quats[jid] = quats[0].copy()

        # Check for large rotations
        if warn_large_rotation and n_timesteps > 1:
            has_large, indices = detect_large_rotation(quats)
            if has_large:
                warnings.warn(
                    f"Joint '{info.joint_name}' has large rotations (>170°) at "
                    f"segments {indices.tolist()}. This may cause numerical issues. "
                    f"Consider increasing trajectory resolution.",
                    RuntimeWarning,
                )

        # Convert to rotation vectors
        if use_incremental and n_timesteps > 1:
            # Incremental: first row is absolute, subsequent are incremental
            rotvecs = np.zeros((n_timesteps, 3), dtype=np.float64)
            rotvecs[0] = quat_to_rotvec(quats[0])
            for i in range(1, n_timesteps):
                rotvecs[i] = rotvec_incremental(quats[i - 1], quats[i])
        else:
            # Absolute rotation vectors
            rotvecs = quat_to_rotvec(quats)

        # Store in qvel-space
        qvel_start = info.qvel_start
        if info.joint_type == MJJNT_FREE:
            qvel_start += 3  # Angular velocity after linear velocity
        result[:, qvel_start : qvel_start + 3] = rotvecs

    if single:
        return result.flatten(), reference_quats
    return result, reference_quats


def qvel_space_to_qpos(
    qvel_space: NDArray[np.floating],
    model_info: ModelJointInfo,
    *,
    use_incremental: bool = True,
    reference_quats: dict[int, NDArray[np.floating]] | None = None,
) -> NDArray[np.floating]:
    """Convert qvel-space representation back to qpos.

    This function converts rotation vectors back to quaternions, reconstructing
    the qpos array from the qvel-space representation.

    Args:
        qvel_space: qvel-space representation (N, nv) or (nv,).
        model_info: ModelJointInfo from build_model_joint_info().
        use_incremental: If True, interpret rotation vectors as incremental
            (must match how qpos_to_qvel_space was called).
        reference_quats: Dict mapping joint_id -> initial quaternion from
            qpos_to_qvel_space. Required for incremental mode reconstruction.

    Returns:
        qpos array (N, nq) or (nq,).
    """
    qvel_space = np.asarray(qvel_space, dtype=np.float64)
    single = qvel_space.ndim == 1
    if single:
        qvel_space = qvel_space.reshape(1, -1)

    n_timesteps, nv = qvel_space.shape
    if nv != model_info.nv:
        raise ValueError(
            f"qvel_space has {nv} columns, expected {model_info.nv} (model.nv)"
        )

    # If no quaternion joints, nq == nv, just copy
    if not model_info.has_quaternion_joints:
        return qvel_space.flatten() if single else qvel_space.copy()

    # Allocate output in qpos-space
    result = np.zeros((n_timesteps, model_info.nq), dtype=np.float64)

    # Copy Euclidean DOFs directly
    if len(model_info.euclidean_qpos_indices) > 0:
        result[:, model_info.euclidean_qpos_indices] = qvel_space[
            :, model_info.euclidean_qvel_indices
        ]

    # Convert rotation vectors back to quaternions
    for jid in model_info.quaternion_joint_ids:
        info = model_info.joints[jid]

        # Extract rotation vectors
        qvel_start = info.qvel_start
        if info.joint_type == MJJNT_FREE:
            qvel_start += 3
        rotvecs = qvel_space[:, qvel_start : qvel_start + 3]

        # Get reference quaternion for incremental mode
        # Note: q_ref computed but not currently used (may be needed for future quaternion-based filtering)
        if reference_quats is not None and jid in reference_quats:
            _q_ref = quat_normalize(reference_quats[jid])  # noqa: F841
        else:
            _q_ref = np.array([1.0, 0.0, 0.0, 0.0])  # noqa: F841

        # Convert to quaternions
        if use_incremental and n_timesteps > 1:
            # First frame uses absolute rotvec from reference
            quats = np.zeros((n_timesteps, 4), dtype=np.float64)
            quats[0] = quat_normalize(rotvec_to_quat(rotvecs[0]))
            # Subsequent frames accumulate incremental rotations
            for i in range(1, n_timesteps):
                delta_q = rotvec_to_quat(rotvecs[i])
                quats[i] = quat_normalize(quat_multiply(quats[i - 1], delta_q))
        else:
            quats = rotvec_to_quat(rotvecs)

        # Store quaternions in qpos
        quat_start = info.qpos_start + info.quat_offset
        result[:, quat_start : quat_start + 4] = quat_normalize(quats)

    return result.flatten() if single else result


# =============================================================================
# Derivative Conversions (for completeness with existing API)
# =============================================================================


def convert_qpos_derivatives_to_qvel(
    model: "MjModel",
    positions: NDArray[np.floating],
    qpos_velocities: NDArray[np.floating],
    qpos_accelerations: NDArray[np.floating] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating] | None]:
    """Convert qpos-space derivatives to qvel-space.

    This function converts quaternion derivatives (q̇, q̈) to angular
    velocities (ω, α) for ball and free joints.

    Note:
        For trajectory generation, prefer using qpos_to_qvel_space() with
        spline fitting, which gives smoother derivatives. This function is
        provided for compatibility when you already have qpos derivatives.

    Args:
        model: MuJoCo model.
        positions: Joint positions (N, nq).
        qpos_velocities: qpos derivatives (N, nq).
        qpos_accelerations: Optional qpos second derivatives (N, nq).

    Returns:
        Tuple of (velocities, accelerations) in qvel-space (N, nv).
    """
    model_info = build_model_joint_info(model)
    n_timesteps = positions.shape[0]

    if not model_info.has_quaternion_joints:
        return qpos_velocities.copy(), (
            qpos_accelerations.copy() if qpos_accelerations is not None else None
        )

    # Allocate outputs
    velocities = np.zeros((n_timesteps, model_info.nv), dtype=np.float64)
    accelerations = (
        np.zeros((n_timesteps, model_info.nv), dtype=np.float64)
        if qpos_accelerations is not None
        else None
    )

    # Copy Euclidean DOFs
    if len(model_info.euclidean_qpos_indices) > 0:
        velocities[:, model_info.euclidean_qvel_indices] = qpos_velocities[
            :, model_info.euclidean_qpos_indices
        ]
        if accelerations is not None and qpos_accelerations is not None:
            accelerations[:, model_info.euclidean_qvel_indices] = qpos_accelerations[
                :, model_info.euclidean_qpos_indices
            ]

    # Convert quaternion derivatives to angular velocities
    for jid in model_info.quaternion_joint_ids:
        info = model_info.joints[jid]
        quat_start = info.qpos_start + info.quat_offset
        qvel_start = info.qvel_start
        if info.joint_type == MJJNT_FREE:
            qvel_start += 3

        # Extract quaternions and derivatives
        quats = quat_normalize(positions[:, quat_start : quat_start + 4])
        quat_dots = qpos_velocities[:, quat_start : quat_start + 4]

        # Convert to angular velocity
        omega = quat_to_angular_velocity(quats, quat_dots)
        velocities[:, qvel_start : qvel_start + 3] = omega

        if accelerations is not None and qpos_accelerations is not None:
            quat_ddots = qpos_accelerations[:, quat_start : quat_start + 4]
            # α ≈ 2·Im(q*⊗q̈) (approximation for unit quaternions)
            alpha = quat_to_angular_velocity(quats, quat_ddots)
            accelerations[:, qvel_start : qvel_start + 3] = alpha

    return velocities, accelerations


def normalize_qpos_quaternions(
    model: "MjModel",
    qpos: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Normalize all quaternions in a qpos array.

    Args:
        model: MuJoCo model.
        qpos: Joint positions (N, nq) or (nq,).

    Returns:
        qpos with normalized quaternions.
    """
    model_info = build_model_joint_info(model)
    qpos = np.asarray(qpos, dtype=np.float64)

    single = qpos.ndim == 1
    if single:
        qpos = qpos.reshape(1, -1)

    result = qpos.copy()

    for jid in model_info.quaternion_joint_ids:
        info = model_info.joints[jid]
        quat_start = info.qpos_start + info.quat_offset
        result[:, quat_start : quat_start + 4] = quat_normalize(
            result[:, quat_start : quat_start + 4]
        )

    return result.flatten() if single else result
