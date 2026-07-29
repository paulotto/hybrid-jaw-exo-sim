# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Pure quaternion mathematics utilities.

This module provides simulator-independent quaternion operations for
rotation representation, interpolation, and conversion. All functions
are vectorized for efficient batch processing.

Quaternion Convention:
    - Format: [w, x, y, z] where w is the scalar part
    - Unit quaternions represent rotations on S³
    - Right-hand rotation convention

Rotation Vector Convention:
    - Format: [rx, ry, rz] = θ * axis
    - θ = rotation angle (radians)
    - axis = unit rotation axis
    - Singularity at θ = ±π (gimbal lock region)

Key Functions:
    - quat_normalize: Normalize quaternion(s) to unit length
    - quat_multiply: Quaternion multiplication (Hamilton product)
    - quat_conjugate: Quaternion conjugate (inverse for unit quaternions)
    - quat_to_rotvec: Convert quaternion to rotation vector
    - rotvec_to_quat: Convert rotation vector to quaternion
    - quat_slerp: Spherical linear interpolation
    - quat_to_angular_velocity: Convert q, q̇ to angular velocity ω
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# =============================================================================
# Core Quaternion Operations
# =============================================================================


def quat_normalize(
    q: NDArray[np.floating],
    eps: float = 1e-10,
) -> NDArray[np.floating]:
    """Normalize quaternion(s) to unit length.

    Args:
        q: Quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
        eps: Small value to prevent division by zero.

    Returns:
        Normalized quaternion(s), same shape as input.
    """
    q = np.asarray(q, dtype=np.float64)
    single = q.ndim == 1
    if single:
        q = q.reshape(1, 4)

    norms = np.linalg.norm(q, axis=1, keepdims=True)
    norms = np.where(norms < eps, 1.0, norms)
    result = q / norms

    return result.flatten() if single else result


def quat_conjugate(q: NDArray[np.floating]) -> NDArray[np.floating]:
    """Compute quaternion conjugate.

    For unit quaternions, the conjugate equals the inverse.

    Args:
        q: Quaternion(s) [w, x, y, z], shape (4,) or (N, 4).

    Returns:
        Conjugate quaternion(s) [w, -x, -y, -z], same shape as input.
    """
    q = np.asarray(q, dtype=np.float64)
    result = q.copy()
    if q.ndim == 1:
        result[1:] *= -1
    else:
        result[:, 1:] *= -1
    return result


def quat_multiply(
    q1: NDArray[np.floating],
    q2: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Quaternion multiplication (Hamilton product).

    Computes q1 ⊗ q2 using the Hamilton product convention.

    Args:
        q1: First quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
        q2: Second quaternion(s) [w, x, y, z], shape (4,) or (N, 4).

    Returns:
        Product quaternion(s), same shape as inputs.
    """
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)

    single = q1.ndim == 1
    if single:
        q1 = q1.reshape(1, 4)
        q2 = q2.reshape(1, 4)

    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

    result = np.empty_like(q1)
    result[:, 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    result[:, 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    result[:, 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    result[:, 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return result.flatten() if single else result


def quat_angle_between(
    q1: NDArray[np.floating],
    q2: NDArray[np.floating],
) -> NDArray[np.floating] | float:
    """Compute rotation angle between two quaternions.

    Args:
        q1: First quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
        q2: Second quaternion(s) [w, x, y, z], shape (4,) or (N, 4).

    Returns:
        Rotation angle(s) in radians, shape () or (N,).
    """
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)

    single = q1.ndim == 1
    if single:
        q1 = q1.reshape(1, 4)
        q2 = q2.reshape(1, 4)

    # Normalize
    q1 = quat_normalize(q1)
    q2 = quat_normalize(q2)

    # |q1 · q2| = cos(θ/2)
    dot = np.abs(np.sum(q1 * q2, axis=1))
    dot = np.clip(dot, 0.0, 1.0)
    angle = 2.0 * np.arccos(dot)

    return float(angle[0]) if single else angle


# =============================================================================
# Rotation Vector Conversions
# =============================================================================


def quat_to_rotvec(
    q: NDArray[np.floating],
    eps: float = 1e-10,
) -> NDArray[np.floating]:
    """Convert quaternion to rotation vector.

    The rotation vector rv = θ * axis, where θ is the rotation angle
    and axis is the unit rotation axis.

    Warning:
        Has singularity at θ = ±π. For trajectories, use incremental
        rotation vectors (rotvec_incremental) to avoid this.

    Args:
        q: Quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
        eps: Small value for numerical stability.

    Returns:
        Rotation vector(s) [rx, ry, rz], shape (3,) or (N, 3).
    """
    q = np.asarray(q, dtype=np.float64)
    single = q.ndim == 1
    if single:
        q = q.reshape(1, 4)

    # Normalize
    q = quat_normalize(q)

    # Ensure positive scalar part (w >= 0) for unique representation
    mask = q[:, 0] < 0
    q[mask] = -q[mask]

    w = q[:, 0]
    xyz = q[:, 1:4]

    # θ = 2 * arctan2(|xyz|, w)
    xyz_norm = np.linalg.norm(xyz, axis=1, keepdims=True)
    xyz_norm_flat = xyz_norm.flatten()

    # Handle near-identity quaternions
    result = np.zeros((len(q), 3), dtype=np.float64)

    # For small rotations: rv ≈ 2 * xyz (Taylor expansion)
    small_mask = xyz_norm_flat < eps
    result[small_mask] = 2.0 * xyz[small_mask]

    # For larger rotations: rv = θ * axis
    large_mask = ~small_mask
    if np.any(large_mask):
        theta = 2.0 * np.arctan2(xyz_norm_flat[large_mask], w[large_mask])
        axis = xyz[large_mask] / xyz_norm[large_mask]
        result[large_mask] = theta[:, np.newaxis] * axis

    return result.flatten() if single else result


def rotvec_to_quat(
    rv: NDArray[np.floating],
    eps: float = 1e-10,
) -> NDArray[np.floating]:
    """Convert rotation vector to quaternion.

    Args:
        rv: Rotation vector(s) [rx, ry, rz], shape (3,) or (N, 3).
        eps: Small value for numerical stability.

    Returns:
        Quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
    """
    rv = np.asarray(rv, dtype=np.float64)
    single = rv.ndim == 1
    if single:
        rv = rv.reshape(1, 3)

    theta = np.linalg.norm(rv, axis=1)
    result = np.zeros((len(rv), 4), dtype=np.float64)

    # Handle near-zero rotations
    small_mask = theta < eps
    result[small_mask, 0] = 1.0
    result[small_mask, 1:4] = 0.5 * rv[small_mask]  # Taylor expansion

    # Handle larger rotations
    large_mask = ~small_mask
    if np.any(large_mask):
        half_theta = 0.5 * theta[large_mask]
        axis = rv[large_mask] / theta[large_mask, np.newaxis]
        result[large_mask, 0] = np.cos(half_theta)
        result[large_mask, 1:4] = np.sin(half_theta)[:, np.newaxis] * axis

    return result.flatten() if single else result


def rotvec_incremental(
    q_prev: NDArray[np.floating],
    q_curr: NDArray[np.floating],
    eps: float = 1e-10,
) -> NDArray[np.floating]:
    """Compute incremental rotation vector from q_prev to q_curr.

    This avoids the singularity at θ=π by computing the relative rotation
    between consecutive quaternions, which is typically small for smooth
    trajectories.

    The incremental rotation vector represents the rotation from q_prev to q_curr:
        q_curr = q_prev ⊗ exp(0.5 * [0, rv])

    Args:
        q_prev: Previous quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
        q_curr: Current quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
        eps: Small value for numerical stability.

    Returns:
        Incremental rotation vector(s) [rx, ry, rz], shape (3,) or (N, 3).
    """
    q_prev = np.asarray(q_prev, dtype=np.float64)
    q_curr = np.asarray(q_curr, dtype=np.float64)

    single = q_prev.ndim == 1
    if single:
        q_prev = q_prev.reshape(1, 4)
        q_curr = q_curr.reshape(1, 4)

    # Compute relative quaternion: q_rel = q_prev* ⊗ q_curr
    q_rel = quat_multiply(quat_conjugate(q_prev), q_curr)

    # Convert to rotation vector
    result = quat_to_rotvec(q_rel, eps=eps)

    return result.flatten() if single else result


def rotvec_cumulative_to_quat(
    rv_incremental: NDArray[np.floating],
    q_initial: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """Convert sequence of incremental rotation vectors to quaternions.

    Given incremental rotation vectors rv[i] representing rotation from
    frame i to frame i+1, compute the absolute quaternion at each frame.

    Args:
        rv_incremental: Incremental rotation vectors (N-1, 3).
        q_initial: Initial quaternion [w, x, y, z]. Defaults to identity.

    Returns:
        Quaternions (N, 4) at each timestep.
    """
    rv_incremental = np.asarray(rv_incremental, dtype=np.float64)
    n_segments = len(rv_incremental)
    n_points = n_segments + 1

    if q_initial is None:
        q_initial = np.array([1.0, 0.0, 0.0, 0.0])
    q_initial = quat_normalize(q_initial)

    quats = np.zeros((n_points, 4), dtype=np.float64)
    quats[0] = q_initial

    for i in range(n_segments):
        q_rel = rotvec_to_quat(rv_incremental[i])
        quats[i + 1] = quat_normalize(quat_multiply(quats[i], q_rel))

    return quats


# =============================================================================
# SLERP Interpolation
# =============================================================================


def quat_slerp(
    q0: NDArray[np.floating],
    q1: NDArray[np.floating],
    t: float | NDArray[np.floating],
    shortest_path: bool = True,
) -> NDArray[np.floating]:
    """Spherical linear interpolation between quaternions.

    SLERP provides constant angular velocity interpolation along the
    geodesic on S³.

    Args:
        q0: Start quaternion [w, x, y, z], shape (4,).
        q1: End quaternion [w, x, y, z], shape (4,).
        t: Interpolation parameter(s) in [0, 1], scalar or (N,).
        shortest_path: If True, take shortest path (flip q1 if needed).

    Returns:
        Interpolated quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
    """
    q0 = quat_normalize(np.asarray(q0, dtype=np.float64))
    q1 = quat_normalize(np.asarray(q1, dtype=np.float64))
    t = np.asarray(t, dtype=np.float64)

    scalar_t = t.ndim == 0
    if scalar_t:
        t = t.reshape(1)

    # Compute dot product
    dot = np.dot(q0, q1)

    # Take shortest path
    if shortest_path and dot < 0:
        q1 = -q1
        dot = -dot

    # Clamp dot product
    dot = np.clip(dot, -1.0, 1.0)

    # For nearly identical quaternions, use linear interpolation
    if dot > 0.9995:
        result = q0 + np.outer(t, q1 - q0)
        result = result / np.linalg.norm(result, axis=1, keepdims=True)
        return result.flatten() if scalar_t else result

    # SLERP formula
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)

    theta = theta_0 * t
    sin_theta = np.sin(theta)

    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0

    result = np.outer(s0, q0) + np.outer(s1, q1)

    return result.flatten() if scalar_t else result


def quat_slerp_batch(
    q0: NDArray[np.floating],
    q1: NDArray[np.floating],
    t: NDArray[np.floating],
    shortest_path: bool = True,
) -> NDArray[np.floating]:
    """Batch SLERP for arrays of quaternion pairs.

    Vectorized SLERP for N quaternion pairs with corresponding t values.

    Args:
        q0: Start quaternions (N, 4).
        q1: End quaternions (N, 4).
        t: Interpolation parameters (N,) in [0, 1].
        shortest_path: If True, take shortest path for each pair.

    Returns:
        Interpolated quaternions (N, 4).
    """
    q0 = quat_normalize(np.asarray(q0, dtype=np.float64))
    q1 = quat_normalize(np.asarray(q1, dtype=np.float64))
    t = np.asarray(t, dtype=np.float64)

    n = len(q0)
    if q1.shape[0] != n or len(t) != n:
        raise ValueError("q0, q1, and t must have same length")

    # Compute dot products
    dot = np.sum(q0 * q1, axis=1)

    # Take shortest path
    if shortest_path:
        flip_mask = dot < 0
        q1[flip_mask] = -q1[flip_mask]
        dot[flip_mask] = -dot[flip_mask]

    dot = np.clip(dot, -1.0, 1.0)

    # Initialize result
    result = np.zeros((n, 4), dtype=np.float64)

    # Linear interpolation for very close quaternions
    close_mask = dot > 0.9995
    if np.any(close_mask):
        lerp_result = q0[close_mask] + t[close_mask, np.newaxis] * (
            q1[close_mask] - q0[close_mask]
        )
        result[close_mask] = lerp_result / np.linalg.norm(
            lerp_result, axis=1, keepdims=True
        )

    # SLERP for others
    slerp_mask = ~close_mask
    if np.any(slerp_mask):
        theta_0 = np.arccos(dot[slerp_mask])
        sin_theta_0 = np.sin(theta_0)
        theta = theta_0 * t[slerp_mask]
        sin_theta = np.sin(theta)

        s0 = np.cos(theta) - dot[slerp_mask] * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0

        result[slerp_mask] = (
            s0[:, np.newaxis] * q0[slerp_mask] + s1[:, np.newaxis] * q1[slerp_mask]
        )

    return result


# =============================================================================
# Angular Velocity Conversions
# =============================================================================


def quat_to_angular_velocity(
    q: NDArray[np.floating],
    q_dot: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Convert quaternion and its derivative to angular velocity.

    The relationship between quaternion derivative and angular velocity:
        q̇ = ½ · q ⊗ [0, ω]
    Solving for ω:
        ω = 2 · Im(q* ⊗ q̇)

    Args:
        q: Quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
        q_dot: Quaternion derivative(s), same shape as q.

    Returns:
        Angular velocity [ωx, ωy, ωz], shape (3,) or (N, 3).
    """
    q = np.asarray(q, dtype=np.float64)
    q_dot = np.asarray(q_dot, dtype=np.float64)

    single = q.ndim == 1
    if single:
        q = q.reshape(1, 4)
        q_dot = q_dot.reshape(1, 4)

    # Normalize quaternion
    q = quat_normalize(q)

    # q* ⊗ q̇ - we only need the imaginary part
    q_conj = quat_conjugate(q)
    product = quat_multiply(q_conj, q_dot)

    # ω = 2 · Im(q* ⊗ q̇)
    omega = 2.0 * product[:, 1:4]

    return omega.flatten() if single else omega


def angular_velocity_to_quat_dot(
    q: NDArray[np.floating],
    omega: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Convert angular velocity to quaternion derivative.

    The relationship:
        q̇ = ½ · q ⊗ [0, ω]

    Args:
        q: Quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
        omega: Angular velocity [ωx, ωy, ωz], shape (3,) or (N, 3).

    Returns:
        Quaternion derivative(s), same shape as q.
    """
    q = np.asarray(q, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)

    single = q.ndim == 1
    if single:
        q = q.reshape(1, 4)
        omega = omega.reshape(1, 3)

    # Normalize quaternion
    q = quat_normalize(q)

    # Create pure quaternion [0, ω]
    omega_quat = np.zeros((len(q), 4), dtype=np.float64)
    omega_quat[:, 1:4] = omega

    # q̇ = ½ · q ⊗ [0, ω]
    q_dot = 0.5 * quat_multiply(q, omega_quat)

    return q_dot.flatten() if single else q_dot


def rotvec_to_angular_velocity(
    rv: NDArray[np.floating],
    rv_dot: NDArray[np.floating],
    eps: float = 1e-10,
) -> NDArray[np.floating]:
    """Convert rotation vector and its derivative to angular velocity.

    For rotation vector rv = θ * axis:
        ω = rv̇ + (1 - sinc(θ)/sinc²(θ/2)) * (rv × rv̇) / θ²

    For small θ, this simplifies to ω ≈ rv̇.

    Args:
        rv: Rotation vector(s) [rx, ry, rz], shape (3,) or (N, 3).
        rv_dot: Rotation vector derivative(s), same shape as rv.
        eps: Small value for numerical stability.

    Returns:
        Angular velocity [ωx, ωy, ωz], same shape as rv.
    """
    rv = np.asarray(rv, dtype=np.float64)
    rv_dot = np.asarray(rv_dot, dtype=np.float64)

    single = rv.ndim == 1
    if single:
        rv = rv.reshape(1, 3)
        rv_dot = rv_dot.reshape(1, 3)

    theta = np.linalg.norm(rv, axis=1, keepdims=True)
    theta_sq = theta**2

    # For small angles: ω ≈ rv̇
    small_mask = (theta < eps).flatten()

    result = rv_dot.copy()

    # For larger angles: apply correction
    large_mask = ~small_mask
    if np.any(large_mask):
        theta_l = theta[large_mask].flatten()
        theta_sq_l = theta_sq[large_mask].flatten()

        # sinc(x) = sin(x)/x, sinc²(x/2) = sin²(x/2)/(x/2)²
        sinc_theta = np.sin(theta_l) / theta_l
        half_theta = theta_l / 2
        sinc_half_sq = (np.sin(half_theta) / half_theta) ** 2

        coeff = (1.0 - sinc_theta / sinc_half_sq) / theta_sq_l

        # rv × rv̇
        cross = np.cross(rv[large_mask], rv_dot[large_mask])
        result[large_mask] = rv_dot[large_mask] + coeff[:, np.newaxis] * cross

    return result.flatten() if single else result


# =============================================================================
# Utility Functions
# =============================================================================


def quat_identity(n: int | None = None) -> NDArray[np.floating]:
    """Return identity quaternion(s).

    Args:
        n: Number of quaternions. If None, returns single quaternion.

    Returns:
        Identity quaternion(s) [1, 0, 0, 0], shape (4,) or (N, 4).
    """
    if n is None:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    result = np.zeros((n, 4), dtype=np.float64)
    result[:, 0] = 1.0
    return result


def quat_from_axis_angle(
    axis: NDArray[np.floating],
    angle: float | NDArray[np.floating],
) -> NDArray[np.floating]:
    """Create quaternion from axis-angle representation.

    Args:
        axis: Rotation axis [x, y, z], shape (3,) or (N, 3).
        angle: Rotation angle(s) in radians, scalar or (N,).

    Returns:
        Quaternion(s) [w, x, y, z], shape (4,) or (N, 4).
    """
    axis = np.asarray(axis, dtype=np.float64)
    angle = np.asarray(angle, dtype=np.float64)

    single = axis.ndim == 1
    if single:
        axis = axis.reshape(1, 3)
        angle = angle.reshape(1)

    # Normalize axis
    axis_norm = np.linalg.norm(axis, axis=1, keepdims=True)
    axis_norm = np.where(axis_norm < 1e-10, 1.0, axis_norm)
    axis = axis / axis_norm

    half_angle = 0.5 * angle
    result = np.zeros((len(axis), 4), dtype=np.float64)
    result[:, 0] = np.cos(half_angle)
    result[:, 1:4] = np.sin(half_angle)[:, np.newaxis] * axis

    return result.flatten() if single else result


def ensure_quat_continuity(
    quats: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Ensure quaternion continuity by flipping signs to avoid jumps.

    Quaternions q and -q represent the same rotation. This function
    ensures the dot product between consecutive quaternions is positive,
    preventing sudden sign flips.

    Args:
        quats: Quaternion sequence (N, 4).

    Returns:
        Quaternions with consistent signs (N, 4).
    """
    quats = np.asarray(quats, dtype=np.float64).copy()

    for i in range(1, len(quats)):
        if np.dot(quats[i - 1], quats[i]) < 0:
            quats[i] = -quats[i]

    return quats


def detect_large_rotation(
    values: NDArray[np.floating],
    threshold_deg: float = 170.0,
) -> tuple[bool, NDArray[np.intp]]:
    """Detect large rotations between consecutive quaternions.

    Large rotations (close to 180°) can cause singularities in
    rotation vector representation.

    Args:
        values: Either quaternion sequence (N, 4) or rotation vector sequence (N, 3).
            If rotation vectors, they are converted to quaternions first.
        threshold_deg: Threshold angle in degrees.

    Returns:
        Tuple of (has_large_rotation, indices) where indices are the
        segment indices with large rotations.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)

    # Detect if input is quaternions (4D) or rotation vectors (3D)
    if values.shape[1] == 3:
        # Convert rotation vectors to quaternions
        quats = rotvec_to_quat(values)
    elif values.shape[1] == 4:
        quats = values
    else:
        raise ValueError(f"Expected (N, 3) or (N, 4), got {values.shape}")

    quats = quat_normalize(quats)
    quats = ensure_quat_continuity(quats)

    threshold_rad = np.deg2rad(threshold_deg)
    large_indices = []

    for i in range(len(quats) - 1):
        angle = quat_angle_between(quats[i], quats[i + 1])
        if angle > threshold_rad:
            large_indices.append(i)

    indices = np.array(large_indices, dtype=np.intp)
    return len(indices) > 0, indices
