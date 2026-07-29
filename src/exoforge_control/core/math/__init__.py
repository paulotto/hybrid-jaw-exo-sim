# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Mathematical utilities for exoforge_control.

This module provides mathematical utilities organized into:

1. **Pure Quaternion Math** (quaternion.py):
   - Quaternion operations: normalize, multiply, conjugate
   - Rotation vector conversions: quat_to_rotvec, rotvec_to_quat
   - SLERP interpolation
   - Angular velocity conversions

2. **MuJoCo Joint Utilities** (mujoco_joints.py):
   - Joint mapping between qpos and qvel spaces
   - qpos ↔ qvel-space conversions for quaternion joints
   - Derivative conversions for ball/free joints
"""

# Pure quaternion math (simulator-independent)
# MuJoCo-specific joint utilities
from exoforge_control.core.math.mujoco_joints import (
    MJJNT_BALL,
    # Joint type constants
    MJJNT_FREE,
    MJJNT_HINGE,
    MJJNT_SLIDE,
    # Data classes
    JointInfo,
    ModelJointInfo,
    # Joint mapping
    build_model_joint_info,
    # Derivative conversions
    convert_qpos_derivatives_to_qvel,
    has_quaternion_joints,
    normalize_qpos_quaternions,
    # Space conversions
    qpos_to_qvel_space,
    qvel_space_to_qpos,
)
from exoforge_control.core.math.quaternion import (
    angular_velocity_to_quat_dot,
    detect_large_rotation,
    ensure_quat_continuity,
    quat_angle_between,
    quat_conjugate,
    quat_from_axis_angle,
    # Utilities
    quat_identity,
    quat_multiply,
    # Core operations
    quat_normalize,
    # SLERP interpolation
    quat_slerp,
    quat_slerp_batch,
    # Angular velocity
    quat_to_angular_velocity,
    # Rotation vector conversions
    quat_to_rotvec,
    rotvec_cumulative_to_quat,
    rotvec_incremental,
    rotvec_to_angular_velocity,
    rotvec_to_quat,
)

__all__ = [
    # Pure quaternion math
    "quat_normalize",
    "quat_conjugate",
    "quat_multiply",
    "quat_angle_between",
    "quat_to_rotvec",
    "rotvec_to_quat",
    "rotvec_incremental",
    "rotvec_cumulative_to_quat",
    "quat_slerp",
    "quat_slerp_batch",
    "quat_to_angular_velocity",
    "angular_velocity_to_quat_dot",
    "rotvec_to_angular_velocity",
    "quat_identity",
    "quat_from_axis_angle",
    "ensure_quat_continuity",
    "detect_large_rotation",
    # MuJoCo joint utilities
    "JointInfo",
    "ModelJointInfo",
    "MJJNT_FREE",
    "MJJNT_BALL",
    "MJJNT_SLIDE",
    "MJJNT_HINGE",
    "build_model_joint_info",
    "has_quaternion_joints",
    "qpos_to_qvel_space",
    "qvel_space_to_qpos",
    "convert_qpos_derivatives_to_qvel",
    "normalize_qpos_quaternions",
]
