# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Trajectory Generation Utilities.

Provides reference trajectory generators for control algorithms,
including polynomial interpolation, splines, and derivative computation.

All trajectories implement a unified interface via TrajectoryGenerator ABC:
- evaluate(t) -> TrajectoryPoint: Single time evaluation
- evaluate_batch(times) -> TrajectorySequence: Efficient batch evaluation
- sample(dt) -> TrajectorySequence: Uniform sampling

Data structures:
- TrajectoryPoint: Single point with position, velocity, acceleration
- TrajectorySequence: Batch of points for efficient processing

For MuJoCo models with quaternion joints (ball, free), use:
- JointSpaceTrajectoryABC: Abstract base for trajectories with nq ≠ nv
- MuJoCoJointTrajectory: Rotation vector spline interpolation (smooth ω, α)
- create_mujoco_joint_trajectory(): Factory that picks optimal implementation
"""

from exoforge_control.core.trajectory.mujoco_joint_trajectory import (
    MuJoCoJointTrajectory,
    create_mujoco_joint_trajectory,
)
from exoforge_control.core.trajectory.polynomial_trajectory import (
    ConstantTrajectory,
    LinearTrajectory,
    PolynomialTrajectory,
)
from exoforge_control.core.trajectory.spline_trajectory import (
    BoundaryCondition,
    SplineTrajectory,
    SplineType,
)
from exoforge_control.core.trajectory.trajectory_generator_abc import (
    JointSpaceTrajectoryABC,
    JointSpaceTrajectoryPoint,
    JointSpaceTrajectorySequence,
    TrajectoryGenerator,
    TrajectoryPoint,
    TrajectorySequence,
)

__all__ = [
    # Base classes and data structures
    "TrajectoryGenerator",
    "TrajectoryPoint",
    "TrajectorySequence",
    # Joint space trajectory (nq ≠ nv support)
    "JointSpaceTrajectoryABC",
    "JointSpaceTrajectoryPoint",
    "JointSpaceTrajectorySequence",
    # Polynomial trajectories
    "PolynomialTrajectory",
    "ConstantTrajectory",
    "LinearTrajectory",
    # Spline trajectories
    "SplineTrajectory",
    "SplineType",
    "BoundaryCondition",
    # MuJoCo joint trajectory (quaternion handling)
    "MuJoCoJointTrajectory",
    "create_mujoco_joint_trajectory",
]
