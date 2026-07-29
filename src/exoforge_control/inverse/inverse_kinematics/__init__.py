# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Inverse Kinematics Module.

Provides solvers for computing joint configurations that achieve desired
end-effector poses. Supports position-only (3-DOF) and full pose (6-DOF)
targets with multiple algorithms optimized for different use cases.

Algorithms:
    - DLS (Damped Least-Squares): Fastest, good for real-time control
    - SVD (Singular Value Decomposition): Most robust near singularities
    - L-BFGS-B: Most accurate with explicit joint limit handling

Example:
    >>> from exoforge_control.inverse.inverse_kinematics import (
    ...     MuJoCoIKSolver,
    ...     IKTarget,
    ... )
    >>>
    >>> # Create solver
    >>> solver = MuJoCoIKSolver(model, data, joint_names=["j1", "j2", "j3"])
    >>>
    >>> # Define target
    >>> target = IKTarget.from_site_name(model, "end_effector", [0.3, 0.1, 0.5])
    >>>
    >>> # Solve
    >>> result = solver.solve(target)
    >>> if result.converged:
    ...     data.qpos[solver.qpos_indices] = result.joint_positions
"""

from exoforge_control.inverse.inverse_kinematics.ik_target import (
    IKTarget,
    MultiIKTarget,
    TargetType,
)
from exoforge_control.inverse.inverse_kinematics.inverse_kinematics_solver_abc import (
    IKAlgorithm,
    IKConfig,
    IKResult,
    InverseKinematicsSolver,
    JointType,
    NullSpaceObjective,
    joint_centering_objective,
)
from exoforge_control.inverse.inverse_kinematics.mujoco_ik_solver import (
    MuJoCoIKSolver,
    manipulability_objective,
)

__all__ = [
    # Target definitions
    "IKTarget",
    "MultiIKTarget",
    "TargetType",
    # Result and ABC
    "IKResult",
    "IKConfig",
    "InverseKinematicsSolver",
    "JointType",
    "IKAlgorithm",
    # MuJoCo implementation
    "MuJoCoIKSolver",
    # Null-space utilities
    "NullSpaceObjective",
    "joint_centering_objective",
    "manipulability_objective",
]
