# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Inverse Dynamics Computation.

Provides abstract base class and MuJoCo implementation for computing
required joint torques from desired accelerations.
"""

from exoforge_control.inverse.inverse_dynamics.inverse_dynamics_solver_abc import (
    InverseDynamicsResult,
    InverseDynamicsSolver,
)
from exoforge_control.inverse.inverse_dynamics.mujoco_inverse_dynamics import (
    MuJoCoInverseDynamicsSolver,
)

__all__ = [
    "InverseDynamicsSolver",
    "InverseDynamicsResult",
    "MuJoCoInverseDynamicsSolver",
]
