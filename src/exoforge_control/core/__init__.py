# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
ExoForge Control Core Package.

Shared foundational components for control algorithms including:
- Forward dynamics model abstractions
- Trajectory generation utilities
- Common type definitions
- Normalization utilities
"""

from exoforge_control.core.control_types import (
    ControlBounds,
    CostFunctionConfig,
    DeviceType,
    SolverConfiguration,
    SolverResult,
    SolverStatus,
)

try:
    from exoforge_control.core.dynamics import ForwardDynamicsModel
except ImportError:  # pragma: no cover - jax optional
    ForwardDynamicsModel = None  # type: ignore[misc, assignment]
from exoforge_control.core.state_normalization import (
    ControlNormalizer,
    NormalizationParameters,
    StateNormalizer,
)
from exoforge_control.core.trajectory import (
    BoundaryCondition,
    ConstantTrajectory,
    LinearTrajectory,
    PolynomialTrajectory,
    SplineTrajectory,
    SplineType,
    TrajectoryGenerator,
    TrajectoryPoint,
    TrajectorySequence,
)

try:
    from exoforge_control.core.dynamics import NeuralDynamicsTorch2Jax
except ImportError:
    NeuralDynamicsTorch2Jax = None  # type: ignore[misc, assignment]

__all__ = [
    # Types
    "ControlBounds",
    "CostFunctionConfig",
    "SolverConfiguration",
    "SolverStatus",
    "SolverResult",
    "DeviceType",
    # Dynamics
    "ForwardDynamicsModel",
    "NeuralDynamicsTorch2Jax",
    # Trajectory
    "TrajectoryGenerator",
    "TrajectoryPoint",
    "TrajectorySequence",
    "PolynomialTrajectory",
    "ConstantTrajectory",
    "LinearTrajectory",
    "SplineTrajectory",
    "SplineType",
    "BoundaryCondition",
    # Normalization
    "NormalizationParameters",
    "StateNormalizer",
    "ControlNormalizer",
]
