# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
ExoForge Control Package.

A modular control framework for robotic exoskeletons supporting:

- **core**: Shared types, dynamics models, trajectory generators
- **inverse**: Inverse dynamics computation and actuator mapping
- **pid**: PID controllers with gain scheduling
- **tracking**: Actuator-length trajectory tracking

Note: MPC is not shipped in this BioRob release. Heavy optional dependencies
(torch/jax for neural dynamics; optional QP solvers for inverse) are imported
lazily so ``import exoforge_control`` and the ``pid`` / ``tracking`` subpackages
work with numpy/mujoco/scipy/h5py alone.

Subpackages:
    core: Shared components (types, dynamics, trajectories, normalization)
    inverse: Inverse dynamics pipeline (ID solver, actuator mapping, redundancy)
    pid: PID control with feedforward support
    tracking: Actuator length reference generation and tracking
"""

from __future__ import annotations

from typing import Any

# Lightweight re-exports that should not require torch/jax.
_CORE_EXPORTS: list[str] = []
_INVERSE_EXPORTS: list[str] = []
_DYNAMICS_EXPORTS: list[str] = []

try:
    from exoforge_control.core.control_types import (
        ControlBounds,
        CostFunctionConfig,
        DeviceType,
        SolverConfiguration,
        SolverResult,
        SolverStatus,
    )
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

    _CORE_EXPORTS = [
        "DeviceType",
        "SolverStatus",
        "SolverResult",
        "SolverConfiguration",
        "ControlBounds",
        "CostFunctionConfig",
        "TrajectoryGenerator",
        "TrajectoryPoint",
        "TrajectorySequence",
        "PolynomialTrajectory",
        "ConstantTrajectory",
        "LinearTrajectory",
        "SplineTrajectory",
        "SplineType",
        "BoundaryCondition",
        "NormalizationParameters",
        "StateNormalizer",
        "ControlNormalizer",
    ]
except ImportError:
    pass

try:
    from exoforge_control.core.dynamics import ForwardDynamicsModel

    _DYNAMICS_EXPORTS.append("ForwardDynamicsModel")
except ImportError:
    ForwardDynamicsModel = None  # type: ignore[misc, assignment]

try:
    from exoforge_control.core.dynamics import NeuralDynamicsTorch2Jax

    _DYNAMICS_EXPORTS.append("NeuralDynamicsTorch2Jax")
except ImportError:
    NeuralDynamicsTorch2Jax = None  # type: ignore[misc, assignment]

try:
    from exoforge_control.inverse import (
        ActuationCase,
        ActuatorBiasType,
        ActuatorConstraints,
        ActuatorDynType,
        ActuatorForceToControlMapper,
        ActuatorGainType,
        ActuatorInfo,
        ActuatorState,
        BilateralSymmetryWrapper,
        CompositeActuatorMapper,
        ControlTrajectory,
        ForceDistributionResult,
        ForceDistributor,
        InverseDynamicsConfig,
        InverseDynamicsPipeline,
        InverseDynamicsResult,
        InverseDynamicsSolver,
        MuJoCoInverseDynamicsSolver,
        PseudoInverseDistributor,
        QuadraticProgramDistributor,
        StaticOptimizationDistributor,
        SymmetryMode,
        TorqueWeights,
        compute_inverse_controls,
        create_actuator_mapper,
        create_all_actuator_mappers,
    )

    _INVERSE_EXPORTS = [
        "InverseDynamicsSolver",
        "MuJoCoInverseDynamicsSolver",
        "InverseDynamicsResult",
        "ActuatorForceToControlMapper",
        "ActuatorInfo",
        "ActuatorState",
        "ActuatorGainType",
        "ActuatorBiasType",
        "ActuatorDynType",
        "CompositeActuatorMapper",
        "create_actuator_mapper",
        "create_all_actuator_mappers",
        "ActuatorConstraints",
        "ActuationCase",
        "ForceDistributor",
        "ForceDistributionResult",
        "TorqueWeights",
        "PseudoInverseDistributor",
        "QuadraticProgramDistributor",
        "StaticOptimizationDistributor",
        "BilateralSymmetryWrapper",
        "SymmetryMode",
        "InverseDynamicsPipeline",
        "InverseDynamicsConfig",
        "ControlTrajectory",
        "compute_inverse_controls",
    ]
except Exception:
    # Inverse is optional at package import time (missing QP solvers, etc.).
    pass

from exoforge_control.pid import (
    PIDConfig,
    PIDController,
    PIDResult,
)

__all__ = [
    *_CORE_EXPORTS,
    *_DYNAMICS_EXPORTS,
    *_INVERSE_EXPORTS,
    "PIDController",
    "PIDConfig",
    "PIDResult",
]


def __getattr__(name: str) -> Any:
    """Lazy attribute access for optional symbols not imported above."""
    if name in __all__:
        raise AttributeError(
            f"module {__name__!r} declared {name!r} but it failed to import"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
