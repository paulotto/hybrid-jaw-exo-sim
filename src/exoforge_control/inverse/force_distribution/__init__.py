# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Force Distribution Package.

Solves the actuator force distribution problem for ALL actuation scenarios:

    **Over-actuated** (num_actuators > num_dofs):
        Infinite solutions exist. Find minimum-norm forces achieving exact torques.
        Formula: f = M⁺τ where M⁺ is the (weighted) pseudo-inverse.

    **Fully-actuated** (num_actuators = num_dofs):
        Unique solution. Solve directly: f = M⁻¹τ

    **Under-actuated** (num_actuators < num_dofs):
        No exact solution exists. Find forces that minimize torque error.
        Formula: f = (MᵀM)⁻¹Mᵀτ (least-squares approximation)
        Use TorqueWeights to prioritize which DOFs to match.

Distributors:
    - PseudoInverseDistributor: Fast unconstrained solver (all cases)
    - QuadraticProgramDistributor: Constrained QP with force bounds
    - StaticOptimizationDistributor: Muscle-specific activation criteria

Key Classes:
    - ForceDistributionResult: Result container with batch support
    - ActuatorConstraints: Force bounds and weights configuration
    - TorqueWeights: DOF prioritization for under-actuated systems

Example:
    >>> from exoforge_control.inverse.force_distribution import (
    ...     QuadraticProgramDistributor,
    ...     ActuatorConstraints,
    ...     TorqueWeights,
    ... )
    >>> # Create muscle constraints (non-negative, bounded by max force)
    >>> constraints = ActuatorConstraints.for_muscles(max_forces=np.array([100, 150, 200]))
    >>> distributor = QuadraticProgramDistributor()
    >>> result = distributor.distribute(required_torques, moment_matrix, constraints)
    >>> print(f"Achievable: {result.torque_achievable}, Error: {result.torque_error_norm:.3f}")

    >>> # Under-actuated system with torque prioritization
    >>> torque_weights = TorqueWeights.prioritize(num_dofs=3, priority_indices=[0, 1])
    >>> result = distributor.distribute(tau, M, constraints, torque_weights)
"""

from exoforge_control.inverse.force_distribution.force_distributor_abc import (
    ActuationCase,
    ActuatorConstraints,
    ForceDistributionResult,
    ForceDistributor,
    MuscleFeasibilityResult,
    TorqueWeights,
    check_muscle_feasibility,
    check_muscle_feasibility_trajectory,
    compute_torque_error_weight,
    extract_muscle_forces,
    get_actuator_names,
    get_muscle_actuator_names,
)
from exoforge_control.inverse.force_distribution.pseudo_inverse_distributor import (
    PseudoInverseDistributor,
)
from exoforge_control.inverse.force_distribution.quadratic_program_distributor import (
    QPSolver,
    QuadraticProgramDistributor,
)
from exoforge_control.inverse.force_distribution.static_optimization_distributor import (
    ActivationCriterion,
    StaticOptimizationDistributor,
)
from exoforge_control.inverse.force_distribution.symmetry_wrapper import (
    BilateralSymmetryWrapper,
    SymmetryMode,
    create_jaw_muscle_pairs,
    create_symmetric_distributor,
)

__all__ = [
    # Enums
    "ActuationCase",
    "ActivationCriterion",
    "QPSolver",
    "SymmetryMode",
    # Data classes
    "ActuatorConstraints",
    "ForceDistributionResult",
    "MuscleFeasibilityResult",
    "TorqueWeights",
    # Base class
    "ForceDistributor",
    # Distributors
    "PseudoInverseDistributor",
    "QuadraticProgramDistributor",
    "StaticOptimizationDistributor",
    # Symmetry
    "BilateralSymmetryWrapper",
    "create_jaw_muscle_pairs",
    "create_symmetric_distributor",
    # Utilities
    "check_muscle_feasibility",
    "check_muscle_feasibility_trajectory",
    "compute_torque_error_weight",
    "extract_muscle_forces",
    "get_actuator_names",
    "get_muscle_actuator_names",
]
