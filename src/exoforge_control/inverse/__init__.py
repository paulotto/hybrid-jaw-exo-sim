# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Inverse Package.

Provides tools for inverse computations: kinematics (pose → joint positions),
dynamics (motion → torques), and actuator mapping (torques → control signals).

Components:
    inverse_kinematics: IK solvers (DLS, SVD, L-BFGS-B)
    inverse_dynamics: MuJoCo-based inverse dynamics computation
    actuator_mapping: Force-to-control signal mapping per actuator type
    force_distribution: Distributing torques to actuator forces
    inverse_dynamics_pipeline: High-level orchestration
"""

from exoforge_control.inverse.actuator_mapping import (
    ActuatorBiasType,
    ActuatorDynType,
    ActuatorForceToControlMapper,
    ActuatorGainType,
    ActuatorInfo,
    ActuatorState,
    CompositeActuatorMapper,
    create_actuator_mapper,
    create_all_actuator_mappers,
)
from exoforge_control.inverse.analysis import (
    MuJoCoTaskSpaceAnalyzer,
    TaskSpaceActuationCase,
    TaskSpaceAnalysisResult,
    TaskSpaceAnalyzer,
)
from exoforge_control.inverse.force_distribution import (
    ActuationCase,
    ActuatorConstraints,
    BilateralSymmetryWrapper,
    ForceDistributionResult,
    ForceDistributor,
    PseudoInverseDistributor,
    QuadraticProgramDistributor,
    StaticOptimizationDistributor,
    SymmetryMode,
    TorqueWeights,
)
from exoforge_control.inverse.inverse_dynamics import (
    InverseDynamicsResult,
    InverseDynamicsSolver,
    MuJoCoInverseDynamicsSolver,
)
from exoforge_control.inverse.inverse_dynamics_pipeline import (
    ControlTrajectory,
    DistributorType,
    InverseDynamicsConfig,
    InverseDynamicsPipeline,
    compute_inverse_controls,
)
from exoforge_control.inverse.inverse_kinematics import (
    IKAlgorithm,
    IKConfig,
    IKResult,
    IKTarget,
    InverseKinematicsSolver,
    MuJoCoIKSolver,
    MultiIKTarget,
    NullSpaceObjective,
    TargetType,
    joint_centering_objective,
    manipulability_objective,
)
from exoforge_control.inverse.trajectory_reproduction_pipeline import (
    TrajectoryReproductionConfig,
    TrajectoryReproductionPipeline,
    TrajectoryReproductionResult,
    reproduce_trajectory,
)

__all__ = [
    # Inverse Kinematics
    "IKTarget",
    "MultiIKTarget",
    "TargetType",
    "IKConfig",
    "IKResult",
    "InverseKinematicsSolver",
    "MuJoCoIKSolver",
    "IKAlgorithm",
    "NullSpaceObjective",
    "joint_centering_objective",
    "manipulability_objective",
    # Inverse Dynamics
    "InverseDynamicsSolver",
    "MuJoCoInverseDynamicsSolver",
    "InverseDynamicsResult",
    # Actuator Mapping
    "ActuatorForceToControlMapper",
    "ActuatorInfo",
    "ActuatorState",
    "ActuatorGainType",
    "ActuatorBiasType",
    "ActuatorDynType",
    "CompositeActuatorMapper",
    "create_actuator_mapper",
    "create_all_actuator_mappers",
    # Force Distribution
    "ActuationCase",
    "ActuatorConstraints",
    "ForceDistributionResult",
    "ForceDistributor",
    "TorqueWeights",
    "PseudoInverseDistributor",
    "QuadraticProgramDistributor",
    "StaticOptimizationDistributor",
    "BilateralSymmetryWrapper",
    "SymmetryMode",
    # Pipeline
    "DistributorType",
    "InverseDynamicsPipeline",
    "InverseDynamicsConfig",
    "ControlTrajectory",
    "compute_inverse_controls",
    # Trajectory Reproduction Pipeline
    "TrajectoryReproductionConfig",
    "TrajectoryReproductionPipeline",
    "TrajectoryReproductionResult",
    "reproduce_trajectory",
    # Task-Space Analysis
    "TaskSpaceActuationCase",
    "TaskSpaceAnalysisResult",
    "TaskSpaceAnalyzer",
    "MuJoCoTaskSpaceAnalyzer",
]
