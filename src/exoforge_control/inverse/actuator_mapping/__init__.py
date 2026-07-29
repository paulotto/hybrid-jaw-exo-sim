# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Actuator Force to Control Mapping.

Provides tools for mapping actuator forces to control signals
based on actuator type (fixed gain motors, muscle actuators, etc.)
and activation dynamics (filter, integrator, muscle dynamics).

The main entry point is `create_actuator_mapper` which automatically
detects actuator configuration from a MuJoCo model.

Example::

    >>> from exoforge_control.inverse.actuator_mapping import (
    ...     create_actuator_mapper, ActuatorState
    ... )
    >>> mapper = create_actuator_mapper(model, actuator_id=0, timestep=0.002)
    >>> state = ActuatorState(length=0.05, velocity=0.0, activation=0.5)
    >>> ctrl = mapper.map_force_to_control(100.0, state)
"""

from exoforge_control.inverse.actuator_mapping.activation_dynamics import (
    ActivationDynamicsSolver,
    FilterDynamicsSolver,
    FilterExactDynamicsSolver,
    IntegratorDynamicsSolver,
    MuscleDynamicsSolver,
    NoDynamicsSolver,
    create_dynamics_solver,
)
from exoforge_control.inverse.actuator_mapping.actuator_mapper_abc import (
    ActuatorBiasType,
    ActuatorDynType,
    ActuatorForceToControlMapper,
    ActuatorGainType,
    ActuatorInfo,
    ActuatorState,
)
from exoforge_control.inverse.actuator_mapping.composite_actuator_mapper import (
    CompositeActuatorMapper,
)
from exoforge_control.inverse.actuator_mapping.gain_bias_computers import (
    AffineBiasComputer,
    AffineGainComputer,
    BiasComputer,
    FixedGainComputer,
    GainComputer,
    MuscleBiasComputer,
    MuscleGainComputer,
    NoBiasComputer,
    create_bias_computer,
    create_gain_computer,
)
from exoforge_control.inverse.actuator_mapping.mapper_factory import (
    create_actuator_mapper,
    create_all_actuator_mappers,
    extract_actuator_info,
    get_actuator_summary,
)

__all__ = [
    # ABC and types
    "ActuatorForceToControlMapper",
    "ActuatorInfo",
    "ActuatorState",
    "ActuatorGainType",
    "ActuatorBiasType",
    "ActuatorDynType",
    # Gain computers
    "GainComputer",
    "FixedGainComputer",
    "AffineGainComputer",
    "MuscleGainComputer",
    "create_gain_computer",
    # Bias computers
    "BiasComputer",
    "NoBiasComputer",
    "AffineBiasComputer",
    "MuscleBiasComputer",
    "create_bias_computer",
    # Dynamics solvers
    "ActivationDynamicsSolver",
    "NoDynamicsSolver",
    "IntegratorDynamicsSolver",
    "FilterDynamicsSolver",
    "FilterExactDynamicsSolver",
    "MuscleDynamicsSolver",
    "create_dynamics_solver",
    # Composite mapper
    "CompositeActuatorMapper",
    # Factory functions
    "create_actuator_mapper",
    "create_all_actuator_mappers",
    "extract_actuator_info",
    "get_actuator_summary",
]
