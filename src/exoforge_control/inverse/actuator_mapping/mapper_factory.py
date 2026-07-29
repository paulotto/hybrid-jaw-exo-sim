# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Factory for Creating Actuator Mappers from MuJoCo Models.

Automatically detects actuator types and creates appropriate mappers
by composing gain, bias, and dynamics strategies.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional

import mujoco
import numpy as np

if TYPE_CHECKING:
    from mujoco import MjModel

from exoforge_control.inverse.actuator_mapping.activation_dynamics import (
    create_dynamics_solver,
)
from exoforge_control.inverse.actuator_mapping.actuator_mapper_abc import (
    ActuatorBiasType,
    ActuatorDynType,
    ActuatorForceToControlMapper,
    ActuatorGainType,
    ActuatorInfo,
    TransmissionType,
)
from exoforge_control.inverse.actuator_mapping.composite_actuator_mapper import (
    CompositeActuatorMapper,
)
from exoforge_control.inverse.actuator_mapping.gain_bias_computers import (
    create_bias_computer,
    create_gain_computer,
)

logger = logging.getLogger(__name__)


def extract_actuator_info(model: MjModel, actuator_id: int) -> ActuatorInfo:
    """
    Extract full actuator information from MuJoCo model.

    Args:
        model: MuJoCo model.
        actuator_id: ID of actuator.

    Returns:
        ActuatorInfo with all parameters.
    """
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
    if name is None:
        name = f"actuator_{actuator_id}"

    # Control limits
    if model.actuator_ctrllimited[actuator_id]:
        ctrl_range = tuple(model.actuator_ctrlrange[actuator_id])
    else:
        ctrl_range = (-np.inf, np.inf)

    # Force limits
    if model.actuator_forcelimited[actuator_id]:
        force_range = tuple(model.actuator_forcerange[actuator_id])
    else:
        force_range = (-np.inf, np.inf)

    # Activation limits
    if model.actuator_actlimited[actuator_id]:
        act_range = tuple(model.actuator_actrange[actuator_id])
    else:
        # Default activation range based on dyntype
        dyn_type = model.actuator_dyntype[actuator_id]
        if dyn_type == 4:  # MUSCLE
            act_range = (0.0, 1.0)
        else:
            act_range = (-np.inf, np.inf)

    return ActuatorInfo(
        name=name,
        actuator_id=actuator_id,
        gain_type=ActuatorGainType(model.actuator_gaintype[actuator_id]),
        bias_type=ActuatorBiasType(model.actuator_biastype[actuator_id]),
        dyn_type=ActuatorDynType(model.actuator_dyntype[actuator_id]),
        gain_params=model.actuator_gainprm[actuator_id].copy(),
        bias_params=model.actuator_biasprm[actuator_id].copy(),
        dyn_params=model.actuator_dynprm[actuator_id].copy(),
        ctrl_range=ctrl_range,
        ctrl_limited=bool(model.actuator_ctrllimited[actuator_id]),
        force_range=force_range,
        force_limited=bool(model.actuator_forcelimited[actuator_id]),
        act_range=act_range,
        act_limited=bool(model.actuator_actlimited[actuator_id]),
        transmission_type=TransmissionType(model.actuator_trntype[actuator_id]),
        transmission_id=model.actuator_trnid[actuator_id].copy(),
    )


def get_optimal_length(model: MjModel, actuator_id: int) -> float:
    """
    Get optimal/reference length for muscle actuators.

    Tries to extract from tendon length range or defaults to 1.0.

    Args:
        model: MuJoCo model.
        actuator_id: ID of actuator.

    Returns:
        Optimal length in meters.
    """
    trntype = TransmissionType(model.actuator_trntype[actuator_id])
    trnid = model.actuator_trnid[actuator_id, 0]

    if trntype == TransmissionType.TENDON:
        try:
            tendon_range = model.tendon_lengthspring[trnid]
            if tendon_range[0] > 0 and tendon_range[1] > 0:
                return (float(tendon_range[0]) + float(tendon_range[1])) / 2
        except (IndexError, AttributeError):
            pass

    return 1.0


def create_actuator_mapper(
    model: MjModel,
    actuator_id: int,
    timestep: float = 0.001,
    use_iterative_muscle: bool = False,
) -> ActuatorForceToControlMapper:
    """
    Create actuator mapper by composing appropriate strategies.

    Automatically detects gaintype, biastype, and dyntype, then
    creates the corresponding strategy objects and composes them
    into a CompositeActuatorMapper.

    Args:
        model: MuJoCo model.
        actuator_id: ID of actuator.
        timestep: Simulation timestep (s).
        use_iterative_muscle: Use iterative solver for muscle dynamics
            (more accurate but slower).

    Returns:
        Configured CompositeActuatorMapper.

    Example::

        >>> model = mujoco.MjModel.from_xml_path("model.xml")
        >>> mapper = create_actuator_mapper(model, 0, timestep=0.002)
        >>> state = ActuatorState(length=0.05, velocity=0.0, activation=0.3)
        >>> ctrl = mapper.map_force_to_control(50.0, state)
    """
    info = extract_actuator_info(model, actuator_id)

    # Get lengthrange and acc0 from model for muscle actuators
    lengthrange = (
        float(model.actuator_lengthrange[actuator_id, 0]),
        float(model.actuator_lengthrange[actuator_id, 1]),
    )
    if hasattr(model, "actuator_acc0"):
        acc0 = float(model.actuator_acc0[actuator_id])
    else:
        logger.warning(
            f"Model does not have 'actuator_acc0' attribute for actuator {actuator_id} "
            f"('{info.name}'). Defaulting to acc0=1.0. This may affect muscle force scaling."
        )
        acc0 = 1.0

    # Create strategy components
    gain_computer = create_gain_computer(
        info.gain_type.value,
        info.gain_params,
        lengthrange=lengthrange,
        acc0=acc0,
    )

    bias_computer = create_bias_computer(
        info.bias_type.value,
        info.bias_params,
        lengthrange=lengthrange,
        acc0=acc0,
    )

    dynamics_solver = create_dynamics_solver(
        info.dyn_type.value,
        info.dyn_params,
        use_iterative_muscle,
    )

    logger.debug(
        f"Created mapper for '{info.name}': "
        f"gain={info.gain_type.name}, bias={info.bias_type.name}, "
        f"dyn={info.dyn_type.name}"
    )

    return CompositeActuatorMapper(
        gain_computer=gain_computer,
        bias_computer=bias_computer,
        dynamics_solver=dynamics_solver,
        actuator_info=info,
        timestep=timestep,
    )


def create_all_actuator_mappers(
    model: MjModel,
    actuator_ids: Optional[List[int]] = None,
    timestep: float = 0.001,
    use_iterative_muscle: bool = False,
    skip_unsupported: bool = True,
) -> Dict[int, ActuatorForceToControlMapper]:
    """
    Create mappers for all (or specified) actuators in model.

    Args:
        model: MuJoCo model.
        actuator_ids: List of actuator IDs (None = all actuators).
        timestep: Simulation timestep.
        use_iterative_muscle: Use iterative muscle dynamics solver.
        skip_unsupported: Skip unsupported types with warning instead of error.

    Returns:
        Dictionary mapping actuator ID to mapper.

    Example::

        >>> model = mujoco.MjModel.from_xml_path("model.xml")
        >>> mappers = create_all_actuator_mappers(model, timestep=0.002)
        >>> for act_id, mapper in mappers.items():
        ...     print(f"Actuator {act_id}: {mapper.actuator_info.name}")
    """
    if actuator_ids is None:
        actuator_ids = list(range(model.nu))

    mappers = {}

    for act_id in actuator_ids:
        try:
            mapper = create_actuator_mapper(
                model, act_id, timestep, use_iterative_muscle
            )
            mappers[act_id] = mapper
        except ValueError as e:
            if skip_unsupported:
                logger.warning(f"Skipping actuator {act_id}: {e}")
            else:
                raise

    logger.info(f"Created {len(mappers)} actuator mappers")
    return mappers


def get_actuator_summary(model: MjModel) -> Dict[str, List[str]]:
    """
    Get summary of actuators grouped by type combination.

    Useful for understanding the actuator configuration of a model.

    Args:
        model: MuJoCo model.

    Returns:
        Dict mapping "gaintype/biastype/dyntype" to list of actuator names.

    Example::

        >>> model = mujoco.MjModel.from_xml_path("model.xml")
        >>> summary = get_actuator_summary(model)
        >>> for type_combo, names in summary.items():
        ...     print(f"{type_combo}: {names}")
    """
    summary: Dict[str, List[str]] = {}

    for act_id in range(model.nu):
        info = extract_actuator_info(model, act_id)
        key = f"{info.gain_type.name}/{info.bias_type.name}/{info.dyn_type.name}"
        if key not in summary:
            summary[key] = []
        summary[key].append(info.name)

    return summary
