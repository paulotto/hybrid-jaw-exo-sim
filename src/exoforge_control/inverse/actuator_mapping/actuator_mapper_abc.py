# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Abstract Base Class for Actuator Force to Control Mappers.

Defines the interface for mapping actuator forces to control signals,
handling MuJoCo's full actuator model including activation dynamics.

MuJoCo Actuator Force Equation::

    scalar_force = gain_term * (act or ctrl) + bias_term

Where:
    - gain_term depends on gaintype (fixed, affine, muscle, user)
    - bias_term depends on biastype (none, affine, muscle, user)
    - (act or ctrl): uses ctrl if dyntype=none, else uses activation state

Dyntype options: none, integrator, filter, filterexact, muscle, user
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import numpy as np


class ActuatorGainType(Enum):
    """MuJoCo actuator gain types."""

    FIXED = 0  # gain = gainprm[0]
    AFFINE = 1  # gain = gainprm[0] + gainprm[1]*length + gainprm[2]*velocity
    MUSCLE = 2  # gain = mju_muscleGain(...)
    USER = 3  # gain = mjcb_act_gain(...)


class ActuatorBiasType(Enum):
    """MuJoCo actuator bias types."""

    NONE = 0  # bias = 0
    AFFINE = 1  # bias = biasprm[0] + biasprm[1]*length + biasprm[2]*velocity
    MUSCLE = 2  # bias = mju_muscleBias(...)
    USER = 3  # bias = mjcb_act_bias(...)


class ActuatorDynType(Enum):
    """MuJoCo actuator dynamics types."""

    NONE = 0  # No dynamics, force uses ctrl directly
    INTEGRATOR = 1  # act_dot = ctrl
    FILTER = 2  # act_dot = (ctrl - act) / tau
    FILTEREXACT = 3  # Exact integration of filter
    MUSCLE = 4  # act_dot = mju_muscleDynamics(...)
    USER = 5  # act_dot = mjcb_act_dyn(...)


class TransmissionType(Enum):
    """MuJoCo actuator transmission types (mjtTrn)."""

    JOINT = 0  # Force on joint
    JOINTINPARENT = 1  # Force on joint, expressed in parent frame
    SLIDERCRANK = 2  # Force via slider-crank linkage
    TENDON = 3  # Force on tendon
    SITE = 4  # Force on site
    BODY = 5  # Adhesion force on a body's geoms
    UNDEFINED = 1000  # Undefined transmission type


@dataclass(slots=True)
class ActuatorState:
    """
    Current state of an actuator for force computation.

    Supports both scalar values (single actuator) and NumPy arrays (batch).
    When using arrays, all fields must have the same shape.

    Attributes:
        length: Actuator/tendon length (m). Scalar or array.
        velocity: Actuator/tendon velocity (m/s). Scalar or array.
        activation: Current activation state (for dyntype != none). Scalar or array.
    """

    length: float | np.ndarray = 0.0
    velocity: float | np.ndarray = 0.0
    activation: float | np.ndarray = 0.0


@dataclass
class ActuatorInfo:
    """
    Information about an actuator extracted from MuJoCo model.

    Includes all parameters needed for force computation and
    dynamics inversion.
    """

    name: str
    actuator_id: int
    gain_type: ActuatorGainType
    bias_type: ActuatorBiasType
    dyn_type: ActuatorDynType
    gain_params: np.ndarray  # (10,)
    bias_params: np.ndarray  # (10,)
    dyn_params: np.ndarray  # (10,)
    ctrl_range: Tuple[float, float]
    ctrl_limited: bool
    force_range: Tuple[float, float]
    force_limited: bool
    act_range: Tuple[float, float]
    act_limited: bool
    transmission_type: TransmissionType
    transmission_id: np.ndarray

    @property
    def has_activation_dynamics(self) -> bool:
        """Check if actuator has activation state (dyntype != none)."""
        return self.dyn_type != ActuatorDynType.NONE

    @property
    def is_muscle(self) -> bool:
        """Check if actuator uses muscle model."""
        return self.gain_type == ActuatorGainType.MUSCLE

    @property
    def is_fixed_gain(self) -> bool:
        """Check if actuator uses fixed gain."""
        return self.gain_type == ActuatorGainType.FIXED


class ActuatorForceToControlMapper(ABC):
    """
    Abstract base class for actuator force to control mappers.

    Maps desired actuator forces to control signals by inverting
    MuJoCo's actuator force equation::

        force = gain_term * (act or ctrl) + bias_term

    Inversion process:
        1. Compute desired_act = (force - bias) / gain
        2. If dyntype != none: solve dynamics for ctrl
        3. Else: ctrl = desired_act

    For actuators with activation dynamics (dyntype != none), the mapper
    internally handles the dynamics inversion to compute ctrl from
    the desired activation.

    All methods support both scalar and array inputs for efficient
    batch processing. When arrays are provided, arrays are returned.

    Args:
        timestep: Simulation timestep for dynamics integration (s).

    Example::

        >>> mapper = create_actuator_mapper(model, 0, timestep=0.002)
        >>> # Scalar usage
        >>> state = ActuatorState(length=0.05, velocity=0.0, activation=0.3)
        >>> ctrl = mapper.map_forces_to_control(50.0, state)
        >>> # Vectorized usage
        >>> forces = np.array([50.0, 100.0, 150.0])
        >>> state = ActuatorState(
        ...     length=np.array([0.05, 0.06, 0.07]),
        ...     velocity=np.zeros(3),
        ...     activation=np.array([0.3, 0.4, 0.5])
        ... )
        >>> ctrls = mapper.map_forces_to_control(forces, state)
    """

    def __init__(self, timestep: float = 0.002):
        """
        Initialize mapper with timestep for dynamics.

        Args:
            timestep: Simulation timestep (s).
        """
        self._timestep = timestep

    @property
    def timestep(self) -> float:
        """Get simulation timestep."""
        return self._timestep

    @timestep.setter
    def timestep(self, value: float) -> None:
        """Set simulation timestep."""
        if value <= 0:
            raise ValueError("Timestep must be positive")
        self._timestep = value

    @abstractmethod
    def map_forces_to_control(
        self,
        desired_force: float | np.ndarray,
        state: Optional[ActuatorState] = None,
    ) -> float | np.ndarray:
        """
        Map desired actuator force to control signal.

        Supports both scalar and array inputs. When arrays are provided,
        returns array of control signals. Handles activation dynamics
        internally if present.

        Args:
            desired_force: Desired actuator force(s) (N). Scalar or array.
            state: Current actuator state. If None, uses defaults.
                   For array inputs, state fields should be arrays of matching shape,
                   or scalars that will be broadcast.

        Returns:
            Control signal(s) matching input shape. Returns float for scalar input,
            np.ndarray for array input.
        """
        pass

    @abstractmethod
    def compute_force(
        self,
        ctrl_or_act: float | np.ndarray,
        state: Optional[ActuatorState] = None,
    ) -> float | np.ndarray:
        """
        Compute actuator force given control/activation.

        For dyntype=none, ctrl_or_act is the control signal.
        For dyntype!=none, ctrl_or_act is the activation value.

        Supports both scalar and array inputs.

        Args:
            ctrl_or_act: Control (if dyntype=none) or activation value(s).
            state: Current actuator state for state-dependent terms.

        Returns:
            Actuator force(s) (N) matching input shape. Returns float for scalar input,
            np.ndarray for array input.
        """
        pass

    @abstractmethod
    def get_control_limits(self) -> Tuple[float, float]:
        """Get control signal limits as (min, max)."""
        pass

    @abstractmethod
    def get_force_limits(self) -> Tuple[float, float]:
        """Get force output limits as (min, max)."""
        pass

    @abstractmethod
    def get_activation_limits(self) -> Tuple[float, float]:
        """Get activation limits as (min, max) for dyntype != none."""
        pass

    @property
    @abstractmethod
    def actuator_info(self) -> ActuatorInfo:
        """Get actuator information."""
        pass

    @property
    @abstractmethod
    def has_activation_dynamics(self) -> bool:
        """Whether this actuator has activation state (dyntype != none)."""
        pass

    def clip_control(self, control: float) -> float:
        """Clip scalar control to valid range."""
        ctrl_min, ctrl_max = self.get_control_limits()
        return float(np.clip(control, ctrl_min, ctrl_max))

    def clip_controls(self, controls: np.ndarray) -> np.ndarray:
        """Clip array of controls to valid range."""
        ctrl_min, ctrl_max = self.get_control_limits()
        return np.clip(controls, ctrl_min, ctrl_max)

    def clip_activation(self, activation: float) -> float:
        """Clip scalar activation to valid range."""
        act_min, act_max = self.get_activation_limits()
        return float(np.clip(activation, act_min, act_max))
