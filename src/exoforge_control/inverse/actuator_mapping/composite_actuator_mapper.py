# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Composite Actuator Mapper.

Unified mapper that composes gain, bias, and dynamics strategies
to handle any combination of gaintype, biastype, and dyntype.

This is the main mapper class that should be used for most applications.
"""

from typing import Optional, Tuple

import numpy as np

from exoforge_control.inverse.actuator_mapping.activation_dynamics import (
    ActivationDynamicsSolver,
)
from exoforge_control.inverse.actuator_mapping.actuator_mapper_abc import (
    ActuatorForceToControlMapper,
    ActuatorInfo,
    ActuatorState,
)
from exoforge_control.inverse.actuator_mapping.gain_bias_computers import (
    BiasComputer,
    GainComputer,
)


class CompositeActuatorMapper(ActuatorForceToControlMapper):
    """
    Mapper that composes gain, bias, and dynamics strategies.

    Handles the full MuJoCo actuator equation::

        force = gain_term * (act or ctrl) + bias_term

    Inversion process:
        1. Compute desired_act = (force - bias) / gain
        2. If dyntype != none: solve dynamics for ctrl
        3. Else: ctrl = desired_act

    This design allows efficient handling of all combinations of
    gaintype, biastype, and dyntype without a combinatorial explosion
    of mapper classes.

    Example::

        >>> from exoforge_control.inverse.actuator_mapping import (
        ...     create_actuator_mapper, ActuatorState
        ... )
        >>> mapper = create_actuator_mapper(model, actuator_id=0, timestep=0.002)
        >>> state = ActuatorState(length=0.05, velocity=0.0, activation=0.5)
        >>> ctrl = mapper.map_force_to_control(desired_force=100.0, state=state)
    """

    __slots__ = (
        "_gain_computer",
        "_bias_computer",
        "_dynamics_solver",
        "_actuator_info",
        "_ctrl_range",
        "_force_range",
        "_act_range",
        "_timestep",
    )

    def __init__(
        self,
        gain_computer: GainComputer,
        bias_computer: BiasComputer,
        dynamics_solver: ActivationDynamicsSolver,
        actuator_info: ActuatorInfo,
        timestep: float = 0.001,
    ):
        """
        Initialize composite mapper.

        Args:
            gain_computer: Strategy for computing gain_term.
            bias_computer: Strategy for computing bias_term.
            dynamics_solver: Strategy for inverting activation dynamics.
            actuator_info: Full actuator information.
            timestep: Simulation timestep (s).
        """
        super().__init__(timestep)
        self._gain_computer = gain_computer
        self._bias_computer = bias_computer
        self._dynamics_solver = dynamics_solver
        self._actuator_info = actuator_info
        self._ctrl_range = actuator_info.ctrl_range
        self._force_range = actuator_info.force_range
        self._act_range = actuator_info.act_range

    def map_forces_to_control(
        self,
        desired_force: float | np.ndarray,
        state: Optional[ActuatorState] = None,
    ) -> float | np.ndarray:
        """
        Map desired force to control signal.

        Supports both scalar and array inputs. When arrays are provided,
        returns array of control signals.

        Args:
            desired_force: Desired actuator force(s) (N). Scalar or array.
            state: Current actuator state. If None, uses defaults.
                   For array inputs, state fields should be arrays of matching shape.

        Returns:
            Control signal(s) matching input shape.
        """
        if state is None:
            state = ActuatorState()

        # Convert to arrays for unified computation
        is_scalar = np.ndim(desired_force) == 0

        # Broadcast all arrays to common shape and make contiguous copies
        # (views from broadcast_arrays are strided, copies have better cache performance)
        # force_arr, length_arr, velocity_arr, activation_arr = [
        #     np.array(a)
        #     for a in np.broadcast_arrays(
        #         np.atleast_1d(desired_force),
        #         np.atleast_1d(state.length),
        #         np.atleast_1d(state.velocity),
        #         np.atleast_1d(state.activation),
        #     )
        # ]
        force_arr, length_arr, velocity_arr, activation_arr = np.broadcast_arrays(
            np.atleast_1d(desired_force),
            np.atleast_1d(state.length),
            np.atleast_1d(state.velocity),
            np.atleast_1d(state.activation),
        )

        # Create vectorized state
        vec_state = ActuatorState(
            length=length_arr, velocity=velocity_arr, activation=activation_arr
        )

        # Step 1: Compute gains and biases (vectorized)
        gains = np.atleast_1d(np.asarray(self._gain_computer.compute(vec_state)))
        biases = np.atleast_1d(np.asarray(self._bias_computer.compute(vec_state)))

        # Step 2: Invert force equation
        # Handle zero gains safely
        safe_gains = np.where(np.abs(gains) < 1e-10, 1.0, gains)
        desired_acts = (force_arr - biases) / safe_gains
        desired_acts = np.where(np.abs(gains) < 1e-10, 0.0, desired_acts)

        # Step 3: Solve dynamics (vectorized)
        if self.has_activation_dynamics:
            # Clip to activation limits only if we have activation state
            if self._actuator_info.act_limited:
                act_lo, act_hi = self._act_range
                desired_acts = np.clip(desired_acts, act_lo, act_hi)
            ctrls = self._dynamics_solver.solve_for_control(
                desired_acts, activation_arr, self._timestep
            )
            ctrls = np.atleast_1d(np.asarray(ctrls))
        else:
            # No dynamics: ctrl = desired_act (no activation clipping)
            ctrls = desired_acts

        # Clip controls
        ctrl_lo, ctrl_hi = self._ctrl_range
        ctrls = np.clip(ctrls, ctrl_lo, ctrl_hi)

        # Return scalar if input was scalar
        return float(ctrls[0]) if is_scalar else ctrls

    def map_forces_to_controls_direct(
        self,
        desired_forces: np.ndarray,
        states: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Vectorized force to control mapping (convenience wrapper).

        This is a convenience method that accepts states as a 2D array.
        For most uses, prefer `map_force_to_control` which handles both
        scalar and array inputs directly.

        Args:
            desired_forces: Desired forces (n,).
            states: Current states as (n, 3) array [length, velocity, activation].
                   If None, uses zero states.

        Returns:
            Control signals (n,).
        """
        if states is None:
            state = ActuatorState()
        else:
            state = ActuatorState(
                length=states[:, 0],
                velocity=states[:, 1],
                activation=states[:, 2],
            )

        result = self.map_forces_to_control(desired_forces, state)
        # Ensure array return for this method
        return np.atleast_1d(np.asarray(result))

    def compute_force(
        self,
        ctrl_or_act: float | np.ndarray,
        state: Optional[ActuatorState] = None,
    ) -> float | np.ndarray:
        """
        Compute force given control/activation value.

        For dyntype=none, ctrl_or_act is the control signal.
        For dyntype!=none, ctrl_or_act is the activation value.

        Supports both scalar and array inputs.

        Args:
            ctrl_or_act: Control (if dyntype=none) or activation value(s).
            state: Current actuator state for state-dependent terms.

        Returns:
            Actuator force(s) (N) matching input shape.
        """
        if state is None:
            state = ActuatorState()

        # Convert to arrays for unified computation
        ctrl_arr = np.asarray(ctrl_or_act)
        is_scalar = np.ndim(ctrl_arr) == 0

        gain = self._gain_computer.compute(state)
        bias = self._bias_computer.compute(state)

        result = gain * ctrl_or_act + bias

        # Return scalar if input was scalar
        if is_scalar:
            return float(np.asarray(result).flat[0])
        return np.asarray(result)

    def get_control_limits(self) -> Tuple[float, float]:
        """Get control signal limits."""
        return self._ctrl_range

    def get_force_limits(self) -> Tuple[float, float]:
        """Get force output limits."""
        return self._force_range

    def get_activation_limits(self) -> Tuple[float, float]:
        """Get activation limits."""
        return self._act_range

    @property
    def actuator_info(self) -> ActuatorInfo:
        """Get actuator information."""
        return self._actuator_info

    @property
    def has_activation_dynamics(self) -> bool:
        """Whether this actuator has activation state."""
        return self._actuator_info.has_activation_dynamics

    def forward_activation_dynamics(
        self,
        ctrl: float | np.ndarray,
        current_activation: float | np.ndarray,
    ) -> float | np.ndarray:
        """
        Compute next activation given control signal.

        Used for propagating activation state forward during trajectory
        computation. Essential for proper handling of muscle dynamics.

        Args:
            ctrl: Control signal(s).
            current_activation: Current activation state(s).

        Returns:
            Next activation value(s) matching input shape.
        """
        if not self.has_activation_dynamics:
            # No dynamics: activation tracks control directly
            if isinstance(ctrl, np.ndarray):
                return ctrl.copy()
            return ctrl
        return self._dynamics_solver.forward_dynamics(
            ctrl, current_activation, self._timestep
        )

    @property
    def gain_computer(self) -> GainComputer:
        """Get gain computation strategy."""
        return self._gain_computer

    @property
    def bias_computer(self) -> BiasComputer:
        """Get bias computation strategy."""
        return self._bias_computer

    @property
    def dynamics_solver(self) -> ActivationDynamicsSolver:
        """Get dynamics solver strategy."""
        return self._dynamics_solver
