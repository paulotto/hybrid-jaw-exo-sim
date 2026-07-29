# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Activation Dynamics Solvers.

Handles inversion of MuJoCo's activation dynamics to compute
ctrl from desired activation.

Supports both static (algebraic) and iterative solvers for
different dyntype options.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Union

import numpy as np

from exoforge_control.inverse.actuator_mapping.actuator_mapper_abc import (
    ActuatorDynType,
)


class ActivationDynamicsSolver(ABC):
    """
    Abstract base for activation dynamics solvers.

    Solves the inverse dynamics problem: given desired activation,
    compute the control signal that will achieve it.

    Supports both scalar and array inputs for efficient batch processing.
    """

    __slots__ = ()

    @abstractmethod
    def solve_for_control(
        self,
        desired_activation: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """
        Compute control to achieve desired activation.

        Supports both scalar and array inputs. When arrays are provided,
        returns array of control signals.

        Args:
            desired_activation: Target activation value(s).
            current_activation: Current activation state(s).
            dt: Timestep.

        Returns:
            Control signal(s) matching input shape.
        """
        pass

    @abstractmethod
    def forward_dynamics(
        self,
        ctrl: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """
        Compute next activation given control signal.

        Forward simulation of activation dynamics.

        Args:
            ctrl: Control signal(s).
            current_activation: Current activation state(s).
            dt: Timestep.

        Returns:
            Next activation value(s) matching input shape.
        """
        pass


class NoDynamicsSolver(ActivationDynamicsSolver):
    """
    For dyntype=none: ctrl = desired_act directly.

    No activation state exists, force uses ctrl directly.
    """

    __slots__ = ()

    def solve_for_control(
        self,
        desired_activation: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """Return desired activation directly as control."""
        if isinstance(desired_activation, np.ndarray):
            return desired_activation.copy()
        return desired_activation

    def forward_dynamics(
        self,
        ctrl: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """No dynamics: activation equals control."""
        if isinstance(ctrl, np.ndarray):
            return ctrl.copy()
        return ctrl


class IntegratorDynamicsSolver(ActivationDynamicsSolver):
    """
    Integrator dynamics: act_dot = ctrl.

    Forward: act_new = act + dt * ctrl
    Inverse: ctrl = (desired_act - current_act) / dt

    Used for velocity control where activation represents position.
    """

    __slots__ = ()

    def solve_for_control(
        self,
        desired_activation: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """Compute control for integrator dynamics. Works for scalar and array."""
        return (desired_activation - current_activation) / dt

    def forward_dynamics(
        self,
        ctrl: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """Forward integrator dynamics: act_new = act + dt * ctrl."""
        return current_activation + dt * ctrl


class FilterDynamicsSolver(ActivationDynamicsSolver):
    """
    First-order filter dynamics: act_dot = (ctrl - act) / tau.

    Forward (Euler): act_new = act + dt * (ctrl - act) / tau
    Inverse: ctrl = act + tau * (desired_act - act) / dt

    Used for smoothing control signals with time constant tau.
    """

    __slots__ = ("_tau",)

    def __init__(self, tau: float):
        """
        Initialize filter dynamics solver.

        Args:
            tau: Time constant (dynprm[0]).
        """
        self._tau = max(tau, 1e-6)  # Prevent division by zero

    def solve_for_control(
        self,
        desired_activation: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """Compute control for filter dynamics. Works for scalar and array."""
        # Desired rate of change to reach target in one step
        act_dot = (desired_activation - current_activation) / dt
        # Invert dynamics: act_dot = (ctrl - act) / tau
        # => ctrl = act + tau * act_dot
        return current_activation + self._tau * act_dot

    def forward_dynamics(
        self,
        ctrl: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """Forward filter dynamics: act_new = act + dt * (ctrl - act) / tau."""
        return current_activation + dt * (ctrl - current_activation) / self._tau

    @property
    def tau(self) -> float:
        return self._tau


class FilterExactDynamicsSolver(ActivationDynamicsSolver):
    """
    Exact filter integration: act_new = act + (ctrl - act) * (1 - exp(-dt/tau)).

    Inverse: ctrl = (desired_act - act * exp(-dt/tau)) / (1 - exp(-dt/tau))

    More accurate than Euler integration for larger timesteps.
    """

    __slots__ = ("_tau",)

    def __init__(self, tau: float):
        """
        Initialize exact filter dynamics solver.

        Args:
            tau: Time constant (dynprm[0]).
        """
        self._tau = max(tau, 1e-6)

    def solve_for_control(
        self,
        desired_activation: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """Compute control for exact filter dynamics. Works for scalar and array."""
        decay = np.exp(-dt / self._tau)
        denom = 1.0 - decay

        if denom < 1e-10:
            # tau >> dt, approximate as direct control
            if isinstance(desired_activation, np.ndarray):
                return desired_activation.copy()
            return desired_activation
        return (desired_activation - current_activation * decay) / denom

    def forward_dynamics(
        self,
        ctrl: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """Forward exact filter: act_new = act + (ctrl - act) * (1 - exp(-dt/tau))."""
        decay = np.exp(-dt / self._tau)
        return current_activation + (ctrl - current_activation) * (1.0 - decay)

    @property
    def tau(self) -> float:
        return self._tau


class MuscleDynamicsSolver(ActivationDynamicsSolver):
    """
    Muscle activation dynamics with asymmetric time constants.

    act_dot = (ctrl - act) / tau(ctrl, act)

    Where tau = tau_act if ctrl > act (activation), else tau_deact.

    Supports both static approximation and iterative solving for
    the nonlinear dynamics.
    """

    __slots__ = ("_tau_act", "_tau_deact", "_use_iterative", "_max_iter", "_tol")

    def __init__(
        self,
        tau_act: float = 0.01,
        tau_deact: float = 0.04,
        use_iterative: bool = False,
        max_iter: int = 10,
        tol: float = 1e-6,
    ):
        """
        Initialize muscle dynamics solver.

        Args:
            tau_act: Activation time constant (dynprm[0]).
            tau_deact: Deactivation time constant (dynprm[1]).
            use_iterative: Use iterative solver for better accuracy.
            max_iter: Max iterations for iterative solver.
            tol: Convergence tolerance.
        """
        self._tau_act = max(tau_act, 1e-6)
        self._tau_deact = max(tau_deact, 1e-6)
        self._use_iterative = use_iterative
        self._max_iter = max_iter
        self._tol = tol

    def _solve_static(
        self,
        desired_activation: np.ndarray,
        current_activation: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Vectorized static approximation. Works for scalar and array.
        
        MuJoCo muscle dynamics uses tau_effective = tau / 2, so:
        act_dot = 2 * (ctrl - act) / tau
        
        Inverting: ctrl = act + (tau / 2) * act_dot
        """
        # Select tau based on activation direction
        tau = np.where(
            desired_activation > current_activation,
            self._tau_act,
            self._tau_deact,
        )
        act_dot = (desired_activation - current_activation) / dt
        # MuJoCo uses tau/2 effective time constant
        return current_activation + (tau / 2) * act_dot

    def _solve_iterative(
        self,
        desired_activation: np.ndarray,
        current_activation: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Vectorized iterative solver. Works for scalar and array.
        
        MuJoCo muscle dynamics uses tau_effective = tau / 2, so:
        act_new = act + dt * 2 * (ctrl - act) / tau
        """
        # 1. Start with static approximation as initial guess
        ctrl = self._solve_static(desired_activation, current_activation, dt)

        for _ in range(self._max_iter):
            # 2. Pick tau based on actual ctrl vs current_act (the real dynamics)
            tau = np.where(ctrl > current_activation, self._tau_act, self._tau_deact)
            # 3. Simulate forward with MuJoCo's tau/2 effective time constant
            predicted_act = current_activation + dt * 2 * (ctrl - current_activation) / tau
            # 4. How far off are we?
            error = desired_activation - predicted_act
            
            if np.all(np.abs(error) < self._tol):
                break
            
            # 5. Adjust ctrl to reduce error (using tau/2 for adjustment)
            ctrl = ctrl + error * (tau / 2) / dt

        return ctrl

    def solve_for_control(
        self,
        desired_activation: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """
        Compute control for muscle dynamics. Works for scalar and array inputs.

        Args:
            desired_activation: Target activation value(s).
            current_activation: Current activation state(s).
            dt: Timestep.

        Returns:
            Control signal(s) matching input shape.
        """
        # Convert to arrays for unified computation
        desired_arr = np.asarray(desired_activation)
        current_arr = np.asarray(current_activation)
        is_scalar = np.ndim(desired_arr) == 0

        # Ensure at least 1D for vectorized operations
        desired_arr = np.atleast_1d(desired_arr)
        current_arr = np.atleast_1d(current_arr)

        # Broadcast if shapes don't match
        if current_arr.shape != desired_arr.shape:
            current_arr = np.broadcast_to(current_arr, desired_arr.shape).copy()

        if self._use_iterative:
            result = self._solve_iterative(desired_arr, current_arr, dt)
        else:
            result = self._solve_static(desired_arr, current_arr, dt)

        # Return scalar if input was scalar
        return float(result[0]) if is_scalar else result

    def forward_dynamics(
        self,
        ctrl: float | np.ndarray,
        current_activation: float | np.ndarray,
        dt: float,
    ) -> float | np.ndarray:
        """
        Forward muscle dynamics matching MuJoCo's implementation.
        
        MuJoCo uses tau_effective = tau / 2, so the actual equation is:
        act_new = act + dt * 2 * (ctrl - act) / tau

        Where tau = tau_act if ctrl > act, else tau_deact.

        Args:
            ctrl: Control signal(s).
            current_activation: Current activation state(s).
            dt: Timestep.

        Returns:
            Next activation value(s) matching input shape.
        """
        # Convert to arrays for unified computation
        ctrl_arr = np.asarray(ctrl)
        current_arr = np.asarray(current_activation)
        is_scalar = np.ndim(ctrl_arr) == 0

        # Ensure at least 1D for vectorized operations
        ctrl_arr = np.atleast_1d(ctrl_arr)
        current_arr = np.atleast_1d(current_arr)

        # Broadcast if shapes don't match
        if current_arr.shape != ctrl_arr.shape:
            current_arr = np.broadcast_to(current_arr, ctrl_arr.shape).copy()

        # Select tau based on ctrl vs current_act (MuJoCo muscle dynamics)
        tau = np.where(ctrl_arr > current_arr, self._tau_act, self._tau_deact)

        # MuJoCo uses tau_effective = tau/2: act_new = act + dt * 2 * (ctrl - act) / tau
        next_act = current_arr + dt * 2 * (ctrl_arr - current_arr) / tau

        # Return scalar if input was scalar
        return float(next_act[0]) if is_scalar else next_act

    @property
    def tau_activation(self) -> float:
        return self._tau_act

    @property
    def tau_deactivation(self) -> float:
        return self._tau_deact

    @property
    def use_iterative(self) -> bool:
        return self._use_iterative


# ============================================================================
# Factory Function
# ============================================================================


def create_dynamics_solver(
    dyn_type: Union[int, ActuatorDynType],
    dyn_params: np.ndarray,
    use_iterative_muscle: bool = False,
) -> ActivationDynamicsSolver:
    """
    Create dynamics solver from MuJoCo dyntype and dynprm.

    Args:
        dyn_type: MuJoCo dyntype (0=none, 1=integrator, 2=filter,
                  3=filterexact, 4=muscle, 5=user) or enum.
        dyn_params: MuJoCo dynprm array (10,).
        use_iterative_muscle: Use iterative solver for muscle dynamics.

    Returns:
        Configured ActivationDynamicsSolver instance.

    Raises:
        ValueError: If dyn_type is not supported.
    """
    # Convert enum to int if needed
    dt = dyn_type.value if isinstance(dyn_type, ActuatorDynType) else dyn_type

    if dt == 0:  # NONE
        return NoDynamicsSolver()

    elif dt == 1:  # INTEGRATOR
        return IntegratorDynamicsSolver()

    elif dt == 2:  # FILTER
        tau = float(dyn_params[0]) if dyn_params[0] > 0 else 0.01
        return FilterDynamicsSolver(tau)

    elif dt == 3:  # FILTEREXACT
        tau = float(dyn_params[0]) if dyn_params[0] > 0 else 0.01
        return FilterExactDynamicsSolver(tau)

    elif dt == 4:  # MUSCLE
        tau_act = float(dyn_params[0]) if dyn_params[0] > 0 else 0.01
        tau_deact = (
            float(dyn_params[1]) if len(dyn_params) > 1 and dyn_params[1] > 0 else 0.04
        )
        return MuscleDynamicsSolver(tau_act, tau_deact, use_iterative_muscle)

    elif dt == 5:  # USER
        raise ValueError(
            "USER dyntype requires custom callback, not supported in mapper"
        )

    else:
        raise ValueError(f"Unsupported dyntype: {dyn_type}")
