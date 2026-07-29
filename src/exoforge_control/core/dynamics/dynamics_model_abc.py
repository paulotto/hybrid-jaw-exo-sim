# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Abstract Base Class for Forward Dynamics Models.

Defines the interface that all forward dynamics models must implement
to be compatible with model-based control algorithms (MPC, etc.).
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

try:
    import jax.numpy as jnp
except ImportError:  # pragma: no cover - optional for neural/MPC dynamics
    jnp = None  # type: ignore[assignment]


class ForwardDynamicsModel(ABC):
    """
    Abstract base class for forward dynamics models.

    This class defines the interface required by model-based controllers.
    All dynamics implementations must provide state_dot() which returns
    the continuous-time derivative of the state: dx/dt = f(x, u).

    The interface is designed to be compatible with JAX for automatic
    differentiation while allowing various underlying implementations
    (neural networks, analytical models, hybrid approaches).

    Example:
        class MyDynamics(ForwardDynamicsModel):
            def state_dot(self, state, control, params=None):
                # Simple linear dynamics: dx/dt = A @ x + B @ u
                return self.A @ state + self.B @ control

        dynamics = MyDynamics(num_states=4, num_controls=2)
        x_dot = dynamics.state_dot(x, u)
    """

    def __init__(
        self,
        num_states: int,
        num_controls: int,
        state_names: Optional[List[str]] = None,
        control_names: Optional[List[str]] = None,
    ):
        """
        Initialize the forward dynamics model.

        Args:
            num_states: Dimension of the state vector.
            num_controls: Dimension of the control vector.
            state_names: Optional descriptive names for state variables.
            control_names: Optional descriptive names for control variables.
        """
        self._num_states = num_states
        self._num_controls = num_controls

        # Generate default names if not provided
        if state_names is None:
            state_names = [f"state_{i}" for i in range(num_states)]
        if control_names is None:
            control_names = [f"control_{i}" for i in range(num_controls)]

        self._state_names = state_names
        self._control_names = control_names

        # Build lookup dictionaries for name-based access
        self._state_name_to_index = {
            name: i for i, name in enumerate(self._state_names)
        }
        self._control_name_to_index = {
            name: i for i, name in enumerate(self._control_names)
        }

    @property
    def num_states(self) -> int:
        """Returns the number of state variables."""
        return self._num_states

    @property
    def num_controls(self) -> int:
        """Returns the number of control variables."""
        return self._num_controls

    @property
    def state_names(self) -> List[str]:
        """Returns the names of state variables."""
        return self._state_names

    @property
    def control_names(self) -> List[str]:
        """Returns the names of control variables."""
        return self._control_names

    @property
    def params(self) -> Dict[str, Any]:
        """Returns parameters dictionary for solver compatibility."""
        return {
            "num_states": self._num_states,
            "num_controls": self._num_controls,
            "names_states": self._state_names,
            "names_controls": self._control_names,
        }

    @abstractmethod
    def state_dot(
        self,
        state: Any,
        control: Any,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """
        Compute the continuous-time state derivative.

        Returns dx/dt = f(x, u) where f describes the system dynamics.

        Args:
            state: Current state vector (num_states,).
            control: Control input vector (num_controls,).
            params: Optional additional parameters for dynamics evaluation.

        Returns:
            State derivative vector (num_states,).
        """
        pass

    def get_state_by_name(self, state: Any, name: str) -> Any:
        """Get a specific state variable by name."""
        return state[self._state_name_to_index[name]]

    def get_control_by_name(self, control: Any, name: str) -> Any:
        """Get a specific control variable by name."""
        return control[self._control_name_to_index[name]]

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"num_states={self._num_states}, "
            f"num_controls={self._num_controls})"
        )
