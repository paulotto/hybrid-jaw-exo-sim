# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Common Type Definitions for Control Package.

Provides shared dataclasses and enums used across MPC, PID,
and inverse dynamics components.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, NamedTuple, Optional

import numpy as np


class DeviceType(Enum):
    """Supported device types for solver execution."""

    CPU = "cpu"
    GPU = "gpu"
    AUTO = "auto"  # Automatically detect best available


class SolverStatus(Enum):
    """Status codes returned by solvers."""

    SUCCESS = auto()
    MAX_ITER_REACHED = auto()
    INFEASIBLE = auto()
    NUMERICAL_ERROR = auto()
    TIMEOUT = auto()
    UNKNOWN_ERROR = auto()


class SolverResult(NamedTuple):
    """
    Result returned by control solvers.

    Attributes:
        states: Optimal state trajectory (horizon+1, num_states).
        controls: Optimal control trajectory (horizon+1, num_controls).
        status: Solver return status.
        solve_time: Time taken to solve (seconds).
        num_iterations: Number of solver iterations.
        cost: Final objective value.
        dual_variables: KKT multipliers (optional).
        info: Additional solver-specific information.
    """

    states: np.ndarray
    controls: np.ndarray
    status: SolverStatus
    solve_time: float
    num_iterations: int
    cost: float
    dual_variables: Optional[np.ndarray] = None
    info: Dict[str, Any] = {}

    @property
    def optimal_control(self) -> np.ndarray:
        """Returns the first control action (for receding horizon)."""
        return self.controls[0]

    @property
    def is_success(self) -> bool:
        """Returns True if solver converged successfully."""
        return self.status == SolverStatus.SUCCESS


@dataclass
class SolverConfiguration:
    """
    Configuration for control solvers.

    Attributes:
        max_iterations: Maximum number of solver iterations.
        tolerance: Convergence tolerance.
        verbose: Print solver progress.
        device: Target device (CPU/GPU/AUTO).
        warm_start: Enable warm-starting from previous solution.
        differentiable: Enable gradient computation through solver.
        timeout: Maximum solve time in seconds (0 = no timeout).
        extra_options: Solver-specific options dictionary.
    """

    max_iterations: int = 100
    tolerance: float = 1e-6
    verbose: bool = False
    device: DeviceType = DeviceType.AUTO
    warm_start: bool = True
    differentiable: bool = False
    timeout: float = 0.0
    extra_options: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.extra_options is None:
            self.extra_options = {}


@dataclass
class ControlBounds:
    """
    Bounds on states and controls for constrained optimization.

    Attributes:
        state_lower: Lower bounds on states (num_states,).
        state_upper: Upper bounds on states (num_states,).
        control_lower: Lower bounds on controls (num_controls,).
        control_upper: Upper bounds on controls (num_controls,).
    """

    state_lower: Optional[np.ndarray] = None
    state_upper: Optional[np.ndarray] = None
    control_lower: Optional[np.ndarray] = None
    control_upper: Optional[np.ndarray] = None

    @property
    def has_state_bounds(self) -> bool:
        """Check if state bounds are defined."""
        return self.state_lower is not None or self.state_upper is not None

    @property
    def has_control_bounds(self) -> bool:
        """Check if control bounds are defined."""
        return self.control_lower is not None or self.control_upper is not None


@dataclass
class CostFunctionConfig:
    """
    Configuration for quadratic cost functions.

    The cost function has the form::

        J = Σ_{t=0}^{N-1} [ (x_t - x_ref)ᵀ Q (x_t - x_ref)
                          + (u_t - u_ref)ᵀ R (u_t - u_ref) ]
            + (x_N - x_ref)ᵀ Q_f (x_N - x_ref)

    Where Q, R, and Q_f are diagonal weight matrices.

    Attributes:
        state_weights: Weights for state deviations (diagonal of Q) (num_states,).
        control_weights: Weights for control deviations (diagonal of R) (num_controls,).
        terminal_weights: Weights for terminal state deviations (diagonal of Q_f) (num_states,).
        reference_state: Reference state trajectory or point.
        reference_control: Reference control trajectory or point.
    """

    state_weights: np.ndarray  # Diagonal of Q matrix (num_states,)
    control_weights: np.ndarray  # Diagonal of R matrix (num_controls,)
    terminal_weights: Optional[np.ndarray] = None  # Diagonal of Q_f (num_states,)
    reference_state: Optional[np.ndarray] = None  # Reference trajectory or point
    reference_control: Optional[np.ndarray] = None  # Reference control

    def __post_init__(self):
        if self.terminal_weights is None:
            self.terminal_weights = self.state_weights * 10.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for solver interface."""
        return {
            "state_weights": self.state_weights,
            "control_weights": self.control_weights,
            "terminal_weights": self.terminal_weights,
            "reference_state": self.reference_state,
            "reference_control": self.reference_control,
        }
