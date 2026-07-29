# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Parameter Space Definition.

Defines the search space for PID parameter optimization with support for
bounds, log-scale transformations, and conversion to/from PIDConfig.

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from exoforge_control.pid import PIDConfig

logger = logging.getLogger(__name__)


@dataclass
class ParameterBounds:
    """Bounds for a single parameter.

    Attributes:
        lower: Lower bound.
        upper: Upper bound.
        log_scale: Whether to optimize in log space (good for gains).
        fixed: If not None, parameter is fixed to this value.
    """

    lower: float
    upper: float
    log_scale: bool = False
    fixed: Optional[float] = None

    def __post_init__(self) -> None:
        """Validate bounds."""
        if self.fixed is None:
            if self.lower >= self.upper:
                raise ValueError(
                    f"Lower bound {self.lower} >= upper bound {self.upper}"
                )
            if self.log_scale and self.lower <= 0:
                raise ValueError("Log scale requires positive lower bound")

    @property
    def is_fixed(self) -> bool:
        """Whether this parameter is fixed."""
        return self.fixed is not None

    def to_internal(self, value: float) -> float:
        """Transform value to internal optimizer space.

        Args:
            value: Value in original space.

        Returns:
            Value in optimizer space (log if log_scale).
        """
        if self.log_scale:
            return np.log(value)
        return value

    def from_internal(self, value: float) -> float:
        """Transform value from internal optimizer space.

        Args:
            value: Value in optimizer space.

        Returns:
            Value in original space.
        """
        if self.log_scale:
            return np.exp(value)
        return value

    @property
    def internal_bounds(self) -> tuple[float, float]:
        """Bounds in internal optimizer space."""
        if self.log_scale:
            return (np.log(self.lower), np.log(self.upper))
        return (self.lower, self.upper)


@dataclass
class ParameterSpace:
    """Search space for PID parameter optimization.

    Defines which parameters to optimize, their bounds, and transformations.
    Supports both global scalar gains and log-scale optimization.

    Attributes:
        kp: Bounds for proportional gain.
        ki: Bounds for integral gain.
        kd: Bounds for derivative gain.
        anti_windup_limit: Bounds for integral anti-windup limit.
        derivative_filter_tau: Bounds for derivative filter time constant.

    Example:
        >>> space = ParameterSpace.for_muscle()
        >>> bounds = space.get_bounds()  # For optimizer
        >>> pid_config = space.to_pid_config([50.0, 5.0, 10.0, 1.0])
    """

    kp: ParameterBounds = field(
        default_factory=lambda: ParameterBounds(1.0, 500.0, log_scale=True)
    )
    ki: ParameterBounds = field(
        default_factory=lambda: ParameterBounds(0.1, 100.0, log_scale=True)
    )
    kd: ParameterBounds = field(
        default_factory=lambda: ParameterBounds(0.1, 100.0, log_scale=True)
    )
    anti_windup_limit: ParameterBounds = field(
        default_factory=lambda: ParameterBounds(0.1, 50.0, log_scale=True)
    )
    derivative_filter_tau: ParameterBounds = field(
        default_factory=lambda: ParameterBounds(0.0, 0.1, log_scale=False, fixed=0.0)
    )

    # Fixed PIDConfig settings (not optimized)
    output_limits: tuple[float, float] = (0.0, 1.0)
    invert_error: bool = True  # Muscle mode
    error_deadband: float = 0.0

    def __post_init__(self) -> None:
        """Build parameter list."""
        self._build_param_list()

    def _build_param_list(self) -> None:
        """Build ordered list of optimizable parameters."""
        self._param_names: list[str] = []
        self._param_bounds: list[ParameterBounds] = []

        for name in ["kp", "ki", "kd", "anti_windup_limit", "derivative_filter_tau"]:
            bounds = getattr(self, name)
            if not bounds.is_fixed:
                self._param_names.append(name)
                self._param_bounds.append(bounds)

    @property
    def n_parameters(self) -> int:
        """Number of parameters to optimize."""
        return len(self._param_names)

    @property
    def parameter_names(self) -> list[str]:
        """Names of parameters being optimized."""
        return self._param_names.copy()

    def get_bounds(self) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Get bounds arrays for optimizer (in internal space).

        Returns:
            Tuple of (lower_bounds, upper_bounds) arrays.
        """
        lower = np.array([b.internal_bounds[0] for b in self._param_bounds])
        upper = np.array([b.internal_bounds[1] for b in self._param_bounds])
        return lower, upper

    def get_bounds_list(self) -> list[tuple[float, float]]:
        """Get bounds as list of tuples (for scipy)."""
        return [b.internal_bounds for b in self._param_bounds]

    def to_internal(self, params: dict[str, float]) -> NDArray[np.floating]:
        """Convert parameter dict to internal optimizer array.

        Args:
            params: Parameter values as dict.

        Returns:
            Array of values in internal optimizer space.
        """
        result = np.zeros(self.n_parameters)
        for i, name in enumerate(self._param_names):
            bounds = self._param_bounds[i]
            result[i] = bounds.to_internal(params[name])
        return result

    def from_internal(self, x: NDArray[np.floating]) -> dict[str, float]:
        """Convert internal optimizer array to parameter dict.

        Args:
            x: Array of values in internal optimizer space.

        Returns:
            Parameter values as dict.
        """
        params = {}
        for i, name in enumerate(self._param_names):
            bounds = self._param_bounds[i]
            params[name] = bounds.from_internal(float(x[i]))
        return params

    def to_pid_config(
        self,
        x: NDArray[np.floating] | dict[str, float],
    ) -> PIDConfig:
        """Create PIDConfig from optimizer parameters.

        Args:
            x: Parameter values (array in internal space or dict).

        Returns:
            Configured PIDConfig.
        """
        if isinstance(x, np.ndarray):
            params = self.from_internal(x)
        else:
            params = x

        # Get values, using fixed values where applicable
        kp_default = (
            self.kp.fixed if self.kp.is_fixed and self.kp.fixed is not None else 50.0
        )
        ki_default = (
            self.ki.fixed if self.ki.is_fixed and self.ki.fixed is not None else 5.0
        )
        kd_default = (
            self.kd.fixed if self.kd.is_fixed and self.kd.fixed is not None else 10.0
        )
        anti_windup_default = (
            self.anti_windup_limit.fixed
            if self.anti_windup_limit.is_fixed
            and self.anti_windup_limit.fixed is not None
            else 1.0
        )
        deriv_tau_default = (
            self.derivative_filter_tau.fixed
            if self.derivative_filter_tau.is_fixed
            and self.derivative_filter_tau.fixed is not None
            else 0.0
        )

        kp = params.get("kp", kp_default)
        ki = params.get("ki", ki_default)
        kd = params.get("kd", kd_default)
        anti_windup = params.get("anti_windup_limit", anti_windup_default)
        deriv_tau = params.get("derivative_filter_tau", deriv_tau_default)

        return PIDConfig(
            kp=kp,
            ki=ki,
            kd=kd,
            anti_windup_limit=anti_windup,
            derivative_filter_tau=deriv_tau,
            error_deadband=self.error_deadband,
            output_limits=self.output_limits,
            invert_error=self.invert_error,
        )

    def get_initial_point(
        self,
        initial_config: Optional[PIDConfig] = None,
    ) -> NDArray[np.floating]:
        """Get initial point for optimization.

        Args:
            initial_config: Starting PIDConfig (uses midpoint if None).

        Returns:
            Initial point in internal optimizer space.
        """
        if initial_config is not None:
            # Extract relevant parameters from config
            params = {
                "kp": float(
                    np.mean(initial_config.kp)
                    if isinstance(initial_config.kp, np.ndarray)
                    else initial_config.kp
                ),
                "ki": float(
                    np.mean(initial_config.ki)
                    if isinstance(initial_config.ki, np.ndarray)
                    else initial_config.ki
                ),
                "kd": float(
                    np.mean(initial_config.kd)
                    if isinstance(initial_config.kd, np.ndarray)
                    else initial_config.kd
                ),
                "anti_windup_limit": float(
                    np.mean(initial_config.anti_windup_limit)
                    if isinstance(initial_config.anti_windup_limit, np.ndarray)
                    else initial_config.anti_windup_limit
                ),
                "derivative_filter_tau": initial_config.derivative_filter_tau,
            }
            return self.to_internal(params)

        # Use geometric mean for log-scale, arithmetic for linear
        x0 = np.zeros(self.n_parameters)
        for i, bounds in enumerate(self._param_bounds):
            if bounds.log_scale:
                # Geometric mean in original space
                x0[i] = (bounds.internal_bounds[0] + bounds.internal_bounds[1]) / 2
            else:
                x0[i] = (bounds.lower + bounds.upper) / 2
        return x0

    @classmethod
    def for_muscle(cls) -> ParameterSpace:
        """Create parameter space for muscle length control.

        Uses muscle-appropriate defaults:
        - Output limits [0, 1] (normalized muscle activation)
        - Inverted error (muscle convention)
        - Log-scale for gains

        Returns:
            Configured ParameterSpace for muscles.
        """
        return cls(
            kp=ParameterBounds(10.0, 2000.0, log_scale=True),
            ki=ParameterBounds(0.1, 100.0, log_scale=True),
            kd=ParameterBounds(1.0, 100.0, log_scale=True),
            anti_windup_limit=ParameterBounds(0.5, 20.0, log_scale=True),
            derivative_filter_tau=ParameterBounds(
                0.0, 0.05, log_scale=False, fixed=0.0
            ),
            output_limits=(0.0, 1.0),
            invert_error=True,
        )

    @classmethod
    def for_tendon(cls) -> ParameterSpace:
        """Create parameter space for tendon length control.

        Uses tendon-appropriate defaults:
        - Output limits [-1, 1] (normalized tendon force)
        - Standard error convention
        - Log-scale for gains

        Returns:
            Configured ParameterSpace for tendons.
        """
        return cls(
            kp=ParameterBounds(10.0, 2000.0, log_scale=True),
            ki=ParameterBounds(0.1, 100.0, log_scale=True),
            kd=ParameterBounds(1.0, 100.0, log_scale=True),
            anti_windup_limit=ParameterBounds(0.5, 20.0, log_scale=True),
            derivative_filter_tau=ParameterBounds(
                0.0, 0.05, log_scale=False, fixed=0.0
            ),
            output_limits=(-1.0, 1.0),
            invert_error=False,
        )

    @classmethod
    def for_joint(cls) -> ParameterSpace:
        """Create parameter space for joint position control.

        Uses joint-appropriate defaults:
        - No output limits
        - Standard error convention
        - Higher gain ranges

        Returns:
            Configured ParameterSpace for joints.
        """
        return cls(
            kp=ParameterBounds(10.0, 1000.0, log_scale=True),
            ki=ParameterBounds(0.1, 200.0, log_scale=True),
            kd=ParameterBounds(1.0, 200.0, log_scale=True),
            anti_windup_limit=ParameterBounds(1.0, 100.0, log_scale=True),
            derivative_filter_tau=ParameterBounds(0.0, 0.1, log_scale=False, fixed=0.0),
            output_limits=(-np.inf, np.inf),
            invert_error=False,
        )

    @classmethod
    def minimal(cls) -> ParameterSpace:
        """Create minimal space optimizing only kp, ki, kd.

        Anti-windup and filter tau are fixed to reasonable defaults.

        Returns:
            Minimal ParameterSpace.
        """
        return cls(
            kp=ParameterBounds(10.0, 500.0, log_scale=True),
            ki=ParameterBounds(0.1, 100.0, log_scale=True),
            kd=ParameterBounds(1.0, 100.0, log_scale=True),
            anti_windup_limit=ParameterBounds(0.0, 0.0, fixed=10.0),
            derivative_filter_tau=ParameterBounds(0.0, 0.0, fixed=0.0),
        )
