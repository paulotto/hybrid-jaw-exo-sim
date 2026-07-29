# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
PID Controller Core Implementation.

Provides a unified, efficient PID controller with vectorized NumPy operations
that supports both scalar and per-joint gain configurations. This is the
simulator-independent base implementation.

Key Features:
    - Fully vectorized NumPy operations (no Python loops in hot path)
    - Pre-allocated arrays to avoid allocation in control loop
    - Configurable output clamping and error inversion
    - Anti-windup with configurable limits
    - Optional derivative filtering for noise rejection
    - Error deadband for steady-state stability
    - Velocity feedforward support

Classes:
    PIDConfig: Configuration dataclass for PID gains and behavior.
    PIDResult: Result container from PID computation with diagnostics.
    PIDController: Efficient vectorized PID controller.

Example:
    >>> config = PIDConfig(kp=50.0, ki=5.0, kd=10.0)
    >>> pid = PIDController(num_joints=24, config=config)
    >>>
    >>> # In control loop
    >>> result = pid.compute(
    ...     current=data.actuator_length,
    ...     target=reference_lengths,
    ...     dt=model.opt.timestep,
    ... )
    >>> data.ctrl[:] = result.control

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import NamedTuple, Optional, Union

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class PIDConfig:
    """Configuration for PID controller.

    Gains can be scalar (applied to all joints) or per-joint arrays.
    Supports advanced features like derivative filtering, error deadband,
    and configurable output clamping.

    Attributes:
        kp: Proportional gain. Higher values = faster response, risk of oscillation.
        ki: Integral gain. Reduces steady-state error, risk of overshoot.
        kd: Derivative gain. Dampens oscillations, sensitive to noise.
        anti_windup_limit: Maximum magnitude for integral term. If None, automatically
            calculated as `output_range / ki` so integral can provide full output range.
        derivative_filter_tau: Time constant for derivative low-pass filter (0 = disabled).
        error_deadband: Error magnitude below which no control is applied (0 = disabled).
        output_limits: Tuple of (min, max) for control output clamping.
        invert_error: If True, compute error as (current - target) instead of (target - current).
            Use True for muscle systems where positive activation should shorten the muscle.

    Example:
        >>> # General position tracking
        >>> config = PIDConfig(kp=100.0, ki=10.0, kd=20.0)
        >>>
        >>> # Muscle activation control (auto anti-windup)
        >>> config = PIDConfig(
        ...     kp=50.0, ki=5.0, kd=10.0,
        ...     output_limits=(0.0, 1.0),
        ...     anti_windup_limit=None,  # Auto: (1.0 - 0.0) / 5.0 = 0.2
        ... )
        >>>
        >>> # Per-joint gains
        >>> config = PIDConfig(
        ...     kp=np.array([100.0, 150.0, 200.0]),
        ...     ki=np.array([10.0, 15.0, 20.0]),
        ...     kd=np.array([20.0, 25.0, 30.0]),
        ... )
    """

    kp: Union[float, NDArray[np.floating]] = 100.0
    ki: Union[float, NDArray[np.floating]] = 10.0
    kd: Union[float, NDArray[np.floating]] = 20.0
    anti_windup_limit: Optional[float] = (
        None  # None = auto-calculate from output_limits/ki
    )
    derivative_filter_tau: float = 0.0
    error_deadband: float = 0.0
    output_limits: tuple[float, float] = (-np.inf, np.inf)
    invert_error: bool = False

    def get_anti_windup_limit(self) -> float:
        """Get effective anti-windup limit.

        If anti_windup_limit is None, automatically calculates based on
        output_limits and ki: limit = output_range / ki_mean.

        This ensures the integral term can provide the full output range
        but won't accumulate uselessly beyond that.

        Returns:
            Effective anti-windup limit value.
        """
        if self.anti_windup_limit is not None:
            return self.anti_windup_limit

        # Auto-calculate: output_range / ki
        output_min, output_max = self.output_limits

        # Handle infinite limits - use a sensible default
        if np.isinf(output_min) or np.isinf(output_max):
            return 10.0  # Fallback default for unbounded outputs

        output_range = output_max - output_min

        # Use mean ki if it's an array
        ki_scalar = (
            float(np.mean(self.ki))
            if isinstance(self.ki, np.ndarray)
            else float(self.ki)
        )

        if ki_scalar <= 0:
            return 10.0  # Fallback if ki is zero/negative

        return output_range / ki_scalar

    def to_arrays(self, num_joints: int) -> PIDConfig:
        """Convert scalar gains to per-joint arrays.

        Args:
            num_joints: Number of joints.

        Returns:
            New config with array gains.
        """
        return PIDConfig(
            kp=np.full(num_joints, self.kp)
            if np.isscalar(self.kp)
            else np.asarray(self.kp),
            ki=np.full(num_joints, self.ki)
            if np.isscalar(self.ki)
            else np.asarray(self.ki),
            kd=np.full(num_joints, self.kd)
            if np.isscalar(self.kd)
            else np.asarray(self.kd),
            anti_windup_limit=self.anti_windup_limit,
            derivative_filter_tau=self.derivative_filter_tau,
            error_deadband=self.error_deadband,
            output_limits=self.output_limits,
            invert_error=self.invert_error,
        )

    def to_dict(self) -> dict:
        """Convert configuration to JSON-serializable dictionary.

        Returns:
            Dictionary representation suitable for JSON serialization.
        """

        def _to_serializable(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            elif isinstance(v, (np.integer, np.floating)):
                return v.item()
            return v

        return {
            "kp": _to_serializable(self.kp),
            "ki": _to_serializable(self.ki),
            "kd": _to_serializable(self.kd),
            "anti_windup_limit": self.anti_windup_limit,  # None or float
            "anti_windup_limit_effective": self.get_anti_windup_limit(),  # Computed value
            "derivative_filter_tau": float(self.derivative_filter_tau),
            "error_deadband": float(self.error_deadband),
            "output_limits": list(self.output_limits),
            "invert_error": bool(self.invert_error),
        }

    @classmethod
    def from_dict(cls, d: dict) -> PIDConfig:
        """Create configuration from dictionary.

        Args:
            d: Dictionary with configuration values.

        Returns:
            PIDConfig instance.
        """
        # Handle gains - could be scalar or list
        kp = d.get("kp", 100.0)
        ki = d.get("ki", 10.0)
        kd = d.get("kd", 20.0)

        # Convert lists to numpy arrays
        if isinstance(kp, list):
            kp = np.array(kp)
        if isinstance(ki, list):
            ki = np.array(ki)
        if isinstance(kd, list):
            kd = np.array(kd)

        output_limits = d.get("output_limits", (-np.inf, np.inf))
        if isinstance(output_limits, list):
            output_limits = tuple(output_limits)

        # anti_windup_limit: None means auto-calculate, otherwise use provided value
        anti_windup_limit = d.get("anti_windup_limit", None)

        return cls(
            kp=kp,
            ki=ki,
            kd=kd,
            anti_windup_limit=anti_windup_limit,
            derivative_filter_tau=d.get("derivative_filter_tau", 0.0),
            error_deadband=d.get("error_deadband", 0.0),
            output_limits=output_limits,
            invert_error=d.get("invert_error", False),
        )


class PIDResult(NamedTuple):
    """Result from PID controller computation.

    Attributes:
        control: Control output clamped to output_limits (num_joints,).
        error: Tracking error (num_joints,).
        error_integral: Accumulated integral term (num_joints,).
        error_derivative: Filtered derivative term (num_joints,).
        p_term: Proportional contribution (num_joints,).
        i_term: Integral contribution (num_joints,).
        d_term: Derivative contribution (num_joints,).
    """

    control: NDArray[np.floating]
    error: NDArray[np.floating]
    error_integral: NDArray[np.floating]
    error_derivative: NDArray[np.floating]
    p_term: NDArray[np.floating]
    i_term: NDArray[np.floating]
    d_term: NDArray[np.floating]


class PIDController:
    """Vectorized PID controller for multi-joint systems.

    Computes control for all joints simultaneously using NumPy operations.
    Supports both position-only and position+velocity tracking with optional
    feedforward velocity terms.

    The error convention is configurable via `invert_error`:
    - invert_error=False (default): error = target - current
    - invert_error=True (muscle mode): error = current - target

    Example:
        >>> # General joint position tracking
        >>> pid = PIDController(num_joints=5, config=PIDConfig(kp=100, ki=10, kd=20))
        >>> for step in range(1000):
        ...     result = pid.compute(current=q, target=q_desired, dt=0.002)
        ...     tau = result.control
        >>>
        >>> # Muscle length tracking (output clamped to [0, 1])
        >>> config = PIDConfig(
        ...     kp=50, ki=5, kd=10,
        ...     output_limits=(0.0, 1.0),
        ...     invert_error=True,
        ... )
        >>> pid = PIDController(num_joints=24, config=config)
        >>> for step in range(1000):
        ...     result = pid.compute(
        ...         current=data.actuator_length,
        ...         target=reference[step],
        ...         dt=0.002,
        ...     )
        ...     data.ctrl[:] = result.control
    """

    def __init__(
        self,
        num_joints: int,
        config: Optional[PIDConfig] = None,
        joint_names: Optional[list[str]] = None,
    ):
        """Initialize PID controller.

        Args:
            num_joints: Number of joints to control.
            config: PID configuration (uses defaults if None).
            joint_names: Optional names for logging/debugging.
        """
        self._num_joints = num_joints
        self._config = (config or PIDConfig()).to_arrays(num_joints)
        self._joint_names = joint_names or [f"joint_{i}" for i in range(num_joints)]

        # Pre-allocate state arrays (avoid allocation in hot path)
        self._error_integral = np.zeros(num_joints, dtype=np.float64)
        self._prev_error = np.zeros(num_joints, dtype=np.float64)
        self._filtered_derivative = np.zeros(num_joints, dtype=np.float64)

        # Pre-allocate output arrays
        self._error = np.zeros(num_joints, dtype=np.float64)
        self._error_derivative = np.zeros(num_joints, dtype=np.float64)
        self._p_term = np.zeros(num_joints, dtype=np.float64)
        self._i_term = np.zeros(num_joints, dtype=np.float64)
        self._d_term = np.zeros(num_joints, dtype=np.float64)
        self._control = np.zeros(num_joints, dtype=np.float64)

        self._initialized = False

    @property
    def num_joints(self) -> int:
        """Number of controlled joints."""
        return self._num_joints

    @property
    def config(self) -> PIDConfig:
        """Current PID configuration."""
        return self._config

    @config.setter
    def config(self, new_config: PIDConfig) -> None:
        """Update PID configuration."""
        self._config = new_config.to_arrays(self._num_joints)

    @property
    def error_integral(self) -> NDArray[np.floating]:
        """Current integral term (read-only copy)."""
        return self._error_integral.copy()

    @property
    def joint_names(self) -> list[str]:
        """Names of controlled joints."""
        return self._joint_names

    def reset(self) -> None:
        """Reset controller state (integral, previous error, filter)."""
        self._error_integral.fill(0.0)
        self._prev_error.fill(0.0)
        self._filtered_derivative.fill(0.0)
        self._initialized = False
        logger.debug("PIDController reset")

    def compute(
        self,
        current: NDArray[np.floating],
        target: NDArray[np.floating],
        dt: float,
        velocity_current: Optional[NDArray[np.floating]] = None,
        velocity_target: Optional[NDArray[np.floating]] = None,
    ) -> PIDResult:
        """Compute PID control for all joints (vectorized).

        Args:
            current: Current joint values (num_joints,).
            target: Target joint values (num_joints,).
            dt: Timestep in seconds.
            velocity_current: Current joint velocities (optional, for D term).
            velocity_target: Target joint velocities (optional, for feedforward).

        Returns:
            PIDResult with control outputs and diagnostics.
        """
        cfg = self._config

        # Compute error based on convention
        if cfg.invert_error:
            # Muscle convention: positive error when muscle needs to shorten
            np.subtract(current, target, out=self._error)
        else:
            # Standard convention: positive error when below target
            np.subtract(target, current, out=self._error)

        # Apply deadband
        if cfg.error_deadband > 0:
            deadband_mask = np.abs(self._error) < cfg.error_deadband
            self._error[deadband_mask] = 0.0

        # Proportional term
        np.multiply(cfg.kp, self._error, out=self._p_term)

        # Integral term with anti-windup
        self._error_integral += self._error * dt
        anti_windup = cfg.get_anti_windup_limit()
        np.clip(
            self._error_integral,
            -anti_windup,
            anti_windup,
            out=self._error_integral,
        )
        np.multiply(cfg.ki, self._error_integral, out=self._i_term)

        # Derivative term
        if velocity_current is not None and velocity_target is not None:
            # Use velocity error directly (better for high-frequency noise)
            if cfg.invert_error:
                np.subtract(
                    velocity_current, velocity_target, out=self._error_derivative
                )
            else:
                np.subtract(
                    velocity_target, velocity_current, out=self._error_derivative
                )
            np.multiply(cfg.kd, self._error_derivative, out=self._d_term)
        elif self._initialized:
            # Numerical differentiation of position error
            np.subtract(self._error, self._prev_error, out=self._error_derivative)
            self._error_derivative /= dt

            # Optional low-pass filter for derivative
            if cfg.derivative_filter_tau > 0:
                alpha = dt / (cfg.derivative_filter_tau + dt)
                self._filtered_derivative += alpha * (
                    self._error_derivative - self._filtered_derivative
                )
                np.multiply(cfg.kd, self._filtered_derivative, out=self._d_term)
            else:
                np.multiply(cfg.kd, self._error_derivative, out=self._d_term)
        else:
            # First call, no derivative available
            self._error_derivative.fill(0.0)
            self._d_term.fill(0.0)

        # PID sum
        np.add(self._p_term, self._i_term, out=self._control)
        np.add(self._control, self._d_term, out=self._control)

        # Clamp to output limits
        np.clip(
            self._control,
            cfg.output_limits[0],
            cfg.output_limits[1],
            out=self._control,
        )

        # Update state for next iteration
        np.copyto(self._prev_error, self._error)
        self._initialized = True

        return PIDResult(
            control=self._control.copy(),
            error=self._error.copy(),
            error_integral=self._error_integral.copy(),
            error_derivative=self._error_derivative.copy(),
            p_term=self._p_term.copy(),
            i_term=self._i_term.copy(),
            d_term=self._d_term.copy(),
        )

    def compute_with_feedforward(
        self,
        current: NDArray[np.floating],
        target: NDArray[np.floating],
        feedforward: NDArray[np.floating],
        dt: float,
        velocity_current: Optional[NDArray[np.floating]] = None,
        velocity_target: Optional[NDArray[np.floating]] = None,
    ) -> NDArray[np.floating]:
        """Compute combined feedforward + feedback control.

        Typical use case when combining inverse dynamics (feedforward)
        with PID (feedback) for trajectory tracking.

        Args:
            current: Current joint values.
            target: Target joint values.
            feedforward: Feedforward term from inverse dynamics.
            dt: Timestep.
            velocity_current: Current joint velocities (optional).
            velocity_target: Target joint velocities (optional).

        Returns:
            Total control = feedforward + feedback, clamped to output_limits.
        """
        result = self.compute(
            current=current,
            target=target,
            dt=dt,
            velocity_current=velocity_current,
            velocity_target=velocity_target,
        )

        total_control = feedforward + result.control

        # Apply control limits
        cfg = self._config
        np.clip(
            total_control,
            cfg.output_limits[0],
            cfg.output_limits[1],
            out=total_control,
        )

        return total_control

    def set_gains(
        self,
        kp: Optional[Union[float, NDArray[np.floating]]] = None,
        ki: Optional[Union[float, NDArray[np.floating]]] = None,
        kd: Optional[Union[float, NDArray[np.floating]]] = None,
    ) -> None:
        """Update specific gains without resetting state.

        Args:
            kp: New proportional gain (None = keep current).
            ki: New integral gain (None = keep current).
            kd: New derivative gain (None = keep current).
        """
        if kp is not None:
            self._config.kp = (
                np.full(self._num_joints, kp) if np.isscalar(kp) else np.asarray(kp)
            )
        if ki is not None:
            self._config.ki = (
                np.full(self._num_joints, ki) if np.isscalar(ki) else np.asarray(ki)
            )
        if kd is not None:
            self._config.kd = (
                np.full(self._num_joints, kd) if np.isscalar(kd) else np.asarray(kd)
            )

    def set_joint_gains(
        self,
        joint_idx: int,
        kp: Optional[float] = None,
        ki: Optional[float] = None,
        kd: Optional[float] = None,
    ) -> None:
        """Set gains for a specific joint.

        Args:
            joint_idx: Joint index.
            kp: Proportional gain (None = keep current).
            ki: Integral gain (None = keep current).
            kd: Derivative gain (None = keep current).
        """
        cfg = self._config

        if kp is not None:
            if isinstance(cfg.kp, np.ndarray):
                cfg.kp[joint_idx] = kp
            else:
                kp_arr = np.full(self._num_joints, cfg.kp)
                kp_arr[joint_idx] = kp
                cfg.kp = kp_arr

        if ki is not None:
            if isinstance(cfg.ki, np.ndarray):
                cfg.ki[joint_idx] = ki
            else:
                ki_arr = np.full(self._num_joints, cfg.ki)
                ki_arr[joint_idx] = ki
                cfg.ki = ki_arr

        if kd is not None:
            if isinstance(cfg.kd, np.ndarray):
                cfg.kd[joint_idx] = kd
            else:
                kd_arr = np.full(self._num_joints, cfg.kd)
                kd_arr[joint_idx] = kd
                cfg.kd = kd_arr
