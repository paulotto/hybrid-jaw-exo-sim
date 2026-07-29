# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Gain Scheduled PID Controller.

Provides PID controllers with gain scheduling capability, where gains
vary based on a scheduling parameter (e.g., position, velocity magnitude,
or external condition).

Classes:
    GainScheduledPIDController: PID with interpolated gain scheduling.
    TrajectoryControlMode: Enum for feedforward/feedback control modes.
    ControllerConfig: Configuration for trajectory tracking controllers.

Example:
    >>> # Different gains for different jaw opening angles
    >>> schedule = {
    ...     0.0: PIDConfig(kp=100, ki=10, kd=20),  # Closed jaw
    ...     0.5: PIDConfig(kp=150, ki=15, kd=25),  # Mid opening
    ...     1.0: PIDConfig(kp=200, ki=20, kd=30),  # Fully open
    ... }
    >>> pid = GainScheduledPIDController(num_joints=5, gain_schedule=schedule)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Callable

import numpy as np

from exoforge_control.pid.pid_abc import PIDConfig, PIDController, PIDResult

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

    from exoforge_control.pid.mujoco_pid import MuJoCoPIDController


class GainScheduledPIDController:
    """PID controller with gain scheduling.

    Allows gains to vary based on a scheduling parameter (e.g., position,
    velocity magnitude, or external condition). Gains are linearly
    interpolated between schedule points.

    Example:
        >>> # Different gains for different jaw opening angles
        >>> schedule = {
        ...     0.0: PIDConfig(kp=100, ki=10, kd=20),
        ...     0.5: PIDConfig(kp=150, ki=15, kd=25),
        ...     1.0: PIDConfig(kp=200, ki=20, kd=30),
        ... }
        >>> pid = GainScheduledPIDController(
        ...     num_joints=5,
        ...     gain_schedule=schedule,
        ... )
        >>>
        >>> # Compute with scheduling parameter
        >>> result = pid.compute(
        ...     schedule_param=0.3,  # 30% of range
        ...     current=q,
        ...     target=q_desired,
        ...     dt=0.01,
        ... )
    """

    def __init__(
        self,
        num_joints: int,
        gain_schedule: dict[float, PIDConfig],
    ):
        """Initialize gain-scheduled PID controller.

        Args:
            num_joints: Number of joints to control.
            gain_schedule: Dictionary mapping schedule parameter to configs.
        """
        self._num_joints = num_joints
        self._gain_schedule = gain_schedule
        self._schedule_keys = sorted(gain_schedule.keys())

        # Use first config as initial
        initial_config = gain_schedule[self._schedule_keys[0]]
        self._pid = PIDController(num_joints, initial_config)

    @property
    def num_joints(self) -> int:
        """Number of controlled joints."""
        return self._num_joints

    @property
    def pid_controller(self) -> PIDController:
        """Underlying PID controller."""
        return self._pid

    def compute(
        self,
        schedule_param: float,
        current: np.ndarray,
        target: np.ndarray,
        dt: float,
        velocity_current: np.ndarray | None = None,
        velocity_target: np.ndarray | None = None,
    ) -> PIDResult:
        """Compute control with scheduled gains.

        Args:
            schedule_param: Parameter to look up gains (interpolated).
            current: Current joint values.
            target: Target joint values.
            dt: Timestep.
            velocity_current: Current joint velocities (optional).
            velocity_target: Target joint velocities (optional).

        Returns:
            PIDResult with control output.
        """
        # Interpolate config and update
        config = self._interpolate_config(schedule_param)
        self._pid.config = config

        return self._pid.compute(
            current=current,
            target=target,
            dt=dt,
            velocity_current=velocity_current,
            velocity_target=velocity_target,
        )

    def _interpolate_config(self, param: float) -> PIDConfig:
        """Linearly interpolate config based on schedule parameter."""
        # Clamp to schedule range
        param = np.clip(param, self._schedule_keys[0], self._schedule_keys[-1])

        # Find bracketing keys
        lower_key = self._schedule_keys[0]
        upper_key = self._schedule_keys[-1]

        for i, key in enumerate(self._schedule_keys[:-1]):
            if key <= param <= self._schedule_keys[i + 1]:
                lower_key = key
                upper_key = self._schedule_keys[i + 1]
                break

        # Linear interpolation factor
        if upper_key == lower_key:
            alpha = 0.0
        else:
            alpha = (param - lower_key) / (upper_key - lower_key)

        lower_cfg = self._gain_schedule[lower_key].to_arrays(self._num_joints)
        upper_cfg = self._gain_schedule[upper_key].to_arrays(self._num_joints)

        # Interpolate gains
        kp = (1 - alpha) * lower_cfg.kp + alpha * upper_cfg.kp
        ki = (1 - alpha) * lower_cfg.ki + alpha * upper_cfg.ki
        kd = (1 - alpha) * lower_cfg.kd + alpha * upper_cfg.kd

        return PIDConfig(
            kp=kp,
            ki=ki,
            kd=kd,
            anti_windup_limit=lower_cfg.anti_windup_limit,
            derivative_filter_tau=lower_cfg.derivative_filter_tau,
            error_deadband=lower_cfg.error_deadband,
            output_limits=lower_cfg.output_limits,
            invert_error=lower_cfg.invert_error,
        )

    def reset(self) -> None:
        """Reset controller state."""
        self._pid.reset()


# =============================================================================
# Trajectory Control Configuration
# =============================================================================


class TrajectoryControlMode(Enum):
    """Control mode for trajectory tracking.

    Determines how feedforward and feedback terms are combined during
    trajectory execution.

    Modes:
        FEEDFORWARD: Pure feedforward from inverse dynamics (no feedback).
            Control = u_ff from trajectory reproduction pipeline.
            Use when model is accurate and no disturbances expected.

        FEEDFORWARD_PID: Feedforward with PID feedback correction.
            Control = u_ff + PID(q_desired - q_actual).
            Recommended for most trajectory tracking applications.

        CLOSED_LOOP_PID: Pure PID feedback (no feedforward).
            Control = PID(q_desired - q_actual).
            Use when feedforward is unavailable or model-free control needed.
    """

    FEEDFORWARD = auto()
    FEEDFORWARD_PID = auto()
    CLOSED_LOOP_PID = auto()


# Type alias for controller factory function
ControllerFactory = Callable[
    ["MjModel", "MjData", "ControllerConfig"], "MuJoCoPIDController"
]


@dataclass
class ControllerConfig:
    """Configuration for trajectory tracking controllers.

    Aggregates control mode selection, PID configuration, and optional custom
    controller factory for flexible trajectory execution.

    Attributes:
        mode: Trajectory control mode (FEEDFORWARD, FEEDFORWARD_PID, CLOSED_LOOP_PID).
        pid_config: PID configuration for feedback control. Required for
            FEEDFORWARD_PID and CLOSED_LOOP_PID modes. Ignored for pure FEEDFORWARD.
        controller_factory: Optional factory function for custom controller creation.
            Signature: (model, data, config) -> MuJoCoPIDController.
            If None, uses default MuJoCoPIDController.for_all_actuators().
        control_timestep: Control update timestep. If None, uses model timestep.

    Example:
        >>> # Pure feedforward (no feedback)
        >>> config = ControllerConfig(mode=TrajectoryControlMode.FEEDFORWARD)
        >>>
        >>> # Feedforward + PID feedback
        >>> config = ControllerConfig(
        ...     mode=TrajectoryControlMode.FEEDFORWARD_PID,
        ...     pid_config=PIDConfig(kp=100.0, ki=10.0, kd=20.0),
        ... )
        >>>
        >>> # Custom controller factory for specific actuators
        >>> def custom_factory(model, data, cfg):
        ...     return MuJoCoPIDController.from_actuator_names(
        ...         model, data,
        ...         actuator_names=["motor1", "motor2"],
        ...         config=cfg.pid_config,
        ...     )
        >>> config = ControllerConfig(
        ...     mode=TrajectoryControlMode.FEEDFORWARD_PID,
        ...     pid_config=PIDConfig(kp=50.0, ki=5.0, kd=10.0),
        ...     controller_factory=custom_factory,
        ... )
    """

    mode: TrajectoryControlMode = TrajectoryControlMode.FEEDFORWARD
    pid_config: PIDConfig | None = None
    controller_factory: ControllerFactory | None = None
    control_timestep: float | None = None

    def __post_init__(self) -> None:
        """Validate configuration consistency."""
        if self.mode in (
            TrajectoryControlMode.FEEDFORWARD_PID,
            TrajectoryControlMode.CLOSED_LOOP_PID,
        ):
            if self.pid_config is None:
                # Use sensible defaults for PID modes
                self.pid_config = PIDConfig(kp=100.0, ki=10.0, kd=20.0)

    @classmethod
    def feedforward_only(cls) -> ControllerConfig:
        """Create pure feedforward configuration (no feedback)."""
        return cls(mode=TrajectoryControlMode.FEEDFORWARD)

    @classmethod
    def feedforward_pid(
        cls,
        kp: float = 100.0,
        ki: float = 10.0,
        kd: float = 20.0,
        anti_windup_limit: float = 10.0,
    ) -> ControllerConfig:
        """Create feedforward + PID feedback configuration.

        Args:
            kp: Proportional gain.
            ki: Integral gain.
            kd: Derivative gain.
            anti_windup_limit: Maximum integral term magnitude.

        Returns:
            ControllerConfig with FEEDFORWARD_PID mode.
        """
        return cls(
            mode=TrajectoryControlMode.FEEDFORWARD_PID,
            pid_config=PIDConfig(
                kp=kp,
                ki=ki,
                kd=kd,
                anti_windup_limit=anti_windup_limit,
            ),
        )

    @classmethod
    def closed_loop_pid(
        cls,
        kp: float = 100.0,
        ki: float = 10.0,
        kd: float = 20.0,
        anti_windup_limit: float = 10.0,
    ) -> ControllerConfig:
        """Create pure PID feedback configuration (no feedforward).

        Args:
            kp: Proportional gain.
            ki: Integral gain.
            kd: Derivative gain.
            anti_windup_limit: Maximum integral term magnitude.

        Returns:
            ControllerConfig with CLOSED_LOOP_PID mode.
        """
        return cls(
            mode=TrajectoryControlMode.CLOSED_LOOP_PID,
            pid_config=PIDConfig(
                kp=kp,
                ki=ki,
                kd=kd,
                anti_windup_limit=anti_windup_limit,
            ),
        )
