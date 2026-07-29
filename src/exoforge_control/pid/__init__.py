# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
PID Control Package.

Provides proportional-integral-derivative controllers for trajectory
tracking with support for:
- Vectorized multi-joint PID control
- Feedforward + feedback control
- Gain scheduling
- MuJoCo integration via callbacks
- Muscle and joint control presets
- Output clamping and anti-windup

Core Classes:
    PIDConfig: Configuration dataclass for PID gains and behavior.
    PIDResult: Result container from PID computation with diagnostics.
    PIDController: Efficient vectorized PID controller.

MuJoCo Integration:
    MuJoCoPIDController: PID with MuJoCo callback integration.
    MultiPIDController: Multiple PID controller groups.
    ControlMode: Enum for position/velocity/force control.

Scheduling:
    GainScheduledPIDController: PID with interpolated gain scheduling.
    ControllerConfig: Configuration for trajectory tracking controllers.
    TrajectoryControlMode: Enum for feedforward/feedback control modes.

Presets:
    muscle_conservative, muscle_moderate, muscle_aggressive: Muscle control presets.
    joint_position_conservative, joint_position_moderate, joint_position_aggressive: Joint control presets.

Example:
    >>> from exoforge_control.pid import PIDController, PIDConfig
    >>> from exoforge_control.pid.presets import muscle_moderate
    >>>
    >>> # Create muscle controller with moderate gains
    >>> config = muscle_moderate()
    >>> pid = PIDController(num_joints=24, config=config)
    >>>
    >>> # In simulation loop
    >>> result = pid.compute(current=data.actuator_length, target=targets, dt=0.002)
    >>> data.ctrl[:] = result.control
"""

from exoforge_control.pid.mujoco_pid import (
    ControlMode,
    MuJoCoPIDController,
    MultiPIDController,
)
from exoforge_control.pid.pid_abc import (
    PIDConfig,
    PIDController,
    PIDResult,
)
from exoforge_control.pid.scheduling import (
    ControllerConfig,
    GainScheduledPIDController,
    TrajectoryControlMode,
)

__all__ = [
    # Core PID (simulator-independent)
    "PIDConfig",
    "PIDController",
    "PIDResult",
    # MuJoCo integration
    "ControlMode",
    "MuJoCoPIDController",
    "MultiPIDController",
    # Scheduling and trajectory control
    "ControllerConfig",
    "GainScheduledPIDController",
    "TrajectoryControlMode",
]
