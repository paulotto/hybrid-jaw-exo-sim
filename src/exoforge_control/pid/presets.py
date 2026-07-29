# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
PID Controller Presets.

Factory functions for creating PIDConfig instances for common use cases.
These presets encode domain knowledge about typical gain settings for
different applications.

Example:
    >>> from exoforge_control.pid import PIDController
    >>> from exoforge_control.pid.presets import muscle_moderate
    >>>
    >>> # Create muscle controller with moderate gains
    >>> config = muscle_moderate()
    >>> pid = PIDController(num_joints=24, config=config)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from typing import Optional

from exoforge_control.pid.pid_abc import PIDConfig

# =============================================================================
# Muscle Control Presets
# =============================================================================


def muscle_conservative() -> PIDConfig:
    """Conservative muscle control gains for initial testing.

    Low gains with slow response, suitable for:
    - Initial system testing
    - Debugging control issues
    - Systems with unknown dynamics

    Returns:
        PIDConfig configured for conservative muscle control.
    """
    return PIDConfig(
        kp=20.0,
        ki=2.0,
        kd=5.0,
        anti_windup_limit=None,  # Auto: 1.0 / 2.0 = 0.5
        derivative_filter_tau=0.0,
        error_deadband=0.0,
        output_limits=(0.0, 1.0),
        invert_error=True,
    )


def muscle_moderate() -> PIDConfig:
    """Moderate muscle control gains for typical tracking.

    Balanced gains suitable for:
    - General trajectory tracking
    - Most anatomical models
    - Production use

    Returns:
        PIDConfig configured for moderate muscle control.
    """
    return PIDConfig(
        kp=50.0,
        ki=5.0,
        kd=10.0,
        anti_windup_limit=None,  # Auto: 1.0 / 5.0 = 0.2
        derivative_filter_tau=0.0,
        error_deadband=0.0,
        output_limits=(0.0, 1.0),
        invert_error=True,
    )


def muscle_aggressive() -> PIDConfig:
    """Aggressive muscle control gains for fast tracking.

    High gains for rapid response, may cause oscillation. Suitable for:
    - Fast trajectory tracking requirements
    - Systems with high damping
    - When moderate gains are too slow

    Returns:
        PIDConfig configured for aggressive muscle control.
    """
    return PIDConfig(
        kp=100.0,
        ki=10.0,
        kd=20.0,
        anti_windup_limit=None,  # Auto: 1.0 / 10.0 = 0.1
        derivative_filter_tau=0.0,
        error_deadband=0.0,
        output_limits=(0.0, 1.0),
        invert_error=True,
    )


def muscle_with_filtering(
    kp: float = 50.0,
    ki: float = 5.0,
    kd: float = 10.0,
    filter_tau: float = 0.01,
) -> PIDConfig:
    """Muscle control with derivative filtering for noisy signals.

    Args:
        kp: Proportional gain.
        ki: Integral gain.
        kd: Derivative gain.
        filter_tau: Derivative filter time constant (seconds).

    Returns:
        PIDConfig configured for muscle control with filtering.
    """
    return PIDConfig(
        kp=kp,
        ki=ki,
        kd=kd,
        anti_windup_limit=None,  # Auto-calculated from output_limits/ki
        derivative_filter_tau=filter_tau,
        error_deadband=0.0,
        output_limits=(0.0, 1.0),
        invert_error=True,
    )


# =============================================================================
# Joint Position Control Presets
# =============================================================================


def joint_position_conservative() -> PIDConfig:
    """Conservative joint position control gains.

    Returns:
        PIDConfig configured for conservative joint control.
    """
    return PIDConfig(
        kp=50.0,
        ki=5.0,
        kd=10.0,
        anti_windup_limit=None,  # Auto: 200.0 / 5.0 = 40.0
        derivative_filter_tau=0.0,
        error_deadband=0.0,
        output_limits=(-100.0, 100.0),
        invert_error=False,
    )


def joint_position_moderate() -> PIDConfig:
    """Moderate joint position control gains.

    Balanced gains for typical joint tracking applications.

    Returns:
        PIDConfig configured for moderate joint control.
    """
    return PIDConfig(
        kp=100.0,
        ki=10.0,
        kd=20.0,
        anti_windup_limit=None,  # Auto: 2000.0 / 10.0 = 200.0
        derivative_filter_tau=0.0,
        error_deadband=0.0,
        output_limits=(-1000.0, 1000.0),
        invert_error=False,
    )


def joint_position_aggressive() -> PIDConfig:
    """Aggressive joint position control gains.

    Returns:
        PIDConfig configured for aggressive joint control.
    """
    return PIDConfig(
        kp=200.0,
        ki=20.0,
        kd=40.0,
        anti_windup_limit=None,  # Auto: 2000.0 / 20.0 = 100.0
        derivative_filter_tau=0.0,
        error_deadband=0.0,
        output_limits=(-1000.0, 1000.0),
        invert_error=False,
    )


# =============================================================================
# Custom Preset Factory
# =============================================================================


def custom_muscle_config(
    kp: float = 50.0,
    ki: float = 5.0,
    kd: float = 10.0,
    anti_windup_limit: Optional[float] = None,
    derivative_filter_tau: float = 0.0,
    error_deadband: float = 0.0,
) -> PIDConfig:
    """Create custom muscle control configuration.

    Convenience factory that sets muscle-appropriate defaults for
    output_limits and invert_error.

    Args:
        kp: Proportional gain.
        ki: Integral gain.
        kd: Derivative gain.
        anti_windup_limit: Maximum integral term magnitude. None = auto-calculate
            from output_limits/ki (recommended).
        derivative_filter_tau: Low-pass filter time constant for derivative.
        error_deadband: Error magnitude below which control is zero.

    Returns:
        PIDConfig configured for muscle control.
    """
    return PIDConfig(
        kp=kp,
        ki=ki,
        kd=kd,
        anti_windup_limit=anti_windup_limit,
        derivative_filter_tau=derivative_filter_tau,
        error_deadband=error_deadband,
        output_limits=(0.0, 1.0),
        invert_error=True,
    )


def custom_joint_config(
    kp: float = 100.0,
    ki: float = 10.0,
    kd: float = 20.0,
    anti_windup_limit: Optional[float] = None,
    output_min: float = -1000.0,
    output_max: float = 1000.0,
) -> PIDConfig:
    """Create custom joint position control configuration.

    Args:
        kp: Proportional gain.
        ki: Integral gain.
        kd: Derivative gain.
        anti_windup_limit: Maximum integral term magnitude. None = auto-calculate
            from output_limits/ki (recommended).
        output_min: Minimum control output (torque/force).
        output_max: Maximum control output (torque/force).

    Returns:
        PIDConfig configured for joint position control.
    """
    return PIDConfig(
        kp=kp,
        ki=ki,
        kd=kd,
        anti_windup_limit=anti_windup_limit,
        derivative_filter_tau=0.0,
        error_deadband=0.0,
        output_limits=(output_min, output_max),
        invert_error=False,
    )
