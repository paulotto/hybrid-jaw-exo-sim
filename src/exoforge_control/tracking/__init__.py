# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Actuator Length Trajectory Tracking Package.

Provides a geometry-first control approach for tracking recorded trajectories
by controlling actuator lengths via PID rather than inverse dynamics.

Supports selective actuator tracking - you can specify which actuators to
include (e.g., muscles only, excluding tendon actuators).

Key Components:
    ActuatorLengthReferenceGenerator: Offline generator for target actuator lengths
        - Loads Cartesian trajectory from H5
        - Solves IK for joint configurations
        - Extracts actuator lengths via mj_forward
        - Supports selective actuator tracking via actuator_ids

    PIDController: Efficient PID controller for actuator length tracking
        - Vectorized computation across tracked actuators
        - Muscle-aware clamping (0 to 1 activation)
        - Anti-windup and derivative filtering
        - Available from exoforge_control.pid package

    ActuatorLengthTracker: High-level tracker combining generation and control
        - Handles interpolation for real-time targets
        - Integrates with MuJoCo callback system
        - Selective actuator control (only controls tracked actuators)

Architecture:
    1. Offline Pass (ReferenceGenerator):
       Cartesian → IK → qpos → mj_forward → actuator_length[actuator_ids]

    2. Online Pass (Tracker):
       target_length(t) → PID → ctrl[actuator_ids] → mj_step → actual_length

Example:
    >>> from exoforge_control.tracking import (
    ...     ActuatorLengthReferenceGenerator,
    ...     ActuatorLengthTracker,
    ... )
    >>> # Generate reference lengths offline (muscles only)
    >>> generator = ActuatorLengthReferenceGenerator.from_actuator_prefix(
    ...     model, data, "muscle_"
    ... )
    >>> reference = generator.from_trajectory(
    ...     trajectory_path="jaw_motion.h5",
    ...     tracking_site="incisal_point",
    ... )
    >>> reference.save("actuator_references.h5")
    >>>
    >>> # Track online with PID
    >>> tracker = ActuatorLengthTracker.from_reference(model, data, reference)
    >>> with tracker:
    ...     for _ in range(1000):
    ...         mujoco.mj_step(model, data)

Author: Paul-Otto Müller
License: Apache-2.0
"""

# Re-export PID components for convenience (prefer direct import from pid package)
from exoforge_control.pid import PIDConfig, PIDController, PIDResult
from exoforge_control.tracking.reference_generator import (
    ActuatorLengthReference,
    ActuatorLengthReferenceGenerator,
    IKFailureStrategy,
    ReferenceGeneratorConfig,
)
from exoforge_control.tracking.tracker import (
    ActuatorLengthTracker,
    TrackerConfig,
    TrackingResult,
)

__all__ = [
    # Reference generation
    "ActuatorLengthReference",
    "ActuatorLengthReferenceGenerator",
    "IKFailureStrategy",
    "ReferenceGeneratorConfig",
    # PID controller (re-exported from pid package)
    "PIDConfig",
    "PIDController",
    "PIDResult",
    # High-level tracker
    "ActuatorLengthTracker",
    "TrackerConfig",
    "TrackingResult",
]
