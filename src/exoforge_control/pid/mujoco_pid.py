# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
MuJoCo PID Control Integration.

Provides seamless integration of PID controllers with MuJoCo simulations
using the mjcb_control callback mechanism. Supports position, velocity,
and force control modes for any actuator type (joints, tendons, muscles).

The callback is installed at the correct point in MuJoCo's pipeline
(after mj_fwdPosition, before mj_fwdActuation) ensuring proper timing.

Classes:
    ControlMode: Enum for position/velocity/force control.
    MuJoCoPIDController: Single-group PID controller with callback integration.
    MultiPIDController: Multiple PID controller groups with different settings.

Example:
    >>> model = mujoco.MjModel.from_xml_path("robot.xml")
    >>> data = mujoco.MjData(model)
    >>>
    >>> # Create controller for specific actuators
    >>> pid = MuJoCoPIDController.from_actuator_names(
    ...     model, data,
    ...     actuator_names=["motor1", "motor2"],
    ...     config=PIDConfig(kp=100.0, ki=10.0, kd=20.0),
    ... )
    >>>
    >>> # Set targets and run with automatic control
    >>> pid.set_targets(np.array([0.5, 0.3]))
    >>> with pid:
    ...     for _ in range(1000):
    ...         mujoco.mj_step(model, data)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from enum import Enum, auto
from typing import TYPE_CHECKING, Callable, Optional

import mujoco
import numpy as np

from exoforge_control.pid.pid_abc import PIDConfig, PIDController

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

logger = logging.getLogger(__name__)


class ControlMode(Enum):
    """Control mode for MuJoCo actuators.

    Determines what quantity is tracked by the PID controller.

    Attributes:
        POSITION: Track actuator_length (tendons) or joint position.
        VELOCITY: Track actuator_velocity or joint velocity.
        FORCE: Track actuator_force.
    """

    POSITION = auto()
    VELOCITY = auto()
    FORCE = auto()


# Type alias for target functions
TargetFunction = Callable[[float], np.ndarray]


class MuJoCoPIDController:
    """MuJoCo PID controller using mjcb_control callback.

    Efficiently manages PID control for multiple actuators with vectorized
    computation. Supports static targets, dynamic target functions, and
    trajectory tracking.

    The controller installs a callback into MuJoCo's simulation pipeline,
    allowing the simulation to be used normally with mj_step() while
    control is computed automatically.

    Example:
        >>> # Create controller for all actuators
        >>> pid = MuJoCoPIDController.for_all_actuators(
        ...     model, data,
        ...     config=PIDConfig(kp=100.0, ki=10.0, kd=20.0),
        ... )
        >>>
        >>> # Set targets and run simulation with context manager
        >>> pid.set_targets(np.zeros(model.nu))
        >>> with pid:
        ...     for _ in range(1000):
        ...         mujoco.mj_step(model, data)
        >>>
        >>> # Or manually install/uninstall
        >>> pid.install()
        >>> for _ in range(1000):
        ...     mujoco.mj_step(model, data)
        >>> pid.uninstall()
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        actuator_ids: np.ndarray,
        config: Optional[PIDConfig] = None,
        control_mode: ControlMode = ControlMode.POSITION,
    ):
        """Initialize MuJoCo PID controller.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (will be modified during simulation).
            actuator_ids: Array of actuator indices to control.
            config: PID configuration (uses defaults if None).
            control_mode: What to control (position, velocity, or force).
        """
        self._model = model
        self._data = data
        self._actuator_ids = np.asarray(actuator_ids, dtype=np.intp)
        self._num_actuators = len(self._actuator_ids)
        self._control_mode = control_mode

        # Get actuator names for logging
        self._actuator_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(aid))
            for aid in self._actuator_ids
        ]

        # Initialize underlying PID controller
        default_config = config or PIDConfig(kp=100.0, ki=10.0, kd=20.0)
        self._pid = PIDController(
            num_joints=self._num_actuators,
            config=default_config,
            joint_names=self._actuator_names,
        )

        # Target state
        self._targets = np.zeros(self._num_actuators)
        self._target_velocities: Optional[np.ndarray] = None
        self._target_function: Optional[TargetFunction] = None

        # Callback state
        self._prev_callback: Optional[Callable] = None
        self._installed = False

        # Pre-allocated arrays for efficiency
        self._feedback = np.zeros(self._num_actuators)
        self._feedback_velocity = np.zeros(self._num_actuators)

    # =========================================================================
    # Factory Methods
    # =========================================================================

    @classmethod
    def from_actuator_names(
        cls,
        model: MjModel,
        data: MjData,
        actuator_names: list[str],
        config: Optional[PIDConfig] = None,
        control_mode: ControlMode = ControlMode.POSITION,
    ) -> MuJoCoPIDController:
        """Create controller from actuator names.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            actuator_names: Names of actuators to control.
            config: PID configuration.
            control_mode: Control mode.

        Returns:
            Configured MuJoCoPIDController.

        Raises:
            ValueError: If any actuator name is not found.
        """
        actuator_ids = []
        missing = []

        for name in actuator_names:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid < 0:
                missing.append(name)
            else:
                actuator_ids.append(aid)

        if missing:
            raise ValueError(f"Actuators not found in model: {missing}")

        return cls(
            model=model,
            data=data,
            actuator_ids=np.array(actuator_ids, dtype=np.intp),
            config=config,
            control_mode=control_mode,
        )

    @classmethod
    def for_all_actuators(
        cls,
        model: MjModel,
        data: MjData,
        config: Optional[PIDConfig] = None,
        control_mode: ControlMode = ControlMode.POSITION,
    ) -> MuJoCoPIDController:
        """Create controller for all actuators in model.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            config: PID configuration.
            control_mode: Control mode.

        Returns:
            Configured MuJoCoPIDController for all actuators.
        """
        actuator_ids = np.arange(model.nu, dtype=np.intp)
        return cls(
            model=model,
            data=data,
            actuator_ids=actuator_ids,
            config=config,
            control_mode=control_mode,
        )

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def num_actuators(self) -> int:
        """Number of controlled actuators."""
        return self._num_actuators

    @property
    def actuator_ids(self) -> np.ndarray:
        """Actuator indices being controlled."""
        return self._actuator_ids

    @property
    def actuator_names(self) -> list[str]:
        """Names of controlled actuators."""
        return self._actuator_names

    @property
    def targets(self) -> np.ndarray:
        """Current target values."""
        return self._targets.copy()

    @property
    def config(self) -> PIDConfig:
        """Current PID configuration."""
        return self._pid.config

    @config.setter
    def config(self, new_config: PIDConfig) -> None:
        """Update PID configuration."""
        self._pid.config = new_config

    @property
    def is_installed(self) -> bool:
        """Whether the callback is currently installed."""
        return self._installed

    @property
    def control_mode(self) -> ControlMode:
        """Current control mode."""
        return self._control_mode

    @property
    def pid_controller(self) -> PIDController:
        """Underlying PID controller."""
        return self._pid

    # =========================================================================
    # Target Management
    # =========================================================================

    def set_targets(
        self,
        targets: np.ndarray,
        target_velocities: Optional[np.ndarray] = None,
    ) -> None:
        """Set static target values.

        Args:
            targets: Target values for each actuator (num_actuators,).
            target_velocities: Optional target velocities for feedforward.
        """
        if len(targets) != self._num_actuators:
            raise ValueError(
                f"Expected {self._num_actuators} targets, got {len(targets)}"
            )

        self._targets = np.asarray(targets, dtype=np.float64)
        self._target_velocities = (
            np.asarray(target_velocities, dtype=np.float64)
            if target_velocities is not None
            else None
        )
        self._target_function = None

    def set_target_function(self, target_fn: TargetFunction) -> None:
        """Set dynamic target function.

        The function is called each timestep with the current simulation
        time and should return target values for all actuators.

        Args:
            target_fn: Callable(time) -> targets array (num_actuators,).

        Example:
            >>> def sinusoidal_targets(t: float) -> np.ndarray:
            ...     return 0.5 * np.sin(2 * np.pi * t) * np.ones(3)
            >>> pid.set_target_function(sinusoidal_targets)
        """
        self._target_function = target_fn

    def set_target_by_name(self, actuator_name: str, target: float) -> None:
        """Set target for a specific actuator by name.

        Args:
            actuator_name: Name of the actuator.
            target: Target value.

        Raises:
            ValueError: If actuator is not controlled by this controller.
        """
        try:
            idx = self._actuator_names.index(actuator_name)
        except ValueError:
            raise ValueError(
                f"Actuator '{actuator_name}' not controlled by this controller. "
                f"Controlled actuators: {self._actuator_names}"
            )

        self._targets[idx] = target

    def capture_current_as_targets(self) -> None:
        """Capture current actuator state as targets.

        Useful for initializing targets to current configuration
        before starting control.
        """
        mujoco.mj_forward(self._model, self._data)
        self._targets = self._get_feedback().copy()
        logger.debug(f"Captured targets: {self._targets}")

    # =========================================================================
    # Callback Management
    # =========================================================================

    def install(self) -> MuJoCoPIDController:
        """Install the control callback into MuJoCo.

        After installation, mj_step() will automatically compute and
        apply PID control. Returns self for method chaining.

        Returns:
            Self for chaining.

        Raises:
            RuntimeError: If already installed.
        """
        if self._installed:
            raise RuntimeError("Controller is already installed")

        # Store previous callback for chaining
        self._prev_callback = mujoco.get_mjcb_control()

        # Create callback closure
        def control_callback(model: MjModel, data: MjData) -> None:
            self._control_step(model, data)
            # Chain to previous callback if exists
            if self._prev_callback is not None:
                self._prev_callback(model, data)

        mujoco.set_mjcb_control(control_callback)
        self._installed = True

        logger.debug(
            f"Installed PID callback for {self._num_actuators} actuators: "
            f"{self._actuator_names}"
        )

        return self

    def uninstall(self) -> None:
        """Remove the control callback from MuJoCo.

        Restores any previously installed callback.
        """
        if not self._installed:
            return

        mujoco.set_mjcb_control(self._prev_callback)
        self._prev_callback = None
        self._installed = False

        logger.debug("Uninstalled PID callback")

    def __enter__(self) -> MuJoCoPIDController:
        """Context manager entry - installs callback."""
        return self.install()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - uninstalls callback."""
        self.uninstall()

    # =========================================================================
    # Control Computation
    # =========================================================================

    def _get_feedback(self) -> np.ndarray:
        """Get current feedback based on control mode (vectorized)."""
        if self._control_mode == ControlMode.POSITION:
            np.take(
                self._data.actuator_length,
                self._actuator_ids,
                out=self._feedback,
            )
        elif self._control_mode == ControlMode.VELOCITY:
            np.take(
                self._data.actuator_velocity,
                self._actuator_ids,
                out=self._feedback,
            )
        else:  # FORCE
            np.take(
                self._data.actuator_force,
                self._actuator_ids,
                out=self._feedback,
            )

        return self._feedback

    def _get_feedback_velocity(self) -> np.ndarray:
        """Get current velocity feedback (vectorized)."""
        np.take(
            self._data.actuator_velocity,
            self._actuator_ids,
            out=self._feedback_velocity,
        )
        return self._feedback_velocity

    def _control_step(self, model: MjModel, data: MjData) -> None:
        """Compute and apply control (called from callback).

        This is the hot path - kept minimal and efficient.
        """
        dt = model.opt.timestep

        # Get targets (static or from function)
        if self._target_function is not None:
            targets = self._target_function(data.time)
        else:
            targets = self._targets

        # Get feedback
        feedback = self._get_feedback()

        # Get velocity feedback if available
        velocity_feedback = (
            self._get_feedback_velocity()
            if self._control_mode == ControlMode.POSITION
            else None
        )

        # Compute PID control
        result = self._pid.compute(
            current=feedback,
            target=targets,
            dt=dt,
            velocity_current=velocity_feedback,
            velocity_target=self._target_velocities,
        )

        # Apply control to actuators (vectorized assignment)
        data.ctrl[self._actuator_ids] = result.control

    def compute_control(self) -> np.ndarray:
        """Manually compute control without applying it.

        Useful for debugging or when manual control application is needed.

        Returns:
            Control array (num_actuators,).
        """
        dt = self._model.opt.timestep

        if self._target_function is not None:
            targets = self._target_function(self._data.time)
        else:
            targets = self._targets

        feedback = self._get_feedback()
        velocity_feedback = (
            self._get_feedback_velocity()
            if self._control_mode == ControlMode.POSITION
            else None
        )

        result = self._pid.compute(
            current=feedback,
            target=targets,
            dt=dt,
            velocity_current=velocity_feedback,
            velocity_target=self._target_velocities,
        )

        return result.control

    # =========================================================================
    # State Management
    # =========================================================================

    def reset(self) -> None:
        """Reset controller state (integral term, etc.)."""
        self._pid.reset()

    def get_error(self) -> np.ndarray:
        """Get current tracking error.

        Returns:
            Error array (target - actual) for each actuator.
        """
        if self._target_function is not None:
            targets = self._target_function(self._data.time)
        else:
            targets = self._targets

        return targets - self._get_feedback()


class MultiPIDController:
    """Manages multiple PID controllers for different actuator groups.

    Useful when different actuator groups need different control modes
    or gain settings (e.g., jaw closers vs. openers).

    Example:
        >>> multi_pid = MultiPIDController(model, data)
        >>>
        >>> # Add controllers for different muscle groups
        >>> multi_pid.add_group(
        ...     "closers",
        ...     actuator_names=["masseter_l", "masseter_r"],
        ...     config=PIDConfig(kp=500.0, ki=50.0, kd=20.0),
        ... )
        >>> multi_pid.add_group(
        ...     "openers",
        ...     actuator_names=["digastric_l", "digastric_r"],
        ...     config=PIDConfig(kp=300.0, ki=30.0, kd=15.0),
        ... )
        >>>
        >>> # Install all controllers and run
        >>> with multi_pid:
        ...     multi_pid.set_group_targets("closers", np.array([0.01, 0.01]))
        ...     for _ in range(1000):
        ...         mujoco.mj_step(model, data)
    """

    def __init__(self, model: MjModel, data: MjData):
        """Initialize multi-controller manager.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
        """
        self._model = model
        self._data = data
        self._controllers: dict[str, MuJoCoPIDController] = {}
        self._installed = False

    def add_group(
        self,
        name: str,
        actuator_names: list[str],
        config: Optional[PIDConfig] = None,
        control_mode: ControlMode = ControlMode.POSITION,
    ) -> MultiPIDController:
        """Add a controller group.

        Args:
            name: Group name for later reference.
            actuator_names: Actuators in this group.
            config: PID configuration for this group.
            control_mode: Control mode for this group.

        Returns:
            Self for chaining.

        Raises:
            RuntimeError: If called while controllers are installed.
        """
        if self._installed:
            raise RuntimeError("Cannot add groups while installed")

        self._controllers[name] = MuJoCoPIDController.from_actuator_names(
            model=self._model,
            data=self._data,
            actuator_names=actuator_names,
            config=config,
            control_mode=control_mode,
        )

        return self

    def get_group(self, name: str) -> MuJoCoPIDController:
        """Get a controller group by name.

        Args:
            name: Group name.

        Returns:
            The controller for that group.
        """
        return self._controllers[name]

    def set_group_targets(self, name: str, targets: np.ndarray) -> None:
        """Set targets for a specific group.

        Args:
            name: Group name.
            targets: Target values.
        """
        self._controllers[name].set_targets(targets)

    def set_group_config(self, name: str, config: PIDConfig) -> None:
        """Set configuration for a specific group.

        Args:
            name: Group name.
            config: New PID configuration.
        """
        self._controllers[name].config = config

    def install(self) -> MultiPIDController:
        """Install all controller callbacks.

        Returns:
            Self for chaining.
        """
        if self._installed:
            raise RuntimeError("Already installed")

        for controller in self._controllers.values():
            controller.install()

        self._installed = True
        return self

    def uninstall(self) -> None:
        """Uninstall all controller callbacks."""
        for controller in reversed(list(self._controllers.values())):
            controller.uninstall()

        self._installed = False

    def reset(self) -> None:
        """Reset all controllers."""
        for controller in self._controllers.values():
            controller.reset()

    def capture_all_as_targets(self) -> None:
        """Capture current state as targets for all groups."""
        mujoco.mj_forward(self._model, self._data)
        for controller in self._controllers.values():
            controller.capture_current_as_targets()

    def __enter__(self) -> MultiPIDController:
        """Context manager entry."""
        return self.install()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.uninstall()

    @property
    def group_names(self) -> list[str]:
        """Names of all controller groups."""
        return list(self._controllers.keys())

    @property
    def is_installed(self) -> bool:
        """Whether controllers are installed."""
        return self._installed
