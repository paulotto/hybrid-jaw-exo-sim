# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Actuator Length Trajectory Tracker.

High-level tracker that combines reference generation, interpolation,
and PID control for real-time actuator length tracking in MuJoCo simulations.

Supports selective actuator control - you can specify which actuators to track
and control (e.g., muscles only, excluding tendon actuators).

Integrates with MuJoCo's callback system for seamless simulation:
    >>> with ActuatorLengthTracker.from_reference(model, data, reference):
    ...     for _ in range(1000):
    ...         mujoco.mj_step(model, data)

Features:
    - Automatic reference interpolation at simulation timestep
    - MuJoCo callback integration (mjcb_control)
    - Real-time tracking metrics
    - Support for both offline references and live target updates
    - Selective actuator control (only control specified actuators)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d

from exoforge_control.pid import PIDConfig, PIDController, PIDResult
from exoforge_control.pid.presets import muscle_moderate
from exoforge_control.tracking.reference_generator import (
    ActuatorLengthReference,
    _get_actuator_names,
    _resolve_actuator_ids,
)

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

logger = logging.getLogger(__name__)


@dataclass
class TrackerConfig:
    """Configuration for actuator length tracker.

    Attributes:
        pid_config: PID controller configuration.
        interpolation_kind: Scipy interp1d kind ('linear', 'cubic', etc.).
        loop_trajectory: Loop trajectory when time exceeds duration.
        record_history: Record tracking history for analysis.
        history_downsample: Downsample factor for history recording (1 = every step).
    """

    pid_config: PIDConfig = field(default_factory=muscle_moderate)
    interpolation_kind: str = "linear"
    loop_trajectory: bool = False
    record_history: bool = True
    history_downsample: int = 1

    def to_dict(self) -> dict:
        """Convert configuration to JSON-serializable dictionary.

        Returns:
            Dictionary representation suitable for JSON serialization.
        """
        return {
            "pid_config": self.pid_config.to_dict(),
            "interpolation_kind": self.interpolation_kind,
            "loop_trajectory": self.loop_trajectory,
            "record_history": self.record_history,
            "history_downsample": self.history_downsample,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TrackerConfig:
        """Create configuration from dictionary.

        Args:
            d: Dictionary with configuration values.

        Returns:
            TrackerConfig instance.
        """
        pid_dict = d.get("pid_config", {})
        pid_config = PIDConfig.from_dict(pid_dict) if pid_dict else muscle_moderate()

        return cls(
            pid_config=pid_config,
            interpolation_kind=d.get("interpolation_kind", "linear"),
            loop_trajectory=d.get("loop_trajectory", False),
            record_history=d.get("record_history", True),
            history_downsample=d.get("history_downsample", 1),
        )


@dataclass
class TrackingResult:
    """Results from a tracking session.

    Attributes:
        times: Time stamps of recorded data (M,).
        target_lengths: Target actuator lengths at each time (M, num_actuators).
        actual_lengths: Actual actuator lengths at each time (M, num_actuators).
        controls: Applied control signals (M, num_actuators).
        errors: Tracking errors (M, num_actuators).
        tracking_site_positions: Cartesian positions of tracking site (M, 3).
    """

    times: NDArray[np.floating]
    target_lengths: NDArray[np.floating]
    actual_lengths: NDArray[np.floating]
    controls: NDArray[np.floating]
    errors: NDArray[np.floating]
    tracking_site_positions: Optional[NDArray[np.floating]] = None

    @property
    def num_frames(self) -> int:
        """Number of recorded frames."""
        return len(self.times)

    @property
    def mean_length_error(self) -> float:
        """Mean absolute length error across all actuators and time."""
        return float(np.mean(np.abs(self.errors)))

    @property
    def max_length_error(self) -> float:
        """Maximum absolute length error."""
        return float(np.max(np.abs(self.errors)))

    @property
    def rms_length_error(self) -> float:
        """RMS length error."""
        return float(np.sqrt(np.mean(self.errors**2)))

    @property
    def per_actuator_rms_error(self) -> NDArray[np.floating]:
        """RMS error per actuator (num_actuators,)."""
        return np.sqrt(np.mean(self.errors**2, axis=0))

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "times": self.times,
            "target_lengths": self.target_lengths,
            "actual_lengths": self.actual_lengths,
            "controls": self.controls,
            "errors": self.errors,
            "tracking_site_positions": self.tracking_site_positions,
            "mean_length_error": self.mean_length_error,
            "max_length_error": self.max_length_error,
            "rms_length_error": self.rms_length_error,
        }


class ActuatorLengthTracker:
    """High-level actuator length trajectory tracker.

    Combines reference interpolation and PID control, integrating with
    MuJoCo's simulation loop via the mjcb_control callback.

    Supports selective actuator control - only specified actuators are
    controlled, leaving others unchanged.

    Example:
        >>> # From pre-generated reference
        >>> reference = ActuatorLengthReference.load("actuator_refs.h5")
        >>> tracker = ActuatorLengthTracker.from_reference(model, data, reference)
        >>>
        >>> # Run simulation with automatic control
        >>> with tracker:
        ...     while data.time < reference.duration:
        ...         mujoco.mj_step(model, data)
        >>>
        >>> # Get results
        >>> result = tracker.get_results()
        >>> print(f"Mean error: {result.mean_length_error * 1000:.2f} mm")
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        actuator_ids: Optional[Sequence[int]] = None,
        config: Optional[TrackerConfig] = None,
    ):
        """Initialize tracker.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (modified during simulation).
            actuator_ids: Actuator IDs to control. If None, controls all actuators.
            config: Tracker configuration.

        Raises:
            ValueError: If actuator_ids contains invalid IDs or is empty.
        """
        self._model = model
        self._data = data
        self._config = config or TrackerConfig()

        # Resolve and validate actuator IDs
        self._actuator_ids = _resolve_actuator_ids(model, actuator_ids)
        self._actuator_names = _get_actuator_names(model, self._actuator_ids)
        self._num_actuators = len(self._actuator_ids)

        # Initialize PID controller for tracked actuators only
        self._pid = PIDController(
            num_joints=self._num_actuators,
            config=self._config.pid_config,
        )

        # Reference data (set via set_reference or factory methods)
        self._reference: Optional[ActuatorLengthReference] = None
        self._interpolator: Optional[Callable[[float], NDArray[np.floating]]] = None
        self._reference_duration: float = 0.0

        # Callback state
        self._prev_callback: Optional[Callable] = None
        self._installed = False

        # History recording
        self._history_times: list[float] = []
        self._history_targets: list[NDArray[np.floating]] = []
        self._history_actuals: list[NDArray[np.floating]] = []
        self._history_controls: list[NDArray[np.floating]] = []
        self._history_errors: list[NDArray[np.floating]] = []
        self._history_positions: list[NDArray[np.floating]] = []
        self._step_counter = 0

        # Tracking site (for recording Cartesian position)
        self._tracking_site_id: Optional[int] = None

        # Pre-allocated arrays (sized for tracked actuators)
        self._current_targets = np.zeros(self._num_actuators, dtype=np.float64)
        self._ctrl_buffer = np.zeros(self._num_actuators, dtype=np.float64)

        logger.debug(
            f"Tracker initialized for {self._num_actuators} actuators: "
            f"{self._actuator_names}"
        )

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def actuator_ids(self) -> NDArray[np.intp]:
        """IDs of tracked actuators."""
        return self._actuator_ids

    @property
    def actuator_names(self) -> list[str]:
        """Names of tracked actuators."""
        return self._actuator_names

    @property
    def num_actuators(self) -> int:
        """Number of tracked actuators."""
        return self._num_actuators

    @property
    def reference(self) -> Optional[ActuatorLengthReference]:
        """Current reference trajectory."""
        return self._reference

    @property
    def pid_controller(self) -> PIDController:
        """Underlying PID controller."""
        return self._pid

    @property
    def is_installed(self) -> bool:
        """Whether callback is installed."""
        return self._installed

    # =========================================================================
    # Factory methods
    # =========================================================================

    @classmethod
    def from_reference(
        cls,
        model: MjModel,
        data: MjData,
        reference: ActuatorLengthReference,
        config: Optional[TrackerConfig] = None,
        tracking_site: Optional[str] = None,
        actuator_ids: Optional[Sequence[int]] = None,
        actuator_names: Optional[Sequence[str]] = None,
    ) -> ActuatorLengthTracker:
        """Create tracker from pre-generated reference.

        The controlled actuators are taken from the reference: by
        ``reference.actuator_names`` (prefix-tolerant, so the reference works
        on any model with the same actuator names), falling back to
        ``reference.actuator_ids`` only when the reference stores no names.
        If the reference stores neither, ``actuator_names`` / ``actuator_ids``
        select the actuators (default: all).

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            reference: Pre-generated actuator length reference.
            config: Tracker configuration.
            tracking_site: Site name to record position (for evaluation).
            actuator_ids: Expected actuator IDs; must match the reference.
            actuator_names: Expected actuator names; must match the reference.

        Returns:
            Configured ActuatorLengthTracker.

        Raises:
            ValueError: If the reference's actuators are not in the model, or
                the given actuator_names / actuator_ids select different
                actuators than the reference.
        """
        from exoforge_control.model_names import resolve_actuator_ids

        requested_ids: Optional[list[int]] = None
        if actuator_names is not None:
            requested_ids = resolve_actuator_ids(model, actuator_names)
        if actuator_ids is not None:
            ids = [int(i) for i in actuator_ids]
            if requested_ids is not None and ids != requested_ids:
                raise ValueError(
                    f"actuator_names {list(actuator_names or [])} resolve to "
                    f"{requested_ids}, but actuator_ids is {ids}."
                )
            requested_ids = ids

        if reference.has_actuator_selection:
            resolved_ids: Optional[list[int]] = reference.resolve_actuator_ids(model)
            if requested_ids is not None and requested_ids != resolved_ids:
                raise ValueError(
                    "Requested actuators do not match the reference: requested "
                    f"IDs {requested_ids}, reference actuators "
                    f"{reference.actuator_names} resolve to IDs {resolved_ids}. "
                    "Omit actuator_names/actuator_ids to use the reference's."
                )
        else:
            resolved_ids = requested_ids  # None → all actuators

        tracker = cls(model, data, actuator_ids=resolved_ids, config=config)
        tracker.set_reference(reference)

        if tracking_site:
            tracker.set_tracking_site(tracking_site)

        return tracker

    @classmethod
    def from_reference_file(
        cls,
        model: MjModel,
        data: MjData,
        reference_path: Path | str,
        config: Optional[TrackerConfig] = None,
        tracking_site: Optional[str] = None,
        actuator_ids: Optional[Sequence[int]] = None,
    ) -> ActuatorLengthTracker:
        """Create tracker from reference H5 file.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            reference_path: Path to reference H5 file.
            config: Tracker configuration.
            tracking_site: Site name to record position.
            actuator_ids: Actuator IDs to control (overrides reference).

        Returns:
            Configured ActuatorLengthTracker.
        """
        reference = ActuatorLengthReference.load(reference_path)
        return cls.from_reference(
            model, data, reference, config, tracking_site, actuator_ids
        )

    @classmethod
    def from_actuator_names(
        cls,
        model: MjModel,
        data: MjData,
        names: Sequence[str],
        reference: ActuatorLengthReference,
        config: Optional[TrackerConfig] = None,
        tracking_site: Optional[str] = None,
    ) -> ActuatorLengthTracker:
        """Create tracker for actuators specified by name.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            names: List of actuator names (with or without ``_`` prefix).
            reference: Pre-generated reference.
            config: Tracker configuration.
            tracking_site: Site name to record position.

        Returns:
            Configured ActuatorLengthTracker.

        Raises:
            ValueError: If any name is not found or names mismatch the reference.
        """
        return cls.from_reference(
            model, data, reference, config, tracking_site, actuator_names=names
        )

    # =========================================================================
    # Reference management
    # =========================================================================

    def set_reference(self, reference: ActuatorLengthReference) -> None:
        """Set the reference trajectory.

        Validates that reference has matching number of actuators.

        Args:
            reference: Actuator length reference data.

        Raises:
            ValueError: If reference.num_actuators != tracker.num_actuators.
        """
        if reference.num_actuators != self._num_actuators:
            raise ValueError(
                f"Reference has {reference.num_actuators} actuators, "
                f"but tracker is configured for {self._num_actuators}. "
                f"Ensure reference was generated with same actuator_ids."
            )

        self._reference = reference
        self._reference_duration = reference.duration

        # Build interpolator for efficient O(1) lookups
        # Handle edge case of single-frame reference
        if reference.num_frames > 1:
            self._interpolator = interp1d(
                reference.times,
                reference.lengths,
                axis=0,
                kind=self._config.interpolation_kind,
                bounds_error=False,
                fill_value=(reference.lengths[0], reference.lengths[-1]),  # type: ignore[arg-type]
            )
        else:
            # Single frame: constant target
            self._interpolator = lambda t: reference.lengths[0]

        logger.info(
            f"Set reference: {reference.num_frames} frames, "
            f"{reference.num_actuators} actuators, "
            f"duration={reference.duration:.2f}s"
        )

    def set_tracking_site(self, site_name: str) -> None:
        """Set site for Cartesian position recording.

        Args:
            site_name: MuJoCo site name.
        """
        from exoforge_control.model_names import resolve_site

        site_id, site_name = resolve_site(self._model, site_name)
        self._tracking_site_id = site_id
        logger.debug(f"Tracking site set to '{site_name}' (id={site_id})")

    # =========================================================================
    # Reference interpolation
    # =========================================================================

    def get_target_at_time(self, t: float) -> NDArray[np.floating]:
        """Get interpolated target lengths at time t.

        Args:
            t: Time in seconds.

        Returns:
            Target lengths (num_actuators,) for tracked actuators.
        """
        if self._interpolator is None:
            raise RuntimeError("No reference set. Call set_reference() first.")

        # Handle looping
        if self._config.loop_trajectory and self._reference_duration > 0:
            t = t % self._reference_duration

        return self._interpolator(t)

    # =========================================================================
    # Callback management
    # =========================================================================

    def install(self) -> ActuatorLengthTracker:
        """Install control callback into MuJoCo.

        After installation, mj_step() will automatically apply PID control.

        Returns:
            Self for method chaining.
        """
        if self._installed:
            raise RuntimeError("Tracker already installed")

        if self._interpolator is None:
            raise RuntimeError("No reference set. Call set_reference() first.")

        # Store previous callback
        self._prev_callback = mujoco.get_mjcb_control()

        # Create callback
        def control_callback(model: MjModel, data: MjData) -> None:
            self._control_step(model, data)
            if self._prev_callback is not None:
                self._prev_callback(model, data)

        mujoco.set_mjcb_control(control_callback)
        self._installed = True

        logger.info("Actuator length tracker installed")
        return self

    def uninstall(self) -> None:
        """Remove control callback from MuJoCo."""
        if not self._installed:
            return

        mujoco.set_mjcb_control(self._prev_callback)
        self._prev_callback = None
        self._installed = False

        logger.info("Actuator length tracker uninstalled")

    def __enter__(self) -> ActuatorLengthTracker:
        """Context manager entry."""
        return self.install()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.uninstall()

    # =========================================================================
    # Control loop
    # =========================================================================

    def _control_step(self, model: MjModel, data: MjData) -> None:
        """Compute and apply control (callback hot path)."""
        dt = model.opt.timestep
        t = data.time

        # Get interpolated targets
        np.copyto(self._current_targets, self.get_target_at_time(t))

        # Get current actuator lengths for tracked actuators only
        current_lengths = data.actuator_length[self._actuator_ids]

        # Compute PID control
        result = self._pid.compute(
            current=current_lengths,
            target=self._current_targets,
            dt=dt,
        )

        # Apply control to tracked actuators only (selective assignment)
        data.ctrl[self._actuator_ids] = result.control

        # Record history if enabled
        if self._config.record_history:
            self._step_counter += 1
            if self._step_counter % self._config.history_downsample == 0:
                self._history_times.append(t)
                self._history_targets.append(self._current_targets.copy())
                self._history_actuals.append(current_lengths.copy())
                self._history_controls.append(result.control.copy())
                self._history_errors.append(result.error.copy())

                if self._tracking_site_id is not None:
                    self._history_positions.append(
                        data.site_xpos[self._tracking_site_id].copy()
                    )

    # =========================================================================
    # State management
    # =========================================================================

    def reset(self) -> None:
        """Reset tracker state and history."""
        self._pid.reset()
        self._history_times.clear()
        self._history_targets.clear()
        self._history_actuals.clear()
        self._history_controls.clear()
        self._history_errors.clear()
        self._history_positions.clear()
        self._step_counter = 0
        logger.debug("Tracker reset")

    def get_results(self) -> TrackingResult:
        """Get tracking results from recorded history.

        Returns:
            TrackingResult with all recorded data.
        """
        if not self._history_times:
            raise RuntimeError("No history recorded. Run simulation first.")

        positions = (
            np.array(self._history_positions) if self._history_positions else None
        )

        return TrackingResult(
            times=np.array(self._history_times),
            target_lengths=np.array(self._history_targets),
            actual_lengths=np.array(self._history_actuals),
            controls=np.array(self._history_controls),
            errors=np.array(self._history_errors),
            tracking_site_positions=positions,
        )

    def step_manual(self, t: Optional[float] = None) -> PIDResult:
        """Manually compute one control step without callback.

        Useful for custom simulation loops or debugging.

        Args:
            t: Time to use (defaults to data.time).

        Returns:
            PID result with control and diagnostics.
        """
        if t is None:
            t = self._data.time

        targets = self.get_target_at_time(t)
        current_lengths = self._data.actuator_length[self._actuator_ids]

        result = self._pid.compute(
            current=current_lengths,
            target=targets,
            dt=self._model.opt.timestep,
        )

        return result
