# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Objective Function for PID Optimization.

Wraps MuJoCo simulation evaluation to provide a scalar objective value
for optimization algorithms.

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Optional

import mujoco
import numpy as np
from numpy.typing import NDArray

from exoforge_control.optimization.config import ObjectiveConfig, ObjectiveMetric
from exoforge_control.optimization.parameter_space import ParameterSpace
from exoforge_control.optimization.result import EvaluationRecord
from exoforge_control.pid import PIDConfig
from exoforge_control.tracking import (
    ActuatorLengthReference,
    ActuatorLengthTracker,
    TrackerConfig,
    TrackingResult,
)

logger = logging.getLogger(__name__)


@dataclass
class ObjectiveContext:
    """Shared context for objective function evaluation.

    Pre-loads model and reference to avoid repeated I/O during optimization.

    Attributes:
        model: MuJoCo model (shared, read-only).
        reference: Muscle length reference trajectory.
        tracking_site: Site name for position tracking.
        simulation_duration: Duration to simulate (None = full reference).
        tracker_config_base: Base tracker config (PID will be overwritten).
    """

    model: mujoco.MjModel
    reference: ActuatorLengthReference
    tracking_site: str
    simulation_duration: Optional[float] = None
    tracker_config_base: Optional[TrackerConfig] = None

    @classmethod
    def from_config(
        cls,
        model_path: str,
        reference: ActuatorLengthReference,
        tracking_site: str,
        simulation_duration: Optional[float] = None,
        tracker_config_base: Optional[TrackerConfig] = None,
    ) -> ObjectiveContext:
        """Create context from paths.

        Args:
            model_path: Path to MuJoCo XML model.
            reference: Pre-loaded reference trajectory.
            tracking_site: Site name for tracking.
            simulation_duration: Simulation duration.
            tracker_config_base: Base tracker config.

        Returns:
            Initialized ObjectiveContext.
        """
        model = mujoco.MjModel.from_xml_path(model_path)
        return cls(
            model=model,
            reference=reference,
            tracking_site=tracking_site,
            simulation_duration=simulation_duration,
            tracker_config_base=tracker_config_base,
        )


class PIDObjectiveFunction:
    """Objective function for PID parameter optimization.

    Evaluates PID parameters by running MuJoCo simulation and computing
    tracking error metrics. Thread-safe for parallel evaluation.

    Example:
        >>> context = ObjectiveContext.from_config(model_path, reference, site)
        >>> space = ParameterSpace.for_muscle()
        >>> objective = PIDObjectiveFunction(context, space)
        >>>
        >>> # Evaluate a parameter configuration
        >>> x = space.get_initial_point()
        >>> loss = objective(x)
    """

    def __init__(
        self,
        context: ObjectiveContext,
        parameter_space: ParameterSpace,
        objective_config: Optional[ObjectiveConfig] = None,
        callback: Optional[Callable[[EvaluationRecord], None]] = None,
    ):
        """Initialize objective function.

        Args:
            context: Shared evaluation context.
            parameter_space: Parameter space definition.
            objective_config: Objective configuration.
            callback: Optional callback for each evaluation.
        """
        self._context = context
        self._space = parameter_space
        self._config = objective_config or ObjectiveConfig()
        self._callback = callback

        # Evaluation counter
        self._n_evals = 0

        # Determine simulation duration
        self._duration = (
            context.simulation_duration
            if context.simulation_duration is not None
            else context.reference.duration
        )

    @property
    def n_evaluations(self) -> int:
        """Number of evaluations performed."""
        return self._n_evals

    def reset_counter(self) -> None:
        """Reset evaluation counter."""
        self._n_evals = 0

    def __call__(self, x: NDArray[np.floating]) -> float:
        """Evaluate objective function.

        This is the main entry point called by optimizers.

        Args:
            x: Parameter vector in internal optimizer space.

        Returns:
            Scalar loss value (lower is better).
        """
        start_time = time.perf_counter()

        # Convert parameters
        params = self._space.from_internal(x)
        pid_config = self._space.to_pid_config(params)

        # Run simulation
        try:
            result = self._evaluate_simulation(pid_config)
            loss = self._compute_loss(result)
            converged = True
        except Exception as e:
            logger.warning(f"Simulation failed: {e}")
            loss = 1e10  # Penalty for failed simulation
            result = None
            converged = False

        wall_time = time.perf_counter() - start_time
        self._n_evals += 1

        # Record evaluation
        if self._callback is not None:
            metrics = (
                {
                    "rms_length_error": result.rms_length_error,
                    "mean_length_error": result.mean_length_error,
                    "max_length_error": result.max_length_error,
                }
                if result is not None
                else {}
            )
            record = EvaluationRecord(
                iteration=self._n_evals - 1,
                parameters=params,
                loss=loss,
                metrics=metrics,
                wall_time=wall_time,
                converged=converged,
            )
            self._callback(record)

        return loss

    def evaluate_config(self, pid_config: PIDConfig) -> tuple[float, TrackingResult]:
        """Evaluate a specific PID configuration.

        Convenience method for evaluating a complete PIDConfig.

        Args:
            pid_config: PID configuration to evaluate.

        Returns:
            Tuple of (loss, tracking_result).
        """
        result = self._evaluate_simulation(pid_config)
        loss = self._compute_loss(result)
        return loss, result

    def _evaluate_simulation(self, pid_config: PIDConfig) -> TrackingResult:
        """Run simulation with given PID config.

        Creates fresh MjData for thread safety.

        Args:
            pid_config: PID configuration to use.

        Returns:
            Tracking results from simulation.
        """
        # Create fresh data for this evaluation (thread-safe)
        data = mujoco.MjData(self._context.model)

        # Create tracker config
        if self._context.tracker_config_base is not None:
            tracker_config = TrackerConfig(
                pid_config=pid_config,
                interpolation_kind=self._context.tracker_config_base.interpolation_kind,
                loop_trajectory=self._context.tracker_config_base.loop_trajectory,
                record_history=True,  # Always record for metrics
                history_downsample=self._context.tracker_config_base.history_downsample,
            )
        else:
            tracker_config = TrackerConfig(
                pid_config=pid_config,
                record_history=True,
            )

        # Suppress tracker logging during optimization
        tracker_logger = logging.getLogger("exoforge_control.tracking.tracker")
        original_level = tracker_logger.level
        tracker_logger.setLevel(logging.WARNING)

        try:
            # Create tracker
            tracker = ActuatorLengthTracker.from_reference(
                self._context.model,
                data,
                self._context.reference,
                tracker_config,
                tracking_site=self._context.tracking_site,
            )

            # Initialize at trajectory start
            ref = self._context.reference
            if ref.joint_positions is not None and len(ref.joint_positions) > 0:
                data.qpos[: len(ref.joint_positions[0])] = ref.joint_positions[0]
                data.qvel[:] = 0
                mujoco.mj_forward(self._context.model, data)

            # Run simulation
            with tracker:
                while data.time < self._duration:
                    mujoco.mj_step(self._context.model, data)

                    # Early termination check
                    if self._config.early_termination_threshold is not None:
                        error = np.abs(
                            data.actuator_length - tracker.get_target_at_time(data.time)
                        )
                        if np.max(error) > self._config.early_termination_threshold:
                            logger.debug(
                                f"Early termination at t={data.time:.3f}s, "
                                f"error={np.max(error):.4f}"
                            )
                            break

            return tracker.get_results()
        finally:
            # Restore tracker logging level
            tracker_logger.setLevel(original_level)

    def _compute_loss(self, result: TrackingResult) -> float:
        """Compute scalar loss from tracking results.

        Args:
            result: Simulation tracking results.

        Returns:
            Scalar loss value.
        """
        metric = self._config.primary_metric

        # Length-based metrics
        if metric in (ObjectiveMetric.MSE_LENGTH,):
            # MSE = mean of squared errors
            loss = result.rms_length_error ** 2
        elif metric in (ObjectiveMetric.RMSE_LENGTH, ObjectiveMetric.RMS_LENGTH_ERROR):
            # RMSE = sqrt(mean of squared errors)
            loss = result.rms_length_error
        elif metric in (ObjectiveMetric.MAE_LENGTH, ObjectiveMetric.MEAN_LENGTH_ERROR):
            # MAE = mean of absolute errors
            loss = result.mean_length_error
        elif metric == ObjectiveMetric.MAX_LENGTH_ERROR:
            loss = result.max_length_error

        # Position-based metrics (Cartesian)
        elif metric == ObjectiveMetric.MSE_POSITION:
            loss = self._compute_position_mse(result)
        elif metric in (ObjectiveMetric.RMSE_POSITION, ObjectiveMetric.RMS_POSITION_ERROR):
            mse = self._compute_position_mse(result)
            loss = np.sqrt(mse) if mse is not None else result.rms_length_error
        elif metric == ObjectiveMetric.MAE_POSITION:
            loss = self._compute_position_mae(result)
        elif metric == ObjectiveMetric.MAX_POSITION_ERROR:
            loss = self._compute_position_max(result)

        # Composite
        elif metric == ObjectiveMetric.COMPOSITE:
            loss = self._compute_composite_loss(result)
        else:
            # Fallback to RMSE length
            loss = result.rms_length_error

        # Add control effort penalty
        if self._config.control_effort_weight > 0:
            effort = np.mean(np.abs(result.controls))
            loss += self._config.control_effort_weight * float(effort)

        # Add smoothness penalty (control rate of change)
        if self._config.smoothness_weight > 0 and len(result.controls) > 1:
            dt = np.mean(np.diff(result.times))
            control_rate = np.diff(result.controls, axis=0) / dt
            smoothness = np.mean(np.abs(control_rate))
            loss += self._config.smoothness_weight * float(smoothness)

        return float(loss)

    def _compute_position_mse(self, result: TrackingResult) -> float:
        """Compute MSE of Cartesian position error.

        Args:
            result: Tracking results with site positions.

        Returns:
            Mean squared position error, or falls back to length MSE.
        """
        if result.tracking_site_positions is None:
            logger.warning("No position data available, falling back to length MSE")
            return result.rms_length_error ** 2

        # Compute reference positions via forward kinematics
        ref_positions = self._compute_reference_positions(result.times)
        if ref_positions is None:
            logger.warning("Could not compute reference positions, falling back to length MSE")
            return result.rms_length_error ** 2

        # MSE of position errors
        errors = result.tracking_site_positions - ref_positions
        mse = float(np.mean(np.sum(errors ** 2, axis=1)))
        return mse

    def _compute_position_mae(self, result: TrackingResult) -> float:
        """Compute MAE of Cartesian position error.

        Args:
            result: Tracking results with site positions.

        Returns:
            Mean absolute position error (Euclidean norm).
        """
        if result.tracking_site_positions is None:
            logger.warning("No position data available, falling back to length MAE")
            return result.mean_length_error

        ref_positions = self._compute_reference_positions(result.times)
        if ref_positions is None:
            logger.warning("Could not compute reference positions, falling back to length MAE")
            return result.mean_length_error

        # MAE of Euclidean position errors
        errors = np.linalg.norm(result.tracking_site_positions - ref_positions, axis=1)
        return float(np.mean(errors))

    def _compute_position_max(self, result: TrackingResult) -> float:
        """Compute max Cartesian position error.

        Args:
            result: Tracking results with site positions.

        Returns:
            Maximum position error (Euclidean norm).
        """
        if result.tracking_site_positions is None:
            logger.warning("No position data available, falling back to length max error")
            return result.max_length_error

        ref_positions = self._compute_reference_positions(result.times)
        if ref_positions is None:
            logger.warning("Could not compute reference positions, falling back to length max error")
            return result.max_length_error

        # Max Euclidean position error
        errors = np.linalg.norm(result.tracking_site_positions - ref_positions, axis=1)
        return float(np.max(errors))

    def _compute_reference_positions(
        self, times: NDArray[np.floating]
    ) -> Optional[NDArray[np.floating]]:
        """Compute reference Cartesian positions via forward kinematics.

        Args:
            times: Time points to compute positions for.

        Returns:
            Array of reference positions (N, 3), or None if unavailable.
        """
        ref = self._context.reference
        if ref.joint_positions is None:
            return None

        # Get site ID
        try:
            site_id = mujoco.mj_name2id(
                self._context.model, mujoco.mjtObj.mjOBJ_SITE, self._context.tracking_site
            )
        except Exception:
            return None

        # Create temporary data for FK
        data = mujoco.MjData(self._context.model)
        positions = np.zeros((len(times), 3))

        for i, t in enumerate(times):
            # Find closest reference frame
            frame_idx = int(np.clip(
                t / ref.duration * (ref.num_frames - 1),
                0,
                ref.num_frames - 1
            ))

            # Set joint positions
            qpos = ref.joint_positions[frame_idx]
            data.qpos[: len(qpos)] = qpos
            mujoco.mj_forward(self._context.model, data)

            # Get site position
            positions[i] = data.site_xpos[site_id].copy()

        return positions

    def _compute_composite_loss(self, result: TrackingResult) -> float:
        """Compute weighted composite loss.

        Args:
            result: Simulation tracking results.

        Returns:
            Weighted sum of metrics.
        """
        weights = self._config.composite_weights
        loss = 0.0

        if "rms_length_error" in weights:
            loss += weights["rms_length_error"] * result.rms_length_error
        if "rmse_length" in weights:
            loss += weights["rmse_length"] * result.rms_length_error
        if "mse_length" in weights:
            loss += weights["mse_length"] * (result.rms_length_error ** 2)
        if "mean_length_error" in weights:
            loss += weights["mean_length_error"] * result.mean_length_error
        if "mae_length" in weights:
            loss += weights["mae_length"] * result.mean_length_error
        if "max_length_error" in weights:
            loss += weights["max_length_error"] * result.max_length_error
        if "control_effort" in weights:
            effort = np.mean(np.abs(result.controls))
            loss += weights["control_effort"] * float(effort)

        return float(loss)


def create_objective_function(
    model_path: str,
    reference: ActuatorLengthReference,
    tracking_site: str,
    parameter_space: Optional[ParameterSpace] = None,
    objective_config: Optional[ObjectiveConfig] = None,
    simulation_duration: Optional[float] = None,
    callback: Optional[Callable[[EvaluationRecord], None]] = None,
) -> PIDObjectiveFunction:
    """Convenience factory for creating objective function.

    Args:
        model_path: Path to MuJoCo XML model.
        reference: Muscle length reference trajectory.
        tracking_site: Site name for tracking.
        parameter_space: Parameter space (defaults to muscle space).
        objective_config: Objective configuration.
        simulation_duration: Duration to simulate.
        callback: Evaluation callback.

    Returns:
        Configured PIDObjectiveFunction.
    """
    context = ObjectiveContext.from_config(
        model_path=model_path,
        reference=reference,
        tracking_site=tracking_site,
        simulation_duration=simulation_duration,
    )

    space = parameter_space or ParameterSpace.for_muscle()

    return PIDObjectiveFunction(
        context=context,
        parameter_space=space,
        objective_config=objective_config,
        callback=callback,
    )
