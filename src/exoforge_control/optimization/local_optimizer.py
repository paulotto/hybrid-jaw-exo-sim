# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Local Optimizer for PID Parameters.

Uses scipy.optimize.minimize for gradient-free local optimization of PID gains.

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from scipy.optimize import minimize

from exoforge_control.optimization.config import OptimizationConfig, OptimizationMethod
from exoforge_control.optimization.objective import (
    ObjectiveContext,
    PIDObjectiveFunction,
)
from exoforge_control.optimization.parameter_space import ParameterSpace
from exoforge_control.optimization.result import EvaluationRecord, OptimizationResult
from exoforge_control.tracking import MuscleLengthReference

logger = logging.getLogger(__name__)


class LocalPIDOptimizer:
    """Local optimizer for PID parameters using scipy.

    Supports multiple gradient-free methods:
    - Nelder-Mead: Simplex algorithm, robust for noisy objectives
    - Powell: Direction set method
    - L-BFGS-B: Bounded quasi-Newton with finite differences

    Example:
        >>> optimizer = LocalPIDOptimizer()
        >>> result = optimizer.optimize(config)
        >>> print(f"Best loss: {result.best_loss}")
    """

    SUPPORTED_METHODS = {
        OptimizationMethod.NELDER_MEAD: "Nelder-Mead",
        OptimizationMethod.POWELL: "Powell",
        OptimizationMethod.L_BFGS_B: "L-BFGS-B",
    }

    def __init__(
        self,
        method: OptimizationMethod = OptimizationMethod.NELDER_MEAD,
        parameter_space: Optional[ParameterSpace] = None,
    ):
        """Initialize local optimizer.

        Args:
            method: Optimization method to use.
            parameter_space: Parameter space (defaults to muscle space).
        """
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported method {method}. "
                f"Supported: {list(self.SUPPORTED_METHODS.keys())}"
            )
        self._method = method
        self._space = parameter_space or ParameterSpace.for_muscle()

    def optimize(
        self,
        config: OptimizationConfig,
        reference: Optional[MuscleLengthReference] = None,
    ) -> OptimizationResult:
        """Run local optimization.

        Args:
            config: Optimization configuration.
            reference: Pre-loaded reference (loaded from config if None).

        Returns:
            Optimization results.
        """
        start_time = time.perf_counter()

        # Load reference if not provided
        if reference is None:
            if config.reference_path is not None:
                reference = MuscleLengthReference.load(config.reference_path)
            else:
                raise ValueError(
                    "Either reference or config.reference_path must be provided"
                )

        # Create objective context
        context = ObjectiveContext(
            model=self._load_model(str(config.model_path)),
            reference=reference,
            tracking_site=config.tracking_site,
            simulation_duration=config.simulation_duration,
            tracker_config_base=config.tracker_config_base,
        )

        # Track evaluations
        history: list[EvaluationRecord] = []

        def record_callback(record: EvaluationRecord) -> None:
            history.append(record)
            if config.verbose and len(history) % 10 == 0:
                logger.info(
                    f"Eval {len(history)}: loss={record.loss:.6f}, "
                    f"params={record.parameters}"
                )

        # Create objective function
        objective = PIDObjectiveFunction(
            context=context,
            parameter_space=self._space,
            objective_config=config.objective,
            callback=record_callback,
        )

        # Get initial point
        x0 = self._space.get_initial_point(config.initial_config)

        # Run optimization
        scipy_method = self.SUPPORTED_METHODS[self._method]
        logger.info(f"Starting local optimization with {scipy_method}")

        options = {
            "maxiter": config.max_evaluations,
            "disp": config.verbose,
        }

        if self._method == OptimizationMethod.NELDER_MEAD:
            options["xatol"] = config.tolerance
            options["fatol"] = config.tolerance
        elif self._method == OptimizationMethod.L_BFGS_B:
            options["ftol"] = config.tolerance
            options["gtol"] = config.tolerance

        # Get bounds for L-BFGS-B
        bounds = (
            self._space.get_bounds_list()
            if self._method == OptimizationMethod.L_BFGS_B
            else None
        )

        result = minimize(
            objective,
            x0,
            method=scipy_method,
            bounds=bounds,
            options=options,
        )

        wall_time = time.perf_counter() - start_time

        # Extract best parameters
        best_params = self._space.from_internal(result.x)
        best_config = self._space.to_pid_config(best_params)

        logger.info(
            f"Local optimization complete: {objective.n_evaluations} evals, "
            f"loss={result.fun:.6f}"
        )

        return OptimizationResult(
            best_parameters=best_params,
            best_loss=float(result.fun),
            best_config=best_config,
            n_evaluations=objective.n_evaluations,
            n_iterations=result.nit if hasattr(result, "nit") else 0,
            history=history,
            convergence_info={
                "success": result.success,
                "message": result.message if hasattr(result, "message") else "",
                "nfev": result.nfev if hasattr(result, "nfev") else 0,
            },
            wall_time_total=wall_time,
            method=scipy_method,
            success=result.success,
            message=str(result.message) if hasattr(result, "message") else "",
        )

    def _load_model(self, model_path: str):
        """Load MuJoCo model."""
        import mujoco

        return mujoco.MjModel.from_xml_path(model_path)


def optimize_local(
    config: OptimizationConfig,
    reference: Optional[MuscleLengthReference] = None,
    parameter_space: Optional[ParameterSpace] = None,
) -> OptimizationResult:
    """Convenience function for local optimization.

    Args:
        config: Optimization configuration.
        reference: Pre-loaded reference.
        parameter_space: Parameter space.

    Returns:
        Optimization results.
    """
    optimizer = LocalPIDOptimizer(
        method=config.method,  # type: ignore[arg-type]
        parameter_space=parameter_space or ParameterSpace.for_muscle(),
    )
    return optimizer.optimize(config, reference)
