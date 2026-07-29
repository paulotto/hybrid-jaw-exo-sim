# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Optimization Results.

Container classes for optimization results and evaluation history.

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from exoforge_control.pid import PIDConfig
from exoforge_control.tracking import TrackerConfig

logger = logging.getLogger(__name__)


@dataclass
class EvaluationRecord:
    """Record of a single objective function evaluation.

    Attributes:
        iteration: Evaluation number (0-indexed).
        parameters: Parameter values as dict.
        loss: Objective function value.
        metrics: Additional metrics from simulation.
        wall_time: Wall-clock time for this evaluation.
        converged: Whether simulation converged/completed.
    """

    iteration: int
    parameters: dict[str, float]
    loss: float
    metrics: dict[str, float] = field(default_factory=dict)
    wall_time: float = 0.0
    converged: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class OptimizationResult:
    """Results from PID parameter optimization.

    Attributes:
        best_parameters: Optimal parameter values.
        best_loss: Best objective function value achieved.
        best_config: PIDConfig with optimal parameters.
        n_evaluations: Total number of objective evaluations.
        n_iterations: Number of optimizer iterations.
        history: List of all evaluations (if recorded).
        convergence_info: Algorithm-specific convergence information.
        wall_time_total: Total optimization wall-clock time.
        method: Optimization method used.
        success: Whether optimization converged successfully.
        message: Status message from optimizer.

    Example:
        >>> result = optimizer.optimize(config)
        >>> print(f"Best RMS error: {result.best_loss:.4f}")
        >>> tracker_config = result.to_tracker_config()
    """

    best_parameters: dict[str, float]
    best_loss: float
    best_config: PIDConfig
    n_evaluations: int
    n_iterations: int = 0
    history: list[EvaluationRecord] = field(default_factory=list)
    convergence_info: dict[str, Any] = field(default_factory=dict)
    wall_time_total: float = 0.0
    method: str = ""
    success: bool = True
    message: str = ""

    def to_tracker_config(
        self, base_config: Optional[TrackerConfig] = None
    ) -> TrackerConfig:
        """Create TrackerConfig with optimized PID parameters.

        Args:
            base_config: Base configuration to copy non-PID settings from.

        Returns:
            TrackerConfig with optimized PID gains.
        """
        if base_config is not None:
            return TrackerConfig(
                pid_config=self.best_config,
                interpolation_kind=base_config.interpolation_kind,
                loop_trajectory=base_config.loop_trajectory,
                record_history=base_config.record_history,
                history_downsample=base_config.history_downsample,
            )
        return TrackerConfig(pid_config=self.best_config, record_history=True)

    def save(self, filepath: Path | str) -> None:
        """Save results to JSON file.

        Args:
            filepath: Output file path.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Convert to serializable format
        data = {
            "best_parameters": self.best_parameters,
            "best_loss": float(self.best_loss),
            "best_config": {
                "kp": _to_serializable(self.best_config.kp),
                "ki": _to_serializable(self.best_config.ki),
                "kd": _to_serializable(self.best_config.kd),
                "anti_windup_limit": _to_serializable(
                    self.best_config.anti_windup_limit
                ),
                "derivative_filter_tau": self.best_config.derivative_filter_tau,
                "error_deadband": self.best_config.error_deadband,
                "output_limits": self.best_config.output_limits,
                "invert_error": self.best_config.invert_error,
            },
            "n_evaluations": self.n_evaluations,
            "n_iterations": self.n_iterations,
            "wall_time_total": self.wall_time_total,
            "method": self.method,
            "success": self.success,
            "message": self.message,
            "convergence_info": self.convergence_info,
            "history": [rec.to_dict() for rec in self.history],
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved optimization results to {filepath}")

    @classmethod
    def load(cls, filepath: Path | str) -> OptimizationResult:
        """Load results from JSON file.

        Args:
            filepath: Input file path.

        Returns:
            Loaded OptimizationResult.
        """
        filepath = Path(filepath)

        with open(filepath) as f:
            data = json.load(f)

        # Reconstruct PIDConfig
        cfg = data["best_config"]
        best_config = PIDConfig(
            kp=cfg["kp"],
            ki=cfg["ki"],
            kd=cfg["kd"],
            anti_windup_limit=cfg["anti_windup_limit"],
            derivative_filter_tau=cfg["derivative_filter_tau"],
            error_deadband=cfg["error_deadband"],
            output_limits=tuple(cfg["output_limits"]),
            invert_error=cfg["invert_error"],
        )

        # Reconstruct history
        history = [EvaluationRecord(**rec) for rec in data.get("history", [])]

        return cls(
            best_parameters=data["best_parameters"],
            best_loss=data["best_loss"],
            best_config=best_config,
            n_evaluations=data["n_evaluations"],
            n_iterations=data.get("n_iterations", 0),
            history=history,
            convergence_info=data.get("convergence_info", {}),
            wall_time_total=data.get("wall_time_total", 0.0),
            method=data.get("method", ""),
            success=data.get("success", True),
            message=data.get("message", ""),
        )

    def get_loss_history(self) -> NDArray[np.floating]:
        """Get array of loss values from history."""
        return np.array([rec.loss for rec in self.history])

    def get_best_loss_history(self) -> NDArray[np.floating]:
        """Get cumulative best loss over iterations."""
        losses = self.get_loss_history()
        return np.minimum.accumulate(losses)

    def print_summary(self) -> None:
        """Print optimization summary to console."""
        print("\n" + "=" * 60)
        print("PID Parameter Optimization Results")
        print("=" * 60)
        print(f"\nMethod: {self.method}")
        print(f"Status: {'Converged' if self.success else 'Did not converge'}")
        if self.message:
            print(f"Message: {self.message}")

        print("\nBest Parameters:")
        for name, value in self.best_parameters.items():
            print(f"  {name}: {value:.4f}")

        print(f"\nBest Loss: {self.best_loss:.6f}")
        print(f"Evaluations: {self.n_evaluations}")
        print(f"Wall Time: {self.wall_time_total:.1f}s")

        if self.history:
            losses = self.get_loss_history()
            print(f"\nLoss Statistics:")
            print(f"  Initial: {losses[0]:.6f}")
            print(f"  Final:   {losses[-1]:.6f}")
            print(f"  Min:     {np.min(losses):.6f}")
            print(f"  Improvement: {(1 - np.min(losses)/losses[0]) * 100:.1f}%")

        print("=" * 60)


def _to_serializable(value: float | NDArray) -> float | list:
    """Convert numpy arrays to JSON-serializable format."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    return float(value)
