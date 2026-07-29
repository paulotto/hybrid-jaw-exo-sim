# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Optimization Configuration.

Defines configuration dataclasses for PID controller parameter optimization.

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from exoforge_control.pid import PIDConfig
from exoforge_control.tracking import TrackerConfig


class OptimizationMethod(str, Enum):
    """Available optimization methods."""

    # Local methods (scipy)
    NELDER_MEAD = "nelder-mead"
    POWELL = "powell"
    L_BFGS_B = "l-bfgs-b"

    # Global methods (pygmo/scipy)
    DE1220 = "de1220"  # Self-adaptive differential evolution (pygmo)
    DIFFERENTIAL_EVOLUTION = "differential_evolution"  # scipy fallback
    DUAL_ANNEALING = "dual_annealing"  # scipy


class ObjectiveMetric(str, Enum):
    """Metrics for objective function.

    Length-based metrics (actuator lengths):
        MSE_LENGTH: Mean squared error of actuator lengths
        RMSE_LENGTH: Root mean squared error of actuator lengths
        MAE_LENGTH: Mean absolute error of actuator lengths
        MAX_LENGTH_ERROR: Maximum actuator length error

    Position-based metrics (Cartesian site position):
        MSE_POSITION: Mean squared error of site position
        RMSE_POSITION: Root mean squared error of site position
        MAE_POSITION: Mean absolute error of site position
        MAX_POSITION_ERROR: Maximum site position error

    Combined:
        COMPOSITE: Weighted combination of multiple metrics
    """

    # Length-based metrics (actuator lengths)
    MSE_LENGTH = "mse_length"
    RMSE_LENGTH = "rmse_length"
    MAE_LENGTH = "mae_length"
    MAX_LENGTH_ERROR = "max_length_error"

    # Position-based metrics (Cartesian site position)
    MSE_POSITION = "mse_position"
    RMSE_POSITION = "rmse_position"
    MAE_POSITION = "mae_position"
    MAX_POSITION_ERROR = "max_position_error"

    # Combined
    COMPOSITE = "composite"

    # Legacy aliases (for backwards compatibility)
    RMS_LENGTH_ERROR = "rmse_length"  # Alias for RMSE_LENGTH
    MEAN_LENGTH_ERROR = "mae_length"  # Alias for MAE_LENGTH
    RMS_POSITION_ERROR = "rmse_position"  # Alias for RMSE_POSITION


@dataclass
class ObjectiveConfig:
    """Configuration for the optimization objective function.

    Attributes:
        primary_metric: Main metric to optimize.
        control_effort_weight: Weight for control effort penalty (0 = disabled).
        smoothness_weight: Weight for control smoothness penalty (0 = disabled).
        composite_weights: Weights for composite objective {metric: weight}.
        early_termination_threshold: Stop simulation early if error exceeds this.
    """

    primary_metric: ObjectiveMetric = ObjectiveMetric.RMS_LENGTH_ERROR
    control_effort_weight: float = 0.0
    smoothness_weight: float = 0.0
    composite_weights: dict[str, float] = field(default_factory=dict)
    early_termination_threshold: Optional[float] = None

    def __post_init__(self) -> None:
        """Set default composite weights if using composite metric."""
        if (
            self.primary_metric == ObjectiveMetric.COMPOSITE
            and not self.composite_weights
        ):
            self.composite_weights = {
                "rmse_length": 0.6,
                "max_length_error": 0.3,
                "control_effort": 0.1,
            }


@dataclass
class OptimizationConfig:
    """Configuration for PID parameter optimization.

    Composes configuration for the complete optimization workflow:
    - Model and trajectory setup
    - Parameter search space
    - Objective function
    - Optimizer settings

    Attributes:
        model_path: Path to MuJoCo XML model file.
        tracking_site: MuJoCo site name for trajectory tracking.
        reference_path: Path to pre-generated muscle length reference H5 file.
            If None, trajectory_path must be provided for reference generation.
        trajectory_path: Path to Cartesian trajectory H5 file.
            Only needed if reference_path is None.
        objective: Objective function configuration.
        method: Optimization method to use.
        max_evaluations: Maximum number of objective function evaluations.
        tolerance: Convergence tolerance for local optimizers.
        n_workers: Number of parallel workers (1 = sequential).
        timeout_seconds: Maximum wall-clock time for optimization.
        initial_config: Initial PID configuration (for local optimization).
        population_size: Population size for evolutionary algorithms.
        seed: Random seed for reproducibility.
        simulation_duration: Duration to simulate in seconds (None = full reference).
        tracker_config_base: Base TrackerConfig (PID config will be overwritten).
        verbose: Enable verbose logging.

    Example:
        >>> config = OptimizationConfig(
        ...     model_path=Path("jaw_model.xml"),
        ...     tracking_site="incisal_point",
        ...     reference_path=Path("muscle_refs.h5"),
        ...     method=OptimizationMethod.DE1220,
        ...     max_evaluations=200,
        ...     n_workers=4,
        ... )
    """

    # Required
    model_path: Path
    tracking_site: str

    # Reference/trajectory (one required)
    reference_path: Optional[Path] = None
    trajectory_path: Optional[Path] = None

    # Objective
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)

    # Optimizer settings
    method: OptimizationMethod = OptimizationMethod.DE1220
    max_evaluations: int = 200
    tolerance: float = 1e-6
    n_workers: int = 1
    timeout_seconds: Optional[float] = None

    # Initial/algorithm settings
    initial_config: Optional[PIDConfig] = None
    population_size: int = 20
    seed: Optional[int] = None

    # Simulation settings
    simulation_duration: Optional[float] = None
    tracker_config_base: Optional[TrackerConfig] = None

    # Output
    verbose: bool = False
    output_path: Optional[Path] = None

    def __post_init__(self) -> None:
        """Validate configuration."""
        if self.reference_path is None and self.trajectory_path is None:
            raise ValueError(
                "Either reference_path or trajectory_path must be provided"
            )

    @property
    def is_global_method(self) -> bool:
        """Whether the method is a global optimizer."""
        return self.method in {
            OptimizationMethod.DE1220,
            OptimizationMethod.DIFFERENTIAL_EVOLUTION,
            OptimizationMethod.DUAL_ANNEALING,
        }
