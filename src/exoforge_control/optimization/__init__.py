# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
PID Parameter Optimization Module.

This module provides tools for optimizing PID controller parameters
for trajectory tracking using both local and global optimization methods.

Supported algorithms:
- Local: Nelder-Mead, Powell, L-BFGS-B (scipy)
- Global: de1220 (pygmo), differential_evolution, dual_annealing (scipy)

Example:
    >>> from exoforge_control.optimization import (
    ...     OptimizationConfig,
    ...     GlobalPIDOptimizer,
    ...     OptimizationMethod,
    ...     ParameterSpace,
    ... )
    >>> config = OptimizationConfig(
    ...     model_path="model.xml",
    ...     reference_path="reference.h5",
    ...     method=OptimizationMethod.DE1220,
    ... )
    >>> optimizer = GlobalPIDOptimizer()
    >>> result = optimizer.optimize(config)
    >>> result.print_summary()
    >>> result.save("optimized_params.json")

Author: Paul-Otto Müller
License: Apache-2.0
"""

from exoforge_control.optimization.config import (
    ObjectiveConfig,
    ObjectiveMetric,
    OptimizationConfig,
    OptimizationMethod,
)
from exoforge_control.optimization.global_optimizer import (
    GlobalPIDOptimizer,
    is_pygmo_available,
    optimize_global,
)
from exoforge_control.optimization.local_optimizer import (
    LocalPIDOptimizer,
    optimize_local,
)
from exoforge_control.optimization.objective import (
    ObjectiveContext,
    PIDObjectiveFunction,
)
from exoforge_control.optimization.parameter_space import (
    ParameterBounds,
    ParameterSpace,
)
from exoforge_control.optimization.result import (
    EvaluationRecord,
    OptimizationResult,
)

__all__ = [
    # Config
    "ObjectiveConfig",
    "ObjectiveMetric",
    "OptimizationConfig",
    "OptimizationMethod",
    # Parameter space
    "ParameterBounds",
    "ParameterSpace",
    # Objective
    "ObjectiveContext",
    "PIDObjectiveFunction",
    # Results
    "EvaluationRecord",
    "OptimizationResult",
    # Local optimizer
    "LocalPIDOptimizer",
    "optimize_local",
    # Global optimizer
    "GlobalPIDOptimizer",
    "is_pygmo_available",
    "optimize_global",
]
