#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
PID Parameter Optimization Script.

Optimizes PID controller parameters for muscle length trajectory tracking
using global or local optimization algorithms.

Supported algorithms:
- Global: de1220 (pygmo), differential_evolution, dual_annealing (scipy)
- Local: nelder-mead, powell, l-bfgs-b (scipy)

Usage:
    # Global optimization with de1220 (default)
    python optimize_pid.py \\
        --model jaw_model_rigid.xml \\
        --reference muscle_reference.h5 \\
        --site incisal_point \\
        --output optimized_pid.json

    # Faster local optimization from good initial guess
    python optimize_pid.py \\
        --model jaw_model_rigid.xml \\
        --reference muscle_reference.h5 \\
        --site incisal_point \\
        --method nelder-mead \\
        --kp 50 --ki 5 --kd 10

    # Full global search with visualization
    python optimize_pid.py \\
        --model jaw_model_rigid.xml \\
        --reference muscle_reference.h5 \\
        --site incisal_point \\
        --method de1220 \\
        --population 50 \\
        --max-evals 2000 \\
        --verbose

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from exoforge_control.optimization import (
    GlobalPIDOptimizer,
    LocalPIDOptimizer,
    ObjectiveConfig,
    ObjectiveMetric,
    OptimizationConfig,
    OptimizationMethod,
    OptimizationResult,
    ParameterSpace,
    is_pygmo_available,
)
from exoforge_control.pid import PIDConfig
from exoforge_control.tracking import ActuatorLengthReference, TrackerConfig

logger = logging.getLogger(__name__)

# Method mapping
METHOD_MAP = {
    "de1220": OptimizationMethod.DE1220,
    "differential-evolution": OptimizationMethod.DIFFERENTIAL_EVOLUTION,
    "dual-annealing": OptimizationMethod.DUAL_ANNEALING,
    "nelder-mead": OptimizationMethod.NELDER_MEAD,
    "powell": OptimizationMethod.POWELL,
    "l-bfgs-b": OptimizationMethod.L_BFGS_B,
}

GLOBAL_METHODS = {"de1220", "differential-evolution", "dual-annealing"}
LOCAL_METHODS = {"nelder-mead", "powell", "l-bfgs-b"}


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Optimize PID parameters for muscle length trajectory tracking.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to MuJoCo XML model file.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Path to muscle length reference H5 file.",
    )
    parser.add_argument(
        "--site",
        type=str,
        required=True,
        help="MuJoCo site name to track (e.g., 'incisal_point').",
    )

    # Output
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Path to save optimization results JSON file.",
    )

    # Optimization method
    parser.add_argument(
        "--method",
        type=str,
        choices=list(METHOD_MAP.keys()),
        default="de1220",
        help="Optimization method to use.",
    )

    # Optimization parameters
    parser.add_argument(
        "--population",
        type=int,
        default=20,
        help="Population size for evolutionary algorithms.",
    )
    parser.add_argument(
        "--max-evals",
        type=int,
        default=1000,
        help="Maximum number of function evaluations.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-6,
        help="Convergence tolerance.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers. For de1220: uses pygmo archipelago with N islands. "
             "For differential-evolution: uses scipy's parallel workers.",
    )

    # Initial PID parameters (optional starting point)
    parser.add_argument(
        "--kp",
        type=float,
        default=None,
        help="Initial proportional gain.",
    )
    parser.add_argument(
        "--ki",
        type=float,
        default=None,
        help="Initial integral gain.",
    )
    parser.add_argument(
        "--kd",
        type=float,
        default=None,
        help="Initial derivative gain.",
    )

    # Simulation parameters
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Simulation duration in seconds (default: reference duration).",
    )

    # Objective configuration
    parser.add_argument(
        "--metric",
        type=str,
        choices=[
            # Length-based
            "mse-length", "rmse-length", "mae-length", "max-length",
            # Position-based (Cartesian)
            "mse-position", "rmse-position", "mae-position", "max-position",
            # Combined
            "composite",
        ],
        default="mse-length",
        help="Primary error metric for optimization. "
             "Length metrics use actuator lengths, position metrics use Cartesian site position.",
    )
    parser.add_argument(
        "--control-weight",
        type=float,
        default=0.0,
        help="Weight for control effort penalty.",
    )
    parser.add_argument(
        "--smoothness-weight",
        type=float,
        default=0.0,
        help="Weight for control smoothness penalty.",
    )

    # Parameter space
    parser.add_argument(
        "--space",
        type=str,
        choices=["muscle", "joint", "minimal"],
        default="muscle",
        help="Parameter space preset.",
    )

    # Logging
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose output.",
    )

    return parser.parse_args()


def create_config(args: argparse.Namespace) -> OptimizationConfig:
    """Create optimization configuration from arguments."""
    # Map metric string to enum
    metric_map = {
        # Length-based metrics (actuator lengths)
        "mse-length": ObjectiveMetric.MSE_LENGTH,
        "rmse-length": ObjectiveMetric.RMSE_LENGTH,
        "mae-length": ObjectiveMetric.MAE_LENGTH,
        "max-length": ObjectiveMetric.MAX_LENGTH_ERROR,
        # Position-based metrics (Cartesian site position)
        "mse-position": ObjectiveMetric.MSE_POSITION,
        "rmse-position": ObjectiveMetric.RMSE_POSITION,
        "mae-position": ObjectiveMetric.MAE_POSITION,
        "max-position": ObjectiveMetric.MAX_POSITION_ERROR,
        # Combined
        "composite": ObjectiveMetric.COMPOSITE,
    }

    objective_config = ObjectiveConfig(
        primary_metric=metric_map[args.metric],
        control_effort_weight=args.control_weight,
        smoothness_weight=args.smoothness_weight,
    )

    # Create initial config if gains specified
    initial_config: Optional[PIDConfig] = None
    if any(g is not None for g in [args.kp, args.ki, args.kd]):
        initial_config = PIDConfig(
            kp=args.kp or 30.0,
            ki=args.ki or 3.0,
            kd=args.kd or 6.0,
        )

    # Create base tracker config
    tracker_base = TrackerConfig(
        pid_config=initial_config or PIDConfig(),
        record_history=False,  # Disable during optimization for speed
    )

    return OptimizationConfig(
        model_path=args.model,
        reference_path=args.reference,
        tracking_site=args.site,
        method=METHOD_MAP[args.method],
        population_size=args.population,
        max_evaluations=args.max_evals,
        tolerance=args.tolerance,
        seed=args.seed,
        n_workers=args.workers,
        simulation_duration=args.duration,
        initial_config=initial_config,
        tracker_config_base=tracker_base,
        objective=objective_config,
        verbose=args.verbose,
    )


def get_parameter_space(space_name: str) -> ParameterSpace:
    """Get parameter space by name."""
    if space_name == "muscle":
        return ParameterSpace.for_muscle()
    elif space_name == "joint":
        return ParameterSpace.for_joint()
    elif space_name == "minimal":
        return ParameterSpace.minimal()
    else:
        raise ValueError(f"Unknown space: {space_name}")


def run_optimization(
    config: OptimizationConfig,
    parameter_space: ParameterSpace,
    method_name: str,
) -> OptimizationResult:
    """Run optimization with appropriate optimizer."""
    # Load reference for validation
    if config.reference_path is None:
        raise ValueError("reference_path must be provided in config")

    reference = ActuatorLengthReference.load(config.reference_path)
    logger.info(
        f"Loaded reference: {reference.num_frames} frames, "
        f"{reference.num_actuators} actuators, {reference.duration:.2f}s"
    )

    if method_name in GLOBAL_METHODS:
        # Check pygmo availability for de1220
        if method_name == "de1220" and not is_pygmo_available():
            logger.warning(
                "pygmo not available, falling back to scipy differential_evolution"
            )
            config.method = OptimizationMethod.DIFFERENTIAL_EVOLUTION

        optimizer = GlobalPIDOptimizer(
            method=config.method,
            parameter_space=parameter_space,
        )
    else:
        optimizer = LocalPIDOptimizer(
            method=config.method,
            parameter_space=parameter_space,
        )

    logger.info(f"Starting optimization with {config.method.name}...")
    return optimizer.optimize(config, reference)


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Validate paths
    if not args.model.exists():
        logger.error(f"Model file not found: {args.model}")
        return 1

    if not args.reference.exists():
        logger.error(f"Reference file not found: {args.reference}")
        return 1

    # Create configuration
    config = create_config(args)
    parameter_space = get_parameter_space(args.space)

    logger.info("=" * 60)
    logger.info("PID Parameter Optimization")
    logger.info("=" * 60)
    logger.info(f"Model:      {args.model}")
    logger.info(f"Reference:  {args.reference}")
    logger.info(f"Site:       {args.site}")
    logger.info(f"Method:     {args.method}")
    logger.info(f"Metric:     {args.metric}")
    logger.info(f"Space:      {args.space}")
    logger.info(f"Max evals:  {args.max_evals}")
    if args.method in GLOBAL_METHODS:
        logger.info(f"Population: {args.population}")
        if args.workers > 1:
            logger.info(f"Workers:    {args.workers} (parallel islands)")
    logger.info("=" * 60)

    # Run optimization
    try:
        result = run_optimization(config, parameter_space, args.method)
    except Exception as e:
        logger.error(f"Optimization failed: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        return 1

    # Print results
    result.print_summary()

    # Save results
    if args.output:
        result.save(args.output)
        logger.info(f"Results saved to: {args.output}")

    # Print suggested usage
    print("\nTo use optimized parameters:")
    print("```python")
    print("from exoforge_control.pid import PIDConfig")
    print("pid_config = PIDConfig(")
    print(f"    kp={result.best_config.kp:.6f},")
    print(f"    ki={result.best_config.ki:.6f},")
    print(f"    kd={result.best_config.kd:.6f},")
    print(")")
    print("```")

    return 0


if __name__ == "__main__":
    sys.exit(main())
