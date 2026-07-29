# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Global Optimizer for PID Parameters.

Uses pygmo's de1220 (self-adaptive differential evolution) for global
optimization, with scipy fallbacks when pygmo is not available.

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from exoforge_control.optimization.config import OptimizationConfig, OptimizationMethod
from exoforge_control.optimization.objective import (
    ObjectiveContext,
    PIDObjectiveFunction,
)
from exoforge_control.optimization.parameter_space import ParameterSpace
from exoforge_control.optimization.result import EvaluationRecord, OptimizationResult
from exoforge_control.tracking import MuscleLengthReference

logger = logging.getLogger(__name__)

# Try to import pygmo
try:
    import pygmo as pg

    PYGMO_AVAILABLE = True
except ImportError:
    PYGMO_AVAILABLE = False
    logger.debug("pygmo not available, will use scipy fallbacks")


class GlobalPIDOptimizer:
    """Global optimizer for PID parameters.

    Primary backend: pygmo's de1220 (self-adaptive differential evolution)
    Fallback: scipy's differential_evolution or dual_annealing

    Features:
    - Self-adaptive mutation strategies (de1220)
    - Parallel fitness evaluation
    - Archipelago for island-based parallelism
    - scipy fallback for environments without pygmo

    Example:
        >>> optimizer = GlobalPIDOptimizer(method=OptimizationMethod.DE1220)
        >>> result = optimizer.optimize(config)
        >>> print(f"Best loss: {result.best_loss}")
    """

    SUPPORTED_METHODS = {
        OptimizationMethod.DE1220,
        OptimizationMethod.DIFFERENTIAL_EVOLUTION,
        OptimizationMethod.DUAL_ANNEALING,
    }

    def __init__(
        self,
        method: OptimizationMethod = OptimizationMethod.DE1220,
        parameter_space: Optional[ParameterSpace] = None,
    ):
        """Initialize global optimizer.

        Args:
            method: Optimization method to use.
            parameter_space: Parameter space (defaults to muscle space).
        """
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported method {method}. Supported: {list(self.SUPPORTED_METHODS)}"
            )

        if method == OptimizationMethod.DE1220 and not PYGMO_AVAILABLE:
            logger.warning(
                "pygmo not available for de1220, falling back to "
                "scipy.differential_evolution"
            )
            method = OptimizationMethod.DIFFERENTIAL_EVOLUTION

        self._method = method
        self._space = parameter_space or ParameterSpace.for_muscle()

    def optimize(
        self,
        config: OptimizationConfig,
        reference: Optional[MuscleLengthReference] = None,
    ) -> OptimizationResult:
        """Run global optimization.

        Args:
            config: Optimization configuration.
            reference: Pre-loaded reference (loaded from config if None).

        Returns:
            Optimization results.
        """
        # Load reference if not provided
        if reference is None:
            if config.reference_path is not None:
                reference = MuscleLengthReference.load(config.reference_path)
            else:
                raise ValueError(
                    "Either reference or config.reference_path must be provided"
                )

        if self._method == OptimizationMethod.DE1220:
            return self._optimize_pygmo(config, reference)
        elif self._method == OptimizationMethod.DIFFERENTIAL_EVOLUTION:
            return self._optimize_scipy_de(config, reference)
        elif self._method == OptimizationMethod.DUAL_ANNEALING:
            return self._optimize_scipy_annealing(config, reference)
        else:
            raise ValueError(f"Unknown method: {self._method}")

    def _optimize_pygmo(
        self,
        config: OptimizationConfig,
        reference: MuscleLengthReference,
    ) -> OptimizationResult:
        """Optimize using pygmo's de1220 with archipelago parallelization.

        de1220 is a self-adaptive differential evolution algorithm that
        adapts mutation strategy and parameters during optimization.
        
        When n_workers > 1, uses pygmo's archipelago for parallel island model:
        - Multiple islands evolve independently in parallel
        - Each island has its own population
        - Best solution is selected from all islands after evolution
        """
        import mujoco

        start_time = time.perf_counter()

        # Create problem for pygmo
        model = mujoco.MjModel.from_xml_path(str(config.model_path))
        context = ObjectiveContext(
            model=model,
            reference=reference,
            tracking_site=config.tracking_site,
            simulation_duration=config.simulation_duration,
            tracker_config_base=config.tracker_config_base,
        )

        # Track history
        history: list[EvaluationRecord] = []

        def record_callback(record: EvaluationRecord) -> None:
            history.append(record)
            if config.verbose and len(history) % config.population_size == 0:
                gen = len(history) // config.population_size
                best_so_far = min(r.loss for r in history)
                logger.info(f"Generation {gen}: best_loss={best_so_far:.6f}")

        # Create objective
        objective = PIDObjectiveFunction(
            context=context,
            parameter_space=self._space,
            objective_config=config.objective,
            callback=record_callback,
        )

        # Define pygmo problem
        class PIDProblem:
            """Pygmo-compatible problem wrapper."""

            _lb: list[float]
            _ub: list[float]

            def __init__(self, obj_fn: PIDObjectiveFunction, space: ParameterSpace):
                self._obj = obj_fn
                self._space = space
                lower, upper = space.get_bounds()
                self._lb = [float(v) for v in lower]
                self._ub = [float(v) for v in upper]

            def fitness(self, x: list[float]) -> list[float]:
                return [self._obj(np.array(x))]

            def get_bounds(self) -> tuple[list[float], list[float]]:
                return (self._lb, self._ub)

        problem = pg.problem(PIDProblem(objective, self._space))

        # Configure de1220 algorithm
        # de1220 variants: 1-18 are standard DE variants, auto-adaptive
        # allowed_variants: which mutation strategies to use
        n_workers = max(1, config.n_workers)
        
        # Distribute generations across workers when using archipelago
        if n_workers > 1:
            # With archipelago, each island evolves independently
            # Total evaluations ≈ n_workers * pop_size * gen_per_island
            gen_per_island = max(1, config.max_evaluations // (config.population_size * n_workers))
        else:
            gen_per_island = max(1, config.max_evaluations // config.population_size)

        algo = pg.algorithm(
            pg.de1220(
                gen=gen_per_island,
                allowed_variants=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # Use best variants
                variant_adptv=1,  # Adaptive variant selection
                ftol=config.tolerance,
                xtol=config.tolerance,
                seed=config.seed if config.seed is not None else 0,
            )
        )

        if config.verbose:
            # Set higher verbosity for more detailed output
            # Verbosity > 0 prints: Gen, Fevals, Best, F, CR, Variant, dx, df
            algo.set_verbosity(10)  # Print every 10 generations

        logger.info(
            f"Starting pygmo de1220: pop_size={config.population_size}, "
            f"gen_per_island={gen_per_island}, n_workers={n_workers}"
        )
        
        if n_workers > 1:
            # Use archipelago for parallel optimization
            if config.verbose:
                print("\n" + "=" * 80)
                print("pygmo de1220 optimization (PARALLEL - archipelago)")
                print(
                    f"Islands: {n_workers}, Population/island: {config.population_size}, "
                    f"Generations/island: {gen_per_island}"
                )
                print("=" * 80)
                print("Creating archipelago with multiprocessing islands...")

            # Create archipelago - uses mp_island by default for Python UDPs
            archi = pg.archipelago(
                n=n_workers,
                algo=algo,
                prob=problem,
                pop_size=config.population_size,
                seed=config.seed or 0,
            )

            if config.verbose:
                print(f"Archipelago created with {n_workers} islands")
                print("Starting parallel evolution...")

            # Evolve all islands in parallel
            archi.evolve()
            
            # Wait for all islands to complete
            archi.wait_check()

            wall_time = time.perf_counter() - start_time

            # Get best solution from all islands
            champions_f = archi.get_champions_f()
            champions_x = archi.get_champions_x()
            
            best_idx = int(np.argmin([f[0] for f in champions_f]))
            best_x = np.array(champions_x[best_idx])
            best_f = float(champions_f[best_idx][0])
            
            if config.verbose:
                print("\n" + "=" * 80)
                print("Archipelago evolution complete")
                print(f"Best island: {best_idx}, Best fitness: {best_f:.6e}")
                print("Island champions:")
                for i, f in enumerate(champions_f):
                    marker = " <-- BEST" if i == best_idx else ""
                    print(f"  Island {i}: fitness = {f[0]:.6e}{marker}")
                print("=" * 80 + "\n")

            # Estimate total evaluations
            n_evaluations = n_workers * config.population_size * (gen_per_island + 1)
            n_generations = gen_per_island
            
        else:
            # Single-threaded: use standard population evolution
            if config.verbose:
                print("\n" + "=" * 80)
                print("pygmo de1220 optimization (SEQUENTIAL)")
                print(
                    f"Population size: {config.population_size}, "
                    f"Max generations: {gen_per_island}"
                )
                print("=" * 80)
                print("Creating initial population (evaluating fitness)...")

            # Create population
            pop = pg.population(
                problem, size=config.population_size, seed=config.seed or 0
            )

            if config.verbose:
                print(f"Initial population created. Best fitness: {pop.champion_f[0]:.6e}")
                print("\nEvolution progress (printed every 10 generations):")
                print("Gen | Fevals | Best | F | CR | Variant | dx | df")
                print("-" * 80)

            # Evolve
            pop = algo.evolve(pop)

            wall_time = time.perf_counter() - start_time

            # Extract results
            best_x = np.array(pop.champion_x)
            best_f = float(pop.champion_f[0])

            # Get algorithm log
            log = algo.extract(pg.de1220).get_log()
            n_generations = len(log) if log else 0
            n_evaluations = objective.n_evaluations

            # Print detailed log if verbose
            if config.verbose and log:
                print("\n" + "=" * 80)
                print("pygmo de1220 optimization log (final entries)")
                print("=" * 80)
                # Print last few entries
                for entry in log[-min(10, len(log)):]:
                    gen, fevals, best, dx, df, variant, F, CR = entry
                    print(
                        f"Gen {gen:4d} | Fevals {fevals:6d} | Best {best:.6e} | "
                        f"dx {dx:.2e} | df {df:.2e} | Var {variant:2d} | "
                        f"F {F:.3f} | CR {CR:.3f}"
                    )
                print("=" * 80 + "\n")

        best_params = self._space.from_internal(best_x)
        best_config = self._space.to_pid_config(best_params)

        logger.info(
            f"pygmo de1220 complete: ~{n_evaluations} evals, "
            f"{n_generations} generations, loss={best_f:.6f}"
        )

        return OptimizationResult(
            best_parameters=best_params,
            best_loss=best_f,
            best_config=best_config,
            n_evaluations=n_evaluations,
            n_iterations=n_generations,
            history=history,
            convergence_info={
                "algorithm": "de1220",
                "population_size": config.population_size,
                "generations": n_generations,
                "n_workers": n_workers,
                "parallel": n_workers > 1,
            },
            wall_time_total=wall_time,
            method="pygmo.de1220" + (f"_archipelago_{n_workers}" if n_workers > 1 else ""),
            success=True,
            message="Optimization complete",
        )

    def _optimize_scipy_de(
        self,
        config: OptimizationConfig,
        reference: MuscleLengthReference,
    ) -> OptimizationResult:
        """Optimize using scipy's differential_evolution."""
        import mujoco
        from scipy.optimize import differential_evolution

        start_time = time.perf_counter()

        # Create objective
        model = mujoco.MjModel.from_xml_path(str(config.model_path))
        context = ObjectiveContext(
            model=model,
            reference=reference,
            tracking_site=config.tracking_site,
            simulation_duration=config.simulation_duration,
            tracker_config_base=config.tracker_config_base,
        )

        history: list[EvaluationRecord] = []

        def record_callback(record: EvaluationRecord) -> None:
            history.append(record)
            if config.verbose and len(history) % config.population_size == 0:
                gen = len(history) // config.population_size
                best_so_far = min(r.loss for r in history)
                logger.info(f"Generation {gen}: best_loss={best_so_far:.6f}")

        objective = PIDObjectiveFunction(
            context=context,
            parameter_space=self._space,
            objective_config=config.objective,
            callback=record_callback,
        )

        bounds = self._space.get_bounds_list()

        logger.info(
            f"Starting scipy differential_evolution: pop_size={config.population_size}"
        )

        # Use workers for parallelism
        workers = config.n_workers if config.n_workers > 1 else 1

        # Create random state if seed provided
        rng = np.random.default_rng(config.seed) if config.seed is not None else None

        result = differential_evolution(
            objective,
            bounds,
            maxiter=config.max_evaluations // config.population_size,
            popsize=config.population_size,
            tol=config.tolerance,
            seed=rng,  # type: ignore[arg-type]
            workers=workers,
            updating="deferred" if workers > 1 else "immediate",
            disp=config.verbose,
        )

        wall_time = time.perf_counter() - start_time

        best_params = self._space.from_internal(result.x)
        best_config = self._space.to_pid_config(best_params)

        logger.info(
            f"scipy DE complete: {objective.n_evaluations} evals, loss={result.fun:.6f}"
        )

        return OptimizationResult(
            best_parameters=best_params,
            best_loss=float(result.fun),
            best_config=best_config,
            n_evaluations=objective.n_evaluations,
            n_iterations=result.nit,
            history=history,
            convergence_info={
                "success": result.success,
                "message": result.message,
                "nfev": result.nfev,
            },
            wall_time_total=wall_time,
            method="scipy.differential_evolution",
            success=result.success,
            message=result.message,
        )

    def _optimize_scipy_annealing(
        self,
        config: OptimizationConfig,
        reference: MuscleLengthReference,
    ) -> OptimizationResult:
        """Optimize using scipy's dual_annealing."""
        import mujoco
        from scipy.optimize import dual_annealing

        start_time = time.perf_counter()

        model = mujoco.MjModel.from_xml_path(str(config.model_path))
        context = ObjectiveContext(
            model=model,
            reference=reference,
            tracking_site=config.tracking_site,
            simulation_duration=config.simulation_duration,
            tracker_config_base=config.tracker_config_base,
        )

        history: list[EvaluationRecord] = []

        def record_callback(record: EvaluationRecord) -> None:
            history.append(record)
            if config.verbose and len(history) % 20 == 0:
                best_so_far = min(r.loss for r in history)
                logger.info(f"Eval {len(history)}: best_loss={best_so_far:.6f}")

        objective = PIDObjectiveFunction(
            context=context,
            parameter_space=self._space,
            objective_config=config.objective,
            callback=record_callback,
        )

        bounds = self._space.get_bounds_list()

        logger.info("Starting scipy dual_annealing")

        # Create random state if seed provided
        rng = np.random.default_rng(config.seed) if config.seed is not None else None

        result = dual_annealing(
            objective,
            bounds,
            maxiter=config.max_evaluations,
            seed=rng,  # type: ignore[arg-type]
            x0=self._space.get_initial_point(config.initial_config),
        )

        wall_time = time.perf_counter() - start_time

        best_params = self._space.from_internal(result.x)
        best_config = self._space.to_pid_config(best_params)

        logger.info(
            f"scipy dual_annealing complete: {objective.n_evaluations} evals, "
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
                "message": result.message,
                "nfev": result.nfev,
            },
            wall_time_total=wall_time,
            method="scipy.dual_annealing",
            success=result.success,
            message=result.message,
        )


def optimize_global(
    config: OptimizationConfig,
    reference: Optional[MuscleLengthReference] = None,
    parameter_space: Optional[ParameterSpace] = None,
) -> OptimizationResult:
    """Convenience function for global optimization.

    Args:
        config: Optimization configuration.
        reference: Pre-loaded reference.
        parameter_space: Parameter space.

    Returns:
        Optimization results.
    """
    optimizer = GlobalPIDOptimizer(
        method=config.method,  # type: ignore[arg-type]
        parameter_space=parameter_space or ParameterSpace.for_muscle(),
    )
    return optimizer.optimize(config, reference)


def is_pygmo_available() -> bool:
    """Check if pygmo is available."""
    return PYGMO_AVAILABLE
