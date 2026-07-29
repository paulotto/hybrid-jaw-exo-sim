# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Quadratic Program Force Distributor.

Constrained solver using quadratic programming for force bounds.
Handles ALL actuation cases with appropriate formulations.
Supports muscle non-negativity and capacity constraints.

Mathematical Background:
    Over-actuated (exact torque matching):
        min ||W_f @ f||²
        s.t. M @ f = τ  (equality constraint)
             f_min ≤ f ≤ f_max

    Under-actuated (soft torque matching):
        min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²
        s.t. f_min ≤ f ≤ f_max

    Where λ is the torque_error_weight (default 1e6 for strong torque matching).
"""

from __future__ import annotations

import logging
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from exoforge_control.inverse.force_distribution.force_distributor_abc import (
    ActuationCase,
    ActuatorConstraints,
    ForceDistributionResult,
    ForceDistributor,
    TorqueWeights,
)

logger = logging.getLogger(__name__)

# Check for available QP solvers
_CVXPY_AVAILABLE = False
_OSQP_AVAILABLE = False
_SCIPY_AVAILABLE = False

try:
    import cvxpy as cp

    _CVXPY_AVAILABLE = True
except ImportError:
    cp = None

try:
    import osqp
    import scipy.sparse as sparse

    _OSQP_AVAILABLE = True
except ImportError:
    osqp = None
    sparse = None

try:
    from scipy.optimize import minimize

    _SCIPY_AVAILABLE = True
except ImportError:
    minimize = None


class QPSolver(Enum):
    """Available QP solver backends."""

    AUTO = "auto"
    CVXPY = "cvxpy"
    OSQP = "osqp"
    SCIPY = "scipy"


def _get_best_solver() -> QPSolver:
    """Get the best available QP solver."""
    if _OSQP_AVAILABLE:
        return QPSolver.OSQP
    if _CVXPY_AVAILABLE:
        return QPSolver.CVXPY
    if _SCIPY_AVAILABLE:
        return QPSolver.SCIPY
    raise ImportError(
        "No QP solver available. Install one of: osqp, cvxpy, or scipy. "
        "Recommended: pip install osqp"
    )


class QuadraticProgramDistributor(ForceDistributor):
    """
    Constrained quadratic program force distributor.

    Handles ALL actuation scenarios with constraint support:

    **Over-actuated** (exact torque matching):
        min ||W_f @ f||²
        s.t. M @ f = τ
             f_min ≤ f ≤ f_max

    **Under-actuated** (soft torque matching):
        min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²
        s.t. f_min ≤ f ≤ f_max

    **Fully-actuated**:
        Same as over-actuated (equality constraint is exact).

    Supports multiple QP solver backends:
        - OSQP: Fast, sparse QP solver (recommended)
        - CVXPY: Flexible modeling, multiple backends
        - SciPy: Fallback using SLSQP

    For muscles:
        - Set f_min = 0 (muscles can only pull)
        - Set f_max = max isometric force
        - Use weights = 1/f_max for activation-based optimization

    Example:
        >>> # Create muscle constraints
        >>> constraints = ActuatorConstraints.for_muscles(
        ...     max_forces=np.array([100, 150, 200, 100, 150, 200])
        ... )
        >>> distributor = QuadraticProgramDistributor()
        >>> result = distributor.distribute(tau, M, constraints)

        # Under-actuated with torque prioritization
        >>> torque_weights = TorqueWeights.prioritize(3, priority_indices=[0])
        >>> result = distributor.distribute(tau, M, constraints, torque_weights)
    """

    # Default weight for torque error in under-actuated case
    # High value = strongly prefer matching torques over minimizing forces
    DEFAULT_TORQUE_ERROR_WEIGHT = 10.0

    def __init__(
        self,
        solver: QPSolver = QPSolver.AUTO,
        regularization: float = 1e-8,
        tolerance: float = 1e-6,
        max_iterations: int = int(1e4),
        warm_start: bool = True,
        torque_error_weight: float = DEFAULT_TORQUE_ERROR_WEIGHT,
        use_soft_constraints: bool = True,
        verbose: bool = False,
    ):
        """
        Initialize QP distributor.

        Args:
            solver: QP solver backend to use.
            regularization: Regularization for numerical stability.
            tolerance: Solver convergence tolerance.
            max_iterations: Maximum solver iterations.
            warm_start: Enable warm starting for trajectory optimization.
            torque_error_weight: Weight for torque error. Controls balance between
                minimizing forces and matching torques.
                Higher value = prioritize torque matching over force minimization.
                Used in soft constraint mode or for under-actuated systems.
            use_soft_constraints: If True, always use soft torque constraints
                (torque matching in objective) instead of hard equality constraints.
                This is useful for muscle systems where exact torque matching may
                be infeasible due to non-negative force constraints.
                If False (default), uses hard constraints for over/fully-actuated
                systems and soft constraints for under-actuated systems.
            verbose: If True, enable verbose output from the QP solver.
        """
        if solver == QPSolver.AUTO:
            solver = _get_best_solver()

        self._solver = solver
        self._regularization = regularization
        self._tolerance = tolerance
        self._max_iterations = max_iterations
        self._warm_start = warm_start
        self._torque_error_weight = torque_error_weight
        self._use_soft_constraints = use_soft_constraints
        self._verbose = verbose

        # Cached OSQP problem for warm starting
        self._osqp_solver = None  # type: ignore[assignment]
        self._cached_num_dofs: int | None = None
        self._cached_num_actuators: int | None = None
        self._cached_actuation_case: ActuationCase | None = None
        self._last_solution: NDArray | None = None

    @property
    def method_name(self) -> str:
        return f"qp_{self._solver.value}"

    @property
    def supports_constraints(self) -> bool:
        return True

    def distribute(
        self,
        required_torques: NDArray[np.floating],
        moment_matrix: NDArray[np.floating],
        constraints: ActuatorConstraints | None = None,
        torque_weights: TorqueWeights | None = None,
    ) -> ForceDistributionResult:
        """
        Distribute torques to actuator forces using constrained QP.

        Args:
            required_torques: Required joint torques.
                Shape: (num_dofs,) or (num_timesteps, num_dofs).
            moment_matrix: Actuator moment arm matrix.
                Shape: (num_dofs, num_actuators) or
                       (num_timesteps, num_dofs, num_actuators).
            constraints: Actuator constraints (bounds and weights).
            torque_weights: DOF prioritization for under-actuated case.

        Returns:
            ForceDistributionResult with actuator forces.
        """
        num_dofs, num_actuators, is_trajectory, actuation_case = self.analyze_inputs(
            required_torques, moment_matrix
        )

        if constraints is not None:
            constraints.validate(num_actuators)

        if torque_weights is not None:
            torque_weights.validate(num_dofs)

        # Get bounds and weights
        f_min = (
            constraints.force_min
            if constraints is not None and constraints.force_min is not None
            else np.full(num_actuators, -np.inf)
        )
        f_max = (
            constraints.force_max
            if constraints is not None and constraints.force_max is not None
            else np.full(num_actuators, np.inf)
        )
        W_f = (
            constraints.weights
            if constraints is not None and constraints.weights is not None
            else np.ones(num_actuators)
        )
        W_tau = (
            torque_weights.weights if torque_weights is not None else np.ones(num_dofs)
        )

        if is_trajectory:
            return self._distribute_trajectory(
                required_torques,
                moment_matrix,
                f_min,
                f_max,
                W_f,
                W_tau,
                actuation_case,
            )
        else:
            return self._distribute_single(
                required_torques,
                moment_matrix,
                f_min,
                f_max,
                W_f,
                W_tau,
                actuation_case,
            )

    def _distribute_single(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        f_min: NDArray[np.floating],
        f_max: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> ForceDistributionResult:
        """Distribute single timestep."""
        if self._solver == QPSolver.OSQP:
            forces, feasible, iterations = self._solve_osqp(
                tau, M, f_min, f_max, W_f, W_tau, actuation_case
            )
        elif self._solver == QPSolver.CVXPY:
            forces, feasible, iterations = self._solve_cvxpy(
                tau, M, f_min, f_max, W_f, W_tau, actuation_case
            )
        else:
            forces, feasible, iterations = self._solve_scipy(
                tau, M, f_min, f_max, W_f, W_tau, actuation_case
            )

        residual = tau - M @ forces
        cost = float(np.sum((W_f * forces) ** 2))

        return ForceDistributionResult(
            actuator_forces=forces,
            residual_torque=residual,
            cost=cost,
            feasible=feasible,
            method=self.method_name,
            actuation_case=actuation_case,
            iterations=iterations,
        )

    def _distribute_trajectory(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        f_min: NDArray[np.floating],
        f_max: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> ForceDistributionResult:
        """Distribute trajectory with warm starting."""
        num_timesteps = tau.shape[0]
        num_actuators = len(f_min)
        num_dofs = tau.shape[1]

        forces = np.zeros((num_timesteps, num_actuators))
        residuals = np.zeros((num_timesteps, num_dofs))
        costs = np.zeros(num_timesteps)
        feasible = np.ones(num_timesteps, dtype=bool)
        iterations = np.zeros(num_timesteps, dtype=np.intp)

        # Reset warm start state for new trajectory
        self._last_solution = None

        for t in range(num_timesteps):
            M_t = M if M.ndim == 2 else M[t]
            tau_t = tau[t]

            if self._solver == QPSolver.OSQP:
                f_t, feas_t, iter_t = self._solve_osqp(
                    tau_t, M_t, f_min, f_max, W_f, W_tau, actuation_case
                )
            elif self._solver == QPSolver.CVXPY:
                f_t, feas_t, iter_t = self._solve_cvxpy(
                    tau_t, M_t, f_min, f_max, W_f, W_tau, actuation_case
                )
            else:
                f_t, feas_t, iter_t = self._solve_scipy(
                    tau_t, M_t, f_min, f_max, W_f, W_tau, actuation_case
                )

            forces[t] = f_t
            residuals[t] = tau_t - M_t @ f_t
            costs[t] = np.sum((W_f * f_t) ** 2)
            feasible[t] = feas_t
            iterations[t] = iter_t

            # Update warm start
            if self._warm_start:
                self._last_solution = f_t

        return ForceDistributionResult(
            actuator_forces=forces,
            residual_torque=residuals,
            cost=costs,
            feasible=feasible,
            method=self.method_name,
            actuation_case=actuation_case,
            iterations=iterations,
        )

    def _solve_osqp(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        f_min: NDArray[np.floating],
        f_max: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> tuple[NDArray[np.floating], bool, int]:
        """
        Solve QP using OSQP.

        OSQP solves:
            min 0.5 * x' @ P @ x + q' @ x
            s.t. l <= A @ x <= u

        For over/fully-actuated:
            P = diag(W_f²), q = 0
            A = [M; I], l = [τ; f_min], u = [τ; f_max]

        For under-actuated:
            P = diag(W_f²) + λ * Mᵀ @ diag(W_τ²) @ M
            q = -λ * Mᵀ @ diag(W_τ²) @ τ
            A = I, l = f_min, u = f_max
        """
        if not _OSQP_AVAILABLE:
            raise ImportError("OSQP not available. Install with: pip install osqp")

        num_actuators = len(f_min)
        num_dofs = len(tau)

        # Use soft constraints if explicitly requested or if under-actuated
        use_soft = (
            self._use_soft_constraints or actuation_case == ActuationCase.UNDER_ACTUATED
        )

        if not use_soft:
            # Exact torque matching with equality constraint
            P = sparse.diags(W_f**2 + self._regularization)
            q = np.zeros(num_actuators)

            # Constraints: [M; I] @ f, with lower=[τ; f_min], upper=[τ; f_max]
            A = sparse.vstack([sparse.csr_matrix(M), sparse.eye(num_actuators)])
            lower = np.concatenate([tau, f_min])
            upper = np.concatenate([tau, f_max])

        else:  # Soft constraints (under-actuated or explicitly requested)
            # Soft torque matching in objective
            # P = W_f² + λ * Mᵀ @ W_τ² @ M
            W_tau_sq = np.diag(W_tau**2)
            MtWM = M.T @ W_tau_sq @ M
            P = sparse.diags(
                W_f**2 + self._regularization
            ) + self._torque_error_weight * sparse.csr_matrix(MtWM)

            # q = -λ * Mᵀ @ W_τ² @ τ
            q = -self._torque_error_weight * M.T @ W_tau_sq @ tau

            # Bounds only
            A = sparse.eye(num_actuators)
            lower = f_min
            upper = f_max

        # Check if we can reuse cached solver
        # Note: use_soft changes the problem structure, so we must rebuild on mode change
        can_warm_start = (
            self._warm_start
            and self._osqp_solver is not None
            and self._cached_num_dofs == num_dofs
            and self._cached_num_actuators == num_actuators
            and self._cached_actuation_case == actuation_case
            and getattr(self, "_cached_use_soft", None) == use_soft
        )

        if can_warm_start:
            # Update problem data
            self._osqp_solver.update(q=q, l=lower, u=upper)
            if self._last_solution is not None:
                self._osqp_solver.warm_start(x=self._last_solution)
        else:
            # Create new solver
            self._osqp_solver = osqp.OSQP()
            self._osqp_solver.setup(
                P=P,
                q=q,
                A=A,
                l=lower,
                u=upper,
                eps_abs=self._tolerance,
                eps_rel=self._tolerance,
                max_iter=self._max_iterations,
                verbose=self._verbose,
                warm_starting=self._warm_start,
            )
            self._cached_num_dofs = num_dofs
            self._cached_num_actuators = num_actuators
            self._cached_actuation_case = actuation_case
            self._cached_use_soft = use_soft

        # Solve
        result = self._osqp_solver.solve()

        if result.info.status in ["solved", "solved_inaccurate"]:
            return result.x, True, result.info.iter
        elif result.info.status == "primal_infeasible":
            # Problem is infeasible with hard torque constraint.
            # This typically means the required torques cannot be achieved
            # with the given actuator constraints (e.g., muscles can only pull).
            # Fall back to soft constraint formulation.
            logger.warning(
                f"OSQP status: {result.info.status}. "
                f"Torques may not be achievable with actuator constraints. "
                f"Falling back to soft torque constraint."
            )
            # Re-solve with under-actuated formulation (soft constraint)
            return self._solve_osqp_soft_constraint(tau, M, f_min, f_max, W_f, W_tau)
        else:
            logger.warning(f"OSQP status: {result.info.status}")
            return np.zeros(num_actuators), False, result.info.iter

    def _solve_osqp_soft_constraint(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        f_min: NDArray[np.floating],
        f_max: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
    ) -> tuple[NDArray[np.floating], bool, int]:
        """
        Solve QP with soft torque constraint.

        Used as fallback when hard constraint is infeasible.
        """
        num_actuators = len(f_min)

        # Soft torque matching in objective
        # P = W_f² + λ * Mᵀ @ W_τ² @ M
        W_tau_sq = np.diag(W_tau**2)
        MtWM = M.T @ W_tau_sq @ M
        P = sparse.diags(
            W_f**2 + self._regularization
        ) + self._torque_error_weight * sparse.csr_matrix(MtWM)

        # q = -λ * Mᵀ @ W_τ² @ τ
        q = -self._torque_error_weight * M.T @ W_tau_sq @ tau

        # Bounds only (no equality constraint)
        A = sparse.eye(num_actuators)
        lower = f_min
        upper = f_max

        # Create fresh solver for soft constraint problem
        soft_solver = osqp.OSQP()
        soft_solver.setup(
            P=P,
            q=q,
            A=A,
            l=lower,
            u=upper,
            eps_abs=self._tolerance,
            eps_rel=self._tolerance,
            max_iter=self._max_iterations,
            verbose=self._verbose,
        )

        result = soft_solver.solve()

        if result.info.status in ["solved", "solved_inaccurate"]:
            return result.x, True, result.info.iter
        else:
            logger.warning(f"OSQP soft constraint also failed: {result.info.status}")
            return np.zeros(num_actuators), False, result.info.iter

    def _solve_cvxpy(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        f_min: NDArray[np.floating],
        f_max: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> tuple[NDArray[np.floating], bool, int]:
        """Solve QP using CVXPY."""
        if not _CVXPY_AVAILABLE:
            raise ImportError("CVXPY not available. Install with: pip install cvxpy")

        num_actuators = len(f_min)

        # Decision variable
        f = cp.Variable(num_actuators)

        # Force norm term: ||W_f @ f||²
        W_f_diag = np.diag(W_f)
        force_cost = cp.sum_squares(W_f_diag @ f)

        constraints: list = []

        # Use soft constraints if explicitly requested or if under-actuated
        use_soft = (
            self._use_soft_constraints or actuation_case == ActuationCase.UNDER_ACTUATED
        )

        if not use_soft:
            # Exact torque matching
            objective = cp.Minimize(force_cost)
            constraints.append(M @ f == tau)
        else:
            # Soft torque matching
            W_tau_diag = np.diag(W_tau)
            torque_error = cp.sum_squares(W_tau_diag @ (M @ f - tau))
            objective = cp.Minimize(
                force_cost + self._torque_error_weight * torque_error
            )

        # Bounds (only add if finite)
        if np.any(np.isfinite(f_min)):
            finite_min = np.isfinite(f_min)
            constraints.append(f[finite_min] >= f_min[finite_min])

        if np.any(np.isfinite(f_max)):
            finite_max = np.isfinite(f_max)
            constraints.append(f[finite_max] <= f_max[finite_max])

        # Solve
        problem = cp.Problem(objective, constraints)

        solvers_to_try = [cp.OSQP, cp.ECOS, cp.SCS]
        for solver in solvers_to_try:
            try:
                problem.solve(
                    solver=solver,
                    verbose=False,
                    eps_abs=self._tolerance if solver == cp.OSQP else None,
                )
                if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                    break
            except (cp.SolverError, Exception):
                continue

        if (
            problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]
            and f.value is not None
        ):
            return np.asarray(f.value), True, 0
        else:
            logger.warning(f"CVXPY status: {problem.status}")
            return np.zeros(num_actuators), False, 0

    def _solve_scipy(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        f_min: NDArray[np.floating],
        f_max: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> tuple[NDArray[np.floating], bool, int]:
        """Solve using SciPy SLSQP."""
        if not _SCIPY_AVAILABLE:
            raise ImportError("SciPy not available. Install with: pip install scipy")

        num_actuators = len(f_min)

        # Use soft constraints if explicitly requested or if under-actuated
        use_soft = (
            self._use_soft_constraints or actuation_case == ActuationCase.UNDER_ACTUATED
        )

        if not use_soft:
            # Exact torque matching with equality constraint
            def objective(f: NDArray) -> float:
                return float(np.sum((W_f * f) ** 2))

            def gradient(f: NDArray) -> NDArray:
                return 2 * W_f**2 * f

            def eq_constraint(f: NDArray) -> NDArray:
                return M @ f - tau

            def eq_jacobian(_: NDArray) -> NDArray:
                return M

            constraints_dict: dict | None = {
                "type": "eq",
                "fun": eq_constraint,
                "jac": eq_jacobian,
            }
        else:
            # Soft torque matching in objective
            W_tau_sq = W_tau**2

            def objective(f: NDArray) -> float:
                force_cost = np.sum((W_f * f) ** 2)
                torque_error = np.sum(W_tau_sq * (M @ f - tau) ** 2)
                return float(force_cost + self._torque_error_weight * torque_error)

            def gradient(f: NDArray) -> NDArray:
                force_grad = 2 * W_f**2 * f
                residual = M @ f - tau
                torque_grad = (
                    2 * self._torque_error_weight * M.T @ (W_tau_sq * residual)
                )
                return force_grad + torque_grad

            constraints_dict = None

        # Initial guess
        x0 = (
            self._last_solution
            if self._last_solution is not None
            else np.zeros(num_actuators)
        )

        # Bounds
        bounds = list(zip(f_min, f_max))

        result = minimize(
            objective,
            x0,
            method="SLSQP",
            jac=gradient,
            constraints=constraints_dict if constraints_dict else [],
            bounds=bounds,
            options={"maxiter": self._max_iterations, "ftol": self._tolerance},
        )

        return result.x, result.success, result.nit
