# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Static Optimization Force Distributor.

Biomechanics-inspired solver minimizing muscle activation criteria.
Based on the static optimization approach used in OpenSim and similar tools.

Mathematical Background:
    Standard formulation for over-actuated muscle systems:
        min Σ(f_i / f_max_i)^p
        s.t. M @ f = τ
             0 ≤ f ≤ f_max

    For p=2 (SUM_SQUARED), equivalent to weighted QP with w = 1/f_max.

    For under-actuated systems, uses soft torque constraint:
        min Σ(f_i / f_max_i)^p + λ||W_τ @ (M @ f - τ)||²
        s.t. 0 ≤ f ≤ f_max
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
from exoforge_control.inverse.force_distribution.quadratic_program_distributor import (
    _SCIPY_AVAILABLE,
    QPSolver,
    QuadraticProgramDistributor,
)

logger = logging.getLogger(__name__)


class ActivationCriterion(Enum):
    """Muscle activation optimization criteria."""

    # Sum of squared activations: Σ(a_i²)
    # Most efficient - can use QP solver
    SUM_SQUARED = "sum_squared"

    # Sum of cubed activations: Σ(a_i³) - favors fewer active muscles
    # Requires nonlinear solver
    SUM_CUBED = "sum_cubed"

    # Min-max activation: minimize maximum activation
    # Best for fatigue resistance
    MIN_MAX = "min_max"

    # Soft saturation: Σ(a_i² / (1 - a_i)) - penalizes near-saturation
    # Keeps muscles away from their limits
    SOFT_SATURATION = "soft_saturation"


class StaticOptimizationDistributor(ForceDistributor):
    """
    Static optimization distributor for muscle force distribution.

    Minimizes physiologically-motivated cost functions:
        - Sum of squared activations (most common, fastest)
        - Sum of cubed activations (favors synergy)
        - Min-max activation (fatigue resistance)
        - Soft saturation (avoids near-limit activations)

    Activation is defined as: a = f / f_max

    Handles both over-actuated (exact torque) and under-actuated
    (best-fit torque) scenarios.

    The standard formulation:
        min Σ(f_i / f_max_i)^p
        s.t. M @ f = τ  (or soft constraint for under-actuated)
             0 ≤ f ≤ f_max

    For p=2, this is equivalent to weighted least-norm with w = 1/f_max.

    Example:
        >>> max_forces = np.array([100, 150, 200, 100, 150, 200])  # N
        >>> distributor = StaticOptimizationDistributor(
        ...     max_forces=max_forces,
        ...     criterion=ActivationCriterion.SUM_SQUARED,
        ... )
        >>> result = distributor.distribute(tau, M)
        >>> activations = result.actuator_forces / max_forces

        >>> # For under-actuated systems, use balanced torque weight:
        >>> from exoforge_control.inverse.force_distribution import (
        ...     compute_torque_error_weight,
        ... )
        >>> λ = compute_torque_error_weight(
        ...     num_actuators=6, num_dofs=4,
        ...     typical_torque=5.0,  # Nm
        ... )
        >>> distributor = StaticOptimizationDistributor(
        ...     max_forces=max_forces,
        ...     torque_error_weight=λ,
        ... )
    """

    # Default weight - see compute_torque_error_weight() for principled selection
    DEFAULT_TORQUE_ERROR_WEIGHT = 10.0

    def __init__(
        self,
        max_forces: NDArray[np.floating],
        criterion: ActivationCriterion = ActivationCriterion.SUM_SQUARED,
        qp_solver: QPSolver = QPSolver.AUTO,
        regularization: float = 1e-8,
        tolerance: float = 1e-6,
        max_iterations: int = 10000,
        torque_error_weight: float = DEFAULT_TORQUE_ERROR_WEIGHT,
        use_soft_constraints: bool = True,
        verbose: bool = False,
    ):
        """
        Initialize static optimization distributor.

        Args:
            max_forces: Maximum isometric force for each muscle (num_actuators,).
            criterion: Activation optimization criterion.
            qp_solver: QP solver backend for SUM_SQUARED criterion.
            regularization: Regularization for numerical stability.
            tolerance: Solver convergence tolerance.
            max_iterations: Maximum solver iterations.
            torque_error_weight: Weight for torque error. Controls balance between
                minimizing activations and matching torques.
                Use compute_torque_error_weight() for principled selection.
            use_soft_constraints: If True, always use soft torque constraints
                (torque matching in objective) instead of hard equality constraints.
                This is recommended for muscle systems where exact torque matching
                may be infeasible due to non-negative force constraints.
            verbose: If True, enable verbose output from the QP solver.

        See Also:
            compute_torque_error_weight: Compute balanced weight based on system.
        """
        self._max_forces = np.asarray(max_forces, dtype=np.float64)
        self._criterion = criterion
        self._regularization = regularization
        self._tolerance = tolerance
        self._max_iterations = max_iterations
        self._torque_error_weight = torque_error_weight
        self._use_soft_constraints = use_soft_constraints
        self._verbose = verbose

        # For SUM_SQUARED, we can use the efficient QP solver
        if criterion == ActivationCriterion.SUM_SQUARED:
            # Create constraints with activation-based weights
            # NOTE: MuJoCo muscle forces are NEGATIVE when the muscle is active:
            #   force = gain * activation + bias, where gain < 0 for muscles
            # So we bound forces to [-f_max, 0] instead of [0, f_max]
            self._constraints = ActuatorConstraints(
                force_min=-self._max_forces.copy(),  # Negative (muscle pulling)
                force_max=np.zeros_like(self._max_forces),  # Zero (can't push)
                weights=1.0 / self._max_forces,  # Weight by 1/f_max
            )
            self._qp_distributor = QuadraticProgramDistributor(
                solver=qp_solver,
                regularization=regularization,
                tolerance=tolerance,
                max_iterations=max_iterations,
                torque_error_weight=torque_error_weight,
                use_soft_constraints=use_soft_constraints,
                verbose=verbose,
            )
        else:
            self._constraints = None
            self._qp_distributor = None

    @property
    def method_name(self) -> str:
        return f"static_optimization_{self._criterion.value}"

    @property
    def supports_constraints(self) -> bool:
        return True

    @property
    def max_forces(self) -> NDArray[np.floating]:
        """Maximum isometric forces."""
        return self._max_forces

    def distribute(
        self,
        required_torques: NDArray[np.floating],
        moment_matrix: NDArray[np.floating],
        constraints: ActuatorConstraints | None = None,
        torque_weights: TorqueWeights | None = None,
    ) -> ForceDistributionResult:
        """
        Distribute torques to muscle forces using static optimization.

        Args:
            required_torques: Required joint torques.
                Shape: (num_dofs,) or (num_timesteps, num_dofs).
            moment_matrix: Actuator moment arm matrix.
                Shape: (num_dofs, num_actuators) or
                       (num_timesteps, num_dofs, num_actuators).
            constraints: Additional constraints (ignored; uses built-in muscle constraints).
            torque_weights: DOF prioritization for under-actuated case.

        Returns:
            ForceDistributionResult with muscle forces.
        """
        if constraints is not None:
            logger.debug(
                "StaticOptimizationDistributor uses built-in muscle constraints; "
                "provided constraints ignored."
            )

        _, num_actuators, is_trajectory, actuation_case = self.analyze_inputs(
            required_torques, moment_matrix
        )

        if num_actuators != len(self._max_forces):
            raise ValueError(
                f"Moment matrix has {num_actuators} actuators but max_forces "
                f"has {len(self._max_forces)} elements"
            )

        if self._criterion == ActivationCriterion.SUM_SQUARED:
            # Use efficient QP formulation
            return self._qp_distributor.distribute(
                required_torques, moment_matrix, self._constraints, torque_weights
            )
        else:
            # Use general nonlinear optimization
            if is_trajectory:
                return self._distribute_trajectory_nonlinear(
                    required_torques, moment_matrix, torque_weights, actuation_case
                )
            else:
                return self._distribute_single_nonlinear(
                    required_torques, moment_matrix, torque_weights, actuation_case
                )

    def _distribute_single_nonlinear(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        torque_weights: TorqueWeights | None,
        actuation_case: ActuationCase,
    ) -> ForceDistributionResult:
        """Distribute single timestep with nonlinear criterion."""
        if not _SCIPY_AVAILABLE:
            raise ImportError(
                "SciPy required for non-quadratic criteria. Install with: pip install scipy"
            )

        from scipy.optimize import minimize

        f_max = self._max_forces
        W_tau = torque_weights.weights if torque_weights else np.ones(len(tau))

        # MuJoCo muscles: forces are NEGATIVE (pulling only)
        # Activation a = |f| / f_max, where f <= 0

        # Define objective based on criterion
        if self._criterion == ActivationCriterion.SUM_CUBED:

            def activation_cost(f):
                # a = |f| / f_max since f is negative
                a = np.abs(f) / f_max
                return np.sum(a**3)

            def activation_gradient(f):
                # d/df |f|^3 = 3|f|^2 * sign(f) = -3f^2/|f| for f < 0
                # Since f <= 0: gradient = -3 * f^2 / f_max^3 (chain rule)
                a = np.abs(f) / f_max
                # Sign accounts for f being negative
                return -3 * a**2 / f_max * np.sign(f + 1e-10)

        elif self._criterion == ActivationCriterion.SOFT_SATURATION:

            def activation_cost(f):
                a = np.clip(np.abs(f) / f_max, 0, 0.999)
                return np.sum(a**2 / (1 - a + 1e-10))

            def activation_gradient(f):
                a = np.clip(np.abs(f) / f_max, 0, 0.999)
                da_df = -np.sign(f + 1e-10) / f_max  # Derivative of |f|/f_max
                dcost_da = (2 * a - a**2) / ((1 - a + 1e-10) ** 2)
                return dcost_da * da_df

        elif self._criterion == ActivationCriterion.MIN_MAX:
            # Min-max requires reformulation
            return self._solve_minmax(tau, M, W_tau, actuation_case)

        else:
            raise ValueError(f"Unknown criterion: {self._criterion}")

        # Build full objective and constraints based on actuation case
        constraints_list: list[dict] = []
        W_tau_sq = W_tau**2

        use_exact_constraints = actuation_case in (
            ActuationCase.OVER_ACTUATED,
            ActuationCase.FULLY_ACTUATED,
        )

        if use_exact_constraints:
            # Exact torque matching via equality constraints
            def eq_constraint(f):
                return M @ f - tau

            def eq_jacobian(_):
                return M

            constraints_list = [
                {"type": "eq", "fun": eq_constraint, "jac": eq_jacobian}
            ]

        def full_objective(f):
            act_cost = activation_cost(f)
            if use_exact_constraints:
                return act_cost
            else:
                torque_error = np.sum(W_tau_sq * (M @ f - tau) ** 2)
                return act_cost + self._torque_error_weight * torque_error

        def full_gradient(f):
            act_grad = activation_gradient(f)
            if use_exact_constraints:
                return act_grad
            else:
                residual = M @ f - tau
                torque_grad = (
                    2 * self._torque_error_weight * M.T @ (W_tau_sq * residual)
                )
                return act_grad + torque_grad

        # Initial guess (small activation with negative forces)
        x0 = -0.1 * f_max

        # Bounds: -f_max ≤ f ≤ 0 (muscles can only pull, not push)
        bounds = [(-fm, 0) for fm in f_max]

        result = minimize(
            full_objective,
            x0,
            method="SLSQP",
            jac=full_gradient,
            constraints=constraints_list,
            bounds=bounds,
            options={"maxiter": self._max_iterations, "ftol": self._tolerance},
        )

        forces = result.x
        residual = tau - M @ forces
        cost = float(activation_cost(forces))

        return ForceDistributionResult(
            actuator_forces=forces,
            residual_torque=residual,
            cost=cost,
            feasible=result.success,
            method=self.method_name,
            actuation_case=actuation_case,
            iterations=result.nit,
        )

    def _distribute_trajectory_nonlinear(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        torque_weights: TorqueWeights | None,
        actuation_case: ActuationCase,
    ) -> ForceDistributionResult:
        """Distribute trajectory with nonlinear criterion."""
        num_timesteps = tau.shape[0]
        num_actuators = len(self._max_forces)
        num_dofs = tau.shape[1]

        forces = np.zeros((num_timesteps, num_actuators))
        residuals = np.zeros((num_timesteps, num_dofs))
        costs = np.zeros(num_timesteps)
        feasible = np.ones(num_timesteps, dtype=bool)
        iterations = np.zeros(num_timesteps, dtype=np.intp)

        for t in range(num_timesteps):
            M_t = M if M.ndim == 2 else M[t]
            result_t = self._distribute_single_nonlinear(
                tau[t], M_t, torque_weights, actuation_case
            )

            forces[t] = result_t.actuator_forces
            residuals[t] = result_t.residual_torque
            costs[t] = result_t.cost
            feasible[t] = result_t.feasible
            iterations[t] = result_t.iterations

        return ForceDistributionResult(
            actuator_forces=forces,
            residual_torque=residuals,
            cost=costs,
            feasible=feasible,
            method=self.method_name,
            actuation_case=actuation_case,
            iterations=iterations,
        )

    def _solve_minmax(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> ForceDistributionResult:
        """
        Solve min-max activation problem.

        Reformulation:
            min t
            s.t. f_i / f_max_i ≤ t  for all i
                 M @ f = τ (or soft)
                 0 ≤ f ≤ f_max
        """
        if not _SCIPY_AVAILABLE:
            raise ImportError("SciPy required for MIN_MAX criterion")

        from scipy.optimize import minimize

        f_max = self._max_forces
        num_actuators = len(f_max)

        # Extended variable: x = [f; t] where t is the max activation
        def objective(x):
            return x[-1]  # Minimize t

        def gradient(x):
            g = np.zeros(num_actuators + 1)
            g[-1] = 1.0
            return g

        # Inequality constraints: f_i / f_max_i - t ≤ 0
        def activation_constraint(x):
            f = x[:-1]
            t = x[-1]
            return t - f / f_max  # Should be ≥ 0

        def activation_jacobian(x):
            jac = np.zeros((num_actuators, num_actuators + 1))
            jac[:, :-1] = -np.diag(1.0 / f_max)
            jac[:, -1] = 1.0
            return jac

        constraints_list = [
            {"type": "ineq", "fun": activation_constraint, "jac": activation_jacobian}
        ]

        if actuation_case in (
            ActuationCase.OVER_ACTUATED,
            ActuationCase.FULLY_ACTUATED,
        ):
            # Exact torque matching
            def eq_constraint(x):
                return M @ x[:-1] - tau

            def eq_jacobian(x):
                jac = np.zeros((len(tau), num_actuators + 1))
                jac[:, :-1] = M
                return jac

            constraints_list.append(
                {"type": "eq", "fun": eq_constraint, "jac": eq_jacobian}
            )

        else:  # UNDER_ACTUATED
            # Add torque error to objective
            W_tau_sq = W_tau**2

            def objective(x):
                f = x[:-1]
                t = x[-1]
                torque_error = np.sum(W_tau_sq * (M @ f - tau) ** 2)
                return t + self._torque_error_weight * torque_error / 1e6  # Scale down

            def gradient(x):
                f = x[:-1]
                g = np.zeros(num_actuators + 1)
                g[-1] = 1.0
                residual = M @ f - tau
                g[:-1] = (
                    2 * self._torque_error_weight / 1e6 * M.T @ (W_tau_sq * residual)
                )
                return g

        # Initial guess
        x0 = np.zeros(num_actuators + 1)
        x0[:-1] = 0.1 * f_max
        x0[-1] = 0.1

        # Bounds
        bounds = [(0, fm) for fm in f_max] + [(0, 1)]  # t in [0, 1]

        result = minimize(
            objective,
            x0,
            method="SLSQP",
            jac=gradient,
            constraints=constraints_list,
            bounds=bounds,
            options={"maxiter": self._max_iterations, "ftol": self._tolerance},
        )

        forces = result.x[:-1]
        max_activation = result.x[-1]
        residual = tau - M @ forces

        return ForceDistributionResult(
            actuator_forces=forces,
            residual_torque=residual,
            cost=float(max_activation),
            feasible=result.success,
            method=self.method_name,
            actuation_case=actuation_case,
            iterations=result.nit,
        )
