# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Pseudo-Inverse Force Distributor.

Fast, unconstrained solver using generalized weighted pseudo-inverse.
Handles ALL actuation cases: under-, fully-, and over-actuated systems.
Fully vectorized for efficient trajectory processing.

Mathematical Background:
    The unified weighted formulation for all cases:
        min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²

    Closed-form solution (ridge regression / Tikhonov regularization):
        f = (Mᵀ @ W_τ² @ M + (1/λ) @ W_f²)⁻¹ @ Mᵀ @ W_τ² @ τ

    Special cases:
        Over-actuated (λ → ∞):  min ||W_f @ f||²  s.t. M @ f = τ
            Solution: f = W_f⁻² @ Mᵀ @ (M @ W_f⁻² @ Mᵀ)⁻¹ @ τ

        Under-actuated (finite λ): min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²
            Uses both force regularization and torque matching.

        Fully-actuated (m = n): f = M⁻¹ @ τ (unique solution)

    Use compute_torque_error_weight() to set λ based on system characteristics.
"""

from __future__ import annotations

import logging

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


class PseudoInverseDistributor(ForceDistributor):
    """
    Generalized weighted pseudo-inverse force distributor.

    Handles ALL actuation scenarios with a unified formulation:
        min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²

    **Over-actuated** (more actuators than DOFs):
        With λ → ∞, minimizes ||W_f @ f||² subject to M @ f = τ (exact torque).
        Solution: Weighted pseudo-inverse achieving minimum-norm forces.

    **Under-actuated** (fewer actuators than DOFs):
        Minimizes ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²
        Balances force regularization against torque matching.
        Solution: Ridge regression with closed-form solution.

    **Fully-actuated** (equal actuators and DOFs):
        Direct solution: f = M⁻¹ @ τ

    This is the fastest distributor but does NOT enforce force bounds.
    Use QuadraticProgramDistributor for constrained problems.

    Supports:
        - Single-point and trajectory (batch) computation
        - Constant or time-varying moment matrices
        - Custom actuator weights (higher = less preferred actuator)
        - Custom torque weights (higher = more important DOF)
        - Configurable torque error weight (λ) for under-actuated case

    Example:
        >>> distributor = PseudoInverseDistributor()
        >>> result = distributor.distribute(tau, M)

        # With actuator weights (over-actuated: higher = less preferred)
        >>> constraints = ActuatorConstraints(weights=np.array([1.0, 10.0, 1.0]))
        >>> result = distributor.distribute(tau, M, constraints)

        # With torque weights (under-actuated: higher = more important)
        >>> torque_weights = TorqueWeights.prioritize(num_dofs=3, priority_indices=[0, 1])
        >>> result = distributor.distribute(tau, M, torque_weights=torque_weights)

        # With balanced torque error weight for under-actuated
        >>> from exoforge_control.inverse.force_distribution import (
        ...     compute_torque_error_weight,
        ... )
        >>> λ = compute_torque_error_weight(
        ...     num_actuators=2, num_dofs=3, typical_torque=5.0
        ... )
        >>> distributor = PseudoInverseDistributor(torque_error_weight=λ)

    See Also:
        compute_torque_error_weight: Compute balanced weight based on system.
    """

    # Default weight - see compute_torque_error_weight() for principled selection
    DEFAULT_TORQUE_ERROR_WEIGHT = 10.0

    def __init__(
        self,
        regularization: float = 1e-8,
        torque_error_weight: float = DEFAULT_TORQUE_ERROR_WEIGHT,
        clamp_negative_forces: bool = False,
    ):
        """
        Initialize pseudo-inverse distributor.

        Args:
            regularization: Tikhonov regularization for numerical stability.
                Added to diagonal of Gram matrices to prevent singularity.
            torque_error_weight: Weight (λ) for torque error in under-actuated case.
                Higher = prioritize torque matching over force minimization.
                Use compute_torque_error_weight() for principled selection.
            clamp_negative_forces: If True, clamp POSITIVE forces to zero after
                computation. This is for MuJoCo muscle models where forces must be
                NON-POSITIVE (muscles can only pull, producing negative force).
                Note: This violates the optimization but ensures muscle-compatible forces.
                For proper constrained optimization, use QuadraticProgramDistributor
                with ActuatorConstraints.for_muscles().
        """
        self._regularization = regularization
        self._torque_error_weight = torque_error_weight
        self._clamp_negative_forces = clamp_negative_forces

    @property
    def method_name(self) -> str:
        return "pseudo_inverse"

    @property
    def supports_constraints(self) -> bool:
        return False  # Only supports weights, not bounds

    def distribute(
        self,
        required_torques: NDArray[np.floating],
        moment_matrix: NDArray[np.floating],
        constraints: ActuatorConstraints | None = None,
        torque_weights: TorqueWeights | None = None,
    ) -> ForceDistributionResult:
        """
        Distribute torques to actuator forces using weighted pseudo-inverse.

        Args:
            required_torques: Required joint torques.
                Shape: (num_dofs,) or (num_timesteps, num_dofs).
            moment_matrix: Actuator moment arm matrix.
                Shape: (num_dofs, num_actuators) or
                       (num_timesteps, num_dofs, num_actuators).
            constraints: Optional constraints (only weights are used).
            torque_weights: Optional DOF prioritization for under-actuated case.

        Returns:
            ForceDistributionResult with actuator forces.
        """
        num_dofs, num_actuators, is_trajectory, actuation_case = self.analyze_inputs(
            required_torques, moment_matrix
        )

        if constraints is not None:
            constraints.validate(num_actuators)
            if constraints.has_bounds:
                logger.warning(
                    "PseudoInverseDistributor ignores force bounds. "
                    "Use QuadraticProgramDistributor for constrained optimization."
                )

        if torque_weights is not None:
            torque_weights.validate(num_dofs)

        # Get actuator weights (default to uniform)
        W_f = (
            constraints.weights
            if constraints is not None and constraints.weights is not None
            else np.ones(num_actuators)
        )

        # Get torque weights (default to uniform)
        W_tau = (
            torque_weights.weights if torque_weights is not None else np.ones(num_dofs)
        )

        if is_trajectory:
            forces, residuals, costs = self._distribute_trajectory(
                required_torques, moment_matrix, W_f, W_tau, actuation_case
            )
        else:
            forces, residuals, costs = self._distribute_single(
                required_torques, moment_matrix, W_f, W_tau, actuation_case
            )

        # Clamp positive forces if requested (for muscle models)
        # NOTE: MuJoCo muscles produce NEGATIVE forces (pulling only).
        # So we clamp POSITIVE forces to zero, not negative forces.
        if self._clamp_negative_forces:
            n_positive = np.sum(forces > 0) if forces.ndim == 1 else np.sum(forces > 0)
            if n_positive > 0:
                logger.debug(
                    f"Clamping {n_positive} positive force values to zero "
                    "(muscles can only pull/produce negative forces)"
                )
                forces = np.minimum(forces, 0.0)
                # Recompute residuals with clamped forces
                if forces.ndim == 1:
                    residuals = required_torques - moment_matrix @ forces
                else:
                    # Trajectory case
                    if moment_matrix.ndim == 2:
                        residuals = required_torques - forces @ moment_matrix.T
                    else:
                        residuals = np.array(
                            [
                                required_torques[t] - moment_matrix[t] @ forces[t]
                                for t in range(len(forces))
                            ]
                        )
                costs = np.sum((W_f * forces) ** 2, axis=-1)

        return ForceDistributionResult(
            actuator_forces=forces,
            residual_torque=residuals,
            cost=costs,
            feasible=True,  # Unconstrained always feasible
            method=self.method_name,
            actuation_case=actuation_case,
        )

    def _distribute_single(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating], float]:
        """
        Distribute single timestep.

        Args:
            tau: Required torques (num_dofs,).
            M: Moment matrix (num_dofs, num_actuators).
            W_f: Actuator weights (num_actuators,).
            W_tau: Torque weights (num_dofs,).
            actuation_case: Classification of actuation scenario.

        Returns:
            Tuple of (forces, residual, cost).
        """
        if actuation_case == ActuationCase.OVER_ACTUATED:
            forces = self._solve_over_actuated(tau, M, W_f)
        elif actuation_case == ActuationCase.UNDER_ACTUATED:
            forces = self._solve_under_actuated(tau, M, W_f, W_tau)
        else:  # FULLY_ACTUATED
            forces = self._solve_fully_actuated(tau, M)

        # Compute residual and cost
        residual = tau - M @ forces
        cost = float(np.sum((W_f * forces) ** 2))

        return forces, residual, cost

    def _solve_over_actuated(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        W_f: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Solve over-actuated case: min ||W_f @ f||² s.t. M @ f = τ.

        Uses weighted pseudo-inverse: f = W⁻² @ Mᵀ @ (M @ W⁻² @ Mᵀ)⁻¹ @ τ

        Args:
            tau: Required torques (num_dofs,).
            M: Moment matrix (num_dofs, num_actuators).
            W_f: Actuator weights (num_actuators,).

        Returns:
            Actuator forces (num_actuators,).
        """
        W_inv_sq = 1.0 / (W_f**2 + self._regularization)

        # Weighted Gram matrix: M @ W⁻² @ Mᵀ
        M_weighted = M * W_inv_sq  # (num_dofs, num_actuators)
        gram = M_weighted @ M.T + self._regularization * np.eye(M.shape[0])

        # Solve: f = W⁻² @ Mᵀ @ gram⁻¹ @ τ
        try:
            gram_inv_tau = np.linalg.solve(gram, tau)
        except np.linalg.LinAlgError:
            logger.warning("Singular Gram matrix, using lstsq")
            gram_inv_tau, *_ = np.linalg.lstsq(gram, tau, rcond=None)

        return W_inv_sq * (M.T @ gram_inv_tau)

    def _solve_under_actuated(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Solve under-actuated case: min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||².

        Uses ridge regression (Tikhonov regularization) with closed-form solution:
            f = (Mᵀ @ W_τ² @ M + (1/λ) @ W_f²)⁻¹ @ Mᵀ @ W_τ² @ τ

        This balances force minimization against torque error, providing
        both numerical stability and physically meaningful force regularization.

        Args:
            tau: Required torques (num_dofs,).
            M: Moment matrix (num_dofs, num_actuators).
            W_f: Actuator weights (num_actuators,).
            W_tau: Torque weights (num_dofs,).

        Returns:
            Actuator forces (num_actuators,).
        """
        num_actuators = M.shape[1]
        λ = self._torque_error_weight

        # Weighted torque term: Mᵀ @ W_τ² @ M
        W_tau_sq = W_tau**2
        MtWM = M.T @ (W_tau_sq[:, np.newaxis] * M)  # (num_act, num_act)

        # Force regularization term: (1/λ) @ W_f²
        force_reg = (1.0 / λ) * np.diag(W_f**2)

        # Combined Gram matrix with numerical regularization
        gram = MtWM + force_reg + self._regularization * np.eye(num_actuators)

        # Right-hand side: Mᵀ @ W_τ² @ τ
        rhs = M.T @ (W_tau_sq * tau)

        # Solve the system
        try:
            forces = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            logger.warning("Singular Gram matrix in under-actuated solve, using lstsq")
            forces, *_ = np.linalg.lstsq(gram, rhs, rcond=None)

        return forces

    def _solve_fully_actuated(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Solve fully-actuated case: M @ f = τ (unique solution).

        Args:
            tau: Required torques (num_dofs,).
            M: Moment matrix (num_dofs, num_actuators).

        Returns:
            Actuator forces (num_actuators,).
        """
        try:
            return np.linalg.solve(M, tau)
        except np.linalg.LinAlgError:
            logger.warning("Singular moment matrix, using lstsq")
            forces, *_ = np.linalg.lstsq(M, tau, rcond=None)
            return forces

    def _distribute_trajectory(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
        """
        Distribute trajectory (batch) - vectorized where possible.

        Args:
            tau: Required torques (num_timesteps, num_dofs).
            M: Moment matrix (num_dofs, num_actuators) or
               (num_timesteps, num_dofs, num_actuators).
            W_f: Actuator weights (num_actuators,).
            W_tau: Torque weights (num_dofs,).
            actuation_case: Classification of actuation scenario.

        Returns:
            Tuple of (forces, residuals, costs).
        """
        if M.ndim == 2:
            # Constant moment matrix - most efficient path
            return self._distribute_trajectory_constant_M(
                tau, M, W_f, W_tau, actuation_case
            )
        else:
            # Time-varying moment matrix
            return self._distribute_trajectory_varying_M(
                tau, M, W_f, W_tau, actuation_case
            )

    def _distribute_trajectory_constant_M(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
        """
        Trajectory with constant moment matrix - precompute pseudo-inverse.

        Args:
            tau: (num_timesteps, num_dofs)
            M: (num_dofs, num_actuators)
            W_f: (num_actuators,)
            W_tau: (num_dofs,)
            actuation_case: Classification of actuation scenario.

        Returns:
            Tuple of (forces, residuals, costs).
        """
        num_dofs = M.shape[0]
        num_actuators = M.shape[1]

        if actuation_case == ActuationCase.OVER_ACTUATED:
            # Precompute weighted pseudo-inverse
            W_inv_sq = 1.0 / (W_f**2 + self._regularization)
            M_weighted = M * W_inv_sq
            gram = M_weighted @ M.T + self._regularization * np.eye(num_dofs)

            try:
                gram_inv = np.linalg.inv(gram)
            except np.linalg.LinAlgError:
                gram_inv = np.linalg.pinv(gram)

            # Pseudo-inverse: W⁻² @ Mᵀ @ gram⁻¹
            pinv = W_inv_sq[:, np.newaxis] * (M.T @ gram_inv)  # (num_act, num_dofs)
            forces = (pinv @ tau.T).T  # (num_timesteps, num_actuators)

        elif actuation_case == ActuationCase.UNDER_ACTUATED:
            # Unified ridge regression formulation:
            # min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²
            # Solution: f = (Mᵀ W_τ² M + (1/λ) W_f²)⁻¹ Mᵀ W_τ² τ
            W_tau_sq = W_tau**2
            W_f_sq = W_f**2
            lambda_inv = 1.0 / self._torque_error_weight

            # Build gram matrix: Mᵀ W_τ² M + (1/λ) W_f² + regularization
            MtWM = M.T @ (W_tau_sq[:, np.newaxis] * M)
            gram = (
                MtWM
                + lambda_inv * np.diag(W_f_sq)
                + self._regularization * np.eye(num_actuators)
            )
            try:
                gram_inv = np.linalg.inv(gram)
            except np.linalg.LinAlgError:
                gram_inv = np.linalg.pinv(gram)

            # Precompute: (gram)⁻¹ @ Mᵀ @ diag(W_τ²)
            lstsq_matrix = gram_inv @ (M.T * W_tau_sq)  # (num_act, num_dofs)
            forces = (lstsq_matrix @ tau.T).T  # (num_timesteps, num_actuators)

        else:  # FULLY_ACTUATED
            try:
                M_inv = np.linalg.inv(M)
            except np.linalg.LinAlgError:
                M_inv = np.linalg.pinv(M)
            forces = (M_inv @ tau.T).T

        # Vectorized residuals: r = τ - f @ Mᵀ
        residuals = tau - forces @ M.T

        # Vectorized costs: ||W_f @ f||²
        costs = np.sum((W_f * forces) ** 2, axis=1)

        return forces, residuals, costs

    def _distribute_trajectory_varying_M(
        self,
        tau: NDArray[np.floating],
        M: NDArray[np.floating],
        W_f: NDArray[np.floating],
        W_tau: NDArray[np.floating],
        actuation_case: ActuationCase,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
        """
        Trajectory with time-varying moment matrix - batched operations.

        Args:
            tau: (num_timesteps, num_dofs)
            M: (num_timesteps, num_dofs, num_actuators)
            W_f: (num_actuators,)
            W_tau: (num_dofs,)
            actuation_case: Classification of actuation scenario.

        Returns:
            Tuple of (forces, residuals, costs).
        """
        num_timesteps = tau.shape[0]
        num_dofs = tau.shape[1]
        num_actuators = M.shape[2]

        if actuation_case == ActuationCase.OVER_ACTUATED:
            W_inv_sq = 1.0 / (W_f**2 + self._regularization)

            # Weighted M: M * W⁻² (broadcasting over time)
            M_weighted = M * W_inv_sq  # (T, num_dofs, num_actuators)

            # Gram matrices: M @ W⁻² @ Mᵀ for each timestep
            gram = np.einsum("tij,tkj->tik", M_weighted, M)  # (T, num_dofs, num_dofs)
            gram = gram + self._regularization * np.eye(num_dofs)

            # Batch solve
            try:
                tau_expanded = tau[:, :, np.newaxis]
                gram_inv_tau = np.linalg.solve(gram, tau_expanded)[:, :, 0]
            except np.linalg.LinAlgError:
                gram_inv_tau = np.zeros((num_timesteps, num_dofs))
                for t in range(num_timesteps):
                    gram_inv_tau[t], *_ = np.linalg.lstsq(gram[t], tau[t], rcond=None)

            # Forces: W⁻² @ Mᵀ @ gram⁻¹ @ τ
            MT_gram_inv_tau = np.einsum("tji,tj->ti", M, gram_inv_tau)
            forces = W_inv_sq * MT_gram_inv_tau

        elif actuation_case == ActuationCase.UNDER_ACTUATED:
            # Unified ridge regression formulation:
            # min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²
            # Solution: f = (Mᵀ W_τ² M + (1/λ) W_f²)⁻¹ Mᵀ W_τ² τ
            W_tau_sq = W_tau**2
            W_f_sq = W_f**2
            lambda_inv = 1.0 / self._torque_error_weight

            # Weight the system per timestep: (T, num_dofs, num_actuators)
            M_weighted = M * W_tau_sq[:, np.newaxis]  # Broadcasts W_tau_sq over time

            # Gram: Mᵀ W_τ² M for each timestep (T, num_act, num_act)
            MtWM = np.einsum("tji,tjk->tik", M, M_weighted)

            # Add (1/λ) W_f² term and regularization
            force_reg = lambda_inv * np.diag(W_f_sq)  # (num_act, num_act)
            gram = MtWM + force_reg + self._regularization * np.eye(num_actuators)

            # Mᵀ W_τ² τ for each timestep
            Mt_W_tau = np.einsum("tji,tj->ti", M, tau * W_tau_sq)  # (T, num_act)

            # Batch solve
            try:
                Mt_W_tau_expanded = Mt_W_tau[:, :, np.newaxis]
                forces = np.linalg.solve(gram, Mt_W_tau_expanded)[:, :, 0]
            except np.linalg.LinAlgError:
                forces = np.zeros((num_timesteps, num_actuators))
                for t in range(num_timesteps):
                    forces[t], *_ = np.linalg.lstsq(gram[t], Mt_W_tau[t], rcond=None)

        else:  # FULLY_ACTUATED
            # Batch solve M @ f = τ
            try:
                tau_expanded = tau[:, :, np.newaxis]
                forces = np.linalg.solve(M, tau_expanded)[:, :, 0]
            except np.linalg.LinAlgError:
                forces = np.zeros((num_timesteps, num_actuators))
                for t in range(num_timesteps):
                    forces[t], *_ = np.linalg.lstsq(M[t], tau[t], rcond=None)

        # Residuals: τ - M @ f
        M_f = np.einsum("tij,tj->ti", M, forces)
        residuals = tau - M_f

        # Costs
        costs = np.sum((W_f * forces) ** 2, axis=1)

        return forces, residuals, costs
