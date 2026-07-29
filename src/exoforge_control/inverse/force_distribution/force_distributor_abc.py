# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Abstract Base Classes for Actuator Force Distribution.

Defines the interface for distributing torques to actuator forces across
ALL actuation scenarios:

    **Over-actuated** (num_actuators > num_dofs):
        Infinite solutions exist. Find minimum-norm forces achieving exact torques.
        τ can always be achieved exactly; optimization selects among solutions.

    **Fully-actuated** (num_actuators = num_dofs):
        Unique solution exists. Solve M @ f = τ directly.

    **Under-actuated** (num_actuators < num_dofs):
        No exact solution exists. Find forces minimizing torque error ||M @ f - τ||².
        Some torque components cannot be achieved.

Mathematical Background:
    The equation M @ f = τ maps actuator forces to joint torques.
    - M: (num_dofs, num_actuators) moment arm matrix
    - f: (num_actuators,) actuator forces
    - τ: (num_dofs,) required joint torques

    The generalized solution uses weighted least-squares:
        min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²

    Where:
        - W_f: Actuator weights (penalize large forces)
        - W_τ: Torque weights (prioritize certain DOFs)
        - λ: Relative importance of torque matching vs force minimization
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from exoforge_control.inverse.inverse_dynamics.inverse_dynamics_solver_abc import (
        InverseDynamicsResult,
    )


class ActuationCase(Enum):
    """Classification of actuation scenarios."""

    UNDER_ACTUATED = "under_actuated"  # num_actuators < num_dofs
    FULLY_ACTUATED = "fully_actuated"  # num_actuators == num_dofs
    OVER_ACTUATED = "over_actuated"  # num_actuators > num_dofs


def compute_torque_error_weight(
    num_actuators: int,
    num_dofs: int,
    expected_activation: float = 0.3,
    torque_tolerance: float | None = None,
    typical_torque: float | None = None,
    relative_torque_tolerance: float = 0.01,
) -> float:
    """
    Compute an appropriate torque error weight for balanced optimization.

    The under-actuated objective combines two terms:
        min ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²

    This function computes λ so both terms contribute roughly equally
    when the solution is at a "reasonable" operating point.

    The formula balances expected activation cost against torque error:
        λ ≈ (n_act × a_expected²) / (n_dof × τ_tolerance²)

    Args:
        num_actuators: Number of actuators.
        num_dofs: Number of DOFs.
        expected_activation: Expected average activation level (0-1).
            Default 0.3 assumes muscles typically operate at 30% capacity.
        torque_tolerance: Absolute torque tolerance per DOF (in torque units).
            Mutually exclusive with typical_torque.
        typical_torque: Typical torque magnitude in your system.
            Used with relative_torque_tolerance to compute absolute tolerance.
        relative_torque_tolerance: Acceptable relative torque error (default 1%).
            Only used if typical_torque is provided.

    Returns:
        Recommended torque_error_weight (λ).

    Example:
        >>> # For a jaw exo with Nm-scale torques
        >>> λ = compute_torque_error_weight(
        ...     num_actuators=4,
        ...     num_dofs=6,
        ...     typical_torque=5.0,  # ~5 Nm typical
        ...     relative_torque_tolerance=0.01,  # 1% error OK
        ... )
        >>> distributor = QuadraticProgramDistributor(torque_error_weight=λ)

        >>> # Or specify absolute tolerance
        >>> λ = compute_torque_error_weight(
        ...     num_actuators=4,
        ...     num_dofs=6,
        ...     torque_tolerance=0.05,  # 0.05 Nm error acceptable
        ... )
    """
    if torque_tolerance is None and typical_torque is None:
        raise ValueError("Specify either torque_tolerance or typical_torque")
    if torque_tolerance is not None and typical_torque is not None:
        raise ValueError("Specify only one of torque_tolerance or typical_torque")

    if typical_torque is not None:
        torque_tolerance = typical_torque * relative_torque_tolerance

    # At this point, torque_tolerance is guaranteed to be set
    assert torque_tolerance is not None

    # Expected activation cost: n_act × a²
    expected_activation_cost = num_actuators * expected_activation**2

    # Expected torque error at tolerance: n_dof × τ_tol²
    expected_torque_error = num_dofs * torque_tolerance**2

    # Balance: λ × torque_error ≈ activation_cost
    weight = expected_activation_cost / max(expected_torque_error, 1e-12)

    return weight


@dataclass(slots=True)
class ForceDistributionResult:
    """
    Result from force distribution.

    Supports both single-point and trajectory (batch) computations.

    Attributes:
        actuator_forces: Distributed actuator forces.
            Shape: (num_actuators,) or (num_timesteps, num_actuators).
        residual_torque: Torque error (τ_desired - τ_achieved = τ - M @ f).
            Shape: (num_dofs,) or (num_timesteps, num_dofs).
            Near-zero for over/fully-actuated; may be large for under-actuated.
        cost: Optimization cost value(s) (force norm component).
            Scalar or (num_timesteps,) array.
        feasible: Whether solution(s) satisfy all force constraints.
            Scalar bool or (num_timesteps,) bool array.
            Note: This reflects constraint satisfaction, NOT torque achievability.
        method: Distribution method used.
        actuation_case: Classification of the actuation scenario.
        iterations: Number of iterations (if iterative method).
            Scalar or (num_timesteps,) array.
    """

    actuator_forces: NDArray[np.floating]
    residual_torque: NDArray[np.floating]
    cost: float | NDArray[np.floating]
    feasible: bool | NDArray[np.bool_]
    method: str
    actuation_case: ActuationCase = ActuationCase.OVER_ACTUATED
    iterations: int | NDArray[np.intp] = 0
    torque_achievable_atol: float = (
        1e-2  # Absolute tolerance for torque achievability (Nm)
    )

    @property
    def num_actuators(self) -> int:
        """Number of actuators."""
        return self.actuator_forces.shape[-1]

    @property
    def num_dofs(self) -> int:
        """Number of degrees of freedom."""
        return self.residual_torque.shape[-1]

    @property
    def num_timesteps(self) -> int:
        """Number of timesteps (1 for single-point)."""
        if self.actuator_forces.ndim == 1:
            return 1
        return self.actuator_forces.shape[0]

    @property
    def is_trajectory(self) -> bool:
        """Whether result contains trajectory data."""
        return self.actuator_forces.ndim == 2

    @property
    def torque_error_norm(self) -> float | NDArray[np.floating]:
        """L2 norm of residual torque error."""
        if self.residual_torque.ndim == 1:
            return float(np.linalg.norm(self.residual_torque))
        return np.linalg.norm(self.residual_torque, axis=1)

    @property
    def torque_achievable(self) -> bool | NDArray[np.bool_]:
        """
        Whether the desired torque was achieved within tolerance.

        For over/fully-actuated systems, this should always be True
        (unless constraints prevent it). For under-actuated systems,
        this indicates whether the desired torque lies in the achievable
        subspace.

        Uses absolute threshold: ||residual|| < torque_achievable_atol
        """
        error_norm = self.torque_error_norm

        if isinstance(error_norm, float):
            return bool(error_norm < self.torque_achievable_atol)
        return error_norm < self.torque_achievable_atol

    def __getitem__(self, idx: int) -> ForceDistributionResult:
        """Index into trajectory result."""
        if not self.is_trajectory:
            if idx != 0:
                raise IndexError("Single-point result only supports index 0")
            return self

        cost_val = self.cost[idx] if isinstance(self.cost, np.ndarray) else self.cost
        feasible_val = (
            self.feasible[idx]
            if isinstance(self.feasible, np.ndarray)
            else self.feasible
        )
        iter_val = (
            self.iterations[idx]
            if isinstance(self.iterations, np.ndarray)
            else self.iterations
        )

        return ForceDistributionResult(
            actuator_forces=self.actuator_forces[idx],
            residual_torque=self.residual_torque[idx],
            cost=float(cost_val),
            feasible=bool(feasible_val),
            method=self.method,
            actuation_case=self.actuation_case,
            iterations=int(iter_val),
        )


@dataclass(slots=True, frozen=True)
class TorqueWeights:
    """
    DOF prioritization weights for under-actuated systems.

    When not all torques can be achieved, these weights determine
    which DOFs are prioritized. Higher weight = more important to match.

    Attributes:
        weights: Per-DOF weights (num_dofs,). Default is uniform.
        names: Optional DOF names for documentation.

    Example:
        >>> # Prioritize vertical force over rotation
        >>> torque_weights = TorqueWeights(
        ...     weights=np.array([10.0, 10.0, 1.0]),  # x, y, rotation
        ...     names=["force_x", "force_y", "moment_z"],
        ... )
    """

    weights: NDArray[np.floating]
    names: tuple[str, ...] | None = None

    @classmethod
    def uniform(cls, num_dofs: int) -> TorqueWeights:
        """Create uniform weights (all DOFs equally important)."""
        return cls(weights=np.ones(num_dofs))

    @classmethod
    def prioritize(
        cls,
        num_dofs: int,
        priority_indices: list[int],
        priority_weight: float = 10.0,
    ) -> TorqueWeights:
        """
        Create weights prioritizing specific DOFs.

        Args:
            num_dofs: Total number of DOFs.
            priority_indices: Indices of high-priority DOFs.
            priority_weight: Weight for priority DOFs (default 10x).

        Returns:
            TorqueWeights with specified priorities.
        """
        weights = np.ones(num_dofs)
        weights[priority_indices] = priority_weight
        return cls(weights=weights)

    @classmethod
    def from_names(
        cls,
        dof_names: list[str] | tuple[str, ...],
        weight_map: dict[str, float],
        default_weight: float = 1.0,
    ) -> TorqueWeights:
        """
        Create weights by DOF name for safe, explicit specification.

        Args:
            dof_names: Ordered list of DOF names (defines the mapping).
                Must match the DOF ordering in your moment matrix.
            weight_map: Dict mapping DOF names to weights.
                DOFs not in the map get default_weight.
            default_weight: Weight for DOFs not in weight_map.

        Returns:
            TorqueWeights with names set for documentation.

        Raises:
            ValueError: If weight_map contains unknown DOF names.

        Example:
            >>> # Given DOF ordering from your system
            >>> dof_names = ["hip_flexion", "knee_flexion", "ankle_flexion"]
            >>>
            >>> # Prioritize knee tracking
            >>> weights = TorqueWeights.from_names(
            ...     dof_names=dof_names,
            ...     weight_map={"knee_flexion": 10.0},
            ...     default_weight=1.0,
            ... )
            >>> # Result: weights=[1.0, 10.0, 1.0] with names stored
        """
        dof_names_tuple = tuple(dof_names)
        dof_set = set(dof_names_tuple)

        # Validate all keys in weight_map exist in dof_names
        unknown = set(weight_map.keys()) - dof_set
        if unknown:
            raise ValueError(
                f"Unknown DOF names in weight_map: {unknown}. "
                f"Valid names: {dof_names_tuple}"
            )

        weights = np.array(
            [weight_map.get(name, default_weight) for name in dof_names_tuple],
            dtype=np.float64,
        )

        return cls(weights=weights, names=dof_names_tuple)

    def validate(self, num_dofs: int, dof_names: list[str] | None = None) -> None:
        """
        Validate weight dimensions and optionally DOF names.

        Args:
            num_dofs: Expected number of DOFs.
            dof_names: If provided, validates that stored names match.

        Raises:
            ValueError: If dimensions or names don't match.
        """
        if len(self.weights) != num_dofs:
            raise ValueError(
                f"Torque weights length ({len(self.weights)}) != num_dofs ({num_dofs})"
            )

        if dof_names is not None and self.names is not None:
            if tuple(dof_names) != self.names:
                raise ValueError(
                    f"DOF names mismatch.\n"
                    f"  Expected: {tuple(dof_names)}\n"
                    f"  Got: {self.names}"
                )

    @classmethod
    def from_result(
        cls,
        result: InverseDynamicsResult,
        weight_map: dict[str, float],
        default_weight: float = 1.0,
    ) -> TorqueWeights:
        """
        Create weights from an InverseDynamicsResult for safe DOF targeting.

        This is the most convenient and safest way to create TorqueWeights,
        as it automatically uses the DOF names from the inverse dynamics result,
        ensuring correct alignment with the moment matrix.

        Args:
            result: InverseDynamicsResult containing dof_names.
            weight_map: Dict mapping DOF names to weights.
                DOFs not in the map get default_weight.
            default_weight: Weight for DOFs not in weight_map.

        Returns:
            TorqueWeights with names from the result.

        Raises:
            ValueError: If weight_map contains unknown DOF names.

        Example:
            >>> solver = MuJoCoInverseDynamicsSolver(model, data)
            >>> result = solver.compute_required_joint_torques(q, qvel, qacc)
            >>>
            >>> # Create weights - automatically uses correct DOF ordering
            >>> weights = TorqueWeights.from_result(
            ...     result,
            ...     weight_map={"knee_flexion": 10.0, "hip_flexion": 5.0},
            ... )
            >>>
            >>> # Distribute forces with weighted DOF prioritization
            >>> dist_result = distributor.distribute(
            ...     result.joint_torques,
            ...     result.actuator_moment_matrix,
            ...     torque_weights=weights,
            ... )
        """
        return cls.from_names(
            dof_names=result.dof_names,
            weight_map=weight_map,
            default_weight=default_weight,
        )

    def validate_against_result(self, result: InverseDynamicsResult) -> None:
        """
        Validate that weights are compatible with an InverseDynamicsResult.

        Args:
            result: InverseDynamicsResult to validate against.

        Raises:
            ValueError: If dimensions or names don't match.
        """
        self.validate(num_dofs=result.num_dofs, dof_names=result.dof_names)


@dataclass(slots=True, frozen=True)
class ActuatorConstraints:
    """
    Constraints for actuator force distribution.

    Attributes:
        force_min: Minimum force limits (num_actuators,).
            Use 0.0 for muscles (can only pull).
        force_max: Maximum force limits (num_actuators,).
            Typically max isometric force for muscles.
        weights: Actuator weights for optimization (num_actuators,).
            Higher weight = more penalty = less preferred.
            Use 1/f_max for effort-normalized optimization.
    """

    force_min: NDArray[np.floating] | None = None
    force_max: NDArray[np.floating] | None = None
    weights: NDArray[np.floating] | None = None

    @property
    def has_bounds(self) -> bool:
        """Whether any force bounds are specified."""
        return self.force_min is not None or self.force_max is not None

    @property
    def num_actuators(self) -> int | None:
        """Number of actuators (if constraints are set)."""
        if self.force_min is not None:
            return len(self.force_min)
        if self.force_max is not None:
            return len(self.force_max)
        if self.weights is not None:
            return len(self.weights)
        return None

    def validate(self, num_actuators: int) -> None:
        """Validate constraint dimensions."""
        if self.force_min is not None and len(self.force_min) != num_actuators:
            raise ValueError(
                f"force_min length ({len(self.force_min)}) != num_actuators ({num_actuators})"
            )
        if self.force_max is not None and len(self.force_max) != num_actuators:
            raise ValueError(
                f"force_max length ({len(self.force_max)}) != num_actuators ({num_actuators})"
            )
        if self.weights is not None and len(self.weights) != num_actuators:
            raise ValueError(
                f"weights length ({len(self.weights)}) != num_actuators ({num_actuators})"
            )

    @classmethod
    def for_muscles(
        cls,
        max_forces: NDArray[np.floating],
        normalize_by_capacity: bool = True,
    ) -> ActuatorConstraints:
        """
        Create constraints for muscle-like actuators.

        NOTE: MuJoCo muscle actuators produce NEGATIVE force when activated:
            force = gain * activation + bias, where gain < 0
        So we bound forces to [-f_max, 0] instead of [0, f_max].

        Args:
            max_forces: Maximum isometric force magnitude for each muscle.
            normalize_by_capacity: If True, use 1/f_max as weights
                (minimizes sum of squared activations).

        Returns:
            Configured ActuatorConstraints with negative force bounds.
        """
        weights = 1.0 / max_forces if normalize_by_capacity else None
        return cls(
            force_min=-max_forces.copy(),  # Negative (muscle pulling)
            force_max=np.zeros_like(max_forces),  # Zero (can't push)
            weights=weights,
        )


class ForceDistributor(ABC):
    """
    Abstract base class for actuator force distributors.

    Solves the force distribution problem for ANY actuation scenario:

        Over-actuated (redundant):
            minimize ||W_f @ f||²
            subject to: M @ f = τ
                        f_min ≤ f ≤ f_max

        Under-actuated:
            minimize ||W_f @ f||² + λ||W_τ @ (M @ f - τ)||²
            subject to: f_min ≤ f ≤ f_max

    Supports both single-point and trajectory (batch) computations.

    Subclasses implement specific optimization strategies:
        - PseudoInverseDistributor: Unconstrained closed-form (fastest)
        - QuadraticProgramDistributor: Constrained QP (handles bounds)
        - StaticOptimizationDistributor: Muscle-specific criteria
    """

    @abstractmethod
    def distribute(
        self,
        required_torques: NDArray[np.floating],
        moment_matrix: NDArray[np.floating],
        constraints: ActuatorConstraints | None = None,
        torque_weights: TorqueWeights | None = None,
    ) -> ForceDistributionResult:
        """
        Distribute required torques to actuator forces.

        Supports both single-point and trajectory inputs.

        Args:
            required_torques: Desired joint torques.
                Shape: (num_dofs,) or (num_timesteps, num_dofs).
            moment_matrix: Actuator moment arm matrix M where τ = M @ f.
                Shape: (num_dofs, num_actuators) or
                       (num_timesteps, num_dofs, num_actuators).
            constraints: Optional actuator constraints (bounds, weights).
            torque_weights: Optional DOF prioritization for under-actuated case.

        Returns:
            ForceDistributionResult with actuator forces and diagnostics.
        """
        pass

    @property
    @abstractmethod
    def method_name(self) -> str:
        """Name of the distribution method."""
        pass

    @property
    def supports_constraints(self) -> bool:
        """Whether this distributor supports force constraints."""
        return False

    @staticmethod
    def analyze_inputs(
        required_torques: NDArray[np.floating],
        moment_matrix: NDArray[np.floating],
    ) -> tuple[int, int, bool, ActuationCase]:
        """
        Analyze and validate input dimensions.

        Args:
            required_torques: Required joint torques.
            moment_matrix: Actuator moment arm matrix.

        Returns:
            Tuple of (num_dofs, num_actuators, is_trajectory, actuation_case).

        Raises:
            ValueError: If dimensions are inconsistent.
        """
        tau_ndim = required_torques.ndim
        M_ndim = moment_matrix.ndim

        if tau_ndim == 1 and M_ndim == 2:
            # Single-point
            num_dofs = len(required_torques)
            num_actuators = moment_matrix.shape[1]
            is_trajectory = False
            if moment_matrix.shape[0] != num_dofs:
                raise ValueError(
                    f"Moment matrix rows ({moment_matrix.shape[0]}) must match "
                    f"num_dofs ({num_dofs})"
                )

        elif tau_ndim == 2 and M_ndim == 2:
            # Trajectory with constant moment matrix
            num_dofs = required_torques.shape[1]
            num_actuators = moment_matrix.shape[1]
            is_trajectory = True
            if moment_matrix.shape[0] != num_dofs:
                raise ValueError(
                    f"Moment matrix rows ({moment_matrix.shape[0]}) must match "
                    f"num_dofs ({num_dofs})"
                )

        elif tau_ndim == 2 and M_ndim == 3:
            # Trajectory with time-varying moment matrix
            num_timesteps, num_dofs = required_torques.shape
            is_trajectory = True
            if moment_matrix.shape[0] != num_timesteps:
                raise ValueError(
                    f"Moment matrix timesteps ({moment_matrix.shape[0]}) must match "
                    f"torque timesteps ({num_timesteps})"
                )
            if moment_matrix.shape[1] != num_dofs:
                raise ValueError(
                    f"Moment matrix rows ({moment_matrix.shape[1]}) must match "
                    f"num_dofs ({num_dofs})"
                )
            num_actuators = moment_matrix.shape[2]

        else:
            raise ValueError(
                f"Invalid input shapes: required_torques.ndim={tau_ndim}, "
                f"moment_matrix.ndim={M_ndim}. Expected (n,)+(n,m) or (T,n)+(n,m) "
                f"or (T,n)+(T,n,m)"
            )

        # Classify actuation case
        if num_actuators < num_dofs:
            actuation_case = ActuationCase.UNDER_ACTUATED
        elif num_actuators == num_dofs:
            actuation_case = ActuationCase.FULLY_ACTUATED
        else:
            actuation_case = ActuationCase.OVER_ACTUATED

        return num_dofs, num_actuators, is_trajectory, actuation_case


# =============================================================================
# Utility Functions
# =============================================================================


def extract_muscle_forces(model: MjModel) -> NDArray[np.floating]:
    """Extract maximum isometric forces from muscle actuators in a MuJoCo model.

    For muscle actuators (dyntype=mjDYN_MUSCLE), extracts the max isometric
    force from gainprm[2]. For non-muscle actuators, returns the gain from
    gainprm[0] or 1.0 as default.

    Args:
        model: MuJoCo model with actuators.

    Returns:
        Array of maximum isometric forces for all actuators (nu,).
        For muscle actuators: max isometric force from gainprm[2].
        For non-muscle actuators: gain from gainprm[0] or 1.0.

    Raises:
        TypeError: If model is not a valid MuJoCo model.

    Example:
        >>> model = mujoco.MjModel.from_xml_path("jaw_model_rigid.xml")
        >>> max_forces = extract_muscle_forces(model)
        >>> print(f"Found {len(max_forces)} actuators")
        >>> print(f"Max forces: {max_forces}")

        >>> # Use with StaticOptimizationDistributor
        >>> config = TrajectoryReproductionConfig(
        ...     distributor_type=DistributorType.STATIC_OPTIMIZATION,
        ...     max_isometric_forces=extract_muscle_forces(model),
        ... )

    Notes:
        MuJoCo muscle actuator parameters in gainprm (for mjDYN_MUSCLE):
        - gainprm[0]: range (normalized operating range multiplier)
        - gainprm[1]: lmin (minimum normalized fiber length)
        - gainprm[2]: force (max isometric force in Newtons)
        - gainprm[3]: vmax (maximum contraction velocity)
        - gainprm[4]: fpmax (maximum eccentric force multiplier)
        - gainprm[5]: fvmax (maximum concentric force multiplier)

        The actual force production depends on muscle length and velocity,
        scaled by the max isometric force (gainprm[2]).
    """
    try:
        import mujoco
    except ImportError as e:
        raise ImportError("MuJoCo is required for extract_muscle_forces()") from e

    # Validate input
    if not hasattr(model, "nu") or not hasattr(model, "actuator_dyntype"):
        raise TypeError("Expected a MuJoCo MjModel object")

    num_actuators = model.nu
    if num_actuators == 0:
        return np.array([], dtype=np.float64)

    # Extract forces from gainprm
    max_forces = np.zeros(num_actuators, dtype=np.float64)

    for i in range(num_actuators):
        # Check if this is a muscle actuator (dyntype == mjDYN_MUSCLE = 4)
        is_muscle = model.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_MUSCLE

        if is_muscle:
            # For muscles, gainprm[2] is the max isometric force
            max_forces[i] = model.actuator_gainprm[i, 2]
        else:
            # For non-muscles, use gain from gainprm[0] or default to 1.0
            gain = model.actuator_gainprm[i, 0]
            max_forces[i] = gain if gain > 0 else 1.0

    return max_forces


def get_muscle_actuator_names(model: MjModel) -> list[str]:
    """Get names of all muscle actuators in the model.

    Args:
        model: MuJoCo model.

    Returns:
        List of muscle actuator names.

    Example:
        >>> model = mujoco.MjModel.from_xml_path("jaw_model_rigid.xml")
        >>> muscles = get_muscle_actuator_names(model)
        >>> print(f"Found {len(muscles)} muscles: {muscles[:3]}...")
    """
    try:
        import mujoco
    except ImportError as e:
        raise ImportError("MuJoCo is required for get_muscle_actuator_names()") from e

    muscle_names = []
    for i in range(model.nu):
        if model.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_MUSCLE:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if name:
                muscle_names.append(name)
    return muscle_names


def get_actuator_names(model: MjModel) -> list[str]:
    """Get names of all actuators in the model.

    Args:
        model: MuJoCo model.

    Returns:
        List of all actuator names.

    Example:
        >>> model = mujoco.MjModel.from_xml_path("robot.xml")
        >>> actuators = get_actuator_names(model)
        >>> print(f"Found {len(actuators)} actuators")
    """
    try:
        import mujoco
    except ImportError as e:
        raise ImportError("MuJoCo is required for get_actuator_names()") from e

    names = []
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        names.append(name if name else f"actuator_{i}")
    return names


@dataclass(slots=True)
class MuscleFeasibilityResult:
    """Result of muscle feasibility analysis.

    Muscles can only pull (produce negative forces in MuJoCo convention).
    This result indicates whether a given torque can be achieved with
    unidirectional (pull-only) actuators.

    Attributes:
        feasible: True if all required torques can be achieved.
        infeasible_dofs: Indices of DOFs where required torque direction
            cannot be achieved with available muscles.
        infeasible_dof_names: Names of infeasible DOFs (if available).
        achievable_torque_bounds: (min, max) achievable torque per DOF
            given muscle force bounds. Shape: (num_dofs, 2).
        required_torque: The torque that was checked.
        torque_deficit: How much torque is missing per DOF.
            Positive = need more positive torque than achievable.
            Negative = need more negative torque than achievable.
    """

    feasible: bool
    infeasible_dofs: NDArray[np.intp]
    infeasible_dof_names: list[str]
    achievable_torque_bounds: NDArray[np.floating]  # (num_dofs, 2)
    required_torque: NDArray[np.floating]
    torque_deficit: NDArray[np.floating]

    @property
    def num_infeasible(self) -> int:
        """Number of infeasible DOFs."""
        return len(self.infeasible_dofs)

    def summary(self) -> str:
        """Human-readable summary of feasibility."""
        if self.feasible:
            return "All required torques are achievable with pull-only muscles."

        lines = [
            f"Torque infeasible for {self.num_infeasible} DOF(s):",
        ]
        for dof_idx, dof_name in zip(self.infeasible_dofs, self.infeasible_dof_names):
            deficit = self.torque_deficit[dof_idx]
            bounds = self.achievable_torque_bounds[dof_idx]
            required = self.required_torque[dof_idx]
            lines.append(
                f"  {dof_name} (DOF {dof_idx}): "
                f"required={required:.3f}, achievable=[{bounds[0]:.3f}, {bounds[1]:.3f}], "
                f"deficit={deficit:.3f}"
            )
        return "\n".join(lines)


def check_muscle_feasibility(
    required_torque: NDArray[np.floating],
    moment_matrix: NDArray[np.floating],
    max_forces: NDArray[np.floating],
    dof_names: list[str] | None = None,
    tolerance: float = 1e-6,
) -> MuscleFeasibilityResult:
    """
    Check if required torque is achievable with pull-only muscle actuators.

    Muscles can only produce force in one direction (pulling). This function
    determines whether a given required torque lies within the achievable
    torque space defined by the moment arm matrix and force bounds.

    The achievable torque for each DOF is:
        τ_min[j] = Σ_i min(M[j,i] * f_min[i], M[j,i] * f_max[i])
        τ_max[j] = Σ_i max(M[j,i] * f_min[i], M[j,i] * f_max[i])

    For muscles: f ∈ [-f_max, 0] (can only pull, not push).

    Args:
        required_torque: Required joint torques (num_dofs,).
        moment_matrix: Actuator moment arm matrix (num_dofs, num_actuators).
        max_forces: Maximum isometric force for each actuator (num_actuators,).
        dof_names: Optional names for DOFs (for reporting).
        tolerance: Numerical tolerance for feasibility check.

    Returns:
        MuscleFeasibilityResult with feasibility analysis.

    Example:
        >>> # Check if a configuration is muscle-feasible
        >>> result = check_muscle_feasibility(
        ...     required_torque=id_result.joint_torques,
        ...     moment_matrix=id_result.actuator_moment_matrix,
        ...     max_forces=extract_muscle_forces(model),
        ...     dof_names=id_result.dof_names,
        ... )
        >>> if not result.feasible:
        ...     print(result.summary())
        ...     # Handle infeasible case (e.g., modify trajectory)
    """
    required_torque = np.asarray(required_torque, dtype=np.float64)
    moment_matrix = np.asarray(moment_matrix, dtype=np.float64)
    max_forces = np.asarray(max_forces, dtype=np.float64)

    num_dofs = moment_matrix.shape[0]
    num_actuators = moment_matrix.shape[1]

    if len(required_torque) != num_dofs:
        raise ValueError(
            f"required_torque length ({len(required_torque)}) != "
            f"moment_matrix rows ({num_dofs})"
        )
    if len(max_forces) != num_actuators:
        raise ValueError(
            f"max_forces length ({len(max_forces)}) != "
            f"moment_matrix columns ({num_actuators})"
        )

    # For muscles: force bounds are [-f_max, 0] (pulling only)
    f_min = -max_forces  # Maximum pulling force (negative)
    f_max = np.zeros_like(max_forces)  # Cannot push (zero)

    # Compute achievable torque bounds for each DOF
    # For each DOF j: τ[j] = Σ_i M[j,i] * f[i]
    # With f[i] ∈ [f_min[i], f_max[i]], the achievable τ[j] is:
    #   τ_min[j] = Σ_i min(M[j,i]*f_min[i], M[j,i]*f_max[i])
    #   τ_max[j] = Σ_i max(M[j,i]*f_min[i], M[j,i]*f_max[i])

    achievable_bounds = np.zeros((num_dofs, 2), dtype=np.float64)

    for j in range(num_dofs):
        # Contribution from each actuator
        contrib_at_fmin = moment_matrix[j, :] * f_min  # M[j,:] * (-f_max)
        contrib_at_fmax = moment_matrix[j, :] * f_max  # M[j,:] * 0 = 0

        # Min/max across the two endpoints for each actuator
        contrib_min = np.minimum(contrib_at_fmin, contrib_at_fmax)
        contrib_max = np.maximum(contrib_at_fmin, contrib_at_fmax)

        achievable_bounds[j, 0] = np.sum(contrib_min)  # τ_min
        achievable_bounds[j, 1] = np.sum(contrib_max)  # τ_max

    # Check feasibility: required_torque ∈ [τ_min, τ_max] for each DOF
    tau_min = achievable_bounds[:, 0]
    tau_max = achievable_bounds[:, 1]

    below_min = required_torque < tau_min - tolerance
    above_max = required_torque > tau_max + tolerance
    infeasible_mask = below_min | above_max

    infeasible_dofs = np.where(infeasible_mask)[0]

    # Compute torque deficit (how much we're short by)
    deficit = np.zeros(num_dofs, dtype=np.float64)
    deficit[below_min] = required_torque[below_min] - tau_min[below_min]
    deficit[above_max] = required_torque[above_max] - tau_max[above_max]

    # Get DOF names
    if dof_names is None:
        dof_names = [f"dof_{i}" for i in range(num_dofs)]
    infeasible_names = [dof_names[i] for i in infeasible_dofs]

    return MuscleFeasibilityResult(
        feasible=len(infeasible_dofs) == 0,
        infeasible_dofs=infeasible_dofs,
        infeasible_dof_names=infeasible_names,
        achievable_torque_bounds=achievable_bounds,
        required_torque=required_torque,
        torque_deficit=deficit,
    )


def check_muscle_feasibility_trajectory(
    required_torques: NDArray[np.floating],
    moment_matrices: NDArray[np.floating],
    max_forces: NDArray[np.floating],
    dof_names: list[str] | None = None,
    tolerance: float = 1e-6,
) -> list[MuscleFeasibilityResult]:
    """
    Check muscle feasibility for an entire trajectory.

    Args:
        required_torques: Required torques (num_timesteps, num_dofs).
        moment_matrices: Moment matrices (num_timesteps, num_dofs, num_actuators)
            or (num_dofs, num_actuators) if constant.
        max_forces: Maximum forces (num_actuators,).
        dof_names: Optional DOF names.
        tolerance: Numerical tolerance.

    Returns:
        List of MuscleFeasibilityResult for each timestep.
    """
    required_torques = np.asarray(required_torques)
    moment_matrices = np.asarray(moment_matrices)

    num_timesteps = required_torques.shape[0]

    # Handle constant moment matrix
    if moment_matrices.ndim == 2:
        moment_matrices = np.broadcast_to(
            moment_matrices, (num_timesteps, *moment_matrices.shape)
        )

    results = []
    for t in range(num_timesteps):
        result = check_muscle_feasibility(
            required_torque=required_torques[t],
            moment_matrix=moment_matrices[t],
            max_forces=max_forces,
            dof_names=dof_names,
            tolerance=tolerance,
        )
        results.append(result)

    return results


# Type hint for MjModel (imported conditionally)
if TYPE_CHECKING:
    from mujoco import MjModel
