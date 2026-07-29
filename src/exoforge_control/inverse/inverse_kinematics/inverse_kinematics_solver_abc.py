# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Abstract Base Class for Inverse Kinematics Solvers.

This module defines the interface for IK solvers and provides simulator-independent
algorithm implementations (DLS, SDLS, SVD_SMOOTH) that can be used by any physics
backend. It supports both position-level IK (finding joint angles for target poses)
and differential IK (computing joint velocities/accelerations from Cartesian rates).

Module Contents:
    - :class:`IKAlgorithm`: Enum of available IK algorithms
    - :class:`JointType`: Enum of supported joint types with DOF info
    - :class:`IKConfig`: Configuration dataclass with algorithm parameters
    - :class:`IKResult`: Result dataclass with positions, errors, and optional velocities
    - :class:`InverseKinematicsSolver`: Abstract base class for IK solvers
    - :func:`joint_centering_objective`: Null-space objective factory

Architecture:
    The base class implements the full iterative IK algorithms (DLS, SDLS,
    SVD_SMOOTH) with line search and best-tracking. Subclasses only need to
    implement physics-backend-specific methods for:

    - Forward kinematics computation (``_forward_kinematics``)
    - Jacobian computation (``_compute_jacobians``)
    - Jacobian derivative computation (``_compute_jacobian_derivatives``)
    - Quaternion integration (``_integrate_position``)
    - Joint limit enforcement (``_apply_joint_limits``)

Position-Level IK:
    Solves for joint positions given Cartesian target positions/orientations.
    To solve for position without orientation constraints, either:

    1. Don't provide orientation when creating IKTarget::

           target = IKTarget.from_site_name(model, "ee", [0.3, 0.1, 0.5])

    2. Set orientation_weight=0.0 to disable orientation even if provided.

Differential IK (Velocity/Acceleration Level):
    When an IKTarget contains velocity/acceleration data, the solver automatically
    computes joint velocities and/or accelerations using:

    - **Velocity IK**: q̇ = J⁺ẋ (pseudoinverse of Jacobian times Cartesian velocity)
    - **Acceleration IK**: q̈ = J⁺(ẍ - J̇q̇) (accounts for Jacobian time-derivative)

    To use differential IK, create a target with velocity/acceleration data::

        target = IKTarget.from_site_name(model, "ee", positions)
        target_with_vel = target.with_velocities(linear=velocities)
        target_with_acc = target_with_vel.with_accelerations(linear=accelerations)
        result = solver.solve(target_with_acc)
        # result.joint_velocities and result.joint_accelerations are populated

    The same regularization algorithm (DLS, SDLS, SVD_SMOOTH) is used for both
    position-level and velocity/acceleration-level IK.

Joint Type Support:
    - **Hinge** (revolute): 1 qpos (angle), 1 qvel (angular velocity)
    - **Slide** (prismatic): 1 qpos (position), 1 qvel (linear velocity)
    - **Ball** (spherical): 4 qpos (quaternion), 3 qvel (angular velocity)
    - **Free** (6-DOF): 7 qpos (pos + quat), 6 qvel (lin + ang velocity)

Note:
    - Free joints have NO limits enforced (position or orientation).
    - Ball joints use cone limits (half-angle constraint) when limited.
    - Quaternion joints (ball, free) require proper integration via
      ``_integrate_position`` to maintain unit norm.

Warning:
    **L-BFGS-B with ball/free joints**: The L-BFGS-B algorithm has fundamental
    limitations when used with quaternion-based joints (ball, free). Quaternions
    live on the 3-sphere S³, a non-Euclidean manifold, but L-BFGS-B assumes
    flat Euclidean parameter space. The current implementation uses projection
    (normalization) as a workaround, but this degrades convergence properties.

    For ball/free joints, prefer DLS, SDLS, or SVD_SMOOTH which work correctly
    in velocity space. If you must use L-BFGS-B with quaternion joints, expect
    reduced accuracy (typically 5-10cm position error vs <1mm for iterative methods).

Example:
    >>> from exoforge_control.inverse.inverse_kinematics import (
    ...     MuJoCoIKSolver, IKTarget, IKConfig
    ... )
    >>>
    >>> # Position-only IK
    >>> solver = MuJoCoIKSolver(model, data, config=IKConfig.fast())
    >>> target = IKTarget.from_site_name(model, "end_effector", [0.3, 0.1, 0.5])
    >>> result = solver.solve(target)
    >>>
    >>> # Differential IK with velocity and acceleration
    >>> target_with_derivs = target.with_velocities(
    ...     linear=velocities
    ... ).with_accelerations(linear=accelerations)
    >>> result = solver.solve(target_with_derivs)
    >>> print(result.joint_velocities.shape)   # (num_dofs,)
    >>> print(result.joint_accelerations.shape)  # (num_dofs,)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from exoforge_control.inverse.inverse_kinematics.ik_target import (
    IKTarget,
    MultiIKTarget,
    TargetType,
)

# =============================================================================
# Enums
# =============================================================================


class IKAlgorithm(Enum):
    """Available IK algorithms.

    All algorithms are simulator-independent and work with any backend
    that provides Jacobian computation.

    Attributes:
        DLS: Damped Least-Squares - fastest, uses global damping λ.
            dq = J^T(JJ^T + λI)^{-1}e
        SDLS: Selectively Damped Least-Squares - adaptive per-singular-value damping.
            Analyzes each singular direction independently for better singularity handling.
        SVD_SMOOTH: Smooth Truncated SVD - C² continuous activation function.
            Best compromise of stability and accuracy near singularities.
        LBFGSB: L-BFGS-B optimizer - most accurate with explicit joint limits.
            Uses projection step to maintain quaternion normalization for ball/free joints.
    """

    DLS = auto()
    SDLS = auto()
    SVD_SMOOTH = auto()
    LBFGSB = auto()


class JointType(Enum):
    """Joint types with their DOF characteristics.

    Attributes:
        HINGE: Revolute joint - 1 qpos (angle), 1 qvel (angular velocity)
        SLIDE: Prismatic joint - 1 qpos (position), 1 qvel (linear velocity)
        BALL: Spherical joint - 4 qpos (quaternion), 3 qvel (angular velocity)
        FREE: 6-DOF joint - 7 qpos (pos + quat), 6 qvel (lin + ang velocity)
    """

    HINGE = auto()
    SLIDE = auto()
    BALL = auto()
    FREE = auto()

    @property
    def num_qpos(self) -> int:
        """Number of position coordinates for this joint type."""
        return {
            JointType.HINGE: 1,
            JointType.SLIDE: 1,
            JointType.BALL: 4,
            JointType.FREE: 7,
        }[self]

    @property
    def num_qvel(self) -> int:
        """Number of velocity coordinates for this joint type."""
        return {
            JointType.HINGE: 1,
            JointType.SLIDE: 1,
            JointType.BALL: 3,
            JointType.FREE: 6,
        }[self]

    @property
    def has_quaternion(self) -> bool:
        """Whether this joint type uses quaternion representation."""
        return self in (JointType.BALL, JointType.FREE)


# =============================================================================
# Type Aliases
# =============================================================================

# Null-space objective: takes qpos (velocity-space coords), returns (cost, gradient)
NullSpaceObjective = Callable[[np.ndarray], Tuple[float, np.ndarray]]


# =============================================================================
# IK Configuration Dataclass
# =============================================================================


@dataclass
class IKConfig:
    """Configuration for inverse kinematics solver.

    Groups all algorithm parameters for cleaner API and easier serialization.
    Null-space objective is intentionally excluded as it typically requires
    runtime-dependent references (model, data).

    Attributes:
        algorithm: IK algorithm to use (DLS, SDLS, SVD_SMOOTH, or LBFGSB).
        max_iterations: Maximum iterations per solve.
        tolerance: Position error tolerance for convergence (meters).
        orientation_tolerance: Orientation error tolerance (radians).
        damping: Damping factor λ for DLS algorithm.
        svd_threshold: Activation threshold δ for SVD_SMOOTH.
        svd_transition_width: Transition width h for smooth activation.
            Defaults to svd_threshold / 2 if None.
        sdls_max_step: Maximum step size per iteration for SDLS.
        sdls_ratio_threshold: N/M ratio threshold for SDLS adaptive damping.
        step_scale: Joint update scale factor (manual mode).
        line_search: Enable automatic line search to prevent overshooting.
            When True, tries multiple step sizes and picks the one that
            reduces error most. When False, uses step_scale directly.
        line_search_alphas: Step size multipliers to try during line search.
        track_best: Track best solution during iteration and return it if
            final solution is worse (prevents oscillation away from optimum).
        position_orientation_ratio: Weight ratio position:orientation.
        null_space_scale: Scale factor for null-space component.

    Example:
        >>> # Use default DLS config
        >>> solver = MuJoCoIKSolver(model, data, config=IKConfig())
        >>>
        >>> # Use fast preset
        >>> solver = MuJoCoIKSolver(model, data, config=IKConfig.fast())
        >>>
        >>> # Custom config with manual step control
        >>> config = IKConfig(line_search=False, step_scale=0.5)
        >>> solver = MuJoCoIKSolver(model, data, config=config)
    """

    # Algorithm selection
    algorithm: IKAlgorithm = IKAlgorithm.DLS

    # Convergence criteria
    max_iterations: int = 100
    tolerance: float = 1e-4
    orientation_tolerance: float = 1e-3

    # DLS parameters
    damping: float = 1e-4

    # SVD_SMOOTH parameters
    svd_threshold: float = 1e-3
    svd_transition_width: Optional[float] = None

    # SDLS parameters
    sdls_max_step: float = 0.5
    sdls_ratio_threshold: float = 1.0

    # Step control
    step_scale: float = 1.0
    line_search: bool = True
    line_search_alphas: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.1)
    track_best: bool = True
    position_orientation_ratio: float = 1.0

    # Null-space optimization
    null_space_scale: float = 0.1

    def __post_init__(self) -> None:
        """Compute derived values and validate."""
        if self.svd_transition_width is None:
            object.__setattr__(self, "svd_transition_width", self.svd_threshold / 2.0)

    @classmethod
    def fast(cls) -> IKConfig:
        """Preset for speed: DLS with relaxed tolerance."""
        return cls(algorithm=IKAlgorithm.DLS, tolerance=1e-3, max_iterations=50)

    @classmethod
    def accurate(cls) -> IKConfig:
        """Preset for accuracy: L-BFGS-B with tight tolerance."""
        return cls(algorithm=IKAlgorithm.LBFGSB, tolerance=1e-4, max_iterations=500)

    @classmethod
    def robust(cls) -> IKConfig:
        """Preset for singularity handling: SVD_SMOOTH."""
        return cls(algorithm=IKAlgorithm.SVD_SMOOTH, tolerance=1e-4)


# =============================================================================
# Smooth Activation Functions for SVD_SMOOTH
# =============================================================================


def _quintic_smooth_step(x: np.ndarray) -> np.ndarray:
    """Quintic polynomial smooth step: 6x⁵ - 15x⁴ + 10x³.

    Maps [0, 1] → [0, 1] with zero first and second derivatives at boundaries,
    providing C² continuity. Vectorized for efficiency.

    Args:
        x: Input values. Values outside [0, 1] are clamped.

    Returns:
        Smoothly interpolated values with C² continuity.
    """
    x = np.clip(x, 0.0, 1.0)
    x2 = x * x
    x3 = x2 * x
    return x3 * (6.0 * x2 - 15.0 * x + 10.0)


def _smooth_activation(
    singular_values: np.ndarray,
    threshold: float,
    transition_width: float,
) -> np.ndarray:
    """Compute smooth activation weights for singular values.

    Uses quintic polynomial for C² continuous transition:
    - a(σ) = 0           if σ < threshold - transition_width
    - a(σ) = smooth(Δ)   if threshold - transition_width ≤ σ ≤ threshold
    - a(σ) = 1           if σ > threshold

    where Δ = (σ - threshold + transition_width) / transition_width

    Args:
        singular_values: Array of singular values.
        threshold: Activation threshold δ.
        transition_width: Width of smooth transition region h.

    Returns:
        Activation weights in [0, 1] for each singular value.
    """
    lower = threshold - transition_width
    upper = threshold

    activations = np.ones_like(singular_values)
    below_lower = singular_values < lower
    in_transition = (singular_values >= lower) & (singular_values <= upper)

    activations[below_lower] = 0.0

    if np.any(in_transition):
        delta = (singular_values[in_transition] - lower) / transition_width
        activations[in_transition] = _quintic_smooth_step(delta)

    return activations


# =============================================================================
# Null-Space Objective Utilities
# =============================================================================


def joint_centering_objective(
    q_center: np.ndarray, weights: Optional[np.ndarray] = None
) -> NullSpaceObjective:
    """Create null-space objective that pulls joints toward center of range.

    Use to avoid joint limits and maintain manipulability in redundant systems.
    Works with velocity-space DOFs, so for ball/free joints, provide center
    values and weights in velocity coordinates (3 for ball, 6 for free).

    Cost = 0.5 * Σ wᵢ(qᵢ - qᵢ_center)²
    Gradient = w ⊙ (q - q_center)

    Args:
        q_center: Center of joint range in velocity-space coordinates.
            For hinge/slide: (q_min + q_max) / 2
            For ball/free: typically zeros (neutral orientation/position)
        weights: Per-DOF weights in velocity space. Default uniform.

    Returns:
        Callable null-space objective function: (q) -> (cost, gradient).

    Example:
        >>> # For hinge/slide joints only:
        >>> q_center = (solver.joint_limits_lower + solver.joint_limits_upper) / 2
        >>> objective = joint_centering_objective(q_center)
        >>> solver.null_space_objective = objective
    """
    q_center = np.asarray(q_center, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64) if weights is not None else None

    def objective(q: np.ndarray) -> Tuple[float, np.ndarray]:
        diff = q - q_center
        weights_arr = w if w is not None else np.ones_like(q)
        cost = 0.5 * np.sum(weights_arr * diff**2)
        grad = weights_arr * diff
        return cost, grad

    return objective


# =============================================================================
# IK Result Dataclass
# =============================================================================


@dataclass
class IKResult:
    """Result from inverse kinematics computation.

    Supports both single-point and trajectory (batch) computations.
    When the IKTarget contains velocity/acceleration data (differential IK),
    the result includes joint_velocities and/or joint_accelerations.

    Attributes:
        joint_positions: Solved joint positions (qpos).
            Shape: (num_qpos,) for single point, (num_timesteps, num_qpos) for trajectory.
        position_errors: Position error norms per target.
            Shape: (num_targets,) for single point, (num_timesteps, num_targets) for trajectory.
        orientation_errors: Orientation error norms per target (0 if position-only).
            Shape: (num_targets,) for single point, (num_timesteps, num_targets) for trajectory.
        converged: Whether IK converged within tolerance.
            Scalar bool for single point, (num_timesteps,) bool array for trajectory.
        iterations: Number of iterations used.
            Scalar int for single point, (num_timesteps,) int array for trajectory.
        joint_names: Names of joints in order.
        target_names: Names of targets in order.
        joint_velocities: Computed joint velocities (qvel-space) from differential IK.
            Shape: (num_dofs,) for single point, (num_timesteps, num_dofs) for trajectory.
            None if target had no velocity data.
        joint_accelerations: Computed joint accelerations (qvel-space) from differential IK.
            Shape: (num_dofs,) for single point, (num_timesteps, num_dofs) for trajectory.
            None if target had no acceleration data.

    Example:
        >>> # Position-only IK
        >>> result = solver.solve(target)
        >>> if result.converged:
        ...     data.qpos[solver.qpos_indices] = result.joint_positions
        >>> else:
        ...     print(f"IK failed, position error: {result.position_errors[0]:.4f}")
        >>>
        >>> # Differential IK (with velocity data in target)
        >>> target_with_vel = target.with_velocities(linear=velocities)
        >>> result = solver.solve(target_with_vel)
        >>> assert result.joint_velocities is not None
    """

    joint_positions: np.ndarray
    position_errors: np.ndarray
    orientation_errors: np.ndarray
    converged: Union[bool, np.ndarray]
    iterations: Union[int, np.ndarray]
    joint_names: List[str]
    target_names: List[str]
    # Differential IK results (optional)
    joint_velocities: Optional[np.ndarray] = None
    joint_accelerations: Optional[np.ndarray] = None

    @property
    def num_joints(self) -> int:
        """Number of joint position values."""
        if self.joint_positions.ndim == 1:
            return len(self.joint_positions)
        return self.joint_positions.shape[1]

    @property
    def num_targets(self) -> int:
        """Number of IK targets."""
        if self.position_errors.ndim == 1:
            return len(self.position_errors)
        return self.position_errors.shape[1]

    @property
    def num_timesteps(self) -> int:
        """Number of timesteps (1 for single point)."""
        if self.joint_positions.ndim == 1:
            return 1
        return self.joint_positions.shape[0]

    @property
    def is_trajectory(self) -> bool:
        """Whether result contains trajectory (batch) data."""
        return self.joint_positions.ndim == 2

    @property
    def total_position_error(self) -> Union[float, np.ndarray]:
        """Sum of position errors across all targets."""
        if self.position_errors.ndim == 1:
            return float(np.sum(self.position_errors))
        return np.sum(self.position_errors, axis=1)

    @property
    def total_orientation_error(self) -> Union[float, np.ndarray]:
        """Sum of orientation errors across all targets."""
        if self.orientation_errors.ndim == 1:
            return float(np.sum(self.orientation_errors))
        return np.sum(self.orientation_errors, axis=1)

    @property
    def max_position_error(self) -> Union[float, np.ndarray]:
        """Maximum position error across all targets."""
        if self.position_errors.ndim == 1:
            return float(np.max(self.position_errors))
        return np.max(self.position_errors, axis=1)

    @property
    def all_converged(self) -> bool:
        """Whether all timesteps converged (True for single point if converged)."""
        if isinstance(self.converged, bool):
            return self.converged
        return bool(np.all(self.converged))

    @property
    def mean_position_error(self) -> float:
        """Mean position error across all targets and timesteps."""
        return float(np.mean(self.position_errors))

    @property
    def max_position_error_overall(self) -> float:
        """Maximum position error across all targets and all timesteps."""
        return float(np.max(self.position_errors))

    @property
    def has_velocities(self) -> bool:
        """Whether this result includes joint velocities from differential IK."""
        return self.joint_velocities is not None

    @property
    def has_accelerations(self) -> bool:
        """Whether this result includes joint accelerations from differential IK."""
        return self.joint_accelerations is not None

    def get_timestep(self, t: int) -> IKResult:
        """Extract single-timestep result from trajectory result."""
        if not self.is_trajectory:
            if t != 0:
                raise IndexError(f"Single-point result, index must be 0, got {t}")
            return self

        converged = (
            self.converged[t]
            if isinstance(self.converged, np.ndarray)
            else self.converged
        )
        iterations = (
            self.iterations[t]
            if isinstance(self.iterations, np.ndarray)
            else self.iterations
        )

        return IKResult(
            joint_positions=self.joint_positions[t],
            position_errors=self.position_errors[t],
            orientation_errors=self.orientation_errors[t],
            converged=bool(converged),
            iterations=int(iterations),
            joint_names=self.joint_names,
            target_names=self.target_names,
            joint_velocities=(
                self.joint_velocities[t] if self.joint_velocities is not None else None
            ),
            joint_accelerations=(
                self.joint_accelerations[t]
                if self.joint_accelerations is not None
                else None
            ),
        )


# =============================================================================
# Abstract Base Class
# =============================================================================


class InverseKinematicsSolver(ABC):
    """Abstract base class for inverse kinematics solvers.

    Provides simulator-independent IK algorithm implementations (DLS, SDLS,
    SVD_SMOOTH) that subclasses can use. Subclasses implement physics-backend-
    specific methods for kinematics computation.

    Position-Level IK:
        Solves for joint positions given Cartesian target positions/orientations.
        Uses iterative algorithms (DLS, SDLS, SVD_SMOOTH) or optimization (L-BFGS-B).

    Differential IK (Velocity/Acceleration Level):
        When an IKTarget contains velocity/acceleration data, the solver automatically
        computes joint velocities and/or accelerations using:
        - **Velocity IK**: q̇ = J⁺ẋ (pseudoinverse of Jacobian times Cartesian velocity)
        - **Acceleration IK**: q̈ = J⁺(ẍ - J̇q̇) (accounts for Jacobian derivative)

        To use differential IK, create a target with velocity/acceleration data:
        >>> target = IKTarget.from_site_name(model, "ee", positions)
        >>> target_with_vel = target.with_velocities(linear=velocities)
        >>> result = solver.solve(target_with_vel)
        >>> assert result.joint_velocities is not None

    Joint Type Support:
        - **Hinge/Slide**: Standard 1-DOF joints with simple qpos += dq integration
        - **Ball**: 4 qpos (quaternion), 3 qvel; uses quaternion integration
        - **Free**: 7 qpos (pos + quat), 6 qvel; NO limits enforced

    Algorithm Implementations:
        The base class provides `_compute_dq_dls`, `_compute_dq_sdls`, and
        `_compute_dq_svd_smooth` methods that are pure numpy/linear algebra.
        Subclasses call these after computing the Jacobian. These same algorithms
        are reused for differential IK (velocity/acceleration level).

    Abstract Methods to Implement:
        - `_forward_kinematics(qpos)`: Update internal kinematic state
        - `_get_end_effector_pose(object_id, target_type)`: Get (pos, rot_mat)
        - `_compute_jacobians(object_id, target_type)`: Get (jac_pos, jac_rot)
        - `_compute_jacobian_derivatives(object_id, target_type, qvel)`: Get J̇
        - `_integrate_position(qpos, dq, dt)`: Apply velocity update with proper
          quaternion handling for ball/free joints
        - `_apply_joint_limits(qpos)`: Enforce joint limits (skip free joints)
        - `_normalize_quaternions(qpos)`: Re-normalize quaternions after updates

    Attributes:
        _config: IKConfig containing all algorithm parameters.
        null_space_objective: Optional secondary objective for redundant systems.

    Example:
        >>> # Position-only IK
        >>> solver = MuJoCoIKSolver(model, data, joint_names=["j1", "j2", "j3"])
        >>> target = IKTarget.from_site_name(model, "end_effector", [0.3, 0.1, 0.5])
        >>> result = solver.solve(target)
        >>>
        >>> # Differential IK (velocity + acceleration)
        >>> target_with_derivs = target.with_velocities(
        ...     linear=cart_velocities
        ... ).with_accelerations(linear=cart_accelerations)
        >>> result = solver.solve(target_with_derivs)
        >>> print(result.joint_velocities)  # shape (num_dofs,)
        >>> print(result.joint_accelerations)  # shape (num_dofs,)
    """

    # =========================================================================
    # Algorithm Parameters (stored in _config)
    # =========================================================================

    _config: IKConfig
    null_space_objective: Optional[NullSpaceObjective]

    # =========================================================================
    # Abstract Methods - Must be implemented by subclasses
    # =========================================================================

    @abstractmethod
    def solve(
        self,
        targets: Union[IKTarget, MultiIKTarget, List[IKTarget]],
        initial_qpos: Optional[np.ndarray] = None,
        warm_start: bool = True,
    ) -> IKResult:
        """Solve IK for target pose(s), optionally computing joint velocities/accelerations.

        Handles both single-point and trajectory targets uniformly since IKTarget
        stores positions as (T, 3) arrays where T=1 for single points.

        For trajectories (T > 1), uses warm-starting by default: each timestep
        is initialized from the previous solution.

        Differential IK (Automatic):
            If the target contains velocity data (``target.has_velocities``),
            the solver automatically computes joint velocities via q̇ = J⁺ẋ
            and includes them in the result (``result.joint_velocities``).

            If the target also contains acceleration data (``target.has_accelerations``),
            joint accelerations are computed via q̈ = J⁺(ẍ - J̇q̇).

        Args:
            targets: Single target (can be single-point or trajectory),
                MultiIKTarget for simultaneous multi-end-effector, or
                list of targets for sequential solving.
                If target has velocity/acceleration data, differential IK
                is performed automatically.
            initial_qpos: Initial joint positions for iteration.
                Shape (num_qpos,). If None, uses current model state.
            warm_start: For trajectories and List[IKTarget], use previous
                solution as initial guess for next timestep.

        Returns:
            IKResult with solved joint positions and convergence info.
            For trajectories: joint_positions has shape (T, num_qpos).
            If target had velocity data: joint_velocities has shape (T, num_dofs).
            If target had acceleration data: joint_accelerations has shape (T, num_dofs).

        Example:
            >>> # Position-only IK
            >>> target = IKTarget.from_site_name(model, "ee", [0.3, 0.1, 0.5])
            >>> result = solver.solve(target)
            >>> assert result.joint_velocities is None
            >>>
            >>> # Differential IK with velocities
            >>> target_with_vel = target.with_velocities(linear=[0.1, 0.0, 0.0])
            >>> result = solver.solve(target_with_vel)
            >>> assert result.joint_velocities is not None
        """
        pass

    @property
    @abstractmethod
    def num_joints(self) -> int:
        """Number of joints controlled by this solver."""
        pass

    @property
    @abstractmethod
    def num_dofs(self) -> int:
        """Number of velocity-space DOFs (may differ from num_qpos for ball/free joints)."""
        pass

    @property
    @abstractmethod
    def num_qpos(self) -> int:
        """Total number of position coordinates for controlled joints."""
        pass

    @property
    @abstractmethod
    def joint_names(self) -> List[str]:
        """Names of controlled joints in order."""
        pass

    @property
    @abstractmethod
    def joint_types(self) -> List[JointType]:
        """Types of controlled joints in order."""
        pass

    @property
    @abstractmethod
    def qpos_indices(self) -> NDArray[np.intp]:
        """Indices into full qpos array for controlled joints."""
        pass

    @property
    @abstractmethod
    def qvel_indices(self) -> NDArray[np.intp]:
        """Indices into full qvel array for controlled joints."""
        pass

    @property
    @abstractmethod
    def joint_limits_lower(self) -> np.ndarray:
        """Lower joint limits, shape (num_qpos,). -inf for unlimited."""
        pass

    @property
    @abstractmethod
    def joint_limits_upper(self) -> np.ndarray:
        """Upper joint limits, shape (num_qpos,). +inf for unlimited."""
        pass

    @abstractmethod
    def _forward_kinematics(self, qpos: np.ndarray) -> None:
        """Update internal kinematic state for given joint positions.

        Args:
            qpos: Joint positions, shape (num_qpos,).
        """
        pass

    @abstractmethod
    def _get_end_effector_pose(
        self, object_id: int, target_type: TargetType
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get current end-effector pose.

        Args:
            object_id: ID of the target object (site, body, or geom).
            target_type: Type of target object.

        Returns:
            Tuple of (position (3,), rotation_matrix (3, 3)).
        """
        pass

    @abstractmethod
    def _compute_jacobians(
        self, object_id: int, target_type: TargetType
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute position and rotation Jacobians for end-effector.

        Args:
            object_id: ID of the target object.
            target_type: Type of target object.

        Returns:
            Tuple of (jac_pos (3, num_dofs), jac_rot (3, num_dofs)).
        """
        pass

    @abstractmethod
    def _integrate_position(
        self, qpos: np.ndarray, dq: np.ndarray, dt: float = 1.0
    ) -> np.ndarray:
        """Integrate velocity to update position, handling quaternions properly.

        For hinge/slide joints: qpos += dt * dq
        For ball/free joints: proper quaternion integration

        Args:
            qpos: Current joint positions, shape (num_qpos,).
            dq: Joint velocities, shape (num_dofs,).
            dt: Integration time step (default 1.0 for IK).

        Returns:
            Updated joint positions with normalized quaternions.
        """
        pass

    @abstractmethod
    def _apply_joint_limits(self, qpos: np.ndarray) -> np.ndarray:
        """Apply joint limits to position vector.

        Note: Free joints have NO limits. Ball joints use cone limits.

        Args:
            qpos: Joint positions, shape (num_qpos,).

        Returns:
            Joint positions with limits enforced.
        """
        pass

    @abstractmethod
    def _normalize_quaternions(self, qpos: np.ndarray) -> np.ndarray:
        """Normalize quaternion components in position vector.

        Args:
            qpos: Joint positions, shape (num_qpos,).

        Returns:
            Joint positions with normalized quaternions.
        """
        pass

    @abstractmethod
    def _compute_orientation_error(
        self, current_rot: np.ndarray, target_quat: np.ndarray
    ) -> np.ndarray:
        """Compute orientation error as axis-angle vector.

        Uses quaternion log map: error = 2 * log(q_target * q_current^{-1}).

        Args:
            current_rot: Current rotation matrix (3, 3).
            target_quat: Target quaternion [w, x, y, z] (4,).

        Returns:
            Orientation error as axis-angle vector (3,).
        """
        pass

    @abstractmethod
    def _compute_jacobian_derivatives(
        self, object_id: int, target_type: TargetType, qvel: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute time derivative of Jacobians (J̇) for acceleration-level IK.

        This method computes dJ/dt given current joint velocities, enabling
        acceleration-level inverse kinematics: q̈ = J⁺(ẍ - J̇q̇).

        Args:
            object_id: ID of the target object.
            target_type: Type of target object.
            qvel: Joint velocities in velocity-space, shape (num_dofs,).

        Returns:
            Tuple of (jac_dot_pos (3, num_dofs), jac_dot_rot (3, num_dofs)).
            Both represent dJ/dt at current state with given velocities.
        """
        pass

    # =========================================================================
    # Concrete Algorithm Implementations (simulator-independent)
    # =========================================================================

    def _compute_dq_dls(self, error: np.ndarray, jacobian: np.ndarray) -> np.ndarray:
        """Damped Least-Squares: dq = J^T @ (J @ J^T + λI)^{-1} @ error.

        Standard DLS with global damping factor. Fast but may be suboptimal
        near singularities where different modes need different damping.

        Args:
            error: Task-space error vector.
            jacobian: Task Jacobian matrix.

        Returns:
            Joint velocity update.
        """
        JJT = jacobian @ jacobian.T
        JJT_damped = JJT + self._config.damping * np.eye(JJT.shape[0])
        return jacobian.T @ np.linalg.solve(JJT_damped, error)

    def _compute_dq_sdls(self, error: np.ndarray, jacobian: np.ndarray) -> np.ndarray:
        """Selectively Damped Least-Squares with adaptive per-mode damping.

        For each singular mode i:
        1. Compute undamped contribution: dqᵢ = (σᵢ⁻¹) vᵢ (uᵢ^T e)
        2. Analyze: Nᵢ = ||dqᵢ||_w (weighted norm), Mᵢ = ||J @ dqᵢ||
        3. If Nᵢ/Mᵢ > threshold (cancellation) or exceeds max_step, increase damping
        4. Apply damped contribution: τᵢ = σᵢ/(σᵢ² + λᵢ²)

        Reference: Buss & Kim, "Selectively Damped Least Squares for IK" (2005)

        Args:
            error: Task-space error vector.
            jacobian: Task Jacobian matrix.

        Returns:
            Joint velocity update.
        """
        U, s, Vt = np.linalg.svd(jacobian, full_matrices=False)
        n_singular = len(s)
        n_dofs = jacobian.shape[1]

        max_step = np.atleast_1d(
            np.asarray(self._config.sdls_max_step, dtype=np.float64)
        )
        if max_step.size == 1:
            max_step_arr = np.full(n_dofs, max_step[0])
        else:
            max_step_arr = max_step

        dq = np.zeros(n_dofs, dtype=np.float64)

        for i in range(n_singular):
            sigma = s[i]
            u_i = U[:, i]
            v_i = Vt[i, :]

            alpha_i = np.dot(u_i, error)

            if sigma < 1e-12:
                continue

            dq_i_undamped = (alpha_i / sigma) * v_i
            N_i = np.sqrt(np.sum((dq_i_undamped / max_step_arr) ** 2))

            if N_i < 1e-12:
                continue

            ee_motion = jacobian @ dq_i_undamped
            M_i = np.linalg.norm(ee_motion)

            lambda_i_sq = 0.0

            if M_i > 1e-12:
                ratio = N_i / M_i
                if ratio > self._config.sdls_ratio_threshold:
                    lambda_i_sq = (
                        (ratio - self._config.sdls_ratio_threshold)
                        * self._config.damping
                        * 100
                    )
            else:
                lambda_i_sq = self._config.damping * 1000

            if N_i > 1.0:
                tau_target = 1.0 / N_i
                if tau_target * sigma < 1.0:
                    lambda_i_sq = max(lambda_i_sq, sigma * (1.0 / tau_target - sigma))

            tau_i = sigma / (sigma**2 + lambda_i_sq)
            dq += tau_i * alpha_i * v_i

        return dq

    def _compute_dq_svd_smooth(
        self, error: np.ndarray, jacobian: np.ndarray
    ) -> np.ndarray:
        """Smooth Truncated SVD with C² continuous activation.

        Uses quintic polynomial smooth step for activation:
        - a(σ) transitions smoothly from 0 to 1 around threshold
        - Zero first and second derivatives at transition boundaries
        - Avoids discontinuous jumps in joint velocities

        dq = V @ diag(a(σᵢ)/σᵢ) @ U^T @ error

        Reference: Dietrich et al., "Whole-body impedance control" (2012)

        Args:
            error: Task-space error vector.
            jacobian: Task Jacobian matrix.

        Returns:
            Joint velocity update.
        """
        U, s, Vt = np.linalg.svd(jacobian, full_matrices=False)

        svd_transition = self._config.svd_transition_width
        if svd_transition is None:
            svd_transition = self._config.svd_threshold / 2.0

        activations = _smooth_activation(s, self._config.svd_threshold, svd_transition)

        s_inv_weighted = np.zeros_like(s)
        nonzero = s > 1e-12
        s_inv_weighted[nonzero] = activations[nonzero] / s[nonzero]

        return Vt.T @ (s_inv_weighted * (U.T @ error))

    def _add_null_space_component(
        self, dq: np.ndarray, qpos: np.ndarray, jacobian: np.ndarray
    ) -> np.ndarray:
        """Project null-space objective gradient into null space of Jacobian.

        Args:
            dq: Primary task joint velocity.
            qpos: Current joint positions.
            jacobian: Task Jacobian matrix.

        Returns:
            Joint velocity with null-space component added.
        """
        if self.null_space_objective is None:
            return dq

        J_pinv = np.linalg.pinv(jacobian)
        null_projector = np.eye(jacobian.shape[1]) - J_pinv @ jacobian

        _, grad = self.null_space_objective(qpos)
        null_component = -null_projector @ grad

        return dq + self._config.null_space_scale * null_component

    def _build_weighted_error_jacobian(
        self,
        pos_error: np.ndarray,
        ori_error: np.ndarray,
        jac_pos: np.ndarray,
        jac_rot: np.ndarray,
        position_weight: float,
        orientation_weight: float,
        has_orientation: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build weighted and stacked error/Jacobian for single target.

        Args:
            pos_error: Position error (3,).
            ori_error: Orientation error (3,).
            jac_pos: Position Jacobian (3, num_dofs).
            jac_rot: Rotation Jacobian (3, num_dofs).
            position_weight: Position error weight.
            orientation_weight: Orientation error weight.
            has_orientation: Whether to include orientation.

        Returns:
            Tuple of (weighted_error, weighted_jacobian).
        """
        weighted_pos_error = position_weight * pos_error
        weighted_jac_pos = position_weight * jac_pos

        if has_orientation:
            ori_scale = orientation_weight / self._config.position_orientation_ratio
            weighted_ori_error = ori_scale * ori_error
            weighted_jac_ori = ori_scale * jac_rot
            error = np.concatenate([weighted_pos_error, weighted_ori_error])
            jacobian = np.vstack([weighted_jac_pos, weighted_jac_ori])
        else:
            error = weighted_pos_error
            jacobian = weighted_jac_pos

        return error, jacobian

    # =========================================================================
    # Differential IK: Velocity and Acceleration Level
    # =========================================================================

    def compute_joint_velocities(
        self,
        qpos: np.ndarray,
        target_velocities: np.ndarray,
        object_id: int,
        target_type: TargetType,
        target_angular_velocities: Optional[np.ndarray] = None,
        position_weight: float = 1.0,
        orientation_weight: float = 1.0,
    ) -> np.ndarray:
        """Compute joint velocities from Cartesian velocities via J⁺ẋ.

        Velocity-level inverse kinematics: q̇ = J⁺ẋ

        This method directly computes joint velocities from desired Cartesian
        velocities using the (regularized) pseudoinverse of the Jacobian. The
        algorithm (DLS, SDLS, or SVD_SMOOTH) specified in config is used for
        regularization near singularities.

        This is a lower-level method that can be called directly if you already
        have Cartesian velocities. For most use cases, prefer the higher-level
        ``solve()`` method with an IKTarget that has velocity data attached
        via ``target.with_velocities()``.

        Warning:
            Differential IK is sensitive to noise in the input velocities.
            The pseudoinverse can amplify measurement noise, especially near
            singularities. Ensure input data is properly filtered/smoothed
            before using this method.

        Args:
            qpos: Current joint positions, shape (num_qpos,). Used to compute
                the Jacobian at the current configuration.
            target_velocities: Desired Cartesian linear velocities, shape (3,)
                for single timestep or (T, 3) for batch.
            object_id: ID of the target object (site, body, or geom).
            target_type: Type of target object (SITE, BODY, or GEOM).
            target_angular_velocities: Desired angular velocities, shape (3,)
                or (T, 3). If None, only linear velocity is considered.
            position_weight: Weight for linear velocity component (default 1.0).
            orientation_weight: Weight for angular velocity component (default 1.0).

        Returns:
            Joint velocities in qvel-space. Shape (num_dofs,) for single
            timestep or (T, num_dofs) for batch input.

        Example:
            >>> qvel = solver.compute_joint_velocities(
            ...     qpos=current_qpos,
            ...     target_velocities=np.array([0.1, 0.0, 0.0]),  # 10cm/s in x
            ...     object_id=site_id,
            ...     target_type=TargetType.SITE,
            ... )
        """
        # Detect if input was 1D (single timestep) before converting
        target_velocities = np.asarray(target_velocities)
        is_single_timestep = target_velocities.ndim == 1

        # Handle batched input
        target_velocities = np.atleast_2d(target_velocities)

        if target_angular_velocities is not None:
            target_angular_velocities = np.atleast_2d(target_angular_velocities)
            has_orientation = True
        else:
            has_orientation = False

        num_timesteps = target_velocities.shape[0]

        # For single timestep input, return 1D result
        if is_single_timestep:
            return self._compute_joint_velocities_single(
                qpos=qpos,
                target_velocity=target_velocities[0],
                object_id=object_id,
                target_type=target_type,
                target_angular_velocity=(
                    target_angular_velocities[0] if has_orientation else None
                ),
                position_weight=position_weight,
                orientation_weight=orientation_weight,
                has_orientation=has_orientation,
            )

        # Batched computation
        results = np.empty((num_timesteps, self.num_dofs), dtype=np.float64)
        for t in range(num_timesteps):
            ang_vel = target_angular_velocities[t] if has_orientation else None
            results[t] = self._compute_joint_velocities_single(
                qpos=qpos,
                target_velocity=target_velocities[t],
                object_id=object_id,
                target_type=target_type,
                target_angular_velocity=ang_vel,
                position_weight=position_weight,
                orientation_weight=orientation_weight,
                has_orientation=has_orientation,
            )
        return results

    def _compute_joint_velocities_single(
        self,
        qpos: np.ndarray,
        target_velocity: np.ndarray,
        object_id: int,
        target_type: TargetType,
        target_angular_velocity: Optional[np.ndarray],
        position_weight: float,
        orientation_weight: float,
        has_orientation: bool,
    ) -> np.ndarray:
        """Compute joint velocities for a single timestep.

        Uses the same algorithm (DLS, SDLS, SVD_SMOOTH) as position IK
        by treating the Cartesian velocity as the "error" in the pseudoinverse.
        """
        self._forward_kinematics(qpos)
        jac_pos, jac_rot = self._compute_jacobians(object_id, target_type)

        # Build weighted velocity vector and Jacobian (same structure as position IK)
        weighted_vel = position_weight * target_velocity
        weighted_jac_pos = position_weight * jac_pos

        if has_orientation and target_angular_velocity is not None:
            ori_scale = orientation_weight / self._config.position_orientation_ratio
            weighted_ang_vel = ori_scale * target_angular_velocity
            weighted_jac_rot = ori_scale * jac_rot
            x_dot = np.concatenate([weighted_vel, weighted_ang_vel])
            jacobian = np.vstack([weighted_jac_pos, weighted_jac_rot])
        else:
            x_dot = weighted_vel
            jacobian = weighted_jac_pos

        # Use the configured algorithm to compute pseudoinverse
        # The _compute_dq_* methods compute J⁺ @ error, which is exactly what we need
        if self._config.algorithm == IKAlgorithm.DLS:
            return self._compute_dq_dls(x_dot, jacobian)
        elif self._config.algorithm == IKAlgorithm.SDLS:
            return self._compute_dq_sdls(x_dot, jacobian)
        elif self._config.algorithm == IKAlgorithm.SVD_SMOOTH:
            return self._compute_dq_svd_smooth(x_dot, jacobian)
        else:
            # For LBFGSB, fall back to DLS for velocity IK
            return self._compute_dq_dls(x_dot, jacobian)

    def compute_joint_accelerations(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        target_accelerations: np.ndarray,
        object_id: int,
        target_type: TargetType,
        target_angular_accelerations: Optional[np.ndarray] = None,
        position_weight: float = 1.0,
        orientation_weight: float = 1.0,
    ) -> np.ndarray:
        """Compute joint accelerations from Cartesian accelerations via J⁺(ẍ - J̇q̇).

        Acceleration-level inverse kinematics: q̈ = J⁺(ẍ - J̇q̇)

        This method computes joint accelerations by accounting for the Jacobian's
        rate of change. The J̇q̇ term represents the "centrifugal and Coriolis"
        contribution in task space that must be subtracted from the desired
        Cartesian acceleration to compute the required joint acceleration.

        This is a lower-level method that can be called directly if you already
        have Cartesian accelerations. For most use cases, prefer the higher-level
        ``solve()`` method with an IKTarget that has acceleration data attached
        via ``target.with_accelerations()``.

        Warning:
            Acceleration-level IK is even more sensitive to noise than velocity
            IK because it requires both velocity and acceleration inputs, and
            the J̇ computation involves derivatives. Ensure inputs are properly
            filtered. Consider using spline fitting via ``create_mujoco_joint_trajectory``
            if your Cartesian data is noisy.

        Args:
            qpos: Current joint positions, shape (num_qpos,). Used to compute
                the Jacobian and its derivative at the current configuration.
            qvel: Current joint velocities (qvel-space), shape (num_dofs,).
                Required for computing the J̇q̇ bias term.
            target_accelerations: Desired Cartesian linear accelerations,
                shape (3,) for single timestep or (T, 3) for batch.
            object_id: ID of the target object (site, body, or geom).
            target_type: Type of target object (SITE, BODY, or GEOM).
            target_angular_accelerations: Desired angular accelerations,
                shape (3,) or (T, 3). If None, only linear acceleration is considered.
            position_weight: Weight for linear acceleration component (default 1.0).
            orientation_weight: Weight for angular acceleration component (default 1.0).

        Returns:
            Joint accelerations in qvel-space. Shape (num_dofs,) for single
            timestep or (T, num_dofs) for batch input.

        Example:
            >>> qacc = solver.compute_joint_accelerations(
            ...     qpos=current_qpos,
            ...     qvel=current_qvel,
            ...     target_accelerations=np.array([0.0, 0.0, -9.81]),  # gravity
            ...     object_id=site_id,
            ...     target_type=TargetType.SITE,
            ... )
        """
        # Detect if input was 1D (single timestep) before converting
        target_accelerations = np.asarray(target_accelerations)
        is_single_timestep = target_accelerations.ndim == 1

        # Handle batched input
        target_accelerations = np.atleast_2d(target_accelerations)

        if target_angular_accelerations is not None:
            target_angular_accelerations = np.atleast_2d(target_angular_accelerations)
            has_orientation = True
        else:
            has_orientation = False

        num_timesteps = target_accelerations.shape[0]

        # For single timestep input, return 1D result
        if is_single_timestep:
            return self._compute_joint_accelerations_single(
                qpos=qpos,
                qvel=qvel,
                target_acceleration=target_accelerations[0],
                object_id=object_id,
                target_type=target_type,
                target_angular_acceleration=(
                    target_angular_accelerations[0] if has_orientation else None
                ),
                position_weight=position_weight,
                orientation_weight=orientation_weight,
                has_orientation=has_orientation,
            )

        # Batched computation
        results = np.empty((num_timesteps, self.num_dofs), dtype=np.float64)
        for t in range(num_timesteps):
            ang_acc = target_angular_accelerations[t] if has_orientation else None
            results[t] = self._compute_joint_accelerations_single(
                qpos=qpos,
                qvel=qvel,
                target_acceleration=target_accelerations[t],
                object_id=object_id,
                target_type=target_type,
                target_angular_acceleration=ang_acc,
                position_weight=position_weight,
                orientation_weight=orientation_weight,
                has_orientation=has_orientation,
            )
        return results

    def _compute_joint_accelerations_single(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        target_acceleration: np.ndarray,
        object_id: int,
        target_type: TargetType,
        target_angular_acceleration: Optional[np.ndarray],
        position_weight: float,
        orientation_weight: float,
        has_orientation: bool,
    ) -> np.ndarray:
        """Compute joint accelerations for a single timestep.

        Implements: q̈ = J⁺(ẍ - J̇q̇)

        Uses the same algorithm (DLS, SDLS, SVD_SMOOTH) as position IK.
        """
        self._forward_kinematics(qpos)
        jac_pos, jac_rot = self._compute_jacobians(object_id, target_type)
        jac_dot_pos, jac_dot_rot = self._compute_jacobian_derivatives(
            object_id, target_type, qvel
        )

        # Compute J̇q̇ bias term
        jdot_qdot_pos = jac_dot_pos @ qvel
        jdot_qdot_rot = jac_dot_rot @ qvel

        # Build weighted acceleration error: ẍ_desired - J̇q̇
        weighted_acc = position_weight * (target_acceleration - jdot_qdot_pos)
        weighted_jac_pos = position_weight * jac_pos

        if has_orientation and target_angular_acceleration is not None:
            ori_scale = orientation_weight / self._config.position_orientation_ratio
            weighted_ang_acc = ori_scale * (target_angular_acceleration - jdot_qdot_rot)
            weighted_jac_rot = ori_scale * jac_rot
            x_ddot_corrected = np.concatenate([weighted_acc, weighted_ang_acc])
            jacobian = np.vstack([weighted_jac_pos, weighted_jac_rot])
        else:
            x_ddot_corrected = weighted_acc
            jacobian = weighted_jac_pos

        # Use the configured algorithm to compute pseudoinverse
        if self._config.algorithm == IKAlgorithm.DLS:
            return self._compute_dq_dls(x_ddot_corrected, jacobian)
        elif self._config.algorithm == IKAlgorithm.SDLS:
            return self._compute_dq_sdls(x_ddot_corrected, jacobian)
        elif self._config.algorithm == IKAlgorithm.SVD_SMOOTH:
            return self._compute_dq_svd_smooth(x_ddot_corrected, jacobian)
        else:
            # For LBFGSB, fall back to DLS for acceleration IK
            return self._compute_dq_dls(x_ddot_corrected, jacobian)

    # =========================================================================
    # Concrete Iterative Solver Implementations (simulator-independent)
    # =========================================================================

    def _solve_iterative_single(
        self,
        qpos: np.ndarray,
        target_position: np.ndarray,
        target_orientation: Optional[np.ndarray],
        target_type: TargetType,
        object_id: int,
        position_weight: float,
        orientation_weight: float,
    ) -> Tuple[np.ndarray, int, bool, float, float]:
        """Single-target iterative IK solver (DLS, SDLS, or SVD_SMOOTH).

        Implements the main iteration loop with line search and best-tracking.
        Calls abstract methods for physics-backend-specific computations.

        Args:
            qpos: Initial joint positions.
            target_position: Target position (3,).
            target_orientation: Target quaternion [w,x,y,z] (4,) or None.
            target_type: Type of target object (SITE, BODY, GEOM).
            object_id: ID of the target object.
            position_weight: Weight for position error.
            orientation_weight: Weight for orientation error.

        Returns:
            Tuple of (final_qpos, iterations, converged, pos_error, ori_error).
        """
        qpos = qpos.copy()
        has_orientation = target_orientation is not None

        # Best-so-far tracking (avoids oscillation away from good solutions)
        best_qpos = qpos.copy()
        best_error = float("inf")

        for iteration in range(self._config.max_iterations):
            self._forward_kinematics(qpos)

            pos_error, ori_error, jac_pos, jac_rot = self._compute_error(
                target_position, target_orientation, target_type, object_id
            )

            pos_err_norm = float(np.linalg.norm(pos_error))
            ori_err_norm = float(np.linalg.norm(ori_error)) if has_orientation else 0.0

            # Track best solution
            current_error = pos_err_norm + ori_err_norm
            if self._config.track_best and current_error < best_error:
                best_error = current_error
                best_qpos = qpos.copy()

            # Check convergence
            if pos_err_norm <= self._config.tolerance:
                if not has_orientation:
                    return qpos, iteration + 1, True, pos_err_norm, 0.0
                if ori_err_norm <= self._config.orientation_tolerance:
                    return qpos, iteration + 1, True, pos_err_norm, ori_err_norm

            error, jacobian = self._build_weighted_error_jacobian(
                pos_error,
                ori_error,
                jac_pos,
                jac_rot,
                position_weight,
                orientation_weight,
                has_orientation,
            )

            if self._config.algorithm == IKAlgorithm.DLS:
                dq = self._compute_dq_dls(error, jacobian)
            elif self._config.algorithm == IKAlgorithm.SDLS:
                dq = self._compute_dq_sdls(error, jacobian)
            else:  # SVD_SMOOTH
                dq = self._compute_dq_svd_smooth(error, jacobian)

            if (
                self.null_space_objective is not None
                and jacobian.shape[0] < jacobian.shape[1]
            ):
                dq = self._add_null_space_component(dq, qpos, jacobian)

            # Line search: try multiple step sizes to avoid overshooting
            if self._config.line_search:
                qpos = self._line_search_step(
                    qpos,
                    dq,
                    target_position,
                    target_orientation,
                    target_type,
                    object_id,
                    has_orientation,
                )
            else:
                qpos = self._integrate_position(qpos, dq)
            qpos = self._apply_joint_limits(qpos)

        # Return best solution if tracking enabled and final is worse
        if self._config.track_best:
            self._forward_kinematics(best_qpos)
            pos_error, ori_error, _, _ = self._compute_error(
                target_position, target_orientation, target_type, object_id
            )
            best_pos_err = float(np.linalg.norm(pos_error))
            best_ori_err = float(np.linalg.norm(ori_error)) if has_orientation else 0.0

            self._forward_kinematics(qpos)
            pos_error, ori_error, _, _ = self._compute_error(
                target_position, target_orientation, target_type, object_id
            )
            final_pos_err = float(np.linalg.norm(pos_error))
            final_ori_err = float(np.linalg.norm(ori_error)) if has_orientation else 0.0

            if best_pos_err + best_ori_err < final_pos_err + final_ori_err:
                return (
                    best_qpos,
                    self._config.max_iterations,
                    False,
                    best_pos_err,
                    best_ori_err,
                )
            return (
                qpos,
                self._config.max_iterations,
                False,
                final_pos_err,
                final_ori_err,
            )

        # Final error computation
        self._forward_kinematics(qpos)
        pos_error, ori_error, _, _ = self._compute_error(
            target_position, target_orientation, target_type, object_id
        )

        pos_err_norm = float(np.linalg.norm(pos_error))
        ori_err_norm = float(np.linalg.norm(ori_error)) if has_orientation else 0.0

        return qpos, self._config.max_iterations, False, pos_err_norm, ori_err_norm

    def _solve_iterative_multi(
        self, qpos: np.ndarray, targets: List[IKTarget]
    ) -> Tuple[np.ndarray, int, bool]:
        """Multi-target iterative IK solver (DLS, SDLS, or SVD_SMOOTH).

        Solves for multiple end-effectors simultaneously by stacking their
        errors and Jacobians.

        Args:
            qpos: Initial joint positions.
            targets: List of IKTarget objects.

        Returns:
            Tuple of (final_qpos, iterations, converged).
        """
        qpos = qpos.copy()

        for iteration in range(self._config.max_iterations):
            self._forward_kinematics(qpos)
            error, jacobian = self._compute_error_and_jacobian_multi(targets)

            if self._check_convergence_multi(error, targets):
                return qpos, iteration + 1, True

            if self._config.algorithm == IKAlgorithm.DLS:
                dq = self._compute_dq_dls(error, jacobian)
            elif self._config.algorithm == IKAlgorithm.SDLS:
                dq = self._compute_dq_sdls(error, jacobian)
            else:
                dq = self._compute_dq_svd_smooth(error, jacobian)

            if (
                self.null_space_objective is not None
                and jacobian.shape[0] < jacobian.shape[1]
            ):
                dq = self._add_null_space_component(dq, qpos, jacobian)

            qpos = self._integrate_position(qpos, dq)
            qpos = self._apply_joint_limits(qpos)

        self._forward_kinematics(qpos)
        return qpos, self._config.max_iterations, False

    def _line_search_step(
        self,
        qpos: np.ndarray,
        dq: np.ndarray,
        target_position: np.ndarray,
        target_orientation: Optional[np.ndarray],
        target_type: TargetType,
        object_id: int,
        has_orientation: bool,
    ) -> np.ndarray:
        """Try multiple step sizes and pick the one that reduces error most.

        This implements a simple backtracking line search to avoid overshooting
        when the full step would increase the error.

        Args:
            qpos: Current joint positions.
            dq: Computed joint velocity update.
            target_position: Target position.
            target_orientation: Target orientation (optional).
            target_type: Type of target object.
            object_id: ID of target object.
            has_orientation: Whether orientation is included.

        Returns:
            Updated qpos using the best step size.
        """
        # Compute current error for comparison
        current_pos_error, current_ori_error, _, _ = self._compute_error(
            target_position, target_orientation, target_type, object_id
        )
        current_error = np.linalg.norm(current_pos_error)
        if has_orientation:
            current_error += np.linalg.norm(current_ori_error)

        best_qpos = qpos.copy()
        best_error = current_error

        # Try each step size alpha
        for alpha in self._config.line_search_alphas:
            # Integrate with scaled velocity
            trial_qpos = self._integrate_position(qpos, alpha * dq)
            trial_qpos = self._apply_joint_limits(trial_qpos)

            # Evaluate error at trial position
            self._forward_kinematics(trial_qpos)
            pos_error, ori_error, _, _ = self._compute_error(
                target_position, target_orientation, target_type, object_id
            )
            trial_error = np.linalg.norm(pos_error)
            if has_orientation:
                trial_error += np.linalg.norm(ori_error)

            # Keep best
            if trial_error < best_error:
                best_error = trial_error
                best_qpos = trial_qpos

        return best_qpos

    def _compute_error(
        self,
        target_position: np.ndarray,
        target_orientation: Optional[np.ndarray],
        target_type: TargetType,
        object_id: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute error and Jacobians for a single target.

        This method orchestrates calls to abstract methods for pose and
        Jacobian computation.

        Args:
            target_position: Target position (3,).
            target_orientation: Target quaternion [w,x,y,z] (4,) or None.
            target_type: Type of target object.
            object_id: ID of target object.

        Returns:
            Tuple of (pos_error, ori_error, jac_pos, jac_rot).
            ori_error is zeros(3) if target_orientation is None.
        """
        current_pos, current_rot = self._get_end_effector_pose(object_id, target_type)
        jac_pos, jac_rot = self._compute_jacobians(object_id, target_type)

        pos_error = target_position - current_pos

        if target_orientation is not None:
            ori_error = self._compute_orientation_error(current_rot, target_orientation)
        else:
            ori_error = np.zeros(3)

        return pos_error, ori_error, jac_pos, jac_rot

    def _compute_error_and_jacobian_multi(
        self, targets: List[IKTarget]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute stacked error vector and Jacobian for all targets.

        Args:
            targets: List of IKTarget objects.

        Returns:
            Tuple of (stacked_error, stacked_jacobian).
        """
        errors = []
        jacobians = []

        for target in targets:
            pos_error, ori_error, jac_pos, jac_rot = self._compute_error(
                target.target_position,
                target.target_orientation,
                target.target_type,
                target.object_id,
            )

            weighted_pos_error = target.position_weight * pos_error
            weighted_jac_pos = target.position_weight * jac_pos

            errors.append(weighted_pos_error)
            jacobians.append(weighted_jac_pos)

            if target.has_orientation:
                ori_scale = (
                    target.orientation_weight / self._config.position_orientation_ratio
                )
                weighted_ori_error = ori_scale * ori_error
                weighted_jac_ori = ori_scale * jac_rot
                errors.append(weighted_ori_error)
                jacobians.append(weighted_jac_ori)

        return np.concatenate(errors), np.vstack(jacobians)

    def _check_convergence_multi(
        self, error: np.ndarray, targets: List[IKTarget]
    ) -> bool:
        """Check if all targets have converged within tolerances.

        Args:
            error: Stacked error vector from _compute_error_and_jacobian_multi.
            targets: List of IKTarget objects.

        Returns:
            True if all targets are within tolerance.
        """
        idx = 0
        for target in targets:
            pos_error = error[idx : idx + 3]
            idx += 3

            if np.linalg.norm(pos_error) > self._config.tolerance:
                return False

            if target.has_orientation:
                ori_error = error[idx : idx + 3]
                idx += 3
                if np.linalg.norm(ori_error) > self._config.orientation_tolerance:
                    return False

        return True

    @staticmethod
    def _omega_to_quat_gradient(quat: np.ndarray, omega_grad: np.ndarray) -> np.ndarray:
        """Convert angular velocity gradient to quaternion gradient.

        Uses the relationship: dq/dt = 0.5 * q ⊗ [0, ω]
        This is used by L-BFGS-B to map velocity-space gradients to qpos gradients.

        Args:
            quat: Current quaternion [w, x, y, z] (4,).
            omega_grad: Gradient w.r.t. angular velocity (3,).

        Returns:
            Gradient w.r.t. quaternion (4,).
        """
        w, x, y, z = quat
        # d(cost)/d(q) where q_dot = 0.5 * E(q) @ omega
        # E(q) = [[−x, −y, −z], [w, −z, y], [z, w, −x], [−y, x, w]]
        E = np.array(
            [[-x, -y, -z], [w, -z, y], [z, w, -x], [-y, x, w]], dtype=np.float64
        )
        return 0.5 * E @ omega_grad
