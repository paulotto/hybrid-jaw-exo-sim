# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo-based Inverse Kinematics Solver.

This module provides a high-performance IK solver implementation using MuJoCo
as the physics backend. It supports both position-level IK (finding joint angles)
and differential IK (computing joint velocities/accelerations from Cartesian rates).

Module Contents:
    - :class:`MuJoCoIKSolver`: Main IK solver class for MuJoCo models
    - :func:`manipulability_objective`: Null-space objective factory for redundancy

Algorithms:
    Four algorithms are available with different speed/accuracy/robustness tradeoffs:

    - **DLS (Damped Least-Squares)**: Default, fastest. O(n²) per iteration with
      global damping λ. Best for real-time applications.
    - **SDLS (Selectively Damped Least-Squares)**: Adaptive per-singular-value damping.
      Better singularity handling than DLS at slight performance cost.
    - **SVD_SMOOTH (Smooth Truncated SVD)**: C² continuous activation near singularities.
      Best compromise of stability and accuracy for trajectory tracking.
    - **L-BFGS-B**: Quasi-Newton optimizer with explicit joint limit handling.
      Most accurate for hinge/slide joints but slower. Limited accuracy with
      quaternion joints (ball/free) due to manifold constraints.

Joint Type Support:
    All MuJoCo joint types are fully supported with proper handling:

    - **Hinge**: 1 qpos (angle), 1 qvel. Standard clipping limits.
    - **Slide**: 1 qpos (position), 1 qvel. Standard clipping limits.
    - **Ball**: 4 qpos (quaternion), 3 qvel. Cone limit projection when limited.
    - **Free**: 7 qpos (pos + quat), 6 qvel. NO limits enforced.

Position-Only IK:
    To solve for position without orientation constraints:

    1. Don't provide orientation when creating IKTarget::

           target = IKTarget.from_site_name(model, "ee", [0.3, 0.1, 0.5])

    2. Or set orientation_weight=0.0 to disable orientation even if provided.

Differential IK (Velocity/Acceleration Level):
    When an IKTarget contains velocity/acceleration data, the solver automatically
    computes joint velocities and/or accelerations:

    - **Velocity IK**: q̇ = J⁺ẋ (using MuJoCo's mj_jacSite for Jacobian)
    - **Acceleration IK**: q̈ = J⁺(ẍ - J̇q̇) (using MuJoCo's mj_jacDot for J̇)

    Example::

        target = IKTarget.from_site_name(model, "ee", positions)
        target = target.with_velocities(linear=velocities)
        target = target.with_accelerations(linear=accelerations)
        result = solver.solve(target)
        # result.joint_velocities shape: (num_dofs,) or (T, num_dofs)
        # result.joint_accelerations shape: (num_dofs,) or (T, num_dofs)

Warning:
    **L-BFGS-B with ball/free joints**: The L-BFGS-B algorithm has reduced accuracy
    with quaternion-based joints because quaternions live on S³ (unit 3-sphere),
    not Euclidean space. For ball/free joints, prefer DLS, SDLS, or SVD_SMOOTH
    which work correctly in velocity space.

Example:
    >>> import mujoco
    >>> from exoforge_control.inverse.inverse_kinematics import (
    ...     MuJoCoIKSolver, IKTarget, IKConfig
    ... )
    >>>
    >>> # Load model
    >>> model = mujoco.MjModel.from_xml_path("robot.xml")
    >>> data = mujoco.MjData(model)
    >>>
    >>> # Create solver with fast config
    >>> solver = MuJoCoIKSolver(model, data, config=IKConfig.fast())
    >>>
    >>> # Position-only IK
    >>> target = IKTarget.from_site_name(model, "end_effector", [0.3, 0.1, 0.5])
    >>> result = solver.solve(target)
    >>> if result.converged:
    ...     data.qpos[solver.qpos_indices] = result.joint_positions
    >>>
    >>> # Full pose IK (position + orientation)
    >>> target = IKTarget.from_site_name(
    ...     model, "end_effector", [0.3, 0.1, 0.5],
    ...     orientation=[1, 0, 0, 0]  # wxyz quaternion
    ... )
    >>>
    >>> # Differential IK
    >>> target_traj = target.with_velocities(linear=velocities)
    >>> result = solver.solve(target_traj)
    >>> print(result.joint_velocities)
"""

from __future__ import annotations

import logging
from typing import (
    TYPE_CHECKING,
    List,
    Optional,
    Tuple,
    Union,
)

import mujoco
import numpy as np
from numpy.typing import NDArray

from exoforge_control.inverse.inverse_kinematics.ik_target import (
    IKTarget,
    MultiIKTarget,
    TargetType,
)
from exoforge_control.inverse.inverse_kinematics.inverse_kinematics_solver_abc import (
    IKAlgorithm,
    IKConfig,
    IKResult,
    InverseKinematicsSolver,
    JointType,
    NullSpaceObjective,
)

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

logger = logging.getLogger(__name__)

# Lazy scipy import for L-BFGS-B
try:
    from scipy.optimize import minimize as scipy_minimize

    _SCIPY_AVAILABLE = True
except ImportError:
    scipy_minimize = None  # type: ignore
    _SCIPY_AVAILABLE = False


# MuJoCo joint type constants
_MJ_JOINT_FREE = mujoco.mjtJoint.mjJNT_FREE
_MJ_JOINT_BALL = mujoco.mjtJoint.mjJNT_BALL
_MJ_JOINT_SLIDE = mujoco.mjtJoint.mjJNT_SLIDE
_MJ_JOINT_HINGE = mujoco.mjtJoint.mjJNT_HINGE


def _mj_joint_type_to_joint_type(mj_type: int) -> JointType:
    """Convert MuJoCo joint type constant to JointType enum."""
    if mj_type == _MJ_JOINT_HINGE:
        return JointType.HINGE
    elif mj_type == _MJ_JOINT_SLIDE:
        return JointType.SLIDE
    elif mj_type == _MJ_JOINT_BALL:
        return JointType.BALL
    elif mj_type == _MJ_JOINT_FREE:
        return JointType.FREE
    else:
        raise ValueError(f"Unknown MuJoCo joint type: {mj_type}")


# =============================================================================
# MuJoCo-Specific Null-Space Objective
# =============================================================================


def manipulability_objective(
    model: MjModel,
    data: MjData,
    site_id: int,
    qpos_indices: np.ndarray,
    qvel_indices: np.ndarray,
    finite_diff_eps: float = 1e-7,
) -> NullSpaceObjective:
    """Create a null-space objective that maximizes manipulability.

    Manipulability m = √det(JJ^T) = ∏(singular_values) measures how well the
    robot can move equally in all Cartesian directions. Maximizing it helps
    avoid singularities and maintain dexterity.

    This objective is useful for redundant manipulators (more DOFs than task
    dimensions) where there are infinitely many joint configurations that
    achieve the same end-effector pose. The null-space component steers the
    solution toward configurations with higher manipulability.

    Implementation Details:
        - Uses SVD for numerical stability in computing manipulability
        - Uses central finite differences for accurate gradient computation
        - Returns negative manipulability as cost (minimization → maximization)

    Note:
        This is a MuJoCo-specific implementation using ``mj_jacSite``.
        The data object is temporarily modified during gradient computation
        but restored to original state afterward.

    Args:
        model: MuJoCo model.
        data: MuJoCo data (will be temporarily modified for gradient computation).
        site_id: Site ID to compute manipulability for.
        qpos_indices: Indices into qpos array for controlled joints.
        qvel_indices: Indices into qvel array for controlled DOFs.
        finite_diff_eps: Step size for finite difference gradient (default 1e-7).

    Returns:
        Callable null-space objective function: (q) → (cost, gradient).
        Cost is negative manipulability (for minimization).
        Gradient has shape (num_qpos,).

    Example:
        >>> objective = manipulability_objective(
        ...     model, data, site_id,
        ...     solver.qpos_indices, solver.qvel_indices
        ... )
        >>> solver = MuJoCoIKSolver(
        ...     model, data, null_space_objective=objective
        ... )
    """
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    n_qpos = len(qpos_indices)

    def _compute_manipulability() -> float:
        """Compute manipulability at current model state."""
        mujoco.mj_jacSite(model, data, jacp, None, site_id)
        J = jacp[:, qvel_indices]
        singular_values = np.linalg.svd(J, compute_uv=False)
        return float(np.prod(np.maximum(singular_values, 1e-12)))

    def objective(q: np.ndarray) -> Tuple[float, np.ndarray]:
        """Compute negative manipulability and gradient via central differences."""
        manip = _compute_manipulability()
        cost = -manip

        grad = np.zeros(n_qpos, dtype=np.float64)
        original_qpos = data.qpos[qpos_indices].copy()

        for i in range(n_qpos):
            data.qpos[qpos_indices[i]] = original_qpos[i] + finite_diff_eps
            mujoco.mj_fwdKinematics(model, data)
            manip_plus = _compute_manipulability()

            data.qpos[qpos_indices[i]] = original_qpos[i] - finite_diff_eps
            mujoco.mj_fwdKinematics(model, data)
            manip_minus = _compute_manipulability()

            grad[i] = -(manip_plus - manip_minus) / (2 * finite_diff_eps)
            data.qpos[qpos_indices[i]] = original_qpos[i]

        mujoco.mj_fwdKinematics(model, data)
        return cost, grad

    return objective


# =============================================================================
# MuJoCo IK Solver Implementation
# =============================================================================


class MuJoCoIKSolver(InverseKinematicsSolver):
    """MuJoCo-based inverse kinematics solver.

    This class provides MuJoCo-specific implementations of the abstract methods
    defined in InverseKinematicsSolver. The iterative algorithms (DLS, SDLS,
    SVD_SMOOTH) are implemented in the base class and work with any physics backend.

    The solver supports both position-level IK (finding joint angles for target poses)
    and differential IK (computing joint velocities/accelerations from Cartesian rates).

    Joint Type Support:
        All MuJoCo joint types are fully supported:

        - **Hinge**: 1 qpos (angle), 1 qvel. Standard clipping limits.
        - **Slide**: 1 qpos (position), 1 qvel. Standard clipping limits.
        - **Ball**: 4 qpos (quaternion), 3 qvel. Cone limit projection when limited.
        - **Free**: 7 qpos (pos + quat), 6 qvel. NO limits enforced.

    Algorithms:
        Four algorithms with different speed/accuracy/robustness tradeoffs:

        - **DLS (Damped Least-Squares)**: Default. Fastest, O(n²) per iteration.
          Uses global damping λ. Best for real-time applications.
        - **SDLS (Selectively Damped Least-Squares)**: Adaptive per-singular-value
          damping. Better singularity handling at slight performance cost.
        - **SVD_SMOOTH (Smooth Truncated SVD)**: C² continuous activation near
          singularities. Best for smooth trajectory tracking.
        - **L-BFGS-B**: Quasi-Newton optimizer with explicit joint limits for
          hinge/slide joints. Most accurate but slower.

    Position-Only IK:
        To solve for position without orientation constraints, either:

        1. Don't provide orientation when creating IKTarget::

               IKTarget.from_site_name(model, "ee", [0.3, 0.1, 0.5])

        2. Set orientation_weight=0.0 to disable orientation even if provided.

    Differential IK:
        When an IKTarget contains velocity/acceleration data (via ``with_velocities()``
        and ``with_accelerations()`` methods), the solver automatically computes
        joint velocities and/or accelerations:

        - **Velocity IK**: q̇ = J⁺ẋ (using MuJoCo's ``mj_jacSite`` for Jacobian)
        - **Acceleration IK**: q̈ = J⁺(ẍ - J̇q̇) (using MuJoCo's ``mj_jacDot`` for J̇)

        Example::

            target = IKTarget.from_site_name(model, "ee", positions)
            target = target.with_velocities(linear=velocities)
            result = solver.solve(target)
            # result.joint_velocities is populated

    Warning:
        **L-BFGS-B with ball/free joints**: The L-BFGS-B algorithm has fundamental
        limitations when used with quaternion-based joints (ball, free). Quaternions
        live on the 3-sphere S³, a non-Euclidean manifold, but L-BFGS-B assumes
        flat Euclidean parameter space. The current implementation uses projection
        (normalization) as a workaround, but this degrades convergence properties.

        For ball/free joints, prefer DLS, SDLS, or SVD_SMOOTH which work correctly
        in velocity space. If you must use L-BFGS-B with quaternion joints, expect
        reduced accuracy (typically 5-10cm position error vs <1mm for iterative methods).

    Attributes:
        model (MjModel): MuJoCo model (read-only reference).
        data (MjData): MuJoCo data (modified during solve calls).
        config (IKConfig): Configuration with algorithm parameters.
        null_space_objective: Optional secondary objective for redundant systems.
        algorithm (str): Current algorithm name (lowercase).
        num_joints (int): Number of controlled joints.
        num_dofs (int): Number of velocity-space DOFs.
        num_qpos (int): Total number of position coordinates.
        joint_names (List[str]): Names of controlled joints.
        joint_types (List[JointType]): Types of controlled joints.
        qpos_indices (NDArray): Indices into full qpos array.
        qvel_indices (NDArray): Indices into full qvel array.
        joint_limits_lower (NDArray): Lower joint limits (-inf for unlimited).
        joint_limits_upper (NDArray): Upper joint limits (+inf for unlimited).

    Example:
        >>> # Position-only IK (no orientation)
        >>> target = IKTarget.from_site_name(model, "end_effector", [0.3, 0.1, 0.5])
        >>> result = solver.solve(target)
        >>>
        >>> # Full pose IK (position + orientation)
        >>> target = IKTarget.from_site_name(
        ...     model, "end_effector", [0.3, 0.1, 0.5],
        ...     orientation=[1, 0, 0, 0]  # wxyz quaternion
        ... )
        >>>
        >>> # Using config presets
        >>> solver = MuJoCoIKSolver(model, data, config=IKConfig.fast())
        >>> solver = MuJoCoIKSolver(model, data, config=IKConfig.accurate())
        >>>
        >>> # Custom config
        >>> config = IKConfig(algorithm=IKAlgorithm.SVD_SMOOTH, tolerance=1e-5)
        >>> solver = MuJoCoIKSolver(model, data, config=config)
        >>>
        >>> # Differential IK
        >>> target_traj = target.with_velocities(linear=velocities)
        >>> result = solver.solve(target_traj)
        >>> print(result.joint_velocities.shape)  # (num_dofs,) or (T, num_dofs)
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        joint_names: Optional[List[str]] = None,
        config: Optional[IKConfig] = None,
        null_space_objective: Optional[NullSpaceObjective] = None,
    ):
        """Initialize MuJoCo IK solver.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (will be modified during solve).
            joint_names: Names of joints to control. If None, uses all joints.
            config: IKConfig with algorithm parameters. Defaults to IKConfig().
            null_space_objective: Optional secondary objective for redundant systems.
        """
        self._model = model
        self._data = data

        # Use default config if none provided
        self._config = config if config is not None else IKConfig()
        self.null_space_objective = null_space_objective

        if self._config.algorithm == IKAlgorithm.LBFGSB and not _SCIPY_AVAILABLE:
            raise ImportError(
                "L-BFGS-B algorithm requires scipy. Install with: pip install scipy"
            )

        # Get joint info
        if joint_names is None:
            self._joint_ids = np.arange(model.njnt)
            self._joint_names = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                for i in range(model.njnt)
            ]
        else:
            from exoforge_control.model_names import find_id

            # Accepts "tmj_hinge_x" or "_tmj_hinge_x" (attach prefix)
            self._joint_ids = np.array(
                [find_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
            )
            if np.any(self._joint_ids < 0):
                missing = [
                    name for name, jid in zip(joint_names, self._joint_ids) if jid < 0
                ]
                raise ValueError(f"Joints not found in model: {missing}")
            self._joint_names = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(jid))
                for jid in self._joint_ids
            ]

        # Build joint type info and indices
        self._build_joint_indices()

        # Warn about L-BFGS-B with quaternion joints
        if self._config.algorithm == IKAlgorithm.LBFGSB:
            has_quaternion_joints = any(jt.has_quaternion for jt in self._joint_types)
            if has_quaternion_joints:
                import warnings

                warnings.warn(
                    "L-BFGS-B algorithm has reduced accuracy with ball/free joints "
                    "due to the non-Euclidean manifold of quaternions. "
                    "Consider using 'dls', 'sdls', or 'svd_smooth' for better convergence.",
                    UserWarning,
                    stacklevel=2,
                )

        # Pre-allocate Jacobian arrays (reused across solves)
        self._jac_pos = np.zeros((3, model.nv), dtype=np.float64)
        self._jac_rot = np.zeros((3, model.nv), dtype=np.float64)
        # Pre-allocate Jacobian derivative arrays for acceleration-level IK
        self._jac_dot_pos = np.zeros((3, model.nv), dtype=np.float64)
        self._jac_dot_rot = np.zeros((3, model.nv), dtype=np.float64)

    def _build_joint_indices(self) -> None:
        """Build qpos/qvel index arrays and joint type info for all joint types."""
        qpos_indices: List[int] = []
        qvel_indices: List[int] = []
        joint_types: List[JointType] = []
        qpos_lower: List[float] = []
        qpos_upper: List[float] = []
        quaternion_qpos_starts: List[int] = []  # Start index of quaternion in qpos
        # Store (local_qpos_start, cone_angle) for limited ball joints
        ball_joint_limits: List[Tuple[int, float]] = []

        for jid in self._joint_ids:
            mj_type = self._model.jnt_type[jid]
            jtype = _mj_joint_type_to_joint_type(mj_type)
            joint_types.append(jtype)

            qpos_adr = self._model.jnt_qposadr[jid]
            qvel_adr = self._model.jnt_dofadr[jid]
            is_limited = self._model.jnt_limited[jid]

            if jtype == JointType.FREE:
                # 7 qpos (pos xyz + quat wxyz), 6 qvel (lin + ang)
                # NO limits enforced for free joints
                qpos_indices.extend(range(qpos_adr, qpos_adr + 7))
                qvel_indices.extend(range(qvel_adr, qvel_adr + 6))
                # Position: no limits, Quaternion: no limits
                qpos_lower.extend([-np.inf] * 7)
                qpos_upper.extend([np.inf] * 7)
                # Track quaternion position (starts at index 3 within the 7)
                quaternion_qpos_starts.append(len(qpos_indices) - 4)

            elif jtype == JointType.BALL:
                # 4 qpos (quaternion wxyz), 3 qvel (angular velocity)
                qpos_start = len(qpos_indices)  # Local index before extending
                qpos_indices.extend(range(qpos_adr, qpos_adr + 4))
                qvel_indices.extend(range(qvel_adr, qvel_adr + 3))
                # Ball joint limits are cone angles, not per-element limits
                # Store -inf/inf for qpos, handle cone limit separately
                qpos_lower.extend([-np.inf] * 4)
                qpos_upper.extend([np.inf] * 4)
                quaternion_qpos_starts.append(qpos_start)
                if is_limited:
                    cone_angle = self._model.jnt_range[jid, 1]
                    ball_joint_limits.append((qpos_start, cone_angle))

            else:  # HINGE or SLIDE
                # 1 qpos, 1 qvel
                qpos_indices.append(qpos_adr)
                qvel_indices.append(qvel_adr)
                if is_limited:
                    qpos_lower.append(self._model.jnt_range[jid, 0])
                    qpos_upper.append(self._model.jnt_range[jid, 1])
                else:
                    qpos_lower.append(-np.inf)
                    qpos_upper.append(np.inf)

        self._qpos_indices = np.array(qpos_indices, dtype=np.intp)
        self._qvel_indices = np.array(qvel_indices, dtype=np.intp)
        self._joint_types = joint_types
        self._qpos_lower = np.array(qpos_lower, dtype=np.float64)
        self._qpos_upper = np.array(qpos_upper, dtype=np.float64)
        self._quaternion_qpos_starts = quaternion_qpos_starts
        self._ball_joint_limits = ball_joint_limits  # List of (qpos_start, cone_angle)

    # =========================================================================
    # Public API
    # =========================================================================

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
        qpos = self._init_qpos(initial_qpos)

        if isinstance(targets, MultiIKTarget):
            return self._solve_multi_target(targets, qpos)
        else:
            # Unified handling for IKTarget (T>=1) and List[IKTarget]
            return self._solve_targets(targets, qpos, warm_start)

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def num_joints(self) -> int:
        """Number of controlled joints."""
        return len(self._joint_ids)

    @property
    def num_dofs(self) -> int:
        """Number of velocity-space DOFs."""
        return len(self._qvel_indices)

    @property
    def num_qpos(self) -> int:
        """Total number of position coordinates."""
        return len(self._qpos_indices)

    @property
    def joint_names(self) -> List[str]:
        """Names of controlled joints."""
        return self._joint_names

    @property
    def joint_types(self) -> List[JointType]:
        """Types of controlled joints."""
        return self._joint_types

    @property
    def qpos_indices(self) -> NDArray[np.intp]:
        """Indices into full qpos array."""
        return self._qpos_indices

    @property
    def qvel_indices(self) -> NDArray[np.intp]:
        """Indices into full qvel array."""
        return self._qvel_indices

    @property
    def joint_limits_lower(self) -> np.ndarray:
        """Lower joint limits."""
        return self._qpos_lower

    @property
    def joint_limits_upper(self) -> np.ndarray:
        """Upper joint limits."""
        return self._qpos_upper

    @property
    def algorithm(self) -> str:
        """Current algorithm name."""
        return self._config.algorithm.name.lower()

    # =========================================================================
    # Abstract Method Implementations
    # =========================================================================

    def _forward_kinematics(self, qpos: np.ndarray) -> None:
        """Update MuJoCo kinematic state."""
        self._data.qpos[self._qpos_indices] = qpos
        mujoco.mj_fwdKinematics(self._model, self._data)

    def _get_end_effector_pose(
        self, object_id: int, target_type: TargetType
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get current end-effector pose from MuJoCo data."""
        if target_type == TargetType.SITE:
            pos = self._data.site_xpos[object_id]
            rot = self._data.site_xmat[object_id].reshape(3, 3)
        elif target_type == TargetType.BODY:
            pos = self._data.xpos[object_id]
            rot = self._data.xmat[object_id].reshape(3, 3)
        else:  # GEOM
            pos = self._data.geom_xpos[object_id]
            rot = self._data.geom_xmat[object_id].reshape(3, 3)
        return pos, rot

    def _compute_jacobians(
        self, object_id: int, target_type: TargetType
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute MuJoCo Jacobians and extract controlled DOF columns."""
        if target_type == TargetType.SITE:
            mujoco.mj_jacSite(
                self._model, self._data, self._jac_pos, self._jac_rot, object_id
            )
        elif target_type == TargetType.BODY:
            mujoco.mj_jacBody(
                self._model, self._data, self._jac_pos, self._jac_rot, object_id
            )
        else:  # GEOM
            mujoco.mj_jacGeom(
                self._model, self._data, self._jac_pos, self._jac_rot, object_id
            )

        return (
            self._jac_pos[:, self._qvel_indices],
            self._jac_rot[:, self._qvel_indices],
        )

    def _compute_jacobian_derivatives(
        self, object_id: int, target_type: TargetType, qvel: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute time derivative of Jacobians (J̇) using MuJoCo's mj_jacDot.

        This method computes dJ/dt given current joint velocities, enabling
        acceleration-level inverse kinematics: q̈ = J⁺(ẍ - J̇q̇).

        MuJoCo's mj_jacDot efficiently computes the Jacobian derivative at a
        point attached to a body, accounting for all velocity-dependent effects.

        Note:
            This method requires that forward kinematics has been called
            (via ``_forward_kinematics``) before invocation. It will also call
            ``mj_fwdVelocity`` internally after setting velocities in data.qvel.

        Args:
            object_id: ID of the target object (site, body, or geom).
            target_type: Type of target object (SITE, BODY, or GEOM).
            qvel: Joint velocities in velocity-space, shape (num_dofs,).
                These are set into data.qvel at the controlled indices.

        Returns:
            Tuple of (jac_dot_pos, jac_dot_rot), each shape (3, num_dofs).
            These represent the time derivatives of the position and rotation
            Jacobians at the target point.
        """
        # Set velocities in MuJoCo data for mj_fwdVelocity
        full_qvel = np.zeros(self._model.nv, dtype=np.float64)
        full_qvel[self._qvel_indices] = qvel
        self._data.qvel[:] = full_qvel

        # Run forward velocity to compute velocity-dependent quantities
        mujoco.mj_fwdVelocity(self._model, self._data)

        # Get the point for Jacobian computation based on target type
        if target_type == TargetType.SITE:
            point = self._data.site_xpos[object_id]
            body_id = self._model.site_bodyid[object_id]
        elif target_type == TargetType.BODY:
            point = self._data.xpos[object_id]
            body_id = object_id
        else:  # GEOM
            point = self._data.geom_xpos[object_id]
            body_id = self._model.geom_bodyid[object_id]

        # Compute Jacobian derivatives using mj_jacDot
        # mj_jacDot computes dJ/dt at the given point attached to body
        mujoco.mj_jacDot(
            self._model,
            self._data,
            self._jac_dot_pos,
            self._jac_dot_rot,
            point,
            body_id,
        )

        return (
            self._jac_dot_pos[:, self._qvel_indices],
            self._jac_dot_rot[:, self._qvel_indices],
        )

    def _integrate_position(
        self, qpos: np.ndarray, dq: np.ndarray, dt: float = 1.0
    ) -> np.ndarray:
        """Integrate velocity using MuJoCo's mj_integratePos for proper quaternion handling."""
        # Copy to full qpos array for mj_integratePos
        full_qpos = self._data.qpos.copy()
        full_qvel = np.zeros(self._model.nv, dtype=np.float64)

        full_qpos[self._qpos_indices] = qpos
        full_qvel[self._qvel_indices] = self._config.step_scale * dq

        # MuJoCo handles quaternion integration correctly
        mujoco.mj_integratePos(self._model, full_qpos, full_qvel, dt)

        return full_qpos[self._qpos_indices]

    def _apply_joint_limits(self, qpos: np.ndarray) -> np.ndarray:
        """Apply joint limits with special handling for ball/free joints.

        - Hinge/Slide: standard clipping
        - Ball: cone limit projection (if limited)
        - Free: NO limits enforced
        """
        qpos = qpos.copy()

        # Standard clipping for hinge/slide (inf bounds have no effect)
        qpos = np.clip(qpos, self._qpos_lower, self._qpos_upper)

        # Ball joint cone limit projection
        for quat_start, cone_angle in self._ball_joint_limits:
            quat = qpos[quat_start : quat_start + 4]

            # Project quaternion onto cone
            qpos[quat_start : quat_start + 4] = self._project_quaternion_cone(
                quat, cone_angle
            )

        return qpos

    def _project_quaternion_cone(
        self, quat: np.ndarray, cone_angle: float
    ) -> np.ndarray:
        """Project quaternion onto cone limit (half-angle constraint).

        The cone limit restricts the rotation angle from identity.
        For quaternion q = [w, x, y, z], the rotation angle θ = 2*arccos(|w|).
        Cone limit means θ ≤ cone_angle.
        """
        if cone_angle >= np.pi:
            return quat  # No effective limit

        # Ensure positive w (shortest path)
        if quat[0] < 0:
            quat = -quat

        # Current rotation angle
        w = np.clip(quat[0], -1.0, 1.0)
        angle = 2.0 * np.arccos(w)

        if angle <= cone_angle:
            return quat  # Within limit

        # Project onto cone boundary
        v = quat[1:]
        v_norm = np.linalg.norm(v)
        if v_norm < 1e-10:
            return np.array([1.0, 0.0, 0.0, 0.0])

        # New quaternion at cone boundary
        half_angle = cone_angle / 2.0
        new_w = np.cos(half_angle)
        new_v = np.sin(half_angle) * (v / v_norm)

        return np.array([new_w, new_v[0], new_v[1], new_v[2]])

    def _normalize_quaternions(self, qpos: np.ndarray) -> np.ndarray:
        """Normalize all quaternion components in qpos."""
        qpos = qpos.copy()
        for quat_start in self._quaternion_qpos_starts:
            quat = qpos[quat_start : quat_start + 4]
            norm = np.linalg.norm(quat)
            if norm > 1e-10:
                qpos[quat_start : quat_start + 4] = quat / norm
        return qpos

    def _compute_orientation_error(
        self, current_rot: np.ndarray, target_quat: np.ndarray
    ) -> np.ndarray:
        """Compute orientation error as axis-angle using MuJoCo quaternion ops."""
        current_quat = np.zeros(4)
        mujoco.mju_mat2Quat(current_quat, current_rot.flatten())

        # q_err = q_target * q_current^{-1}
        current_quat_inv = current_quat.copy()
        current_quat_inv[1:] *= -1

        error_quat = np.zeros(4)
        mujoco.mju_mulQuat(error_quat, target_quat, current_quat_inv)

        # Ensure shortest path
        if error_quat[0] < 0:
            error_quat *= -1

        # Log map: 2 * arctan2(|v|, w) * v / |v|
        v = error_quat[1:]
        w = error_quat[0]
        v_norm = np.linalg.norm(v)

        if v_norm < 1e-10:
            return np.zeros(3)

        angle = 2 * np.arctan2(v_norm, w)
        return angle * v / v_norm

    # =========================================================================
    # Internal: High-Level Dispatch
    # =========================================================================

    def _solve_targets(
        self,
        targets: Union[IKTarget, List[IKTarget]],
        qpos: np.ndarray,
        warm_start: bool,
    ) -> IKResult:
        """Unified solver for sequential targets (single-point, trajectory, or list).

        Treats scalars (T=1) as single-element arrays internally, then squeezes
        output for scalar-style IKResult when T=1.

        If the target contains velocity/acceleration data (differential IK),
        joint velocities/accelerations are computed in the same loop for efficiency.

        Args:
            targets: Single IKTarget (T>=1) or List[IKTarget].
            qpos: Initial joint positions.
            warm_start: Use previous solution as initial guess for next timestep.

        Returns:
            IKResult with scalar format if T=1, trajectory format if T>1.
            Includes joint_velocities/accelerations if target has velocity/acceleration data.
        """
        # Normalize input to common iteration format
        if isinstance(targets, IKTarget):
            num_steps = targets.num_timesteps
            target_names = [targets.name]
            is_ik_target = True
            has_orientation = targets.has_orientation
            positions = targets.target_positions  # Shape (T, 3)
            orientations = targets.target_orientations  # Shape (T, 4) or None
            target_type = targets.target_type
            object_id = targets.object_id
            pos_w = targets.position_weight
            ori_w = targets.orientation_weight
            # Differential IK data
            has_velocities = targets.has_velocities
            has_accelerations = targets.has_accelerations
            velocities = targets.target_velocities
            angular_velocities = targets.target_angular_velocities
            accelerations = targets.target_accelerations
            angular_accelerations = targets.target_angular_accelerations
        else:
            targets = list(targets)
            num_steps = len(targets)
            target_names = [t.name for t in targets]
            is_ik_target = False
            # For list of targets, check first target for differential IK
            has_velocities = targets[0].has_velocities if targets else False
            has_accelerations = targets[0].has_accelerations if targets else False

        # Pre-allocate result arrays
        n_qpos = len(self._qpos_indices)
        n_dofs = self.num_dofs
        joint_positions = np.empty((num_steps, n_qpos), dtype=np.float64)
        position_errors = np.empty((num_steps, 1), dtype=np.float64)
        orientation_errors = np.empty((num_steps, 1), dtype=np.float64)
        converged_arr = np.empty(num_steps, dtype=bool)
        iterations_arr = np.empty(num_steps, dtype=np.int32)

        # Pre-allocate differential IK arrays if needed
        joint_velocities: Optional[np.ndarray] = None
        joint_accelerations: Optional[np.ndarray] = None
        if has_velocities:
            joint_velocities = np.empty((num_steps, n_dofs), dtype=np.float64)
        if has_accelerations:
            joint_accelerations = np.empty((num_steps, n_dofs), dtype=np.float64)

        initial_qpos = qpos.copy()
        prev_qvel = np.zeros(n_dofs, dtype=np.float64)  # For acceleration computation

        for t in range(num_steps):
            # Extract target data for timestep t
            if is_ik_target:
                pos = positions[t]
                ori = orientations[t] if has_orientation else None
                vel = velocities[t] if velocities is not None else None
                ang_vel = (
                    angular_velocities[t] if angular_velocities is not None else None
                )
                acc = accelerations[t] if accelerations is not None else None
                ang_acc = (
                    angular_accelerations[t]
                    if angular_accelerations is not None
                    else None
                )
            else:
                target = targets[t]
                pos = target.target_position
                ori = target.target_orientation
                target_type = target.target_type
                object_id = target.object_id
                pos_w = target.position_weight
                ori_w = target.orientation_weight
                vel = (
                    target.target_velocities[0]
                    if target.target_velocities is not None
                    else None
                )
                ang_vel = (
                    target.target_angular_velocities[0]
                    if target.target_angular_velocities is not None
                    else None
                )
                acc = (
                    target.target_accelerations[0]
                    if target.target_accelerations is not None
                    else None
                )
                ang_acc = (
                    target.target_angular_accelerations[0]
                    if target.target_angular_accelerations is not None
                    else None
                )

            current_qpos = qpos if warm_start else initial_qpos.copy()

            qpos, iterations, converged, pos_err, ori_err = self._solve_single(
                qpos=current_qpos,
                target_position=pos,
                target_orientation=ori,
                target_type=target_type,
                object_id=object_id,
                position_weight=pos_w,
                orientation_weight=ori_w,
            )

            joint_positions[t] = qpos
            position_errors[t, 0] = pos_err
            orientation_errors[t, 0] = ori_err
            converged_arr[t] = converged
            iterations_arr[t] = iterations

            # Compute joint velocities from differential IK if target has velocity data
            if has_velocities and joint_velocities is not None:
                qvel = self._compute_joint_velocities_single(
                    qpos=qpos,
                    target_velocity=vel if vel is not None else np.zeros(3),
                    object_id=object_id,
                    target_type=target_type,
                    target_angular_velocity=ang_vel,
                    position_weight=pos_w,
                    orientation_weight=ori_w,
                    has_orientation=ang_vel is not None,
                )
                joint_velocities[t] = qvel
            else:
                qvel = prev_qvel

            # Compute joint accelerations if target has acceleration data
            if has_accelerations and joint_accelerations is not None:
                qacc = self._compute_joint_accelerations_single(
                    qpos=qpos,
                    qvel=qvel,
                    target_acceleration=acc if acc is not None else np.zeros(3),
                    object_id=object_id,
                    target_type=target_type,
                    target_angular_acceleration=ang_acc,
                    position_weight=pos_w,
                    orientation_weight=ori_w,
                    has_orientation=ang_acc is not None,
                )
                joint_accelerations[t] = qacc

            prev_qvel = qvel

        # Squeeze to scalar format for T=1 (maintains IKResult.is_trajectory logic)
        if num_steps == 1:
            return IKResult(
                joint_positions=joint_positions[0],  # (n_qpos,) - 1D
                position_errors=position_errors[0],  # (1,)
                orientation_errors=orientation_errors[0],  # (1,)
                converged=bool(converged_arr[0]),  # scalar bool
                iterations=int(iterations_arr[0]),  # scalar int
                joint_names=self._joint_names,
                target_names=target_names,
                joint_velocities=(
                    joint_velocities[0] if joint_velocities is not None else None
                ),
                joint_accelerations=(
                    joint_accelerations[0] if joint_accelerations is not None else None
                ),
            )

        return IKResult(
            joint_positions=joint_positions,  # (T, n_qpos) - 2D
            position_errors=position_errors,
            orientation_errors=orientation_errors,
            converged=converged_arr,
            iterations=iterations_arr,
            joint_names=self._joint_names,
            target_names=target_names,
            joint_velocities=joint_velocities,
            joint_accelerations=joint_accelerations,
        )

    def _solve_multi_target(
        self, multi_target: MultiIKTarget, qpos: np.ndarray
    ) -> IKResult:
        """Solve for MultiIKTarget (simultaneous multi-target).

        Note:
            TODO:Differential IK (velocity/acceleration computation) is not yet supported
            for MultiIKTarget. The returned result will have joint_velocities=None
            and joint_accelerations=None.
        """
        targets = multi_target.targets
        qpos, iterations, converged = self._solve_multi(qpos, targets)
        pos_errors, ori_errors = self._compute_errors_multi(qpos, targets)

        return IKResult(
            joint_positions=qpos,
            position_errors=pos_errors,
            orientation_errors=ori_errors,
            converged=converged,
            iterations=iterations,
            joint_names=self._joint_names,
            target_names=[t.name for t in targets],
            joint_velocities=None,  # Multi-target differential IK not yet supported
            joint_accelerations=None,
        )

    # =========================================================================
    # Internal: Single-Target Solver
    # =========================================================================

    def _solve_single(
        self,
        qpos: np.ndarray,
        target_position: np.ndarray,
        target_orientation: Optional[np.ndarray],
        target_type: TargetType,
        object_id: int,
        position_weight: float,
        orientation_weight: float,
    ) -> Tuple[np.ndarray, int, bool, float, float]:
        """Dispatch single-target solve to algorithm-specific method."""
        if self._config.algorithm == IKAlgorithm.LBFGSB:
            return self._solve_lbfgsb_single(
                qpos,
                target_position,
                target_orientation,
                target_type,
                object_id,
                position_weight,
                orientation_weight,
            )
        else:
            return self._solve_iterative_single(
                qpos,
                target_position,
                target_orientation,
                target_type,
                object_id,
                position_weight,
                orientation_weight,
            )

    # =========================================================================
    # Future Enhancement: Riemannian L-BFGS-B for Quaternion Joints
    # =========================================================================
    #
    # The current L-BFGS-B implementation has reduced accuracy with ball/free
    # joints because quaternions live on S³ (unit 3-sphere), not Euclidean space.
    #
    # To properly optimize over SO(3), implement Riemannian L-BFGS using:
    #
    #   import pymanopt
    #   from pymanopt.manifolds import Product, Euclidean, Sphere
    #   from pymanopt.optimizers import ConjugateGradient
    #
    #   # Build product manifold: R^n for hinge/slide, S³ for each quaternion
    #   manifolds = []
    #   for jtype in self._joint_types:
    #       if jtype in (JointType.HINGE, JointType.SLIDE):
    #           manifolds.append(Euclidean(1))
    #       elif jtype == JointType.BALL:
    #           manifolds.append(Sphere(4))  # Unit quaternion lives on S³
    #       elif jtype == JointType.FREE:
    #           manifolds.append(Euclidean(3))  # Position
    #           manifolds.append(Sphere(4))     # Quaternion
    #
    #   manifold = Product(manifolds)
    #
    #   @pymanopt.function.numpy(manifold)
    #   def cost(x):
    #       qpos = self._manifold_to_qpos(x)
    #       # ... compute IK cost
    #       return cost_value
    #
    #   problem = pymanopt.Problem(manifold, cost)
    #   optimizer = ConjugateGradient()
    #   result = optimizer.run(problem, initial_point=x0)
    #
    # This approach respects the manifold structure and provides proper convergence.
    # See: Absil et al., "Optimization Algorithms on Matrix Manifolds" (2008)
    # =========================================================================

    def _solve_lbfgsb_single(
        self,
        qpos: np.ndarray,
        target_position: np.ndarray,
        target_orientation: Optional[np.ndarray],
        target_type: TargetType,
        object_id: int,
        position_weight: float,
        orientation_weight: float,
    ) -> Tuple[np.ndarray, int, bool, float, float]:
        """Single-target L-BFGS-B IK solver with quaternion projection.

        Warning:
            This method has reduced accuracy with ball/free joints due to the
            non-Euclidean manifold of quaternions. See class docstring for details.
        """
        has_orientation = target_orientation is not None
        ori_scale = orientation_weight / self._config.position_orientation_ratio
        iteration_count = [0]

        def objective(q: np.ndarray) -> float:
            # Project quaternions before evaluation
            q = self._normalize_quaternions(q)
            self._forward_kinematics(q)

            pos_error, ori_error, _, _ = self._compute_error(
                target_position, target_orientation, target_type, object_id
            )

            cost = 0.5 * position_weight**2 * np.dot(pos_error, pos_error)
            if has_orientation:
                cost += 0.5 * ori_scale**2 * np.dot(ori_error, ori_error)

            if self.null_space_objective is not None:
                ns_cost, _ = self.null_space_objective(q)
                cost += self._config.null_space_scale * ns_cost

            iteration_count[0] += 1
            return cost

        def gradient(q: np.ndarray) -> np.ndarray:
            q = self._normalize_quaternions(q)
            self._forward_kinematics(q)

            pos_error, ori_error, jac_pos, jac_rot = self._compute_error(
                target_position, target_orientation, target_type, object_id
            )

            # Gradient in qvel space
            grad_qvel = -(position_weight**2) * jac_pos.T @ pos_error
            if has_orientation:
                grad_qvel -= ori_scale**2 * jac_rot.T @ ori_error

            # Map qvel gradient to qpos gradient
            # For hinge/slide: 1-to-1, for ball/free: need Jacobian
            grad_qpos = self._qvel_to_qpos_gradient(q, grad_qvel)

            if self.null_space_objective is not None:
                _, ns_grad = self.null_space_objective(q)
                grad_qpos += self._config.null_space_scale * ns_grad

            return grad_qpos

        # Build bounds (only meaningful for hinge/slide)
        bounds = [
            (max(lo, -1e6), min(hi, 1e6))
            for lo, hi in zip(self._qpos_lower, self._qpos_upper)
        ]

        result = scipy_minimize(
            objective,
            qpos.copy(),
            method="L-BFGS-B",
            jac=gradient,
            bounds=bounds,
            options={
                "maxiter": self._config.max_iterations,
                "ftol": self._config.tolerance**2,
                "gtol": self._config.tolerance,
            },
        )

        # Final projection and error computation
        final_qpos = self._normalize_quaternions(result.x)
        final_qpos = self._apply_joint_limits(final_qpos)

        self._forward_kinematics(final_qpos)
        pos_error, ori_error, _, _ = self._compute_error(
            target_position, target_orientation, target_type, object_id
        )

        pos_err_norm = float(np.linalg.norm(pos_error))
        ori_err_norm = float(np.linalg.norm(ori_error)) if has_orientation else 0.0

        converged = pos_err_norm <= self._config.tolerance
        if has_orientation:
            converged = converged and ori_err_norm <= self._config.orientation_tolerance

        return final_qpos, iteration_count[0], converged, pos_err_norm, ori_err_norm

    def _qvel_to_qpos_gradient(
        self, qpos: np.ndarray, grad_qvel: np.ndarray
    ) -> np.ndarray:
        """Map velocity-space gradient to position-space gradient.

        For hinge/slide: direct mapping (1-to-1)
        For ball/free quaternions: use quaternion Jacobian
        """
        grad_qpos = np.zeros(len(qpos), dtype=np.float64)

        qpos_idx = 0
        qvel_idx = 0

        for jtype in self._joint_types:
            n_qpos = jtype.num_qpos
            n_qvel = jtype.num_qvel

            if jtype in (JointType.HINGE, JointType.SLIDE):
                # Direct 1-to-1 mapping
                grad_qpos[qpos_idx] = grad_qvel[qvel_idx]
            elif jtype == JointType.BALL:
                # Quaternion gradient: d(cost)/d(quat) from d(cost)/d(omega)
                # Simplified: use finite differences or approximate as identity
                # For L-BFGS-B, approximate mapping is often sufficient
                quat = qpos[qpos_idx : qpos_idx + 4]
                omega_grad = grad_qvel[qvel_idx : qvel_idx + 3]
                grad_qpos[qpos_idx : qpos_idx + 4] = self._omega_to_quat_gradient(
                    quat, omega_grad
                )
            elif jtype == JointType.FREE:
                # Position gradient: direct
                grad_qpos[qpos_idx : qpos_idx + 3] = grad_qvel[qvel_idx : qvel_idx + 3]
                # Quaternion gradient
                quat = qpos[qpos_idx + 3 : qpos_idx + 7]
                omega_grad = grad_qvel[qvel_idx + 3 : qvel_idx + 6]
                grad_qpos[qpos_idx + 3 : qpos_idx + 7] = self._omega_to_quat_gradient(
                    quat, omega_grad
                )

            qpos_idx += n_qpos
            qvel_idx += n_qvel

        return grad_qpos

    # =========================================================================
    # Internal: Multi-Target Solver
    # =========================================================================

    def _solve_multi(
        self, qpos: np.ndarray, targets: List[IKTarget]
    ) -> Tuple[np.ndarray, int, bool]:
        """Dispatch multi-target solve."""
        if self._config.algorithm == IKAlgorithm.LBFGSB:
            return self._solve_lbfgsb_multi(qpos, targets)
        else:
            return self._solve_iterative_multi(qpos, targets)

    def _solve_lbfgsb_multi(
        self, qpos: np.ndarray, targets: List[IKTarget]
    ) -> Tuple[np.ndarray, int, bool]:
        """Multi-target L-BFGS-B IK solver."""
        iteration_count = [0]

        def objective(q: np.ndarray) -> float:
            q = self._normalize_quaternions(q)
            self._forward_kinematics(q)
            error, _ = self._compute_error_and_jacobian_multi(targets)
            cost = 0.5 * np.dot(error, error)

            if self.null_space_objective is not None:
                ns_cost, _ = self.null_space_objective(q)
                cost += self._config.null_space_scale * ns_cost

            iteration_count[0] += 1
            return cost

        def gradient(q: np.ndarray) -> np.ndarray:
            q = self._normalize_quaternions(q)
            self._forward_kinematics(q)
            error, jacobian = self._compute_error_and_jacobian_multi(targets)
            grad_qvel = -jacobian.T @ error

            grad_qpos = self._qvel_to_qpos_gradient(q, grad_qvel)

            if self.null_space_objective is not None:
                _, ns_grad = self.null_space_objective(q)
                grad_qpos += self._config.null_space_scale * ns_grad

            return grad_qpos

        bounds = [
            (max(lo, -1e6), min(hi, 1e6))
            for lo, hi in zip(self._qpos_lower, self._qpos_upper)
        ]

        result = scipy_minimize(
            objective,
            qpos.copy(),
            method="L-BFGS-B",
            jac=gradient,
            bounds=bounds,
            options={
                "maxiter": self._config.max_iterations,
                "ftol": self._config.tolerance**2,
                "gtol": self._config.tolerance,
            },
        )

        final_qpos = self._normalize_quaternions(result.x)
        final_qpos = self._apply_joint_limits(final_qpos)

        self._forward_kinematics(final_qpos)
        error, _ = self._compute_error_and_jacobian_multi(targets)
        converged = self._check_convergence_multi(error, targets)

        return final_qpos, iteration_count[0], converged

    # =========================================================================
    # Internal: Error Computation
    # =========================================================================

    def _compute_errors_multi(
        self, qpos: np.ndarray, targets: List[IKTarget]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute final position and orientation errors for all targets."""
        self._forward_kinematics(qpos)

        pos_errors = np.zeros(len(targets))
        ori_errors = np.zeros(len(targets))

        for i, target in enumerate(targets):
            pos_error, ori_error, _, _ = self._compute_error(
                target.target_position,
                target.target_orientation,
                target.target_type,
                target.object_id,
            )
            pos_errors[i] = np.linalg.norm(pos_error)
            ori_errors[i] = np.linalg.norm(ori_error) if target.has_orientation else 0.0

        return pos_errors, ori_errors

    # =========================================================================
    # Internal: Utilities
    # =========================================================================

    def _init_qpos(self, initial_qpos: Optional[np.ndarray]) -> np.ndarray:
        """Initialize qpos array from argument or current model state."""
        if initial_qpos is not None:
            return np.asarray(initial_qpos, dtype=np.float64).copy()
        return self._data.qpos[self._qpos_indices].copy()
