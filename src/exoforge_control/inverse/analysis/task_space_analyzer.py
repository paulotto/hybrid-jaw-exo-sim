# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Task-Space Actuation Analyzer.

Analyzes task-space controllability by computing the effective actuation
matrix that maps actuator forces to task-space forces/wrenches.

Key Concepts:
    - **Moment Matrix (M)**: Maps actuator forces to joint torques: τ = M @ f
      Shape: (num_dofs, num_actuators)

    - **Task Jacobian (J)**: Maps joint velocities to task velocities: ẋ = J @ q̇
      Shape: (task_dim, num_dofs)
      Dual relationship: τ = Jᵀ @ F_task (virtual work principle)

    - **Effective Actuation Matrix**: Combines both to map actuator forces
      directly to task forces: F_task = (Jᵀ)⁺ @ M @ f
      Shape: (task_dim, num_actuators)

    The rank of the effective matrix determines task-space controllability:
        - rank < task_dim: Under-actuated (some task directions uncontrollable)
        - rank == task_dim: Fully actuated in task space
        - rank == task_dim with num_act > task_dim: Redundant

Unlike joint-space analysis where uncontrolled DOFs are obvious (zero rows
in M), task-space controllability requires SVD analysis of the effective
matrix. Additionally, the Jacobian is configuration-dependent, so
controllability can vary across the workspace (e.g., near singularities).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

logger = logging.getLogger(__name__)


class TaskSpaceActuationCase(Enum):
    """Classification of task-space actuation scenarios."""

    UNDER_ACTUATED = "under_actuated"  # rank(effective) < task_dim
    FULLY_ACTUATED = (
        "fully_actuated"  # rank(effective) == task_dim, num_act == task_dim
    )
    REDUNDANT = "redundant"  # rank(effective) == task_dim, num_act > task_dim


@dataclass(slots=True)
class TaskSpaceAnalysisResult:
    """
    Result from task-space controllability analysis.

    Provides detailed information about which task-space directions
    can be controlled by the available actuators.

    Attributes:
        effective_matrix: Task-space actuation matrix (Jᵀ)⁺ @ M.
            Shape: (task_dim, num_actuators) or (T, task_dim, num_actuators).
        singular_values: Singular values of effective matrix.
            Shape: (min(task_dim, num_act),) or (T, min(...)).
        task_rank: Effective rank (number of controllable directions).
            Scalar or (T,) array for trajectory.
        task_dim: Dimension of task space.
        num_actuators: Number of actuators.
        num_dofs: Number of joint-space DOFs.
        actuation_case: Classification of actuation scenario.
        controllable_directions: Unit vectors spanning controllable subspace.
            Columns of U from SVD for non-zero singular values.
            Shape: (task_dim, task_rank) or (T, task_dim, max_rank).
        uncontrollable_directions: Unit vectors spanning uncontrollable subspace.
            None if fully controllable, else (task_dim, task_dim - task_rank).
        condition_number: Condition number of effective matrix.
            High values indicate near-singularity.
        rank_tolerance: Tolerance used for rank determination.
        jacobian_condition: Condition number of the task Jacobian.
            Indicates proximity to kinematic singularities.
    """

    effective_matrix: NDArray[np.floating]
    singular_values: NDArray[np.floating]
    task_rank: int | NDArray[np.intp]
    task_dim: int
    num_actuators: int
    num_dofs: int
    actuation_case: TaskSpaceActuationCase
    controllable_directions: NDArray[np.floating]
    uncontrollable_directions: NDArray[np.floating] | None
    condition_number: float | NDArray[np.floating]
    rank_tolerance: float
    jacobian_condition: float | NDArray[np.floating] = field(default=np.inf)

    @property
    def num_timesteps(self) -> int:
        """Number of timesteps (1 for single-point)."""
        if self.effective_matrix.ndim == 2:
            return 1
        return self.effective_matrix.shape[0]

    @property
    def is_trajectory(self) -> bool:
        """Whether result contains trajectory data."""
        return self.effective_matrix.ndim == 3

    @property
    def controllability_ratio(self) -> float | NDArray[np.floating]:
        """
        Ratio of controllable dimensions to total task dimensions.

        1.0 = fully controllable, 0.0 = no control.
        """
        if isinstance(self.task_rank, np.ndarray):
            return self.task_rank.astype(np.float64) / self.task_dim
        return float(self.task_rank) / self.task_dim

    @property
    def is_fully_controllable(self) -> bool | NDArray[np.bool_]:
        """Whether all task dimensions are controllable."""
        if isinstance(self.task_rank, np.ndarray):
            return self.task_rank >= self.task_dim
        return self.task_rank >= self.task_dim

    @property
    def num_uncontrollable(self) -> int | NDArray[np.intp]:
        """Number of uncontrollable task dimensions."""
        if isinstance(self.task_rank, np.ndarray):
            return np.maximum(0, self.task_dim - self.task_rank).astype(np.intp)
        return max(0, self.task_dim - self.task_rank)

    def get_weak_directions(
        self, threshold: float = 0.1
    ) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
        """
        Get task directions with weak controllability.

        Weak directions have singular values < threshold * max_singular_value.
        These are poorly controllable even if not strictly uncontrollable.

        Args:
            threshold: Relative threshold for "weak" (default 10% of max).

        Returns:
            Tuple of (indices, directions) where indices are into singular_values
            and directions are the corresponding columns of U.
        """
        if self.is_trajectory:
            raise NotImplementedError(
                "get_weak_directions not yet implemented for trajectories. "
                "Index into result first: result[t].get_weak_directions()"
            )

        if len(self.singular_values) == 0:
            return np.array([], dtype=np.intp), np.zeros((self.task_dim, 0))

        max_sv = self.singular_values[0]
        if max_sv == 0:
            # All directions are weak
            return (
                np.arange(len(self.singular_values), dtype=np.intp),
                self.controllable_directions,
            )

        weak_mask = self.singular_values < threshold * max_sv
        weak_indices = np.where(weak_mask)[0].astype(np.intp)

        if len(weak_indices) == 0:
            return np.array([], dtype=np.intp), np.zeros((self.task_dim, 0))

        weak_directions = self.controllable_directions[:, weak_indices]
        return weak_indices, weak_directions

    def __getitem__(self, idx: int) -> TaskSpaceAnalysisResult:
        """Index into trajectory result."""
        if not self.is_trajectory:
            if idx != 0:
                raise IndexError("Single-point result only supports index 0")
            return self

        task_rank_val = (
            int(self.task_rank[idx])
            if isinstance(self.task_rank, np.ndarray)
            else self.task_rank
        )
        cond_val = (
            float(self.condition_number[idx])
            if isinstance(self.condition_number, np.ndarray)
            else self.condition_number
        )
        jac_cond_val = (
            float(self.jacobian_condition[idx])
            if isinstance(self.jacobian_condition, np.ndarray)
            else self.jacobian_condition
        )

        # Determine actuation case for this timestep
        if task_rank_val < self.task_dim:
            case = TaskSpaceActuationCase.UNDER_ACTUATED
        elif self.num_actuators > self.task_dim:
            case = TaskSpaceActuationCase.REDUNDANT
        else:
            case = TaskSpaceActuationCase.FULLY_ACTUATED

        # Extract uncontrollable directions if any
        if task_rank_val < self.task_dim and self.uncontrollable_directions is not None:
            # For trajectory, uncontrollable stored as (T, task_dim, max_uncontrollable)
            uncontrollable = self.uncontrollable_directions[idx]
            # Trim to actual uncontrollable count
            n_uncontrollable = self.task_dim - task_rank_val
            uncontrollable = uncontrollable[:, :n_uncontrollable]
        else:
            uncontrollable = None

        return TaskSpaceAnalysisResult(
            effective_matrix=self.effective_matrix[idx],
            singular_values=self.singular_values[idx],
            task_rank=task_rank_val,
            task_dim=self.task_dim,
            num_actuators=self.num_actuators,
            num_dofs=self.num_dofs,
            actuation_case=case,
            controllable_directions=self.controllable_directions[
                idx, :, :task_rank_val
            ],
            uncontrollable_directions=uncontrollable,
            condition_number=cond_val,
            rank_tolerance=self.rank_tolerance,
            jacobian_condition=jac_cond_val,
        )

    def get_worst_controllability_timestep(self) -> int:
        """Get timestep index with lowest controllability ratio."""
        if not self.is_trajectory:
            return 0
        ratios = self.controllability_ratio
        if isinstance(ratios, np.ndarray):
            return int(np.argmin(ratios))
        return 0

    def get_near_singular_timesteps(
        self, condition_threshold: float = 100.0
    ) -> NDArray[np.intp]:
        """Get timesteps where condition number exceeds threshold."""
        if not self.is_trajectory:
            if self.condition_number > condition_threshold:
                return np.array([0], dtype=np.intp)
            return np.array([], dtype=np.intp)

        if isinstance(self.condition_number, np.ndarray):
            return np.where(self.condition_number > condition_threshold)[0].astype(
                np.intp
            )
        return np.array([], dtype=np.intp)


class TaskSpaceAnalyzer(ABC):
    """
    Abstract base class for task-space controllability analysis.

    Analyzes the effective task-space actuation matrix to determine
    which task-space directions can be controlled by actuator forces.

    The analysis combines:
        1. Moment matrix M: τ = M @ f (actuator forces → joint torques)
        2. Task Jacobian J: ẋ = J @ q̇ (joint velocities → task velocities)

    To compute the effective matrix: F_task = (Jᵀ)⁺ @ M @ f

    Subclasses implement specific ways to compute the task Jacobian
    (e.g., from MuJoCo site/body Jacobians).
    """

    @abstractmethod
    def analyze(
        self,
        moment_matrix: NDArray[np.floating],
        task_jacobian: NDArray[np.floating],
        rank_tolerance: float = 1e-6,
    ) -> TaskSpaceAnalysisResult:
        """
        Analyze task-space controllability.

        Args:
            moment_matrix: Actuator moment arm matrix M where τ = M @ f.
                Shape: (num_dofs, num_actuators).
            task_jacobian: Task Jacobian J where ẋ = J @ q̇.
                Shape: (task_dim, num_dofs).
            rank_tolerance: Relative tolerance for rank determination.
                Singular values < rank_tolerance * max(sv) are treated as zero.

        Returns:
            TaskSpaceAnalysisResult with controllability analysis.
        """
        pass

    @staticmethod
    def compute_effective_matrix(
        moment_matrix: NDArray[np.floating],
        task_jacobian: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Compute effective task-space actuation matrix.

        The effective matrix maps actuator forces directly to task-space
        forces: F_task = effective @ f = (Jᵀ)⁺ @ M @ f

        Args:
            moment_matrix: (num_dofs, num_actuators) or (T, num_dofs, num_actuators)
            task_jacobian: (task_dim, num_dofs) or (T, task_dim, num_dofs)

        Returns:
            Effective matrix of shape (task_dim, num_actuators) or
            (T, task_dim, num_actuators).
        """
        is_batch = moment_matrix.ndim == 3

        if is_batch:
            # Batch computation
            T = moment_matrix.shape[0]
            task_dim = task_jacobian.shape[1]
            num_actuators = moment_matrix.shape[2]

            effective = np.empty((T, task_dim, num_actuators), dtype=np.float64)

            for t in range(T):
                J_t = task_jacobian[t] if task_jacobian.ndim == 3 else task_jacobian
                M_t = moment_matrix[t]
                # (Jᵀ)⁺ @ M
                J_T_pinv = np.linalg.pinv(J_t.T)  # (task_dim, num_dofs)
                effective[t] = J_T_pinv @ M_t

            return effective
        else:
            # Single computation
            J_T_pinv = np.linalg.pinv(task_jacobian.T)  # (task_dim, num_dofs)
            return J_T_pinv @ moment_matrix  # (task_dim, num_actuators)

    @staticmethod
    def _analyze_single(
        effective_matrix: NDArray[np.floating],
        task_jacobian: NDArray[np.floating],
        num_dofs: int,
        rank_tolerance: float,
    ) -> TaskSpaceAnalysisResult:
        """Analyze a single effective matrix."""
        task_dim, num_actuators = effective_matrix.shape

        # Handle edge case: no actuators
        if num_actuators == 0:
            return TaskSpaceAnalysisResult(
                effective_matrix=effective_matrix,
                singular_values=np.array([], dtype=np.float64),
                task_rank=0,
                task_dim=task_dim,
                num_actuators=0,
                num_dofs=num_dofs,
                actuation_case=TaskSpaceActuationCase.UNDER_ACTUATED,
                controllable_directions=np.zeros((task_dim, 0), dtype=np.float64),
                uncontrollable_directions=np.eye(task_dim, dtype=np.float64),
                condition_number=np.inf,
                rank_tolerance=rank_tolerance,
                jacobian_condition=np.linalg.cond(task_jacobian),
            )

        # SVD of effective matrix
        U, s, _Vh = np.linalg.svd(effective_matrix, full_matrices=True)

        # Determine rank using relative tolerance
        if len(s) > 0 and s[0] > 0:
            threshold = rank_tolerance * s[0]
            task_rank = int(np.sum(s > threshold))
        else:
            task_rank = 0

        # Condition number
        if task_rank > 0 and s[task_rank - 1] > 0:
            condition_number = float(s[0] / s[task_rank - 1])
        else:
            condition_number = np.inf

        # Controllable directions: columns of U for significant singular values
        controllable = U[:, :task_rank] if task_rank > 0 else np.zeros((task_dim, 0))

        # Uncontrollable directions: remaining columns of U
        if task_rank < task_dim:
            uncontrollable = U[:, task_rank:]
        else:
            uncontrollable = None

        # Classify actuation case
        if task_rank < task_dim:
            actuation_case = TaskSpaceActuationCase.UNDER_ACTUATED
        elif num_actuators > task_dim:
            actuation_case = TaskSpaceActuationCase.REDUNDANT
        else:
            actuation_case = TaskSpaceActuationCase.FULLY_ACTUATED

        # Jacobian condition number
        jac_cond = float(np.linalg.cond(task_jacobian))

        return TaskSpaceAnalysisResult(
            effective_matrix=effective_matrix,
            singular_values=s,
            task_rank=task_rank,
            task_dim=task_dim,
            num_actuators=num_actuators,
            num_dofs=num_dofs,
            actuation_case=actuation_case,
            controllable_directions=controllable,
            uncontrollable_directions=uncontrollable,
            condition_number=condition_number,
            rank_tolerance=rank_tolerance,
            jacobian_condition=jac_cond,
        )


class MuJoCoTaskSpaceAnalyzer(TaskSpaceAnalyzer):
    """
    MuJoCo-based task-space controllability analyzer.

    Computes task Jacobians using MuJoCo's mj_jacSite or mj_jacBody
    and analyzes controllability for end-effector or body-frame tasks.

    The task space can be:
        - Full pose (6D): position (x, y, z) + orientation (rx, ry, rz)
        - Position only (3D): just (x, y, z)
        - Custom subset via task_dims mask

    Example:
        >>> analyzer = MuJoCoTaskSpaceAnalyzer(
        ...     model, data,
        ...     site_name="incisal_point",
        ...     task_dims=[True, True, True, False, False, False],  # Position only
        ... )
        >>>
        >>> # Analyze at current configuration
        >>> result = analyzer.analyze_at_config(
        ...     q=data.qpos.copy(),
        ...     moment_matrix=id_result.actuator_moment_matrix,
        ... )
        >>>
        >>> print(f"Controllability: {result.controllability_ratio:.1%}")
        >>> print(f"Controllable directions: {result.task_rank}/{result.task_dim}")
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        site_name: str | None = None,
        body_name: str | None = None,
        task_dims: list[bool] | None = None,
        dof_indices: NDArray[np.intp] | None = None,
    ):
        """
        Initialize MuJoCo task-space analyzer.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (will be modified during Jacobian computation).
            site_name: Site for Jacobian computation (mutually exclusive with body_name).
            body_name: Body for Jacobian computation (mutually exclusive with site_name).
            task_dims: Which task dimensions to include [x, y, z, rx, ry, rz].
                True = include, False = exclude. Default: all True (6D pose).
            dof_indices: Indices of DOFs to consider. If None, uses all DOFs (model.nv).
                Use this when working with a subset of joints.

        Raises:
            ValueError: If neither or both site_name and body_name are provided.
        """
        import mujoco

        self._model = model
        self._data = data
        self._mujoco = mujoco

        # Validate site/body specification
        if (site_name is None) == (body_name is None):
            raise ValueError("Specify exactly one of site_name or body_name")

        if site_name is not None:
            self._site_id: int | None = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, site_name
            )
            if self._site_id == -1:
                raise ValueError(f"Site '{site_name}' not found in model")
            self._body_id: int | None = None
            self._target_name: str = site_name
        else:
            # body_name is guaranteed non-None here due to the XOR check above
            assert body_name is not None
            self._body_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, body_name
            )
            if self._body_id == -1:
                raise ValueError(f"Body '{body_name}' not found in model")
            self._site_id = None
            self._target_name = body_name

        # Task dimension selection
        if task_dims is None:
            task_dims = [True] * 6  # Full 6D pose
        if len(task_dims) != 6:
            raise ValueError(f"task_dims must have length 6, got {len(task_dims)}")
        self._task_dims = np.array(task_dims, dtype=bool)
        self._task_dim = int(np.sum(self._task_dims))

        if self._task_dim == 0:
            raise ValueError("At least one task dimension must be selected")

        # DOF indices
        if dof_indices is None:
            self._dof_indices = np.arange(model.nv, dtype=np.intp)
        else:
            self._dof_indices = np.asarray(dof_indices, dtype=np.intp)

        self._num_dofs = len(self._dof_indices)

        # Pre-allocate Jacobian arrays
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    @property
    def task_dim(self) -> int:
        """Selected task dimension."""
        return self._task_dim

    @property
    def full_task_dim(self) -> int:
        """Full task dimension (always 6 for pose)."""
        return 6

    @property
    def num_dofs(self) -> int:
        """Number of joint-space DOFs being considered."""
        return self._num_dofs

    @property
    def target_name(self) -> str:
        """Name of the site or body being analyzed."""
        return self._target_name

    @property
    def task_dim_names(self) -> list[str]:
        """Names of selected task dimensions."""
        all_names = ["x", "y", "z", "rx", "ry", "rz"]
        return [name for name, selected in zip(all_names, self._task_dims) if selected]

    def compute_task_jacobian(
        self,
        q: NDArray[np.floating] | None = None,
        qpos_indices: NDArray[np.intp] | None = None,
    ) -> NDArray[np.floating]:
        """
        Compute task Jacobian at current or specified configuration.

        Args:
            q: Joint positions. If None, uses current data.qpos.
                For trajectory: shape (T, num_qpos).
            qpos_indices: Indices into qpos for setting. Required if q is provided
                and doesn't cover full qpos.

        Returns:
            Task Jacobian of shape (task_dim, num_dofs) or (T, task_dim, num_dofs).
        """
        if q is None:
            # Use current configuration
            return self._compute_jacobian_current()

        if q.ndim == 1:
            # Single configuration
            return self._compute_jacobian_at(q, qpos_indices)
        else:
            # Trajectory
            T = q.shape[0]
            jacobians = np.empty((T, self._task_dim, self._num_dofs), dtype=np.float64)
            for t in range(T):
                jacobians[t] = self._compute_jacobian_at(q[t], qpos_indices)
            return jacobians

    def _compute_jacobian_current(self) -> NDArray[np.floating]:
        """Compute Jacobian at current data state."""
        mujoco = self._mujoco

        # Forward kinematics to update positions
        mujoco.mj_kinematics(self._model, self._data)

        # Compute full Jacobian
        self._jacp.fill(0)
        self._jacr.fill(0)

        if self._site_id is not None:
            mujoco.mj_jacSite(
                self._model, self._data, self._jacp, self._jacr, self._site_id
            )
        else:
            assert self._body_id is not None  # Guaranteed by __init__ logic
            mujoco.mj_jacBody(
                self._model, self._data, self._jacp, self._jacr, self._body_id
            )

        # Stack and select relevant DOFs and task dims
        full_jac = np.vstack([self._jacp, self._jacr])  # (6, nv)
        selected_jac = full_jac[self._task_dims][
            :, self._dof_indices
        ]  # (task_dim, num_dofs)

        return selected_jac.copy()

    def _compute_jacobian_at(
        self,
        q: NDArray[np.floating],
        qpos_indices: NDArray[np.intp] | None,
    ) -> NDArray[np.floating]:
        """Compute Jacobian at specified configuration."""
        # Set configuration
        if qpos_indices is not None:
            self._data.qpos[qpos_indices] = q
        else:
            self._data.qpos[:] = q

        return self._compute_jacobian_current()

    def analyze(
        self,
        moment_matrix: NDArray[np.floating],
        task_jacobian: NDArray[np.floating],
        rank_tolerance: float = 1e-6,
    ) -> TaskSpaceAnalysisResult:
        """
        Analyze task-space controllability.

        Args:
            moment_matrix: Shape (num_dofs, num_actuators).
            task_jacobian: Shape (task_dim, num_dofs).
            rank_tolerance: Relative tolerance for rank determination.

        Returns:
            TaskSpaceAnalysisResult with controllability analysis.
        """
        # Compute effective matrix
        effective = self.compute_effective_matrix(moment_matrix, task_jacobian)

        # Analyze
        return self._analyze_single(
            effective, task_jacobian, moment_matrix.shape[0], rank_tolerance
        )

    def analyze_at_config(
        self,
        q: NDArray[np.floating],
        moment_matrix: NDArray[np.floating],
        qpos_indices: NDArray[np.intp] | None = None,
        rank_tolerance: float = 1e-6,
    ) -> TaskSpaceAnalysisResult:
        """
        Compute Jacobian and analyze in one call.

        Convenience method that computes the task Jacobian at the given
        configuration and performs controllability analysis.

        Args:
            q: Joint positions (num_qpos,).
            moment_matrix: Actuator moment matrix (num_dofs, num_actuators).
            qpos_indices: Indices for setting qpos (if q is partial).
            rank_tolerance: Relative tolerance for rank determination.

        Returns:
            TaskSpaceAnalysisResult with controllability analysis.
        """
        task_jacobian = self.compute_task_jacobian(q, qpos_indices)
        return self.analyze(moment_matrix, task_jacobian, rank_tolerance)

    def analyze_trajectory(
        self,
        q_trajectory: NDArray[np.floating],
        moment_matrices: NDArray[np.floating],
        qpos_indices: NDArray[np.intp] | None = None,
        rank_tolerance: float = 1e-6,
    ) -> TaskSpaceAnalysisResult:
        """
        Analyze controllability across entire trajectory.

        Args:
            q_trajectory: Joint positions (T, num_qpos).
            moment_matrices: Moment matrices (T, num_dofs, num_actuators) or
                (num_dofs, num_actuators) if constant.
            qpos_indices: Indices for setting qpos.
            rank_tolerance: Relative tolerance for rank determination.

        Returns:
            TaskSpaceAnalysisResult with trajectory-wide analysis.
        """
        T = q_trajectory.shape[0]
        num_actuators = moment_matrices.shape[-1] if moment_matrices.ndim > 1 else 0

        # Compute Jacobians for trajectory
        jacobians = self.compute_task_jacobian(q_trajectory, qpos_indices)

        # Handle constant vs time-varying moment matrix
        if moment_matrices.ndim == 2:
            # Constant moment matrix - broadcast
            moment_traj = np.broadcast_to(
                moment_matrices, (T, *moment_matrices.shape)
            ).copy()
        else:
            moment_traj = moment_matrices

        # Compute effective matrices
        effective = self.compute_effective_matrix(moment_traj, jacobians)

        # Analyze each timestep and aggregate
        max_rank = min(self._task_dim, num_actuators)
        min_sv_len = max_rank

        singular_values = np.zeros((T, min_sv_len), dtype=np.float64)
        task_ranks = np.zeros(T, dtype=np.intp)
        condition_numbers = np.zeros(T, dtype=np.float64)
        jacobian_conditions = np.zeros(T, dtype=np.float64)
        controllable = np.zeros((T, self._task_dim, max_rank), dtype=np.float64)
        uncontrollable = np.zeros((T, self._task_dim, self._task_dim), dtype=np.float64)

        for t in range(T):
            result_t = self._analyze_single(
                effective[t], jacobians[t], self._num_dofs, rank_tolerance
            )

            sv_len = len(result_t.singular_values)
            singular_values[t, :sv_len] = result_t.singular_values[:min_sv_len]
            task_ranks[t] = result_t.task_rank
            condition_numbers[t] = result_t.condition_number
            jacobian_conditions[t] = result_t.jacobian_condition

            ctrl_cols = result_t.controllable_directions.shape[1]
            controllable[t, :, :ctrl_cols] = result_t.controllable_directions

            if result_t.uncontrollable_directions is not None:
                unctrl_cols = result_t.uncontrollable_directions.shape[1]
                uncontrollable[t, :, :unctrl_cols] = result_t.uncontrollable_directions

        # Determine overall actuation case (use minimum rank)
        min_rank = int(np.min(task_ranks))
        if min_rank < self._task_dim:
            actuation_case = TaskSpaceActuationCase.UNDER_ACTUATED
        elif num_actuators > self._task_dim:
            actuation_case = TaskSpaceActuationCase.REDUNDANT
        else:
            actuation_case = TaskSpaceActuationCase.FULLY_ACTUATED

        return TaskSpaceAnalysisResult(
            effective_matrix=effective,
            singular_values=singular_values,
            task_rank=task_ranks,
            task_dim=self._task_dim,
            num_actuators=num_actuators,
            num_dofs=self._num_dofs,
            actuation_case=actuation_case,
            controllable_directions=controllable,
            uncontrollable_directions=uncontrollable,
            condition_number=condition_numbers,
            rank_tolerance=rank_tolerance,
            jacobian_condition=jacobian_conditions,
        )

    def get_task_position(self) -> NDArray[np.floating]:
        """Get current task-space position of the target site/body."""
        if self._site_id is not None:
            return self._data.site_xpos[self._site_id].copy()
        else:
            return self._data.xpos[self._body_id].copy()

    def get_task_orientation_matrix(self) -> NDArray[np.floating]:
        """Get current task-space orientation matrix of the target."""
        if self._site_id is not None:
            return self._data.site_xmat[self._site_id].reshape(3, 3).copy()
        else:
            return self._data.xmat[self._body_id].reshape(3, 3).copy()
