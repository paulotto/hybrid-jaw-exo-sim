# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
MuJoCo-based Inverse Dynamics Solver.

Wraps MuJoCo's mj_inverse function to compute required joint torques
and extract the actuator moment arm matrix for force mapping.

Supports both single-point and trajectory (batch) computations.
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, List, Optional

import mujoco
import numpy as np
from numpy.typing import NDArray

from exoforge_control.inverse.actuator_mapping.actuator_mapper_abc import (
    TransmissionType,
)
from exoforge_control.inverse.inverse_dynamics.inverse_dynamics_solver_abc import (
    InverseDynamicsResult,
    InverseDynamicsSolver,
)

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

logger = logging.getLogger(__name__)


class InverseDynamicsError(RuntimeError):
    """Raised when inverse dynamics computation fails."""

    pass


class ForwardKinematicsError(RuntimeError):
    """Raised when forward kinematics computation fails."""

    pass


class MuJoCoInverseDynamicsSolver(InverseDynamicsSolver):
    """
    MuJoCo-based inverse dynamics solver.

    Uses MuJoCo's mj_inverse function to compute the generalized forces
    (joint torques) required to achieve desired joint accelerations.
    Also extracts the actuator moment arm matrix for mapping to actuator forces.

    Supports both single-point and trajectory (batch) computations for efficiency.

    MuJoCo inverse dynamics computes:
        qfrc_inverse = M(q) @ qacc + C(q, qvel) @ qvel + g(q) - qfrc_passive

    The actuator_moment matrix relates actuator forces to joint torques:
        qfrc_actuator = actuator_moment.T @ ctrl_force

    For tendon-actuated systems, actuator_moment encodes the moment arms
    of tendons around joints.

    Note:
        - **Configuration-dependent moment arms**: The moment arm matrix is
          computed for the current configuration q. For mechanisms with
          position-dependent moment arms (tendons, slider-cranks, site
          transmissions), the matrix changes as the system moves. The
          ``compute_required_joint_torques`` method recomputes moment arms
          for each call using the provided configuration.

        - **Flex/soft body limitations**: MuJoCo's ``mj_forward`` correctly
          computes ``data.actuator_moment`` for all DOFs including flex
          vertex DOFs (sites attached to flex vertices, etc.). However,
          **this wrapper currently only indexes joint-based DOFs**. Flex
          elements add DOFs to ``nv`` that are not represented as joints
          in ``model.njnt``. To support flex elements:

            1. Query ``model.nflex``, ``model.flex_vertadr``, ``model.flex_vertnum``
            2. Include flex DOF indices (after joint DOFs) in ``_qvel_indices``
            3. Extend ``q``, ``qvel``, ``qacc`` to cover flex vertex positions/velocities

          The moment matrix extraction via ``data.actuator_moment`` would
          then automatically include flex DOF columns.

    Example:
        >>> model = mujoco.MjModel.from_xml_path("model.xml")
        >>> data = mujoco.MjData(model)
        >>> solver = MuJoCoInverseDynamicsSolver(model, data)
        >>>
        >>> # Single point computation
        >>> result = solver.compute_required_joint_torques(q, qvel, qacc)
        >>> print(f"Required torques: {result.joint_torques}")
        >>>
        >>> # Trajectory (batch) computation - more efficient
        >>> q_traj = np.zeros((100, num_qpos))  # 100 timesteps
        >>> qvel_traj = np.zeros((100, num_dofs))
        >>> qacc_traj = np.zeros((100, num_dofs))
        >>> result = solver.compute_required_joint_torques(q_traj, qvel_traj, qacc_traj)
        >>> print(f"Torques shape: {result.joint_torques.shape}")  # (100, num_dofs)
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        joint_ids: Optional[List[int]] = None,
        actuator_ids: Optional[List[int]] = None,
    ):
        """
        Initialize MuJoCo inverse dynamics solver.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (will be modified during computation).
            joint_ids: Specific joint IDs to include (None = all joints).
            actuator_ids: Specific actuator IDs to include (None = all actuators).

        See Also:
            :meth:`from_names`: Create solver using joint/actuator names instead of IDs.
        """
        self._model = model
        self._data = data

        # Discover joints
        if joint_ids is None:
            self._joint_ids = list(range(model.njnt))
        else:
            self._joint_ids = list(joint_ids)

        # Build qpos and qvel index mappings
        qpos_indices_list: List[int] = []
        qvel_indices_list: List[int] = []
        for jnt_id in self._joint_ids:
            qpos_adr = model.jnt_qposadr[jnt_id]
            qvel_adr = model.jnt_dofadr[jnt_id]

            # Handle different joint types (hinge=1, slide=1, ball=4, free=7)
            jnt_type = model.jnt_type[jnt_id]
            if jnt_type == mujoco.mjtJoint.mjJNT_FREE:
                nq, nv = 7, 6
            elif jnt_type == mujoco.mjtJoint.mjJNT_BALL:
                nq, nv = 4, 3
            else:  # hinge or slide
                nq, nv = 1, 1

            qpos_indices_list.extend(range(qpos_adr, qpos_adr + nq))
            qvel_indices_list.extend(range(qvel_adr, qvel_adr + nv))

        self._qpos_indices: NDArray[np.intp] = np.array(
            qpos_indices_list, dtype=np.intp
        )
        self._qvel_indices: NDArray[np.intp] = np.array(
            qvel_indices_list, dtype=np.intp
        )

        # Discover actuators
        if actuator_ids is None:
            self._actuator_ids: NDArray[np.intp] = np.arange(model.nu, dtype=np.intp)
        else:
            self._actuator_ids = np.array(actuator_ids, dtype=np.intp)

        # Cache names
        self._joint_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
            for jid in self._joint_ids
        ]
        self._actuator_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            or f"actuator_{aid}"
            for aid in self._actuator_ids
        ]

        # Build DOF names (expanded for multi-DOF joints)
        self._dof_names = self._build_dof_names()

        # Pre-compute actuator info for efficient moment matrix building
        self._precompute_actuator_info()

    def _build_dof_names(self) -> List[str]:
        """
        Build DOF names, expanding multi-DOF joints.

        For multi-DOF joints, appends suffixes:
            - Hinge/Slide: ["joint_name"]
            - Ball: ["joint_name_x", "joint_name_y", "joint_name_z"]
            - Free: ["joint_name_tx", "joint_name_ty", "joint_name_tz",
                     "joint_name_rx", "joint_name_ry", "joint_name_rz"]
        """
        dof_names: List[str] = []
        model = self._model

        for jnt_id in self._joint_ids:
            jnt_name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
                or f"joint_{jnt_id}"
            )
            jnt_type = model.jnt_type[jnt_id]

            if jnt_type == mujoco.mjtJoint.mjJNT_FREE:
                # 6 DOFs: translation (tx, ty, tz) + rotation (rx, ry, rz)
                dof_names.extend(
                    [
                        f"{jnt_name}_tx",
                        f"{jnt_name}_ty",
                        f"{jnt_name}_tz",
                        f"{jnt_name}_rx",
                        f"{jnt_name}_ry",
                        f"{jnt_name}_rz",
                    ]
                )
            elif jnt_type == mujoco.mjtJoint.mjJNT_BALL:
                # 3 DOFs: rotation around x, y, z
                dof_names.extend(
                    [
                        f"{jnt_name}_x",
                        f"{jnt_name}_y",
                        f"{jnt_name}_z",
                    ]
                )
            else:
                # Hinge or Slide: 1 DOF
                dof_names.append(jnt_name)

        return dof_names

    def _precompute_actuator_info(self) -> None:
        """Pre-compute actuator transmission info for efficient moment matrix building."""
        model = self._model

        # Classify actuators by type for optimized processing
        self._joint_actuators: List[tuple] = []  # (col_idx, dof_adr, gear, jnt_type)
        self._tendon_actuators: List[tuple] = []  # (col_idx, tendon_id, gear)
        self._moment_actuators: List[tuple] = []  # (col_idx, act_id, gear, trntype)

        # Build DOF index lookup for fast row finding
        self._dof_to_row = {int(dof): row for row, dof in enumerate(self._qvel_indices)}

        for col_idx, act_id in enumerate(self._actuator_ids):
            trntype = TransmissionType(model.actuator_trntype[act_id])
            trnid = model.actuator_trnid[act_id]
            gear = model.actuator_gear[act_id]

            if trntype in (TransmissionType.JOINT, TransmissionType.JOINTINPARENT):
                joint_id = trnid[0]
                if joint_id >= 0:
                    jnt_type = model.jnt_type[joint_id]
                    dof_adr = model.jnt_dofadr[joint_id]
                    self._joint_actuators.append((col_idx, dof_adr, gear, jnt_type))

            elif trntype == TransmissionType.TENDON:
                tendon_id = trnid[0]
                if tendon_id >= 0:
                    self._tendon_actuators.append((col_idx, tendon_id, gear[0]))

            elif trntype in (
                TransmissionType.SITE,
                TransmissionType.BODY,
                TransmissionType.SLIDERCRANK,
            ):
                self._moment_actuators.append((col_idx, int(act_id), gear[0], trntype))

    @classmethod
    def from_names(
        cls,
        model: MjModel,
        data: MjData,
        joint_names: Optional[List[str]] = None,
        actuator_names: Optional[List[str]] = None,
    ) -> "MuJoCoInverseDynamicsSolver":
        """
        Create solver using joint and actuator names instead of IDs.

        Convenience factory method that converts names to IDs.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (will be modified during computation).
            joint_names: Names of joints to include (None = all joints).
            actuator_names: Names of actuators to include (None = all actuators).

        Returns:
            Configured MuJoCoInverseDynamicsSolver instance.

        Raises:
            ValueError: If a joint or actuator name is not found in the model.

        Example:
            >>> model = mujoco.MjModel.from_xml_path("model.xml")
            >>> data = mujoco.MjData(model)
            >>> solver = MuJoCoInverseDynamicsSolver.from_names(
            ...     model, data,
            ...     joint_names=["shoulder", "elbow", "wrist"],
            ...     actuator_names=["shoulder_motor", "elbow_motor"],
            ... )
        """
        joint_ids = None
        if joint_names is not None:
            joint_ids = []
            for name in joint_names:
                jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                if jnt_id == -1:
                    raise ValueError(f"Joint '{name}' not found in model")
                joint_ids.append(jnt_id)

        actuator_ids = None
        if actuator_names is not None:
            actuator_ids = []
            for name in actuator_names:
                act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                if act_id == -1:
                    raise ValueError(f"Actuator '{name}' not found in model")
                actuator_ids.append(act_id)

        return cls(model, data, joint_ids=joint_ids, actuator_ids=actuator_ids)

    def compute_required_joint_torques(
        self,
        q: np.ndarray,
        qvel: np.ndarray,
        qacc: np.ndarray,
        external_forces: Optional[np.ndarray] = None,
    ) -> InverseDynamicsResult:
        """
        Compute required joint torques for desired acceleration.

        Supports both single-point and trajectory (batch) inputs.

        Args:
            q: Joint positions. Shape: (num_qpos,) for single point or
               (num_timesteps, num_qpos) for trajectory.
            qvel: Joint velocities. Shape: (num_dofs,) for single point or
                  (num_timesteps, num_dofs) for trajectory.
            qacc: Desired joint accelerations. Shape: (num_dofs,) for single point or
                  (num_timesteps, num_dofs) for trajectory.
            external_forces: Optional external forces (not implemented).

        Returns:
            InverseDynamicsResult with joint torques and moment arm matrix.
            For trajectory inputs, returns batched results.

        Raises:
            ValueError: If inputs contain NaN/Inf or have inconsistent shapes.
            InverseDynamicsError: If inverse dynamics computation fails.
            NotImplementedError: If external_forces is provided.
        """
        if external_forces is not None:
            raise NotImplementedError(
                "External forces handling is not implemented in this solver yet."
            )

        # Determine if batch or single-point
        is_batch = q.ndim == 2

        if is_batch:
            return self._compute_batch(q, qvel, qacc)
        else:
            return self._compute_single(q, qvel, qacc)

    def _validate_inputs(
        self, q: np.ndarray, qvel: np.ndarray, qacc: np.ndarray
    ) -> None:
        """Validate inputs efficiently using vectorized operations."""
        # Use np.all(np.isfinite(...)) which is faster than np.any(~np.isfinite(...))
        if not np.all(np.isfinite(q)):
            raise ValueError("Input q contains NaN or Inf values")
        if not np.all(np.isfinite(qvel)):
            raise ValueError("Input qvel contains NaN or Inf values")
        if not np.all(np.isfinite(qacc)):
            raise ValueError("Input qacc contains NaN or Inf values")

    # TODO: Unify single and batch computation to avoid code duplication
    def _compute_single(
        self, q: np.ndarray, qvel: np.ndarray, qacc: np.ndarray
    ) -> InverseDynamicsResult:
        """Compute inverse dynamics for a single configuration."""
        self._validate_inputs(q, qvel, qacc)

        # Set position and velocity state
        self._data.qpos[self._qpos_indices] = q
        self._data.qvel[self._qvel_indices] = qvel

        # Reset warnings and compute
        self._data.warning.number[:] = 0

        # CRITICAL: Must call mj_forward BEFORE mj_inverse!
        # mj_inverse depends on computed quantities (body positions, mass matrix,
        # passive forces) that are only computed by mj_forward. Without this,
        # mj_inverse uses stale data from the previous state, producing wrong torques.
        mujoco.mj_forward(self._model, self._data)

        # CRITICAL: Set qacc and qvel AFTER mj_forward!
        # mj_forward computes forward dynamics and OVERWRITES data.qacc and data.qvel.
        # We must restore our desired values before calling mj_inverse.
        self._data.qvel[self._qvel_indices] = qvel
        self._data.qacc[self._qvel_indices] = qacc

        mujoco.mj_inverse(self._model, self._data)
        self._check_mujoco_warnings("mj_inverse")

        # Extract torques
        joint_torques = self._data.qfrc_inverse[self._qvel_indices].copy()

        # Validate result
        if not np.all(np.isfinite(joint_torques)):
            nan_indices = np.where(~np.isfinite(joint_torques))[0]
            nan_joints = [self._joint_names[i] for i in nan_indices[:5]]
            raise InverseDynamicsError(
                f"Inverse dynamics produced NaN/Inf torques for joints: {nan_joints}. "
                "This may indicate singular configuration, bad model parameters, "
                "or numerical instability."
            )

        # Moment arms already computed by mj_forward above
        self._check_mujoco_warnings("mj_forward/mj_inverse")

        # Build moment matrix
        moment_matrix = self._build_moment_matrix()

        # Validate moment matrix
        if not np.all(np.isfinite(moment_matrix)):
            nan_locs = np.argwhere(~np.isfinite(moment_matrix))
            nan_info = [
                f"({self._joint_names[r]}, {self._actuator_names[c]})"
                for r, c in nan_locs[:5]
            ]
            warnings.warn(
                f"Moment matrix contains NaN/Inf at: {nan_info}. Replacing with zeros.",
                RuntimeWarning,
                stacklevel=3,
            )
            np.nan_to_num(moment_matrix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        return InverseDynamicsResult(
            joint_torques=joint_torques,
            actuator_moment_matrix=moment_matrix,
            joint_names=self._joint_names,
            actuator_names=self._actuator_names,
            dof_names=self._dof_names,
        )

    def _compute_batch(
        self, q: np.ndarray, qvel: np.ndarray, qacc: np.ndarray
    ) -> InverseDynamicsResult:
        """
        Compute inverse dynamics for a trajectory (batch of configurations).

        Optimized for efficiency with pre-allocated output arrays.
        """
        self._validate_inputs(q, qvel, qacc)

        num_timesteps = q.shape[0]
        num_dofs = len(self._qvel_indices)
        num_actuators = len(self._actuator_ids)

        # Pre-allocate output arrays
        joint_torques = np.empty((num_timesteps, num_dofs), dtype=np.float64)
        moment_matrices = np.empty(
            (num_timesteps, num_dofs, num_actuators), dtype=np.float64
        )

        # Reset warnings once before batch
        self._data.warning.number[:] = 0

        # Process each timestep
        for t in range(num_timesteps):
            # Set position and velocity state
            self._data.qpos[self._qpos_indices] = q[t]
            self._data.qvel[self._qvel_indices] = qvel[t]

            # CRITICAL: Must call mj_forward BEFORE mj_inverse!
            # mj_inverse depends on computed quantities (body positions, mass matrix,
            # passive forces) that are only computed by mj_forward.
            mujoco.mj_forward(self._model, self._data)

            # CRITICAL: Set qacc and qvel AFTER mj_forward!
            # mj_forward computes forward dynamics and OVERWRITES data.qacc and data.qvel.
            # We must restore our desired values before calling mj_inverse.
            self._data.qvel[self._qvel_indices] = qvel[t]
            self._data.qacc[self._qvel_indices] = qacc[t]

            # Compute inverse dynamics
            mujoco.mj_inverse(self._model, self._data)

            # Extract torques directly into output array
            joint_torques[t] = self._data.qfrc_inverse[self._qvel_indices]

            # Moment arms already computed by mj_forward above
            # Build moment matrix directly into output array
            self._build_moment_matrix_into(moment_matrices[t])

        # Check warnings after batch (accumulated)
        self._check_mujoco_warnings("mj_inverse/mj_forward batch")

        # Validate results (vectorized)
        if not np.all(np.isfinite(joint_torques)):
            bad_timesteps = np.where(~np.all(np.isfinite(joint_torques), axis=1))[0]
            raise InverseDynamicsError(
                f"Inverse dynamics produced NaN/Inf torques at {len(bad_timesteps)} "
                f"timesteps (first: {bad_timesteps[0] if len(bad_timesteps) > 0 else 'N/A'}). "
                "This may indicate singular configurations or numerical instability."
            )

        # Validate moment matrices
        if not np.all(np.isfinite(moment_matrices)):
            warnings.warn(
                "Moment matrices contain NaN/Inf values. Replacing with zeros.",
                RuntimeWarning,
                stacklevel=3,
            )
            np.nan_to_num(moment_matrices, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        return InverseDynamicsResult(
            joint_torques=joint_torques,
            actuator_moment_matrix=moment_matrices,
            joint_names=self._joint_names,
            actuator_names=self._actuator_names,
            dof_names=self._dof_names,
        )

    def _build_moment_matrix(self) -> np.ndarray:
        """Build moment matrix for current configuration."""
        num_dofs = len(self._qvel_indices)
        num_actuators = len(self._actuator_ids)
        moment_matrix = np.zeros((num_dofs, num_actuators), dtype=np.float64)
        self._build_moment_matrix_into(moment_matrix)
        return moment_matrix

    def _build_moment_matrix_into(self, out: np.ndarray) -> None:
        """
        Build moment matrix directly into pre-allocated output array.

        This avoids allocation overhead in batch processing.
        """
        out.fill(0.0)

        # Process JOINT/JOINTINPARENT actuators (uses pre-computed info)
        for col_idx, dof_adr, gear, jnt_type in self._joint_actuators:
            if jnt_type == mujoco.mjtJoint.mjJNT_FREE:
                for i in range(6):
                    row = self._dof_to_row.get(dof_adr + i)
                    if row is not None:
                        out[row, col_idx] = gear[i]
            elif jnt_type == mujoco.mjtJoint.mjJNT_BALL:
                for i in range(3):
                    row = self._dof_to_row.get(dof_adr + i)
                    if row is not None:
                        out[row, col_idx] = gear[i]
            else:  # hinge or slide
                row = self._dof_to_row.get(dof_adr)
                if row is not None:
                    out[row, col_idx] = gear[0]

        # Process TENDON actuators
        # MuJoCo stores tendon Jacobian in data.ten_J with shape (ntendon, nv)
        # ten_J maps from DOF velocities to tendon velocities: ten_velocity = ten_J @ qvel
        # The moment arm is the transpose: tau = ten_J.T @ tendon_force
        if self._tendon_actuators:
            ten_J = self._data.ten_J
            # ten_J may be sparse (1D) or dense (2D) depending on MuJoCo version/settings
            if ten_J.ndim == 2:
                for col_idx, tendon_id, gear in self._tendon_actuators:
                    for row, dof_idx in enumerate(self._qvel_indices):
                        out[row, col_idx] = ten_J[tendon_id, dof_idx] * gear
            elif ten_J.size == self._model.ntendon * self._model.nv:
                # Reshape from flat array
                ten_J_2d = ten_J.reshape((self._model.ntendon, self._model.nv))
                for col_idx, tendon_id, gear in self._tendon_actuators:
                    for row, dof_idx in enumerate(self._qvel_indices):
                        out[row, col_idx] = ten_J_2d[tendon_id, dof_idx] * gear

        # Process SITE/BODY/SLIDERCRANK actuators (use actuator_moment from data)
        if self._moment_actuators:
            if self._data.actuator_moment.ndim == 2:
                for col_idx, act_id, gear, trntype in self._moment_actuators:
                    for row, dof_idx in enumerate(self._qvel_indices):
                        if trntype == TransmissionType.SLIDERCRANK:
                            out[row, col_idx] = (
                                self._data.actuator_moment[act_id, dof_idx] * gear
                            )
                        else:
                            # SITE/BODY already incorporate gear
                            out[row, col_idx] = self._data.actuator_moment[
                                act_id, dof_idx
                            ]
            elif self._data.actuator_moment.size == self._model.nu * self._model.nv:
                moment_reshaped = self._data.actuator_moment.reshape(
                    (self._model.nu, self._model.nv)
                )
                for col_idx, act_id, gear, trntype in self._moment_actuators:
                    for row, dof_idx in enumerate(self._qvel_indices):
                        if trntype == TransmissionType.SLIDERCRANK:
                            out[row, col_idx] = moment_reshaped[act_id, dof_idx] * gear
                        else:
                            out[row, col_idx] = moment_reshaped[act_id, dof_idx]

    def _check_mujoco_warnings(self, operation: str) -> None:
        """Check MuJoCo warning flags and raise/warn appropriately."""
        warning_numbers = self._data.warning.number

        # Critical warnings
        critical_checks = [
            (mujoco.mjtWarning.mjWARN_INERTIA, "Bad inertia"),
            (mujoco.mjtWarning.mjWARN_BADQPOS, "Invalid qpos"),
            (mujoco.mjtWarning.mjWARN_BADQVEL, "Invalid qvel"),
            (mujoco.mjtWarning.mjWARN_BADQACC, "Invalid qacc"),
        ]

        critical_messages = [
            msg for warn_type, msg in critical_checks if warning_numbers[warn_type] > 0
        ]

        if critical_messages:
            error_msg = f"{operation} failed: {'; '.join(critical_messages)}"
            if "mj_inverse" in operation:
                raise InverseDynamicsError(error_msg)
            raise ForwardKinematicsError(error_msg)

        # Non-critical warnings (log only)
        non_critical = [
            (mujoco.mjtWarning.mjWARN_CONTACTFULL, "Contact buffer full"),
            (mujoco.mjtWarning.mjWARN_CNSTRFULL, "Constraint buffer full"),
            (mujoco.mjtWarning.mjWARN_VGEOMFULL, "Visual geom buffer full"),
            (mujoco.mjtWarning.mjWARN_BADCTRL, "Invalid ctrl values"),
        ]

        for warn_type, message in non_critical:
            count = warning_numbers[warn_type]
            if count > 0:
                logger.warning("%s: %s (%d times)", operation, message, count)

    def compute_static_torques(self, q: np.ndarray) -> InverseDynamicsResult:
        """
        Compute torques needed to maintain static equilibrium.

        Convenience method for qacc=0, qvel=0 (gravity compensation).
        Supports both single-point and trajectory inputs.

        Args:
            q: Joint positions. Shape: (num_qpos,) for single point or
               (num_timesteps, num_qpos) for trajectory.

        Returns:
            InverseDynamicsResult with static equilibrium torques.
        """
        if q.ndim == 1:
            qvel = np.zeros(len(self._qvel_indices))
            qacc = np.zeros(len(self._qvel_indices))
        else:
            num_timesteps = q.shape[0]
            num_dofs = len(self._qvel_indices)
            qvel = np.zeros((num_timesteps, num_dofs))
            qacc = np.zeros((num_timesteps, num_dofs))

        return self.compute_required_joint_torques(q, qvel, qacc)

    @property
    def num_joints(self) -> int:
        """Number of joints."""
        return len(self._joint_ids)

    @property
    def num_dofs(self) -> int:
        """Number of degrees of freedom (velocity dimension)."""
        return len(self._qvel_indices)

    @property
    def num_actuators(self) -> int:
        """Number of actuators."""
        return len(self._actuator_ids)

    @property
    def joint_names(self) -> list[str]:
        """Names of joints."""
        return self._joint_names

    @property
    def actuator_names(self) -> list[str]:
        """Names of actuators."""
        return self._actuator_names

    @property
    def qpos_indices(self) -> NDArray[np.intp]:
        """Indices into full qpos array for selected joints."""
        return self._qpos_indices

    @property
    def qvel_indices(self) -> NDArray[np.intp]:
        """Indices into full qvel/qacc array for selected joints."""
        return self._qvel_indices

    @property
    def dof_names(self) -> list[str]:
        """
        Names of degrees of freedom in order (one per moment matrix row).

        For multi-DOF joints, expands joint name with suffix:
            - Hinge/Slide: ["joint_name"]
            - Ball: ["joint_name_x", "joint_name_y", "joint_name_z"]
            - Free: ["joint_name_tx", "joint_name_ty", "joint_name_tz",
                     "joint_name_rx", "joint_name_ry", "joint_name_rz"]
        """
        return self._dof_names

    def get_actuator_info(self, actuator_id: int) -> dict:
        """
        Get information about an actuator.

        Args:
            actuator_id: Actuator ID.

        Returns:
            Dictionary with actuator properties.
        """
        model = self._model
        trntype = TransmissionType(model.actuator_trntype[actuator_id])

        return {
            "name": (
                self._actuator_names[
                    int(np.where(self._actuator_ids == actuator_id)[0][0])
                ]
                if actuator_id in self._actuator_ids
                else mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
            ),
            "gaintype": model.actuator_gaintype[actuator_id],
            "biastype": model.actuator_biastype[actuator_id],
            "dyntype": model.actuator_dyntype[actuator_id],
            "gainprm": model.actuator_gainprm[actuator_id].copy(),
            "biasprm": model.actuator_biasprm[actuator_id].copy(),
            "ctrlrange": model.actuator_ctrlrange[actuator_id].copy(),
            "ctrllimited": bool(model.actuator_ctrllimited[actuator_id]),
            "forcerange": model.actuator_forcerange[actuator_id].copy(),
            "forcelimited": bool(model.actuator_forcelimited[actuator_id]),
            "trntype": trntype,
            "trnid": model.actuator_trnid[actuator_id].copy(),
        }
