# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Abstract Base Class for Inverse Dynamics Solvers.

Defines the interface that all inverse dynamics solvers must implement
for computing required joint torques from desired motion.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray


@dataclass
class InverseDynamicsResult:
    """
    Result from inverse dynamics computation.

    Supports both single-point and trajectory (batch) computations.

    Attributes:
        joint_torques: Required joint torques to achieve desired acceleration.
            Shape: (num_dofs,) for single point or (num_timesteps, num_dofs) for trajectory.
        actuator_moment_matrix: Moment arm matrix mapping actuator forces to joint torques.
            Shape: (num_dofs, num_actuators) for single point or
            (num_timesteps, num_dofs, num_actuators) for trajectory.
            Satisfies: tau = M @ F_actuator.
            Note: This matrix is configuration-dependent and valid only for the
            configuration(s) at which it was computed.
        joint_names: Names of joints in order.
        actuator_names: Names of actuators in order (columns of moment matrix).
        dof_names: Names of DOFs in order (rows of moment matrix).
            For multi-DOF joints, expands to e.g. ["ball_x", "ball_y", "ball_z"].
    """

    joint_torques: np.ndarray
    actuator_moment_matrix: np.ndarray
    joint_names: list[str]
    actuator_names: list[str]
    dof_names: list[str]

    @property
    def num_dofs(self) -> int:
        """Number of degrees of freedom."""
        if self.joint_torques.ndim == 1:
            return len(self.joint_torques)
        return self.joint_torques.shape[1]

    @property
    def num_joints(self) -> int:
        """Number of joints (alias for num_dofs for backward compatibility)."""
        return self.num_dofs

    @property
    def num_actuators(self) -> int:
        """Number of actuators."""
        return self.actuator_moment_matrix.shape[-1]

    @property
    def num_timesteps(self) -> int:
        """Number of timesteps (1 for single point)."""
        if self.joint_torques.ndim == 1:
            return 1
        return self.joint_torques.shape[0]

    @property
    def is_trajectory(self) -> bool:
        """Whether this result contains trajectory data."""
        return self.joint_torques.ndim == 2


class InverseDynamicsSolver(ABC):
    """
    Abstract base class for inverse dynamics solvers.

    Inverse dynamics computes the forces/torques required to achieve
    a desired motion (position, velocity, acceleration).

    For a rigid body system:
        M(q) @ qacc + C(q, qvel) @ qvel + g(q) = tau + J^T @ F_ext

    Inverse dynamics solves for tau given q, qvel, qacc.

    Supports both single-point and trajectory (batch) computations for efficiency.

    Example:
        solver = MuJoCoInverseDynamicsSolver(model, data)

        # Single point
        result = solver.compute_required_joint_torques(q, qvel, qacc)

        # Trajectory (batch) - more efficient for many timesteps
        result = solver.compute_required_joint_torques(q_traj, qvel_traj, qacc_traj)
    """

    @abstractmethod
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
            external_forces: Optional external forces (model-specific format).

        Returns:
            InverseDynamicsResult with joint torques and moment arm matrix.
            For trajectory inputs, returns batched results.
        """
        pass

    @property
    @abstractmethod
    def num_joints(self) -> int:
        """Number of joints in the model."""
        pass

    @property
    @abstractmethod
    def num_actuators(self) -> int:
        """Number of actuators in the model."""
        pass

    @property
    @abstractmethod
    def joint_names(self) -> list[str]:
        """Names of joints in order."""
        pass

    @property
    @abstractmethod
    def actuator_names(self) -> list[str]:
        """Names of actuators in order."""
        pass

    @property
    @abstractmethod
    def num_dofs(self) -> int:
        """Number of degrees of freedom (velocity space dimension)."""
        pass

    @property
    @abstractmethod
    def qpos_indices(self) -> NDArray[np.intp]:
        """Indices into full qpos array for selected joints."""
        pass

    @property
    @abstractmethod
    def qvel_indices(self) -> NDArray[np.intp]:
        """Indices into full qvel/qacc array for selected joints."""
        pass

    @property
    @abstractmethod
    def dof_names(self) -> list[str]:
        """
        Names of degrees of freedom in order (one per moment matrix row).

        For multi-DOF joints, expands joint name with suffix:
            - Hinge/Slide: ["joint_name"]
            - Ball: ["joint_name_x", "joint_name_y", "joint_name_z"]
            - Free: ["joint_name_tx", "joint_name_ty", "joint_name_tz",
                     "joint_name_rx", "joint_name_ry", "joint_name_rz"]
        """
        pass
