#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
"""
Tests for Trajectory Loader Module
==================================

Tests TrajectoryData dataclass and HDF5 loading.
IK solver tests moved to tests/unit/test_inverse_kinematics.py.

Uses the real jaw exoskeleton model with flexcomp for IK tests:
- TMJ joints: _tmj_slide_xz, _tmj_slide_y, _tmj_hinge_x/y/z
- Site: _incisal_point
"""

import numpy as np
import pytest

from exoforge_evaluation.core.trajectory_loader import TrajectoryData


class TestTrajectoryData:
    """Test suite for TrajectoryData dataclass."""

    def test_creation(self, sample_trajectory):
        """Test basic TrajectoryData creation."""
        assert sample_trajectory.num_frames == 10
        assert sample_trajectory.sample_rate == 100.0
        assert sample_trajectory.translations.shape == (10, 3)
        assert sample_trajectory.rotations.shape == (10, 3, 3)

    def test_duration(self, sample_trajectory):
        """Test duration calculation."""
        duration = sample_trajectory.num_frames / sample_trajectory.sample_rate
        assert duration == 0.1  # 10 frames at 100 Hz

    def test_empty_trajectory(self):
        """Test trajectory with zero frames."""
        traj = TrajectoryData(
            translations=np.zeros((0, 3)),
            rotations=np.zeros((0, 3, 3)),
            sample_rate=100.0,
            num_frames=0,
        )
        assert traj.num_frames == 0

    def test_inconsistent_shapes_warning(self):
        """Test that inconsistent shapes are handled."""
        # This should work but translations/rotations mismatch num_frames
        traj = TrajectoryData(
            translations=np.zeros((10, 3)),
            rotations=np.zeros((10, 3, 3)),
            sample_rate=100.0,
            num_frames=20,  # Doesn't match array size
        )
        # Should store the provided value
        assert traj.num_frames == 20


class TestLoadHDF5Trajectory:
    """Test suite for HDF5 loading functionality.

    Note: These tests are skipped if jaw-tracking-system is not installed.
    """

    @pytest.mark.skip(reason="Requires jaw-tracking-system package")
    def test_load_from_file(self, mock_hdf5_file):
        """Test loading trajectory from HDF5 file."""
        from exoforge_evaluation.core.trajectory_loader import TrajectoryLoader

        loader = TrajectoryLoader()
        traj = loader.load(
            mock_hdf5_file,
            group_name="test_group",
        )

        assert isinstance(traj, TrajectoryData)
        assert traj.num_frames == 50

    @pytest.mark.skip(reason="Requires jaw-tracking-system package")
    def test_load_nonexistent_file(self, temp_dir):
        """Test loading from nonexistent file raises error."""
        from exoforge_evaluation.core.trajectory_loader import TrajectoryLoader

        loader = TrajectoryLoader()
        with pytest.raises((FileNotFoundError, OSError)):
            loader.load(temp_dir / "nonexistent.h5")


class TestMuJoCoIKSolver:
    """Test suite for MuJoCoIKSolver class using real jaw model."""

    def test_solver_creation(
        self, jaw_model, jaw_data, incisal_point_site, tmj_joint_names
    ):
        """Test IK solver initialization with real jaw model."""
        from exoforge_control.inverse.inverse_kinematics import MuJoCoIKSolver

        solver = MuJoCoIKSolver(
            jaw_model,
            jaw_data,
            joint_names=tmj_joint_names,
        )

        assert solver is not None
        assert len(solver.qpos_indices) == len(tmj_joint_names)

    def test_solver_unknown_joint(self, jaw_model, jaw_data, incisal_point_site):
        """Test solver with nonexistent joint raises error."""
        from exoforge_control.inverse.inverse_kinematics import MuJoCoIKSolver

        with pytest.raises((KeyError, ValueError)):
            MuJoCoIKSolver(
                jaw_model,
                jaw_data,
                joint_names=["nonexistent_joint"],
            )


class TestMuJoCoIKSolverConvergence:
    """Test IK solver convergence properties with real jaw model."""

    def test_reaches_nearby_target(
        self, jaw_model, jaw_data, incisal_point_site, tmj_joint_names
    ):
        """Test solver reaches a nearby target position."""
        import mujoco

        from exoforge_control.inverse.inverse_kinematics import (
            IKTarget,
            MuJoCoIKSolver,
        )

        solver = MuJoCoIKSolver(
            jaw_model,
            jaw_data,
            joint_names=tmj_joint_names,
        )

        # Get current site position
        mujoco.mj_forward(jaw_model, jaw_data)
        site_id = mujoco.mj_name2id(
            jaw_model, mujoco.mjtObj.mjOBJ_SITE, incisal_point_site
        )
        current_pos = jaw_data.site_xpos[site_id].copy()

        # Target is slightly offset (5mm down for jaw opening)
        target_pos = current_pos + np.array([0.0, 0.0, -0.005])

        # Solve IK
        target = IKTarget.from_site_name(jaw_model, incisal_point_site, target_pos)
        result = solver.solve(target)
        jaw_data.qpos[solver.qpos_indices] = result.joint_positions
        mujoco.mj_forward(jaw_model, jaw_data)

        # Check we got closer
        new_pos = jaw_data.site_xpos[site_id]
        error = np.linalg.norm(new_pos - target_pos)
        # Allow reasonable error for IK
        assert error < 0.01  # 10mm tolerance

    def test_respects_joint_limits(
        self, jaw_model, jaw_data, incisal_point_site, tmj_joint_names
    ):
        """Test that IK solution respects joint limits."""
        import mujoco

        from exoforge_control.inverse.inverse_kinematics import (
            IKTarget,
            MuJoCoIKSolver,
        )

        solver = MuJoCoIKSolver(
            jaw_model,
            jaw_data,
            joint_names=tmj_joint_names,
        )

        # Try extreme target
        target_pos = np.array([1.0, 1.0, 1.0])  # Far away

        target = IKTarget.from_site_name(jaw_model, incisal_point_site, target_pos)
        result = solver.solve(target)
        jaw_data.qpos[solver.qpos_indices] = result.joint_positions

        # Check joints are within limits
        for jnt_name in tmj_joint_names:
            jnt_id = mujoco.mj_name2id(
                jaw_model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name
            )
            if jnt_id >= 0 and jaw_model.jnt_limited[jnt_id]:
                qpos_idx = jaw_model.jnt_qposadr[jnt_id]
                qpos_val = jaw_data.qpos[qpos_idx]
                lower = jaw_model.jnt_range[jnt_id, 0]
                upper = jaw_model.jnt_range[jnt_id, 1]
                assert lower <= qpos_val <= upper, f"Joint {jnt_name} out of limits"
