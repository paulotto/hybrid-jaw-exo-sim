#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for Trajectory Reproduction Validator.

Tests the complete pipeline from trajectory loading through feedforward control
execution using MuJoCo models with various actuator types.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco


# =============================================================================
# Test Class: Controller Config Modes
# =============================================================================


class TestControllerConfigModes:
    """Test controller configuration for different trajectory control modes."""

    def test_feedforward_only_config(self):
        """Feedforward-only config has None gains."""
        from exoforge_control.pid import ControllerConfig, TrajectoryControlMode

        config = ControllerConfig.feedforward_only()

        assert config.mode == TrajectoryControlMode.FEEDFORWARD
        assert config.pid_config is None

    def test_feedforward_pid_config(self):
        """Feedforward+PID config has specified gains."""
        from exoforge_control.pid import ControllerConfig, TrajectoryControlMode

        config = ControllerConfig.feedforward_pid(kp=100.0, ki=10.0, kd=5.0)

        assert config.mode == TrajectoryControlMode.FEEDFORWARD_PID
        assert config.pid_config is not None
        assert config.pid_config.kp == 100.0
        assert config.pid_config.ki == 10.0
        assert config.pid_config.kd == 5.0

    def test_closed_loop_config(self):
        """Closed-loop config has specified gains and correct mode."""
        from exoforge_control.pid import ControllerConfig, TrajectoryControlMode

        config = ControllerConfig.closed_loop_pid(kp=200.0, ki=20.0, kd=10.0)

        assert config.mode == TrajectoryControlMode.CLOSED_LOOP_PID
        assert config.pid_config is not None
        assert config.pid_config.kp == 200.0
        assert config.pid_config.ki == 20.0
        assert config.pid_config.kd == 10.0


# =============================================================================
# Test Class: Simulation Config
# =============================================================================


class TestSimulationConfig:
    """Test simulation configuration dataclass."""

    def test_default_simulation_config(self):
        """Default config has sensible defaults."""
        from exoforge_evaluation.visualization import SimulationConfig

        config = SimulationConfig()

        assert config.max_duration is None  # No limit
        assert config.max_steps is None  # No limit
        assert config.viz_fps == 30.0

    def test_limited_simulation_config(self):
        """Config with duration limit."""
        from exoforge_evaluation.visualization import SimulationConfig

        config = SimulationConfig(max_duration=5.0)

        assert config.max_duration == 5.0


# =============================================================================
# Test Class: Validation Config
# =============================================================================


class TestValidationConfig:
    """Test ValidationConfig dataclass."""

    def test_minimal_config(self, tmp_path: Path):
        """Config with only required fields uses sensible defaults."""
        from exoforge_evaluation.core.trajectory_reproduction import ValidationConfig

        config = ValidationConfig(
            model_path=tmp_path / "model.xml",
        )

        assert config.model_path == tmp_path / "model.xml"
        assert config.trajectory_path is None
        assert config.tracking_site == ""
        assert config.auto_extract_actuator_limits is True
        assert config.unit_conversion == 1.0  # Default is now 1.0 (no conversion)

    def test_config_path_conversion(self, tmp_path: Path):
        """String paths are converted to Path objects."""
        from exoforge_evaluation.core.trajectory_reproduction import ValidationConfig

        config = ValidationConfig(
            model_path=str(tmp_path / "model.xml"),
            trajectory_path=str(tmp_path / "traj.h5"),
            tracking_site="site",
        )

        assert isinstance(config.model_path, Path)
        assert isinstance(config.trajectory_path, Path)


# =============================================================================
# Test Class: Trajectory Reproduction with Jaw Model
# =============================================================================


class TestTrajectoryReproductionJaw:
    """Integration tests for trajectory reproduction with muscle-driven jaw model."""

    # -------------------------------------------------------------------------
    # Component Tests
    # -------------------------------------------------------------------------

    def test_extract_muscle_forces_returns_valid_array(
        self, jaw_rigid_model: mujoco.MjModel, jaw_muscle_forces: np.ndarray
    ):
        """Muscle forces extraction returns non-empty array of valid values."""
        assert jaw_muscle_forces.shape[0] == jaw_rigid_model.nu
        assert np.all(jaw_muscle_forces > 0)
        assert not np.any(np.isnan(jaw_muscle_forces))

    def test_muscle_actuator_names_match_count(self, jaw_rigid_model: mujoco.MjModel):
        """All actuators in muscle-driven model are muscles."""
        from exoforge_control.inverse.force_distribution import (
            get_actuator_names,
            get_muscle_actuator_names,
        )

        # Jaw model has all muscle actuators
        all_names = get_actuator_names(jaw_rigid_model)
        muscle_names = get_muscle_actuator_names(jaw_rigid_model)

        assert len(all_names) == jaw_rigid_model.nu
        assert len(muscle_names) == jaw_rigid_model.nu  # All are muscles
        assert all(isinstance(name, str) for name in all_names)
        assert len(set(all_names)) == len(all_names)  # No duplicates

    # -------------------------------------------------------------------------
    # Validator Tests
    # -------------------------------------------------------------------------

    def test_validator_instantiation(
        self,
        jaw_rigid_model: mujoco.MjModel,
        jaw_rigid_site_name: str,
        tmp_path: Path,
    ):
        """Validator can be instantiated with valid config and pre-loaded model."""
        from exoforge_control.pid import ControllerConfig
        from exoforge_evaluation.core.trajectory_reproduction import (
            TrajectoryReproductionValidator,
            ValidationConfig,
        )
        from exoforge_evaluation.visualization import SimulationConfig

        config = ValidationConfig(
            model_path=tmp_path / "dummy.xml",  # Not used when model provided
            tracking_site=jaw_rigid_site_name,
            controller_config=ControllerConfig.feedforward_only(),
            simulation_config=SimulationConfig(max_duration=1.0),
        )

        validator = TrajectoryReproductionValidator(
            config=config,
            model=jaw_rigid_model,
        )

        assert validator is not None
        assert validator.model is jaw_rigid_model

    def test_validator_auto_extracts_actuator_limits(
        self,
        jaw_rigid_model: mujoco.MjModel,
        jaw_rigid_site_name: str,
        tmp_path: Path,
    ):
        """Validator auto-extracts actuator limits when configured."""
        from exoforge_evaluation.core.trajectory_reproduction import (
            TrajectoryReproductionValidator,
            ValidationConfig,
        )

        config = ValidationConfig(
            model_path=tmp_path / "dummy.xml",
            tracking_site=jaw_rigid_site_name,
            auto_extract_actuator_limits=True,
        )

        validator = TrajectoryReproductionValidator(
            config=config,
            model=jaw_rigid_model,
        )

        # Check that muscle forces were extracted
        assert validator.config.reproduction_config.max_isometric_forces is not None
        assert (
            len(validator.config.reproduction_config.max_isometric_forces)
            == jaw_rigid_model.nu
        )

    # -------------------------------------------------------------------------
    # Feedforward Simulation Tests
    # -------------------------------------------------------------------------

    def test_feedforward_control_produces_motion(
        self,
        jaw_rigid_model: mujoco.MjModel,
        jaw_rigid_data: mujoco.MjData,
        jaw_muscle_forces: np.ndarray,
        jaw_rigid_site_name: str,
        synthetic_jaw_trajectory: dict,
    ):
        """Feedforward control signals produce model motion."""
        import mujoco

        from exoforge_control.inverse.trajectory_reproduction_pipeline import (
            TrajectoryReproductionConfig,
            TrajectoryReproductionPipeline,
        )

        # Setup pipeline
        config = TrajectoryReproductionConfig(
            max_isometric_forces=jaw_muscle_forces,
            regularization=0.01,
        )

        pipeline = TrajectoryReproductionPipeline(
            jaw_rigid_model, jaw_rigid_data, config=config
        )

        # Compute controls for short trajectory
        positions = synthetic_jaw_trajectory["positions"][:5]
        timestamps = synthetic_jaw_trajectory["timestamps"][:5]
        result = pipeline.reproduce_trajectory(
            target_positions=positions,
            target_site=jaw_rigid_site_name,
            timestamps=timestamps,
        )

        # Record initial site position
        mujoco.mj_forward(jaw_rigid_model, jaw_rigid_data)
        site_id = mujoco.mj_name2id(
            jaw_rigid_model, mujoco.mjtObj.mjOBJ_SITE, jaw_rigid_site_name
        )
        initial_pos = jaw_rigid_data.site_xpos[site_id].copy()

        # Apply first control and step
        controls = result.control_trajectory.controls
        jaw_rigid_data.ctrl[:] = controls[0]

        for _ in range(100):
            mujoco.mj_step(jaw_rigid_model, jaw_rigid_data)

        # Check site has moved
        final_pos = jaw_rigid_data.site_xpos[site_id].copy()
        motion = np.linalg.norm(final_pos - initial_pos)

        # Motion should be non-zero (actuators activated the model)
        assert motion > 1e-6, f"Expected motion but got {motion}"


# =============================================================================
# Test Class: Generic MuJoCo Model Tests
# =============================================================================


class TestTrajectoryReproductionGeneric:
    """Tests using simple motor-driven models to verify generic support."""

    def test_motor_model_instantiation(
        self,
        simple_model: mujoco.MjModel,
        tmp_path: Path,
    ):
        """Validator works with simple motor-driven model."""
        from exoforge_evaluation.core.trajectory_reproduction import (
            TrajectoryReproductionValidator,
            ValidationConfig,
        )

        config = ValidationConfig(
            model_path=tmp_path / "dummy.xml",
            tracking_site="target_site",
            auto_extract_actuator_limits=False,  # Motors don't have muscle forces
        )

        validator = TrajectoryReproductionValidator(
            config=config,
            model=simple_model,
        )

        assert validator is not None
        assert validator.model is simple_model
        assert validator.model.nu == 3  # 3 motor actuators

    def test_motor_model_force_extraction(
        self,
        simple_model: mujoco.MjModel,
    ):
        """Force extraction returns gear ratios for motor actuators."""
        from exoforge_control.inverse.force_distribution import extract_muscle_forces

        forces = extract_muscle_forces(simple_model)

        # Should return array of same size as nu
        assert forces.shape[0] == simple_model.nu
        # Motor actuators should return gear ratios (typically 1.0 for basic motors)
        assert np.all(forces >= 0)
