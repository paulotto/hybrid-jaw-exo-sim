# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Unit Tests for Simulation Recording and Evaluation Module.

Tests the comprehensive simulation recording and evaluation pipeline:
- SimulationRecorder: Record PID-controlled simulations
- RecordingConfig: Recording configuration
- RecordingReader: Read NPZ recording files
- EvaluationRunner: Compute metrics from recordings
- EvaluationConfig/Results: Evaluation configuration and results

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def multi_actuator_model_xml() -> str:
    """Model with multiple actuators for simulation tests."""
    return """
    <mujoco model="multi_actuator">
        <option timestep="0.002"/>
        <worldbody>
            <body name="base">
                <geom type="sphere" size="0.01"/>
                <body name="mandible" pos="0.05 0 -0.07">
                    <joint name="jaw_hinge" type="hinge" axis="0 1 0" range="-0.1 0.6"/>
                    <geom type="box" size="0.02 0.03 0.01"/>
                    <site name="incisal_point" pos="0.05 0 0"/>
                    <site name="muscle1_ins" pos="0 0.02 0.01"/>
                    <site name="muscle2_ins" pos="0 -0.02 0.01"/>
                    <site name="muscle3_ins" pos="-0.02 0 0.01"/>
                </body>
                <site name="muscle1_org" pos="0 0.04 0.02"/>
                <site name="muscle2_org" pos="0 -0.04 0.02"/>
                <site name="muscle3_org" pos="-0.04 0 0.02"/>
            </body>
        </worldbody>
        <tendon>
            <spatial name="tendon1">
                <site site="muscle1_org"/>
                <site site="muscle1_ins"/>
            </spatial>
            <spatial name="tendon2">
                <site site="muscle2_org"/>
                <site site="muscle2_ins"/>
            </spatial>
            <spatial name="tendon3">
                <site site="muscle3_org"/>
                <site site="muscle3_ins"/>
            </spatial>
        </tendon>
        <actuator>
            <muscle name="muscle1" tendon="tendon1" force="50" ctrllimited="true" ctrlrange="0 1"/>
            <muscle name="muscle2" tendon="tendon2" force="50" ctrllimited="true" ctrlrange="0 1"/>
            <muscle name="muscle3" tendon="tendon3" force="30" ctrllimited="true" ctrlrange="0 1"/>
        </actuator>
    </mujoco>
    """


@pytest.fixture
def mujoco_model(multi_actuator_model_xml: str):
    """Create MuJoCo model and data from XML string."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(multi_actuator_model_xml)
    data = mujoco.MjData(model)
    return model, data


@pytest.fixture
def sample_reference(mujoco_model):
    """Create a sample actuator length reference."""
    from exoforge_control.tracking.reference_generator import ActuatorLengthReference

    model, data = mujoco_model

    # Generate simple trajectory
    num_frames = 50
    times = np.linspace(0, 0.1, num_frames)  # 100ms trajectory

    # Simulate motion to get realistic actuator lengths
    import mujoco

    lengths = []
    for i in range(num_frames):
        # Oscillate joint
        data.qpos[0] = 0.3 * np.sin(2 * np.pi * times[i] / 0.1)
        mujoco.mj_forward(model, data)
        lengths.append(data.actuator_length.copy())

    lengths = np.array(lengths)
    actuator_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(model.nu)
    ]

    return ActuatorLengthReference(
        times=times,
        lengths=lengths,
        actuator_names=actuator_names,
        actuator_ids=list(range(model.nu)),
        sample_rate=500.0,
        metadata={"test": True},
    )


# =============================================================================
# State Extractor Tests
# =============================================================================


class TestStateExtractorComponents:
    """Tests for state extractor component sets."""

    def test_tracking_components_defined(self):
        """Test TRACKING_COMPONENTS is defined and has expected components."""
        from exoforge_evaluation.core.state_extractor import TRACKING_COMPONENTS

        assert "time" in TRACKING_COMPONENTS
        assert "qpos" in TRACKING_COMPONENTS
        assert "qvel" in TRACKING_COMPONENTS
        assert "ctrl" in TRACKING_COMPONENTS
        assert "site_xpos" in TRACKING_COMPONENTS

    def test_evaluation_components_superset_of_tracking(self):
        """Test EVALUATION_COMPONENTS is superset of TRACKING_COMPONENTS."""
        from exoforge_evaluation.core.state_extractor import (
            EVALUATION_COMPONENTS,
            TRACKING_COMPONENTS,
        )

        tracking_set = set(TRACKING_COMPONENTS)
        eval_set = set(EVALUATION_COMPONENTS)

        # All tracking components should be in evaluation
        assert tracking_set.issubset(eval_set)

        # Evaluation should have additional components
        assert "qacc" in EVALUATION_COMPONENTS
        assert "actuator_force" in EVALUATION_COMPONENTS
        assert "efc_force" in EVALUATION_COMPONENTS


# =============================================================================
# Config Serialization Tests
# =============================================================================


class TestConfigSerialization:
    """Tests for PIDConfig and TrackerConfig serialization."""

    def test_pid_config_to_dict(self):
        """Test PIDConfig.to_dict() serialization."""
        from exoforge_control.pid import PIDConfig

        config = PIDConfig(
            kp=75.0,
            ki=8.0,
            kd=15.0,
            anti_windup_limit=2.0,
            invert_error=True,
            output_limits=(0.0, 1.0),
        )

        d = config.to_dict()
        assert d["kp"] == 75.0
        assert d["ki"] == 8.0
        assert d["kd"] == 15.0
        assert d["anti_windup_limit"] == 2.0
        assert d["invert_error"] is True
        assert d["output_limits"] == [0.0, 1.0]

    def test_pid_config_from_dict(self):
        """Test PIDConfig.from_dict() deserialization."""
        from exoforge_control.pid import PIDConfig

        d = {
            "kp": 75.0,
            "ki": 8.0,
            "kd": 15.0,
            "anti_windup_limit": 2.0,
            "invert_error": True,
            "output_limits": [0.0, 1.0],
        }

        config = PIDConfig.from_dict(d)
        assert config.kp == 75.0
        assert config.ki == 8.0
        assert config.kd == 15.0
        assert config.anti_windup_limit == 2.0
        assert config.invert_error is True
        assert config.output_limits == (0.0, 1.0)

    def test_pid_config_roundtrip(self):
        """Test PIDConfig serialization roundtrip."""
        from exoforge_control.pid import PIDConfig

        original = PIDConfig(
            kp=50.0,
            ki=5.0,
            kd=10.0,
            derivative_filter_tau=0.01,
            error_deadband=0.001,
        )

        d = original.to_dict()
        restored = PIDConfig.from_dict(d)

        assert restored.kp == original.kp
        assert restored.ki == original.ki
        assert restored.kd == original.kd
        assert restored.derivative_filter_tau == original.derivative_filter_tau
        assert restored.error_deadband == original.error_deadband

    def test_tracker_config_to_dict(self):
        """Test TrackerConfig.to_dict() serialization."""
        from exoforge_control.pid import PIDConfig
        from exoforge_control.tracking.tracker import TrackerConfig

        pid = PIDConfig(kp=75.0, ki=8.0, kd=15.0, invert_error=True)
        config = TrackerConfig(
            pid_config=pid,
            interpolation_kind="cubic",
            loop_trajectory=True,
            record_history=False,
            history_downsample=2,
        )

        d = config.to_dict()
        assert d["interpolation_kind"] == "cubic"
        assert d["loop_trajectory"] is True
        assert d["record_history"] is False
        assert d["history_downsample"] == 2
        assert d["pid_config"]["kp"] == 75.0
        assert d["pid_config"]["invert_error"] is True

    def test_tracker_config_from_dict(self):
        """Test TrackerConfig.from_dict() deserialization."""
        from exoforge_control.tracking.tracker import TrackerConfig

        d = {
            "pid_config": {"kp": 75.0, "ki": 8.0, "kd": 15.0, "invert_error": True},
            "interpolation_kind": "cubic",
            "loop_trajectory": True,
            "record_history": False,
            "history_downsample": 2,
        }

        config = TrackerConfig.from_dict(d)
        assert config.interpolation_kind == "cubic"
        assert config.loop_trajectory is True
        assert config.record_history is False
        assert config.history_downsample == 2
        assert config.pid_config.kp == 75.0
        assert config.pid_config.invert_error is True

    def test_tracker_config_roundtrip(self):
        """Test TrackerConfig serialization roundtrip."""
        from exoforge_control.pid import PIDConfig
        from exoforge_control.tracking.tracker import TrackerConfig

        pid = PIDConfig(kp=50.0, ki=5.0, kd=10.0, anti_windup_limit=1.5)
        original = TrackerConfig(
            pid_config=pid,
            interpolation_kind="linear",
            loop_trajectory=False,
        )

        d = original.to_dict()
        restored = TrackerConfig.from_dict(d)

        assert restored.interpolation_kind == original.interpolation_kind
        assert restored.loop_trajectory == original.loop_trajectory
        assert restored.pid_config.kp == original.pid_config.kp
        assert restored.pid_config.anti_windup_limit == original.pid_config.anti_windup_limit


class TestReferenceConfigStorage:
    """Tests for storing/loading tracker config in ActuatorLengthReference."""

    def test_reference_save_load_with_config(self, mujoco_model, sample_reference):
        """Test saving and loading reference with tracker config."""
        from exoforge_control.pid import PIDConfig
        from exoforge_control.tracking.tracker import TrackerConfig

        # Create custom config
        pid = PIDConfig(kp=75.0, ki=8.0, kd=15.0, invert_error=True)
        tracker_config = TrackerConfig(
            pid_config=pid,
            interpolation_kind="cubic",
            loop_trajectory=True,
        )

        # Store config in reference
        sample_reference.set_tracker_config(tracker_config, tracking_site="incisal_point")

        # Save to file
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            ref_path = Path(f.name)

        try:
            sample_reference.save(ref_path)

            # Load and verify
            from exoforge_control.tracking.reference_generator import (
                ActuatorLengthReference,
            )
            loaded = ActuatorLengthReference.load(ref_path)

            assert loaded.tracking_site == "incisal_point"
            assert loaded.tracker_config is not None

            # Get config object
            restored_config = loaded.get_tracker_config()
            assert restored_config is not None
            assert restored_config.interpolation_kind == "cubic"
            assert restored_config.loop_trajectory is True
            assert restored_config.pid_config.kp == 75.0
            assert restored_config.pid_config.invert_error is True
        finally:
            ref_path.unlink()

    def test_reference_backward_compatibility(self, mujoco_model, sample_reference):
        """Test loading reference without config (backward compatibility)."""
        # sample_reference doesn't have config set
        assert sample_reference.tracker_config is None
        assert sample_reference.tracking_site is None

        # get_tracker_config should return None
        assert sample_reference.get_tracker_config() is None

    def test_recorder_uses_config_from_reference(self, mujoco_model, sample_reference):
        """Test SimulationRecorder uses config from reference when not provided."""
        from exoforge_control.pid import PIDConfig
        from exoforge_control.tracking.tracker import TrackerConfig
        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )

        model, data = mujoco_model

        # Create config and store in reference
        pid = PIDConfig(kp=99.0, ki=9.9, kd=9.0)
        tracker_config = TrackerConfig(pid_config=pid, interpolation_kind="cubic")
        sample_reference.set_tracker_config(tracker_config, tracking_site="incisal_point")

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        try:
            config = RecordingConfig(output_path=output_path)

            # Create recorder WITHOUT explicitly passing tracker_config
            recorder = SimulationRecorder.from_reference(
                model, data, sample_reference, config
                # Note: no tracker_config or tracking_site passed
            )

            # Verify the config from reference was used
            assert recorder._tracker._config.interpolation_kind == "cubic"
            assert recorder._tracker._config.pid_config.kp == 99.0
            assert recorder._tracker._tracking_site_id is not None
        finally:
            output_path.unlink(missing_ok=True)


# =============================================================================
# Recording Config Tests
# =============================================================================


class TestRecordingConfig:
    """Tests for RecordingConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        from exoforge_evaluation.core.simulation_recorder import RecordingConfig
        from exoforge_evaluation.core.state_extractor import EVALUATION_COMPONENTS

        config = RecordingConfig(output_path=Path("test.npz"))

        assert config.output_path == Path("test.npz")
        assert config.components == list(EVALUATION_COMPONENTS)
        assert config.buffer_size == 100
        assert config.precision == "float32"
        assert config.record_tracking_data is True
        assert config.metadata == {}

    def test_custom_values(self):
        """Test custom configuration values."""
        from exoforge_evaluation.core.simulation_recorder import RecordingConfig

        config = RecordingConfig(
            output_path=Path("custom.npz"),
            components=["qpos", "qvel"],
            buffer_size=50,
            precision="float64",
            record_tracking_data=False,
            metadata={"custom": "value"},
        )

        assert config.components == ["qpos", "qvel"]
        assert config.buffer_size == 50
        assert config.precision == "float64"
        assert config.record_tracking_data is False
        assert config.metadata["custom"] == "value"


# =============================================================================
# Simulation Recorder Tests
# =============================================================================


class TestSimulationRecorder:
    """Tests for SimulationRecorder class."""

    def test_from_reference(self, mujoco_model, sample_reference):
        """Test creating recorder from reference."""
        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        config = RecordingConfig(output_path=output_path)

        recorder = SimulationRecorder.from_reference(
            model, data, sample_reference, config
        )

        assert recorder.tracker is not None
        assert recorder.state_recorder is not None
        assert recorder.reference is sample_reference

    def test_record_step(self, mujoco_model, sample_reference):
        """Test recording simulation steps."""
        import mujoco

        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        config = RecordingConfig(
            output_path=output_path,
            components=["qpos", "qvel", "ctrl"],  # Minimal for speed
        )

        with SimulationRecorder.from_reference(
            model, data, sample_reference, config
        ) as recorder:
            # Run a few steps
            for _ in range(10):
                mujoco.mj_step(model, data)
                recorder.record_step()

        assert recorder.num_frames == 10
        assert recorder.result is not None
        assert recorder.result.num_frames == 10

        # Cleanup
        output_path.unlink()

    def test_tracking_data_recorded(self, mujoco_model, sample_reference):
        """Test that tracking data is recorded."""
        import mujoco

        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        config = RecordingConfig(
            output_path=output_path,
            components=["qpos", "qvel", "ctrl"],
            record_tracking_data=True,
        )

        with SimulationRecorder.from_reference(
            model, data, sample_reference, config
        ) as recorder:
            for _ in range(20):
                mujoco.mj_step(model, data)
                recorder.record_step()

        # Load and check tracking data
        npz = np.load(output_path, allow_pickle=True)
        assert "tracking_targets" in npz
        assert "tracking_actuals" in npz
        assert "tracking_errors" in npz
        assert "tracking_controls" in npz

        targets = npz["tracking_targets"]
        assert targets.shape[0] == 20
        assert targets.shape[1] == model.nu

        # Cleanup
        output_path.unlink()

    def test_result_metrics(self, mujoco_model, sample_reference):
        """Test that result includes tracking metrics."""
        import mujoco

        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        config = RecordingConfig(
            output_path=output_path,
            components=["qpos", "qvel", "ctrl"],
        )

        with SimulationRecorder.from_reference(
            model, data, sample_reference, config
        ) as recorder:
            for _ in range(10):
                mujoco.mj_step(model, data)
                recorder.record_step()

        result = recorder.result
        assert result is not None
        assert result.sim_duration_s >= 0

        # Cleanup
        output_path.unlink()

    def test_comprehensive_metadata_stored(self, mujoco_model, sample_reference):
        """Test that comprehensive metadata is stored for reproducibility."""
        import json

        import mujoco

        from exoforge_control.pid import PIDConfig
        from exoforge_control.tracking.tracker import TrackerConfig
        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        # Create custom PID config
        pid_config = PIDConfig(kp=75.0, ki=8.0, kd=15.0, invert_error=True)
        tracker_config = TrackerConfig(
            pid_config=pid_config,
            interpolation_kind="cubic",
            loop_trajectory=True,
        )

        config = RecordingConfig(
            output_path=output_path,
            components=["qpos", "qvel", "ctrl"],
        )

        with SimulationRecorder.from_reference(
            model, data, sample_reference, config, tracker_config=tracker_config
        ) as recorder:
            for _ in range(5):
                mujoco.mj_step(model, data)
                recorder.record_step()

        # Load and check metadata
        npz = np.load(output_path, allow_pickle=True)
        metadata = json.loads(str(npz["metadata"]))

        # Check model info
        assert "model" in metadata
        assert metadata["model"]["timestep"] == model.opt.timestep
        assert metadata["model"]["nq"] == model.nq
        assert metadata["model"]["nu"] == model.nu

        # Check actuator info
        assert "actuator" in metadata
        assert metadata["actuator"]["num_actuators"] == model.nu

        # Check tracker config with PID settings
        assert "tracker" in metadata
        assert metadata["tracker"]["interpolation_kind"] == "cubic"
        assert metadata["tracker"]["loop_trajectory"] is True

        # Check PID config
        assert "pid_config" in metadata["tracker"]
        pid = metadata["tracker"]["pid_config"]
        assert pid["kp"] == 75.0
        assert pid["ki"] == 8.0
        assert pid["kd"] == 15.0
        assert pid["invert_error"] is True

        # Check reference info
        assert "reference" in metadata
        assert metadata["reference"]["num_frames"] == sample_reference.num_frames
        assert metadata["reference"]["sample_rate"] == sample_reference.sample_rate

        # Check recording config
        assert "recording" in metadata
        assert metadata["recording"]["components"] == ["qpos", "qvel", "ctrl"]

        # Cleanup
        output_path.unlink()


# =============================================================================
# Recording Reader Tests
# =============================================================================


class TestRecordingReader:
    """Tests for RecordingReader class."""

    def test_load_recording(self, mujoco_model, sample_reference):
        """Test loading a recording."""
        import mujoco

        from exoforge_evaluation.core.evaluation_runner import RecordingReader
        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        config = RecordingConfig(
            output_path=output_path,
            components=["qpos", "qvel", "ctrl", "act"],
        )

        # Create recording
        with SimulationRecorder.from_reference(
            model, data, sample_reference, config
        ) as recorder:
            for _ in range(15):
                mujoco.mj_step(model, data)
                recorder.record_step()

        # Read recording
        reader = RecordingReader(output_path)

        assert reader.num_frames == 15
        assert reader.timestep == model.opt.timestep
        assert reader.has_tracking_data

        # Cleanup
        output_path.unlink()

    def test_get_frame(self, mujoco_model, sample_reference):
        """Test getting a single frame."""
        import mujoco

        from exoforge_evaluation.core.evaluation_runner import RecordingReader
        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        config = RecordingConfig(
            output_path=output_path,
            components=["qpos", "qvel", "ctrl"],
        )

        with SimulationRecorder.from_reference(
            model, data, sample_reference, config
        ) as recorder:
            for _ in range(10):
                mujoco.mj_step(model, data)
                recorder.record_step()

        reader = RecordingReader(output_path)

        # Get first frame
        frame0 = reader.get_frame(0)
        assert "qpos" in frame0
        assert "qvel" in frame0
        assert len(frame0["qpos"]) == model.nq

        # Get last frame
        frame9 = reader.get_frame(9)
        assert "qpos" in frame9

        # Test out of range
        with pytest.raises(IndexError):
            reader.get_frame(100)

        # Cleanup
        output_path.unlink()

    def test_apply_state(self, mujoco_model, sample_reference):
        """Test applying state to MuJoCo data."""
        import mujoco

        from exoforge_evaluation.core.evaluation_runner import RecordingReader
        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        config = RecordingConfig(
            output_path=output_path,
            components=["qpos", "qvel", "ctrl"],
        )

        # Record with different positions
        original_qpos = []
        with SimulationRecorder.from_reference(
            model, data, sample_reference, config
        ) as recorder:
            for i in range(10):
                data.qpos[0] = 0.1 * i  # Manually set different positions
                mujoco.mj_forward(model, data)
                original_qpos.append(data.qpos[0])
                recorder.record_step()

        reader = RecordingReader(output_path)

        # Reset data and apply frame 5
        data.qpos[:] = 0
        reader.apply_state(model, data, 5)

        # qpos should be restored
        assert np.isclose(data.qpos[0], original_qpos[5], atol=1e-6)

        # Cleanup
        output_path.unlink()


# =============================================================================
# Evaluation Config Tests
# =============================================================================


class TestEvaluationConfig:
    """Tests for EvaluationConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        from exoforge_evaluation.core.evaluation_runner import EvaluationConfig

        config = EvaluationConfig(
            recording_path=Path("test.npz"),
            metrics=["tracking_error"],
        )

        assert config.recording_path == Path("test.npz")
        assert config.output_path is None
        assert config.downsample == 1
        assert config.start_frame == 0
        assert config.end_frame is None

    def test_metric_spec(self):
        """Test MetricSpec creation."""
        from exoforge_evaluation.core.evaluation_runner import MetricSpec

        spec = MetricSpec(
            name="contact_force",
            params={"flex_name": "face_pad"},
        )

        assert spec.name == "contact_force"
        assert spec.params["flex_name"] == "face_pad"


# =============================================================================
# Evaluation Results Tests
# =============================================================================


class TestEvaluationResults:
    """Tests for EvaluationResults dataclass."""

    def test_to_dict(self):
        """Test converting results to dict."""
        from exoforge_evaluation.core.base_metric import MetricResult
        from exoforge_evaluation.core.evaluation_runner import (
            EvaluationResults,
            MetricTimeSeries,
        )

        results = EvaluationResults(
            recording_path=Path("test.npz"),
            metrics={
                "test_metric": MetricTimeSeries(
                    name="test_metric",
                    times=np.array([0.0, 0.1, 0.2]),
                    values=[],
                    aggregated=MetricResult(
                        name="test_metric",
                        values={"mean": 1.5},
                    ),
                )
            },
            eval_duration_s=1.5,
        )

        result_dict = results.to_dict()

        assert result_dict["recording"]["path"] == "test.npz"
        assert result_dict["eval_duration_s"] == 1.5
        assert "test_metric" in result_dict["metrics"]

    def test_save_and_load(self):
        """Test saving and loading results."""
        from exoforge_evaluation.core.base_metric import MetricResult
        from exoforge_evaluation.core.evaluation_runner import (
            EvaluationResults,
            MetricTimeSeries,
        )

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            output_path = Path(f.name)

        results = EvaluationResults(
            recording_path=Path("test.npz"),
            metrics={
                "test_metric": MetricTimeSeries(
                    name="test_metric",
                    times=np.array([0.0, 0.1]),
                    values=[],
                    aggregated=MetricResult(
                        name="test_metric",
                        values={"mean": 2.5},
                    ),
                )
            },
            eval_duration_s=2.0,
        )

        results.save(output_path)

        # Load back
        loaded = EvaluationResults.load(output_path)

        assert loaded.recording_path == Path("test.npz")
        assert loaded.eval_duration_s == 2.0
        assert "test_metric" in loaded.metrics

        # Cleanup
        output_path.unlink()


# =============================================================================
# Integration Tests
# =============================================================================


class TestRecordAndEvaluatePipeline:
    """Integration tests for full record + evaluate pipeline."""

    def test_end_to_end_pipeline(self, mujoco_model, sample_reference):
        """Test complete record → evaluate pipeline."""
        import mujoco

        from exoforge_evaluation.core.simulation_recorder import (
            RecordingConfig,
            SimulationRecorder,
        )
        from exoforge_evaluation.core.state_extractor import TRACKING_COMPONENTS

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            recording_path = Path(f.name)

        # Step 1: Record simulation
        record_config = RecordingConfig(
            output_path=recording_path,
            components=list(TRACKING_COMPONENTS),
        )

        with SimulationRecorder.from_reference(
            model, data, sample_reference, record_config
        ) as recorder:
            for _ in range(30):
                mujoco.mj_step(model, data)
                recorder.record_step()

        assert recording_path.exists()
        assert recorder.result is not None

        # Step 2: Verify result has simulation timing
        result = recorder.result
        assert result.sim_duration_s >= 0

        # Cleanup
        recording_path.unlink()

    def test_run_recorded_simulation_convenience(self, mujoco_model, sample_reference):
        """Test the convenience function run_recorded_simulation."""
        from exoforge_evaluation.core.simulation_recorder import run_recorded_simulation
        from exoforge_evaluation.core.state_extractor import TRACKING_COMPONENTS

        model, data = mujoco_model

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            output_path = Path(f.name)

        # Use convenience function
        result = run_recorded_simulation(
            model=model,
            data=data,
            reference=sample_reference,
            output_path=output_path,
            components=list(TRACKING_COMPONENTS),
            max_duration=0.02,  # Short duration
        )

        assert result.num_frames > 0
        assert result.output_path == output_path
        assert result.sim_duration_s >= 0

        # Cleanup
        output_path.unlink()


# =============================================================================
# Core Module Export Tests
# =============================================================================


class TestCoreModuleExports:
    """Tests for exoforge_evaluation.core module exports."""

    def test_imports_from_core(self):
        """Test that all new classes can be imported from core."""
        from exoforge_evaluation.core import (
            DEFAULT_COMPONENTS,
            EVALUATION_COMPONENTS,
            FULL_REPLAY_COMPONENTS,
            # State extraction
            TRACKING_COMPONENTS,
            EvaluationConfig,
            EvaluationResults,
            # Evaluation
            EvaluationRunner,
            MetricSpec,
            MetricTimeSeries,
            RecordingConfig,
            RecordingReader,
            RecordingResult,
            # Simulation recording
            SimulationRecorder,
            StateRecorder,
            evaluate_recording,
            extract_state,
            run_recorded_simulation,
        )

        # Verify they are the correct types
        assert callable(extract_state)
        assert callable(run_recorded_simulation)
        assert callable(evaluate_recording)

        # Verify component lists are non-empty
        assert len(TRACKING_COMPONENTS) > 0
        assert len(EVALUATION_COMPONENTS) > 0
        assert len(DEFAULT_COMPONENTS) > 0
        assert len(FULL_REPLAY_COMPONENTS) > 0

        # Verify classes exist
        assert StateRecorder is not None
        assert SimulationRecorder is not None
        assert RecordingConfig is not None
        assert RecordingResult is not None
        assert EvaluationRunner is not None
        assert EvaluationConfig is not None
        assert EvaluationResults is not None
        assert MetricSpec is not None
        assert MetricTimeSeries is not None
        assert RecordingReader is not None
