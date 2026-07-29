#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Tests for SyncedPlayback Fast Replay Mode
=========================================

Tests verifying that fast replay (mj_kinematics + direct assignment)
produces identical results to recomputed replay (mj_fwdKinematics)
and matches the original simulation output.

Test Strategy:
    1. Record a simulation with FULL_REPLAY_COMPONENTS
    2. Compare fast replay vs recomputed replay state restoration
    3. Verify both match original simulation values
    4. Test automatic fallback on dimension mismatch

Test Classes:
    TestFastReplayCorrectness: Verify fast mode matches recompute mode
    TestFastReplayFallback: Test automatic fallback behavior
    TestFastReplayPerformance: Timing comparison (optional)
"""

import logging
import time

import numpy as np
import pytest


def _ffmpeg_available() -> bool:
    try:
        import imageio_ffmpeg  # noqa: F401
        return True
    except Exception:
        return False

import mujoco

from exoforge_evaluation.core.state_extractor import (
    DEFAULT_COMPONENTS,
    FULL_REPLAY_COMPONENTS,
    extract_state,
)
from exoforge_evaluation.core.state_reader import StateReader
from exoforge_evaluation.core.state_recorder import StateRecorder
from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def simulation_recording(simple_model, simple_data, temp_dir):
    """Record a short simulation with FULL_REPLAY_COMPONENTS.

    Returns tuple of (model, data, state_reader, original_states).
    original_states contains the actual values at each step for comparison.
    """
    record_path = temp_dir / "full_replay_test.npz"
    original_states: list[dict] = []
    num_steps = 20

    with StateRecorder(
        record_path,
        metadata={"test": "full_replay"},
        uniform_time=True,
        timestep=simple_model.opt.timestep,
    ) as recorder:
        for i in range(num_steps):
            # Apply varying control to create interesting dynamics
            simple_data.ctrl[0] = 2.0 * np.sin(i * 0.3)
            simple_data.ctrl[1] = 1.5 * np.cos(i * 0.2)
            simple_data.ctrl[2] = 0.5 * np.sin(i * 0.5)

            # Step simulation
            mujoco.mj_step(simple_model, simple_data)

            # Extract and record state
            state = extract_state(simple_model, simple_data, FULL_REPLAY_COMPONENTS)
            recorder.append(state)

            # Store original values for comparison (including new components)
            original_states.append(
                {
                    "qpos": simple_data.qpos.copy(),
                    "qvel": simple_data.qvel.copy(),
                    "qacc": simple_data.qacc.copy(),
                    "site_xpos": simple_data.site_xpos.copy(),
                    "ctrl": simple_data.ctrl.copy(),
                    "actuator_force": simple_data.actuator_force.copy(),
                    "actuator_velocity": simple_data.actuator_velocity.copy(),
                    "qfrc_actuator": simple_data.qfrc_actuator.copy(),
                    "qfrc_bias": simple_data.qfrc_bias.copy(),
                }
            )

    reader = StateReader.load(record_path)
    yield simple_model, simple_data, reader, original_states
    reader.close()


@pytest.fixture
def default_recording(simple_model, simple_data, temp_dir):
    """Record simulation with DEFAULT_COMPONENTS only (no computed quantities).

    Used to test fallback behavior when full replay components unavailable.
    """
    record_path = temp_dir / "default_components_test.npz"
    num_steps = 10

    with StateRecorder(
        record_path,
        metadata={"test": "default_only"},
        uniform_time=True,
        timestep=simple_model.opt.timestep,
    ) as recorder:
        for i in range(num_steps):
            simple_data.ctrl[0] = np.sin(i * 0.3)
            mujoco.mj_step(simple_model, simple_data)
            state = extract_state(simple_model, simple_data, DEFAULT_COMPONENTS)
            recorder.append(state)

    reader = StateReader.load(record_path)
    yield simple_model, simple_data, reader
    reader.close()


# =============================================================================
# TestFastReplayCorrectness
# =============================================================================


class TestFastReplayCorrectness:
    """Test that fast replay produces correct results."""

    def test_fast_replay_matches_recomputed_qpos_qvel(self, simulation_recording):
        """Fast and recomputed modes should restore same qpos/qvel."""
        model, data, reader, _ = simulation_recording

        # Create two playback instances
        playback_fast = SyncedPlayback(model, data, None, reader, fast_replay=True)
        playback_recompute = SyncedPlayback(
            model, data, None, reader, fast_replay=False
        )

        for frame_idx in range(reader.num_frames):
            # Restore with fast mode
            playback_fast._restore_state(frame_idx, fast_replay=True)
            fast_qpos = data.qpos.copy()
            fast_qvel = data.qvel.copy()

            # Restore with recompute mode
            playback_recompute._restore_state(frame_idx, fast_replay=False)
            recompute_qpos = data.qpos.copy()
            recompute_qvel = data.qvel.copy()

            # qpos and qvel should be identical (both are input state)
            np.testing.assert_array_almost_equal(
                fast_qpos,
                recompute_qpos,
                err_msg=f"qpos mismatch at frame {frame_idx}",
            )
            np.testing.assert_array_almost_equal(
                fast_qvel,
                recompute_qvel,
                err_msg=f"qvel mismatch at frame {frame_idx}",
            )

    def test_fast_replay_matches_recomputed_site_xpos(self, simulation_recording):
        """Fast replay site_xpos should match original simulation exactly.

        Note: mj_kinematics and mj_fwdKinematics both compute site_xpos,
        but fast mode uses stored values from original simulation.
        Recompute mode may accumulate numerical differences over frames.
        """
        model, data, reader, original_states = simulation_recording

        if model.nsite == 0:
            pytest.skip("Model has no sites")

        playback = SyncedPlayback(model, data, None, reader, fast_replay=True)

        for frame_idx in range(reader.num_frames):
            # Restore with fast mode (uses stored site_xpos)
            playback._restore_state(frame_idx, fast_replay=True)
            fast_site_xpos = data.site_xpos.copy()

            # Fast mode should exactly match original simulation values
            np.testing.assert_array_almost_equal(
                fast_site_xpos,
                original_states[frame_idx]["site_xpos"],
                err_msg=f"site_xpos vs original mismatch at frame {frame_idx}",
            )

    def test_fast_replay_restores_qacc(self, simulation_recording):
        """Fast replay should restore qacc from stored values."""
        model, data, reader, original_states = simulation_recording

        playback = SyncedPlayback(model, data, None, reader, fast_replay=True)

        for frame_idx in range(reader.num_frames):
            # Clear qacc to verify it's restored
            data.qacc[:] = 0.0

            # Restore with fast mode
            playback._restore_state(frame_idx, fast_replay=True)

            # Compare to original simulation values (decimal=5 for float32 precision)
            np.testing.assert_array_almost_equal(
                data.qacc,
                original_states[frame_idx]["qacc"],
                decimal=5,
                err_msg=f"qacc mismatch at frame {frame_idx}",
            )

    def test_fast_replay_restores_actuator_force(self, simulation_recording):
        """Fast replay should restore actuator_force from stored values."""
        model, data, reader, original_states = simulation_recording

        if model.nu == 0:
            pytest.skip("Model has no actuators")

        playback = SyncedPlayback(model, data, None, reader, fast_replay=True)

        for frame_idx in range(reader.num_frames):
            # Clear actuator_force
            data.actuator_force[:] = 0.0

            # Restore with fast mode
            playback._restore_state(frame_idx, fast_replay=True)

            # Compare to original
            np.testing.assert_array_almost_equal(
                data.actuator_force,
                original_states[frame_idx]["actuator_force"],
                err_msg=f"actuator_force mismatch at frame {frame_idx}",
            )

    def test_fast_replay_restores_qfrc_actuator(self, simulation_recording):
        """Fast replay should restore qfrc_actuator from stored values."""
        model, data, reader, original_states = simulation_recording

        playback = SyncedPlayback(model, data, None, reader, fast_replay=True)

        for frame_idx in range(reader.num_frames):
            data.qfrc_actuator[:] = 0.0
            playback._restore_state(frame_idx, fast_replay=True)

            np.testing.assert_array_almost_equal(
                data.qfrc_actuator,
                original_states[frame_idx]["qfrc_actuator"],
                err_msg=f"qfrc_actuator mismatch at frame {frame_idx}",
            )

    def test_fast_replay_restores_actuator_velocity(self, simulation_recording):
        """Fast replay should restore actuator_velocity from stored values."""
        model, data, reader, original_states = simulation_recording

        if model.nu == 0:
            pytest.skip("Model has no actuators")

        playback = SyncedPlayback(model, data, None, reader, fast_replay=True)

        for frame_idx in range(reader.num_frames):
            data.actuator_velocity[:] = 0.0
            playback._restore_state(frame_idx, fast_replay=True)

            np.testing.assert_array_almost_equal(
                data.actuator_velocity,
                original_states[frame_idx]["actuator_velocity"],
                err_msg=f"actuator_velocity mismatch at frame {frame_idx}",
            )

    def test_fast_replay_restores_qfrc_bias(self, simulation_recording):
        """Fast replay should restore qfrc_bias from stored values."""
        model, data, reader, original_states = simulation_recording

        playback = SyncedPlayback(model, data, None, reader, fast_replay=True)

        for frame_idx in range(reader.num_frames):
            data.qfrc_bias[:] = 0.0
            playback._restore_state(frame_idx, fast_replay=True)

            np.testing.assert_array_almost_equal(
                data.qfrc_bias,
                original_states[frame_idx]["qfrc_bias"],
                err_msg=f"qfrc_bias mismatch at frame {frame_idx}",
            )

    def test_fast_replay_restores_ctrl(self, simulation_recording):
        """Fast replay should restore ctrl from stored values."""
        model, data, reader, original_states = simulation_recording

        if model.nu == 0:
            pytest.skip("Model has no actuators")

        playback = SyncedPlayback(model, data, None, reader, fast_replay=True)

        for frame_idx in range(reader.num_frames):
            data.ctrl[:] = 0.0
            playback._restore_state(frame_idx, fast_replay=True)

            np.testing.assert_array_almost_equal(
                data.ctrl,
                original_states[frame_idx]["ctrl"],
                err_msg=f"ctrl mismatch at frame {frame_idx}",
            )

    def test_replay_matches_original_simulation(self, simulation_recording):
        """Both replay modes should restore original simulation state."""
        model, data, reader, original_states = simulation_recording

        playback = SyncedPlayback(model, data, None, reader, fast_replay=True)

        for frame_idx in range(reader.num_frames):
            playback._restore_state(frame_idx, fast_replay=True)

            # Check core state matches original
            np.testing.assert_array_almost_equal(
                data.qpos,
                original_states[frame_idx]["qpos"],
                err_msg=f"qpos vs original mismatch at frame {frame_idx}",
            )
            np.testing.assert_array_almost_equal(
                data.qvel,
                original_states[frame_idx]["qvel"],
                err_msg=f"qvel vs original mismatch at frame {frame_idx}",
            )
            np.testing.assert_array_almost_equal(
                data.site_xpos,
                original_states[frame_idx]["site_xpos"],
                err_msg=f"site_xpos vs original mismatch at frame {frame_idx}",
            )


# =============================================================================
# TestFastReplayFallback
# =============================================================================


class TestFastReplayFallback:
    """Test automatic fallback when fast replay is not possible."""

    def test_fast_replay_property(self, simulation_recording):
        """Test fast_replay property reflects actual state."""
        model, data, reader, _ = simulation_recording

        playback_fast = SyncedPlayback(model, data, None, reader, fast_replay=True)
        assert playback_fast.fast_replay is True

        playback_recompute = SyncedPlayback(
            model, data, None, reader, fast_replay=False
        )
        assert playback_recompute.fast_replay is False

    def test_fallback_on_dimension_mismatch(self, temp_dir, caplog):
        """Test automatic fallback when stored dimensions don't match model.

        Creates a recording, then loads it with a different-sized model.
        """
        # Create model A and record
        model_a_xml = """
        <mujoco>
            <worldbody>
                <body name="box" pos="0 0 0.5">
                    <joint name="slide" type="slide" axis="1 0 0"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                    <site name="site1" pos="0 0 0"/>
                    <site name="site2" pos="0.1 0 0"/>
                </body>
            </worldbody>
        </mujoco>
        """
        model_a = mujoco.MjModel.from_xml_string(model_a_xml)
        data_a = mujoco.MjData(model_a)
        assert model_a.nsite == 2

        record_path = temp_dir / "mismatched_test.npz"
        with StateRecorder(record_path) as recorder:
            mujoco.mj_forward(model_a, data_a)
            state = extract_state(model_a, data_a, ["qpos", "qvel", "site_xpos"])
            recorder.append(state)

        # Create model B with different site count
        model_b_xml = """
        <mujoco>
            <worldbody>
                <body name="box" pos="0 0 0.5">
                    <joint name="slide" type="slide" axis="1 0 0"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                    <site name="site1" pos="0 0 0"/>
                </body>
            </worldbody>
        </mujoco>
        """
        model_b = mujoco.MjModel.from_xml_string(model_b_xml)
        data_b = mujoco.MjData(model_b)
        assert model_b.nsite == 1  # Different!

        reader = StateReader.load(record_path)

        # Request fast replay - should detect mismatch and disable
        with caplog.at_level(logging.WARNING):
            playback = SyncedPlayback(model_b, data_b, None, reader, fast_replay=True)

        # Should have fallen back
        assert playback.fast_replay is False
        assert "dimension mismatches" in caplog.text
        assert "site_xpos" in caplog.text

        reader.close()

    def test_no_fallback_warning_when_fast_replay_disabled(
        self, simulation_recording, caplog
    ):
        """No warning should be logged when fast_replay=False from start."""
        model, data, reader, _ = simulation_recording

        with caplog.at_level(logging.WARNING):
            playback = SyncedPlayback(model, data, None, reader, fast_replay=False)

        assert "dimension mismatches" not in caplog.text
        assert playback.fast_replay is False

    def test_fast_replay_validates_on_init(self, simulation_recording, caplog):
        """Fast replay validation occurs during __init__."""
        model, data, reader, _ = simulation_recording

        with caplog.at_level(logging.WARNING):
            playback = SyncedPlayback(model, data, None, reader, fast_replay=True)

        # Should be enabled (validation passed)
        assert playback.fast_replay is True
        # No warnings expected for matching dimensions
        assert "dimension mismatches" not in caplog.text


# =============================================================================
# TestFastReplayPerformance
# =============================================================================


class TestFastReplayPerformance:
    """Test performance characteristics of fast replay mode."""

    @pytest.mark.slow
    def test_fast_replay_is_faster_than_recompute(self, simulation_recording):
        """Fast replay should be faster than recompute mode.

        Note: This test may be flaky on CI due to timing variability.
        The actual speedup depends on model complexity (especially flex).
        """
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader, fast_replay=True)
        num_iterations = 5

        # Warm up
        for _ in range(3):
            playback._restore_state(0, fast_replay=True)
            playback._restore_state(0, fast_replay=False)

        # Time fast replay
        start_fast = time.perf_counter()
        for _ in range(num_iterations):
            for frame_idx in range(reader.num_frames):
                playback._restore_state(frame_idx, fast_replay=True)
        time_fast = time.perf_counter() - start_fast

        # Time recompute replay
        start_recompute = time.perf_counter()
        for _ in range(num_iterations):
            for frame_idx in range(reader.num_frames):
                playback._restore_state(frame_idx, fast_replay=False)
        time_recompute = time.perf_counter() - start_recompute

        # Fast should be at least as fast (may not be faster for simple models)
        # We use a generous margin since simple models don't show much difference
        assert time_fast <= time_recompute * 1.5, (
            f"Fast replay ({time_fast:.4f}s) should not be much slower than "
            f"recompute ({time_recompute:.4f}s)"
        )

    def test_method_override_works(self, simulation_recording):
        """Test that fast_replay parameter in _restore_state overrides instance setting."""
        model, data, reader, original_states = simulation_recording

        # Create with fast_replay=False, but call with fast_replay=True
        playback = SyncedPlayback(model, data, None, reader, fast_replay=False)
        assert playback.fast_replay is False

        # Should still work with override
        data.qacc[:] = 0.0
        playback._restore_state(0, fast_replay=True)

        # qacc should be restored (fast mode behavior)
        np.testing.assert_array_almost_equal(
            data.qacc,
            original_states[0]["qacc"],
            err_msg="qacc should be restored when fast_replay=True override used",
        )

        # Now test the opposite: instance fast=True, override=False
        playback2 = SyncedPlayback(model, data, None, reader, fast_replay=True)
        assert playback2.fast_replay is True

        # With override=False, qacc should be recomputed (not from storage)
        # In recompute mode, we don't directly assign qacc
        # This is a behavior test - the key thing is no errors occur
        playback2._restore_state(0, fast_replay=False)
        # State should still be valid
        assert not np.any(np.isnan(data.qpos))


# =============================================================================
# TestSkipForwardFlexcompData
# =============================================================================


class TestSkipForwardFlexcompData:
    """Test that skip_forward flag prevents mj_fwdKinematics calls during replay."""

    def test_skip_forward_prevents_fwd_kinematics_call(
        self, flex_model, flex_data, monkeypatch
    ):
        """Verify mj_fwdKinematics is never called when skip_forward=True.

        This test patches mj_fwdKinematics to track calls, creates a
        FlexcompData with skip_forward=True, and asserts the function
        is never invoked during vertex access.
        """
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        if flex_model.nflex == 0:
            pytest.skip("Model has no flex bodies")

        # First, populate valid flex vertex positions by calling forward once
        mujoco.mj_fwdKinematics(flex_model, flex_data)
        expected_verts = flex_data.flexvert_xpos.copy()

        # Track calls to mj_fwdKinematics
        fwd_kinematics_calls = []
        original_fwd_kinematics = mujoco.mj_fwdKinematics

        def tracked_fwd_kinematics(model, data):
            fwd_kinematics_calls.append((model, data))
            return original_fwd_kinematics(model, data)

        monkeypatch.setattr(mujoco, "mj_fwdKinematics", tracked_fwd_kinematics)

        # Create FlexcompData with skip_forward=True
        flex_data_instance = FlexcompData.first(
            flex_model, flex_data, skip_forward=True
        )

        # Access vertices - should NOT call mj_fwdKinematics
        vertices = flex_data_instance.get_vertices()

        # Verify no calls were made
        assert len(fwd_kinematics_calls) == 0, (
            f"mj_fwdKinematics should not be called with skip_forward=True, "
            f"but was called {len(fwd_kinematics_calls)} times"
        )

        # Vertices should still be valid (populated from earlier call)
        assert vertices.shape[0] == flex_data_instance.n_vertices
        assert vertices.shape[1] == 3

    def test_skip_forward_false_calls_fwd_kinematics(
        self, flex_model, flex_data, monkeypatch
    ):
        """Verify mj_fwdKinematics IS called when skip_forward=False (default)."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        if flex_model.nflex == 0:
            pytest.skip("Model has no flex bodies")

        # Track calls
        fwd_kinematics_calls = []
        original_fwd_kinematics = mujoco.mj_fwdKinematics

        def tracked_fwd_kinematics(model, data):
            fwd_kinematics_calls.append((model, data))
            return original_fwd_kinematics(model, data)

        monkeypatch.setattr(mujoco, "mj_fwdKinematics", tracked_fwd_kinematics)

        # Create FlexcompData with skip_forward=False (default)
        flex_data_instance = FlexcompData.first(
            flex_model, flex_data, skip_forward=False
        )

        # Access vertices - should call mj_fwdKinematics
        _ = flex_data_instance.get_vertices()

        # Verify call was made
        assert len(fwd_kinematics_calls) == 1, (
            f"mj_fwdKinematics should be called once with skip_forward=False, "
            f"but was called {len(fwd_kinematics_calls)} times"
        )

    def test_skip_forward_with_replay_integration(
        self, flex_model, flex_data, temp_dir, monkeypatch
    ):
        """Integration test: verify no recomputation during full replay cycle.

        Records a simulation, then replays with fast_replay=True and
        skip_forward=True to verify no mj_fwdKinematics calls occur.
        """
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        if flex_model.nflex == 0:
            pytest.skip("Model has no flex bodies")

        # Record a short simulation
        record_path = temp_dir / "skip_forward_integration.npz"
        with StateRecorder(
            record_path,
            metadata={"test": "skip_forward_integration"},
            uniform_time=True,
            timestep=flex_model.opt.timestep,
        ) as recorder:
            for i in range(5):
                mujoco.mj_step(flex_model, flex_data)
                state = extract_state(flex_model, flex_data, FULL_REPLAY_COMPONENTS)
                recorder.append(state)

        reader = StateReader.load(record_path)

        # Track mj_fwdKinematics calls during replay
        fwd_kinematics_calls = []
        original_fwd_kinematics = mujoco.mj_fwdKinematics

        def tracked_fwd_kinematics(model, data):
            fwd_kinematics_calls.append((model, data))
            return original_fwd_kinematics(model, data)

        monkeypatch.setattr(mujoco, "mj_fwdKinematics", tracked_fwd_kinematics)

        # Create playback with fast_replay=True
        playback = SyncedPlayback(
            flex_model, flex_data, None, reader, fast_replay=True
        )

        # Replay all frames
        for frame_idx in range(reader.num_frames):
            playback._restore_state(frame_idx, fast_replay=True)

            # Create FlexcompData with skip_forward=True (simulating metric access)
            flex_data_instance = FlexcompData.first(
                flex_model, flex_data, skip_forward=True
            )
            _ = flex_data_instance.get_vertices()

        # Verify no mj_fwdKinematics calls during entire replay
        assert len(fwd_kinematics_calls) == 0, (
            f"mj_fwdKinematics should never be called during fast replay, "
            f"but was called {len(fwd_kinematics_calls)} times"
        )

        reader.close()


# =============================================================================
# TestScreenshotExport
# =============================================================================


class TestScreenshotExport:
    """Tests for screenshot export functionality."""

    def test_export_screenshot_creates_file(self, simulation_recording, temp_dir):
        """Test that export_screenshot creates an image file."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader)

        output_path = temp_dir / "screenshot_test.png"
        playback.export_screenshot(
            output_path=output_path,
            frame_index=5,
            resolution=(320, 240),
            include_metrics=False,  # No metrics added
        )

        assert output_path.exists(), "Screenshot file should be created"

    def test_export_screenshot_uses_current_frame(self, simulation_recording, temp_dir):
        """Test that export_screenshot uses current frame when frame_index is None."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader)

        # Set current frame
        playback._playback_state.frame_index = 10

        output_path = temp_dir / "screenshot_current.png"
        playback.export_screenshot(
            output_path=output_path,
            frame_index=None,  # Should use current frame (10)
            resolution=(320, 240),
            include_metrics=False,
        )

        assert output_path.exists()

    def test_export_screenshot_sequence_creates_multiple_files(
        self, simulation_recording, temp_dir
    ):
        """Test that export_screenshot_sequence creates multiple files."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader)

        output_template = str(temp_dir / "seq_frame_{frame:05d}.png")
        frame_indices = [0, 5, 10, 15]

        playback.export_screenshot_sequence(
            output_template=output_template,
            frame_indices=frame_indices,
            resolution=(320, 240),
            include_metrics=False,
        )

        # Check all files created
        for idx in frame_indices:
            expected_path = temp_dir / f"seq_frame_{idx:05d}.png"
            assert expected_path.exists(), f"Screenshot for frame {idx} should exist"

    def test_export_screenshot_sequence_all_frames(
        self, simulation_recording, temp_dir
    ):
        """Test export_screenshot_sequence exports all frames when indices=None."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader)

        output_template = str(temp_dir / "all_frame_{frame:03d}.png")

        playback.export_screenshot_sequence(
            output_template=output_template,
            frame_indices=None,  # All frames
            resolution=(320, 240),
            include_metrics=False,
        )

        # Should create file for each frame
        for idx in range(reader.num_frames):
            expected_path = temp_dir / f"all_frame_{idx:03d}.png"
            assert expected_path.exists(), f"Frame {idx} should be exported"

    def test_export_screenshot_sequence_progress_callback(
        self, simulation_recording, temp_dir
    ):
        """Test that progress_callback is called during sequence export."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader)

        progress_values = []

        def track_progress(value: float):
            progress_values.append(value)

        output_template = str(temp_dir / "progress_frame_{frame:03d}.png")

        playback.export_screenshot_sequence(
            output_template=output_template,
            frame_indices=[0, 5, 10],
            resolution=(320, 240),
            include_metrics=False,
            progress_callback=track_progress,
        )

        # Progress should start at 0 and end at 1
        assert len(progress_values) > 0, "Progress callback should be called"
        assert progress_values[-1] == 1.0, "Final progress should be 1.0"

    @pytest.mark.skipif(not _ffmpeg_available(), reason="imageio[ffmpeg] not installed")
    def test_export_video_progress_callback(self, simulation_recording, temp_dir):
        """Test that progress_callback is called during video export."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader)

        progress_values = []

        def track_progress(value: float):
            progress_values.append(value)

        output_path = temp_dir / "progress_video.mp4"

        playback.export_video(
            output_path=output_path,
            fps=10,
            resolution=(320, 240),
            start_frame=0,
            end_frame=10,
            progress_callback=track_progress,
        )

        # Progress should be called
        assert len(progress_values) > 0, "Progress callback should be called"
        assert progress_values[-1] == 1.0, "Final progress should be 1.0"
        # Progress should increase monotonically
        for i in range(1, len(progress_values)):
            assert progress_values[i] >= progress_values[i - 1], "Progress should increase"


# =============================================================================
# TestSyncStateOnlyOptimization
# =============================================================================


class TestSyncStateOnlyOptimization:
    """Tests for sync(state_only=True) optimization in passive viewer path."""

    def test_passive_viewer_path_uses_state_only_for_fast_replay(self):
        """Test that _run_with_passive_viewer uses sync(state_only=True) for fast_replay."""
        import inspect

        source = inspect.getsource(SyncedPlayback._run_with_passive_viewer)

        # Should contain conditional sync logic
        assert "state_only=True" in source, (
            "_run_with_passive_viewer should use sync(state_only=True)"
        )
        assert "use_state_only_sync" in source, (
            "Should have use_state_only_sync variable"
        )

    def test_state_only_sync_enabled_for_fast_mode(self):
        """Test that state_only sync is enabled when fast_replay=True."""
        import inspect

        source = inspect.getsource(SyncedPlayback._run_with_passive_viewer)

        # Check logic: use_state_only_sync = use_fast and not use_pure_visual
        assert "use_fast" in source
        assert "use_pure_visual" in source

    def test_run_method_selects_correct_viewer(self, simulation_recording):
        """Test that run() selects the correct viewer based on mode."""
        import inspect

        model, data, reader, _ = simulation_recording
        source = inspect.getsource(SyncedPlayback.run)

        # Should dispatch to different methods based on pure_visual
        assert "_run_with_fast_visual_viewer" in source
        assert "_run_with_passive_viewer" in source
        assert "use_pure_visual" in source


class TestFastVisualViewerIntegration:
    """Integration tests for FastVisualViewer in SyncedPlayback."""

    def test_fast_visual_viewer_fallback_on_failure(self, simulation_recording):
        """Test that FastVisualViewer failure falls back to passive viewer."""
        import inspect

        source = inspect.getsource(SyncedPlayback._run_with_fast_visual_viewer)

        # Should have fallback logic
        assert "RuntimeError" in source or "except" in source
        assert "_run_with_passive_viewer" in source, (
            "Should fall back to passive viewer on failure"
        )

    def test_synced_playback_has_viewer_methods(self, simulation_recording):
        """Test that SyncedPlayback has both viewer runner methods."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader)

        assert hasattr(playback, "_run_with_fast_visual_viewer")
        assert hasattr(playback, "_run_with_passive_viewer")
        assert callable(playback._run_with_fast_visual_viewer)
        assert callable(playback._run_with_passive_viewer)


class TestExportPureVisualParameter:
    """Tests for pure_visual parameter propagation in export methods."""

    @pytest.mark.skipif(not _ffmpeg_available(), reason="imageio[ffmpeg] not installed")
    def test_export_video_uses_pure_visual(self, simulation_recording, temp_dir):
        """Test that export_video properly uses pure_visual parameter."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader, pure_visual=True)

        output_path = temp_dir / "pure_visual_export.mp4"

        # This should use pure_visual mode internally
        playback.export_video(
            output_path=output_path,
            fps=10,
            resolution=(320, 240),
            start_frame=0,
            end_frame=5,
            pure_visual=True,  # Explicit parameter
        )

        assert output_path.exists()

    def test_export_screenshot_uses_pure_visual(self, simulation_recording, temp_dir):
        """Test that export_screenshot properly uses pure_visual parameter."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader, pure_visual=True)

        output_path = temp_dir / "pure_visual_screenshot.png"

        playback.export_screenshot(
            output_path=output_path,
            frame_index=0,
            resolution=(320, 240),
            include_metrics=False,
            pure_visual=True,
        )

        assert output_path.exists()

    def test_export_respects_instance_pure_visual_default(self, simulation_recording, temp_dir):
        """Test that export methods respect instance pure_visual setting."""
        import inspect

        source = inspect.getsource(SyncedPlayback.export_video)

        # Should use instance setting when parameter is None
        assert "self._pure_visual" in source
        assert "use_pure_visual" in source


# =============================================================================
# TestLoopPacingAndTimestep
# =============================================================================


class TestLoopPacingAndTimestep:
    """Tests for loop pacing, Qt rate-limiting, and timestep handling."""

    def test_state_reader_has_timestep_property(self, simulation_recording):
        """Test that StateReader exposes timestep as a property."""
        model, data, reader, _ = simulation_recording

        # timestep should be accessible as a property
        assert hasattr(reader, "timestep")
        timestep = reader.timestep

        # Should match the model's timestep used during recording
        assert timestep is not None
        assert isinstance(timestep, float)
        assert timestep == pytest.approx(model.opt.timestep)

    def test_synced_playback_has_qt_pacer(self, simulation_recording):
        """Test that SyncedPlayback has _qt_pacer for Qt event rate-limiting."""
        from exoforge_evaluation.visualization.frame_pacer import FramePacer

        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader)

        assert hasattr(playback, "_qt_pacer")
        assert isinstance(playback._qt_pacer, FramePacer)

    def test_synced_playback_has_last_metric_frame_tracker(self, simulation_recording):
        """Test that SyncedPlayback tracks last metric frame for optimization."""
        model, data, reader, _ = simulation_recording
        playback = SyncedPlayback(model, data, None, reader)

        assert hasattr(playback, "_last_metric_frame")
        assert playback._last_metric_frame == -1  # Initial value

    def test_synced_simulation_has_qt_pacer(self, simple_model, simple_data):
        """Test that SyncedSimulation has _qt_pacer for Qt event rate-limiting."""
        from exoforge_evaluation.visualization.frame_pacer import FramePacer
        from exoforge_evaluation.visualization.synced_simulation import SyncedSimulation

        sim = SyncedSimulation(simple_model, simple_data, None)

        assert hasattr(sim, "_qt_pacer")
        assert isinstance(sim._qt_pacer, FramePacer)

    def test_frame_pacer_has_pace_method(self):
        """Test that FramePacer has pace() method for loop rate-limiting."""
        from exoforge_evaluation.visualization.frame_pacer import FramePacer

        pacer = FramePacer()

        assert hasattr(pacer, "pace")
        assert callable(pacer.pace)

    def test_run_methods_use_pace(self, simulation_recording):
        """Test that run methods include pace() calls."""
        import inspect

        # Check _run_with_fast_visual_viewer
        source_fast = inspect.getsource(SyncedPlayback._run_with_fast_visual_viewer)
        assert "pace(" in source_fast, "Fast visual viewer loop should call pace()"

        # Check _run_with_passive_viewer
        source_passive = inspect.getsource(SyncedPlayback._run_with_passive_viewer)
        assert "pace(" in source_passive, "Passive viewer loop should call pace()"

    def test_run_methods_rate_limit_qt_events(self, simulation_recording):
        """Test that run methods rate-limit Qt event processing."""
        import inspect

        # Check _run_with_fast_visual_viewer
        source_fast = inspect.getsource(SyncedPlayback._run_with_fast_visual_viewer)
        assert "_qt_pacer.should_update" in source_fast, (
            "Fast visual viewer should rate-limit Qt events"
        )

        # Check _run_with_passive_viewer
        source_passive = inspect.getsource(SyncedPlayback._run_with_passive_viewer)
        assert "_qt_pacer.should_update" in source_passive, (
            "Passive viewer should rate-limit Qt events"
        )

    def test_run_methods_check_frame_change_before_metric_update(self, simulation_recording):
        """Test that metric updates are skipped when frame hasn't changed."""
        import inspect

        source_fast = inspect.getsource(SyncedPlayback._run_with_fast_visual_viewer)

        # Should check frame change before metric update
        assert "_last_metric_frame" in source_fast, (
            "Should track last metric frame for optimization"
        )
        assert "state.frame_index != self._last_metric_frame" in source_fast, (
            "Should only update metrics when frame changes"
        )
