#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
"""
Tests for State Recording Module
================================

Tests for state_extractor, state_recorder, and state_reader modules.
Verifies extraction of MuJoCo state components, streaming writes,
and reading with contact heatmap generation.

Test Classes:
    TestStateExtractor: State extraction from MuJoCo
    TestStateRecorder: Recording with streaming writes
    TestStateReader: Loading and analysis utilities
    TestToDenseContacts: Sparse-to-dense contact conversion
    TestIntegration: End-to-end with PoseEvaluator
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from exoforge_evaluation.core.state_extractor import (
    DEFAULT_COMPONENTS,
    FORMAT_VERSION,
    FULL_REPLAY_COMPONENTS,
    ForceType,
    _get_contact_dtype,
    extract_state,
    get_component_shapes,
)
from exoforge_evaluation.core.state_reader import StateReader
from exoforge_evaluation.core.state_recorder import (
    StateRecorder,
    to_dense_contacts,
)

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def recorded_states_file(simple_model, simple_data, temp_dir):
    """Create a recorded states file for testing reader."""
    record_path = temp_dir / "test_states.npz"

    with StateRecorder(
        record_path,
        metadata={"test": True},
        uniform_time=False,  # Store time array for testing
    ) as recorder:
        for i in range(50):
            # Step simulation
            simple_data.qpos[0] = 0.1 * np.sin(i * 0.1)
            mujoco.mj_forward(simple_model, simple_data)

            state = extract_state(
                simple_model,
                simple_data,
                ["time", "qpos", "qvel"],
            )
            recorder.append(state)

    return record_path


@pytest.fixture
def sample_contacts():
    """Create sample sparse contact data for testing (structured array format)."""
    dtype = _get_contact_dtype("float32")
    contacts = np.array(
        [
            (0, 10, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            (0, 20, [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]),
            (1, 15, [0.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]),
            (
                0,
                10,
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ),  # Same vertex, should accumulate
        ],
        dtype=dtype,
    )
    return contacts


# =============================================================================
# TestStateExtractor
# =============================================================================


class TestStateExtractor:
    """Test suite for state extraction functions."""

    def test_extract_default_components(self, simple_model, simple_data):
        """Test extraction with default components."""
        mujoco.mj_forward(simple_model, simple_data)  # Compute qacc
        state = extract_state(simple_model, simple_data)

        # Check all default components present
        assert "time" in state
        assert "qpos" in state
        assert "qvel" in state
        assert "qacc" in state
        assert "ctrl" in state
        assert "act" in state
        assert "site_xpos" in state
        assert "contacts_per_vertex" in state

    def test_extract_time(self, simple_model, simple_data):
        """Test time extraction."""
        simple_data.time = 1.5
        state = extract_state(simple_model, simple_data, ["time"])

        assert state["time"] == pytest.approx(1.5)
        assert np.isscalar(state["time"])

    def test_extract_qpos(self, simple_model, simple_data):
        """Test qpos extraction and copying."""
        test_values = np.arange(simple_model.nq, dtype=np.float64)
        simple_data.qpos[:] = test_values
        state = extract_state(simple_model, simple_data, ["qpos"])

        assert state["qpos"].shape == (simple_model.nq,)
        np.testing.assert_array_almost_equal(state["qpos"], test_values)

        # Verify it's a copy, not reference
        original_value = state["qpos"][0]
        simple_data.qpos[0] = original_value + 999.0
        assert state["qpos"][0] == original_value  # Should be unchanged

    def test_extract_qvel(self, simple_model, simple_data):
        """Test qvel extraction."""
        state = extract_state(simple_model, simple_data, ["qvel"])

        assert state["qvel"].shape == (simple_model.nv,)

    def test_extract_act_empty(self, simple_model, simple_data):
        """Test act extraction when no activations."""
        state = extract_state(simple_model, simple_data, ["act"])

        # Simple model has actuators but no activation dynamics
        if simple_model.na == 0:
            assert len(state["act"]) == 0
        else:
            assert state["act"].shape == (simple_model.na,)

    def test_extract_site_xpos(self, simple_model, simple_data):
        """Test site position extraction."""
        mujoco.mj_forward(simple_model, simple_data)
        state = extract_state(simple_model, simple_data, ["site_xpos"])

        if simple_model.nsite > 0:
            assert state["site_xpos"].shape == (simple_model.nsite, 3)
        else:
            assert state["site_xpos"].shape == (0, 3)

    def test_extract_flexvert_xpos_no_flex(self, simple_model, simple_data):
        """Test flexvert extraction when model has no flexcomp."""
        state = extract_state(simple_model, simple_data, ["flexvert_xpos"])

        # Simple model has no flexcomp
        assert state["flexvert_xpos"].shape == (0, 3)

    def test_extract_contacts_per_vertex_no_contacts(self, simple_model, simple_data):
        """Test contact extraction when no contacts."""
        state = extract_state(simple_model, simple_data, ["contacts_per_vertex"])

        # Should be empty structured array (no flexcomp contacts)
        assert isinstance(state["contacts_per_vertex"], np.ndarray)
        assert len(state["contacts_per_vertex"]) == 0

    def test_extract_custom_components(self, simple_model, simple_data):
        """Test extraction with custom component list."""
        state = extract_state(simple_model, simple_data, ["time", "qpos"])

        assert set(state.keys()) == {"time", "qpos"}

    def test_extract_unknown_component_raises(self, simple_model, simple_data):
        """Test that unknown component raises ValueError."""
        with pytest.raises(ValueError, match="Unknown state component"):
            extract_state(simple_model, simple_data, ["unknown_component"])

    def test_get_component_shapes(self, simple_model):
        """Test shape retrieval for components."""
        shapes = get_component_shapes(simple_model)

        assert shapes["time"] == ()
        assert shapes["qpos"] == (simple_model.nq,)
        assert shapes["qvel"] == (simple_model.nv,)
        assert shapes["qacc"] == (simple_model.nv,)
        assert shapes["ctrl"] == (simple_model.nu,)
        assert shapes["contacts_per_vertex"] == (-1,)  # Variable

    def test_get_component_shapes_custom(self, simple_model):
        """Test shape retrieval for specific components."""
        shapes = get_component_shapes(simple_model, ["qpos", "qvel"])

        assert set(shapes.keys()) == {"qpos", "qvel"}

    def test_extract_qacc(self, simple_model, simple_data):
        """Test qacc extraction."""
        # qacc requires forward dynamics to be computed
        mujoco.mj_forward(simple_model, simple_data)
        state = extract_state(simple_model, simple_data, ["qacc"])

        assert state["qacc"].shape == (simple_model.nv,)

    def test_extract_ctrl(self, simple_model, simple_data):
        """Test ctrl extraction."""
        if simple_model.nu > 0:
            test_ctrl = np.ones(simple_model.nu) * 0.5
            simple_data.ctrl[:] = test_ctrl
            state = extract_state(simple_model, simple_data, ["ctrl"])

            assert state["ctrl"].shape == (simple_model.nu,)
            np.testing.assert_array_almost_equal(state["ctrl"], test_ctrl)
        else:
            state = extract_state(simple_model, simple_data, ["ctrl"])
            assert len(state["ctrl"]) == 0

    def test_extract_actuator_force(self, simple_model, simple_data):
        """Test actuator_force extraction."""
        mujoco.mj_forward(simple_model, simple_data)
        state = extract_state(simple_model, simple_data, ["actuator_force"])

        if simple_model.nu > 0:
            assert state["actuator_force"].shape == (simple_model.nu,)
        else:
            assert len(state["actuator_force"]) == 0

    def test_extract_qfrc_actuator(self, simple_model, simple_data):
        """Test qfrc_actuator extraction."""
        mujoco.mj_forward(simple_model, simple_data)
        state = extract_state(simple_model, simple_data, ["qfrc_actuator"])

        assert state["qfrc_actuator"].shape == (simple_model.nv,)

    def test_extract_qfrc_bias(self, simple_model, simple_data):
        """Test qfrc_bias extraction (Coriolis + gravity)."""
        mujoco.mj_forward(simple_model, simple_data)
        state = extract_state(simple_model, simple_data, ["qfrc_bias"])

        assert state["qfrc_bias"].shape == (simple_model.nv,)

    def test_extract_xfrc_applied(self, simple_model, simple_data):
        """Test xfrc_applied extraction."""
        state = extract_state(simple_model, simple_data, ["xfrc_applied"])

        if simple_model.nbody > 0:
            assert state["xfrc_applied"].shape == (simple_model.nbody, 6)
        else:
            assert state["xfrc_applied"].shape == (0, 6)

    def test_extract_sensordata(self, simple_model, simple_data):
        """Test sensordata extraction."""
        mujoco.mj_forward(simple_model, simple_data)
        state = extract_state(simple_model, simple_data, ["sensordata"])

        if simple_model.nsensordata > 0:
            assert state["sensordata"].shape == (simple_model.nsensordata,)
        else:
            assert len(state["sensordata"]) == 0

    def test_full_replay_components_preset(self, simple_model, simple_data):
        """Test FULL_REPLAY_COMPONENTS preset extracts all components."""
        mujoco.mj_forward(simple_model, simple_data)
        state = extract_state(simple_model, simple_data, FULL_REPLAY_COMPONENTS)

        # Check all full replay components are present
        expected = set(FULL_REPLAY_COMPONENTS)
        assert set(state.keys()) == expected

    def test_full_replay_contains_default(self):
        """Test that FULL_REPLAY_COMPONENTS is a superset of DEFAULT_COMPONENTS."""
        assert set(DEFAULT_COMPONENTS).issubset(set(FULL_REPLAY_COMPONENTS))

    def test_get_component_shapes_full_replay(self, simple_model):
        """Test shape retrieval for FULL_REPLAY_COMPONENTS."""
        shapes = get_component_shapes(simple_model, FULL_REPLAY_COMPONENTS)

        # Check new components have shapes
        assert shapes["actuator_force"] == (simple_model.nu,)
        assert shapes["qfrc_actuator"] == (simple_model.nv,)
        assert shapes["qfrc_bias"] == (simple_model.nv,)
        assert shapes["xfrc_applied"] == (simple_model.nbody, 6)
        assert shapes["sensordata"] == (simple_model.nsensordata,)


# =============================================================================
# TestStateRecorder
# =============================================================================


class TestStateRecorder:
    """Test suite for StateRecorder class."""

    def test_append_and_finalize(self, simple_model, simple_data, temp_dir):
        """Test basic append and finalize workflow."""
        record_path = temp_dir / "test_states.npz"

        recorder = StateRecorder(record_path)
        for _ in range(10):
            state = extract_state(simple_model, simple_data, ["time", "qpos"])
            recorder.append(state)

        result_path = recorder.finalize()

        assert result_path == record_path
        assert record_path.exists()

    def test_context_manager(self, simple_model, simple_data, temp_dir):
        """Test context manager usage."""
        record_path = temp_dir / "test_states.npz"

        with StateRecorder(record_path) as recorder:
            for _ in range(5):
                state = extract_state(simple_model, simple_data, ["time", "qpos"])
                recorder.append(state)

        assert record_path.exists()

    def test_streaming_buffer_flush(self, simple_model, simple_data, temp_dir):
        """Test that buffer flushes correctly."""
        record_path = temp_dir / "test_states.npz"
        buffer_size = 5

        recorder = StateRecorder(record_path, buffer_size=buffer_size)

        # Add more frames than buffer size
        for _ in range(12):
            state = extract_state(simple_model, simple_data, ["qpos"])
            recorder.append(state)

        # Should have flushed at least twice
        assert recorder._chunk_idx >= 2
        assert recorder.num_frames == 12

        recorder.finalize()

    def test_large_trajectory(self, simple_model, simple_data, temp_dir):
        """Test recording many frames (simulating long trajectory)."""
        record_path = temp_dir / "test_states.npz"

        with StateRecorder(record_path, buffer_size=50, uniform_time=False) as recorder:
            for i in range(500):
                simple_data.time = i * 0.01
                state = extract_state(simple_model, simple_data, ["time", "qpos"])
                recorder.append(state)

        # Verify file exists and can be loaded
        data = np.load(record_path, allow_pickle=True)
        assert data["time"].shape[0] == 500

    def test_finalize_creates_npz(self, simple_model, simple_data, temp_dir):
        """Test that finalize creates valid NPZ file."""
        record_path = temp_dir / "test_states.npz"

        recorder = StateRecorder(
            record_path, metadata={"model": "test"}, uniform_time=False
        )
        for i in range(10):
            simple_data.time = float(i)
            state = extract_state(simple_model, simple_data, ["time", "qpos"])
            recorder.append(state)

        recorder.finalize()

        # Load and verify
        data = np.load(record_path, allow_pickle=True)
        assert "metadata" in data
        assert "time" in data
        assert "qpos" in data
        assert data["time"].shape[0] == 10

    def test_metadata_stored(self, simple_model, simple_data, temp_dir):
        """Test that metadata is correctly stored and retrievable."""
        record_path = temp_dir / "test_states.npz"
        metadata = {"model_path": "/path/to/model.xml", "version": 2}

        with StateRecorder(record_path, metadata=metadata) as recorder:
            state = extract_state(simple_model, simple_data, ["qpos"])
            recorder.append(state)

        # Load and check metadata
        import json

        data = np.load(record_path, allow_pickle=True)
        loaded_metadata = json.loads(str(data["metadata"]))
        assert loaded_metadata["model_path"] == "/path/to/model.xml"
        assert loaded_metadata["version"] == 2

    def test_append_after_finalize_raises(self, simple_model, simple_data, temp_dir):
        """Test that append after finalize raises error."""
        record_path = temp_dir / "test_states.npz"

        recorder = StateRecorder(record_path)
        state = extract_state(simple_model, simple_data, ["qpos"])
        recorder.append(state)
        recorder.finalize()

        with pytest.raises(RuntimeError, match="already finalized"):
            recorder.append(state)

    def test_finalize_no_frames_raises(self, temp_dir):
        """Test that finalize with no frames raises error."""
        record_path = temp_dir / "test_states.npz"

        recorder = StateRecorder(record_path)

        with pytest.raises(RuntimeError, match="No frames recorded"):
            recorder.finalize()

    def test_component_mismatch_raises(self, simple_model, simple_data, temp_dir):
        """Test that mismatched components raise error."""
        record_path = temp_dir / "test_states.npz"

        recorder = StateRecorder(record_path)
        recorder.append({"qpos": simple_data.qpos.copy()})

        with pytest.raises(ValueError, match="don't match"):
            recorder.append({"qvel": simple_data.qvel.copy()})

    def test_temp_cleanup_on_finalize(self, simple_model, simple_data, temp_dir):
        """Test that temp directory is cleaned up after finalize."""
        record_path = temp_dir / "test_states.npz"

        recorder = StateRecorder(record_path, buffer_size=5)
        temp_path = recorder._temp_dir

        for _ in range(10):
            state = extract_state(simple_model, simple_data, ["qpos"])
            recorder.append(state)

        assert temp_path.exists()  # Should exist before finalize

        recorder.finalize()

        assert not temp_path.exists()  # Should be cleaned up


# =============================================================================
# TestStateReader
# =============================================================================


class TestStateReader:
    """Test suite for StateReader class."""

    def test_load_recorded_states(self, recorded_states_file):
        """Test loading recorded states file."""
        reader = StateReader.load(recorded_states_file)

        assert reader.num_frames == 50
        assert "qpos" in reader.components
        reader.close()

    def test_context_manager(self, recorded_states_file):
        """Test context manager usage."""
        with StateReader.load(recorded_states_file) as reader:
            assert reader.num_frames == 50

    def test_get_frame(self, recorded_states_file):
        """Test getting individual frames."""
        with StateReader.load(recorded_states_file) as reader:
            state = reader.get_frame(0)

            assert "time" in state
            assert "qpos" in state
            assert "qvel" in state

    def test_get_frame_out_of_range(self, recorded_states_file):
        """Test that out-of-range frame raises IndexError."""
        with StateReader.load(recorded_states_file) as reader:
            with pytest.raises(IndexError):
                reader.get_frame(100)

            with pytest.raises(IndexError):
                reader.get_frame(-1)

    def test_iter_frames(self, recorded_states_file):
        """Test frame iteration."""
        with StateReader.load(recorded_states_file) as reader:
            frames = list(reader.iter_frames())

            assert len(frames) == 50
            assert all("qpos" in f for f in frames)

    def test_iter_frames_range(self, recorded_states_file):
        """Test frame iteration with range."""
        with StateReader.load(recorded_states_file) as reader:
            frames = list(reader.iter_frames(start=10, end=20))

            assert len(frames) == 10

    def test_iter_frames_step(self, recorded_states_file):
        """Test frame iteration with step."""
        with StateReader.load(recorded_states_file) as reader:
            frames = list(reader.iter_frames(step=5))

            assert len(frames) == 10  # 50 / 5

    def test_get_component(self, recorded_states_file):
        """Test getting full component array."""
        with StateReader.load(recorded_states_file) as reader:
            qpos = reader.get_component("qpos")

            assert qpos.shape[0] == 50

    def test_get_component_not_found(self, recorded_states_file):
        """Test that missing component raises KeyError."""
        with StateReader.load(recorded_states_file) as reader:
            with pytest.raises(KeyError):
                reader.get_component("nonexistent")

    def test_get_time_array(self, recorded_states_file):
        """Test getting time array."""
        with StateReader.load(recorded_states_file) as reader:
            times = reader.get_time_array()

            assert len(times) == 50

    def test_metadata_access(self, recorded_states_file):
        """Test metadata access."""
        with StateReader.load(recorded_states_file) as reader:
            assert reader.metadata["test"] is True

    def test_len(self, recorded_states_file):
        """Test __len__ returns frame count."""
        with StateReader.load(recorded_states_file) as reader:
            assert len(reader) == 50

    def test_repr(self, recorded_states_file):
        """Test __repr__ returns meaningful string."""
        with StateReader.load(recorded_states_file) as reader:
            repr_str = repr(reader)

            assert "StateReader" in repr_str
            assert "num_frames=50" in repr_str

    def test_load_nonexistent_file(self, temp_dir):
        """Test that loading nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            StateReader.load(temp_dir / "nonexistent.npz")


# =============================================================================
# TestToDenseContacts
# =============================================================================


class TestToDenseContacts:
    """Test suite for to_dense_contacts utility."""

    def test_sparse_to_dense_conversion(self, sample_contacts):
        """Test basic sparse to dense conversion."""
        dense = to_dense_contacts(
            sample_contacts, n_verts=100, force_type=ForceType.NORMAL
        )

        assert dense.shape == (100, 3)
        # Vertex 10 has two contacts, should accumulate
        np.testing.assert_array_almost_equal(dense[10], [1.5, 0.0, 0.0])
        # Vertex 20 has one contact
        np.testing.assert_array_almost_equal(dense[20], [0.0, 2.0, 0.0])

    def test_filter_by_flex_id(self, sample_contacts):
        """Test filtering contacts by flex_id."""
        dense = to_dense_contacts(
            sample_contacts, n_verts=100, flex_id=0, force_type=ForceType.NORMAL
        )

        # Only flex_id=0 contacts should be included
        assert dense.shape == (100, 3)
        # Vertex 15 (flex_id=1) should be zero
        np.testing.assert_array_equal(dense[15], [0.0, 0.0, 0.0])
        # Vertex 10 (flex_id=0) should have data
        assert dense[10, 0] != 0

    def test_empty_contacts(self):
        """Test with empty contact array."""
        dtype = _get_contact_dtype("float32")
        empty_contacts = np.array([], dtype=dtype)
        dense = to_dense_contacts(empty_contacts, n_verts=50)

        assert dense.shape == (50, 3)
        np.testing.assert_array_equal(dense, np.zeros((50, 3), dtype=np.float32))

    def test_out_of_range_vertex_ignored(self):
        """Test that out-of-range vertex indices are ignored."""
        dtype = _get_contact_dtype("float32")
        contacts = np.array(
            [
                (0, 5, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
                (
                    0,
                    100,
                    [0.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ),  # Out of range
            ],
            dtype=dtype,
        )
        dense = to_dense_contacts(contacts, n_verts=50, force_type=ForceType.NORMAL)

        # Should only have vertex 5
        np.testing.assert_array_almost_equal(dense[5], [1.0, 0.0, 0.0])
        assert np.sum(np.abs(dense)) == pytest.approx(1.0)

    def test_force_type_normal(self, sample_contacts):
        """Test force_type=NORMAL returns normal forces."""
        dense = to_dense_contacts(
            sample_contacts, n_verts=100, force_type=ForceType.NORMAL
        )
        # Vertex 10 has normal_force [1.0, 0.0, 0.0] + [0.5, 0.0, 0.0]
        np.testing.assert_array_almost_equal(dense[10], [1.5, 0.0, 0.0])

    def test_force_type_tangent(self):
        """Test force_type=TANGENT returns tangent forces."""
        dtype = _get_contact_dtype("float32")
        contacts = np.array(
            [
                (
                    0,
                    5,
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.5, 0.0],
                ),  # Has tangent
            ],
            dtype=dtype,
        )
        dense = to_dense_contacts(contacts, n_verts=50, force_type=ForceType.TANGENT)
        np.testing.assert_array_almost_equal(dense[5], [0.0, 0.5, 0.0])

    def test_force_type_total(self):
        """Test force_type=TOTAL returns sum of normal and tangent."""
        dtype = _get_contact_dtype("float32")
        contacts = np.array(
            [
                (0, 5, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.0]),
            ],
            dtype=dtype,
        )
        dense = to_dense_contacts(contacts, n_verts=50, force_type=ForceType.TOTAL)
        np.testing.assert_array_almost_equal(dense[5], [1.0, 0.5, 0.0])

    def test_force_type_magnitude(self):
        """Test force_type=MAGNITUDE returns scalar magnitudes."""
        dtype = _get_contact_dtype("float32")
        contacts = np.array(
            [
                (
                    0,
                    5,
                    [0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [0.0, 4.0, 0.0],
                ),  # |[3, 4, 0]| = 5
            ],
            dtype=dtype,
        )
        dense = to_dense_contacts(contacts, n_verts=50, force_type=ForceType.MAGNITUDE)
        assert dense.shape == (50,)
        assert dense[5] == pytest.approx(5.0)


# =============================================================================
# TestContactHeatmap
# =============================================================================


def _create_contact_test_file(
    record_path,
    contacts_per_frame: list[list[tuple]],
):
    """Helper to create test files with new contact format.

    Args:
        record_path: Path to write NPZ file.
        contacts_per_frame: List of frames, each containing list of
            (flex_id, vert_idx, normal_force, tangent_force) tuples.
    """
    dtype = _get_contact_dtype("float32")

    # Convert contacts to structured arrays
    all_contacts = []
    contact_counts = []
    for frame_contacts in contacts_per_frame:
        frame_arr = (
            np.array(
                [
                    (
                        c[0],
                        c[1],
                        [0.0, 0.0, 0.0],
                        c[2],
                        c[3] if len(c) > 3 else [0.0, 0.0, 0.0],
                    )
                    for c in frame_contacts
                ],
                dtype=dtype,
            )
            if frame_contacts
            else np.array([], dtype=dtype)
        )
        all_contacts.append(frame_arr)
        contact_counts.append(len(frame_arr))

    # Concatenate all contacts
    if all_contacts and any(len(arr) > 0 for arr in all_contacts):
        contacts = np.concatenate([arr for arr in all_contacts if len(arr) > 0])
    else:
        contacts = np.array([], dtype=dtype)

    # Compute offsets
    offsets = np.zeros(len(contacts_per_frame) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(contact_counts)

    npz_data = {
        "format_version": np.array(FORMAT_VERSION, dtype=np.int32),
        "metadata": np.array("{}"),
        "time": np.arange(len(contacts_per_frame), dtype=float) * 0.1,
        "contacts": contacts,
        "contact_offsets": offsets,
    }
    np.savez_compressed(record_path, **npz_data)


class TestContactHeatmap:
    """Test suite for contact heatmap generation."""

    def test_get_contact_heatmap_sum(self, temp_dir):
        """Test heatmap with sum aggregation."""
        record_path = temp_dir / "contacts.npz"

        # Create file with contacts (flex_id, vert_idx, normal_force, tangent_force)
        _create_contact_test_file(
            record_path,
            [
                [(0, 5, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
                [(0, 5, [2.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
            ],
        )

        with StateReader.load(record_path) as reader:
            heatmap = reader.get_contact_heatmap(
                n_verts=100, aggregation="sum", force_type=ForceType.NORMAL
            )

            # Should sum forces
            np.testing.assert_array_almost_equal(heatmap[5], [3.0, 0.0, 0.0])

    def test_get_contact_heatmap_max(self, temp_dir):
        """Test heatmap with max aggregation."""
        record_path = temp_dir / "contacts.npz"

        _create_contact_test_file(
            record_path,
            [
                [(0, 5, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
                [(0, 5, [3.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
            ],
        )

        with StateReader.load(record_path) as reader:
            heatmap = reader.get_contact_heatmap(n_verts=100, aggregation="max")

            # Should return max magnitude
            assert heatmap.shape == (100,)
            assert heatmap[5] == pytest.approx(3.0)

    def test_get_contact_heatmap_mean(self, temp_dir):
        """Test heatmap with mean aggregation."""
        record_path = temp_dir / "contacts.npz"

        _create_contact_test_file(
            record_path,
            [
                [(0, 5, [2.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
                [(0, 5, [4.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
            ],
        )

        with StateReader.load(record_path) as reader:
            heatmap = reader.get_contact_heatmap(
                n_verts=100, aggregation="mean", force_type=ForceType.NORMAL
            )

            np.testing.assert_array_almost_equal(heatmap[5], [3.0, 0.0, 0.0])

    def test_get_contact_heatmap_frame_range(self, temp_dir):
        """Test heatmap with frame range."""
        record_path = temp_dir / "contacts.npz"

        _create_contact_test_file(
            record_path,
            [
                [(0, 5, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
                [(0, 5, [2.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
                [(0, 5, [3.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
                [(0, 5, [4.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
            ],
        )

        with StateReader.load(record_path) as reader:
            # Only frames 1-3 (indices 1, 2)
            heatmap = reader.get_contact_heatmap(
                n_verts=100,
                frame_range=(1, 3),
                aggregation="sum",
                force_type=ForceType.NORMAL,
            )

            # Should sum frames 1 and 2: 2.0 + 3.0 = 5.0
            np.testing.assert_array_almost_equal(heatmap[5], [5.0, 0.0, 0.0])


# =============================================================================
# TestIntegration
# =============================================================================

# Path to jaw model (same as in conftest.py)
try:
    from exoforge_evaluation.test.conftest import JAW_MODEL_PATH as _JAW_MODEL_PATH
except Exception:  # pragma: no cover
    from pathlib import Path as _Path

    _JAW_MODEL_PATH = (
        _Path(__file__).resolve().parents[3]
        / "assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml"
    )

# Site name for IK (with underscore prefix as in model)
_INCISAL_POINT_SITE = "_incisal_point"

# TMJ joint names (with underscore prefix as in model)
_TMJ_JOINT_NAMES = [
    "_tmj_slide_xz",
    "_tmj_slide_y",
    "_tmj_hinge_x",
    "_tmj_hinge_y",
    "_tmj_hinge_z",
]


class TestIntegration:
    """Integration tests for state recording with PoseEvaluator.

    These tests require the full jaw model and are slow due to flexcomp simulation.
    Run with: pytest -m slow
    """

    @pytest.fixture
    def short_trajectory_with_ik(self, jaw_model):
        """Create a short trajectory with pre-computed IK solutions.

        Pre-computing IK avoids redundant iterative solving during tests.
        Returns trajectory data plus pre-solved qpos.
        """
        from exoforge_control.inverse.inverse_kinematics import (
            IKTarget,
            MuJoCoIKSolver,
        )
        from exoforge_evaluation.core.trajectory_loader import TrajectoryData

        n_frames = 5  # Very short for speed
        t = np.linspace(0, 0.5, n_frames)

        translations = np.zeros((n_frames, 3))
        translations[:, 2] = -0.005 * t  # Small jaw opening

        rotations = np.tile(np.eye(3), (n_frames, 1, 1))

        trajectory = TrajectoryData(
            translations=translations,
            rotations=rotations,
            sample_rate=100.0,
            num_frames=n_frames,
            name="short_test_trajectory",
        )

        # Pre-compute IK using jaw_model fixture (already loaded, module-scoped)
        data = mujoco.MjData(jaw_model)
        ik_solver = MuJoCoIKSolver(
            jaw_model,
            data,
            joint_names=_TMJ_JOINT_NAMES,
        )
        traj_target = IKTarget.from_site_name(
            jaw_model, _INCISAL_POINT_SITE, translations
        )
        result = ik_solver.solve(traj_target)
        qpos_traj = result.joint_positions

        return trajectory, qpos_traj, ik_solver.qpos_indices

    @pytest.mark.slow
    def test_state_recording_with_jaw_model(
        self, jaw_model, short_trajectory_with_ik, temp_dir
    ):
        """Test state recording directly with jaw model (bypasses PoseEvaluator)."""
        trajectory, qpos_traj, qpos_indices = short_trajectory_with_ik

        data = mujoco.MjData(jaw_model)
        record_path = temp_dir / "direct_states.npz"

        with StateRecorder(record_path, metadata={"test": "direct"}) as recorder:
            for i in range(trajectory.num_frames):
                # Apply pre-computed IK solution
                data.qpos[qpos_indices] = qpos_traj[i]

                # Step simulation to settle contacts
                mujoco.mj_forward(jaw_model, data)
                for _ in range(10):
                    mujoco.mj_step(jaw_model, data)

                # Extract and record state
                state = extract_state(
                    jaw_model, data, ["time", "qpos", "flexvert_xpos"]
                )
                recorder.append(state)

        # Verify recording
        assert record_path.exists()
        with StateReader.load(record_path) as reader:
            assert reader.num_frames == trajectory.num_frames
            assert "qpos" in reader.components
            assert "flexvert_xpos" in reader.components

    @pytest.mark.slow
    def test_pose_evaluator_records_states(
        self, jaw_model, short_trajectory_with_ik, temp_dir
    ):
        """Test that PoseEvaluator correctly records states when enabled."""
        from exoforge_evaluation.core.pose_evaluator import (
            EvaluationConfig,
            PoseEvaluator,
        )

        trajectory, _, _ = short_trajectory_with_ik

        if not _JAW_MODEL_PATH.exists():
            pytest.skip("Jaw model not available")

        config = EvaluationConfig(
            model_path=_JAW_MODEL_PATH,
            output_dir=temp_dir,
            reference_site=_INCISAL_POINT_SITE,
            joint_names=_TMJ_JOINT_NAMES,
            metrics_enabled=[],  # No metrics for speed
            visualization_enabled=False,
            record_states=True,
            state_components=["time", "qpos"],
            state_buffer_size=10,
        )

        evaluator = PoseEvaluator(config)
        evaluator.evaluate_trajectory(trajectory)

        # Check that state file was created
        state_file = temp_dir / f"states_{trajectory.name}.npz"
        assert state_file.exists()

        # Verify contents
        with StateReader.load(state_file) as reader:
            assert reader.num_frames == trajectory.num_frames
            assert "qpos" in reader.components

    @pytest.mark.slow
    def test_state_recording_disabled_by_default(
        self, jaw_model, short_trajectory_with_ik, temp_dir
    ):
        """Test that state recording is disabled by default."""
        from exoforge_evaluation.core.pose_evaluator import (
            EvaluationConfig,
            PoseEvaluator,
        )

        trajectory, _, _ = short_trajectory_with_ik

        if not _JAW_MODEL_PATH.exists():
            pytest.skip("Jaw model not available")

        config = EvaluationConfig(
            model_path=_JAW_MODEL_PATH,
            output_dir=temp_dir,
            reference_site=_INCISAL_POINT_SITE,
            joint_names=_TMJ_JOINT_NAMES,
            metrics_enabled=[],  # No metrics for speed
            visualization_enabled=False,
            # record_states defaults to False
        )

        evaluator = PoseEvaluator(config)
        evaluator.evaluate_trajectory(trajectory)

        # Check that no state file was created
        state_files = list(temp_dir.glob("states_*.npz"))
        assert len(state_files) == 0

    @pytest.mark.slow
    def test_custom_state_record_path(
        self, jaw_model, short_trajectory_with_ik, temp_dir
    ):
        """Test custom state record path."""
        from exoforge_evaluation.core.pose_evaluator import (
            EvaluationConfig,
            PoseEvaluator,
        )

        trajectory, _, _ = short_trajectory_with_ik

        if not _JAW_MODEL_PATH.exists():
            pytest.skip("Jaw model not available")

        custom_path = temp_dir / "custom_states.npz"

        config = EvaluationConfig(
            model_path=_JAW_MODEL_PATH,
            output_dir=temp_dir,
            reference_site=_INCISAL_POINT_SITE,
            joint_names=_TMJ_JOINT_NAMES,
            metrics_enabled=[],  # No metrics for speed
            visualization_enabled=False,
            record_states=True,
            state_record_path=custom_path,
            state_components=["time", "qpos"],
        )

        evaluator = PoseEvaluator(config)
        evaluator.evaluate_trajectory(trajectory)

        assert custom_path.exists()
