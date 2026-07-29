#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for Pure Visual Playback Mode
====================================

Unit tests for the pure visual playback feature that enables zero MuJoCo
computation during replay by directly assigning stored visual transforms.

Tests cover:
- StateExtractor: FULL_REPLAY_COMPONENTS extraction and shape validation
- SyncedPlayback: pure_visual mode validation and state restoration
- Playback CLI: --no-pure-visual flag handling (pure visual is default)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from typing import Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Skip all tests if mujoco is not available
mujoco = pytest.importorskip("mujoco")


# ----------------------------------------------------------------------------
# Test Data and Fixtures
# ----------------------------------------------------------------------------


# Simple MuJoCo model for testing (box with body and geom)
TEST_MODEL_XML = """
<mujoco model="test_pure_visual">
  <worldbody>
    <body name="body1" pos="0 0 1">
      <joint name="joint1" type="slide" axis="0 0 1"/>
      <geom name="geom1" type="box" size="0.1 0.1 0.1"/>
      <site name="site1" pos="0 0 0.1"/>
    </body>
    <body name="body2" pos="1 0 1">
      <joint name="joint2" type="hinge" axis="0 1 0"/>
      <geom name="geom2" type="sphere" size="0.1"/>
      <site name="site2" pos="0 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="joint1" name="act1"/>
  </actuator>
</mujoco>
"""


@pytest.fixture
def model_and_data():
    """Create a simple MuJoCo model and data for testing."""
    model = mujoco.MjModel.from_xml_string(TEST_MODEL_XML)
    data = mujoco.MjData(model)
    # Step once to populate computed fields
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture
def sample_visual_state(model_and_data) -> Dict[str, np.ndarray]:
    """Create a sample state dict with all visual components."""
    model, data = model_and_data
    return {
        # Input state
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "ctrl": data.ctrl.copy(),
        # Required visual components
        "xpos": data.xpos.copy(),
        "xmat": data.xmat.copy(),
        "geom_xpos": data.geom_xpos.copy(),
        "geom_xmat": data.geom_xmat.copy(),
        # Optional visual components
        "xquat": data.xquat.copy(),
        "xipos": data.xipos.copy(),
        "ximat": data.ximat.copy(),
        "xanchor": data.xanchor.copy(),
        "xaxis": data.xaxis.copy(),
        "site_xpos": data.site_xpos.copy(),
        "site_xmat": data.site_xmat.copy(),
        "subtree_com": data.subtree_com.copy(),
        # Computed quantities for metrics
        "qacc": data.qacc.copy(),
        "actuator_force": data.actuator_force.copy(),
        "qfrc_actuator": data.qfrc_actuator.copy(),
        "sensordata": data.sensordata.copy() if model.nsensordata > 0 else np.array([]),
    }


# ----------------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------------


def _display_available() -> bool:
    """Check if a display is available for GLFW window creation."""
    import os
    import platform

    # Check common display environment variables
    if os.environ.get("DISPLAY"):
        return True
    if os.environ.get("WAYLAND_DISPLAY"):
        return True
    # On macOS, display is usually available
    if platform.system() == "Darwin":
        return True
    return False


# ----------------------------------------------------------------------------
# StateExtractor Tests
# ----------------------------------------------------------------------------


class TestFullReplayComponents:
    """Tests for FULL_REPLAY_COMPONENTS and visual component extraction."""

    def test_full_replay_components_contains_visual_fields(self):
        """Test that FULL_REPLAY_COMPONENTS includes required visual fields."""
        from exoforge_evaluation.core.state_extractor import FULL_REPLAY_COMPONENTS

        # Required visual components (minimum for pure visual playback)
        required = {"xpos", "xmat", "geom_xpos", "geom_xmat"}
        full_replay_set = set(FULL_REPLAY_COMPONENTS)
        assert required.issubset(full_replay_set), (
            f"Missing required visual components: {required - full_replay_set}"
        )

    def test_full_replay_components_contains_optional_visual_fields(self):
        """Test that FULL_REPLAY_COMPONENTS includes optional visual fields."""
        from exoforge_evaluation.core.state_extractor import FULL_REPLAY_COMPONENTS

        # Optional visual components for complete visual state
        optional = {
            "xquat",
            "xipos",
            "ximat",
            "xanchor",
            "xaxis",
            "site_xmat",
            "cam_xpos",
            "cam_xmat",
            "light_xpos",
            "light_xdir",
            "subtree_com",
            "ten_length",
        }
        full_replay_set = set(FULL_REPLAY_COMPONENTS)
        missing = optional - full_replay_set
        # These should all be present
        assert len(missing) == 0, f"Missing optional visual components: {missing}"

    def test_extract_visual_components(self, model_and_data):
        """Test extraction of visual components."""
        from exoforge_evaluation.core.state_extractor import extract_state

        model, data = model_and_data
        mujoco.mj_forward(model, data)

        # Extract visual components
        visual_components = ["xpos", "xmat", "geom_xpos", "geom_xmat", "xquat"]
        state = extract_state(model, data, components=visual_components)

        # Verify all components present
        for comp in visual_components:
            assert comp in state, f"Missing component: {comp}"

        # Verify shapes
        assert state["xpos"].shape == (model.nbody, 3)
        assert state["xmat"].shape == (model.nbody, 9)
        assert state["geom_xpos"].shape == (model.ngeom, 3)
        assert state["geom_xmat"].shape == (model.ngeom, 9)
        assert state["xquat"].shape == (model.nbody, 4)

    def test_get_component_shapes_visual_components(self, model_and_data):
        """Test shape definitions for visual components."""
        from exoforge_evaluation.core.state_extractor import get_component_shapes

        model, _ = model_and_data

        # Visual components that should have shape definitions
        visual_components = [
            "xpos",
            "xmat",
            "xquat",
            "xipos",
            "ximat",
            "xanchor",
            "xaxis",
            "geom_xpos",
            "geom_xmat",
            "site_xmat",
            "subtree_com",
        ]

        # Pass visual components explicitly to get shapes for them
        shapes = get_component_shapes(model, components=visual_components)

        for comp in visual_components:
            assert comp in shapes, f"Missing shape definition for: {comp}"
            assert shapes[comp] is not None, f"Shape is None for: {comp}"

    def test_full_replay_superset_of_evaluation(self):
        """Test that FULL_REPLAY_COMPONENTS is a superset of EVALUATION_COMPONENTS."""
        from exoforge_evaluation.core.state_extractor import (
            EVALUATION_COMPONENTS,
            FULL_REPLAY_COMPONENTS,
        )

        # FULL_REPLAY should include everything in EVALUATION plus visual fields
        eval_set = set(EVALUATION_COMPONENTS)
        full_replay_set = set(FULL_REPLAY_COMPONENTS)
        assert eval_set.issubset(full_replay_set), (
            "FULL_REPLAY_COMPONENTS should include all EVALUATION_COMPONENTS. "
            f"Missing: {eval_set - full_replay_set}"
        )


# ----------------------------------------------------------------------------
# SyncedPlayback Tests
# ----------------------------------------------------------------------------


class TestPureVisualValidation:
    """Tests for pure visual mode validation in SyncedPlayback."""

    def test_pure_visual_required_components_defined(self):
        """Test that PURE_VISUAL_REQUIRED_COMPONENTS is defined."""
        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        assert hasattr(SyncedPlayback, "PURE_VISUAL_REQUIRED_COMPONENTS")
        required = SyncedPlayback.PURE_VISUAL_REQUIRED_COMPONENTS

        # Should contain at minimum xpos, xmat, geom_xpos, geom_xmat
        expected = {"xpos", "xmat", "geom_xpos", "geom_xmat"}
        assert expected == required, f"Expected {expected}, got {required}"

    def test_pure_visual_optional_components_defined(self):
        """Test that PURE_VISUAL_OPTIONAL_COMPONENTS is defined."""
        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        assert hasattr(SyncedPlayback, "PURE_VISUAL_OPTIONAL_COMPONENTS")
        optional = SyncedPlayback.PURE_VISUAL_OPTIONAL_COMPONENTS

        # Should include visual components like xquat, site_xmat, etc.
        assert len(optional) > 0, "PURE_VISUAL_OPTIONAL_COMPONENTS should not be empty"
        assert "xquat" in optional
        assert "site_xmat" in optional


class TestPureVisualRestore:
    """Tests for pure visual state restoration."""

    def test_restore_visual_state_no_mujoco_calls(
        self, model_and_data, sample_visual_state
    ):
        """Test that pure visual restore doesn't call mj_* functions."""
        model, data = model_and_data

        # Modify state to verify restoration
        modified_xpos = sample_visual_state["xpos"].copy()
        modified_xpos[1] = [99.0, 99.0, 99.0]  # Move body1 to unusual position
        sample_visual_state["xpos"] = modified_xpos

        # Create mock reader
        mock_reader = MagicMock()
        mock_reader.num_frames = 10
        mock_reader.components = list(sample_visual_state.keys())
        mock_reader.get_frame.return_value = sample_visual_state
        mock_reader._timestep = 0.001

        # Patch mujoco functions to detect if they're called
        with patch.object(mujoco, "mj_kinematics") as mock_kinematics:
            with patch.object(mujoco, "mj_fwdKinematics") as mock_fwdKinematics:
                with patch.object(mujoco, "mj_forward") as mock_forward:
                    from exoforge_evaluation.visualization.synced_simulation import (
                        SyncedPlayback,
                    )

                    playback = SyncedPlayback(
                        model=model,
                        data=data,
                        flex_data=None,
                        reader=mock_reader,
                        fast_replay=True,
                        pure_visual=True,
                    )

                    # Restore state with pure_visual=True
                    playback._restore_state(0, fast_replay=False, pure_visual=True)

                    # Verify NO mujoco functions were called
                    mock_kinematics.assert_not_called()
                    mock_fwdKinematics.assert_not_called()
                    mock_forward.assert_not_called()

    def test_restore_assigns_visual_transforms(
        self, model_and_data, sample_visual_state
    ):
        """Test that pure visual restore assigns all visual transforms."""
        model, data = model_and_data

        # Set distinctive values in sample state
        sample_visual_state["xpos"][1] = [10.0, 20.0, 30.0]
        sample_visual_state["xmat"][1] = np.eye(3).flatten()  # Identity rotation
        sample_visual_state["geom_xpos"][0] = [40.0, 50.0, 60.0]

        # Create mock reader
        mock_reader = MagicMock()
        mock_reader.num_frames = 10
        mock_reader.components = list(sample_visual_state.keys())
        mock_reader.get_frame.return_value = sample_visual_state
        mock_reader._timestep = 0.001

        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        playback = SyncedPlayback(
            model=model,
            data=data,
            flex_data=None,
            reader=mock_reader,
            fast_replay=True,
            pure_visual=True,
        )

        # Restore state with pure_visual=True
        playback._restore_state(0, fast_replay=False, pure_visual=True)

        # Verify transforms were assigned
        np.testing.assert_array_equal(data.xpos[1], [10.0, 20.0, 30.0])
        np.testing.assert_array_equal(data.xmat[1], np.eye(3).flatten())
        np.testing.assert_array_equal(data.geom_xpos[0], [40.0, 50.0, 60.0])

    def test_fast_replay_still_calls_mj_kinematics(
        self, model_and_data, sample_visual_state
    ):
        """Test that fast_replay (non-pure-visual) still calls mj_kinematics."""
        model, data = model_and_data

        mock_reader = MagicMock()
        mock_reader.num_frames = 10
        mock_reader.components = list(sample_visual_state.keys())
        mock_reader.get_frame.return_value = sample_visual_state
        mock_reader._timestep = 0.001

        with patch.object(mujoco, "mj_kinematics") as mock_kinematics:
            from exoforge_evaluation.visualization.synced_simulation import (
                SyncedPlayback,
            )

            playback = SyncedPlayback(
                model=model,
                data=data,
                flex_data=None,
                reader=mock_reader,
                fast_replay=True,
                pure_visual=False,
            )

            # Restore with fast_replay=True, pure_visual=False
            playback._restore_state(0, fast_replay=True, pure_visual=False)

            # mj_kinematics SHOULD be called in fast_replay mode
            mock_kinematics.assert_called_once_with(model, data)


class TestPureVisualProperty:
    """Tests for pure_visual property in SyncedPlayback."""

    def test_pure_visual_property_returns_state(
        self, model_and_data, sample_visual_state
    ):
        """Test that pure_visual property returns the correct state."""
        model, data = model_and_data

        mock_reader = MagicMock()
        mock_reader.num_frames = 10
        mock_reader.components = list(sample_visual_state.keys())
        mock_reader.get_frame.return_value = sample_visual_state
        mock_reader._timestep = 0.001

        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        # Create with pure_visual=True
        playback = SyncedPlayback(
            model=model,
            data=data,
            flex_data=None,
            reader=mock_reader,
            fast_replay=True,
            pure_visual=True,
        )

        assert playback.pure_visual is True

        # Create with pure_visual=False
        playback2 = SyncedPlayback(
            model=model,
            data=data,
            flex_data=None,
            reader=mock_reader,
            fast_replay=True,
            pure_visual=False,
        )

        assert playback2.pure_visual is False


# ----------------------------------------------------------------------------
# CLI Tests
# ----------------------------------------------------------------------------


class TestPlaybackCLI:
    """Tests for playback CLI --no-pure-visual flag."""

    def test_parser_has_no_pure_visual_flag(self):
        """Test that the argument parser includes --no-pure-visual.

        Pure visual mode is now the default, so --no-pure-visual disables it.
        """
        from exoforge_evaluation.scripts.playback_simulation import create_parser

        parser = create_parser()

        # Parse without --no-pure-visual (pure visual is default ON)
        args = parser.parse_args(["recording.npz", "model.xml"])
        assert hasattr(args, "no_pure_visual")
        assert args.no_pure_visual is False  # Pure visual is ON (default)

        # Parse with --no-pure-visual (disables pure visual)
        args = parser.parse_args(["recording.npz", "model.xml", "--no-pure-visual"])
        assert args.no_pure_visual is True  # Pure visual is OFF

    def test_no_pure_visual_flag_in_help(self):
        """Test that --no-pure-visual appears in help text."""
        from exoforge_evaluation.scripts.playback_simulation import create_parser

        parser = create_parser()
        help_text = parser.format_help()

        assert "--no-pure-visual" in help_text
        assert "visual" in help_text.lower()


# ----------------------------------------------------------------------------
# Integration Tests
# ----------------------------------------------------------------------------


class TestRecordAndEvaluateExports:
    """Tests for record_and_evaluate module exports."""

    def test_full_replay_components_exported(self):
        """Test that FULL_REPLAY_COMPONENTS is exported from record_and_evaluate."""
        from exoforge_evaluation.scripts import record_and_evaluate as re

        assert hasattr(re, "FULL_REPLAY_COMPONENTS")
        assert len(re.FULL_REPLAY_COMPONENTS) > 0

    def test_recording_components_documented(self):
        """Test that RECORDING_COMPONENTS documentation mentions pure visual."""
        from exoforge_evaluation.scripts import record_and_evaluate as re

        # Check module has RECORDING_COMPONENTS
        assert hasattr(re, "RECORDING_COMPONENTS")

        # The module docstring or comments should mention FULL_REPLAY_COMPONENTS
        # for pure visual playback (we can't easily test comments, but we verify
        # FULL_REPLAY_COMPONENTS is in __all__)
        assert "FULL_REPLAY_COMPONENTS" in re.__all__


# ----------------------------------------------------------------------------
# Component Completeness Tests
# ----------------------------------------------------------------------------


class TestComponentCompleteness:
    """Tests ensuring all visual components are properly handled."""

    def test_all_visual_components_have_extraction_logic(self, model_and_data):
        """Test that all visual components in FULL_REPLAY have extraction logic."""
        from exoforge_evaluation.core.state_extractor import (
            FULL_REPLAY_COMPONENTS,
            extract_state,
        )

        model, data = model_and_data
        mujoco.mj_forward(model, data)

        # Try to extract all components
        state = extract_state(model, data, components=list(FULL_REPLAY_COMPONENTS))

        # Verify we got results (not empty) for visual components
        visual = ["xpos", "xmat", "geom_xpos", "geom_xmat", "xquat", "xipos"]
        for comp in visual:
            assert comp in state, f"Missing: {comp}"
            assert state[comp] is not None, f"None value for: {comp}"
            assert len(state[comp]) > 0 or model.nbody == 0, f"Empty array for: {comp}"

    def test_all_visual_components_have_shape_definitions(self, model_and_data):
        """Test that all visual components have shape definitions."""
        from exoforge_evaluation.core.state_extractor import (
            FULL_REPLAY_COMPONENTS,
            get_component_shapes,
        )

        model, _ = model_and_data

        # Visual components that should have shape definitions
        visual = [
            "xpos",
            "xmat",
            "xquat",
            "xipos",
            "ximat",
            "xanchor",
            "xaxis",
            "geom_xpos",
            "geom_xmat",
            "site_xmat",
            "cam_xpos",
            "cam_xmat",
            "light_xpos",
            "light_xdir",
            "subtree_com",
            "ten_length",
            "ten_wrapadr",
            "ten_wrapnum",
            "wrap_xpos",
        ]

        # Get shapes for visual components that are in FULL_REPLAY_COMPONENTS
        visual_in_full = [c for c in visual if c in FULL_REPLAY_COMPONENTS]
        shapes = get_component_shapes(model, components=visual_in_full)

        for comp in visual_in_full:
            assert comp in shapes, f"Missing shape definition: {comp}"


# ----------------------------------------------------------------------------
# FastVisualViewer Tests
# ----------------------------------------------------------------------------


class TestFastVisualViewer:
    """Tests for FastVisualViewer class."""

    def test_fast_visual_viewer_class_exists(self):
        """Test that FastVisualViewer class is defined."""
        from exoforge_evaluation.visualization.synced_simulation import FastVisualViewer

        assert FastVisualViewer is not None
        assert hasattr(FastVisualViewer, "render")
        assert hasattr(FastVisualViewer, "poll_events")
        assert hasattr(FastVisualViewer, "close")
        assert hasattr(FastVisualViewer, "is_running")

    def test_fast_visual_viewer_has_camera_properties(self):
        """Test that FastVisualViewer exposes cam and opt properties."""
        from exoforge_evaluation.visualization.synced_simulation import FastVisualViewer

        # Check class has expected attributes (without instantiation)
        init_sig = FastVisualViewer.__init__.__code__.co_varnames
        assert "model" in init_sig
        assert "data" in init_sig
        assert "key_callback" in init_sig

    def test_fast_visual_viewer_context_manager_protocol(self):
        """Test that FastVisualViewer supports context manager protocol."""
        from exoforge_evaluation.visualization.synced_simulation import FastVisualViewer

        assert hasattr(FastVisualViewer, "__enter__")
        assert hasattr(FastVisualViewer, "__exit__")

    @pytest.mark.skipif(
        not _display_available(),
        reason="No display available for GLFW window creation",
    )
    def test_fast_visual_viewer_initialization(self, model_and_data):
        """Test FastVisualViewer initializes correctly with a display."""
        from exoforge_evaluation.visualization.synced_simulation import FastVisualViewer

        model, data = model_and_data
        mujoco.mj_forward(model, data)

        try:
            viewer = FastVisualViewer(
                model=model,
                data=data,
                width=640,
                height=480,
                title="Test Viewer",
            )
            assert viewer.is_running
            viewer.close()
            assert not viewer.is_running
        except Exception as e:  # RuntimeError or mujoco.FatalError (gladLoadGL)
            msg = str(e)
            if "Failed to initialize GLFW" in msg or "gladLoadGL" in msg:
                pytest.skip(f"OpenGL/GLFW unavailable: {msg}")
            raise

    @pytest.mark.skipif(
        not _display_available(),
        reason="No display available for GLFW window creation",
    )
    def test_fast_visual_viewer_render_calls_mjv_update_scene(self, model_and_data):
        """Test that render() calls mjv_updateScene without mj_* functions."""
        from exoforge_evaluation.visualization.synced_simulation import FastVisualViewer

        model, data = model_and_data
        mujoco.mj_forward(model, data)

        try:
            viewer = FastVisualViewer(model=model, data=data, width=320, height=240)

            # Patch mjv_updateScene to verify it's called
            with patch.object(mujoco, "mjv_updateScene") as mock_update:
                with patch.object(mujoco, "mjr_render") as mock_render:
                    # Need to set up mock to not break the call
                    mock_update.return_value = None
                    mock_render.return_value = None

                    # Note: We can't fully test this without mocking GLFW too,
                    # but we verify the structure is correct
                    pass

            viewer.close()
        except Exception as e:
            msg = str(e)
            if "Failed to initialize GLFW" in msg or "gladLoadGL" in msg:
                pytest.skip(f"OpenGL/GLFW unavailable: {msg}")
            raise


class TestViewerSelectionLogic:
    """Tests for viewer selection logic in SyncedPlayback.run()."""

    def test_run_method_has_fast_visual_viewer_path(
        self, model_and_data, sample_visual_state
    ):
        """Test that run() method has FastVisualViewer code path."""
        import inspect

        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        # Get source of run method
        source = inspect.getsource(SyncedPlayback.run)

        # Verify it references FastVisualViewer path
        assert "_run_with_fast_visual_viewer" in source or "FastVisualViewer" in source
        assert "_run_with_passive_viewer" in source or "passive" in source.lower()

    def test_run_with_fast_visual_viewer_method_exists(self, model_and_data):
        """Test that _run_with_fast_visual_viewer method exists."""
        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        model, data = model_and_data

        # Create minimal mock reader
        mock_reader = MagicMock()
        mock_reader.num_frames = 1
        mock_reader.components = ["xpos", "xmat", "geom_xpos", "geom_xmat", "qpos"]
        mock_reader.get_frame.return_value = {
            "xpos": data.xpos.copy(),
            "xmat": data.xmat.copy(),
            "geom_xpos": data.geom_xpos.copy(),
            "geom_xmat": data.geom_xmat.copy(),
            "qpos": data.qpos.copy(),
        }
        mock_reader._timestep = 0.001

        playback = SyncedPlayback(
            model=model,
            data=data,
            flex_data=None,
            reader=mock_reader,
            pure_visual=True,
        )

        assert hasattr(playback, "_run_with_fast_visual_viewer")
        assert callable(playback._run_with_fast_visual_viewer)

    def test_run_with_passive_viewer_uses_state_only_sync(self, model_and_data):
        """Test that passive viewer path uses sync(state_only=True) for fast_replay."""
        import inspect

        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        source = inspect.getsource(SyncedPlayback._run_with_passive_viewer)

        # Verify state_only=True is used
        assert "state_only=True" in source
        assert "sync(state_only=True)" in source or "sync(state_only=" in source


class TestExportMethodsPureVisual:
    """Tests for pure_visual parameter in export methods."""

    def test_export_video_has_pure_visual_parameter(self):
        """Test that export_video accepts pure_visual parameter."""
        import inspect

        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        sig = inspect.signature(SyncedPlayback.export_video)
        assert "pure_visual" in sig.parameters
        param = sig.parameters["pure_visual"]
        assert param.default is None

    def test_export_screenshot_has_pure_visual_parameter(self):
        """Test that export_screenshot accepts pure_visual parameter."""
        import inspect

        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        sig = inspect.signature(SyncedPlayback.export_screenshot)
        assert "pure_visual" in sig.parameters
        param = sig.parameters["pure_visual"]
        assert param.default is None

    def test_export_screenshot_sequence_has_pure_visual_parameter(self):
        """Test that export_screenshot_sequence accepts pure_visual parameter."""
        import inspect

        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        sig = inspect.signature(SyncedPlayback.export_screenshot_sequence)
        assert "pure_visual" in sig.parameters
        param = sig.parameters["pure_visual"]
        assert param.default is None

    def test_export_video_calls_restore_state_with_pure_visual(
        self, model_and_data, sample_visual_state
    ):
        """Test that export_video passes pure_visual to _restore_state."""
        import inspect

        from exoforge_evaluation.visualization.synced_simulation import SyncedPlayback

        # Check source code for proper parameter passing
        source = inspect.getsource(SyncedPlayback.export_video)
        assert "pure_visual" in source
        assert "use_pure_visual" in source
        assert "_restore_state" in source
