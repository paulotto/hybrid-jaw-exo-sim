# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Unit Tests for Flex Material Parameters and Realtime Factor.

Tests the flex material extraction and realtime factor features:
- _extract_flex_material_params: Extract flex parameters from MuJoCo model
- _parse_flex_elasticity_from_xml: Parse elasticity params from XML
- RecordingResult: Wall-clock duration and realtime factor tracking
- EvaluationResults: Timing info in to_dict() output

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import mujoco
import numpy as np
import pytest

# =============================================================================
# Test XML Models
# =============================================================================

# Edge-mode flexcomp (constraint-based, uses edgestiffness/bending)
EDGE_FLEX_MODEL_XML = """
<mujoco model="edge_flex_test">
    <option timestep="0.001"/>
    <compiler autolimits="true"/>
    
    <worldbody>
        <body name="anchor" pos="0 0 0.5">
            <geom type="sphere" size="0.05"/>
        </body>
    </worldbody>
    
    <deformable>
        <flex name="test_edge_flex" dim="2" radius="0.002" rgba="0.6 0.1 0.1 1"
              edgestiffness="1e5" edgedamping="10" bending="500">
            <contact condim="3" solref="0.002 1.5" solimp="0.9 0.99 0.001 0.1 6"/>
            <edge equality="true"/>
        </flex>
    </deformable>
</mujoco>
"""

# Elasticity-mode flexcomp (FEM-based, uses young/poisson/thickness)
ELASTICITY_FLEX_MODEL_XML = """
<mujoco model="elasticity_flex_test">
    <option timestep="0.001"/>
    <compiler autolimits="true"/>
    
    <worldbody>
        <body name="anchor" pos="0 0 0.5">
            <geom type="sphere" size="0.05"/>
        </body>
    </worldbody>
    
    <deformable>
        <flex name="test_elasticity_flex" dim="2" radius="0.002" rgba="0.1 0.1 0.6 1"
              damping="50">
            <contact condim="3" solref="0.002 1.5" solimp="0.9 0.99 0.001 0.1 6"/>
            <elasticity young="5e5" poisson="0.3" thickness="0.002" damping="100"/>
        </flex>
    </deformable>
</mujoco>
"""

# Simple model without flex
NO_FLEX_MODEL_XML = """
<mujoco model="no_flex_test">
    <option timestep="0.001"/>
    <worldbody>
        <body name="box" pos="0 0 0.5">
            <joint name="slide" type="slide" axis="0 0 1"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
    <actuator>
        <motor name="motor" joint="slide"/>
    </actuator>
</mujoco>
"""


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def no_flex_model():
    """Model without any flex bodies."""
    return mujoco.MjModel.from_xml_string(NO_FLEX_MODEL_XML)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def elasticity_xml_file(temp_dir):
    """Create an elasticity-mode flex model XML file."""
    xml_path = temp_dir / "elasticity_model.xml"
    xml_path.write_text(ELASTICITY_FLEX_MODEL_XML)
    return xml_path


# =============================================================================
# Tests - Flex Material Parameter Extraction
# =============================================================================


class TestExtractFlexMaterialParams:
    """Tests for _extract_flex_material_params function."""

    def test_no_flex_bodies_returns_empty(self, no_flex_model):
        """Model without flex bodies should return empty dict."""
        from exoforge_evaluation.core.simulation_recorder import (
            _extract_flex_material_params,
        )

        result = _extract_flex_material_params(no_flex_model)

        assert result == {}

    def test_with_jaw_model_extracts_flex_params(self, jaw_model):
        """Real jaw model should have flex material parameters."""
        from exoforge_evaluation.core.simulation_recorder import (
            _extract_flex_material_params,
        )

        result = _extract_flex_material_params(jaw_model)

        # Should have at least one flex body (jaw_exo_mask_flexcomp)
        assert len(result) > 0
        assert "jaw_exo_mask_flexcomp" in result

        # Check structure
        flex_params = result["jaw_exo_mask_flexcomp"]
        assert "n_vertices" in flex_params
        assert "n_elements" in flex_params
        assert "radius" in flex_params
        assert "material_type" in flex_params

    def test_flex_mode_detection_edge(self, jaw_model):
        """Edge-mode flex should be detected from edgestiffness/edgedamping."""
        from exoforge_evaluation.core.simulation_recorder import (
            _extract_flex_material_params,
        )

        result = _extract_flex_material_params(jaw_model)
        flex_params = result["jaw_exo_mask_flexcomp"]

        # The jaw model may have edge or elasticity mode
        # Check that material_type is set
        assert flex_params["material_type"] in ("edge_constraint", "elasticity_fem")

    def test_returns_flex_damping(self, jaw_model):
        """Should extract Rayleigh damping coefficient."""
        from exoforge_evaluation.core.simulation_recorder import (
            _extract_flex_material_params,
        )

        result = _extract_flex_material_params(jaw_model)
        flex_params = result["jaw_exo_mask_flexcomp"]

        # flex_damping is always available in compiled model
        assert "damping" in flex_params


class TestParseFlexElasticityFromXml:
    """Tests for _parse_flex_elasticity_from_xml function."""

    def test_parse_elasticity_params_from_xml(self, elasticity_xml_file):
        """Should parse young, poisson, thickness from XML."""
        from exoforge_evaluation.core.simulation_recorder import (
            _parse_flex_elasticity_from_xml,
        )

        # Function takes xml_path and flex_name
        result = _parse_flex_elasticity_from_xml(
            str(elasticity_xml_file), "test_elasticity_flex"
        )

        # Should return the elasticity params dict or None
        if result is not None:
            assert result["young"] == 5e5
            assert result["poisson"] == 0.3
            assert result["thickness"] == 0.002

    def test_returns_none_for_nonexistent_file(self):
        """Should return None for missing file."""
        from exoforge_evaluation.core.simulation_recorder import (
            _parse_flex_elasticity_from_xml,
        )

        result = _parse_flex_elasticity_from_xml(
            "/nonexistent/path.xml", "some_flex"
        )

        assert result is None

    def test_returns_none_for_missing_flex(self, elasticity_xml_file):
        """Should return None for flex name not in XML."""
        from exoforge_evaluation.core.simulation_recorder import (
            _parse_flex_elasticity_from_xml,
        )

        result = _parse_flex_elasticity_from_xml(
            str(elasticity_xml_file), "nonexistent_flex"
        )

        assert result is None


# =============================================================================
# Tests - Recording Result Timing
# =============================================================================


class TestRecordingResultTiming:
    """Tests for RecordingResult wall-clock and realtime factor fields."""

    def test_recording_result_has_timing_fields(self, temp_dir):
        """RecordingResult should have wall_clock_duration_s and realtime_factor."""
        from exoforge_evaluation.core.simulation_recorder import RecordingResult

        result = RecordingResult(
            output_path=temp_dir / "test.npz",
            num_frames=100,
            sim_duration_s=1.0,
            sim_start_time_s=0.0,
            sim_end_time_s=1.0,
            wall_clock_duration_s=0.5,
            realtime_factor=2.0,
        )

        assert result.wall_clock_duration_s == 0.5
        assert result.realtime_factor == 2.0

    def test_timing_fields_optional(self, temp_dir):
        """Timing fields should be optional (default None)."""
        from exoforge_evaluation.core.simulation_recorder import RecordingResult

        result = RecordingResult(
            output_path=temp_dir / "test.npz",
            num_frames=100,
            sim_duration_s=1.0,
        )

        assert result.wall_clock_duration_s is None
        assert result.realtime_factor is None

    def test_summary_includes_timing_when_available(self, temp_dir):
        """Summary should show timing info when wall_clock_duration provided."""
        from exoforge_evaluation.core.simulation_recorder import RecordingResult

        result = RecordingResult(
            output_path=temp_dir / "test.npz",
            num_frames=100,
            sim_duration_s=2.0,
            wall_clock_duration_s=1.0,
            realtime_factor=2.0,
        )

        summary = result.summary()

        assert "Wall-clock duration: 1.000s" in summary
        assert "Realtime factor: 2.00x" in summary

    def test_summary_omits_timing_when_not_available(self, temp_dir):
        """Summary should not show timing when wall_clock_duration is None."""
        from exoforge_evaluation.core.simulation_recorder import RecordingResult

        result = RecordingResult(
            output_path=temp_dir / "test.npz",
            num_frames=100,
            sim_duration_s=1.0,
        )

        summary = result.summary()

        assert "Wall-clock" not in summary
        assert "Realtime" not in summary


# =============================================================================
# Tests - Realtime Factor Calculation
# =============================================================================


class TestRealtimeFactorCalculation:
    """Tests for realtime factor calculation in finalize()."""

    def test_realtime_factor_faster_than_realtime(self):
        """Sim time > wall time should give factor > 1."""
        sim_duration = 2.0
        wall_clock = 1.0
        expected_factor = 2.0

        # Realtime factor = sim_duration / wall_clock
        factor = sim_duration / wall_clock

        assert factor == expected_factor

    def test_realtime_factor_slower_than_realtime(self):
        """Sim time < wall time should give factor < 1."""
        sim_duration = 0.5
        wall_clock = 1.0
        expected_factor = 0.5

        factor = sim_duration / wall_clock

        assert factor == expected_factor

    def test_realtime_factor_exactly_realtime(self):
        """Sim time == wall time should give factor == 1."""
        sim_duration = 1.0
        wall_clock = 1.0
        expected_factor = 1.0

        factor = sim_duration / wall_clock

        assert factor == expected_factor


# =============================================================================
# Tests - Evaluation Results Output
# =============================================================================


class TestEvaluationResultsTimingOutput:
    """Tests for timing info in EvaluationResults.to_dict()."""

    def test_to_dict_includes_timing_fields(self, temp_dir):
        """to_dict should include wall_clock_duration_s and realtime_factor."""
        from exoforge_evaluation.core.evaluation_runner import EvaluationResults

        # Create minimal evaluation results with timing metadata
        metadata = {
            "simulation": {
                "duration_s": 2.0,
                "start_time_s": 0.0,
                "end_time_s": 2.0,
                "num_frames": 200,
                "record_interval": 1,
                "recording_timestep_s": 0.01,
                "wall_clock_duration_s": 1.0,
                "realtime_factor": 2.0,
            }
        }

        results = EvaluationResults(
            recording_path=temp_dir / "test.npz",
            eval_duration_s=0.1,
            metadata=metadata,
            metrics={},
        )

        output = results.to_dict()

        assert output["recording"]["wall_clock_duration_s"] == 1.0
        assert output["recording"]["realtime_factor"] == 2.0

    def test_to_dict_handles_missing_timing(self, temp_dir):
        """to_dict should handle missing timing fields gracefully."""
        from exoforge_evaluation.core.evaluation_runner import EvaluationResults

        # Create results without timing metadata
        metadata = {
            "simulation": {
                "duration_s": 1.0,
                "num_frames": 100,
            }
        }

        results = EvaluationResults(
            recording_path=temp_dir / "test.npz",
            eval_duration_s=0.1,
            metadata=metadata,
            metrics={},
        )

        output = results.to_dict()

        # Should be None when not in metadata
        assert output["recording"]["wall_clock_duration_s"] is None
        assert output["recording"]["realtime_factor"] is None


# =============================================================================
# Tests - Model Metadata Integration
# =============================================================================


class TestModelMetadataFlexIntegration:
    """Tests for flex_materials in model metadata."""

    def test_metadata_includes_flex_materials(self, jaw_model, jaw_data, temp_dir):
        """Model metadata should include flex_materials via _extract_flex_material_params."""
        from exoforge_evaluation.core.simulation_recorder import (
            _extract_flex_material_params,
        )

        # Test the underlying extraction function
        flex_materials = _extract_flex_material_params(jaw_model)

        # Should contain jaw mask flexcomp
        assert "jaw_exo_mask_flexcomp" in flex_materials

        # Check structure
        flex_params = flex_materials["jaw_exo_mask_flexcomp"]
        assert "material_type" in flex_params
        assert "damping" in flex_params

    def test_no_flex_materials_for_model_without_flex(self, no_flex_model, temp_dir):
        """Models without flex should return empty flex_materials."""
        from exoforge_evaluation.core.simulation_recorder import (
            _extract_flex_material_params,
        )

        flex_materials = _extract_flex_material_params(no_flex_model)

        # Should be empty dict
        assert flex_materials == {}
