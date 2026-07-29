#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
"""
Tests for Pose Evaluator Module
===============================

Tests the main PoseEvaluator orchestration class.

Note: Most PoseEvaluator tests are skipped because the full evaluator
requires a jaw model XML file and trajectory HDF5 files. These tests
tests focus on configuration and result handling.
"""

import json
from pathlib import Path

import numpy as np

from exoforge_evaluation.core.base_metric import MetricResult

# =============================================================================
# Paths to Real Models
# =============================================================================

# Path to the real jaw exoskeleton model with rigid skin (compiled, has flexcomp mask)
try:
    from exoforge_evaluation.test.conftest import JAW_MODEL_PATH
except Exception:  # pragma: no cover
    from pathlib import Path as _Path

    JAW_MODEL_PATH = (
        _Path(__file__).resolve().parents[3]
        / "assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml"
    )

# Incisal point site name
INCISAL_POINT_SITE = "_incisal_point"

# TMJ joint names (with leading underscore as in model)
TMJ_JOINT_NAMES = [
    "_tmj_slide_xz",
    "_tmj_slide_y",
    "_tmj_hinge_x",
    "_tmj_hinge_y",
    "_tmj_hinge_z",
]


class TestEvaluationConfig:
    """Tests for EvaluationConfig dataclass."""

    def test_config_creation(self, temp_dir):
        """Test basic config creation."""
        from exoforge_evaluation.core.pose_evaluator import EvaluationConfig

        config = EvaluationConfig(
            model_path=Path("test_model.xml"),
            trajectory_paths=[Path("traj1.h5"), Path("traj2.h5")],
            output_dir=temp_dir,
        )

        assert config.model_path == Path("test_model.xml")
        assert len(config.trajectory_paths) == 2
        assert "comfort" in config.metrics_enabled
        assert "deformation" in config.metrics_enabled

    def test_config_to_yaml(self, temp_dir):
        """Test config serialization to YAML."""
        from exoforge_evaluation.core.pose_evaluator import EvaluationConfig

        config = EvaluationConfig(
            model_path=Path("test_model.xml"),
            trajectory_paths=[Path("traj1.h5")],
            output_dir=temp_dir,
            metrics_enabled=["comfort"],
        )

        yaml_path = temp_dir / "config.yaml"
        config.to_yaml(yaml_path)

        assert yaml_path.exists()

    def test_config_from_yaml(self, temp_dir):
        """Test config loading from YAML."""
        from exoforge_evaluation.core.pose_evaluator import EvaluationConfig

        # Create a config file
        yaml_content = """
model_path: test_model.xml
trajectory_paths:
  - traj1.h5
output_dir: ./results
flexcomp_name: test_flexcomp
metrics_enabled:
  - comfort
  - deformation
visualization_enabled: false
"""
        yaml_path = temp_dir / "config.yaml"
        yaml_path.write_text(yaml_content)

        config = EvaluationConfig.from_yaml(yaml_path)

        assert config.model_path == Path("test_model.xml")
        assert config.visualization_enabled is False


class TestEvaluationResults:
    """Tests for EvaluationResults dataclass."""

    def test_results_to_dict(self, temp_dir):
        """Test results serialization to dict."""
        from exoforge_evaluation.core.pose_evaluator import (
            EvaluationConfig,
            EvaluationResults,
        )

        config = EvaluationConfig(
            model_path=Path("test.xml"),
            output_dir=temp_dir,
        )

        # Create sample results
        results = EvaluationResults(
            config=config,
            trajectory_results={
                "traj1": {
                    "contact_force": MetricResult(
                        name="contact_force",
                        values={"max_force": 10.5},
                        units="N",
                    ),
                },
            },
            aggregate_results={
                "overall": MetricResult(
                    name="overall",
                    values={"score": 0.85},
                ),
            },
        )

        d = results.to_dict()

        assert "trajectory_results" in d
        assert "aggregate_results" in d
        assert (
            d["trajectory_results"]["traj1"]["contact_force"]["values"]["max_force"]
            == 10.5
        )

    def test_results_to_json(self, temp_dir):
        """Test results serialization to JSON file."""
        from exoforge_evaluation.core.pose_evaluator import (
            EvaluationConfig,
            EvaluationResults,
        )

        config = EvaluationConfig(
            model_path=Path("test.xml"),
            output_dir=temp_dir,
        )

        results = EvaluationResults(
            config=config,
            trajectory_results={},
            aggregate_results={},
        )

        json_path = temp_dir / "results.json"
        results.to_json(json_path)

        assert json_path.exists()

        # Verify readable
        with open(json_path, "r") as f:
            loaded = json.load(f)

        assert "config" in loaded


class TestPoseEvaluatorCreation:
    """Tests for PoseEvaluator initialization."""

    def test_creation_with_config(self, temp_dir):
        """Test evaluator creation with config."""
        from exoforge_evaluation.core.pose_evaluator import (
            EvaluationConfig,
            PoseEvaluator,
        )

        config = EvaluationConfig(
            model_path=Path(JAW_MODEL_PATH),
            output_dir=temp_dir,
            reference_site=INCISAL_POINT_SITE,
            joint_names=TMJ_JOINT_NAMES,
        )

        evaluator = PoseEvaluator(config)
        assert evaluator is not None


class TestMetricResultSerialization:
    """Tests for MetricResult JSON serialization in evaluation context."""

    def test_metric_result_numpy_serialization(self):
        """Test that MetricResult handles numpy arrays in to_dict()."""
        result = MetricResult(
            name="test",
            values={
                "array": np.array([1.0, 2.0, 3.0]),
                "matrix": np.array([[1, 2], [3, 4]]),
                "scalar": np.float64(1.5),
            },
        )

        d = result.to_dict()

        # Should be JSON serializable
        json_str = json.dumps(d)
        assert len(json_str) > 0

        # Arrays should be lists
        assert d["values"]["array"] == [1.0, 2.0, 3.0]
        assert d["values"]["matrix"] == [[1, 2], [3, 4]]
        assert d["values"]["scalar"] == 1.5

    def test_metric_result_nested_numpy(self):
        """Test serialization of nested numpy arrays."""
        result = MetricResult(
            name="nested",
            values={
                "level1": {
                    "level2": np.array([1, 2, 3]),
                },
            },
        )

        d = result.to_dict()
        json_str = json.dumps(d)

        assert len(json_str) > 0
        assert d["values"]["level1"]["level2"] == [1, 2, 3]


class TestConfigurationValidation:
    """Tests for configuration handling."""

    def test_default_metrics_enabled(self, temp_dir):
        """Test default metrics configuration."""
        from exoforge_evaluation.core.pose_evaluator import EvaluationConfig

        config = EvaluationConfig(
            model_path=Path("test.xml"),
            output_dir=temp_dir,
        )

        # Should have default metrics
        assert "comfort" in config.metrics_enabled
        assert "deformation" in config.metrics_enabled
        assert "stability" in config.metrics_enabled

    def test_custom_metrics_enabled(self, temp_dir):
        """Test custom metrics configuration."""
        from exoforge_evaluation.core.pose_evaluator import EvaluationConfig

        config = EvaluationConfig(
            model_path=Path("test.xml"),
            output_dir=temp_dir,
            metrics_enabled=["comfort"],
        )

        assert config.metrics_enabled == ["comfort"]

    def test_visualization_flag(self, temp_dir):
        """Test visualization enable/disable."""
        from exoforge_evaluation.core.pose_evaluator import EvaluationConfig

        config = EvaluationConfig(
            model_path=Path("test.xml"),
            output_dir=temp_dir,
            visualization_enabled=False,
        )

        assert config.visualization_enabled is False
