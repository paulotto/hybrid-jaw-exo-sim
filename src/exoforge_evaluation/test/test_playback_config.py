# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Tests for playback configuration loading and CLI integration.

This module tests:
    - Pydantic config models (PlaybackConfig, PlaybackSettings, etc.)
    - Config file loading with YAML
    - Environment variable substitution
    - Config inheritance via 'extends' field
    - CLI argument parsing with config file integration
    - Mutual exclusion validation
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Generator
from unittest import mock

import pytest
import yaml

from exoforge_evaluation.scripts.playback_simulation import (
    VISUALIZABLE_METRICS,
    ContactForceMetricConfig,
    DeformationEnergyMetricConfig,
    DisplacementMetricConfig,
    EdgeStrainMetricConfig,
    EdgeStressMetricConfig,
    ElementStrainMetricConfig,
    ElementStressMetricConfig,
    ExportSettings,
    MetricSettings,
    PlaybackConfig,
    PlaybackSettings,
    PressureDistributionMetricConfig,
    _deep_merge,
    _substitute_env_vars,
    create_parser,
    load_config,
    merge_config_with_args,
    parse_frame_range,
    parse_resolution,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def temp_config_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for config files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def basic_config_file(temp_config_dir: Path) -> Path:
    """Create a basic config file."""
    config = {
        "playback": {
            "base_fps": 60.0,
            "loop": True,
        },
        "export": {
            "fps": 60,
            "resolution": [1280, 720],
        },
        "metrics": {
            "flexcomp": "test_flex",
            "metrics": ["displacement"],
        },
    }
    path = temp_config_dir / "basic.yaml"
    with open(path, "w") as f:
        yaml.dump(config, f)
    return path


@pytest.fixture
def base_config_file(temp_config_dir: Path) -> Path:
    """Create a base config file for inheritance testing."""
    config = {
        "playback": {
            "base_fps": 30.0,
            "viz_fps": 30.0,
            "loop": False,
        },
        "export": {
            "fps": 30,
            "resolution": [1920, 1080],
        },
        "metrics": {
            "colormap": "viridis",
        },
    }
    path = temp_config_dir / "base.yaml"
    with open(path, "w") as f:
        yaml.dump(config, f)
    return path


@pytest.fixture
def derived_config_file(temp_config_dir: Path, base_config_file: Path) -> Path:
    """Create a derived config file that extends base."""
    config = {
        "extends": "base.yaml",
        "playback": {
            "base_fps": 60.0,  # Override base
            "loop": True,  # Override base
        },
        "metrics": {
            "flexcomp": "jaw_flex",
            "metrics": ["displacement", "element_stress"],
        },
    }
    path = temp_config_dir / "derived.yaml"
    with open(path, "w") as f:
        yaml.dump(config, f)
    return path


# =============================================================================
# Tests: Resolution Parsing
# =============================================================================


class TestParseResolution:
    """Tests for resolution string parsing."""

    def test_valid_resolution_string(self) -> None:
        """Test parsing valid resolution string."""
        assert parse_resolution("1920x1080") == (1920, 1080)
        assert parse_resolution("640x480") == (640, 480)
        assert parse_resolution("3840X2160") == (3840, 2160)  # Case insensitive

    def test_invalid_resolution_format(self) -> None:
        """Test parsing invalid resolution formats."""
        with pytest.raises(argparse.ArgumentTypeError, match="Invalid resolution"):
            parse_resolution("1920")
        with pytest.raises(argparse.ArgumentTypeError, match="Invalid resolution"):
            parse_resolution("1920:1080")
        with pytest.raises(argparse.ArgumentTypeError, match="Invalid resolution"):
            parse_resolution("1920x1080x720")


class TestParseFrameRange:
    """Tests for frame range parsing."""

    def test_valid_range(self) -> None:
        """Test parsing valid frame ranges."""
        assert parse_frame_range("0:100") == (0, 100)
        assert parse_frame_range("50:") == (50, None)
        assert parse_frame_range(":200") == (None, 200)
        assert parse_frame_range("42") == (42, 43)  # Single frame

    def test_invalid_range(self) -> None:
        """Test parsing invalid frame ranges."""
        with pytest.raises(argparse.ArgumentTypeError, match="Invalid frame range"):
            parse_frame_range("abc")


# =============================================================================
# Tests: Pydantic Models
# =============================================================================


class TestPlaybackSettings:
    """Tests for PlaybackSettings model."""

    def test_default_values(self) -> None:
        """Test default values are set correctly."""
        settings = PlaybackSettings()
        assert settings.base_fps == 30.0
        assert settings.viz_fps == 30.0
        assert settings.loop is False
        assert settings.fast_replay is True
        assert settings.pure_visual is True
        assert settings.show_controller is True
        assert settings.camera is None

    def test_custom_values(self) -> None:
        """Test custom values are accepted."""
        settings = PlaybackSettings(
            base_fps=60.0,
            loop=True,
            camera="front",
        )
        assert settings.base_fps == 60.0
        assert settings.loop is True
        assert settings.camera == "front"

    def test_invalid_fps(self) -> None:
        """Test invalid FPS values are rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PlaybackSettings(base_fps=-1.0)
        with pytest.raises(ValidationError):
            PlaybackSettings(viz_fps=0)


class TestExportSettings:
    """Tests for ExportSettings model."""

    def test_default_values(self) -> None:
        """Test default values are set correctly."""
        settings = ExportSettings()
        assert settings.fps == 30
        assert settings.resolution == (1920, 1080)
        assert settings.speed == 1.0
        assert settings.layout == "horizontal"

    def test_resolution_from_string(self) -> None:
        """Test resolution can be parsed from string."""
        settings = ExportSettings(resolution="1280x720")  # type: ignore
        assert settings.resolution == (1280, 720)

    def test_resolution_from_list(self) -> None:
        """Test resolution can be parsed from list."""
        settings = ExportSettings(resolution=[640, 480])  # type: ignore
        assert settings.resolution == (640, 480)

    def test_invalid_layout(self) -> None:
        """Test invalid layout values are rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="layout must be one of"):
            ExportSettings(layout="invalid")


class TestMetricSettings:
    """Tests for MetricSettings model."""

    def test_default_values(self) -> None:
        """Test default values are set correctly."""
        settings = MetricSettings()
        assert settings.flexcomp is None
        assert settings.metrics == []
        assert settings.colormap == "viridis"

    def test_valid_metrics(self) -> None:
        """Test valid metric names are accepted."""
        settings = MetricSettings(metrics=["displacement", "element_stress"])
        assert settings.metrics == ["displacement", "element_stress"]

    def test_invalid_metric_name(self) -> None:
        """Test invalid metric names are rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="Unknown metric"):
            MetricSettings(metrics=["invalid_metric"])

    def test_all_visualizable_metrics(self) -> None:
        """Test all visualizable metrics are accepted."""
        settings = MetricSettings(metrics=VISUALIZABLE_METRICS)
        assert settings.metrics == VISUALIZABLE_METRICS

    def test_per_metric_config_defaults(self) -> None:
        """Test per-metric config models have correct defaults."""
        settings = MetricSettings()
        assert settings.displacement.length_unit == "mm"
        assert settings.displacement.mode == "absolute"
        assert settings.edge_strain.strain_unit == "%"
        assert settings.edge_stress.youngs_modulus == 5e6
        assert settings.element_stress.poisson_ratio == 0.3
        assert settings.deformation_energy.energy_unit == "mJ"
        assert settings.contact_force.force_accumulation == "sum"
        assert settings.pressure_distribution.force_mode == "normal"


# =============================================================================
# Tests: Per-Metric Configuration Models
# =============================================================================


class TestDisplacementMetricConfig:
    """Tests for DisplacementMetricConfig model."""

    def test_default_values(self) -> None:
        """Test default values."""
        cfg = DisplacementMetricConfig()
        assert cfg.length_unit == "mm"
        assert cfg.mode == "absolute"

    def test_valid_length_units(self) -> None:
        """Test valid length units are accepted."""
        cfg_m = DisplacementMetricConfig(length_unit="m")
        assert cfg_m.length_unit == "m"
        cfg_mm = DisplacementMetricConfig(length_unit="mm")
        assert cfg_mm.length_unit == "mm"

    def test_invalid_length_unit(self) -> None:
        """Test invalid length unit is rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="length_unit must be one of"):
            DisplacementMetricConfig(length_unit="cm")

    def test_valid_modes(self) -> None:
        """Test valid displacement modes are accepted."""
        cfg_abs = DisplacementMetricConfig(mode="absolute")
        assert cfg_abs.mode == "absolute"
        cfg_rel = DisplacementMetricConfig(mode="relative")
        assert cfg_rel.mode == "relative"

    def test_invalid_mode(self) -> None:
        """Test invalid mode is rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="mode must be one of"):
            DisplacementMetricConfig(mode="invalid")


class TestEdgeStrainMetricConfig:
    """Tests for EdgeStrainMetricConfig model."""

    def test_default_values(self) -> None:
        """Test default values."""
        cfg = EdgeStrainMetricConfig()
        assert cfg.strain_unit == "%"
        assert cfg.visualization_mode == "mesh"

    def test_valid_strain_units(self) -> None:
        """Test valid strain units are accepted."""
        cfg_dim = EdgeStrainMetricConfig(strain_unit="")
        assert cfg_dim.strain_unit == ""
        cfg_pct = EdgeStrainMetricConfig(strain_unit="%")
        assert cfg_pct.strain_unit == "%"

    def test_invalid_strain_unit(self) -> None:
        """Test invalid strain unit is rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="strain_unit must be one of"):
            EdgeStrainMetricConfig(strain_unit="ppm")

    def test_valid_visualization_modes(self) -> None:
        """Test valid visualization modes are accepted."""
        cfg_mesh = EdgeStrainMetricConfig(visualization_mode="mesh")
        assert cfg_mesh.visualization_mode == "mesh"
        cfg_edges = EdgeStrainMetricConfig(visualization_mode="edges")
        assert cfg_edges.visualization_mode == "edges"


class TestEdgeStressMetricConfig:
    """Tests for EdgeStressMetricConfig model."""

    def test_default_values(self) -> None:
        """Test default values."""
        cfg = EdgeStressMetricConfig()
        assert cfg.youngs_modulus == 5e6
        assert cfg.stress_unit == "kPa"
        assert cfg.flexcomp_model == "unknown"

    def test_valid_stress_units(self) -> None:
        """Test valid stress units are accepted."""
        for unit in ["Pa", "kPa", "MPa"]:
            cfg = EdgeStressMetricConfig(stress_unit=unit)
            assert cfg.stress_unit == unit

    def test_invalid_stress_unit(self) -> None:
        """Test invalid stress unit is rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="stress_unit must be one of"):
            EdgeStressMetricConfig(stress_unit="GPa")

    def test_valid_flexcomp_models(self) -> None:
        """Test valid flexcomp models are accepted."""
        for model in ["unknown", "constraint", "continuum", "hybrid"]:
            cfg = EdgeStressMetricConfig(flexcomp_model=model)
            assert cfg.flexcomp_model == model


class TestElementStressMetricConfig:
    """Tests for ElementStressMetricConfig model."""

    def test_default_values(self) -> None:
        """Test default values."""
        cfg = ElementStressMetricConfig()
        assert cfg.youngs_modulus == 5e6
        assert cfg.poisson_ratio == 0.3
        assert cfg.stress_unit == "kPa"
        assert cfg.visualization_mode == "cells"

    def test_valid_poisson_ratio(self) -> None:
        """Test valid Poisson's ratio values are accepted."""
        cfg = ElementStressMetricConfig(poisson_ratio=0.45)
        assert cfg.poisson_ratio == 0.45

    def test_invalid_poisson_ratio_too_high(self) -> None:
        """Test Poisson's ratio >= 0.5 is rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ElementStressMetricConfig(poisson_ratio=0.5)

    def test_visualization_modes(self) -> None:
        """Test valid visualization modes are accepted."""
        cfg_cells = ElementStressMetricConfig(visualization_mode="cells")
        assert cfg_cells.visualization_mode == "cells"
        cfg_mesh = ElementStressMetricConfig(visualization_mode="mesh")
        assert cfg_mesh.visualization_mode == "mesh"


class TestDeformationEnergyMetricConfig:
    """Tests for DeformationEnergyMetricConfig model."""

    def test_default_values(self) -> None:
        """Test default values."""
        cfg = DeformationEnergyMetricConfig()
        assert cfg.youngs_modulus == 5e6
        assert cfg.energy_unit == "mJ"
        assert cfg.visualization_mode == "cells"

    def test_valid_energy_units(self) -> None:
        """Test valid energy units are accepted."""
        cfg_j = DeformationEnergyMetricConfig(energy_unit="J")
        assert cfg_j.energy_unit == "J"
        cfg_mj = DeformationEnergyMetricConfig(energy_unit="mJ")
        assert cfg_mj.energy_unit == "mJ"


class TestContactForceMetricConfig:
    """Tests for ContactForceMetricConfig model."""

    def test_default_values(self) -> None:
        """Test default values."""
        cfg = ContactForceMetricConfig()
        assert cfg.visualization_mode == "points"
        assert cfg.force_accumulation == "sum"
        assert cfg.source_filter_prefix is None

    def test_valid_visualization_modes(self) -> None:
        """Test valid visualization modes are accepted."""
        cfg_pts = ContactForceMetricConfig(visualization_mode="points")
        assert cfg_pts.visualization_mode == "points"
        cfg_mesh = ContactForceMetricConfig(visualization_mode="mesh")
        assert cfg_mesh.visualization_mode == "mesh"

    def test_valid_force_accumulation(self) -> None:
        """Test valid force accumulation strategies are accepted."""
        cfg_sum = ContactForceMetricConfig(force_accumulation="sum")
        assert cfg_sum.force_accumulation == "sum"
        cfg_max = ContactForceMetricConfig(force_accumulation="max")
        assert cfg_max.force_accumulation == "max"


class TestPressureDistributionMetricConfig:
    """Tests for PressureDistributionMetricConfig model."""

    def test_default_values(self) -> None:
        """Test default values."""
        cfg = PressureDistributionMetricConfig()
        assert cfg.contact_area_estimate == 1e-4
        assert cfg.force_mode == "normal"

    def test_valid_force_modes(self) -> None:
        """Test valid force modes are accepted."""
        for mode in ["normal", "tangent", "total"]:
            cfg = PressureDistributionMetricConfig(force_mode=mode)
            assert cfg.force_mode == mode

    def test_invalid_force_mode(self) -> None:
        """Test invalid force mode is rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="force_mode must be one of"):
            PressureDistributionMetricConfig(force_mode="invalid")


class TestPlaybackConfig:
    """Tests for PlaybackConfig root model."""

    def test_default_values(self) -> None:
        """Test default values create valid config."""
        config = PlaybackConfig()
        assert config.playback.base_fps == 30.0
        assert config.export.resolution == (1920, 1080)
        assert config.metrics.colormap == "viridis"

    def test_nested_config(self) -> None:
        """Test nested configuration is parsed correctly."""
        config = PlaybackConfig(
            playback=PlaybackSettings(base_fps=60.0),
            metrics=MetricSettings(flexcomp="test"),
        )
        assert config.playback.base_fps == 60.0
        assert config.metrics.flexcomp == "test"

    def test_extra_fields_forbidden(self) -> None:
        """Test extra fields are rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PlaybackConfig(unknown_field="value")  # type: ignore


# =============================================================================
# Tests: Environment Variable Substitution
# =============================================================================


class TestEnvVarSubstitution:
    """Tests for environment variable substitution."""

    def test_simple_substitution(self) -> None:
        """Test simple ${VAR} substitution."""
        with mock.patch.dict(os.environ, {"TEST_VAR": "hello"}):
            result = _substitute_env_vars("${TEST_VAR}")
            assert result == "hello"

    def test_default_value(self) -> None:
        """Test ${VAR:-default} substitution."""
        # Variable not set - use default
        result = _substitute_env_vars("${UNSET_VAR:-default_value}")
        assert result == "default_value"

        # Variable set - use value
        with mock.patch.dict(os.environ, {"SET_VAR": "actual"}):
            result = _substitute_env_vars("${SET_VAR:-default}")
            assert result == "actual"

    def test_nested_dict(self) -> None:
        """Test substitution in nested dictionaries."""
        with mock.patch.dict(os.environ, {"FPS": "60", "NAME": "test"}):
            data = {
                "playback": {"fps": "${FPS}"},
                "metrics": {"flexcomp": "${NAME}"},
            }
            result = _substitute_env_vars(data)
            assert result["playback"]["fps"] == "60"
            assert result["metrics"]["flexcomp"] == "test"

    def test_list_substitution(self) -> None:
        """Test substitution in lists."""
        with mock.patch.dict(os.environ, {"A": "1", "B": "2"}):
            data = ["${A}", "${B}", "literal"]
            result = _substitute_env_vars(data)
            assert result == ["1", "2", "literal"]

    def test_missing_var_no_default(self) -> None:
        """Test missing variable without default becomes empty string."""
        result = _substitute_env_vars("${DEFINITELY_NOT_SET}")
        assert result == ""


# =============================================================================
# Tests: Config Loading
# =============================================================================


class TestLoadConfig:
    """Tests for YAML config loading."""

    def test_load_basic_config(self, basic_config_file: Path) -> None:
        """Test loading a basic config file."""
        config = load_config(basic_config_file)
        assert config.playback.base_fps == 60.0
        assert config.playback.loop is True
        assert config.export.fps == 60
        assert config.export.resolution == (1280, 720)
        assert config.metrics.flexcomp == "test_flex"
        assert config.metrics.metrics == ["displacement"]

    def test_load_config_with_inheritance(self, derived_config_file: Path) -> None:
        """Test loading config with 'extends' inheritance."""
        config = load_config(derived_config_file)
        # Overridden values
        assert config.playback.base_fps == 60.0
        assert config.playback.loop is True
        # Inherited values
        assert config.playback.viz_fps == 30.0  # From base
        assert config.export.fps == 30  # From base
        assert config.export.resolution == (1920, 1080)  # From base
        # Derived values
        assert config.metrics.flexcomp == "jaw_flex"
        assert config.metrics.metrics == ["displacement", "element_stress"]
        assert config.metrics.colormap == "viridis"  # From base

    def test_config_not_found(self, temp_config_dir: Path) -> None:
        """Test FileNotFoundError for missing config."""
        with pytest.raises(FileNotFoundError, match="Config file not found"):
            load_config(temp_config_dir / "nonexistent.yaml")

    def test_circular_dependency_detection(self, temp_config_dir: Path) -> None:
        """Test circular dependency detection in extends."""
        # Create circular configs: A extends B, B extends A
        config_a = {"extends": "b.yaml", "playback": {"loop": True}}
        config_b = {"extends": "a.yaml", "playback": {"loop": False}}

        path_a = temp_config_dir / "a.yaml"
        path_b = temp_config_dir / "b.yaml"

        with open(path_a, "w") as f:
            yaml.dump(config_a, f)
        with open(path_b, "w") as f:
            yaml.dump(config_b, f)

        with pytest.raises(ValueError, match="Circular config dependency"):
            load_config(path_a)

    def test_env_var_in_config(self, temp_config_dir: Path) -> None:
        """Test environment variable substitution in config."""
        config_data = {
            "playback": {"base_fps": "${PLAYBACK_FPS:-45.0}"},
            "metrics": {"flexcomp": "${FLEX_NAME}"},
        }
        path = temp_config_dir / "env_config.yaml"
        with open(path, "w") as f:
            yaml.dump(config_data, f)

        with mock.patch.dict(os.environ, {"FLEX_NAME": "env_flex"}):
            config = load_config(path)
            # Note: fps becomes string from env var, but Pydantic coerces
            assert config.playback.base_fps == 45.0  # Default used
            assert config.metrics.flexcomp == "env_flex"


# =============================================================================
# Tests: Deep Merge
# =============================================================================


class TestDeepMerge:
    """Tests for deep dictionary merging."""

    def test_simple_override(self) -> None:
        """Test simple value override."""
        base = {"a": 1, "b": 2}
        override = {"b": 3}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": 3}

    def test_nested_merge(self) -> None:
        """Test nested dictionary merging."""
        base = {"outer": {"a": 1, "b": 2}}
        override = {"outer": {"b": 3, "c": 4}}
        result = _deep_merge(base, override)
        assert result == {"outer": {"a": 1, "b": 3, "c": 4}}

    def test_new_keys(self) -> None:
        """Test adding new keys."""
        base = {"a": 1}
        override = {"b": 2}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": 2}


# =============================================================================
# Tests: CLI Argument Parsing
# =============================================================================


class TestCreateParser:
    """Tests for CLI argument parser creation."""

    def test_required_arguments(self) -> None:
        """Test required arguments are enforced."""
        parser = create_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_basic_parsing(self, tmp_path: Path) -> None:
        """Test basic argument parsing."""
        recording = tmp_path / "test.npz"
        model = tmp_path / "test.xml"
        recording.touch()
        model.touch()

        parser = create_parser()
        args = parser.parse_args([str(recording), str(model)])

        assert args.recording == recording
        assert args.model == model

    def test_config_argument(self, tmp_path: Path) -> None:
        """Test --config argument is parsed."""
        recording = tmp_path / "test.npz"
        model = tmp_path / "test.xml"
        config = tmp_path / "config.yaml"

        parser = create_parser()
        args = parser.parse_args(
            [str(recording), str(model), "--config", str(config)]
        )

        assert args.config == config

    def test_metrics_choices(self) -> None:
        """Test --metrics accepts all visualizable metrics."""
        parser = create_parser()

        # Test each metric individually
        for metric in VISUALIZABLE_METRICS:
            args = parser.parse_args(
                ["rec.npz", "model.xml", "--metrics", metric]
            )
            assert args.metrics == [metric]

    def test_multiple_metrics(self) -> None:
        """Test --metrics accepts multiple values."""
        parser = create_parser()
        args = parser.parse_args(
            ["rec.npz", "model.xml", "--metrics", "displacement", "element_stress"]
        )
        assert args.metrics == ["displacement", "element_stress"]

    def test_export_video_argument(self) -> None:
        """Test --export-video argument."""
        parser = create_parser()
        args = parser.parse_args(
            ["rec.npz", "model.xml", "--export-video", "output.mp4"]
        )
        assert args.export_video == Path("output.mp4")

    def test_export_screenshots_argument(self) -> None:
        """Test --export-screenshots argument."""
        parser = create_parser()
        args = parser.parse_args(
            ["rec.npz", "model.xml", "--export-screenshots", "frame_{frame:05d}.png"]
        )
        assert args.export_screenshots == "frame_{frame:05d}.png"

    def test_camera_argument(self) -> None:
        """Test --camera argument."""
        parser = create_parser()
        args = parser.parse_args(
            ["rec.npz", "model.xml", "--camera", "front"]
        )
        assert args.camera == "front"

    def test_material_property_arguments(self) -> None:
        """Test --youngs-modulus and --poisson-ratio arguments."""
        parser = create_parser()
        args = parser.parse_args(
            [
                "rec.npz",
                "model.xml",
                "--youngs-modulus",
                "5000000",
                "--poisson-ratio",
                "0.45",
            ]
        )
        assert args.youngs_modulus == 5000000.0
        assert args.poisson_ratio == 0.45


# =============================================================================
# Tests: Config and CLI Merging
# =============================================================================


class TestMergeConfigWithArgs:
    """Tests for merging config with CLI arguments."""

    def test_cli_overrides_config(self) -> None:
        """Test CLI arguments take precedence over config."""
        config = PlaybackConfig(
            playback=PlaybackSettings(base_fps=45.0, loop=True),
            metrics=MetricSettings(colormap="plasma"),
        )

        parser = create_parser()
        # Note: colormap 'jet' overrides config's 'plasma'
        # base_fps uses CLI default 30.0, which triggers config override to 45.0
        args = parser.parse_args(
            ["rec.npz", "model.xml", "--colormap", "jet"]
        )

        merged = merge_config_with_args(config, args)

        # CLI colormap should override (non-default value)
        assert merged.colormap == "jet"
        # Config values should be used when CLI uses defaults
        assert merged.base_fps == 45.0  # From config
        assert merged.loop is True  # From config

    def test_config_defaults_applied(self) -> None:
        """Test config defaults are applied when CLI uses defaults."""
        config = PlaybackConfig(
            playback=PlaybackSettings(base_fps=45.0),
            export=ExportSettings(fps=45, resolution=(1280, 720)),
            metrics=MetricSettings(flexcomp="config_flex"),
        )

        parser = create_parser()
        args = parser.parse_args(["rec.npz", "model.xml"])

        merged = merge_config_with_args(config, args)

        # Config values should be applied
        assert merged.base_fps == 45.0
        assert merged.fps == 45
        assert merged.resolution == (1280, 720)
        assert merged.flexcomp == "config_flex"

    def test_none_config(self) -> None:
        """Test merge with None config returns args unchanged."""
        parser = create_parser()
        args = parser.parse_args(["rec.npz", "model.xml", "--base-fps", "60.0"])

        merged = merge_config_with_args(None, args)

        assert merged.base_fps == 60.0
        assert merged is args


# =============================================================================
# Tests: Visualizable Metrics Constant
# =============================================================================


class TestVisualizableMetrics:
    """Tests for VISUALIZABLE_METRICS constant."""

    def test_expected_metrics_present(self) -> None:
        """Test all expected metrics are in the list."""
        expected = [
            "displacement",
            "edge_strain",
            "edge_stress",
            "element_strain",
            "element_stress",
            "deformation_energy",
            "contact_force",
            "pressure_distribution",
        ]
        assert set(expected) == set(VISUALIZABLE_METRICS)

    def test_metric_count(self) -> None:
        """Test correct number of visualizable metrics."""
        assert len(VISUALIZABLE_METRICS) == 8
