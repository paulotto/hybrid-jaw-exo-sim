#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for the explicit-config pipeline API (exoforge_evaluation.pipeline),
its equivalence with the legacy record_and_evaluate module interface, and the
BioRob 2026 configurations.
"""

import dataclasses
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from exoforge_control.tracking import ActuatorLengthReference
from exoforge_evaluation import pipeline
from exoforge_evaluation.core.state_extractor import EVALUATION_COMPONENTS
from exoforge_evaluation.metrics.kinematic_metrics import SiteFilter
from exoforge_evaluation.pipeline import AUTO, PipelineConfig
from exoforge_evaluation.scripts import record_and_evaluate as rae
from exoforge_evaluation.scripts._repo_paths import data_jaw, mjcf_jaw
from exoforge_evaluation.scripts.biorob_2026 import run as biorob_run
from exoforge_evaluation.scripts.biorob_2026.configs import (
    get_pipeline_config,
    list_configs,
)

_PAPER_RESULTS = data_jaw() / "evaluation_results"


@pytest.fixture
def restore_rae():
    """Restore record_and_evaluate module variables after a test."""
    names = [f.name.upper() for f in dataclasses.fields(PipelineConfig)]
    saved = {n: getattr(rae, n) for n in names if hasattr(rae, n)}
    yield rae
    for n, v in saved.items():
        setattr(rae, n, v)


# =============================================================================
# PipelineConfig
# =============================================================================


class TestPipelineConfig:
    def test_fields_map_onto_module_variables(self):
        # Every field except the new reference_output_path is a module variable
        missing = [
            f.name
            for f in dataclasses.fields(PipelineConfig)
            if not hasattr(rae, f.name.upper())
        ]
        assert missing == ["reference_output_path"]

    def test_from_module_snapshot(self, restore_rae):
        rae.MODEL_PATH = Path("m.xml")
        rae.PID_KP = 123.0
        rae.METRICS_TO_COMPUTE = ["tracking_error"]
        cfg = rae.module_config()
        assert cfg.model_path == Path("m.xml")
        assert cfg.pid_kp == 123.0
        assert cfg.metrics_to_compute == ["tracking_error"]
        assert cfg.recording_output_path == rae.RECORDING_OUTPUT_PATH
        assert rae.build_pid_config().kp == 123.0

    def test_resolved_derives_auto_fields(self):
        cfg = PipelineConfig(
            model_path=Path("m.xml"),
            recording_output_path=Path("r.npz"),
            tracking_site="_incisal_point",
            reference_path=Path("ref.h5"),
            fk_model_path=Path("fk.xml"),
        )
        assert cfg.rom_site_filter == AUTO
        r = cfg.resolved()
        assert r.rom_site_filter == SiteFilter.from_name("_incisal_point")
        assert r.tracking_error_site_filter == SiteFilter.from_name("_incisal_point")
        assert r.ik_achievable_tracking_error_reference_path == Path("ref.h5")
        assert r.ik_achievable_tracking_error_fk_model_path == Path("fk.xml")
        assert r.ik_achievable_tracking_error_ik_model_path is None

        explicit = dataclasses.replace(cfg, rom_site_filter=None).resolved()
        assert explicit.rom_site_filter is None

    def test_generated_reference_used_for_ik_achievable_error(self):
        cfg = PipelineConfig(
            model_path=Path("m.xml"),
            recording_output_path=Path("r.npz"),
            trajectory_path=Path("traj.h5"),
            reference_output_path=Path("generated.h5"),
        )
        spec = {
            m.name: m
            for m in pipeline.build_evaluation_config(cfg).metrics
            if not isinstance(m, str)
        }["ik_achievable_tracking_error"]
        assert spec.params["reference_path"] == "generated.h5"


# =============================================================================
# BioRob configs
# =============================================================================


class TestBioRobConfigs:
    @pytest.mark.parametrize("name", list_configs())
    def test_matches_legacy_module_config(self, name, restore_rae):
        """The explicit config equals the legacy apply_config + module path."""
        biorob_run.apply_config(name)
        legacy = rae.module_config()
        explicit = get_pipeline_config(name)
        assert explicit.resolved() == legacy.resolved()

    @pytest.mark.parametrize("name", list_configs())
    def test_reproduces_paper_configuration(self, name):
        """Settings recorded in the paper results JSON are reproduced."""
        cfg = get_pipeline_config(name)
        paper_path = _PAPER_RESULTS / Path(cfg.evaluation_output_path).name
        paper = json.loads(paper_path.read_text())

        def strip_paths(o):
            # Paper JSONs hold absolute paths of the original machine
            if isinstance(o, dict):
                return {k: strip_paths(v) for k, v in o.items()}
            if isinstance(o, list):
                return [strip_paths(v) for v in o]
            if isinstance(o, str) and "/" in o:
                return Path(o).name
            return o

        eval_cfg = pipeline.build_evaluation_config(cfg).to_dict()
        assert strip_paths(eval_cfg["metrics"]) == strip_paths(
            paper["evaluation_config"]["metrics"]
        )
        assert strip_paths(pipeline.build_metric_config_metadata(cfg)) == strip_paths(
            paper["metadata"]["metric_config"]
        )

        tracker = json.loads(json.dumps(pipeline.build_tracker_config(cfg).to_dict()))
        paper_tracker = paper["metadata"]["tracker"]
        for d in (tracker, paper_tracker):
            d["pid_config"].pop("anti_windup_limit_effective", None)
        assert tracker == paper_tracker

        rec = pipeline.build_recording_config(cfg)
        assert paper["metadata"]["recording"] == {
            "components": rec.components,
            "buffer_size": rec.buffer_size,
            "precision": rec.precision,
            "record_tracking_data": rec.record_tracking_data,
        }
        assert paper["metadata"]["simulation"]["record_interval"] == cfg.record_interval

        reference = ActuatorLengthReference.load(cfg.reference_path)
        paper_ref = paper["metadata"]["reference"]
        assert paper_ref["actuator_names"] == reference.actuator_names
        assert paper_ref["actuator_ids"] == reference.actuator_ids
        assert paper_ref["num_frames"] == reference.num_frames

        # Tracked actuators (resolved by name) are the paper's
        model, _ = pipeline.load_model(
            mjcf_jaw() / "jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml"
        )
        ids = reference.resolve_actuator_ids(model)
        assert ids == paper["metadata"]["actuator"]["actuator_ids"]

    def test_overrides(self, tmp_path):
        base = get_pipeline_config("3_9_MPa_0_45")
        assert base.fk_model_path is not None and base.skip_recording_if_exists

        cfg = get_pipeline_config(
            "3_9_MPa_0_45",
            model_path=tmp_path / "subject.xml",
            reference_path=tmp_path / "ref.h5",
            output_dir=tmp_path / "out",
            MAX_DURATION=1.5,
            pid_kp=1.0,
        )
        assert cfg.model_path == tmp_path / "subject.xml"
        # Generic BioRob flex-free model must not be used for another geometry
        assert cfg.fk_model_path is None and cfg.ik_model_path is None
        assert cfg.reference_path == tmp_path / "ref.h5"
        assert cfg.recording_output_path.parent == tmp_path / "out"
        assert cfg.evaluation_output_path == (
            tmp_path / "out" / Path(base.evaluation_output_path).name
        )
        assert (cfg.max_duration, cfg.pid_kp) == (1.5, 1.0)
        assert cfg.stress_youngs_modulus == base.stress_youngs_modulus

        fk = get_pipeline_config(
            "3_9_MPa_0_45", model_path="a.xml", fk_model_path="a_wo_flex.xml"
        )
        assert fk.fk_model_path == fk.ik_model_path == Path("a_wo_flex.xml")

        with pytest.raises(KeyError, match="no_such_field"):
            get_pipeline_config("3_9_MPa_0_45", no_such_field=1)

    def test_cli_builds_explicit_config(self, monkeypatch, tmp_path, restore_rae):
        captured = {}

        def fake_run_pipeline(config):
            captured["config"] = config
            return None, None

        monkeypatch.setattr(pipeline, "run_pipeline", fake_run_pipeline)
        rc = biorob_run.main(
            [
                "--config",
                "17_4_MPa_0_46_all_act",
                "--model",
                str(tmp_path / "s.xml"),
                "--output-dir",
                str(tmp_path),
                "--max-duration",
                "0.5",
                "--visualize",
            ]
        )
        assert rc == 0
        cfg = captured["config"]
        assert cfg.model_path == tmp_path / "s.xml"
        assert cfg.max_duration == 0.5 and cfg.visualize
        assert cfg.pid_kp == 500.0
        assert len(cfg.actuator_names) == 28
        assert cfg.recording_output_path.parent == tmp_path
        # CLI no longer patches module state
        assert rae.MODEL_PATH != cfg.model_path


# =============================================================================
# End-to-end on a small external model
# =============================================================================

_MODEL_XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="mandible">
      <joint name="tmj_hinge_x" type="hinge" axis="1 0 0" range="-1 1" damping="0.1"/>
      <joint name="tmj_slide_y" type="slide" axis="0 1 0" range="-0.1 0.1" damping="1"/>
      <geom type="capsule" fromto="0 0 0 0 0.1 0" size="0.01" mass="0.1"/>
      <site name="incisal_point" pos="0 0.1 0"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor_open" joint="tmj_hinge_x" gear="1" ctrlrange="0 1"/>
    <motor name="motor_close" joint="tmj_hinge_x" gear="-1" ctrlrange="0 1"/>
    <motor name="protrude" joint="tmj_slide_y" gear="1" ctrlrange="0 1"/>
  </actuator>
</mujoco>
"""


@pytest.fixture
def external_setup(tmp_path):
    model_path = tmp_path / "subject.xml"
    model_path.write_text(_MODEL_XML)
    n, rate = 40, 200.0
    t = np.arange(n) / rate
    translations = np.stack([np.zeros(n), 0.1 + 0.02 * t, -0.01 * t], axis=1)
    with h5py.File(tmp_path / "traj.h5", "w") as f:
        g = f.create_group("T_model_origin_mand_landmark_t_smooth")
        g.create_dataset("translations", data=translations)
        g.create_dataset("rotations", data=np.tile([1.0, 0, 0, 0], (n, 1)))
        g.attrs["sample_rate"] = rate
    return PipelineConfig(
        model_path=model_path,
        recording_output_path=tmp_path / "rec.npz",
        evaluation_output_path=tmp_path / "eval.json",
        trajectory_path=tmp_path / "traj.h5",
        reference_output_path=tmp_path / "ref.h5",
        actuator_names=["motor_open", "motor_close", "protrude"],
        pid_kp=50.0,
        pid_ki=0.0,
        pid_kd=1.0,
        recording_components=list(EVALUATION_COMPONENTS),
        metrics_to_compute=[
            "tracking_error",
            "ik_achievable_tracking_error",
            "actuator_force",
            "simulation_stability",
        ],
        deformation_flex_name=None,
        install_signal_handlers=False,
    )


def _metric_values(results) -> dict:
    return {
        name: series.aggregated.values if series.aggregated else None
        for name, series in results.metrics.items()
    }


def test_pipeline_on_external_model(external_setup, restore_rae):
    cfg = external_setup
    recording, results = pipeline.run_pipeline(cfg)

    assert recording.num_frames > 0
    assert cfg.reference_output_path.exists()
    reference = ActuatorLengthReference.load(cfg.reference_output_path)
    assert reference.actuator_names == ["motor_open", "motor_close", "protrude"]
    values = _metric_values(results)
    assert {"tracking_error", "ik_achievable_tracking_error", "actuator_force"} <= set(
        values
    )
    assert np.isfinite(values["tracking_error"]["mean_error_mm"])
    assert json.loads(cfg.evaluation_output_path.read_text())["metadata"][
        "metric_config"
    ]["tracking_error"]["site_filter"] == str(SiteFilter.from_name("incisal_point"))

    # Re-run from the saved reference, then via the legacy module interface:
    # all three give identical metrics.
    from_ref = dataclasses.replace(
        cfg,
        reference_path=cfg.reference_output_path,
        reference_output_path=None,
        recording_output_path=cfg.recording_output_path.with_name("rec2.npz"),
        evaluation_output_path=None,
    )
    _, results_from_ref = pipeline.run_pipeline(from_ref)
    assert _metric_values(results_from_ref) == values

    for f in dataclasses.fields(PipelineConfig):
        if hasattr(rae, f.name.upper()):
            setattr(rae, f.name.upper(), getattr(from_ref, f.name))
    rae.RECORDING_OUTPUT_PATH = cfg.recording_output_path.with_name("rec3.npz")
    rae.SKIP_RECORDING_IF_EXISTS = False
    _, results_legacy = rae.run_pipeline()
    assert _metric_values(results_legacy) == values

    # IK on a separate model whose actuators are in another order: the
    # reference is matched by name, so results are unchanged.
    ik_model = cfg.model_path.with_name("subject_ik.xml")
    xml = cfg.model_path.read_text()
    open_line = '<motor name="motor_open" joint="tmj_hinge_x" gear="1" ctrlrange="0 1"/>'
    ik_model.write_text(xml.replace(open_line, "").replace("</actuator>", open_line + "</actuator>"))
    on_ik_model = dataclasses.replace(
        cfg,
        ik_model_path=ik_model,
        reference_output_path=cfg.reference_output_path.with_name("ref_ik.h5"),
        recording_output_path=cfg.recording_output_path.with_name("rec4.npz"),
        evaluation_output_path=None,
    )
    _, results_ik = pipeline.run_pipeline(on_ik_model)
    assert ActuatorLengthReference.load(
        on_ik_model.reference_output_path
    ).actuator_ids == [2, 0, 1]
    assert _metric_values(results_ik) == values


def test_actuator_names_mismatch_is_reported(external_setup):
    cfg = external_setup
    pipeline.run_pipeline(dataclasses.replace(cfg, skip_evaluation=True))
    wrong = dataclasses.replace(
        cfg,
        reference_path=cfg.reference_output_path,
        actuator_names=["protrude"],
        recording_output_path=cfg.recording_output_path.with_name("rec_wrong.npz"),
    )
    with pytest.raises(ValueError, match="do not match the reference"):
        pipeline.run_recording(wrong)
