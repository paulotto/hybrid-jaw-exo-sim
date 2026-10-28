#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for prefix-tolerant name lookups and name-based actuator selection.

Uses two tiny synthetic models with the same objects: one with the ``_``
attach prefix of the BioRob exo model (``_incisal_point``, ``_tmj_*``,
``_muscle_*``) and one without it and with a different actuator order, as an
externally generated model might have.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from exoforge_control.inverse import IKTarget, MuJoCoIKSolver
from exoforge_control.model_names import (
    find_id,
    find_incisal_site,
    find_tmj_joint_names,
    name_variants,
    resolve_actuator_ids,
    resolve_site,
)
from exoforge_control.tracking import (
    ActuatorLengthReference,
    ActuatorLengthReferenceGenerator,
    ActuatorLengthTracker,
)
from exoforge_evaluation.metrics.actuation_metrics import ActuatorFilter
from exoforge_evaluation.metrics.kinematic_metrics import (
    IKAchievableTrackingErrorMetric,
    JointFilter,
    ROMMetric,
    SiteFilter,
    TrackingErrorMetric,
)

_ACTUATORS = {
    "muscle_a": '<position name="{p}muscle_a" joint="{p}tmj_hinge_x" kp="1"/>',
    "muscle_b": '<position name="{p}muscle_b" joint="{p}tmj_slide_y" kp="1"/>',
    "motor_close_left": (
        '<motor name="motor_close_left" joint="{p}tmj_hinge_x" gear="2"/>'
    ),
}


def make_jaw_like_model(prefix: str, actuator_order: list[str]) -> mujoco.MjModel:
    """Two-joint 'mandible' with an incisal site and three actuators."""
    actuators = "\n".join(_ACTUATORS[a].format(p=prefix) for a in actuator_order)
    xml = f"""
    <mujoco>
      <worldbody>
        <body name="{prefix}mandible">
          <joint name="{prefix}tmj_hinge_x" type="hinge" axis="1 0 0" range="-1 1"/>
          <joint name="{prefix}tmj_slide_y" type="slide" axis="0 1 0" range="-0.1 0.1"/>
          <geom type="capsule" fromto="0 0 0 0 0.1 0" size="0.01" mass="0.1"/>
          <site name="{prefix}incisal_point" pos="0 0.1 0"/>
        </body>
      </worldbody>
      <actuator>
        {actuators}
      </actuator>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


@pytest.fixture
def prefixed_model():
    """BioRob-style names: _incisal_point, _tmj_*, _muscle_*."""
    return make_jaw_like_model("_", ["muscle_a", "muscle_b", "motor_close_left"])


@pytest.fixture
def plain_model():
    """Unprefixed names and a different actuator order."""
    return make_jaw_like_model("", ["motor_close_left", "muscle_b", "muscle_a"])


def _act_name(model, aid):
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)


def make_reference(model, names, ids=None) -> ActuatorLengthReference:
    """Reference whose columns are the given actuators of ``model``."""
    data = mujoco.MjData(model)
    generator = ActuatorLengthReferenceGenerator.from_actuator_names(model, data, names)
    times = np.linspace(0.0, 0.1, 11)
    qpos = np.zeros((len(times), model.nq))
    qpos[:, 0] = 0.3 * np.sin(2 * np.pi * times / 0.1)
    reference = generator.from_joint_positions(qpos, times)
    if ids is not None:
        reference.actuator_ids = ids
    return reference


# =============================================================================
# model_names helpers
# =============================================================================


class TestModelNames:
    def test_name_variants(self):
        assert name_variants("incisal_point") == ["incisal_point", "_incisal_point"]
        assert name_variants("_incisal_point") == ["_incisal_point", "incisal_point"]

    @pytest.mark.parametrize("query", ["incisal_point", "_incisal_point"])
    def test_site_lookup_accepts_both_spellings(
        self, prefixed_model, plain_model, query
    ):
        for model in (prefixed_model, plain_model):
            site_id, site_name = resolve_site(model, query)
            assert site_id == 0
            assert site_name in ("incisal_point", "_incisal_point")
            assert find_incisal_site(model) == (site_id, site_name)

    def test_exact_name_preferred(self):
        xml = """
        <mujoco><worldbody>
          <site name="incisal_point" pos="0 0 0"/>
          <site name="_incisal_point" pos="1 0 0"/>
        </worldbody></mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        assert resolve_site(model, "incisal_point") == (0, "incisal_point")
        assert resolve_site(model, "_incisal_point") == (1, "_incisal_point")

    def test_missing_site_raises(self, plain_model):
        assert find_id(plain_model, mujoco.mjtObj.mjOBJ_SITE, "nope") == -1
        with pytest.raises(ValueError, match="'nope' or '_nope' not found"):
            resolve_site(plain_model, "nope")

    def test_find_tmj_joint_names(self, prefixed_model, plain_model):
        assert find_tmj_joint_names(prefixed_model) == ["_tmj_slide_y", "_tmj_hinge_x"]
        assert find_tmj_joint_names(plain_model) == ["tmj_slide_y", "tmj_hinge_x"]

    def test_resolve_actuator_ids_lists_missing(self, prefixed_model):
        assert resolve_actuator_ids(prefixed_model, ["muscle_b", "_muscle_a"]) == [1, 0]
        with pytest.raises(ValueError, match=r"\['foo', 'bar'\]"):
            resolve_actuator_ids(prefixed_model, ["foo", "muscle_a", "bar"])


# =============================================================================
# Reference: names first, IDs as fallback
# =============================================================================


class TestReferenceActuatorResolution:
    def test_names_win_over_ids_on_reordered_model(self, prefixed_model, plain_model):
        reference = make_reference(prefixed_model, ["muscle_a", "motor_close_left"])
        assert reference.actuator_names == ["_muscle_a", "motor_close_left"]
        assert reference.actuator_ids == [0, 2]

        # Same actuators sit at other IDs (and without prefix) in plain_model
        ids = reference.resolve_actuator_ids(plain_model)
        assert [_act_name(plain_model, i) for i in ids] == [
            "muscle_a",
            "motor_close_left",
        ]
        assert ids == [2, 0]

    def test_ids_fallback_without_names(self, plain_model):
        reference = make_reference(plain_model, ["muscle_b", "muscle_a"])
        reference.actuator_names = []
        assert reference.resolve_actuator_ids(plain_model) == [1, 2]

    def test_no_selection_means_all(self, plain_model):
        reference = make_reference(plain_model, ["motor_close_left", "muscle_b", "muscle_a"])
        reference.actuator_names, reference.actuator_ids = [], None
        assert not reference.has_actuator_selection
        assert reference.resolve_actuator_ids(plain_model) == [0, 1, 2]

    def test_unknown_name_is_clear_error(self, plain_model):
        reference = make_reference(plain_model, ["muscle_a"])
        reference.actuator_names = ["masseter_left"]
        with pytest.raises(ValueError, match="do not match the model.*masseter_left"):
            reference.resolve_actuator_ids(plain_model)

    def test_save_load_roundtrip(self, prefixed_model, plain_model, tmp_path: Path):
        reference = make_reference(prefixed_model, ["muscle_b", "muscle_a"])
        path = tmp_path / "ref.h5"
        reference.save(path)
        loaded = ActuatorLengthReference.load(path)

        assert loaded.actuator_names == ["_muscle_b", "_muscle_a"]
        assert loaded.actuator_ids == [1, 0]
        assert all(isinstance(i, int) for i in loaded.actuator_ids)
        np.testing.assert_array_equal(loaded.lengths, reference.lengths)
        assert loaded.resolve_actuator_ids(plain_model) == [1, 2]


# =============================================================================
# Tracker selection
# =============================================================================


class TestTrackerActuatorSelection:
    def test_from_reference_selects_by_name(self, prefixed_model, plain_model):
        reference = make_reference(prefixed_model, ["muscle_a", "motor_close_left"])
        data = mujoco.MjData(plain_model)
        tracker = ActuatorLengthTracker.from_reference(plain_model, data, reference)
        assert list(tracker.actuator_ids) == [2, 0]
        assert tracker.actuator_names == ["muscle_a", "motor_close_left"]

        # Control goes to the actuators named in the reference
        with tracker:
            mujoco.mj_step(plain_model, data)
        assert data.ctrl[1] == 0.0  # muscle_b is not tracked

    def test_biorob_only_muscle_style_reference(self, prefixed_model):
        # BioRob muscle-only reference: unprefixed names, IDs of the exo model
        reference = make_reference(prefixed_model, ["muscle_a", "muscle_b"])
        reference.actuator_names = ["muscle_a", "muscle_b"]
        tracker = ActuatorLengthTracker.from_reference(
            prefixed_model, mujoco.MjData(prefixed_model), reference
        )
        assert list(tracker.actuator_ids) == [0, 1]

    def test_matching_explicit_names_and_ids_accepted(self, prefixed_model, plain_model):
        reference = make_reference(prefixed_model, ["muscle_a", "muscle_b"])
        data = mujoco.MjData(plain_model)
        tracker = ActuatorLengthTracker.from_reference(
            plain_model, data, reference, actuator_names=["_muscle_a", "muscle_b"]
        )
        assert list(tracker.actuator_ids) == [2, 1]
        tracker = ActuatorLengthTracker.from_reference(
            plain_model, data, reference, actuator_ids=[2, 1]
        )
        assert list(tracker.actuator_ids) == [2, 1]

    def test_mismatching_names_raise(self, prefixed_model, plain_model):
        reference = make_reference(prefixed_model, ["muscle_a", "muscle_b"])
        data = mujoco.MjData(plain_model)
        with pytest.raises(ValueError, match="do not match the reference"):
            ActuatorLengthTracker.from_reference(
                plain_model, data, reference, actuator_names=["muscle_b", "muscle_a"]
            )
        with pytest.raises(ValueError, match="do not match the reference"):
            ActuatorLengthTracker.from_actuator_names(
                plain_model, data, ["motor_close_left", "muscle_a"], reference
            )

    def test_reference_for_other_model_raises(self, plain_model):
        reference = make_reference(plain_model, ["muscle_a"])
        reference.actuator_names = ["deep_masseter_left"]
        with pytest.raises(ValueError, match="deep_masseter_left"):
            ActuatorLengthTracker.from_reference(
                plain_model, mujoco.MjData(plain_model), reference
            )

    def test_explicit_ids_used_when_reference_has_no_selection(self, plain_model):
        reference = make_reference(plain_model, ["muscle_b"])
        reference.actuator_names, reference.actuator_ids = [], None
        tracker = ActuatorLengthTracker.from_reference(
            plain_model, mujoco.MjData(plain_model), reference, actuator_ids=[1]
        )
        assert list(tracker.actuator_ids) == [1]

    @pytest.mark.parametrize("site", ["incisal_point", "_incisal_point"])
    def test_tracking_site_either_spelling(self, prefixed_model, site):
        reference = make_reference(prefixed_model, ["muscle_a"])
        ActuatorLengthTracker.from_reference(
            prefixed_model, mujoco.MjData(prefixed_model), reference, tracking_site=site
        )


# =============================================================================
# Metrics, filters and IK
# =============================================================================


class TestMetricLookups:
    @pytest.mark.parametrize("query", ["incisal_point", "_incisal_point"])
    def test_site_filter_either_spelling(self, prefixed_model, plain_model, query):
        for model in (prefixed_model, plain_model):
            ids, names = SiteFilter.from_name(query).get_matching_sites(model)
            assert ids == [0]

    def test_joint_filter_names_either_spelling(self, prefixed_model):
        ids, names, _ = JointFilter.from_names(["tmj_hinge_x"]).get_matching_joints(
            prefixed_model
        )
        assert names == ["_tmj_hinge_x"]

    def test_actuator_filter_either_spelling(self, prefixed_model):
        ids, names = ActuatorFilter.from_names(
            ["muscle_a", "_muscle_b", "motor_close_left"]
        ).get_matching_actuators(prefixed_model)
        assert names == ["_muscle_a", "_muscle_b", "motor_close_left"]

    @pytest.mark.parametrize("prefix", ["", "_"])
    def test_default_incisal_site(self, prefix):
        model = make_jaw_like_model(prefix, ["muscle_a"])
        data = mujoco.MjData(model)
        for metric in (
            TrackingErrorMetric(model, data),
            IKAchievableTrackingErrorMetric(model, data),
        ):
            assert metric.site_name == f"{prefix}incisal_point"
        rom = ROMMetric(model, data, compute_theoretical=False)
        assert rom.site_names == [f"{prefix}incisal_point"]

    def test_rom_default_tmj_joints(self, prefixed_model):
        rom = ROMMetric(
            prefixed_model, mujoco.MjData(prefixed_model), compute_theoretical=False
        )
        assert sorted(rom.joint_names) == ["_tmj_hinge_x", "_tmj_slide_y"]
        assert rom.joint_filter.filter_type.value == "names"

    def test_ik_target_and_solver_either_spelling(self, prefixed_model):
        data = mujoco.MjData(prefixed_model)
        target = IKTarget.from_site_name(prefixed_model, "incisal_point", [0, 0.1, 0])
        assert target.name == "_incisal_point"
        solver = MuJoCoIKSolver(
            prefixed_model, data, joint_names=["tmj_hinge_x", "_tmj_slide_y"]
        )
        assert solver.joint_names == ["_tmj_hinge_x", "_tmj_slide_y"]
