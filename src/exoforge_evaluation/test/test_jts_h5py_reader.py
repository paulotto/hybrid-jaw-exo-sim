#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for reading JTS trajectory HDF5 files without jaw-tracking-system.
"""

from pathlib import Path

import h5py
import mujoco
import numpy as np
import pytest

from exoforge_evaluation.core import trajectory_loader
from exoforge_evaluation.core.trajectory_loader import (
    HAS_JTS,
    TrajectoryLoader,
    load_jts_hdf5,
)
from exoforge_evaluation.scripts._repo_paths import data_jaw

GROUP = "T_model_origin_mand_landmark_t_smooth"


def write_jts_file(path: Path, n: int = 20, sample_rate: float = 200.0) -> dict:
    """Write a minimal JTS-style file: raw + smoothed group, wxyz quaternions."""
    t = np.arange(n) / sample_rate
    translations = np.stack([np.zeros(n), 0.1 + 0.01 * t, np.zeros(n)], axis=1)
    angles = np.linspace(0.0, np.pi / 2, n)  # rotation about z
    quats_wxyz = np.stack(
        [np.cos(angles / 2), np.zeros(n), np.zeros(n), np.sin(angles / 2)], axis=1
    )
    with h5py.File(path, "w") as f:
        f.attrs["jts_version"] = "test"
        for name, offset in (("T_model_origin_mand_landmark_t", 1.0), (GROUP, 0.0)):
            g = f.create_group(name)
            g.create_dataset("translations", data=translations + offset)
            g.create_dataset("rotations", data=quats_wxyz)
            g.attrs["sample_rate"] = sample_rate
            g.attrs["unit"] = "m"
    return {"translations": translations, "angles": angles, "sample_rate": sample_rate}


class TestLoadJtsHdf5:
    def test_reads_group_and_converts_wxyz(self, tmp_path):
        expected = write_jts_file(tmp_path / "traj.h5")
        data = load_jts_hdf5(tmp_path / "traj.h5", group_name=GROUP)

        assert list(data) == [GROUP]
        g = data[GROUP]
        np.testing.assert_allclose(g["translations"], expected["translations"])
        assert g["sample_rate"] == 200.0
        assert g["unit"] == "m"
        assert g["rotations"].shape == (20, 3, 3)
        # Last frame: 90 deg about z maps x to y
        np.testing.assert_allclose(g["rotations"][-1] @ [1, 0, 0], [0, 1, 0], atol=1e-12)

    def test_quaternions_kept_when_not_as_matrices(self, tmp_path):
        write_jts_file(tmp_path / "traj.h5")
        g = load_jts_hdf5(tmp_path / "traj.h5", GROUP, as_matrices=False)[GROUP]
        assert g["rotations"].shape == (20, 4)
        np.testing.assert_allclose(g["rotations"][0], [1, 0, 0, 0])

    def test_all_groups_and_errors(self, tmp_path):
        write_jts_file(tmp_path / "traj.h5")
        assert len(load_jts_hdf5(tmp_path / "traj.h5")) == 2
        with pytest.raises(KeyError, match="missing"):
            load_jts_hdf5(tmp_path / "traj.h5", "missing")
        with pytest.raises(FileNotFoundError):
            load_jts_hdf5(tmp_path / "nope.h5")
        with h5py.File(tmp_path / "bad.h5", "w") as f:
            f.create_group("g").create_dataset("translations", data=np.zeros((2, 3)))
        with pytest.raises(ValueError, match="rotations"):
            load_jts_hdf5(tmp_path / "bad.h5")


class TestTrajectoryLoaderBackends:
    def test_h5py_backend_with_unit_conversion(self, tmp_path):
        expected = write_jts_file(tmp_path / "traj.h5")
        traj = TrajectoryLoader(unit_conversion=0.001, backend="h5py").load(
            tmp_path / "traj.h5", group_name=GROUP
        )
        np.testing.assert_allclose(traj.translations, expected["translations"] * 1e-3)
        assert traj.num_frames == 20
        assert traj.sample_rate == 200.0
        assert traj.name == GROUP

    def test_default_group_is_first_key(self, tmp_path):
        write_jts_file(tmp_path / "traj.h5")
        traj = TrajectoryLoader(unit_conversion=1.0, backend="h5py").load(
            tmp_path / "traj.h5"
        )
        assert traj.name == "T_model_origin_mand_landmark_t"

    def test_auto_backend_works_without_jts(self, tmp_path, monkeypatch):
        monkeypatch.setattr(trajectory_loader, "HAS_JTS", False)
        write_jts_file(tmp_path / "traj.h5")
        traj = TrajectoryLoader(unit_conversion=1.0).load(tmp_path / "traj.h5", GROUP)
        assert traj.num_frames == 20

    def test_jts_backend_requires_package(self, monkeypatch):
        monkeypatch.setattr(trajectory_loader, "HAS_JTS", False)
        with pytest.raises(ImportError, match="backend='h5py'"):
            TrajectoryLoader(backend="jts")
        with pytest.raises(ValueError, match="Unknown backend"):
            TrajectoryLoader(backend="other")  # type: ignore[arg-type]

    def test_reads_shipped_biorob_trajectory(self):
        path = data_jaw() / "jaw_motion_pm_sub.h5"
        if not path.exists():
            pytest.skip(f"{path} not available")
        traj = TrajectoryLoader(unit_conversion=1.0, backend="h5py").load(path, GROUP)
        assert traj.translations.shape == (5613, 3)
        assert traj.rotations.shape == (5613, 3, 3)
        assert traj.sample_rate == 200.0

    @pytest.mark.skipif(not HAS_JTS, reason="jaw-tracking-system not installed")
    def test_h5py_matches_jts(self):
        path = data_jaw() / "jaw_motion_pm_sub.h5"
        a = TrajectoryLoader(unit_conversion=1.0, backend="h5py").load(path, GROUP)
        b = TrajectoryLoader(unit_conversion=1.0, backend="jts").load(path, GROUP)
        np.testing.assert_array_equal(a.translations, b.translations)
        np.testing.assert_allclose(a.rotations, b.rotations)
        assert a.sample_rate == b.sample_rate


def test_reference_generation_without_jts(tmp_path, monkeypatch):
    """DLS-IK reference generation reads the trajectory with the h5py reader."""
    from exoforge_control.tracking import ActuatorLengthReferenceGenerator

    monkeypatch.setattr(trajectory_loader, "HAS_JTS", False)
    write_jts_file(tmp_path / "traj.h5")
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco><worldbody><body>
          <joint name="tmj_slide_y" type="slide" axis="0 1 0" range="-0.5 0.5"/>
          <geom type="sphere" size="0.01" mass="0.1"/>
          <site name="_incisal_point" pos="0 0.1 0"/>
        </body></worldbody>
        <actuator><position name="act" joint="tmj_slide_y" kp="1"/></actuator>
        </mujoco>
        """
    )
    generator = ActuatorLengthReferenceGenerator.for_all_actuators(
        model, mujoco.MjData(model)
    )
    reference = generator.from_trajectory(tmp_path / "traj.h5", "incisal_point")
    assert reference.num_frames == 20
    assert reference.sample_rate == 200.0
    # Slide joint length equals the y displacement of the site target
    expected = 0.01 * np.arange(20) / 200.0
    np.testing.assert_allclose(reference.lengths[:, 0], expected, atol=2e-4)
