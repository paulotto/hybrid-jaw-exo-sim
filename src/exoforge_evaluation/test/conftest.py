#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Pytest Fixtures for Exoforge Evaluation Tests
==============================================

Provides shared fixtures for testing the exoforge_evaluation package.
Includes both minimal test models and fixtures for the real jaw exoskeleton model.

Fixtures:
    simple_model/simple_data: Basic single-body model for unit tests
    contact_model/contact_data: Model with contacts for comfort metrics
    jaw_model/jaw_data: Real jaw exoskeleton model with flexcomp
    flexcomp_name: Name of the flexcomp in the jaw model

Usage:
    def test_something(jaw_model, jaw_data):
        # Real jaw model with flexcomp, TMJ joints, etc.
        mujoco.mj_step(jaw_model, jaw_data)
"""

import tempfile
from pathlib import Path

import mujoco
import numpy as np
import pytest

# =============================================================================
# Paths to Real Models
# =============================================================================

_SRC_ROOT = Path(__file__).resolve().parent.parent.parent  # .../src


def _first_existing(candidates: list[Path]) -> Path:
    """Return the first existing path, else the first candidate (for skip messages)."""
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def _repo_root_candidates() -> list[Path]:
    roots: list[Path] = []
    try:
        from exoforge_evaluation.scripts._repo_paths import repo_root

        roots.append(repo_root())
    except Exception:
        pass
    # Release layout: src/exoforge_evaluation/test -> parents[3] = repo root
    roots.append(Path(__file__).resolve().parents[3])
    # Deduplicate while preserving order
    seen: set[Path] = set()
    out: list[Path] = []
    for r in roots:
        rp = r.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return out


def _resolve_jaw_model_path() -> Path:
    """Prefer BioRob release MJCF under assets/; fall back to monorepo description package."""
    candidates: list[Path] = []
    for root in _repo_root_candidates():
        candidates.extend(
            [
                root
                / "assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml",
                root
                / "assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_17_4_MPa_0_46.xml",
                root
                / "assets/mjcf/exoskeleton/jaw/jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml",
            ]
        )
    candidates.append(
        _SRC_ROOT
        / "exoforge_description/mjcf/exoskeleton/jaw/jaw_exo_model_rigid_skin_sep_compiled.xml"
    )
    return _first_existing(candidates)


def _resolve_jaw_rigid_model_path() -> Path:
    """Anatomical jaw model (monorepo only; not shipped in BioRob release)."""
    candidates: list[Path] = [
        _SRC_ROOT / "exoforge_description/mjcf/anatomical/jaw/jaw_model_rigid.xml",
    ]
    for root in _repo_root_candidates():
        candidates.append(
            root / "assets/mjcf/anatomical/jaw/jaw_model_rigid.xml"
        )
    return _first_existing(candidates)


# Path to the real jaw exoskeleton model with rigid skin (compiled, has flexcomp mask)
JAW_MODEL_PATH = _resolve_jaw_model_path()

# Path to the anatomical jaw model with muscle actuators
JAW_RIGID_MODEL_PATH = _resolve_jaw_rigid_model_path()

# Tracking site for jaw rigid model
JAW_RIGID_SITE = "incisal_point"

# Flexcomp name in the jaw model (rigid skin model has only the mask flexcomp)
JAW_MASK_FLEXCOMP = "jaw_exo_mask_flexcomp"

# TMJ joint names (with leading underscore as in model)
TMJ_JOINT_NAMES = [
    "_tmj_slide_xz",
    "_tmj_slide_y",
    "_tmj_hinge_x",
    "_tmj_hinge_y",
    "_tmj_hinge_z",
]

# Incisal point site name
INCISAL_POINT_SITE = "_incisal_point"


# =============================================================================
# Minimal MuJoCo Model XMLs for Basic Testing
# =============================================================================

SIMPLE_MODEL_XML = """
<mujoco model="simple_test">
    <option timestep="0.001" gravity="0 0 -9.81"/>
    
    <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
        
        <body name="box" pos="0 0 0.5">
            <joint name="slide_x" type="slide" axis="1 0 0" range="-1 1"/>
            <joint name="slide_z" type="slide" axis="0 0 1" range="-1 1"/>
            <joint name="hinge_y" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
            <geom name="box_geom" type="box" size="0.1 0.1 0.1" mass="1"/>
            <site name="target_site" pos="0 0 0.1"/>
        </body>
    </worldbody>
    
    <actuator>
        <motor name="motor_x" joint="slide_x" ctrlrange="-10 10"/>
        <motor name="motor_z" joint="slide_z" ctrlrange="-10 10"/>
        <motor name="motor_y" joint="hinge_y" ctrlrange="-5 5"/>
    </actuator>
    
    <sensor>
        <jointpos name="pos_x" joint="slide_x"/>
        <jointpos name="pos_z" joint="slide_z"/>
        <jointpos name="pos_y" joint="hinge_y"/>
    </sensor>
</mujoco>
"""

CONTACT_MODEL_XML = """
<mujoco model="contact_test">
    <option timestep="0.001" gravity="0 0 -9.81"/>
    
    <default>
        <geom margin="0.001" gap="0"/>
    </default>
    
    <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        
        <!-- Fixed base (skin) -->
        <body name="skin_body" pos="0 0 0">
            <geom name="chin_geom" type="box" size="0.05 0.03 0.02" pos="0 -0.03 0" 
                  rgba="0.9 0.8 0.7 1" contype="1" conaffinity="2"/>
            <geom name="cheek_left_geom" type="sphere" size="0.03" pos="-0.05 0.02 0" 
                  rgba="0.9 0.8 0.7 1" contype="1" conaffinity="2"/>
            <geom name="cheek_right_geom" type="sphere" size="0.03" pos="0.05 0.02 0" 
                  rgba="0.9 0.8 0.7 1" contype="1" conaffinity="2"/>
        </body>
        
        <!-- Movable mask -->
        <body name="mask_body" pos="0 0 0.05">
            <joint name="mask_z" type="slide" axis="0 0 1" range="-0.1 0.1"/>
            <geom name="mask_chin" type="box" size="0.06 0.04 0.01" pos="0 -0.03 0" 
                  rgba="0.3 0.3 0.8 0.5" contype="2" conaffinity="1"/>
            <geom name="mask_cheek_left" type="sphere" size="0.025" pos="-0.05 0.02 0" 
                  rgba="0.3 0.3 0.8 0.5" contype="2" conaffinity="1"/>
            <geom name="mask_cheek_right" type="sphere" size="0.025" pos="0.05 0.02 0" 
                  rgba="0.3 0.3 0.8 0.5" contype="2" conaffinity="1"/>
        </body>
    </worldbody>
    
    <actuator>
        <motor name="mask_motor" joint="mask_z" ctrlrange="-10 10"/>
    </actuator>
</mujoco>
"""


# =============================================================================
# Pytest Fixtures - Basic Models
# =============================================================================


@pytest.fixture
def simple_model():
    """Create a simple MuJoCo model for basic testing."""
    return mujoco.MjModel.from_xml_string(SIMPLE_MODEL_XML)


@pytest.fixture
def simple_data(simple_model):
    """Create MjData for simple model."""
    data = mujoco.MjData(simple_model)
    mujoco.mj_forward(simple_model, data)
    return data


@pytest.fixture
def contact_model():
    """Create a model with contact geometry for comfort metric testing."""
    return mujoco.MjModel.from_xml_string(CONTACT_MODEL_XML)


@pytest.fixture
def contact_data(contact_model):
    """Create MjData for contact model."""
    data = mujoco.MjData(contact_model)
    mujoco.mj_forward(contact_model, data)
    return data


# =============================================================================
# Pytest Fixtures - Real Jaw Model
# =============================================================================


@pytest.fixture(scope="module")
def jaw_model():
    """Load the real jaw exoskeleton model with flexcomp.

    This model includes:
    - jaw_skin_flexcomp: Deformable skin
    - jaw_exo_mask_flexcomp: Deformable exoskeleton mask
    - TMJ joints: _tmj_slide_xz, _tmj_slide_y, _tmj_hinge_x/y/z
    - _incisal_point site for IK targeting
    """
    if not JAW_MODEL_PATH.exists():
        pytest.skip(f"Jaw model not found at {JAW_MODEL_PATH}")

    # Absolute path: MuJoCo resolves meshdir/texturedir relative to the XML file
    return mujoco.MjModel.from_xml_path(str(JAW_MODEL_PATH.resolve()))


@pytest.fixture
def jaw_data(jaw_model):
    """Create MjData for jaw model."""
    data = mujoco.MjData(jaw_model)
    mujoco.mj_forward(jaw_model, data)
    return data


@pytest.fixture
def flexcomp_name():
    """Return the mask flexcomp name for deformation tests."""
    return JAW_MASK_FLEXCOMP


@pytest.fixture
def tmj_joint_names():
    """Return TMJ joint names."""
    return TMJ_JOINT_NAMES


@pytest.fixture
def incisal_point_site():
    """Return incisal point site name."""
    return INCISAL_POINT_SITE


@pytest.fixture
def flex_model(jaw_model):
    """Return jaw model as flex model (alias for tests that need flex bodies)."""
    return jaw_model


@pytest.fixture
def flex_data(flex_model):
    """Create MjData for flex model (with flexcomp)."""
    data = mujoco.MjData(flex_model)
    mujoco.mj_forward(flex_model, data)
    return data


# =============================================================================
# Pytest Fixtures - Utilities
# =============================================================================


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_trajectory():
    """Create a sample trajectory for IK testing."""
    from exoforge_evaluation.core.trajectory_loader import TrajectoryData

    n_frames = 10
    t = np.linspace(0, 2 * np.pi, n_frames)

    # Simple sinusoidal motion (jaw opening/closing)
    translations = np.zeros((n_frames, 3))
    translations[:, 0] = 0.001 * np.sin(t)  # x: small lateral
    translations[:, 2] = -0.015 * (1 - np.cos(t))  # z: mouth opening (~30mm max)

    # Identity rotations
    rotations = np.tile(np.eye(3), (n_frames, 1, 1))

    return TrajectoryData(
        translations=translations,
        rotations=rotations,
        sample_rate=100.0,
        num_frames=n_frames,
        name="test_trajectory",
    )


@pytest.fixture
def mock_hdf5_file(temp_dir):
    """Create a mock HDF5 trajectory file."""
    try:
        import h5py
    except ImportError:
        pytest.skip("h5py not installed")

    filepath = temp_dir / "test_trajectory.h5"
    n_frames = 50

    with h5py.File(filepath, "w") as f:
        grp = f.create_group("test_group")
        grp.create_dataset("translations", data=np.random.randn(n_frames, 3) * 10)  # mm
        grp.create_dataset("rotations", data=np.tile(np.eye(3), (n_frames, 1, 1)))
        grp.attrs["sample_rate"] = 100.0

    return filepath


# =============================================================================
# Helper Functions
# =============================================================================


def step_simulation(model, data, n_steps=100, ctrl=None):
    """Run simulation for n_steps with optional control."""
    for _ in range(n_steps):
        if ctrl is not None:
            data.ctrl[: len(ctrl)] = ctrl
        mujoco.mj_step(model, data)


def create_contacts(model, data):
    """Force contacts by moving mask into skin (for contact_model)."""
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "mask_z")
    if jnt_id >= 0:
        qpos_idx = model.jnt_qposadr[jnt_id]
        data.qpos[qpos_idx] = -0.04  # Push mask down into skin
        mujoco.mj_forward(model, data)
        for _ in range(10):
            mujoco.mj_step(model, data)


# =============================================================================
# Pytest Fixtures - Jaw Rigid Model (Muscle-driven)
# =============================================================================


@pytest.fixture(scope="module")
def jaw_rigid_model():
    """Load the anatomical jaw model with muscle actuators.

    This model includes:
    - 24 muscle actuators (Hill-type)
    - 5 TMJ DOFs
    - s_incisor_tip site for tracking

    Returns:
        MuJoCo model for the rigid jaw with muscles.
    """
    if not JAW_RIGID_MODEL_PATH.exists():
        pytest.skip(f"Jaw rigid model not found at {JAW_RIGID_MODEL_PATH}")

    return mujoco.MjModel.from_xml_path(str(JAW_RIGID_MODEL_PATH))


@pytest.fixture
def jaw_rigid_data(jaw_rigid_model):
    """Create fresh MjData for jaw rigid model tests."""
    data = mujoco.MjData(jaw_rigid_model)
    mujoco.mj_forward(jaw_rigid_model, data)
    return data


@pytest.fixture(scope="module")
def jaw_muscle_forces(jaw_rigid_model):
    """Extract max isometric forces from jaw model muscles.

    Returns:
        Array of max isometric forces (nu,).
    """
    from exoforge_control.inverse.force_distribution import extract_muscle_forces

    return extract_muscle_forces(jaw_rigid_model)


@pytest.fixture
def jaw_rigid_site_name():
    """Return the tracking site name for jaw rigid model."""
    return JAW_RIGID_SITE


# =============================================================================
# Pytest Fixtures - Synthetic Trajectories
# =============================================================================


@pytest.fixture
def synthetic_jaw_trajectory(jaw_rigid_model, jaw_rigid_data, jaw_rigid_site_name):
    """Generate synthetic jaw opening trajectory.

    Creates a small motion around the actual initial site position to ensure
    IK can converge.

    Returns:
        Dict with 'positions', 'timestamps', 'sample_rate'.
    """
    # Get actual site position from model
    site_id = mujoco.mj_name2id(
        jaw_rigid_model, mujoco.mjtObj.mjOBJ_SITE, jaw_rigid_site_name
    )
    rest_position = jaw_rigid_data.site_xpos[site_id].copy()

    # Trajectory parameters
    duration = 0.5  # seconds (short for testing)
    sample_rate = 100.0  # Hz
    num_frames = int(duration * sample_rate)

    # Time array
    timestamps = np.linspace(0, duration, num_frames)

    # Small motion that IK can achieve (within muscle capability)
    # Opening motion: small movement down (Z-)
    opening_amplitude = 0.003  # 3mm opening (small for reliable IK)

    # Sinusoidal motion (one cycle)
    phase = 2 * np.pi * timestamps / duration
    opening = opening_amplitude * np.sin(phase)

    positions = np.zeros((num_frames, 3))
    positions[:, 0] = rest_position[0]  # X (no forward motion)
    positions[:, 1] = rest_position[1]  # Y (no lateral motion)
    positions[:, 2] = rest_position[2] - opening  # Z (down when opening)

    return {
        "positions": positions,
        "timestamps": timestamps,
        "sample_rate": sample_rate,
    }


@pytest.fixture
def mock_trajectory_data(synthetic_jaw_trajectory):
    """Create TrajectoryData from synthetic trajectory.

    Returns:
        TrajectoryData instance.
    """
    from exoforge_evaluation.core.trajectory_loader import TrajectoryData

    traj = synthetic_jaw_trajectory
    return TrajectoryData(
        translations=traj["positions"],
        rotations=np.tile(np.eye(3), (len(traj["positions"]), 1, 1)),
        sample_rate=traj["sample_rate"],
        num_frames=len(traj["positions"]),
        name="synthetic_jaw_motion",
    )
