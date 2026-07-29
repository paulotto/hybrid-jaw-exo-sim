#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
"""
State Extractor - Extract MuJoCo Simulation State
==================================================

Extracts configurable state components from MuJoCo model/data for recording
during trajectory evaluation. Supports per-vertex contact data for flexcomp
heatmap generation.

Component Presets:
    DEFAULT_COMPONENTS: Core state for replay and basic metric computation
    FULL_REPLAY_COMPONENTS: Complete state to avoid any recomputation

Available Components:
    Core State (in DEFAULT_COMPONENTS):
        time: Simulation time (scalar)
        qpos: Joint positions (nq,) - input state
        qvel: Joint velocities (nv,) - input state
        qacc: Joint accelerations (nv,) - computed by forward dynamics
        ctrl: Control inputs (nu,) - input state
        act: Actuator activations (na,) - input state
        site_xpos: Site positions (nsite, 3) - computed by mj_kinematics
        flexvert_xpos: Deformed flexcomp vertex positions (nflexvert, 3)
        contacts_per_vertex: Sparse contact data for flexcomp heatmaps

    Extended State (in FULL_REPLAY_COMPONENTS):
        actuator_force: Actuator forces after gain/bias (nu,)
        actuator_velocity: Actuator velocities (nu,) - needed by ActuatorPowerMetric
        qfrc_actuator: Joint-space actuator forces (nv,)
        qfrc_bias: Coriolis + gravity forces (nv,)
        xfrc_applied: External forces applied to bodies (nbody, 6) - input state
        sensordata: Sensor readings (nsensordata,)

    Contact/Constraint State (in FULL_REPLAY_COMPONENTS, variable-length):
        ncon: Number of contacts (scalar) - for frame boundary reconstruction
        nefc: Number of constraint rows (scalar) - for frame boundary reconstruction
        efc_force: Constraint forces (nefc,) - needed by contact force metrics
        efc_pos: Constraint position errors (nefc,) - needed by ConstraintViolationMetric
        full_contacts: Full mjContact array (ncon,) - for ContactForceMetric, etc.

Fast Replay Support:
    When recording with FULL_REPLAY_COMPONENTS, SyncedPlayback can use
    "fast replay" mode which skips expensive MuJoCo recomputations.

    MuJoCo Forward Dynamics Pipeline (26 stages total):
        See: https://mujoco.readthedocs.io/en/stable/computation/index.html

        Stage 1:    Check positions/velocities for validity
        Stages 2-5: Position-dependent kinematics (mj_fwdKinematics)
            2. mj_kinematics: body/geom/site xpos/xmat, camlight
            3. mj_comPos: body inertias, joint axes in COM frames
            4. mj_flex: flex/deformable body quantities
            5. mj_tendon: tendon lengths and moment arms
        Stages 6-12: More position-dependent computations
            6-7. mj_makeM, mj_factorM: inertia matrix
            8-9. mj_collision, mj_makeConstraint: contacts, constraints
            10-11. mj_transmission, mj_projectConstraint: actuators, solver
            12. mj_sensorPos, mj_energyPos: position sensors
        Stages 13-18: Velocity-dependent computations (mj_fwdVelocity)
            13. Tendon/flex/actuator velocities
            14. mj_comVel: body velocities
            15. mj_passive: passive forces (spring-dampers, fluid)
            16. mj_sensorVel: velocity sensors
            17. mj_referenceConstraint: constraint reference accel
            18. mj_rne: Coriolis/centrifugal/gravitational (qfrc_bias)
        Stage 19: Control callback (mjcb_control)
        Stages 20-23: Force/acceleration computations
            20. mj_fwdActuation: actuator_force, qfrc_actuator, act dynamics
            21. mj_fwdAcceleration: qacc from non-constraint forces
            22. mj_fwdConstraint: constraint forces, final qacc
            23. mj_sensorAcc: force/acceleration sensors
        Stages 24-26: Validation and integration
            24. mj_checkAcc: check for divergence
            25. mj_compareFwdInv: optional forward/inverse comparison
            26. Integration: mj_Euler/mj_RungeKutta/mj_implicit

    Top-level API functions and their stages:
        mj_step:         Stages 1-26 (full simulation step)
        mj_forward:      Stages 2-23 (forward dynamics, no integration)
        mj_fwdPosition:  Stages 2-11 (all position-dependent)
        mj_fwdKinematics: Stages 2-5 (kinematics + COM + flex + tendon)
        mj_kinematics:   Stage 2 only (body/geom/site positions)

    Components enabling fast replay (skip recomputation):
        flexvert_xpos:     Skip mj_flex (stage 4) - MAJOR savings for soft bodies
        site_xpos:         Computed by mj_kinematics (stage 2), stored for safety
        qacc:              Skip stages 21-22 (mj_fwdAcceleration, mj_fwdConstraint)
        actuator_force:    Skip stage 20 (mj_fwdActuation)
        qfrc_actuator:     Skip stage 20 (mj_fwdActuation)
        qfrc_bias:         Skip stage 18 (mj_rne)
        sensordata:        Skip stages 12, 16, 23 (all sensor computations)

    Fast replay uses mj_kinematics (stage 2 only) then directly assigns
    stored computed quantities, avoiding expensive flex/collision/constraint
    computations that would otherwise be triggered by mj_fwdKinematics or
    higher-level functions.

Contact Data Structure:
    MuJoCo stores contact-vertex relationships in mjContact:
    - contact.flex[2]: Flex IDs for each contacting body (-1 if not flex)
    - contact.elem[2]: Element indices within flex
    - contact.vert[2]: Vertex indices within flex (for vertex-level contacts)
    - contact.efc_address: Index into efc_force for contact force

Usage:
    from exoforge_evaluation.core.state_extractor import (
        extract_state,
        DEFAULT_COMPONENTS,
        FULL_REPLAY_COMPONENTS,
    )

    state = extract_state(model, data)  # Default components
    state = extract_state(model, data, FULL_REPLAY_COMPONENTS)  # Full replay
    state = extract_state(model, data, ["qpos", "ctrl", "qacc"])  # Custom

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional, Sequence

import mujoco
import numpy as np

# Storage format version (increment when format changes)
FORMAT_VERSION = 1

# Type alias for precision options
Precision = Literal["float32", "float64"]
DEFAULT_PRECISION: Precision = "float32"  # Most storage-efficient


class ForceType(Enum):
    """Contact force component types for extraction and analysis.

    NORMAL: Normal force component (perpendicular to contact surface)
    TANGENT: Tangential friction force component (parallel to surface)
    TOTAL: Full 3D force vector (normal + tangent)
    MAGNITUDE: Scalar force magnitude (norm of total force)
    """

    NORMAL = "normal"
    TANGENT = "tangent"
    TOTAL = "total"
    MAGNITUDE = "magnitude"


def _get_contact_dtype(precision: Precision = DEFAULT_PRECISION) -> np.dtype:
    """Get structured dtype for contact storage.

    Args:
        precision: Float precision ("float32" or "float64").

    Returns:
        NumPy structured dtype for efficient contact storage.
        Fields: flex_id (int16), vert_idx (int32), position (3,),
                normal_force (3,), tangent_force (3,)
    """
    float_dtype = np.float32 if precision == "float32" else np.float64
    return np.dtype(
        [
            ("flex_id", np.int16),
            ("vert_idx", np.int32),
            ("position", float_dtype, (3,)),
            ("normal_force", float_dtype, (3,)),
            ("tangent_force", float_dtype, (3,)),
        ]
    )


# Default contact dtype (42 bytes per contact with float32)
CONTACT_DTYPE = _get_contact_dtype(DEFAULT_PRECISION)


def _get_full_contact_dtype(precision: Precision = DEFAULT_PRECISION) -> np.dtype:
    """Get structured dtype for full contact array storage.

    Stores all mjContact fields needed by contact-based metrics (ContactForceMetric,
    PressureDistributionMetric, ComfortScoreMetric, ContactStabilityMetric).

    Args:
        precision: Float precision ("float32" or "float64").

    Returns:
        NumPy structured dtype with fields:
        - geom (2,): Geom IDs for contact pair
        - flex (2,): Flex IDs (-1 if not flex)
        - elem (2,): Element indices within flex
        - vert (2,): Vertex indices within flex
        - pos (3,): Contact position in world frame
        - frame (9,): Contact frame [normal, tangent1, tangent2] columns
        - dist: Contact distance/penetration
        - efc_address: Index into efc_force array
        - dim: Contact dimension (1=frictionless, 3=pyramidal, etc.)
        - normal_force (3,): Normal force vector in world frame
        - tangent_force (3,): Tangent (friction) force vector in world frame
    """
    float_dtype = np.float32 if precision == "float32" else np.float64
    return np.dtype(
        [
            ("geom", np.int32, (2,)),
            ("flex", np.int32, (2,)),
            ("elem", np.int32, (2,)),
            ("vert", np.int32, (2,)),
            ("pos", float_dtype, (3,)),
            ("frame", float_dtype, (9,)),
            ("dist", float_dtype),
            ("efc_address", np.int32),
            ("dim", np.int32),
            ("normal_force", float_dtype, (3,)),
            ("tangent_force", float_dtype, (3,)),
        ]
    )


# Full contact dtype (~100 bytes per contact with float32)
FULL_CONTACT_DTYPE = _get_full_contact_dtype(DEFAULT_PRECISION)


# Default components to extract (core state for replay and metrics)
DEFAULT_COMPONENTS = [
    "time",
    "qpos",
    "qvel",
    "qacc",
    "ctrl",
    "act",
    "site_xpos",
    "flexvert_xpos",
    "contacts_per_vertex",
]

# Full replay components (complete state for pure visual replay and all metrics)
# Includes ALL computed quantities to enable zero-computation playback.
# When recording with these components, playback can skip ALL mj_* calls
# (including mj_kinematics) by directly assigning stored visual transforms.
FULL_REPLAY_COMPONENTS = [
    *DEFAULT_COMPONENTS,
    # Actuation state
    "actuator_force",
    "actuator_velocity",  # Needed by ActuatorPowerMetric (power = force × velocity)
    "qfrc_actuator",
    "qfrc_bias",
    "xfrc_applied",
    "sensordata",
    # Contact/constraint state (variable-length, stored with frame boundaries)
    "ncon",  # Number of contacts per frame
    "nefc",  # Number of constraint rows per frame
    "efc_force",  # Constraint forces (nefc,) - variable length
    "efc_pos",  # Constraint position errors (nefc,) - variable length
    "full_contacts",  # Full contact array serialization for metrics
    # =========================================================================
    # PURE VISUAL REPLAY COMPONENTS
    # These fields enable zero-computation playback by storing all position-
    # dependent visual transforms from mjData. With these, playback can skip
    # ALL mj_* calls (including mj_kinematics) and directly assign transforms.
    # =========================================================================
    # Body transforms (computed by mj_kinematics, stage 2)
    "xpos",  # Cartesian position of body frame (nbody x 3)
    "xquat",  # Cartesian orientation of body frame as quaternion (nbody x 4)
    "xmat",  # Cartesian orientation of body frame as 3x3 matrix (nbody x 9)
    "xipos",  # Cartesian position of body center of mass (nbody x 3)
    "ximat",  # Cartesian orientation of body inertia (nbody x 9)
    # Joint visualization (computed by mj_kinematics, stage 2)
    "xanchor",  # Cartesian position of joint anchor (njnt x 3)
    "xaxis",  # Cartesian joint axis (njnt x 3)
    # Geom transforms (computed by mj_kinematics, stage 2)
    "geom_xpos",  # Cartesian geom position (ngeom x 3)
    "geom_xmat",  # Cartesian geom orientation (ngeom x 9)
    # Site transforms (site_xpos already in DEFAULT_COMPONENTS)
    "site_xmat",  # Cartesian site orientation (nsite x 9)
    # Camera transforms (computed by mj_kinematics, stage 2)
    "cam_xpos",  # Cartesian camera position (ncam x 3)
    "cam_xmat",  # Cartesian camera orientation (ncam x 9)
    # Light transforms (computed by mj_kinematics, stage 2)
    "light_xpos",  # Cartesian light position (nlight x 3)
    "light_xdir",  # Cartesian light direction (nlight x 3)
    # Subtree center of mass (computed by mj_comPos, stage 3)
    "subtree_com",  # Center of mass of each subtree (nbody x 3)
    # Tendon visualization (computed by mj_tendon, stage 5)
    "ten_length",  # Tendon lengths (ntendon x 1)
    "ten_wrapadr",  # Start address of tendon's path (ntendon x 1) - int
    "ten_wrapnum",  # Number of wrap points in path (ntendon x 1) - int
    "wrap_xpos",  # Cartesian 3D points in all paths (nwrap x 6)
]

# Tracking components for PID-controlled simulation recording
# Minimal state needed for tracking analysis and visualization
TRACKING_COMPONENTS = [
    "time",
    "qpos",
    "qvel",
    "ctrl",
    "act",
    "site_xpos",
    "flexvert_xpos",
    "contacts_per_vertex",  # For comfort metrics (contact forces on soft bodies)
]

# Evaluation components for comprehensive metric computation
# Superset of TRACKING_COMPONENTS with additional data for all metric categories
EVALUATION_COMPONENTS = [
    *TRACKING_COMPONENTS,
    "qacc",  # For kinematic metrics (acceleration-based analysis)
    "actuator_force",  # For actuation metrics (force analysis)
    "actuator_velocity",  # For actuation metrics (power = force × velocity)
    "ncon",  # Contact count per frame
    "nefc",  # Constraint count per frame
    "efc_force",  # Constraint forces (for contact force metrics)
    "efc_pos",  # Constraint position errors (for stability metrics)
    "full_contacts",  # Full contact data for comfort/stability metrics
]


def extract_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    components: Optional[Sequence[str]] = None,
    precision: Precision = DEFAULT_PRECISION,
    high_precision_components: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Extract state components from MuJoCo simulation.

    Args:
        model: MuJoCo model.
        data: MuJoCo data (current simulation state).
        components: List of component names to extract. If None, uses DEFAULT_COMPONENTS.
        precision: Default precision for float arrays ("float32" or "float64").
        high_precision_components: Component names that should use float64 regardless
            of default precision. Useful for control-critical data like qpos.

    Returns:
        Dictionary mapping component names to their values.
        Arrays are copied to avoid reference issues.

    Raises:
        ValueError: If unknown component name is requested.
    """
    if components is None:
        components = DEFAULT_COMPONENTS
    if high_precision_components is None:
        high_precision_components = set()

    def get_dtype(component: str) -> type[np.floating]:
        """Get dtype for a component based on precision settings."""
        if component in high_precision_components:
            return np.float64
        return np.float32 if precision == "float32" else np.float64

    state: dict[str, Any] = {}

    for component in components:
        dtype = get_dtype(component)

        if component == "time":
            state["time"] = dtype(data.time)

        elif component == "qpos":
            state["qpos"] = data.qpos.astype(dtype, copy=True)

        elif component == "qvel":
            state["qvel"] = data.qvel.astype(dtype, copy=True)

        elif component == "qacc":
            state["qacc"] = data.qacc.astype(dtype, copy=True)

        elif component == "ctrl":
            if model.nu > 0:
                state["ctrl"] = data.ctrl.astype(dtype, copy=True)
            else:
                state["ctrl"] = np.array([], dtype=dtype)

        elif component == "act":
            if model.na > 0:
                state["act"] = data.act.astype(dtype, copy=True)
            else:
                state["act"] = np.array([], dtype=dtype)

        elif component == "site_xpos":
            if model.nsite > 0:
                state["site_xpos"] = data.site_xpos.astype(dtype, copy=True)
            else:
                state["site_xpos"] = np.array([], dtype=dtype).reshape(0, 3)

        elif component == "flexvert_xpos":
            if model.nflexvert > 0:
                state["flexvert_xpos"] = data.flexvert_xpos.astype(dtype, copy=True)
            else:
                state["flexvert_xpos"] = np.array([], dtype=dtype).reshape(0, 3)

        elif component == "contacts_per_vertex":
            state["contacts_per_vertex"] = _extract_contacts_per_vertex(
                model, data, precision=precision
            )

        elif component == "actuator_force":
            if model.nu > 0:
                state["actuator_force"] = data.actuator_force.astype(dtype, copy=True)
            else:
                state["actuator_force"] = np.array([], dtype=dtype)

        elif component == "qfrc_actuator":
            state["qfrc_actuator"] = data.qfrc_actuator.astype(dtype, copy=True)

        elif component == "qfrc_bias":
            state["qfrc_bias"] = data.qfrc_bias.astype(dtype, copy=True)

        elif component == "xfrc_applied":
            if model.nbody > 0:
                state["xfrc_applied"] = data.xfrc_applied.astype(dtype, copy=True)
            else:
                state["xfrc_applied"] = np.array([], dtype=dtype).reshape(0, 6)

        elif component == "sensordata":
            if model.nsensordata > 0:
                state["sensordata"] = data.sensordata.astype(dtype, copy=True)
            else:
                state["sensordata"] = np.array([], dtype=dtype)

        elif component == "actuator_velocity":
            if model.nu > 0:
                state["actuator_velocity"] = data.actuator_velocity.astype(
                    dtype, copy=True
                )
            else:
                state["actuator_velocity"] = np.array([], dtype=dtype)

        elif component == "ncon":
            # Number of contacts (scalar, stored as int)
            state["ncon"] = int(data.ncon)

        elif component == "nefc":
            # Number of constraint rows (scalar, stored as int)
            state["nefc"] = int(data.nefc)

        elif component == "efc_force":
            # Constraint forces (variable length: nefc)
            nefc = data.nefc
            if nefc > 0:
                state["efc_force"] = data.efc_force[:nefc].astype(dtype, copy=True)
            else:
                state["efc_force"] = np.array([], dtype=dtype)

        elif component == "efc_pos":
            # Constraint position errors (variable length: nefc)
            nefc = data.nefc
            if nefc > 0:
                state["efc_pos"] = data.efc_pos[:nefc].astype(dtype, copy=True)
            else:
                state["efc_pos"] = np.array([], dtype=dtype)

        elif component == "full_contacts":
            # Full contact array for metrics (variable length: ncon)
            state["full_contacts"] = _extract_full_contacts(
                model, data, precision=precision
            )

        # =====================================================================
        # PURE VISUAL REPLAY COMPONENTS
        # =====================================================================

        # Body transforms (computed by mj_kinematics, stage 2)
        elif component == "xpos":
            if model.nbody > 0:
                state["xpos"] = data.xpos.astype(dtype, copy=True)
            else:
                state["xpos"] = np.array([], dtype=dtype).reshape(0, 3)

        elif component == "xquat":
            if model.nbody > 0:
                state["xquat"] = data.xquat.astype(dtype, copy=True)
            else:
                state["xquat"] = np.array([], dtype=dtype).reshape(0, 4)

        elif component == "xmat":
            if model.nbody > 0:
                state["xmat"] = data.xmat.astype(dtype, copy=True)
            else:
                state["xmat"] = np.array([], dtype=dtype).reshape(0, 9)

        elif component == "xipos":
            if model.nbody > 0:
                state["xipos"] = data.xipos.astype(dtype, copy=True)
            else:
                state["xipos"] = np.array([], dtype=dtype).reshape(0, 3)

        elif component == "ximat":
            if model.nbody > 0:
                state["ximat"] = data.ximat.astype(dtype, copy=True)
            else:
                state["ximat"] = np.array([], dtype=dtype).reshape(0, 9)

        # Joint visualization (computed by mj_kinematics, stage 2)
        elif component == "xanchor":
            if model.njnt > 0:
                state["xanchor"] = data.xanchor.astype(dtype, copy=True)
            else:
                state["xanchor"] = np.array([], dtype=dtype).reshape(0, 3)

        elif component == "xaxis":
            if model.njnt > 0:
                state["xaxis"] = data.xaxis.astype(dtype, copy=True)
            else:
                state["xaxis"] = np.array([], dtype=dtype).reshape(0, 3)

        # Geom transforms (computed by mj_kinematics, stage 2)
        elif component == "geom_xpos":
            if model.ngeom > 0:
                state["geom_xpos"] = data.geom_xpos.astype(dtype, copy=True)
            else:
                state["geom_xpos"] = np.array([], dtype=dtype).reshape(0, 3)

        elif component == "geom_xmat":
            if model.ngeom > 0:
                state["geom_xmat"] = data.geom_xmat.astype(dtype, copy=True)
            else:
                state["geom_xmat"] = np.array([], dtype=dtype).reshape(0, 9)

        # Site orientation (site_xpos already handled above)
        elif component == "site_xmat":
            if model.nsite > 0:
                state["site_xmat"] = data.site_xmat.astype(dtype, copy=True)
            else:
                state["site_xmat"] = np.array([], dtype=dtype).reshape(0, 9)

        # Camera transforms (computed by mj_kinematics, stage 2)
        elif component == "cam_xpos":
            if model.ncam > 0:
                state["cam_xpos"] = data.cam_xpos.astype(dtype, copy=True)
            else:
                state["cam_xpos"] = np.array([], dtype=dtype).reshape(0, 3)

        elif component == "cam_xmat":
            if model.ncam > 0:
                state["cam_xmat"] = data.cam_xmat.astype(dtype, copy=True)
            else:
                state["cam_xmat"] = np.array([], dtype=dtype).reshape(0, 9)

        # Light transforms (computed by mj_kinematics, stage 2)
        elif component == "light_xpos":
            if model.nlight > 0:
                state["light_xpos"] = data.light_xpos.astype(dtype, copy=True)
            else:
                state["light_xpos"] = np.array([], dtype=dtype).reshape(0, 3)

        elif component == "light_xdir":
            if model.nlight > 0:
                state["light_xdir"] = data.light_xdir.astype(dtype, copy=True)
            else:
                state["light_xdir"] = np.array([], dtype=dtype).reshape(0, 3)

        # Subtree center of mass (computed by mj_comPos, stage 3)
        elif component == "subtree_com":
            if model.nbody > 0:
                state["subtree_com"] = data.subtree_com.astype(dtype, copy=True)
            else:
                state["subtree_com"] = np.array([], dtype=dtype).reshape(0, 3)

        # Tendon visualization (computed by mj_tendon, stage 5)
        elif component == "ten_length":
            if model.ntendon > 0:
                state["ten_length"] = data.ten_length.astype(dtype, copy=True)
            else:
                state["ten_length"] = np.array([], dtype=dtype)

        elif component == "ten_wrapadr":
            if model.ntendon > 0:
                state["ten_wrapadr"] = data.ten_wrapadr.copy()
            else:
                state["ten_wrapadr"] = np.array([], dtype=np.int32)

        elif component == "ten_wrapnum":
            if model.ntendon > 0:
                state["ten_wrapnum"] = data.ten_wrapnum.copy()
            else:
                state["ten_wrapnum"] = np.array([], dtype=np.int32)

        elif component == "wrap_xpos":
            if model.nwrap > 0:
                state["wrap_xpos"] = data.wrap_xpos.astype(dtype, copy=True)
            else:
                state["wrap_xpos"] = np.array([], dtype=dtype).reshape(0, 6)

        else:
            raise ValueError(f"Unknown state component: {component}")

    return state


def _extract_contacts_per_vertex(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    precision: Precision = DEFAULT_PRECISION,
) -> np.ndarray:
    """Extract per-vertex contact forces from flexcomp contacts.

    MuJoCo's mjContact struct stores:
    - flex[2]: Flex body IDs (-1 if not flex)
    - elem[2]: Element indices within flex
    - vert[2]: Vertex indices within flex (for vertex contacts)
    - efc_address: Index into efc_force for force magnitude
    - frame: (9,) rotation matrix [normal, tangent1, tangent2] as columns
    - pos: (3,) contact position in world frame

    Force extraction from efc_force:
    - efc_force[efc_address]: Normal force magnitude
    - efc_force[efc_address+1]: Friction force along tangent1
    - efc_force[efc_address+2]: Friction force along tangent2

    Args:
        model: MuJoCo model.
        data: MuJoCo data with current contacts.
        precision: Float precision for force vectors.

    Returns:
        Structured array with dtype from _get_contact_dtype().
        Fields: flex_id, vert_idx, position, normal_force, tangent_force.
        Empty array if no flexcomp contacts.
    """
    contact_dtype = _get_contact_dtype(precision)

    # No flexcomps in model
    if model.nflex == 0:
        return np.array([], dtype=contact_dtype)

    n_contacts = data.ncon
    if n_contacts == 0:
        return np.array([], dtype=contact_dtype)

    # Collect contacts in list first (unknown count due to flex filtering)
    contact_list: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []

    for i in range(n_contacts):
        contact = data.contact[i]

        # Get force magnitude from constraint force
        efc_address = contact.efc_address
        if efc_address < 0:
            # Contact not active in constraint solver
            continue

        # Contact frame: columns are normal, tangent1, tangent2
        # contact.frame is (9,) flattened row-major
        frame = contact.frame.reshape(3, 3)
        normal_dir = frame[:, 0]  # First column is contact normal
        tangent1_dir = frame[:, 1]  # Second column is tangent1
        tangent2_dir = frame[:, 2]  # Third column is tangent2

        # Normal force (first component of efc_force for this contact)
        normal_magnitude = data.efc_force[efc_address]
        normal_force = normal_magnitude * normal_dir

        # Friction forces (subsequent components, if contact has friction)
        tangent_force = np.zeros(3, dtype=np.float64)
        dim = contact.dim
        if dim > 1 and efc_address + 1 < len(data.efc_force):
            friction1 = data.efc_force[efc_address + 1]
            tangent_force += friction1 * tangent1_dir
        if dim > 2 and efc_address + 2 < len(data.efc_force):
            friction2 = data.efc_force[efc_address + 2]
            tangent_force += friction2 * tangent2_dir

        # Contact position in world frame
        position = contact.pos.copy()

        # Check both sides of contact for flex involvement
        # contact.flex is (2,) array: flex IDs for geom1 and geom2 sides
        # -1 means that side is not a flexcomp
        for side in range(2):
            flex_id = contact.flex[side]
            if flex_id >= 0:
                # This side is a flexcomp
                # Get vertex index (contact.vert stores per-side vertex indices)
                vert_idx = contact.vert[side]
                if vert_idx >= 0:
                    # Valid vertex contact
                    contact_list.append(
                        (flex_id, vert_idx, position, normal_force, tangent_force)
                    )

    # Convert to structured array
    if not contact_list:
        return np.array([], dtype=contact_dtype)

    result = np.empty(len(contact_list), dtype=contact_dtype)
    for idx, (fid, vid, pos, nf, tf) in enumerate(contact_list):
        result[idx]["flex_id"] = fid
        result[idx]["vert_idx"] = vid
        result[idx]["position"] = pos
        result[idx]["normal_force"] = nf
        result[idx]["tangent_force"] = tf

    return result


def _extract_full_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    precision: Precision = DEFAULT_PRECISION,
) -> np.ndarray:
    """Extract full contact array for metrics that need raw contact data.

    Stores all mjContact fields needed by:
    - ContactForceMetric: Uses normal_force, tangent_force (pre-computed)
    - PressureDistributionMetric: Uses pos, geom for region assignment
    - ComfortScoreMetric: Delegates to above metrics
    - ContactStabilityMetric: Uses contact count and positions

    Contact forces are computed via mj_contactForce during recording and
    transformed to world frame, eliminating the need for mj_forward during
    evaluation.

    Args:
        model: MuJoCo model.
        data: MuJoCo data with current contacts.
        precision: Float precision for position/frame arrays.

    Returns:
        Structured array with dtype from _get_full_contact_dtype().
        Empty array if no contacts.
    """
    contact_dtype = _get_full_contact_dtype(precision)
    ncon = data.ncon

    if ncon == 0:
        return np.array([], dtype=contact_dtype)

    result = np.empty(ncon, dtype=contact_dtype)
    contact_force = np.zeros(6)  # Reusable buffer for mj_contactForce

    for i in range(ncon):
        contact = data.contact[i]
        result[i]["geom"] = contact.geom
        result[i]["flex"] = contact.flex
        result[i]["elem"] = contact.elem
        result[i]["vert"] = contact.vert
        result[i]["pos"] = contact.pos
        result[i]["frame"] = contact.frame
        result[i]["dist"] = contact.dist
        result[i]["efc_address"] = contact.efc_address
        result[i]["dim"] = contact.dim

        # Compute and store contact forces in world frame
        # mj_contactForce returns [normal, tangent1, tangent2, torque1, torque2, torque3]
        # in contact frame coordinates
        efc_start = contact.efc_address
        if efc_start >= 0:
            mujoco.mj_contactForce(model, data, i, contact_force)
            # Transform to world frame using contact frame axes
            normal_dir = contact.frame[0:3]
            tangent1_dir = contact.frame[3:6]
            tangent2_dir = contact.frame[6:9]
            # Normal force vector in world frame
            result[i]["normal_force"] = contact_force[0] * normal_dir
            # Tangent force vector in world frame
            result[i]["tangent_force"] = (
                contact_force[1] * tangent1_dir + contact_force[2] * tangent2_dir
            )
        else:
            result[i]["normal_force"] = np.zeros(3)
            result[i]["tangent_force"] = np.zeros(3)

    return result


def get_component_shapes(
    model: mujoco.MjModel,
    components: Optional[Sequence[str]] = None,
) -> dict[str, tuple[int, ...]]:
    """Get expected shapes for state components.

    Useful for pre-allocating storage or validating recorded data.

    Args:
        model: MuJoCo model.
        components: Components to get shapes for. If None, uses DEFAULT_COMPONENTS.

    Returns:
        Dictionary mapping component names to their shapes.
        "contacts_per_vertex" returns (-1,) since it's variable-length.
    """
    if components is None:
        components = DEFAULT_COMPONENTS

    shapes: dict[str, tuple[int, ...]] = {}

    for component in components:
        if component == "time":
            shapes["time"] = ()
        elif component == "qpos":
            shapes["qpos"] = (model.nq,)
        elif component == "qvel":
            shapes["qvel"] = (model.nv,)
        elif component == "qacc":
            shapes["qacc"] = (model.nv,)
        elif component == "ctrl":
            shapes["ctrl"] = (model.nu,)
        elif component == "act":
            shapes["act"] = (model.na,)
        elif component == "site_xpos":
            shapes["site_xpos"] = (model.nsite, 3)
        elif component == "flexvert_xpos":
            shapes["flexvert_xpos"] = (model.nflexvert, 3)
        elif component == "contacts_per_vertex":
            shapes["contacts_per_vertex"] = (-1,)  # Variable length
        elif component == "actuator_force":
            shapes["actuator_force"] = (model.nu,)
        elif component == "actuator_velocity":
            shapes["actuator_velocity"] = (model.nu,)
        elif component == "qfrc_actuator":
            shapes["qfrc_actuator"] = (model.nv,)
        elif component == "qfrc_bias":
            shapes["qfrc_bias"] = (model.nv,)
        elif component == "xfrc_applied":
            shapes["xfrc_applied"] = (model.nbody, 6)
        elif component == "sensordata":
            shapes["sensordata"] = (model.nsensordata,)
        elif component == "ncon":
            shapes["ncon"] = ()  # Scalar
        elif component == "nefc":
            shapes["nefc"] = ()  # Scalar
        elif component == "efc_force":
            shapes["efc_force"] = (-1,)  # Variable length (nefc)
        elif component == "efc_pos":
            shapes["efc_pos"] = (-1,)  # Variable length (nefc)
        elif component == "full_contacts":
            shapes["full_contacts"] = (-1,)  # Variable length (ncon)

        # Pure visual replay components
        elif component == "xpos":
            shapes["xpos"] = (model.nbody, 3)
        elif component == "xquat":
            shapes["xquat"] = (model.nbody, 4)
        elif component == "xmat":
            shapes["xmat"] = (model.nbody, 9)
        elif component == "xipos":
            shapes["xipos"] = (model.nbody, 3)
        elif component == "ximat":
            shapes["ximat"] = (model.nbody, 9)
        elif component == "xanchor":
            shapes["xanchor"] = (model.njnt, 3)
        elif component == "xaxis":
            shapes["xaxis"] = (model.njnt, 3)
        elif component == "geom_xpos":
            shapes["geom_xpos"] = (model.ngeom, 3)
        elif component == "geom_xmat":
            shapes["geom_xmat"] = (model.ngeom, 9)
        elif component == "site_xmat":
            shapes["site_xmat"] = (model.nsite, 9)
        elif component == "cam_xpos":
            shapes["cam_xpos"] = (model.ncam, 3)
        elif component == "cam_xmat":
            shapes["cam_xmat"] = (model.ncam, 9)
        elif component == "light_xpos":
            shapes["light_xpos"] = (model.nlight, 3)
        elif component == "light_xdir":
            shapes["light_xdir"] = (model.nlight, 3)
        elif component == "subtree_com":
            shapes["subtree_com"] = (model.nbody, 3)
        elif component == "ten_length":
            shapes["ten_length"] = (model.ntendon,)
        elif component == "ten_wrapadr":
            shapes["ten_wrapadr"] = (model.ntendon,)
        elif component == "ten_wrapnum":
            shapes["ten_wrapnum"] = (model.ntendon,)
        elif component == "wrap_xpos":
            shapes["wrap_xpos"] = (model.nwrap, 6)

        else:
            raise ValueError(f"Unknown state component: {component}")

    return shapes
