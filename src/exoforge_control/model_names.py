# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Prefix-tolerant MuJoCo name lookups.

The BioRob jaw models attach the anatomical jaw with ``prefix="_"``, so its
objects are called ``_incisal_point``, ``_tmj_hinge_x``,
``_posterior_temporalis_left``, … while the standalone jaw model (and older
reference files) use the bare names. Externally generated models may use
either convention.

All helpers here try the exact name first and then the other variant (with or
without a single leading ``_``), so existing exact-name lookups behave as
before.

Example:
    >>> site_id, site_name = find_incisal_site(model)
    >>> act_ids = resolve_actuator_ids(model, ["motor_close_left", "masseter_l"])

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from typing import Optional, Sequence

import mujoco

#: Prefix used when the jaw model is attached into the exoskeleton model.
ATTACH_PREFIX = "_"

#: Canonical (unprefixed) incisal tracking site name.
INCISAL_SITE_NAME = "incisal_point"

#: Canonical (unprefixed) TMJ joint names of the jaw model.
TMJ_JOINT_NAMES: tuple[str, ...] = (
    "tmj_slide_xz",
    "tmj_slide_y",
    "tmj_hinge_x",
    "tmj_hinge_y",
    "tmj_hinge_z",
)

_OBJ_LABELS = {
    mujoco.mjtObj.mjOBJ_SITE: "Site",
    mujoco.mjtObj.mjOBJ_JOINT: "Joint",
    mujoco.mjtObj.mjOBJ_ACTUATOR: "Actuator",
    mujoco.mjtObj.mjOBJ_BODY: "Body",
}


def name_variants(name: str) -> list[str]:
    """Return ``[name, other_variant]`` with/without the attach prefix."""
    if name.startswith(ATTACH_PREFIX):
        return [name, name[len(ATTACH_PREFIX) :]]
    return [name, ATTACH_PREFIX + name]


def find_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    """Find an object ID by name, accepting ``name`` or its ``_`` variant.

    Returns:
        The object ID, or -1 if neither variant exists.
    """
    for candidate in name_variants(name):
        obj_id = mujoco.mj_name2id(model, obj_type, candidate)
        if obj_id >= 0:
            return obj_id
    return -1


def find_name(
    model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str
) -> Optional[str]:
    """Return the name as spelled in the model, or None if not found."""
    obj_id = find_id(model, obj_type, name)
    if obj_id < 0:
        return None
    return mujoco.mj_id2name(model, obj_type, obj_id)


def require_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    """Like :func:`find_id` but raise ``ValueError`` if not found."""
    obj_id = find_id(model, obj_type, name)
    if obj_id < 0:
        label = _OBJ_LABELS.get(obj_type, "Object")
        tried = " or ".join(repr(v) for v in name_variants(name))
        raise ValueError(f"{label} {tried} not found in model")
    return obj_id


def resolve_site(model: mujoco.MjModel, name: str) -> tuple[int, str]:
    """Resolve a site name (prefix-tolerant) to ``(site_id, model_name)``."""
    site_id = require_id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    return site_id, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, site_id)


def find_incisal_site(model: mujoco.MjModel) -> Optional[tuple[int, str]]:
    """Find ``_incisal_point`` / ``incisal_point``; None if absent."""
    site_id = find_id(model, mujoco.mjtObj.mjOBJ_SITE, INCISAL_SITE_NAME)
    if site_id < 0:
        return None
    return site_id, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, site_id)


def find_tmj_joint_names(model: mujoco.MjModel) -> list[str]:
    """Return the TMJ joint names present in the model (``_tmj_*`` or ``tmj_*``)."""
    names = []
    for canonical in TMJ_JOINT_NAMES:
        name = find_name(model, mujoco.mjtObj.mjOBJ_JOINT, canonical)
        if name is not None:
            names.append(name)
    return names


def resolve_actuator_ids(model: mujoco.MjModel, names: Sequence[str]) -> list[int]:
    """Resolve actuator names (prefix-tolerant) to IDs, in the given order.

    Raises:
        ValueError: Listing every name that could not be resolved.
    """
    ids: list[int] = []
    missing: list[str] = []
    for name in names:
        aid = find_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0:
            missing.append(name)
        else:
            ids.append(aid)
    if missing:
        raise ValueError(
            f"Actuator(s) not found in model (also tried with/without "
            f"'{ATTACH_PREFIX}' prefix): {missing}"
        )
    return ids


__all__ = [
    "ATTACH_PREFIX",
    "INCISAL_SITE_NAME",
    "TMJ_JOINT_NAMES",
    "name_variants",
    "find_id",
    "find_name",
    "require_id",
    "resolve_site",
    "find_incisal_site",
    "find_tmj_joint_names",
    "resolve_actuator_ids",
]
