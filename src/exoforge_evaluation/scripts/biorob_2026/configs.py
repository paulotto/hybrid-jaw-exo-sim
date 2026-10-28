# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""BioRob 2026 paper experiment configurations.

Six configs: two materials (3.9 MPa / ν=0.45 and 17.4 MPa / ν=0.46) × three
actuation modes (tendons+muscles default, muscles only, all actuators).

Paths are relative to the repository root (see ``_repo_paths`` /
``HYBRID_JAW_EXO_SIM_ROOT``).

Two views of the same configuration:

- :func:`get_pipeline_config` returns an explicit
  :class:`~exoforge_evaluation.pipeline.PipelineConfig` (preferred; supports
  swapping in another model / reference / output directory, e.g. for
  subject-specific exoskeleton models).
- :func:`get_config` returns the legacy dict of ``record_and_evaluate``
  module-variable overrides.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

from exoforge_evaluation.scripts._repo_paths import data_jaw, mjcf_jaw

logger = logging.getLogger(__name__)

ActuationMode = Literal["tendons_muscles", "only_muscle", "all_act"]

MUSCLE_LIST: list[str] = [
    "posterior_temporalis_left",
    "posterior_temporalis_right",
    "medial_temporalis_left",
    "medial_temporalis_right",
    "anterior_temporalis_left",
    "anterior_temporalis_right",
    "medial_pterygoid_left",
    "medial_pterygoid_right",
    "superior_lateral_pterygoid_left",
    "superior_lateral_pterygoid_right",
    "inferior_lateral_pterygoid_left",
    "inferior_lateral_pterygoid_right",
    "superficial_masseter_left",
    "superficial_masseter_right",
    "deep_masseter_left",
    "deep_masseter_right",
    "geniohyoid_left",
    "geniohyoid_right",
    "anterior_digastric_left",
    "anterior_digastric_right",
    "posterior_mylohyoid_left",
    "posterior_mylohyoid_right",
    "anterior_mylohyoid_left",
    "anterior_mylohyoid_right",
]

ACTUATOR_LIST: list[str] = [
    "motor_close_left",
    "motor_close_right",
    "motor_open_left",
    "motor_open_right",
]

BIOROB_METRICS: list[str] = [
    "tracking_error",
    "ik_achievable_tracking_error",
    "actuator_force",
    "contact_force",
    "pressure_distribution",
    "comfort_score",
    "edge_strain",
    "edge_stress",
    "element_strain",
    "element_stress",
    "deformation_energy",
    "simulation_stability",
]

#: Actuator groups for the "actuator_force_selected_<i>" metrics, as used for
#: the paper results (muscles with the "_" attach prefix of the exo model).
ACTUATOR_FORCE_SELECTED_ACTUATORS: list[list[str]] = [
    ["motor_close_left", "motor_close_right"],
    ["motor_open_left", "motor_open_right"],
    list(ACTUATOR_LIST),
    ["_" + m for m in MUSCLE_LIST],
]

# Config name → (material_key, actuation mode)
CONFIG_NAMES: dict[str, tuple[str, ActuationMode]] = {
    "3_9_MPa_0_45": ("3_9_MPa_0_45", "tendons_muscles"),
    "3_9_MPa_0_45_only_muscle": ("3_9_MPa_0_45", "only_muscle"),
    "3_9_MPa_0_45_all_act": ("3_9_MPa_0_45", "all_act"),
    "17_4_MPa_0_46": ("17_4_MPa_0_46", "tendons_muscles"),
    "17_4_MPa_0_46_only_muscle": ("17_4_MPa_0_46", "only_muscle"),
    "17_4_MPa_0_46_all_act": ("17_4_MPa_0_46", "all_act"),
}


def _actuator_names(mode: ActuationMode) -> Sequence[str]:
    if mode == "only_muscle":
        return list(MUSCLE_LIST)
    if mode == "all_act":
        return list(ACTUATOR_LIST) + ["_" + m for m in MUSCLE_LIST]
    return list(ACTUATOR_LIST)


def _reference_name(mode: ActuationMode) -> str:
    if mode == "only_muscle":
        return "jaw_ref_sub_skip_y_hinge_18_deg_ik_best.h5"
    if mode == "all_act":
        return "jaw_exo_ref_sub_skip_all_act_y_hinge_18_deg_ik_best.h5"
    return "jaw_exo_ref_sub_skip_y_hinge_18_deg_ik_best.h5"


def _output_suffix(material: str, mode: ActuationMode) -> str:
    base = f"jaw_exo_{material}"
    if mode == "only_muscle":
        return f"{base}_only_muscle"
    if mode == "all_act":
        return f"{base}_all_act"
    return base


def _material_params(material: str) -> dict[str, Any]:
    if material == "3_9_MPa_0_45":
        return {
            "model_xml": (
                "biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml"
            ),
            "PID_KP": 2.0e2,
            "PID_KI": 50.0,
            "PID_KD": 20.0,
            "STRESS_YOUNGS_MODULUS": 3.9e6,
            "STRESS_POISSON_RATIO": 0.45,
            "ENERGY_YOUNGS_MODULUS": 3.9e6,
            # Match BioRob scripts: record at 1 ms given model.opt.timestep=3e-5
            "RECORD_INTERVAL": 1.0e-3 / 3.0e-5,
        }
    if material == "17_4_MPa_0_46":
        return {
            "model_xml": (
                "biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_17_4_MPa_0_46.xml"
            ),
            "PID_KP": 5.0e2,
            "PID_KI": 70.0,
            "PID_KD": 20.0,
            "STRESS_YOUNGS_MODULUS": 17.4e6,
            "STRESS_POISSON_RATIO": 0.46,
            "ENERGY_YOUNGS_MODULUS": 17.4e6,
            "RECORD_INTERVAL": 100,
        }
    raise KeyError(f"Unknown material key: {material}")


def get_config(name: str) -> dict[str, Any]:
    """Build module-level overrides for ``record_and_evaluate``.

    Args:
        name: One of the keys in ``CONFIG_NAMES``.

    Returns:
        Dict of attribute names → values to apply onto the
        ``record_and_evaluate`` module before calling ``run_pipeline``.
    """
    if name not in CONFIG_NAMES:
        known = ", ".join(sorted(CONFIG_NAMES))
        raise KeyError(f"Unknown BioRob config {name!r}. Known: {known}")

    material, mode = CONFIG_NAMES[name]
    mat = _material_params(material)
    data = data_jaw()
    mjcf = mjcf_jaw()
    wo_flex = mjcf / "jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml"
    model_path = mjcf / mat["model_xml"]
    suffix = _output_suffix(material, mode)

    return {
        "MODEL_PATH": model_path,
        "IK_MODEL_PATH": wo_flex,
        "FK_MODEL_PATH": wo_flex,
        "REFERENCE_PATH": data / _reference_name(mode),
        "RECORDING_OUTPUT_PATH": data
        / "sim_recording"
        / f"simulation_recording_{suffix}.npz",
        "EVALUATION_OUTPUT_PATH": data
        / "evaluation_results"
        / f"evaluation_results_{suffix}.json",
        "TRAJECTORY_PATH": data / "jaw_motion_pm_sub.h5",
        "TRACKING_SITE": "_incisal_point",
        "ACTUATOR_NAMES": _actuator_names(mode),
        "PID_KP": mat["PID_KP"],
        "PID_KI": mat["PID_KI"],
        "PID_KD": mat["PID_KD"],
        "RECORD_INTERVAL": mat["RECORD_INTERVAL"],
        "STRESS_YOUNGS_MODULUS": mat["STRESS_YOUNGS_MODULUS"],
        "STRESS_POISSON_RATIO": mat["STRESS_POISSON_RATIO"],
        "ENERGY_YOUNGS_MODULUS": mat["ENERGY_YOUNGS_MODULUS"],
        "METRICS_TO_COMPUTE": list(BIOROB_METRICS),
        "ACTUATOR_FORCE_SELECTED_ACTUATORS": [
            list(g) for g in ACTUATOR_FORCE_SELECTED_ACTUATORS
        ],
        "DEFORMATION_FLEX_NAME": "jaw_exo_mask_flexcomp",
        # As recorded in the paper results (evaluation_config of the JSONs)
        "PRESSURE_FORCE_PERCENTILE_CAP": 95.0,
        # Headless by default; enable with CLI --visualize
        "VISUALIZE": False,
    }


def get_pipeline_config(
    name: str,
    *,
    model_path: Optional[Union[str, Path]] = None,
    reference_path: Optional[Union[str, Path]] = None,
    fk_model_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    **overrides: Any,
):
    """Build a BioRob paper configuration as an explicit ``PipelineConfig``.

    Without arguments this reproduces the paper run of ``name`` (same
    settings as ``python -m exoforge_evaluation.scripts.biorob_2026.run``).

    Args:
        name: One of the keys in ``CONFIG_NAMES``.
        model_path: Simulated model XML (default: the BioRob model). When
            given without ``fk_model_path``, IK/FK for the IK-achievable error
            use the simulated model itself rather than the generic BioRob
            flex-free model, since the geometry may differ.
        reference_path: Actuator-length reference H5 (default: paper
            reference of the actuation mode).
        fk_model_path: Flex-free model for IK/FK (sets both ik_model_path and
            fk_model_path).
        output_dir: Directory for the recording NPZ and results JSON (same
            file names as the paper run; default: ``data/jaw/...``).
        **overrides: Any other ``PipelineConfig`` field (lowercase names;
            legacy UPPERCASE module-variable names are accepted too).

    Returns:
        PipelineConfig for :func:`exoforge_evaluation.pipeline.run_pipeline`.
    """
    from exoforge_evaluation.pipeline import PipelineConfig

    legacy = get_config(name)
    fields = {f.name for f in dataclasses.fields(PipelineConfig)}
    kwargs: dict[str, Any] = {k.lower(): v for k, v in legacy.items()}
    # Module defaults of record_and_evaluate that differ from PipelineConfig's
    kwargs.setdefault("skip_recording_if_exists", True)
    kwargs.setdefault("verbose", True)

    if model_path is not None:
        kwargs["model_path"] = Path(model_path)
        if fk_model_path is None:
            logger.info(
                "Custom model_path without fk_model_path: IK/FK use the "
                "simulated model"
            )
            kwargs["ik_model_path"] = None
            kwargs["fk_model_path"] = None
    if fk_model_path is not None:
        kwargs["ik_model_path"] = Path(fk_model_path)
        kwargs["fk_model_path"] = Path(fk_model_path)
    if reference_path is not None:
        kwargs["reference_path"] = Path(reference_path)
    if output_dir is not None:
        out = Path(output_dir)
        kwargs["recording_output_path"] = out / Path(kwargs["recording_output_path"]).name
        kwargs["evaluation_output_path"] = (
            out / Path(kwargs["evaluation_output_path"]).name
        )

    for key, value in overrides.items():
        field_name = key.lower()
        if field_name not in fields:
            raise KeyError(f"Unknown PipelineConfig field: {key!r}")
        kwargs[field_name] = value

    return PipelineConfig(**kwargs)


def list_configs() -> list[str]:
    """Return sorted config names."""
    return sorted(CONFIG_NAMES)


# Eager snapshot for inspection / docs (paths resolved at import time).
CONFIGS: dict[str, dict[str, Any]] = {name: get_config(name) for name in CONFIG_NAMES}
