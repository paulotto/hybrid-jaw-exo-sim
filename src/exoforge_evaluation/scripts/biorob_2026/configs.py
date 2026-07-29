# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""BioRob 2026 paper experiment configurations.

Six configs: two materials (3.9 MPa / ν=0.45 and 17.4 MPa / ν=0.46) × three
actuation modes (tendons+muscles default, muscles only, all actuators).

Paths are relative to the repository root (see ``_repo_paths`` /
``HYBRID_JAW_EXO_SIM_ROOT``).
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

from exoforge_evaluation.scripts._repo_paths import data_jaw, mjcf_jaw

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
        "DEFORMATION_FLEX_NAME": "jaw_exo_mask_flexcomp",
        # Headless by default; enable with CLI --visualize
        "VISUALIZE": False,
    }


def list_configs() -> list[str]:
    """Return sorted config names."""
    return sorted(CONFIG_NAMES)


# Eager snapshot for inspection / docs (paths resolved at import time).
CONFIGS: dict[str, dict[str, Any]] = {name: get_config(name) for name in CONFIG_NAMES}
