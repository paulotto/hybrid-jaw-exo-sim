#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportArgumentType=false
# pyright: reportAttributeAccessIssue=false

import mujoco

from exoforge_evaluation.core.flexcomp_data import FlexcompData, FlexFilter
from exoforge_evaluation.core.state_extractor import ForceType
from exoforge_evaluation.metrics.comfort_metrics import (
    ContactFilter,
    ContactForceMetric,
    ContactVisualizationMode,
)
from exoforge_evaluation.metrics.deformation_metrics import (
    DisplacementMode,
    ElementStrainMetric,
    ElementStressMetric,
    FlexcompDisplacementMetric,
    FlexcompModel,
    LengthUnit,
    ScalarFieldType,
    StrainUnit,
    StressUnit,
    VerificationFlags,
)
from exoforge_evaluation.scripts._repo_paths import mjcf_jaw
from exoforge_evaluation.visualization.metric_viewer import WireframeSource
from exoforge_evaluation.visualization.synced_simulation import (
    SyncedSimulation,
    VideoLayout,
)

MODEL_PATH = str(
    mjcf_jaw()
    / "biorob_2026"
    / "jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml"
)
FLEXCOMP_NAME = "jaw_exo_mask_flexcomp"
CONTACT_BODY_NAMES = [
    "exo_jaw_jaw_face_skin_rigid_coll_chin_geoms",
    "exo_jaw_jaw_face_skin_rigid_coll_cheek_neck_geoms",
]


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    flex_filter = FlexFilter.from_name(FLEXCOMP_NAME)
    flex_data = FlexcompData.from_filter(model, data, flex_filter)

    wireframes = [
        WireframeSource.from_flexcomp(flex_data),
        # WireframeSource.from_body(model, data, CONTACT_BODY_NAMES[0]),
        # WireframeSource.from_body(model, data, CONTACT_BODY_NAMES[1]),
    ]

    contact_metric = ContactForceMetric(
        model,
        data,
        source_filter=ContactFilter.from_body_names(
            CONTACT_BODY_NAMES, include_children=False
        ),
        target_filter=ContactFilter.from_flex_filter(flex_filter),
        flex_data=flex_data,
        visualization_mode=ContactVisualizationMode.MESH,
    )

    displacement_metric = FlexcompDisplacementMetric(
        flex_data, length_unit=LengthUnit.MILLIMETERS, mode=DisplacementMode.ABSOLUTE
    )
    strain_metric = ElementStrainMetric(
        flex_data,
        poisson_ratio=None,
        strain_unit=StrainUnit.DIMENSIONLESS,
        visualization_mode=ScalarFieldType.CELLS,
        verification_flags=VerificationFlags.NONE,
    )
    stress_metric = ElementStressMetric(
        flex_data,
        youngs_modulus=2e6,
        poisson_ratio=0.2,
        stress_unit=StressUnit.PASCAL,
        visualization_mode=ScalarFieldType.MESH,
        flexcomp_model=FlexcompModel.CONSTRAINT,
        verification_flags=VerificationFlags.FAST,
    )

    sim = SyncedSimulation(model, data, flex_data)
    # clim=(min, max) sets fixed color scale limits
    # Use None for auto-scaling based on current data
    # force_type can be ForceType.NORMAL, ForceType.TANGENT, or ForceType.TOTAL
    sim.add_metric(contact_metric, cmap="viridis", clim=None, wireframe_sources=wireframes, force_type=ForceType.TOTAL)
    # sim.add_metric(displacement_metric, clim=None)  # 0-5 mm
    # sim.add_metric(strain_metric, clim=None)  # 0-20% strain
    sim.add_metric(stress_metric, cmap="viridis", clim=None)  # 0-500 kPa
    sim.run(
        record_path="simulation.mp4",
        record_resolution=(1280, 720),
        record_layout=VideoLayout(mode="separate"),
    )  # Record during simulation
