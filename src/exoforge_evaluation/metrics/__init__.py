# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""Evaluation metrics for jaw exoskeleton.

Terminology Note (flexcomp vs flex)
-----------------------------------

In MuJoCo's MJCF format:

- **<flexcomp>**: High-level convenience element in source MJCF files that
  defines a deformable body with mesh file, material properties, etc.

- **<flex>**: Low-level compiled representation that MuJoCo's runtime API
  accesses. Names typically match the original flexcomp names.

This module provides:

- **FlexFilter** (alias: FlexBodyFilter): For selecting flex bodies in
  deformation metrics (FlexcompData, displacement, strain, stress, energy).

- **ContactFilter**: For selecting contacts in comfort metrics
  (ContactForceMetric, PressureDistributionMetric). Use
  ``ContactFilter.from_flexcomp_name()`` for clarity when filtering
  contacts involving flex bodies by their original MJCF names.

Both filter types work with compiled flex body names from ``model.flex_*``
arrays.
"""

from exoforge_evaluation.core.flexcomp_data import (
    FlexcompData,
    FlexcompInfo,
    FlexFilter,
    FlexFilterType,
)
from exoforge_evaluation.metrics.actuation_metrics import (
    ActuatorEfficiencyMetric,
    ActuatorFilter,
    ActuatorFilterType,
    ActuatorForceMetric,
    ActuatorPowerMetric,
)
from exoforge_evaluation.metrics.comfort_metrics import (
    ComfortScoreMetric,
    ContactFilter,
    ContactFilterType,
    ContactForceMetric,
    ContactInfo,
    ContactSource,
    ContactVisualizationMode,
    ForceAccumulationStrategy,
    PressureDistributionMetric,
)
from exoforge_evaluation.metrics.deformation_metrics import (
    DeformationEnergyMetric,
    DisplacementMode,
    EdgeStrainMetric,
    EdgeStressMetric,
    ElementStrainMetric,
    ElementStressMetric,
    EnergyUnit,
    FlexcompDisplacementMetric,
    LengthUnit,
    StrainUnit,
    StressUnit,
)
from exoforge_evaluation.metrics.kinematic_metrics import (
    IKAchievableTrackingErrorMetric,
    JawVelocityMetric,
    JointFilter,
    JointFilterType,
    ROMMetric,
    SiteFilter,
    TrackingErrorMetric,
)
from exoforge_evaluation.metrics.stability_metrics import (
    ConstraintViolationMetric,
    ContactStabilityMetric,
    SimulationStabilityMetric,
)

__all__ = [
    # Comfort metrics and contact filters
    "ContactForceMetric",
    "PressureDistributionMetric",
    "ComfortScoreMetric",
    "ContactInfo",
    "ContactSource",
    "ContactFilter",
    "ContactFilterType",
    "ContactVisualizationMode",
    "ForceAccumulationStrategy",
    # Deformation metrics
    "FlexcompDisplacementMetric",
    "EdgeStrainMetric",
    "EdgeStressMetric",
    "ElementStrainMetric",
    "ElementStressMetric",
    "DeformationEnergyMetric",
    # Flex body data and filters
    "FlexcompData",
    "FlexcompInfo",
    "FlexFilter",
    "FlexFilterType",
    # Unit enums
    "LengthUnit",
    "StrainUnit",
    "EnergyUnit",
    "StressUnit",
    "DisplacementMode",
    # Stability metrics
    "ConstraintViolationMetric",
    "SimulationStabilityMetric",
    "ContactStabilityMetric",
    # Kinematic metrics
    "ROMMetric",
    "TrackingErrorMetric",
    "IKAchievableTrackingErrorMetric",
    "JawVelocityMetric",
    "JointFilter",
    "JointFilterType",
    "SiteFilter",
    # Actuation metrics
    "ActuatorForceMetric",
    "ActuatorPowerMetric",
    "ActuatorEfficiencyMetric",
    "ActuatorFilter",
    "ActuatorFilterType",
]
