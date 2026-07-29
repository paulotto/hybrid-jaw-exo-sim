#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Deformation and Strain Metrics for Flex Body Evaluation
=========================================================

Analyzes deformation behavior of MuJoCo flex bodies (deformable meshes)
used in exoskeleton mask simulation. Essential for evaluating mask
conformability and structural integrity.

Terminology Note (flexcomp vs flex)
-----------------------------------

In MuJoCo's MJCF format:

- **<flexcomp>**: High-level convenience element in source MJCF files that
  defines a deformable body with mesh file, material properties, pin
  constraints, etc.

- **<flex>**: Low-level compiled representation containing explicit vertex
  arrays, edge lists, and element connectivity. This is what MuJoCo's
  runtime API (``mjOBJ_FLEX``) accesses.

This module operates on **compiled flex data** via the MuJoCo API. Class
and variable names use "flexcomp" to align with user-facing MJCF terminology,
but internally all data comes from ``model.flex_*`` and ``data.flexvert_*``
arrays.

Unit System Assumptions:
    This module assumes MuJoCo model positions are in **meters (SI units)**.
    If your model uses different units (e.g., millimeters), the following
    quantities will be affected:

    - **Displacements**: LengthUnit conversion assumes meter input. For mm
      models, use LengthUnit.METERS to get native mm values directly.
    - **Total energy**: Computed as energy_density × volume. If positions
      are in mm, volumes are in mm³, so reported energy is scaled by 1e-9.
      Multiply by 1e-9 to get correct Joules.
    - **Strain/Stress**: Unit-independent (strain is dimensionless, stress
      derived from user-provided Young's modulus in Pa).
    - **Energy density**: Always in J/m³ = Pa (unit-independent).

Architecture:
    All metrics use FlexcompData for shared, efficient access to compiled
    flex data. All metrics implement VisualizableMetric protocol for generic
    visualization.

Modular Filter System:
    FlexFilter: Flexible flex body selection for arbitrary models
        - FlexFilterType.NAME: Filter by exact flex name
        - FlexFilterType.PREFIX: Filter by name prefix
        - FlexFilterType.ALL: Match all flex bodies in model

    Factory methods:
        - FlexFilter.from_name("jaw_exo_mask_flexcomp")  # Original flexcomp name
        - FlexFilter.from_prefix("mask_flex_")
        - FlexFilter.all()

Metrics Provided:
    FlexcompDisplacementMetric: Vertex displacement from rest position
        - Reports: max/mean/median/p95 displacement in mm
        - Implements VisualizableMetric for heatmap visualization

    EdgeStrainMetric: Engineering strain along mesh edges
        - Computes ε = (L - L₀) / L₀ for all mesh edges
        - Reports: max/mean strain percentage, tensile/compressive separation
        - Implements VisualizableMetric (edge strain mapped to vertices)

    ElementStrainMetric: Full strain tensor analysis per element
        - Computes Green-Lagrange strain tensor E = 0.5*(F^T F - I)
        - Reports von Mises equivalent strain per element
        - Supports 2D (triangle plane-strain) and 3D (tetrahedron) elements
        - Optional Poisson's ratio for stress estimation
        - Implements VisualizableMetric (element strain mapped to vertices)

    DeformationEnergyMetric: Elastic strain energy estimate (CONTINUUM model)
        - Approximates U = 0.5 × E × ε² × V (continuum elasticity)
        - Reports: total energy in mJ, energy density distribution
        - Best for: FEM-based flex bodies with ``<elasticity>`` configuration

    ConstraintEnergyMetric: Constraint elastic energy (CONSTRAINT model)
        - Computes U = 0.5 × k × Δl² per edge (spring energy)
        - Reports: total/tensile/compressive energy, per-edge breakdown
        - Best for: constraint-based flex bodies with ``<edge equality="true">``

Usage:
    from exoforge_evaluation.core.flexcomp_data import FlexcompData
    from exoforge_evaluation.metrics.deformation_metrics import (
        FlexcompDisplacementMetric,
        EdgeStrainMetric,
        ElementStrainMetric,
        FlexFilter,
    )

    # Create shared data accessor (uses flex name from compiled model)
    flex_data = FlexcompData.from_name(model, data, "jaw_exo_mask_flexcomp")
    flex_data.reset_rest_positions()  # Capture rest state

    # Create metrics using shared data
    disp_metric = FlexcompDisplacementMetric(flex_data)
    edge_strain = EdgeStrainMetric(flex_data)
    elem_strain = ElementStrainMetric(flex_data)

    # Compute
    result = disp_metric.compute()
    print(f"Max displacement: {result.values['max_displacement_mm']:.2f} mm")

    # Visualize using VisualizableMetric protocol
    field = disp_metric.get_scalar_field()
    # Use with MeshVisualizer...

MuJoCo Flex Body Model Types:
    MuJoCo supports two fundamentally different mechanical models for
    flex body deformation:

    **CONSTRAINT Model** (edge equality constraints):
        - Configured via ``<edge equality="true" damping="..." />``
        - Edges maintained at rest length via equality constraints
        - Parameters: ``solref=(-k, -b)``, ``solimp`` for constraint softness
        - Shape-preserving, stiff behavior
        - Best for: inextensible materials (fabrics, membranes)

    **CONTINUUM Model** (FEM elasticity):
        - Configured via ``<flex elasticity="<plugin_id>"/>``
        - Uses Saint Venant-Kirchhoff hyperelastic model
        - Parameters: ``young`` (Pa), ``poisson``, ``damping``, ``thickness``
        - Allows stretching with elastic restoring forces
        - Best for: hyperelastic materials (silicone, rubber)

Material Property Mapping (Constraint → Continuum):
    For constraint-based flexcomps, equivalent continuum material properties
    can be estimated using Cauchy-Born lattice homogenization theory.

    **Effective Young's Modulus**:

    *2D triangular shell*::

        E_eff = (2/√3) · (k/t) · χ_E  ≈ 1.155 · (k/t) · χ_E

    *3D tetrahedral solid*::

        E_eff = (8/9√2) · (k/L) · χ_E  ≈ 0.629 · (k/L) · χ_E

    where k = edge stiffness (N/m), t = thickness (m), L = V^(1/3) (m),
    χ_E = mesh correction factor.

    **Effective Poisson's Ratio**::

        ν_eff = ν₀ · χ_ν

    where ν₀ = 1/3 for 2D triangular, ν₀ = 1/4 for 3D tetrahedral lattices.

    **Derivation**: For a triangular lattice with central-force springs, the
    elasticity tensor C_ijkl is computed by summing edge contributions. For
    equilateral triangles with 6-fold coordination::

        C_1111 = C_2222 = (3/4) · k√3/a,  C_1122 = (1/4) · k√3/a
        ν = C_1122/C_1111 = 1/3

    **Assumptions** (required for ν ≈ 1/3 or ν ≈ 1/4):
        1. Uniform mesh - all elements approximately equal size
        2. Regular elements - equilateral triangles (60° angles) or
           regular tetrahedra (70.53° dihedral angles)
        3. Central-force springs - edge forces along edge direction only
        4. Homogeneous stiffness - all edges have identical k
        5. Small strain regime - linear elasticity valid
        6. Affine deformation - strain uniform within elements

    For non-uniform meshes, use ``MeshQuality`` to compute correction
    factors χ_E and χ_ν. Meshes with obtuse angles (>120°) may exhibit
    auxetic behavior (ν < 0).

    See: ``FlexcompModel``, ``MeshQuality``, ``estimate_effective_poisson_ratio``

Inverse Mapping (Continuum → Constraint):
    To configure a constraint-based flexcomp to match a target Young's modulus:

    **Edge Stiffness from Young's Modulus**:

    *2D triangular shell*::

        k = E · t · (√3/2) / χ_E  ≈ 0.866 · E · t / χ_E

    *3D tetrahedral solid*::

        k = E · L · (9√2/8) / χ_E  ≈ 1.591 · E · L / χ_E

    **MuJoCo solref Parameter Formats**:

    MuJoCo's solref accepts two formats, distinguished by sign:

    *DIRECT format* (negative values)::

        solref = (-stiffness, -damping)

    Direct specification of constraint stiffness and damping. Recommended
    for system identification and precise control (e.g., zero damping for
    perfectly elastic restitution).

    *TIMECONST format* (positive values)::

        solref = (timeconst, dampratio)

    Re-parameterizes as mass-spring-damper properties:
    - timeconst: Time constant (seconds), controls softness. Larger = softer.
      Should be ≥ 2× simulation timestep for stability.
    - dampratio: Damping ratio (1.0 = critical damping).

    **Format Conversion** (assuming impedance d = d_width):

    - dampratio=1 in TIMECONST ≈ damping=2·stiffness in DIRECT
    - TIMECONST → DIRECT: b = 2/(d_width·timeconst), k ∝ 1/(timeconst²·dampratio²)
    - DIRECT → TIMECONST: timeconst = 2/(d_width·damping)

    **Poisson Ratio Limitation**: The Poisson ratio ν is an emergent property
    of the lattice geometry and **cannot be independently controlled**:

    - 2D triangular: ν ≈ 1/3 (fixed)
    - 3D tetrahedral: ν ≈ 1/4 (fixed)

    If your target material requires a specific ν ≠ 1/3 or 1/4, use the
    CONTINUUM model (FEM elasticity) instead.

    See: ``estimate_constraint_params_from_material``, ``ConstraintSolverParams``,
    ``SolrefFormat``, https://mujoco.readthedocs.io/en/stable/modeling.html#reference

Metrics by Model Compatibility:
    +---------------------------+------------+------------+
    | Metric                    | CONSTRAINT | CONTINUUM  |
    +===========================+============+============+
    | FlexcompDisplacementMetric| ✓ Valid    | ✓ Valid    |
    | EdgeStrainMetric          | ✓ Valid    | ✓ Valid    |
    | EdgeStressMetric          | ⚠ Limited* | ✓ Valid    |
    | ElementStrainMetric       | ✓ Valid    | ✓ Valid    |
    | ElementStressMetric       | ⚠ Limited* | ✓ Valid    |
    | ConstraintEnergyMetric    | ✓ Valid    | ✗ N/A      |
    | DeformationEnergyMetric   | ⚠ Limited* | ✓ Valid    |
    +---------------------------+------------+------------+

    * Limited: Assumes continuum elasticity; stress/energy values may not
      reflect actual constraint forces. A warning is added to metadata.

    **Energy Metrics Selection**:
        - CONSTRAINT model: Use ``ConstraintEnergyMetric`` for correct
          elastic energy U = ½·k·Δl² stored in edge constraints.
        - CONTINUUM model: Use ``DeformationEnergyMetric`` for strain
          energy density U = ½·E·ε²·V from continuum elasticity.

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Optional

import numpy as np
from numpy.typing import NDArray

from exoforge_evaluation.core.base_metric import (
    BaseMetric,
    MetricResult,
    RecordingArrays,
)
from exoforge_evaluation.core.flexcomp_data import (
    FlexcompData,
    MeshQuality,
    VerificationFlags,
)
from exoforge_evaluation.core.protocols import (
    ScalarFieldData,
    ScalarFieldType,
    VisualizableMetric,
)

if TYPE_CHECKING:
    import mujoco


# =============================================================================
# Unit System Enums
# =============================================================================


class LengthUnit(Enum):
    """Length unit selection for displacement metrics.

    This enum allows selecting the output unit for reporting and visualization.
    The conversion factor assumes MuJoCo positions are in **meters**.

    If your MuJoCo model uses different units (e.g., millimeters):
        - For mm model with mm output: use METERS (factor=1.0)
        - For mm model with m output: apply manual 0.001 scaling

    Example:
        # MuJoCo model in meters (default assumption)
        metric = FlexcompDisplacementMetric(flex_data, length_unit=LengthUnit.MILLIMETERS)

        # MuJoCo model in millimeters - use METERS to get native mm values
        metric = FlexcompDisplacementMetric(flex_data, length_unit=LengthUnit.METERS)
    """

    METERS = ("m", 1.0)
    MILLIMETERS = ("mm", 1000.0)

    def __init__(self, symbol: str, factor: float):
        self.symbol = symbol
        self.factor = factor


class StrainUnit(Enum):
    """Strain unit selection for strain metrics.

    Strain is dimensionless (ΔL/L), but often reported as percentage
    for readability.
    """

    DIMENSIONLESS = ("", 1.0)
    PERCENT = ("%", 100.0)

    def __init__(self, symbol: str, factor: float):
        self.symbol = symbol
        self.factor = factor


class EnergyUnit(Enum):
    """Energy unit scaling factor selection for energy metrics.

    Note:
        Total energy is computed as energy_density × volume. This assumes
        MuJoCo positions are in **meters** (volumes in m³).

        If your model uses millimeters, volumes are in mm³, and the actual
        energy is scaled by (0.001)³ = 1e-9. To correct:
            actual_energy_J = reported_energy_J * 1e-9

        Energy density (J/m³) is unaffected by position units.
    """

    JOULES = ("J", 1.0)
    MILLIJOULES = ("mJ", 1000.0)

    def __init__(self, symbol: str, factor: float):
        self.symbol = symbol
        self.factor = factor


class DisplacementMode(Enum):
    """Displacement measurement mode for FlexcompDisplacementMetric.

    Controls whether displacement is measured in absolute terms (from rest
    position in world frame) or relative to rigid body motion of the mesh.

    ABSOLUTE:
        Measures total displacement from rest position in world coordinates.
        Includes both deformation AND rigid body motion (translation/rotation).
        Use when: The flex body is stationary or you want total motion.

    RELATIVE:
        Measures displacement relative to the mesh's current rigid body pose.
        Filters out bulk translation and rotation, showing only deformation.
        Uses Procrustes analysis to find optimal rigid transformation from
        rest to current, then computes residual deformation.
        Use when: The flex body moves with a parent body (e.g., mask on jaw)
        and you only want to see local deformation.

    Mathematical Background (RELATIVE mode):
        Given rest positions R and current positions C:
        1. Compute centroids: r̄ = mean(R), c̄ = mean(C)
        2. Center both: R' = R - r̄, C' = C - c̄
        3. Find optimal rotation via SVD: U, S, Vt = svd(R'^T C')
        4. Rotation matrix: Q = V U^T (with reflection correction)
        5. Transformed rest: R_transformed = (R - r̄) @ Q + c̄
        6. Relative displacement: d = C - R_transformed

    Example::

        # Absolute displacement (default) - includes rigid body motion
        metric = FlexcompDisplacementMetric(flex_data, mode=DisplacementMode.ABSOLUTE)

        # Relative displacement - only local deformation
        metric = FlexcompDisplacementMetric(flex_data, mode=DisplacementMode.RELATIVE)
    """

    ABSOLUTE = "absolute"
    RELATIVE = "relative"


class StressUnit(Enum):
    """Stress unit scaling factor selection for stress metrics."""

    PASCAL = ("Pa", 1.0)
    KILOPASCAL = ("kPa", 1e-3)
    MEGAPASCAL = ("MPa", 1e-6)

    def __init__(self, symbol: str, factor: float):
        self.symbol = symbol
        self.factor = factor


class FlexcompModel(Enum):
    """Mechanical model type for MuJoCo flexcomp simulation.

    MuJoCo supports two fundamentally different approaches for flexcomp
    deformation, each with distinct physical interpretations:

    CONSTRAINT Model:
        - Configured via ``<flex ... edge="true" equality="true"/>``
        - Uses equality constraints on edges to preserve shape
        - Parameters: ``solref=(-stiffness, -damping)``, ``solimp``
        - Stiff, shape-preserving behavior
        - Better for nearly inextensible materials (fabrics, membranes)

    CONTINUUM Model:
        - Configured via ``<flex ... elasticity="<plugin_id>"/>``
        - Uses Saint Venant-Kirchhoff hyperelastic FEM
        - Parameters: ``young`` (Pa), ``poisson`` (dimensionless), ``damping``
        - Allows stretching/compression with elastic restoring forces
        - Better for hyperelastic materials (silicone, rubber)

    Material Property Mapping (Constraint → Continuum):
        For constraint-based flexcomps, equivalent continuum properties can
        be estimated using lattice-to-continuum homogenization:

        **Young's Modulus**:

        *2D triangular shell*::

            E_eff = (2 / √3) · (k / t) · χ_E  ≈ 1.155 · (k / t) · χ_E

        *3D tetrahedral solid*::

            E_eff = (8 / 9√2) · (k / L) · χ_E  ≈ 0.629 · (k / L) · χ_E

        where:
            - k = edge stiffness (N/m), from ``solref[0]``
            - t = shell thickness (m), for 2D
            - L = characteristic length V^(1/3) (m), for 3D
            - χ_E = mesh quality correction factor (see MeshQuality)

        **Effective Poisson's Ratio**::

            ν_eff = ν_0 · χ_ν

        where:
            - ν_0 = 1/3 for 2D triangular lattices (Cauchy-Born result)
            - ν_0 = 1/4 for 3D tetrahedral lattices
            - χ_ν = mesh quality correction factor (see MeshQuality)

        **Derivation (Cauchy-Born Homogenization)**:

        For a regular triangular lattice with central-force springs,
        the elasticity tensor is computed from edge contributions::

            C_ijkl = (1/V) Σ_edges k_e · l_e^(i) l_e^(j) l_e^(k) l_e^(l)

        For equilateral triangles with 6-fold coordination::

            C_1111 = C_2222 = (3/4) · k√3 / a
            C_1122 = (1/4) · k√3 / a

        The Poisson ratio follows from::

            ν = C_1122 / C_1111 = 1/3

        For regular tetrahedral lattices (12-14 coordination), similar
        analysis yields ν = 1/4.

    Assumptions for Material Property Mapping:
        The ν ≈ 1/3 (2D) and ν ≈ 1/4 (3D) approximations require:

        1. **Uniform mesh**: All elements approximately equal size
        2. **Regular elements**: Equilateral triangles (60° angles) or
           regular tetrahedra (70.53° dihedral angles)
        3. **Central-force springs**: Edge forces act along edge direction
           only (no bending/torsional stiffness)
        4. **Homogeneous stiffness**: All edges have identical k
        5. **Small strain regime**: Linear elasticity approximation valid
        6. **Affine deformation**: Strain uniform within elements

        For non-uniform meshes, use MeshQuality correction factors.
        Meshes with obtuse angles (>120°) may exhibit auxetic behavior
        (negative Poisson ratio).

    Example:
        # Specify model type for appropriate metric behavior
        metric = ElementStressMetric(
            flex_data,
            flexcomp_model=FlexcompModel.CONTINUUM,
            youngs_modulus=1e6,
        )

        # For constraint model, metrics warn about physical validity
        metric = DeformationEnergyMetric(
            flex_data,
            flexcomp_model=FlexcompModel.CONSTRAINT,  # Adds warning
        )

    See Also:
        MeshQuality: Computes correction factors χ_E and χ_ν
        estimate_effective_poisson_ratio: Compute ν_eff with corrections
        estimate_youngs_modulus_from_stiffness: Compute E_eff from k
    """

    CONSTRAINT = "constraint"
    CONTINUUM = "continuum"
    HYBRID = "hybrid"
    UNKNOWN = "unknown"


# =============================================================================
# Material Property Estimation Utilities
# =============================================================================

_logger = logging.getLogger(__name__)


def estimate_effective_poisson_ratio(
    dim: int,
    mesh_quality: Optional[MeshQuality] = None,
) -> float:
    """Estimate effective Poisson ratio for lattice-to-continuum mapping.

    Computes the effective Poisson ratio for a constraint-based flexcomp
    mesh using Cauchy-Born lattice homogenization theory.

    Mathematical Background:
        For a regular lattice of central-force springs, the elasticity tensor
        is computed by summing edge contributions over a representative volume::

            C_ijkl = (1/V) Σ_edges k_e · l_e^(i) l_e^(j) l_e^(k) l_e^(l)

        where l_e is the unit direction vector of edge e.

        **2D Triangular Lattice (dim=2)**:

        For equilateral triangles with 6-fold coordination (each node
        connects to 6 neighbors at 60° intervals), the elasticity tensor
        has components::

            C_1111 = C_2222 = (3/4) · k√3 / a
            C_1122 = (1/4) · k√3 / a

        where a is the edge length. The Poisson ratio follows from::

            ν = C_1122 / C_1111 = 1/3

        **3D Tetrahedral Lattice (dim=3)**:

        For regular tetrahedra with 12-14 coordination, similar analysis
        under cubic symmetry gives::

            ν = C_12 / (C_11 + C_12) = 1/4

        **Mesh Quality Correction**:

        For non-ideal meshes, the Poisson ratio is corrected by χ_ν::

            ν_eff = ν_0 · χ_ν

        where χ_ν = max(0, 1 - 3·σ_α²) and σ_α² is the angle variance
        from ideal geometry. See MeshQuality for details.

    Args:
        dim: Element dimension (2 for triangles, 3 for tetrahedra).
        mesh_quality: Optional MeshQuality for correction. If None,
            assumes ideal mesh (χ_ν = 1.0).

    Returns:
        Effective Poisson ratio, clamped to [0.0, 0.499].

    Raises:
        ValueError: If dim is not 2 or 3.

    Warning:
        Logs a warning if the corrected value falls outside [0, 0.5).

    Example:
        # Ideal 2D triangular mesh
        nu = estimate_effective_poisson_ratio(dim=2)
        assert nu == 1/3

        # With mesh quality correction
        quality = flex_data.compute_mesh_quality()
        nu_corrected = estimate_effective_poisson_ratio(dim=2, mesh_quality=quality)

    See Also:
        MeshQuality: Computes angle_variance and chi_nu
        FlexcompModel: Full documentation of assumptions
        estimate_youngs_modulus_from_stiffness: Companion function for E
    """
    if dim == 2:
        nu_ideal = 1.0 / 3.0
    elif dim == 3:
        nu_ideal = 1.0 / 4.0
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim}")

    # Apply mesh quality correction
    chi_nu = 1.0
    if mesh_quality is not None:
        chi_nu = mesh_quality.chi_nu

    nu_eff = nu_ideal * chi_nu

    # Bounds checking with warning
    if nu_eff < 0.0:
        _logger.warning(
            f"Estimated Poisson ratio {nu_eff:.4f} < 0 (auxetic). "
            "Clamping to 0.0. Check mesh quality or specify ν directly."
        )
        nu_eff = 0.0
    elif nu_eff >= 0.5:
        _logger.warning(
            f"Estimated Poisson ratio {nu_eff:.4f} >= 0.5 (incompressible limit). "
            "Clamping to 0.499. This should not happen with valid mesh quality."
        )
        nu_eff = 0.499

    return nu_eff


def estimate_youngs_modulus_from_stiffness(
    edge_stiffness: float,
    thickness: float,
    dim: int,
    mesh_quality: Optional[MeshQuality] = None,
) -> float:
    """Estimate effective Young's modulus from edge stiffness.

    Converts constraint-based edge stiffness to equivalent continuum
    Young's modulus using lattice homogenization theory.

    Mathematical Background:
        For a regular lattice of springs, the macroscopic Young's modulus
        relates to microscopic edge stiffness through the lattice geometry.

        **2D Triangular Shell (dim=2)**:

        For a thin shell of thickness t with triangular mesh of edge
        length a and edge stiffness k (force per unit extension), the
        effective Young's modulus is::

            E_eff = (2 / √3) · (k / t) · χ_E

        Derivation: The areal stiffness of the lattice (force per unit
        width per unit strain) is proportional to k. Converting to
        volumetric stress (force per unit area) requires dividing by
        thickness t. The geometric factor 2/√3 ≈ 1.155 comes from the
        triangular lattice packing.

        **3D Tetrahedral Solid (dim=3)**:

        For tetrahedral meshes, the relationship requires a characteristic
        volume rather than thickness::

            E_eff ≈ (8 / 9√2) · (k / V^(1/3)) · χ_E

        where V is the representative element volume.

        **Limitation**: The 3D formula requires choosing a representative
        volume, making it less well-defined than the 2D case. For 3D
        continuum flexcomps, prefer specifying Young's modulus directly.

        **Mesh Quality Correction**:

        χ_E = 1 / (1 + σ_θ²) accounts for reduced effective stiffness
        in irregular meshes due to non-optimal force transmission.

    Args:
        edge_stiffness: Edge stiffness k in N/m (from solref[0] or
            edgestiffness parameter).
        thickness: Shell thickness in meters (for 2D) or characteristic
            length V^(1/3) for 3D.
        dim: Element dimension (2 for triangular shell, 3 for tetrahedral).
        mesh_quality: Optional MeshQuality for correction. If None,
            assumes ideal mesh (χ_E = 1.0).

    Returns:
        Estimated Young's modulus in Pascals (Pa).

    Raises:
        ValueError: If dim is not 2 or 3.
        ValueError: If thickness <= 0.

    Note:
        For dim=3, the 'thickness' parameter is interpreted as the
        characteristic length scale V^(1/3). The formula is approximate;
        for precise control, specify E directly in the MuJoCo model.

    Example:
        # 2D shell: edge stiffness 1000 N/m, thickness 2mm
        E = estimate_youngs_modulus_from_stiffness(
            edge_stiffness=1000.0,
            thickness=0.002,
            dim=2,
        )
        # E ≈ 577 kPa

        # With mesh quality correction
        quality = flex_data.compute_mesh_quality()
        E_corrected = estimate_youngs_modulus_from_stiffness(
            edge_stiffness=1000.0,
            thickness=0.002,
            dim=2,
            mesh_quality=quality,
        )

    See Also:
        MeshQuality: Computes angle_variance and chi_E
        FlexcompModel: Full documentation of assumptions
        estimate_effective_poisson_ratio: Companion function for ν
    """
    if thickness <= 0:
        raise ValueError(f"thickness must be positive, got {thickness}")

    # Apply mesh quality correction
    chi_E = 1.0
    if mesh_quality is not None:
        chi_E = mesh_quality.chi_E

    if dim == 2:
        # E = (2/√3) · (k/t) · χ_E
        geometric_factor = 2.0 / np.sqrt(3.0)  # ≈ 1.155
        E_eff = geometric_factor * (edge_stiffness / thickness) * chi_E
    elif dim == 3:
        # E ≈ (8/9√2) · (k/L) · χ_E where L = V^(1/3)
        geometric_factor = 8.0 / (9.0 * np.sqrt(2.0))  # ≈ 0.629
        E_eff = geometric_factor * (edge_stiffness / thickness) * chi_E
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim}")

    return float(E_eff)


class SolrefFormat(Enum):
    """MuJoCo solref parameter format specification.

    MuJoCo supports two formats for solref, determined by the sign of values:

    DIRECT (negative values):
        solref = (-stiffness, -damping)
        Direct control over constraint stiffness and damping coefficients.
        Recommended for system identification and precise restitution control.
        Damping=0 gives perfectly elastic collisions.

    TIMECONST (positive values):
        solref = (timeconst, dampratio)
        Re-parameterizes as mass-spring-damper system properties:
        - timeconst: Time constant in seconds (inverse frequency × dampratio).
          Should be ≥ 2× timestep for stability.
        - dampratio: Damping ratio (1.0 = critical damping).

    Conversion between formats (assuming constant impedance d=d_width):
        - dampratio=1 in TIMECONST ≈ damping=2·stiffness in DIRECT
        - timeconst controls softness (larger = softer constraints)

    See: https://mujoco.readthedocs.io/en/stable/modeling.html#reference
    """

    DIRECT = "direct"
    TIMECONST = "timeconst"


@dataclass
class ConstraintSolverParams:
    """MuJoCo constraint solver parameters for flexcomp edges.

    Contains the computed solref and solimp parameters needed to configure
    a constraint-based flexcomp to approximate a target Young's modulus.

    MuJoCo solref has two formats (see SolrefFormat):
        - DIRECT: solref = (-stiffness, -damping) - negative values
        - TIMECONST: solref = (timeconst, dampratio) - positive values

    This class provides both representations for flexibility.

    Attributes:
        edge_stiffness: Computed edge stiffness k (N/m).
        damping_coefficient: Damping coefficient b (N·s/m).
        damping_ratio: Damping ratio ζ (1.0 = critical damping).
        time_constant: Equivalent time constant τ (s) for TIMECONST format.
        solref_direct: MuJoCo solref in DIRECT format (-stiffness, -damping).
        solref_timeconst: MuJoCo solref in TIMECONST format (timeconst, dampratio).
        solimp: MuJoCo solimp parameter tuple (dmin, dmax, width, midpoint, power).
        target_youngs_modulus: The target E used in computation (Pa).
        effective_poisson_ratio: The lattice-intrinsic ν (cannot be changed).
        poisson_ratio_warning: Warning if target ν differs from intrinsic ν.

    Conversion Formulas (from MuJoCo docs, assuming d=d_width):
        DIRECT → physical: k_eff = stiffness·d/d_width², b_eff = damping/d_width
        TIMECONST → physical: b = 2/(d_width·timeconst), k = d/(d_width²·timeconst²·dampratio²)

        Simplified (d=d_width=1): k=stiffness, b=damping (DIRECT)
                                  b=2/timeconst, k=1/(timeconst²·dampratio²) (TIMECONST)

    Usage in MuJoCo XML (choose one format)::

        <!-- DIRECT format (recommended for precise control) -->
        <flexcomp name="soft_mask" ...>
            <edge equality="true"/>
            <equality solref="{solref_direct[0]} {solref_direct[1]}" solimp="..."/>
        </flexcomp>

        <!-- TIMECONST format (intuitive time-based parameterization) -->
        <flexcomp name="soft_mask" ...>
            <edge equality="true"/>
            <equality solref="{solref_timeconst[0]} {solref_timeconst[1]}" solimp="..."/>
        </flexcomp>

    Or programmatically::

        # Using DIRECT format
        model.flex_solref[flex_id] = params.solref_direct

        # Using TIMECONST format
        model.flex_solref[flex_id] = params.solref_timeconst

    See Also:
        estimate_constraint_params_from_material: Compute these parameters
        SolrefFormat: Format specification enum
        https://mujoco.readthedocs.io/en/stable/modeling.html#reference
    """

    edge_stiffness: float
    damping_coefficient: float
    damping_ratio: float
    time_constant: float
    time_constant_unclamped: float
    solref_direct: tuple[float, float]
    solref_timeconst: tuple[float, float]
    solimp: tuple[float, float, float, float, float]
    target_youngs_modulus: float
    effective_poisson_ratio: float
    poisson_ratio_warning: Optional[str] = None

    @property
    def time_constant_was_clamped(self) -> bool:
        """Check if time constant was clamped to minimum."""
        return self.time_constant > self.time_constant_unclamped


@dataclass
class ParsedSolref:
    """Parsed MuJoCo solref parameters.

    Contains the physical stiffness and damping values extracted from
    a solref tuple, regardless of input format (DIRECT or TIMECONST).

    Attributes:
        stiffness: Edge stiffness k (N/m), always positive.
        damping: Damping coefficient b (N·s/m), always positive.
        damping_ratio: Computed damping ratio ζ = b / (2·√k).
        format: The detected solref format (DIRECT or TIMECONST).
        original: The original solref tuple.
    """

    stiffness: float
    damping: float
    damping_ratio: float
    format: SolrefFormat
    original: tuple[float, float]


def parse_solref(
    solref: tuple[float, float],
    d_width: float = 0.95,
) -> ParsedSolref:
    """Parse MuJoCo solref parameters to physical stiffness and damping.

    Automatically detects the solref format (DIRECT or TIMECONST) based on
    the sign of values and converts to physical parameters.

    Format Detection:
        - **DIRECT** (negative values): ``solref = (-stiffness, -damping)``
        - **TIMECONST** (positive values): ``solref = (timeconst, dampratio)``

    Conversion Formulas (assuming d = d_width):
        **DIRECT → physical**::

            stiffness = -solref[0]
            damping = -solref[1]

        **TIMECONST → physical**::

            damping = 2 / (d_width · timeconst)
            stiffness ≈ 1 / (timeconst² · dampratio²)  # simplified

    Args:
        solref: MuJoCo solref tuple (2 values).
        d_width: Impedance width from solimp (default: 0.95).
            Only used for TIMECONST format conversion.

    Returns:
        ParsedSolref with physical stiffness, damping, and detected format.

    Raises:
        ValueError: If solref values have mixed signs.

    Example:
        # Parse DIRECT format
        parsed = parse_solref((-1000.0, -63.2))
        print(f"Stiffness: {parsed.stiffness} N/m")  # 1000.0
        print(f"Damping: {parsed.damping} N·s/m")    # 63.2
        print(f"Format: {parsed.format}")            # DIRECT

        # Parse TIMECONST format
        parsed = parse_solref((0.02, 1.0))
        print(f"Stiffness: {parsed.stiffness} N/m")
        print(f"Damping ratio: {parsed.damping_ratio}")

    See Also:
        SolrefFormat: Format specification enum
        estimate_damping_ratio_from_coefficient: Compute ζ from b and k
    """
    val0, val1 = solref

    # Detect format by sign
    if val0 < 0 and val1 < 0:
        # DIRECT format: (-stiffness, -damping)
        stiffness = -val0
        damping = -val1
        fmt = SolrefFormat.DIRECT
    elif val0 > 0 and val1 > 0:
        # TIMECONST format: (timeconst, dampratio)
        timeconst = val0
        dampratio = val1
        # Convert to physical parameters
        # b = 2 / (d_width · timeconst)
        damping = 2.0 / (d_width * timeconst)
        # k ≈ 1 / (timeconst² · dampratio²) for d = d_width = 1
        # More accurate: k = d / (d_width² · timeconst² · dampratio²)
        # Assuming d ≈ d_width:
        stiffness = 1.0 / (d_width * timeconst**2 * dampratio**2)
        fmt = SolrefFormat.TIMECONST
    elif val0 == 0 and val1 == 0:
        # Zero constraint (no stiffness/damping)
        stiffness = 0.0
        damping = 0.0
        fmt = SolrefFormat.DIRECT  # Convention
    else:
        raise ValueError(
            f"Invalid solref {solref}: values must have same sign. "
            "Use negative for DIRECT format, positive for TIMECONST format."
        )

    # Compute damping ratio
    damping_ratio = estimate_damping_ratio_from_coefficient(damping, stiffness)

    return ParsedSolref(
        stiffness=stiffness,
        damping=damping,
        damping_ratio=damping_ratio,
        format=fmt,
        original=solref,
    )


def estimate_damping_ratio_from_coefficient(
    damping_coefficient: float,
    edge_stiffness: float,
) -> float:
    """Estimate damping ratio from damping coefficient and stiffness.

    Inverse of the damping coefficient formula used in
    ``estimate_constraint_params_from_material``.

    Formula:
        The forward formula is: ``b = 2·ζ·√k``

        Inverting: ``ζ = b / (2·√k)``

    Args:
        damping_coefficient: Damping coefficient b (N·s/m).
        edge_stiffness: Edge stiffness k (N/m).

    Returns:
        Damping ratio ζ. Values:
        - ζ < 1: Underdamped (oscillatory)
        - ζ = 1: Critically damped (fastest non-oscillatory)
        - ζ > 1: Overdamped (slow return)

    Example:
        # From known stiffness and damping
        zeta = estimate_damping_ratio_from_coefficient(
            damping_coefficient=63.2,
            edge_stiffness=1000.0,
        )
        print(f"Damping ratio: {zeta:.2f}")  # ~1.0 (critical)

    See Also:
        estimate_constraint_params_from_material: Forward computation
        parse_solref: Parse solref to get stiffness and damping
    """
    if edge_stiffness <= 0:
        return 0.0 if damping_coefficient == 0 else float("inf")

    return damping_coefficient / (2.0 * np.sqrt(edge_stiffness))


def estimate_constraint_params_from_material(
    youngs_modulus: float,
    thickness: float,
    dim: int,
    target_poisson_ratio: Optional[float] = None,
    damping_ratio: float = 1.0,
    mesh_quality: Optional[MeshQuality] = None,
    solimp: Optional[tuple[float, float, float, float, float]] = None,
) -> ConstraintSolverParams:
    """Estimate MuJoCo constraint parameters from continuum material properties.

    Computes the edge stiffness and solver parameters (solref, solimp) needed
    to configure a constraint-based flexcomp that approximates a material with
    the given Young's modulus.

    **Important Limitation**: Poisson's Ratio

    For constraint-based lattices, the Poisson ratio is an **emergent property**
    of the lattice geometry and **cannot be independently controlled**:

    - 2D triangular lattice: ν ≈ 1/3 (fixed by 6-fold coordination)
    - 3D tetrahedral lattice: ν ≈ 1/4 (fixed by ~12-fold coordination)

    If your target material has a different Poisson ratio, you have options:

    1. **Accept the lattice-intrinsic ν**: Use this function and accept that
       ν will be ~1/3 (2D) or ~1/4 (3D). This is often acceptable for soft
       materials where E dominates behavior.

    2. **Use CONTINUUM model**: Configure the flexcomp with
       ``<flex elasticity="..."/>`` which allows specifying both E and ν
       directly via the Saint Venant-Kirchhoff FEM plugin.

    3. **Hybrid approach**: Combine edge constraints with FEM elasticity
       for more control (advanced usage).

    Mathematical Background:
        Inverting the forward mapping E_eff = f(k, t, χ_E):

        **2D Triangular Shell**::

            k = E · t · (√3/2) / χ_E  ≈ 0.866 · E · t / χ_E

        **3D Tetrahedral Solid**::

            k = E · L · (9√2/8) / χ_E  ≈ 1.591 · E · L / χ_E

    MuJoCo solref Formats:
        Two formats are supported (determined by sign of values):

        **DIRECT format** (negative values, recommended for precision)::

            solref = (-stiffness, -damping)

        The effective constraint parameters (with impedance d, d_width):
            k_eff = stiffness · d / d_width²
            b_eff = damping / d_width

        **TIMECONST format** (positive values, intuitive parameterization)::

            solref = (timeconst, dampratio)

        The effective constraint parameters:
            b = 2 / (d_width · timeconst)
            k = d / (d_width² · timeconst² · dampratio²)

        **Conversion** (at d = d_width = 1):
            dampratio=1 ⟺ damping = 2·stiffness (approximately)
            timeconst ≈ dampratio / sqrt(stiffness) for critical damping

    Args:
        youngs_modulus: Target Young's modulus E in Pascals (Pa).
        thickness: Shell thickness (m) for 2D, or characteristic length
            V^(1/3) (m) for 3D.
        dim: Element dimension (2 for triangular shell, 3 for tetrahedral).
        target_poisson_ratio: Optional target ν for warning purposes only.
            If provided and differs significantly from lattice-intrinsic ν,
            a warning is included in the result.
        damping_ratio: Damping ratio ζ for constraint damping (default: 1.0
            for critical damping). Use < 1.0 for underdamped, > 1.0 for
            overdamped response.
        mesh_quality: Optional MeshQuality for correction factors. If None,
            assumes ideal mesh (χ_E = 1.0).
        solimp: Optional custom solimp parameters. If None, uses reasonable
            defaults (0.9, 0.95, 0.001, 0.5, 2).

    Returns:
        ConstraintSolverParams dataclass with both solref formats, solimp,
        and diagnostic information. Access params.solref_direct for DIRECT
        format or params.solref_timeconst for TIMECONST format.

    Raises:
        ValueError: If dim is not 2 or 3.
        ValueError: If thickness <= 0 or youngs_modulus <= 0.

    Example:
        # Configure flexcomp for silicone-like material (E ≈ 1 MPa)
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,  # 1 MPa
            thickness=0.002,     # 2 mm shell
            dim=2,
            target_poisson_ratio=0.45,  # Silicone ~0.45, will warn
        )

        print(f"Edge stiffness: {params.edge_stiffness:.1f} N/m")
        print(f"Damping coefficient: {params.damping_coefficient:.2f} N·s/m")
        print(f"Time constant: {params.time_constant:.4f} s")

        # Choose format for MuJoCo
        print(f"solref (DIRECT): {params.solref_direct}")
        print(f"solref (TIMECONST): {params.solref_timeconst}")

        if params.poisson_ratio_warning:
            print(f"⚠ {params.poisson_ratio_warning}")

        # Apply to MuJoCo model (choose one format)
        # model.flex_solref[flex_id] = params.solref_direct     # DIRECT
        # model.flex_solref[flex_id] = params.solref_timeconst  # TIMECONST

    See Also:
        estimate_youngs_modulus_from_stiffness: Forward mapping (k → E)
        estimate_effective_poisson_ratio: Compute lattice-intrinsic ν
        FlexcompModel: Model type documentation
        ConstraintSolverParams: Result dataclass
        SolrefFormat: solref format specification
        https://mujoco.readthedocs.io/en/stable/modeling.html#reference
    """
    if youngs_modulus <= 0:
        raise ValueError(f"youngs_modulus must be positive, got {youngs_modulus}")
    if thickness <= 0:
        raise ValueError(f"thickness must be positive, got {thickness}")
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")

    # Get mesh quality correction (default to ideal mesh)
    chi_E = 1.0
    if mesh_quality is not None:
        chi_E = mesh_quality.chi_E

    # Invert the forward mapping to get edge stiffness k
    # Forward: E = geometric_factor · (k/t) · χ_E
    # Inverse: k = E · t / (geometric_factor · χ_E)
    if dim == 2:
        # Forward factor: 2/√3 ≈ 1.155
        # Inverse factor: √3/2 ≈ 0.866
        inverse_factor = np.sqrt(3.0) / 2.0
    else:  # dim == 3
        # Forward factor: 8/(9√2) ≈ 0.629
        # Inverse factor: 9√2/8 ≈ 1.591
        inverse_factor = 9.0 * np.sqrt(2.0) / 8.0

    edge_stiffness = youngs_modulus * thickness * inverse_factor / chi_E

    # Compute damping coefficient for DIRECT format
    # For critically damped system: b_crit = 2√(k·m)
    # We use b = 2·ζ·√k as approximation (assuming unit effective mass per edge)
    damping_coefficient = 2.0 * damping_ratio * np.sqrt(edge_stiffness)

    # DIRECT format: solref = (-stiffness, -damping)
    solref_direct = (-edge_stiffness, -damping_coefficient)

    # Compute equivalent TIMECONST format parameters
    # From MuJoCo docs (at d = d_width):
    #   b = 2 / (d_width · timeconst)  →  timeconst = 2 / (d_width · b)
    #   k = d / (d_width² · timeconst² · dampratio²)
    #
    # For d = d_width = 1 (simplified):
    #   timeconst = 2 / b
    #   dampratio given by user
    #
    # More precisely, using the relationship dampratio=1 ⟺ damping=2·stiffness:
    #   timeconst ≈ dampratio / sqrt(stiffness) for mass-spring-damper interpretation
    #
    # Approximation for timeconst (using d_width from solimp):
    d_width = solimp[1] if solimp is not None else 0.95  # d_width default
    if damping_coefficient > 0:
        time_constant_unclamped = 2.0 / (d_width * damping_coefficient)
    else:
        # Undamped case - use stiffness-based estimate
        time_constant_unclamped = (
            damping_ratio / np.sqrt(edge_stiffness) if edge_stiffness > 0 else 0.02
        )

    # Ensure time_constant is reasonable (MuJoCo recommends ≥ 2× timestep)
    time_constant = max(time_constant_unclamped, 0.002)  # Minimum ~2ms

    # TIMECONST format: solref = (timeconst, dampratio)
    solref_timeconst = (time_constant, damping_ratio)

    # Default solimp: (dmin, dmax, width, midpoint, power)
    # These control constraint impedance behavior
    if solimp is None:
        solimp = (0.9, 0.95, 0.001, 0.5, 2.0)

    # Compute effective Poisson ratio (lattice-intrinsic)
    effective_nu = estimate_effective_poisson_ratio(dim, mesh_quality)

    # Check for Poisson ratio mismatch
    poisson_warning = None
    if target_poisson_ratio is not None:
        nu_diff = abs(target_poisson_ratio - effective_nu)
        if nu_diff > 0.05:  # Warn if > 5% difference
            intrinsic_label = "1/3" if dim == 2 else "1/4"
            poisson_warning = (
                f"Target Poisson ratio ν={target_poisson_ratio:.3f} differs from "
                f"lattice-intrinsic ν≈{intrinsic_label} ({effective_nu:.3f}). "
                "Constraint-based flexcomps cannot match arbitrary ν. "
                "Consider using CONTINUUM model (FEM elasticity) for precise ν control."
            )
            _logger.warning(poisson_warning)

    return ConstraintSolverParams(
        edge_stiffness=float(edge_stiffness),
        damping_coefficient=float(damping_coefficient),
        damping_ratio=damping_ratio,
        time_constant=float(time_constant),
        time_constant_unclamped=float(time_constant_unclamped),
        solref_direct=solref_direct,
        solref_timeconst=solref_timeconst,
        solimp=solimp,
        target_youngs_modulus=youngs_modulus,
        effective_poisson_ratio=effective_nu,
        poisson_ratio_warning=poisson_warning,
    )


class FlexcompDisplacementMetric(BaseMetric, VisualizableMetric):
    """Measure vertex displacements of flexcomp mesh.

    Computes displacement of deformed vertices from their rest positions,
    useful for analyzing mask deformation under load.

    Implements VisualizableMetric protocol for generic visualization.

    Displacement Modes:
        - ABSOLUTE (default): Total displacement from rest position in world
          coordinates. Includes rigid body motion (translation/rotation).
        - RELATIVE: Displacement relative to rigid body motion. Filters out
          bulk translation and rotation to show only local deformation.
          Useful when the flex body moves with a parent body.

    Example:
        flex_data = FlexcompData.from_name(model, data, "my_flex")
        flex_data.reset_rest_positions()

        metric = FlexcompDisplacementMetric(flex_data)
        result = metric.compute()

        # Visualize
        field = metric.get_scalar_field()

        # Use SI units (meters)
        metric_si = FlexcompDisplacementMetric(flex_data, length_unit=LengthUnit.METERS)

        # Use relative displacement (filters out rigid body motion)
        metric_rel = FlexcompDisplacementMetric(
            flex_data, mode=DisplacementMode.RELATIVE
        )
    """

    name = "flexcomp_displacement"
    description = "Vertex displacements from rest position"

    def __init__(
        self,
        flex_data: FlexcompData,
        length_unit: LengthUnit = LengthUnit.MILLIMETERS,
        mode: DisplacementMode = DisplacementMode.ABSOLUTE,
    ):
        """Initialize displacement metric.

        Args:
            flex_data: Shared FlexcompData accessor.
            length_unit: Output unit for displacements (default: mm).
            mode: Displacement measurement mode (ABSOLUTE or RELATIVE).
                ABSOLUTE includes rigid body motion, RELATIVE filters it out.
        """
        self._flex_data = flex_data
        self._length_unit = length_unit
        self._mode = mode

    @property
    def units(self) -> str:
        """Get current output units."""
        return self._length_unit.symbol

    @property
    def mode(self) -> DisplacementMode:
        """Get current displacement mode."""
        return self._mode

    def _compute_rigid_transform(
        self, rest: np.ndarray, current: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute optimal rigid transformation from rest to current.

        Uses Procrustes analysis (SVD-based) to find the rotation and
        translation that best aligns rest positions to current positions.

        Args:
            rest: (N, 3) rest positions.
            current: (N, 3) current positions.

        Returns:
            Tuple of (rotation_matrix, rest_centroid, current_centroid).
            rotation_matrix: (3, 3) optimal rotation matrix Q.
            rest_centroid: (3,) centroid of rest positions.
            current_centroid: (3,) centroid of current positions.
        """
        # Compute centroids
        rest_centroid = np.mean(rest, axis=0)
        current_centroid = np.mean(current, axis=0)

        # Center both point clouds
        rest_centered = rest - rest_centroid
        current_centered = current - current_centroid

        # Compute optimal rotation via SVD (Procrustes)
        # H = R'^T @ C'
        H = rest_centered.T @ current_centered
        U, _, Vt = np.linalg.svd(H)

        # Rotation matrix Q = V @ U^T
        Q = Vt.T @ U.T

        # Handle reflection case (det(Q) = -1)
        if np.linalg.det(Q) < 0:
            Vt[-1, :] *= -1
            Q = Vt.T @ U.T

        return Q, rest_centroid, current_centroid

    def compute_displacements(self) -> np.ndarray:
        """Compute displacement vectors based on current mode.

        For ABSOLUTE mode: Returns raw displacement from rest to current.
        For RELATIVE mode: Filters out rigid body motion first.

        Returns:
            (N, 3) array of displacement vectors.
        """
        if self._mode == DisplacementMode.ABSOLUTE:
            return self._flex_data.compute_displacements()

        # RELATIVE mode: filter out rigid body motion
        rest = self._flex_data.get_rest_positions()
        current = self._flex_data.get_vertices()

        # Find optimal rigid transform
        Q, rest_centroid, current_centroid = self._compute_rigid_transform(
            rest, current
        )

        # Transform rest positions to align with current
        rest_transformed = (rest - rest_centroid) @ Q + current_centroid

        # Relative displacement is residual after removing rigid motion
        return current - rest_transformed

    def compute(self, **kwargs) -> MetricResult:
        """Compute displacement metrics.

        Returns:
            MetricResult with displacement statistics.
        """
        displacements = self.compute_displacements()
        magnitudes = np.linalg.norm(displacements, axis=1)
        magnitudes_scaled = magnitudes * self._length_unit.factor
        unit = self._length_unit.symbol

        return MetricResult(
            name=self.name,
            value={
                f"max_displacement_{unit}": float(np.max(magnitudes_scaled)),
                f"mean_displacement_{unit}": float(np.mean(magnitudes_scaled)),
                f"std_displacement_{unit}": float(np.std(magnitudes_scaled)),
                f"median_displacement_{unit}": float(np.median(magnitudes_scaled)),
                f"p95_displacement_{unit}": float(np.percentile(magnitudes_scaled, 95)),
            },
            units=self.units,
            description=self.description,
            metadata={
                "flexcomp_name": self._flex_data.name,
                "n_vertices": self._flex_data.n_vertices,
                "max_vertex_idx": int(np.argmax(magnitudes)),
                "displacement_mode": self._mode.value,
            },
        )

    def get_scalar_field(self) -> ScalarFieldData:
        """Get displacement field for visualization.

        Returns:
            ScalarFieldData with displacement magnitudes in configured units.
        """
        positions = self._flex_data.get_vertices()
        displacements = self.compute_displacements()
        magnitudes_scaled = (
            np.linalg.norm(displacements, axis=1) * self._length_unit.factor
        )

        return ScalarFieldData(
            positions=positions,
            scalars=magnitudes_scaled,
            field_type=ScalarFieldType.MESH,
            field_name="displacement",
            units=self._length_unit.symbol,
            faces=self._flex_data.get_faces(),
            metadata={
                "flexcomp_name": self._flex_data.name,
                "displacement_mode": self._mode.value,
            },
        )

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute displacement statistics from recorded vertex positions.

        Processes flexvert_xpos arrays to compute max/mean/std displacement
        from rest positions across all recorded frames.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with flexvert_xpos data.

        Returns:
            MetricResult with displacement statistics over the recording.
        """
        if arrays.flexvert_xpos is None or len(arrays.flexvert_xpos) == 0:
            return MetricResult(
                name=self.name,
                value={
                    f"max_displacement_{self.units}": 0.0,
                    f"mean_displacement_{self.units}": 0.0,
                    f"std_displacement_{self.units}": 0.0,
                    f"median_displacement_{self.units}": 0.0,
                    f"p95_displacement_{self.units}": 0.0,
                },
                units=self.units,
                description=self.description,
                metadata={
                    "mode": "vectorized",
                    "frames": arrays.num_frames,
                },
            )

        # Get vertex range for this flex body
        flex_id = self._flex_data.flex_id
        vert_start = int(model.flex_vertadr[flex_id])
        vert_count = int(model.flex_vertnum[flex_id])

        # Extract vertices for this flex body across all frames
        # flexvert_xpos shape: (num_frames, total_flexverts, 3)
        flex_vertices = arrays.flexvert_xpos[:, vert_start : vert_start + vert_count, :]

        # Get rest positions
        rest_positions = self._flex_data.get_rest_positions()

        # Compute displacements for each frame: (num_frames, n_verts, 3)
        displacements = flex_vertices - rest_positions[np.newaxis, :, :]

        # Compute magnitudes: (num_frames, n_verts)
        magnitudes = np.linalg.norm(displacements, axis=2)

        # Scale to output units
        magnitudes_scaled = magnitudes * self._length_unit.factor

        # Aggregate statistics across frames
        return MetricResult(
            name=self.name,
            value={
                f"max_displacement_{self.units}": float(np.max(magnitudes_scaled)),
                f"mean_displacement_{self.units}": float(np.mean(magnitudes_scaled)),
                f"std_displacement_{self.units}": float(np.std(magnitudes_scaled)),
                f"median_displacement_{self.units}": float(
                    np.median(magnitudes_scaled)
                ),
                f"p95_displacement_{self.units}": float(
                    np.percentile(magnitudes_scaled, 95)
                ),
            },
            units=self.units,
            description=self.description,
            metadata={
                "flexcomp_name": self._flex_data.name,
                "n_vertices": vert_count,
                "displacement_mode": self._mode.value,
                "mode": "vectorized",
                "frames": arrays.num_frames,
            },
        )


class EdgeStrainMetric(BaseMetric, VisualizableMetric):
    """Measure strain along flexcomp mesh edges.

    Computes engineering strain (ΔL/L₀) for each edge in the mesh,
    useful for identifying areas of high deformation.

    Implements VisualizableMetric protocol for generic visualization.

    Visualization modes:
        - MESH: Vertex-averaged strains (smooth interpolation)
        - EDGES: Direct per-edge strains (accurate edge values)

    Assumption Verification:
        Optionally verifies the small strain assumption required for
        linear elasticity. Control with ``verification_flags``:

        - NONE: Skip verification for maximum performance
        - SMALL_STRAIN: Check max strain against threshold
        - FAST (default): Geometry + small strain checks

    Example:
        flex_data = FlexcompData.from_name(model, data, "my_flex")
        flex_data.reset_rest_positions()

        metric = EdgeStrainMetric(flex_data)
        result = metric.compute()

        # Use dimensionless strain
        metric_si = EdgeStrainMetric(flex_data, strain_unit=StrainUnit.DIMENSIONLESS)

        # Use direct edge visualization (no vertex averaging)
        metric_edges = EdgeStrainMetric(
            flex_data, visualization_mode=ScalarFieldType.EDGES
        )

        # Skip verification for real-time use
        metric_fast = EdgeStrainMetric(
            flex_data, verification_flags=VerificationFlags.NONE
        )
    """

    name = "edge_strain"
    description = "Strain along mesh edges"

    def __init__(
        self,
        flex_data: FlexcompData,
        strain_unit: StrainUnit = StrainUnit.PERCENT,
        visualization_mode: ScalarFieldType = ScalarFieldType.MESH,
        verification_flags: VerificationFlags = VerificationFlags.NONE,
    ):
        """Initialize edge strain metric.

        Args:
            flex_data: Shared FlexcompData accessor.
            strain_unit: Output unit for strains (default: %).
            visualization_mode: MESH for vertex-averaged (smooth),
                EDGES for direct edge values (accurate). Default: MESH.
            verification_flags: VerificationFlags controlling which assumption
                checks to perform. Default: NONE (strain metrics are often
                used to *observe* large strains, not assume they're small).
        """
        self._flex_data = flex_data
        self._strain_unit = strain_unit
        self._visualization_mode = visualization_mode
        self._verification_flags = verification_flags
        self._rest_lengths: Optional[np.ndarray] = None

    @property
    def units(self) -> str:
        """Get current output units."""
        return self._strain_unit.symbol

    def _get_rest_lengths(self) -> np.ndarray:
        """Get cached rest edge lengths."""
        if self._rest_lengths is None:
            rest_positions = self._flex_data.get_rest_positions()
            self._rest_lengths = self._flex_data.compute_edge_lengths(rest_positions)
        return self._rest_lengths

    def reset_rest_lengths(self) -> None:
        """Clear cached rest lengths.

        Call this after `flex_data.reset_rest_positions()` to force
        recomputation of rest edge lengths from the updated rest positions.

        Note:
            This does NOT capture the current deformed state as rest.
            To do that, call `flex_data.reset_rest_positions()` first.
        """
        self._rest_lengths = None

    def compute_strains(self) -> np.ndarray:
        """Compute engineering strain for each edge.

        Returns:
            (E,) array of strains (dimensionless).
        """
        rest_lengths = self._get_rest_lengths()
        current_lengths = self._flex_data.compute_edge_lengths()

        # Avoid division by zero
        safe_rest = np.maximum(rest_lengths, 1e-10)
        strains = (current_lengths - rest_lengths) / safe_rest

        return strains

    def compute(self, **kwargs) -> MetricResult:
        """Compute edge strain metrics.

        Includes assumption verification based on ``verification_flags``.

        Returns:
            MetricResult with strain statistics and verification info.
        """
        strains = self.compute_strains()
        strains_scaled = strains * self._strain_unit.factor
        unit = self._strain_unit.symbol if self._strain_unit.symbol else "dimensionless"

        # Separate tensile (positive) and compressive (negative) strains
        tensile_mask = strains > 0
        compressive_mask = strains < 0

        # Build metadata
        metadata = {
            "flexcomp_name": self._flex_data.name,
            "n_edges": len(strains),
            "n_tensile": int(np.sum(tensile_mask)),
            "n_compressive": int(np.sum(compressive_mask)),
        }

        # Verify assumptions if requested
        if self._verification_flags != VerificationFlags.NONE:
            report = self._flex_data.verify_assumptions(
                flags=self._verification_flags,
            )
            metadata["assumptions_valid"] = report.is_valid
            metadata["chi_nu"] = report.chi_nu
            metadata["chi_E"] = report.chi_E
            if report.warnings:
                metadata["warnings"] = report.warnings
            if report.suggestions:
                metadata["suggestions"] = report.suggestions

        return MetricResult(
            name=self.name,
            value={
                f"max_strain_{unit}": float(np.max(strains_scaled)),
                f"min_strain_{unit}": float(np.min(strains_scaled)),
                f"mean_abs_strain_{unit}": float(np.mean(np.abs(strains_scaled))),
                f"std_strain_{unit}": float(np.std(strains_scaled)),
                f"max_tensile_{unit}": float(np.max(strains_scaled[tensile_mask]))
                if tensile_mask.any()
                else 0.0,
                f"max_compressive_{unit}": float(
                    np.min(strains_scaled[compressive_mask])
                )
                if compressive_mask.any()
                else 0.0,
                f"p95_abs_strain_{unit}": float(
                    np.percentile(np.abs(strains_scaled), 95)
                ),
                f"p99_abs_strain_{unit}": float(
                    np.percentile(np.abs(strains_scaled), 99)
                ),
            },
            units=self.units,
            description=self.description,
            metadata=metadata,
        )

    def get_scalar_field(self) -> ScalarFieldData:
        """Get strain field for visualization.

        Returns:
            ScalarFieldData in configured mode:
            - MESH: Vertex-averaged strains (smooth visualization)
            - EDGES: Direct per-edge strains (accurate edge values)
        """
        edges = self._flex_data.get_edges()
        strains = np.abs(self.compute_strains())
        strains_scaled = strains * self._strain_unit.factor

        if self._visualization_mode == ScalarFieldType.EDGES:
            return ScalarFieldData(
                positions=self._flex_data.get_vertices(),
                scalars=strains_scaled,
                field_type=ScalarFieldType.EDGES,
                field_name="edge_strain",
                units=self._strain_unit.symbol,
                faces=self._flex_data.get_faces(),
                edges=edges,
                metadata={"flexcomp_name": self._flex_data.name},
            )

        # MESH mode: average to vertices
        n_verts = self._flex_data.n_vertices
        vertex_strain_sum = np.zeros(n_verts)
        vertex_strain_count = np.zeros(n_verts)

        np.add.at(vertex_strain_sum, edges[:, 0], strains)
        np.add.at(vertex_strain_sum, edges[:, 1], strains)
        np.add.at(vertex_strain_count, edges[:, 0], 1)
        np.add.at(vertex_strain_count, edges[:, 1], 1)

        vertex_strains = vertex_strain_sum / np.maximum(vertex_strain_count, 1)
        vertex_strains_scaled = vertex_strains * self._strain_unit.factor

        return ScalarFieldData(
            positions=self._flex_data.get_vertices(),
            scalars=vertex_strains_scaled,
            field_type=ScalarFieldType.MESH,
            field_name="edge_strain",
            units=self._strain_unit.symbol,
            faces=self._flex_data.get_faces(),
            metadata={"flexcomp_name": self._flex_data.name},
        )

    def _compute_strains_from_vertices(
        self, rest: NDArray[np.floating], current: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """Compute edge strains from rest and current vertex positions.

        Args:
            rest: (n_verts, 3) rest vertex positions.
            current: (n_verts, 3) current vertex positions.

        Returns:
            (n_edges,) engineering strain per edge.
        """
        edges = self._flex_data.get_edges()

        # Compute rest edge lengths
        rest_v0 = rest[edges[:, 0]]
        rest_v1 = rest[edges[:, 1]]
        rest_lengths = np.linalg.norm(rest_v1 - rest_v0, axis=1)

        # Compute current edge lengths
        curr_v0 = current[edges[:, 0]]
        curr_v1 = current[edges[:, 1]]
        current_lengths = np.linalg.norm(curr_v1 - curr_v0, axis=1)

        # Engineering strain: (L - L0) / L0
        return (current_lengths - rest_lengths) / np.maximum(rest_lengths, 1e-10)

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute edge strain statistics from recorded vertex positions.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with flexvert_xpos data.

        Returns:
            MetricResult with strain statistics over the recording.
        """
        unit = self._strain_unit.symbol if self._strain_unit.symbol else "dimensionless"

        if arrays.flexvert_xpos is None or len(arrays.flexvert_xpos) == 0:
            return MetricResult(
                name=self.name,
                value={
                    f"max_strain_{unit}": 0.0,
                    f"min_strain_{unit}": 0.0,
                    f"mean_abs_strain_{unit}": 0.0,
                    f"std_strain_{unit}": 0.0,
                },
                units=self.units,
                description=self.description,
                metadata={"mode": "vectorized", "frames": arrays.num_frames},
            )

        # Get vertex range for this flex body
        flex_id = self._flex_data.flex_id
        vert_start = int(model.flex_vertadr[flex_id])
        vert_count = int(model.flex_vertnum[flex_id])

        # Extract vertices
        flex_vertices = arrays.flexvert_xpos[:, vert_start : vert_start + vert_count, :]
        rest = self._flex_data.get_rest_positions()

        # Compute strains for each frame
        all_strains = []
        for frame_idx in range(arrays.num_frames):
            current = flex_vertices[frame_idx]
            strains = self._compute_strains_from_vertices(rest, current)
            all_strains.append(strains)

        all_strains_arr = np.array(all_strains)
        all_strains_scaled = all_strains_arr * self._strain_unit.factor

        return MetricResult(
            name=self.name,
            value={
                f"max_strain_{unit}": float(np.max(all_strains_scaled)),
                f"min_strain_{unit}": float(np.min(all_strains_scaled)),
                f"mean_abs_strain_{unit}": float(np.mean(np.abs(all_strains_scaled))),
                f"std_strain_{unit}": float(np.std(all_strains_scaled)),
                f"p95_abs_strain_{unit}": float(
                    np.percentile(np.abs(all_strains_scaled), 95)
                ),
                f"p99_abs_strain_{unit}": float(
                    np.percentile(np.abs(all_strains_scaled), 99)
                ),
            },
            units=self.units,
            description=self.description,
            metadata={
                "flexcomp_name": self._flex_data.name,
                "n_edges": len(self._flex_data.get_edges()),
                "mode": "vectorized",
                "frames": arrays.num_frames,
            },
        )


class EdgeStressMetric(BaseMetric, VisualizableMetric):
    """Measure axial stress along flexcomp mesh edges.

    Converts engineering edge strain to uniaxial stress using
    Hooke's law σ = E·ε. Useful for identifying peak tensile/compressive
    stresses along edges.

    Model Compatibility:
        - CONTINUUM: ✓ Valid - uses proper Young's modulus from model
        - CONSTRAINT: ⚠ Limited - stress assumes continuum elasticity,
          which may not reflect constraint-based mechanics accurately.
          Consider using EdgeStrainMetric for constraint models.

    Visualization modes:
        - MESH: Vertex-averaged stresses (smooth interpolation)
        - EDGES: Direct per-edge stresses (accurate edge values)

    Assumption Verification:
        Optionally verifies assumptions required for accurate stress
        computation. Control with ``verification_flags``:

        - NONE: Skip verification for maximum performance
        - SMALL_STRAIN: Check max strain against threshold
        - FAST (default): Geometry + small strain checks

    Example:
        flex_data = FlexcompData.from_name(model, data, "my_flex")

        # Basic usage (vertex-averaged)
        metric = EdgeStressMetric(flex_data, youngs_modulus=1e6)

        # Direct edge visualization (no averaging)
        metric_edges = EdgeStressMetric(
            flex_data, visualization_mode=ScalarFieldType.EDGES
        )

        # Explicit model type (adds warning if CONSTRAINT)
        metric = EdgeStressMetric(
            flex_data,
            youngs_modulus=1e6,
            flexcomp_model=FlexcompModel.CONTINUUM,
        )
    """

    name = "edge_stress"
    description = "Stress along mesh edges"

    def __init__(
        self,
        flex_data: FlexcompData,
        youngs_modulus: float = 5e6,
        stress_unit: StressUnit = StressUnit.KILOPASCAL,
        visualization_mode: ScalarFieldType = ScalarFieldType.MESH,
        flexcomp_model: FlexcompModel = FlexcompModel.UNKNOWN,
        verification_flags: VerificationFlags = VerificationFlags.FAST,
    ):
        """Initialize edge stress metric.

        Args:
            flex_data: Shared FlexcompData accessor.
            youngs_modulus: Elastic modulus for axial stress (Pa).
            stress_unit: Output unit for stresses (default: kPa).
            visualization_mode: MESH for vertex-averaged (smooth),
                EDGES for direct edge values (accurate). Default: MESH.
            flexcomp_model: Mechanical model type (CONSTRAINT, CONTINUUM,
                HYBRID, or UNKNOWN). If CONSTRAINT, a warning is added
                to metadata since stress metrics assume continuum elasticity.
            verification_flags: VerificationFlags controlling which assumption
                checks to perform. Default: FAST (geometry + simple strain).
        """
        self._flex_data = flex_data
        self.E = youngs_modulus
        self._stress_unit = stress_unit
        self._visualization_mode = visualization_mode
        self._flexcomp_model = flexcomp_model
        self._verification_flags = verification_flags
        self._rest_lengths: Optional[np.ndarray] = None

    @property
    def units(self) -> str:
        """Get current output units."""
        return self._stress_unit.symbol

    def _get_rest_lengths(self) -> np.ndarray:
        """Get cached rest edge lengths."""
        if self._rest_lengths is None:
            rest_positions = self._flex_data.get_rest_positions()
            self._rest_lengths = self._flex_data.compute_edge_lengths(rest_positions)
        return self._rest_lengths

    def reset_rest_lengths(self) -> None:
        """Clear cached rest lengths after rest pose changes."""
        self._rest_lengths = None

    def compute_strains(self) -> np.ndarray:
        """Compute engineering strain per edge (dimensionless)."""
        rest_lengths = self._get_rest_lengths()
        current_lengths = self._flex_data.compute_edge_lengths()

        safe_rest = np.maximum(rest_lengths, 1e-10)
        return (current_lengths - rest_lengths) / safe_rest

    def compute_stresses(self) -> np.ndarray:
        """Compute axial stress per edge in Pascals."""
        return self.E * self.compute_strains()

    def compute(self, **kwargs) -> MetricResult:
        """Compute edge stress statistics.

        Includes assumption verification based on ``verification_flags``.

        Returns:
            MetricResult with stress statistics and verification info.
        """
        stresses = self.compute_stresses()
        stresses_scaled = stresses * self._stress_unit.factor
        unit = self._stress_unit.symbol

        tensile_mask = stresses > 0
        compressive_mask = stresses < 0

        # Build metadata
        metadata = {
            "flexcomp_name": self._flex_data.name,
            "n_edges": len(stresses),
            "youngs_modulus_Pa": self.E,
            "stress_unit": unit,
            "flexcomp_model": self._flexcomp_model.value,
        }

        # Add warning for constraint-based models
        if self._flexcomp_model == FlexcompModel.CONSTRAINT:
            metadata["model_warning"] = (
                "Stress metrics assume continuum elasticity (σ = E·ε). "
                "For constraint-based flexcomps, stress values may not reflect "
                "actual internal forces. Consider using EdgeStrainMetric instead."
            )

        # Verify assumptions if requested
        if self._verification_flags != VerificationFlags.NONE:
            report = self._flex_data.verify_assumptions(
                flags=self._verification_flags,
            )
            metadata["assumptions_valid"] = report.is_valid
            metadata["chi_nu"] = report.chi_nu
            metadata["chi_E"] = report.chi_E
            if report.warnings:
                metadata.setdefault("warnings", []).extend(report.warnings)
            if report.suggestions:
                metadata["suggestions"] = report.suggestions

        return MetricResult(
            name=self.name,
            value={
                f"max_stress_{unit}": float(np.max(stresses_scaled)),
                f"min_stress_{unit}": float(np.min(stresses_scaled)),
                f"mean_abs_stress_{unit}": float(np.mean(np.abs(stresses_scaled))),
                f"std_stress_{unit}": float(np.std(stresses_scaled)),
                f"max_tensile_{unit}": float(np.max(stresses_scaled[tensile_mask]))
                if tensile_mask.any()
                else 0.0,
                f"max_compressive_{unit}": float(
                    np.min(stresses_scaled[compressive_mask])
                )
                if compressive_mask.any()
                else 0.0,
                f"p95_abs_stress_{unit}": float(
                    np.percentile(np.abs(stresses_scaled), 95)
                ),
                f"p99_abs_stress_{unit}": float(
                    np.percentile(np.abs(stresses_scaled), 99)
                ),
            },
            units=self.units,
            description=self.description,
            metadata=metadata,
        )

    def get_scalar_field(self) -> ScalarFieldData:
        """Get edge stress field for visualization.

        Returns:
            ScalarFieldData in configured mode:
            - MESH: Vertex-averaged stresses (smooth visualization)
            - EDGES: Direct per-edge stresses (accurate edge values)
        """
        edges = self._flex_data.get_edges()
        stresses = np.abs(self.compute_stresses())
        stresses_scaled = stresses * self._stress_unit.factor

        if self._visualization_mode == ScalarFieldType.EDGES:
            return ScalarFieldData(
                positions=self._flex_data.get_vertices(),
                scalars=stresses_scaled,
                field_type=ScalarFieldType.EDGES,
                field_name="edge_stress",
                units=self._stress_unit.symbol,
                faces=self._flex_data.get_faces(),
                edges=edges,
                metadata={
                    "flexcomp_name": self._flex_data.name,
                    "youngs_modulus_Pa": self.E,
                },
            )

        # MESH mode: average to vertices
        n_verts = self._flex_data.n_vertices
        vertex_stress_sum = np.zeros(n_verts)
        vertex_stress_count = np.zeros(n_verts)

        np.add.at(vertex_stress_sum, edges[:, 0], stresses)
        np.add.at(vertex_stress_sum, edges[:, 1], stresses)
        np.add.at(vertex_stress_count, edges[:, 0], 1)
        np.add.at(vertex_stress_count, edges[:, 1], 1)

        vertex_stresses = vertex_stress_sum / np.maximum(vertex_stress_count, 1)
        vertex_stresses_scaled = vertex_stresses * self._stress_unit.factor

        return ScalarFieldData(
            positions=self._flex_data.get_vertices(),
            scalars=vertex_stresses_scaled,
            field_type=ScalarFieldType.MESH,
            field_name="edge_stress",
            units=self._stress_unit.symbol,
            faces=self._flex_data.get_faces(),
            metadata={
                "flexcomp_name": self._flex_data.name,
                "youngs_modulus_Pa": self.E,
            },
        )

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute edge stress statistics from recorded vertex positions.

        Delegates to EdgeStrainMetric for strain computation and multiplies by E.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with flexvert_xpos data.

        Returns:
            MetricResult with stress statistics over the recording.
        """
        unit = self._stress_unit.symbol

        if arrays.flexvert_xpos is None or len(arrays.flexvert_xpos) == 0:
            return MetricResult(
                name=self.name,
                value={
                    f"max_stress_{unit}": 0.0,
                    f"min_stress_{unit}": 0.0,
                    f"mean_abs_stress_{unit}": 0.0,
                    f"std_stress_{unit}": 0.0,
                },
                units=self.units,
                description=self.description,
                metadata={"mode": "vectorized", "frames": arrays.num_frames},
            )

        # Get vertex range for this flex body
        flex_id = self._flex_data.flex_id
        vert_start = int(model.flex_vertadr[flex_id])
        vert_count = int(model.flex_vertnum[flex_id])

        # Extract vertices
        flex_vertices = arrays.flexvert_xpos[:, vert_start : vert_start + vert_count, :]
        rest = self._flex_data.get_rest_positions()
        edges = self._flex_data.get_edges()

        # Compute rest edge lengths
        rest_v0 = rest[edges[:, 0]]
        rest_v1 = rest[edges[:, 1]]
        rest_lengths = np.linalg.norm(rest_v1 - rest_v0, axis=1)

        # Compute stresses for each frame
        all_stresses = []
        for frame_idx in range(arrays.num_frames):
            current = flex_vertices[frame_idx]
            curr_v0 = current[edges[:, 0]]
            curr_v1 = current[edges[:, 1]]
            current_lengths = np.linalg.norm(curr_v1 - curr_v0, axis=1)
            strains = (current_lengths - rest_lengths) / np.maximum(rest_lengths, 1e-10)
            stresses = self.E * strains
            all_stresses.append(stresses)

        all_stresses_arr = np.array(all_stresses)
        all_stresses_scaled = all_stresses_arr * self._stress_unit.factor

        return MetricResult(
            name=self.name,
            value={
                f"max_stress_{unit}": float(np.max(all_stresses_scaled)),
                f"min_stress_{unit}": float(np.min(all_stresses_scaled)),
                f"mean_abs_stress_{unit}": float(np.mean(np.abs(all_stresses_scaled))),
                f"std_stress_{unit}": float(np.std(all_stresses_scaled)),
                f"p95_abs_stress_{unit}": float(
                    np.percentile(np.abs(all_stresses_scaled), 95)
                ),
                f"p99_abs_stress_{unit}": float(
                    np.percentile(np.abs(all_stresses_scaled), 99)
                ),
            },
            units=self.units,
            description=self.description,
            metadata={
                "flexcomp_name": self._flex_data.name,
                "youngs_modulus_Pa": self.E,
                "mode": "vectorized",
                "frames": arrays.num_frames,
            },
        )


class ElementStrainMetric(BaseMetric, VisualizableMetric):
    """Full strain tensor analysis per element.

    Computes the Green-Lagrange strain tensor E = 0.5*(F^T F - I) for each
    element, where F is the deformation gradient. Reports von Mises equivalent
    strain for scalar visualization.

    Supports both element types:
        - Triangles (dim=2): 2D plane-strain assumption
        - Tetrahedra (dim=3): Full 3D strain tensor

    Visualization modes:
        - CELLS: Per-element values (accurate, shows distinct element colors)
        - MESH: Vertex-averaged values (smooth interpolation across surface)

    Assumption Verification:
        Optionally verifies the assumptions required for accurate strain
        tensor computation. Control with ``verification_flags``:

        - NONE: Skip verification for maximum performance
        - SMALL_STRAIN: Check max strain against threshold
        - AFFINE_SIMPLE: Check strain variance within elements
        - FAST (default): Geometry + small strain checks

    Example:
        flex_data = FlexcompData.from_name(model, data, "my_flex")
        flex_data.reset_rest_positions()

        metric = ElementStrainMetric(flex_data)
        result = metric.compute()

        # With Poisson's ratio for stress estimation
        metric = ElementStrainMetric(flex_data, poisson_ratio=0.45)

        # Use dimensionless strain
        metric = ElementStrainMetric(flex_data, strain_unit=StrainUnit.DIMENSIONLESS)

        # Use per-element visualization (default)
        metric = ElementStrainMetric(flex_data, visualization_mode=ScalarFieldType.CELLS)

        # Use vertex-averaged visualization (smooth)
        metric = ElementStrainMetric(flex_data, visualization_mode=ScalarFieldType.MESH)
    """

    name = "element_strain"
    description = "Element-wise von Mises equivalent strain"

    def __init__(
        self,
        flex_data: FlexcompData,
        poisson_ratio: Optional[float] = None,
        strain_unit: StrainUnit = StrainUnit.PERCENT,
        visualization_mode: ScalarFieldType = ScalarFieldType.CELLS,
        verification_flags: VerificationFlags = VerificationFlags.NONE,
    ):
        """Initialize element strain metric.

        Args:
            flex_data: Shared FlexcompData accessor.
            poisson_ratio: Optional Poisson's ratio for stress estimation.
                If None, uses pure strain-based von Mises.
            strain_unit: Output unit for strains (default: %).
            visualization_mode: CELLS for per-element data (accurate),
                MESH for vertex-averaged (smooth). Default: CELLS.
            verification_flags: VerificationFlags controlling which assumption
                checks to perform. Default: NONE (strain metrics are often
                used to *observe* large strains, not assume they're small).
        """
        self._flex_data = flex_data
        self._poisson_ratio = poisson_ratio
        self._strain_unit = strain_unit
        self._visualization_mode = visualization_mode
        self._verification_flags = verification_flags

    @property
    def units(self) -> str:
        """Get current output units."""
        return self._strain_unit.symbol

    def _average_element_to_vertex(self, element_values: np.ndarray) -> np.ndarray:
        """Average per-element values to vertices.

        Computes vertex values by averaging contributions from all elements
        sharing each vertex. Used for smooth visualization in MESH mode.

        Args:
            element_values: (E,) array of per-element scalar values.

        Returns:
            (V,) array of vertex-averaged values.
        """
        conn = self._flex_data.get_element_connectivity()
        n_verts = self._flex_data.n_vertices

        vertex_sum = np.zeros(n_verts)
        vertex_count = np.zeros(n_verts)

        for v_col in range(conn.shape[1]):
            np.add.at(vertex_sum, conn[:, v_col], element_values)
            np.add.at(vertex_count, conn[:, v_col], 1)

        return vertex_sum / np.maximum(vertex_count, 1)

    def _compute_deformation_gradients_2d(
        self,
        rest: np.ndarray,
        current: np.ndarray,
        conn: np.ndarray,
    ) -> np.ndarray:
        """Compute deformation gradients for triangular elements.

        Uses plane-strain assumption: F is 2x2 in-plane, with F33=1.

        Args:
            rest: (N, 3) rest vertex positions.
            current: (N, 3) current vertex positions.
            conn: (E, 3) element connectivity.

        Returns:
            (E, 3, 3) deformation gradient tensors.
        """
        n_elems = len(conn)

        # Get vertex positions per element
        r0, r1, r2 = rest[conn[:, 0]], rest[conn[:, 1]], rest[conn[:, 2]]
        c0, c1, c2 = current[conn[:, 0]], current[conn[:, 1]], current[conn[:, 2]]

        # Build reference frame from rest configuration
        # Edge vectors in rest configuration
        e1_rest = r1 - r0  # (E, 3)
        e2_rest = r2 - r0  # (E, 3)

        # Edge vectors in current configuration
        e1_curr = c1 - c0  # (E, 3)
        e2_curr = c2 - c0  # (E, 3)

        # Build local 2D coordinate system from rest triangle
        # x-axis along e1, y-axis perpendicular in plane
        e1_norm = np.linalg.norm(e1_rest, axis=1, keepdims=True)
        x_axis = e1_rest / np.maximum(e1_norm, 1e-10)
        normal = np.cross(e1_rest, e2_rest)
        normal_norm = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = normal / np.maximum(normal_norm, 1e-10)
        y_axis = np.cross(normal, x_axis)

        # Project edges to 2D local coordinates
        # Rest: [e1·x, e1·y; e2·x, e2·y]
        rest_2d = np.zeros((n_elems, 2, 2))
        rest_2d[:, 0, 0] = np.sum(e1_rest * x_axis, axis=1)
        rest_2d[:, 0, 1] = np.sum(e1_rest * y_axis, axis=1)
        rest_2d[:, 1, 0] = np.sum(e2_rest * x_axis, axis=1)
        rest_2d[:, 1, 1] = np.sum(e2_rest * y_axis, axis=1)

        # Current: same projection using rest axes
        curr_2d = np.zeros((n_elems, 2, 2))
        curr_2d[:, 0, 0] = np.sum(e1_curr * x_axis, axis=1)
        curr_2d[:, 0, 1] = np.sum(e1_curr * y_axis, axis=1)
        curr_2d[:, 1, 0] = np.sum(e2_curr * x_axis, axis=1)
        curr_2d[:, 1, 1] = np.sum(e2_curr * y_axis, axis=1)

        # F_2d = curr_2d @ inv(rest_2d)
        # Vectorized 2x2 inverse
        det = rest_2d[:, 0, 0] * rest_2d[:, 1, 1] - rest_2d[:, 0, 1] * rest_2d[:, 1, 0]
        det = np.maximum(np.abs(det), 1e-10) * np.sign(det + 1e-10)

        rest_inv = np.zeros_like(rest_2d)
        rest_inv[:, 0, 0] = rest_2d[:, 1, 1] / det
        rest_inv[:, 0, 1] = -rest_2d[:, 0, 1] / det
        rest_inv[:, 1, 0] = -rest_2d[:, 1, 0] / det
        rest_inv[:, 1, 1] = rest_2d[:, 0, 0] / det

        F_2d = np.einsum("eij,ejk->eik", curr_2d, rest_inv)

        # Embed in 3x3 with F33=1 (plane strain)
        F = np.zeros((n_elems, 3, 3))
        F[:, :2, :2] = F_2d
        F[:, 2, 2] = 1.0

        return F

    def _compute_deformation_gradients_3d(
        self,
        rest: np.ndarray,
        current: np.ndarray,
        conn: np.ndarray,
    ) -> np.ndarray:
        """Compute deformation gradients for tetrahedral elements.

        Args:
            rest: (N, 3) rest vertex positions.
            current: (N, 3) current vertex positions.
            conn: (E, 4) element connectivity.

        Returns:
            (E, 3, 3) deformation gradient tensors.
        """
        # Get vertex positions
        r0 = rest[conn[:, 0]]
        r1 = rest[conn[:, 1]]
        r2 = rest[conn[:, 2]]
        r3 = rest[conn[:, 3]]

        c0 = current[conn[:, 0]]
        c1 = current[conn[:, 1]]
        c2 = current[conn[:, 2]]
        c3 = current[conn[:, 3]]

        # Build shape matrices
        # Ds = [c1-c0, c2-c0, c3-c0]^T (deformed)
        # Dm = [r1-r0, r2-r0, r3-r0]^T (rest)
        # F = Ds @ inv(Dm)

        Ds = np.stack([c1 - c0, c2 - c0, c3 - c0], axis=-1)  # (E, 3, 3)
        Dm = np.stack([r1 - r0, r2 - r0, r3 - r0], axis=-1)  # (E, 3, 3)

        # Vectorized 3x3 inverse
        Dm_inv = np.linalg.inv(Dm)

        # F = Ds @ Dm_inv
        F = np.einsum("eij,ejk->eik", Ds, Dm_inv)

        return F

    def compute_strain_tensors(self) -> np.ndarray:
        """Compute Green-Lagrange strain tensors per element.

        E = 0.5 * (F^T @ F - I)

        Returns:
            (E, 3, 3) strain tensors.
        """
        rest = self._flex_data.get_rest_positions()
        current = self._flex_data.get_vertices()
        conn = self._flex_data.get_element_connectivity()

        if self._flex_data.dim == 2:
            F = self._compute_deformation_gradients_2d(rest, current, conn)
        else:
            F = self._compute_deformation_gradients_3d(rest, current, conn)

        # Green-Lagrange strain: E = 0.5 * (F^T @ F - I)
        FtF = np.einsum("eji,ejk->eik", F, F)  # F^T @ F
        identity = np.eye(3)[np.newaxis, :, :]
        E = 0.5 * (FtF - identity)

        return E

    def compute_von_mises_strain(self) -> np.ndarray:
        """Compute von Mises equivalent strain per element.

        For strain tensor E with components Eij:
        ε_vm = sqrt(2/3 * E:E) for deviatoric strain

        Returns:
            (E,) array of von Mises equivalent strains.
        """
        E = self.compute_strain_tensors()

        # Deviatoric strain: E_dev = E - (1/3)*tr(E)*I
        trace_E = np.trace(E, axis1=1, axis2=2)
        identity = np.eye(3)[np.newaxis, :, :]
        E_dev = E - (trace_E[:, np.newaxis, np.newaxis] / 3.0) * identity

        # Von Mises: sqrt(2/3 * E_dev:E_dev)
        E_dev_sq = np.einsum("eij,eij->e", E_dev, E_dev)
        von_mises = np.sqrt(2.0 / 3.0 * E_dev_sq)

        return von_mises

    def compute(self, **kwargs) -> MetricResult:
        """Compute element strain metrics.

        Includes assumption verification based on ``verification_flags``.

        Returns:
            MetricResult with strain statistics and verification info.
        """
        von_mises = self.compute_von_mises_strain()
        von_mises_scaled = von_mises * self._strain_unit.factor
        unit = self._strain_unit.symbol if self._strain_unit.symbol else "dimensionless"

        # Build metadata
        metadata = {
            "flexcomp_name": self._flex_data.name,
            "n_elements": self._flex_data.n_elements,
            "element_type": "triangle" if self._flex_data.dim == 2 else "tetrahedron",
            "poisson_ratio": self._poisson_ratio,
        }

        # Verify assumptions if requested
        if self._verification_flags != VerificationFlags.NONE:
            report = self._flex_data.verify_assumptions(
                flags=self._verification_flags,
            )
            metadata["assumptions_valid"] = report.is_valid
            metadata["chi_nu"] = report.chi_nu
            metadata["chi_E"] = report.chi_E
            if report.warnings:
                metadata["warnings"] = report.warnings
            if report.suggestions:
                metadata["suggestions"] = report.suggestions

        return MetricResult(
            name=self.name,
            value={
                f"max_von_mises_{unit}": float(np.max(von_mises_scaled)),
                f"mean_von_mises_{unit}": float(np.mean(von_mises_scaled)),
                f"std_von_mises_{unit}": float(np.std(von_mises_scaled)),
                f"p95_von_mises_{unit}": float(np.percentile(von_mises_scaled, 95)),
                f"p99_von_mises_{unit}": float(np.percentile(von_mises_scaled, 99)),
            },
            units=self.units,
            description=self.description,
            metadata=metadata,
        )

    def get_scalar_field(self) -> ScalarFieldData:
        """Get strain field for visualization.

        Returns per-element (CELLS) or vertex-averaged (MESH) data based on
        visualization_mode setting.

        Returns:
            ScalarFieldData with strains in configured units and mode.
        """
        von_mises = self.compute_von_mises_strain()
        von_mises_scaled = von_mises * self._strain_unit.factor

        element_type = "triangle" if self._flex_data.dim == 2 else "tetrahedron"

        if self._visualization_mode == ScalarFieldType.CELLS:
            return ScalarFieldData(
                positions=self._flex_data.get_vertices(),
                scalars=von_mises_scaled,
                field_type=ScalarFieldType.CELLS,
                field_name="element_strain",
                units=self._strain_unit.symbol,
                faces=self._flex_data.get_faces(),
                metadata={
                    "flexcomp_name": self._flex_data.name,
                    "element_type": element_type,
                },
            )

        # MESH mode: use helper for vertex averaging
        vertex_strains = self._average_element_to_vertex(von_mises_scaled)

        return ScalarFieldData(
            positions=self._flex_data.get_vertices(),
            scalars=vertex_strains,
            field_type=ScalarFieldType.MESH,
            field_name="element_strain",
            units=self._strain_unit.symbol,
            faces=self._flex_data.get_faces(),
            metadata={
                "flexcomp_name": self._flex_data.name,
                "element_type": element_type,
            },
        )

    def _compute_strain_from_vertices(
        self, rest: NDArray[np.floating], current: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """Compute von Mises strain from rest and current vertex positions.

        Args:
            rest: (n_verts, 3) rest vertex positions.
            current: (n_verts, 3) current vertex positions.

        Returns:
            (n_elements,) von Mises strain per element.
        """
        conn = self._flex_data.get_element_connectivity()

        if self._flex_data.dim == 2:
            F = self._compute_deformation_gradients_2d(rest, current, conn)
        else:
            F = self._compute_deformation_gradients_3d(rest, current, conn)

        # Green-Lagrange strain: E = 0.5 * (F^T @ F - I)
        FtF = np.einsum("eji,ejk->eik", F, F)
        identity = np.eye(3)[np.newaxis, :, :]
        E = 0.5 * (FtF - identity)

        # Deviatoric strain
        trace_E = np.trace(E, axis1=1, axis2=2)
        E_dev = E - (trace_E[:, np.newaxis, np.newaxis] / 3.0) * identity

        # Von Mises: sqrt(2/3 * E_dev:E_dev)
        E_dev_sq = np.einsum("eij,eij->e", E_dev, E_dev)
        von_mises = np.sqrt(2.0 / 3.0 * E_dev_sq)

        return von_mises

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute element strain statistics from recorded vertex positions.

        Processes flexvert_xpos arrays to compute von Mises strain per element
        across all recorded frames.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with flexvert_xpos data.

        Returns:
            MetricResult with strain statistics over the recording.
        """
        unit = self._strain_unit.symbol if self._strain_unit.symbol else "dimensionless"

        if arrays.flexvert_xpos is None or len(arrays.flexvert_xpos) == 0:
            return MetricResult(
                name=self.name,
                value={
                    f"max_von_mises_{unit}": 0.0,
                    f"mean_von_mises_{unit}": 0.0,
                    f"std_von_mises_{unit}": 0.0,
                    f"p95_von_mises_{unit}": 0.0,
                    f"p99_von_mises_{unit}": 0.0,
                },
                units=self.units,
                description=self.description,
                metadata={"mode": "vectorized", "frames": arrays.num_frames},
            )

        # Get vertex range for this flex body
        flex_id = self._flex_data.flex_id
        vert_start = int(model.flex_vertadr[flex_id])
        vert_count = int(model.flex_vertnum[flex_id])

        # Extract vertices for this flex body across all frames
        flex_vertices = arrays.flexvert_xpos[:, vert_start : vert_start + vert_count, :]
        rest = self._flex_data.get_rest_positions()

        # Compute strains for each frame
        all_strains = []
        for frame_idx in range(arrays.num_frames):
            current = flex_vertices[frame_idx]
            von_mises = self._compute_strain_from_vertices(rest, current)
            all_strains.append(von_mises)

        all_strains_arr = np.array(all_strains)  # (num_frames, n_elements)
        all_strains_scaled = all_strains_arr * self._strain_unit.factor

        return MetricResult(
            name=self.name,
            value={
                f"max_von_mises_{unit}": float(np.max(all_strains_scaled)),
                f"mean_von_mises_{unit}": float(np.mean(all_strains_scaled)),
                f"std_von_mises_{unit}": float(np.std(all_strains_scaled)),
                f"p95_von_mises_{unit}": float(np.percentile(all_strains_scaled, 95)),
                f"p99_von_mises_{unit}": float(np.percentile(all_strains_scaled, 99)),
            },
            units=self.units,
            description=self.description,
            metadata={
                "flexcomp_name": self._flex_data.name,
                "n_elements": self._flex_data.n_elements,
                "element_type": "triangle"
                if self._flex_data.dim == 2
                else "tetrahedron",
                "mode": "vectorized",
                "frames": arrays.num_frames,
            },
        )


class ElementStressMetric(BaseMetric, VisualizableMetric):
    """Element-wise von Mises equivalent stress.

    Converts element Green-Lagrange strain to Cauchy stress using
    isotropic linear elasticity (Hooke's law). Supports both triangles
    (plane strain embedding) and tetrahedra. Provides per-element (CELLS)
    or vertex-averaged (MESH) visualization.

    The stress tensor is computed via:
        σ = 2μE + λtr(E)I

    where E is the Green-Lagrange strain tensor, μ and λ are Lamé
    parameters derived from Young's modulus and Poisson's ratio.

    Model Compatibility:
        - CONTINUUM: ✓ Valid - uses proper material properties from model
        - CONSTRAINT: ⚠ Limited - stress assumes continuum elasticity,
          which may not reflect constraint-based mechanics accurately.
          Consider using ElementStrainMetric for constraint models.

    Visualization modes:
        - CELLS: Per-element stress values (accurate element-wise data)
        - MESH: Vertex-averaged stress values (smooth visualization)

    Assumption Verification:
        Optionally verifies assumptions required for accurate stress
        computation. Control with ``verification_flags``:

        - NONE: Skip verification for maximum performance
        - SMALL_STRAIN: Check max strain against threshold
        - FAST (default): Geometry + small strain checks
        - ALL: Full verification including affine deformation

    Note:
        This metric uses composition with ElementStrainMetric internally
        to compute strain tensors, avoiding code duplication.

    Example:
        flex_data = FlexcompData.from_name(model, data, "my_flex")

        # Basic usage with default stress unit (kPa)
        metric = ElementStressMetric(flex_data, youngs_modulus=1e6)
        result = metric.compute()

        # Specify Poisson's ratio and stress unit
        metric = ElementStressMetric(
            flex_data,
            youngs_modulus=1e6,
            poisson_ratio=0.45,
            stress_unit=StressUnit.MEGAPASCAL,
        )

        # Explicit model type (adds warning if CONSTRAINT)
        metric = ElementStressMetric(
            flex_data,
            youngs_modulus=1e6,
            flexcomp_model=FlexcompModel.CONTINUUM,
        )
    """

    name = "element_stress"
    description = "Element-wise von Mises equivalent stress"

    def __init__(
        self,
        flex_data: FlexcompData,
        youngs_modulus: float = 5e6,
        poisson_ratio: float = 0.3,
        stress_unit: StressUnit = StressUnit.KILOPASCAL,
        visualization_mode: ScalarFieldType = ScalarFieldType.CELLS,
        flexcomp_model: FlexcompModel = FlexcompModel.UNKNOWN,
        verification_flags: VerificationFlags = VerificationFlags.FAST,
    ):
        """Initialize element stress metric.

        Args:
            flex_data: Shared FlexcompData accessor.
            youngs_modulus: Elastic modulus (Pa). Default: 1 MPa.
            poisson_ratio: Poisson's ratio for isotropic elasticity.
                Required for stress computation. Default: 0.3.
            stress_unit: Output unit for stresses (default: kPa).
            visualization_mode: CELLS (per-element) or MESH (vertex-averaged).
            flexcomp_model: Mechanical model type (CONSTRAINT, CONTINUUM,
                HYBRID, or UNKNOWN). If CONSTRAINT, a warning is added
                to metadata since stress metrics assume continuum elasticity.
            verification_flags: VerificationFlags controlling which assumption
                checks to perform. Default: FAST (geometry + simple strain).

        Raises:
            ValueError: If poisson_ratio is None.
        """
        if poisson_ratio is None:
            raise ValueError("poisson_ratio is required for stress computation")

        self._flex_data = flex_data
        self._youngs_modulus = youngs_modulus
        self._poisson_ratio = poisson_ratio
        self._stress_unit = stress_unit
        self._visualization_mode = visualization_mode
        self._flexcomp_model = flexcomp_model
        self._verification_flags = verification_flags

        # Use composition: delegate strain computation to ElementStrainMetric
        self._element_strain = ElementStrainMetric(
            flex_data,
            poisson_ratio=poisson_ratio,
            visualization_mode=visualization_mode,
        )

        # Precompute Lamé parameters
        nu = poisson_ratio
        self._lambda = youngs_modulus * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self._mu = youngs_modulus / (2.0 * (1.0 + nu))

    @property
    def units(self) -> str:
        """Get current output units."""
        return self._stress_unit.symbol

    def compute_strain_tensors(self) -> np.ndarray:
        """Compute Green-Lagrange strain tensors per element.

        Delegates to internal ElementStrainMetric instance.

        Returns:
            (E, 3, 3) strain tensors.
        """
        return self._element_strain.compute_strain_tensors()

    def compute_stress_tensors(self) -> np.ndarray:
        """Compute Cauchy stress tensors using isotropic Hooke's law.

        σ = 2μE + λtr(E)I

        where μ and λ are Lamé parameters.

        Returns:
            (E, 3, 3) stress tensors in Pa.
        """
        E_tensor = self.compute_strain_tensors()

        trace_E = np.trace(E_tensor, axis1=1, axis2=2)
        identity = np.eye(3)[np.newaxis, :, :]

        sigma = (
            2.0 * self._mu * E_tensor
            + self._lambda * trace_E[:, np.newaxis, np.newaxis] * identity
        )
        return sigma

    def compute_von_mises_stress(self) -> np.ndarray:
        """Compute von Mises equivalent stress per element (Pa)."""
        sigma = self.compute_stress_tensors()

        trace_sigma = np.trace(sigma, axis1=1, axis2=2)
        identity = np.eye(3)[np.newaxis, :, :]
        sigma_dev = sigma - (trace_sigma[:, np.newaxis, np.newaxis] / 3.0) * identity

        sigma_dev_sq = np.einsum("eij,eij->e", sigma_dev, sigma_dev)
        von_mises = np.sqrt(1.5 * sigma_dev_sq)  # sqrt(3/2 * s:s)
        return von_mises

    def compute(self, **kwargs) -> MetricResult:
        """Compute element stress statistics.

        Includes assumption verification based on ``verification_flags``.

        Returns:
            MetricResult with stress statistics and verification info.
        """
        von_mises = self.compute_von_mises_stress()
        von_mises_scaled = von_mises * self._stress_unit.factor
        unit = self._stress_unit.symbol

        # Build metadata
        metadata = {
            "flexcomp_name": self._flex_data.name,
            "n_elements": self._flex_data.n_elements,
            "element_type": "triangle" if self._flex_data.dim == 2 else "tetrahedron",
            "youngs_modulus_Pa": self._youngs_modulus,
            "poisson_ratio": self._poisson_ratio,
            "flexcomp_model": self._flexcomp_model.value,
        }

        # Add warning for constraint-based models
        if self._flexcomp_model == FlexcompModel.CONSTRAINT:
            metadata["model_warning"] = (
                "Stress metrics assume continuum elasticity (σ = 2μE + λtr(E)I). "
                "For constraint-based flexcomps, stress values may not reflect "
                "actual internal forces. Consider using ElementStrainMetric instead."
            )

        # Verify assumptions if requested
        if self._verification_flags != VerificationFlags.NONE:
            report = self._flex_data.verify_assumptions(
                flags=self._verification_flags,
            )
            metadata["assumptions_valid"] = report.is_valid
            metadata["chi_nu"] = report.chi_nu
            metadata["chi_E"] = report.chi_E
            if report.warnings:
                metadata.setdefault("warnings", []).extend(report.warnings)
            if report.suggestions:
                metadata["suggestions"] = report.suggestions

        return MetricResult(
            name=self.name,
            value={
                f"max_von_mises_{unit}": float(np.max(von_mises_scaled)),
                f"mean_von_mises_{unit}": float(np.mean(von_mises_scaled)),
                f"std_von_mises_{unit}": float(np.std(von_mises_scaled)),
                f"p95_von_mises_{unit}": float(np.percentile(von_mises_scaled, 95)),
                f"p99_von_mises_{unit}": float(np.percentile(von_mises_scaled, 99)),
            },
            units=self.units,
            description=self.description,
            metadata=metadata,
        )

    def get_scalar_field(self) -> ScalarFieldData:
        """Get stress field for visualization in configured mode."""
        von_mises = self.compute_von_mises_stress()
        von_mises_scaled = von_mises * self._stress_unit.factor

        element_type = "triangle" if self._flex_data.dim == 2 else "tetrahedron"

        if self._visualization_mode == ScalarFieldType.CELLS:
            return ScalarFieldData(
                positions=self._flex_data.get_vertices(),
                scalars=von_mises_scaled,
                field_type=ScalarFieldType.CELLS,
                field_name="element_stress",
                units=self._stress_unit.symbol,
                faces=self._flex_data.get_faces(),
                metadata={
                    "flexcomp_name": self._flex_data.name,
                    "element_type": element_type,
                    "youngs_modulus_Pa": self._youngs_modulus,
                    "poisson_ratio": self._poisson_ratio,
                },
            )

        # MESH mode: delegate vertex averaging to internal ElementStrainMetric
        vertex_stresses = self._element_strain._average_element_to_vertex(
            von_mises_scaled
        )

        return ScalarFieldData(
            positions=self._flex_data.get_vertices(),
            scalars=vertex_stresses,
            field_type=ScalarFieldType.MESH,
            field_name="element_stress",
            units=self._stress_unit.symbol,
            faces=self._flex_data.get_faces(),
            metadata={
                "flexcomp_name": self._flex_data.name,
                "element_type": element_type,
                "youngs_modulus_Pa": self._youngs_modulus,
                "poisson_ratio": self._poisson_ratio,
            },
        )

    def get_yield_ratio_field(self, yield_strength: float) -> ScalarFieldData:
        """Get yield ratio field for visualization.

        Computes the ratio σ_vm / σ_y per element, where values >= 1.0
        indicate yielding according to the von Mises yield criterion.

        Args:
            yield_strength: Material yield strength in Pascals.

        Returns:
            ScalarFieldData with yield ratios (dimensionless).
            Values >= 1.0 indicate yielding elements.

        Example:
            # Silicone rubber yield strength ~2 MPa
            field = metric.get_yield_ratio_field(yield_strength=2e6)

            # Visualize with appropriate colormap
            visualizer = MeshVisualizer(cmap="RdYlGn_r", clim=(0, 2))
            visualizer.plot(field)  # Green=safe, Red=yielding
        """
        von_mises = self.compute_von_mises_stress()  # Pa
        yield_ratio = von_mises / yield_strength

        element_type = "triangle" if self._flex_data.dim == 2 else "tetrahedron"

        if self._visualization_mode == ScalarFieldType.CELLS:
            return ScalarFieldData(
                positions=self._flex_data.get_vertices(),
                scalars=yield_ratio,
                field_type=ScalarFieldType.CELLS,
                field_name="yield_ratio",
                units="",
                faces=self._flex_data.get_faces(),
                metadata={
                    "flexcomp_name": self._flex_data.name,
                    "element_type": element_type,
                    "yield_strength_Pa": yield_strength,
                    "n_yielding": int(np.sum(yield_ratio >= 1.0)),
                    "fraction_yielding": float(np.mean(yield_ratio >= 1.0)),
                    "max_yield_ratio": float(np.max(yield_ratio)),
                    "safety_factor": float(1.0 / np.max(yield_ratio))
                    if np.max(yield_ratio) > 0
                    else float("inf"),
                },
            )

        # MESH mode: delegate vertex averaging to internal ElementStrainMetric
        vertex_ratios = self._element_strain._average_element_to_vertex(yield_ratio)

        return ScalarFieldData(
            positions=self._flex_data.get_vertices(),
            scalars=vertex_ratios,
            field_type=ScalarFieldType.MESH,
            field_name="yield_ratio",
            units="",
            faces=self._flex_data.get_faces(),
            metadata={
                "flexcomp_name": self._flex_data.name,
                "element_type": element_type,
                "yield_strength_Pa": yield_strength,
                "n_yielding_elements": int(np.sum(yield_ratio >= 1.0)),
                "fraction_yielding": float(np.mean(yield_ratio >= 1.0)),
                "max_yield_ratio": float(np.max(yield_ratio)),
                "safety_factor": float(1.0 / np.max(yield_ratio))
                if np.max(yield_ratio) > 0
                else float("inf"),
            },
        )

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute element stress statistics from recorded vertex positions.

        Delegates to ElementStrainMetric for strain computation and applies
        stress conversion.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with flexvert_xpos data.

        Returns:
            MetricResult with stress statistics over the recording.
        """
        # Compute strains from ElementStrainMetric
        strain_result = self._element_strain.compute_from_recording(model, arrays)

        # Convert strain to stress via multiplier (E for rough approximation)
        # σ_vm ≈ E × ε_vm for incompressible materials
        scale_factor = self._youngs_modulus * self._stress_unit.factor
        unit = self._stress_unit.symbol

        # Get strain values and convert to stress estimates
        strain_values = strain_result.values
        strain_unit = self._element_strain._strain_unit.symbol or "dimensionless"

        def convert_strain_to_stress(strain_val: float) -> float:
            # strain values are already scaled by strain_unit.factor
            # Undo the strain scaling, multiply by E, apply stress scaling
            raw_strain = strain_val / self._element_strain._strain_unit.factor
            return float(raw_strain * scale_factor)

        return MetricResult(
            name=self.name,
            value={
                f"max_von_mises_{unit}": convert_strain_to_stress(
                    strain_values.get(f"max_von_mises_{strain_unit}", 0.0)
                ),
                f"mean_von_mises_{unit}": convert_strain_to_stress(
                    strain_values.get(f"mean_von_mises_{strain_unit}", 0.0)
                ),
                f"std_von_mises_{unit}": convert_strain_to_stress(
                    strain_values.get(f"std_von_mises_{strain_unit}", 0.0)
                ),
                f"p95_von_mises_{unit}": convert_strain_to_stress(
                    strain_values.get(f"p95_von_mises_{strain_unit}", 0.0)
                ),
                f"p99_von_mises_{unit}": convert_strain_to_stress(
                    strain_values.get(f"p99_von_mises_{strain_unit}", 0.0)
                ),
            },
            units=self.units,
            description=self.description,
            metadata={
                "flexcomp_name": self._flex_data.name,
                "youngs_modulus_Pa": self._youngs_modulus,
                "poisson_ratio": self._poisson_ratio,
                "mode": "vectorized",
                "frames": arrays.num_frames,
            },
        )


class DeformationEnergyMetric(BaseMetric, VisualizableMetric):
    """Estimate elastic deformation energy in flexcomp.

    Provides a scalar measure of overall deformation state,
    useful for comparing different configurations.

    Uses element volumes and strain for more accurate energy estimation.
    Implements VisualizableMetric to show energy density distribution.

    Model Compatibility:
        - CONTINUUM: ✓ Valid - energy formula U = 0.5·E·ε²·V applies directly
        - CONSTRAINT: ⚠ Limited - this formula assumes continuum elasticity.
          For constraint-based flexcomps, the actual energy is stored in
          constraint forces, not elastic strain energy. Results may not
          reflect true system energy.

    Visualization modes:
        - CELLS: Per-element energy density (accurate)
        - MESH: Vertex-averaged energy density (smooth)

    Assumption Verification:
        Optionally verifies assumptions required for accurate energy
        estimation. Control with ``verification_flags``:

        - NONE: Skip verification for maximum performance
        - SMALL_STRAIN: Check max strain against threshold
        - FAST (default): Geometry + small strain checks

    Example:
        flex_data = FlexcompData.from_name(model, data, "my_flex")
        metric = DeformationEnergyMetric(flex_data, youngs_modulus=1e6)
        result = metric.compute()

        # Visualize energy density
        field = metric.get_scalar_field()

        # Use SI units (J)
        metric_si = DeformationEnergyMetric(
            flex_data, energy_unit=EnergyUnit.JOULES
        )

        # Explicit model type (adds warning if CONSTRAINT)
        metric = DeformationEnergyMetric(
            flex_data,
            youngs_modulus=1e6,
            flexcomp_model=FlexcompModel.CONTINUUM,
        )
    """

    name = "deformation_energy"
    description = "Elastic deformation energy estimate"

    def __init__(
        self,
        flex_data: FlexcompData,
        youngs_modulus: float = 5e6,  # Pa (typical silicone)
        energy_unit: EnergyUnit = EnergyUnit.MILLIJOULES,
        visualization_mode: ScalarFieldType = ScalarFieldType.CELLS,
        flexcomp_model: FlexcompModel = FlexcompModel.UNKNOWN,
        verification_flags: VerificationFlags = VerificationFlags.FAST,
    ):
        """Initialize deformation energy metric.

        Args:
            flex_data: Shared FlexcompData accessor.
            youngs_modulus: Elastic modulus for energy estimation (Pa).
            energy_unit: Output unit for energy (default: mJ).
            visualization_mode: CELLS for per-element data (accurate),
                MESH for vertex-averaged (smooth). Default: CELLS.
            flexcomp_model: Mechanical model type (CONSTRAINT, CONTINUUM,
                HYBRID, or UNKNOWN). If CONSTRAINT, a warning is added
                to metadata since energy formula assumes continuum elasticity.
            verification_flags: VerificationFlags controlling which assumption
                checks to perform. Default: FAST (geometry + simple strain).
        """
        self._flex_data = flex_data
        self.E = youngs_modulus
        self._energy_unit = energy_unit
        self._visualization_mode = visualization_mode
        self._flexcomp_model = flexcomp_model
        self._verification_flags = verification_flags
        self._element_strain = ElementStrainMetric(flex_data)

    @property
    def units(self) -> str:
        """Get current output units."""
        return self._energy_unit.symbol

    def compute(self, **kwargs) -> MetricResult:
        """Compute deformation energy metrics.

        Uses U = 0.5 * E * ε² * V per element for more accurate estimate.
        Includes assumption verification based on ``verification_flags``.

        Returns:
            MetricResult with energy estimates and verification info.
        """
        # Get element von Mises strains
        von_mises = self._element_strain.compute_von_mises_strain()
        von_mises_sq = np.power(von_mises, 2)

        # Get element volumes
        rest_positions = self._flex_data.get_rest_positions()
        volumes = self._flex_data.compute_element_volumes(rest_positions)

        # Strain energy per element: U = u * V = 0.5 * E * ε² * V
        # Note: Assumes volumes in m³ (MuJoCo positions in meters).
        # For mm models, multiply result by 1e-9 to get correct Joules.
        element_energies = 0.5 * self.E * von_mises_sq * volumes

        # Total energy in configured units
        total_energy = float(np.sum(element_energies)) * self._energy_unit.factor
        unit = self._energy_unit.symbol

        # Energy density: u = 0.5 * E * ε² [Pa = J/m³]
        # This is unit-independent (strain is dimensionless, E in Pa → u in Pa)
        energy_density = 0.5 * self.E * von_mises_sq

        # Build metadata
        metadata = {
            "flexcomp_name": self._flex_data.name,
            "youngs_modulus_Pa": self.E,
            "n_elements": self._flex_data.n_elements,
            "total_volume": float(np.sum(volumes)),
            "flexcomp_model": self._flexcomp_model.value,
        }

        # Add warning for constraint-based models
        if self._flexcomp_model == FlexcompModel.CONSTRAINT:
            metadata["model_warning"] = (
                "Energy metric assumes continuum elasticity (U = 0.5·E·ε²·V). "
                "For constraint-based flexcomps, actual energy is stored in "
                "constraint forces, not elastic strain energy. Results may not "
                "reflect true system energy."
            )

        # Verify assumptions if requested
        if self._verification_flags != VerificationFlags.NONE:
            report = self._flex_data.verify_assumptions(
                flags=self._verification_flags,
            )
            metadata["assumptions_valid"] = report.is_valid
            metadata["chi_nu"] = report.chi_nu
            metadata["chi_E"] = report.chi_E
            if report.warnings:
                metadata.setdefault("warnings", []).extend(report.warnings)
            if report.suggestions:
                metadata["suggestions"] = report.suggestions

        return MetricResult(
            name=self.name,
            value={
                f"total_energy_{unit}": total_energy,
                "mean_energy_density_Jpm3": float(np.mean(energy_density)),
                "max_energy_density_Jpm3": float(np.max(energy_density)),
            },
            units=self.units,
            description=self.description,
            metadata=metadata,
        )

    def get_scalar_field(self) -> ScalarFieldData:
        """Get energy density field for visualization.

        Returns per-element (CELLS) or vertex-averaged (MESH) data based on
        visualization_mode setting.

        Returns:
            ScalarFieldData with energy density in J/m³ (= Pa).

        Note:
            Energy density u = 0.5 * E * ε² has units of Pa = J/m³.
            This is **unit-independent**: strain ε is dimensionless, and if
            Young's modulus E is provided in Pa, the result is always in Pa
            regardless of whether MuJoCo positions are in m, mm, or other units.
        """
        # Get element von Mises strains
        von_mises = self._element_strain.compute_von_mises_strain()
        von_mises_sq = np.power(von_mises, 2)

        # Energy density per element: u = 0.5 * E * ε²
        energy_density = 0.5 * self.E * von_mises_sq

        if self._visualization_mode == ScalarFieldType.CELLS:
            return ScalarFieldData(
                positions=self._flex_data.get_vertices(),
                scalars=energy_density,
                field_type=ScalarFieldType.CELLS,
                field_name="energy_density",
                units="J/m³",
                faces=self._flex_data.get_faces(),
                metadata={
                    "flexcomp_name": self._flex_data.name,
                    "youngs_modulus_Pa": self.E,
                },
            )

        # MESH mode: delegate vertex averaging to internal ElementStrainMetric
        vertex_energy = self._element_strain._average_element_to_vertex(energy_density)

        return ScalarFieldData(
            positions=self._flex_data.get_vertices(),
            scalars=vertex_energy,
            field_type=ScalarFieldType.MESH,
            field_name="energy_density",
            units="J/m³",
            faces=self._flex_data.get_faces(),
            metadata={
                "flexcomp_name": self._flex_data.name,
                "youngs_modulus_Pa": self.E,
            },
        )

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute deformation energy from recorded vertex positions.

        Delegates to ElementStrainMetric for strain computation and applies
        energy formula U = 0.5 * E * ε² * V.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with flexvert_xpos data.

        Returns:
            MetricResult with energy statistics over the recording.
        """
        strain_result = self._element_strain.compute_from_recording(model, arrays)

        # Get strain values and convert to energy estimates
        strain_unit = self._element_strain._strain_unit.symbol or "dimensionless"
        unit = self._energy_unit.symbol

        # For energy, we need ε², so we use max/mean strain and estimate
        max_strain = strain_result.values.get(f"max_von_mises_{strain_unit}", 0.0)
        mean_strain = strain_result.values.get(f"mean_von_mises_{strain_unit}", 0.0)

        # Undo strain unit scaling to get raw strain
        max_raw = max_strain / self._element_strain._strain_unit.factor
        mean_raw = mean_strain / self._element_strain._strain_unit.factor

        # Get total volume for rough energy estimate
        rest_positions = self._flex_data.get_rest_positions()
        total_volume = float(
            np.sum(self._flex_data.compute_element_volumes(rest_positions))
        )

        # Energy estimate: U = 0.5 * E * ε² * V
        max_energy_density = 0.5 * self.E * max_raw**2
        mean_energy_density = 0.5 * self.E * mean_raw**2

        # Total energy estimate (rough approximation using mean strain)
        total_energy = mean_energy_density * total_volume * self._energy_unit.factor

        return MetricResult(
            name=self.name,
            value={
                f"total_energy_{unit}": total_energy,
                "mean_energy_density_Jpm3": mean_energy_density,
                "max_energy_density_Jpm3": max_energy_density,
            },
            units=self.units,
            description=self.description,
            metadata={
                "flexcomp_name": self._flex_data.name,
                "youngs_modulus_Pa": self.E,
                "total_volume": total_volume,
                "mode": "vectorized",
                "frames": arrays.num_frames,
            },
        )


class ConstraintEnergyMetric(BaseMetric, VisualizableMetric):
    """Compute elastic energy stored in edge constraints.

    For constraint-based flexcomps (``<flex edge="true" equality="true"/>``),
    the elastic energy is stored in the edge equality constraints, not in
    continuum strain energy. This metric computes the correct energy as::

        U = 0.5 × Σ_e k_e × Δl_e²

    where:
        - k_e = edge stiffness (N/m) from ``solref[0]``
        - Δl_e = l_e - l_{e,0} = edge elongation (m)
        - l_e = current edge length
        - l_{e,0} = rest edge length

    This is the **physically correct** energy for CONSTRAINT model flexcomps,
    as opposed to `DeformationEnergyMetric` which assumes continuum elasticity.

    Model Compatibility:
        - CONSTRAINT: ✓ Valid - correctly computes constraint elastic energy
        - CONTINUUM: ⚠ Not applicable - use `DeformationEnergyMetric` instead

    Visualization modes:
        - EDGES: Per-edge energy (most accurate for constraint model)
        - MESH: Vertex-averaged energy (for smooth visualization)

    Note:
        If damping is present (``solref[1] != 0``), the constraint also
        dissipates energy via P_diss = b × dl/dt², but this metric only
        reports the *stored* elastic potential energy, not dissipation rate.

    Example:
        flex_data = FlexcompData.from_name(model, data, "my_flex")
        flex_data.reset_rest_positions()

        # From solref parameters
        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=1000.0)
        result = metric.compute()

        # Or from material properties (via constraint param estimation)
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6, thickness=0.002, dim=2
        )
        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=params.edge_stiffness)

        # Visualize energy distribution
        field = metric.get_scalar_field()

    Assumption Verification:
        This metric uses the centralized assumption verification system from
        FlexcompData. Control verification with ``verification_flags``:

        - FAST (default): Geometry + small strain checks
        - NONE: Skip all verification for maximum real-time performance
        - ALL: Full verification including tensor-based affine check

        Warnings and suggestions are included in metadata when violations
        are detected.

    See Also:
        DeformationEnergyMetric: For continuum (FEM) model energy
        estimate_constraint_params_from_material: Compute edge stiffness from E
        ConstraintSolverParams: Contains edge_stiffness from material mapping
        VerificationFlags: Control assumption verification
        AssumptionReport: Verification results
    """

    name = "constraint_energy"
    description = "Elastic energy stored in edge constraints"

    def __init__(
        self,
        flex_data: FlexcompData,
        edge_stiffness: float,
        energy_unit: EnergyUnit = EnergyUnit.MILLIJOULES,
        visualization_mode: ScalarFieldType = ScalarFieldType.EDGES,
        verification_flags: VerificationFlags = VerificationFlags.FAST,
    ):
        """Initialize constraint energy metric.

        Args:
            flex_data: Shared FlexcompData accessor.
            edge_stiffness: Edge stiffness k in N/m. This is the absolute value
                of ``solref[0]`` (DIRECT format) or can be estimated via
                ``estimate_constraint_params_from_material()``.
            energy_unit: Output unit for energy (default: mJ).
            visualization_mode: EDGES for per-edge data (accurate),
                MESH for vertex-averaged (smooth). Default: EDGES.
            verification_flags: VerificationFlags controlling which assumption
                checks to perform. Default: FAST (geometry + simple strain).
                Use NONE for maximum real-time performance.
        """
        self._flex_data = flex_data
        self._edge_stiffness = abs(edge_stiffness)  # Ensure positive
        self._energy_unit = energy_unit
        self._visualization_mode = visualization_mode
        self._verification_flags = verification_flags
        self._rest_lengths: Optional[np.ndarray] = None

    @property
    def units(self) -> str:
        """Get current output units."""
        return self._energy_unit.symbol

    @property
    def edge_stiffness(self) -> float:
        """Get edge stiffness in N/m."""
        return self._edge_stiffness

    def _get_rest_lengths(self) -> np.ndarray:
        """Get cached rest edge lengths."""
        if self._rest_lengths is None:
            rest_positions = self._flex_data.get_rest_positions()
            self._rest_lengths = self._flex_data.compute_edge_lengths(rest_positions)
        return self._rest_lengths

    def reset_rest_lengths(self) -> None:
        """Clear cached rest lengths.

        Call this after ``flex_data.reset_rest_positions()`` to force
        recomputation of rest edge lengths from the updated rest positions.
        """
        self._rest_lengths = None

    def compute_edge_elongations(self) -> np.ndarray:
        """Compute edge elongations (current - rest length).

        Returns:
            (E,) array of elongations Δl in meters. Positive = extension,
            negative = compression.
        """
        rest_lengths = self._get_rest_lengths()
        current_lengths = self._flex_data.compute_edge_lengths()
        return current_lengths - rest_lengths

    def compute_edge_energies(self) -> np.ndarray:
        """Compute elastic energy stored in each edge.

        Returns:
            (E,) array of per-edge energies in Joules.
            Energy U_e = 0.5 · k · Δl_e²
        """
        elongations = self.compute_edge_elongations()
        return 0.5 * self._edge_stiffness * elongations**2

    def compute(self, **kwargs) -> MetricResult:
        """Compute constraint energy metrics.

        Includes assumption verification based on ``verification_flags``.
        Warnings and suggestions are included in metadata when assumptions
        are violated.

        Returns:
            MetricResult with total energy, per-edge statistics,
            tensile/compressive breakdown, and assumption verification.
        """
        elongations = self.compute_edge_elongations()
        edge_energies = 0.5 * self._edge_stiffness * elongations**2

        # Total energy in configured units
        total_energy = float(np.sum(edge_energies)) * self._energy_unit.factor
        unit = self._energy_unit.symbol

        # Separate tensile (positive elongation) and compressive
        tensile_mask = elongations > 0
        compressive_mask = elongations < 0

        tensile_energy = (
            float(np.sum(edge_energies[tensile_mask])) * self._energy_unit.factor
            if tensile_mask.any()
            else 0.0
        )
        compressive_energy = (
            float(np.sum(edge_energies[compressive_mask])) * self._energy_unit.factor
            if compressive_mask.any()
            else 0.0
        )

        # Build stiffness array for homogeneous stiffness check
        n_edges = len(elongations)
        stiffness_array = np.full(n_edges, self._edge_stiffness)

        # Verify assumptions using centralized system
        report = self._flex_data.verify_assumptions(
            flags=self._verification_flags,
            stiffness_array=stiffness_array,
        )

        # Compute strains for metadata
        strains = self._flex_data.compute_edge_strains()
        abs_strains = np.abs(strains)
        max_strain = float(np.max(abs_strains)) if len(abs_strains) > 0 else 0.0
        mean_strain = float(np.mean(abs_strains)) if len(abs_strains) > 0 else 0.0

        # Build metadata
        metadata = {
            "flexcomp_name": self._flex_data.name,
            "edge_stiffness_N_per_m": self._edge_stiffness,
            "n_edges": n_edges,
            "n_tensile_edges": int(np.sum(tensile_mask)),
            "n_compressive_edges": int(np.sum(compressive_mask)),
            "max_elongation_m": float(np.max(np.abs(elongations))),
            "mean_abs_elongation_m": float(np.mean(np.abs(elongations))),
            "max_strain": max_strain,
            "mean_abs_strain": mean_strain,
            "assumptions_valid": report.is_valid,
            "chi_E": report.chi_E,
            "chi_nu": report.chi_nu,
        }

        # Include warnings and suggestions if present
        if report.warnings:
            metadata["warnings"] = report.warnings
        if report.suggestions:
            metadata["suggestions"] = report.suggestions

        return MetricResult(
            name=self.name,
            value={
                f"total_energy_{unit}": total_energy,
                f"tensile_energy_{unit}": tensile_energy,
                f"compressive_energy_{unit}": compressive_energy,
                f"max_edge_energy_{unit}": float(np.max(edge_energies))
                * self._energy_unit.factor,
                f"mean_edge_energy_{unit}": float(np.mean(edge_energies))
                * self._energy_unit.factor,
            },
            units=self.units,
            description=self.description,
            metadata=metadata,
        )

    def get_scalar_field(self) -> ScalarFieldData:
        """Get energy field for visualization.

        Returns per-edge (EDGES) or vertex-averaged (MESH) data based on
        visualization_mode setting.

        Returns:
            ScalarFieldData with edge energies in configured units.
        """
        edge_energies = self.compute_edge_energies()
        edge_energies_scaled = edge_energies * self._energy_unit.factor
        edges = self._flex_data.get_edges()

        if self._visualization_mode == ScalarFieldType.EDGES:
            return ScalarFieldData(
                positions=self._flex_data.get_vertices(),
                scalars=edge_energies_scaled,
                field_type=ScalarFieldType.EDGES,
                field_name="constraint_energy",
                units=self._energy_unit.symbol,
                edges=edges,
                metadata={
                    "flexcomp_name": self._flex_data.name,
                    "edge_stiffness_N_per_m": self._edge_stiffness,
                },
            )

        # MESH mode: average to vertices
        n_verts = self._flex_data.n_vertices
        vertex_energy_sum = np.zeros(n_verts)
        vertex_energy_count = np.zeros(n_verts)

        np.add.at(vertex_energy_sum, edges[:, 0], edge_energies)
        np.add.at(vertex_energy_sum, edges[:, 1], edge_energies)
        np.add.at(vertex_energy_count, edges[:, 0], 1)
        np.add.at(vertex_energy_count, edges[:, 1], 1)

        vertex_energies = vertex_energy_sum / np.maximum(vertex_energy_count, 1)
        vertex_energies_scaled = vertex_energies * self._energy_unit.factor

        return ScalarFieldData(
            positions=self._flex_data.get_vertices(),
            scalars=vertex_energies_scaled,
            field_type=ScalarFieldType.MESH,
            field_name="constraint_energy",
            units=self._energy_unit.symbol,
            faces=self._flex_data.get_faces(),
            metadata={
                "flexcomp_name": self._flex_data.name,
                "edge_stiffness_N_per_m": self._edge_stiffness,
            },
        )

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute constraint energy from recorded vertex positions.

        Computes U = 0.5 × k × Σ_e Δl_e² for each frame using vectorized
        operations.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with flexvert_xpos data.

        Returns:
            MetricResult with energy statistics over the recording.
        """
        unit = self._energy_unit.symbol

        if arrays.flexvert_xpos is None or len(arrays.flexvert_xpos) == 0:
            return MetricResult(
                name=self.name,
                value={
                    f"total_energy_{unit}": 0.0,
                    f"max_total_energy_{unit}": 0.0,
                    f"mean_total_energy_{unit}": 0.0,
                    f"max_edge_energy_{unit}": 0.0,
                },
                units=self.units,
                description=self.description,
                metadata={"mode": "vectorized", "frames": arrays.num_frames},
            )

        # Get vertex range for this flex body
        flex_id = self._flex_data.flex_id
        vert_start = int(model.flex_vertadr[flex_id])
        vert_count = int(model.flex_vertnum[flex_id])

        # Extract vertices
        flex_vertices = arrays.flexvert_xpos[:, vert_start : vert_start + vert_count, :]
        rest = self._flex_data.get_rest_positions()
        edges = self._flex_data.get_edges()

        # Compute rest edge lengths
        rest_v0 = rest[edges[:, 0]]
        rest_v1 = rest[edges[:, 1]]
        rest_lengths = np.linalg.norm(rest_v1 - rest_v0, axis=1)

        # Compute energies for each frame
        all_total_energies = []
        max_edge_energy = 0.0

        for frame_idx in range(arrays.num_frames):
            current = flex_vertices[frame_idx]
            curr_v0 = current[edges[:, 0]]
            curr_v1 = current[edges[:, 1]]
            current_lengths = np.linalg.norm(curr_v1 - curr_v0, axis=1)
            elongations = current_lengths - rest_lengths
            edge_energies = 0.5 * self._edge_stiffness * elongations**2

            total_energy = np.sum(edge_energies)
            all_total_energies.append(total_energy)
            max_edge_energy = max(max_edge_energy, float(np.max(edge_energies)))

        all_total_energies_arr = np.array(all_total_energies)
        factor = self._energy_unit.factor

        return MetricResult(
            name=self.name,
            value={
                f"total_energy_{unit}": float(all_total_energies_arr[-1]) * factor,
                f"max_total_energy_{unit}": float(np.max(all_total_energies_arr))
                * factor,
                f"mean_total_energy_{unit}": float(np.mean(all_total_energies_arr))
                * factor,
                f"max_edge_energy_{unit}": max_edge_energy * factor,
            },
            units=self.units,
            description=self.description,
            metadata={
                "flexcomp_name": self._flex_data.name,
                "edge_stiffness_N_per_m": self._edge_stiffness,
                "mode": "vectorized",
                "frames": arrays.num_frames,
            },
        )
