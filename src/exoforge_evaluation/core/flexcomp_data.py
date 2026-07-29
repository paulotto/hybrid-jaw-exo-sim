#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Flex Data Access Layer for Deformable Body Simulation
======================================================

Provides efficient, cached access to MuJoCo flex (deformable body) mesh data.
Eliminates code duplication between metrics and visualization.

Terminology Note (flexcomp vs flex)
-----------------------------------

In MuJoCo's MJCF format, there are two related but distinct concepts:

**<flexcomp>** (MJCF source element):
    A high-level convenience element defined in source MJCF files. It specifies
    a deformable body via mesh file, material properties, pin constraints, etc.
    Example from jaw_exo_model.xml::

        <flexcomp name="jaw_exo_mask_flexcomp" dim="2" type="mesh"
                  file="jaw_exo_mask.obj" mass="0.04516" ...>
            <elasticity young="2e6" poisson="0.2" />
            <pin id="0 2 3 8 ..." />
        </flexcomp>

**<flex>** (compiled runtime element):
    The low-level compiled representation in the MuJoCo model. When MuJoCo
    compiles a model, each <flexcomp> is converted into a <flex> element
    containing explicit vertex arrays, edge lists, and element connectivity.
    Example from jaw_exo_model_rigid_skin_sep_compiled.xml::

        <flex name="jaw_exo_mask_flexcomp" radius="0.001"
              body="jaw_exo jaw_exo_mask_flexcomp_1 ..."
              vertex="0.037949 0.034863 -0.156238 ..."
              element="39 38 36 36 41 40 ...">
            <edge damping="5e2" />
        </flex>

    The compilation also generates vertex bodies (jaw_exo_mask_flexcomp_1,
    jaw_exo_mask_flexcomp_4, etc.) and equality constraints.

**This module operates on compiled flex data** via MuJoCo's runtime API
(mujoco.mjtObj.mjOBJ_FLEX). The "flexcomp" naming in some classes reflects
the user-facing terminology from MJCF source files, but internally all
data access uses the compiled flex representation.

Features
--------
- Cached vertex positions (rest and deformed)
- Cached face connectivity for PyVista rendering
- Cached edge list for strain computation
- Efficient vectorized operations throughout
- Lazy computation - only builds what's needed
- Centralized assumption verification for lattice-to-continuum mapping

FlexcompData Class
------------------
Central class for flex data access. Use one instance per flex body
and share across metrics/visualizers for efficiency.

Attributes:
    vertex_start, n_vertices: Index range into data.flexvert_xpos
    element_start, n_elements: Index range into model.flex_elem
    dim: Element dimension (2=triangle, 3=tetrahedron)

Methods:
    get_vertices(): Current deformed positions (N, 3)
    get_rest_positions(): Rest positions, captured on first call or reset
    get_faces(): Face connectivity for PyVista (F, 3) local indices
    get_faces_pyvista(): PyVista format [3, v0, v1, v2, ...]
    get_edges(): Unique edge list (E, 2) local indices

FlexFilter Class
----------------
Filters to select which flex bodies to process. Despite the name using
"flex", it matches against flex names which typically retain the original
flexcomp naming from the MJCF source.

Factory methods:
    - FlexFilter.from_name("jaw_exo_mask_flexcomp")  # Exact name match
    - FlexFilter.from_prefix("soft_")                # Prefix match
    - FlexFilter.all()                               # All flex bodies

Assumption Verification
-----------------------
The module provides centralized verification of the 6 assumptions required
for lattice-to-continuum material property mapping:

1. Uniform mesh - all elements approximately equal size
2. Regular elements - equilateral triangles (60°) or regular tetrahedra (70.53°)
3. Central-force springs - edge forces along edge direction only
4. Homogeneous stiffness - all edges have identical k
5. Small strain regime - linear elasticity valid (ε < 5%)
6. Affine deformation - strain uniform within elements

Use VerificationFlags to selectively enable/disable checks for real-time
performance control.

Usage Example
-------------
::

    # Create shared data accessor (note: flex name retains flexcomp naming)
    flex_data = FlexcompData.from_filter(
        model, data, FlexFilter.from_name("jaw_exo_mask_flexcomp")
    )

    # Use in metrics
    class MyMetric:
        def __init__(self, flex_data: FlexcompData):
            self._flex_data = flex_data

        def compute(self):
            verts = self._flex_data.get_vertices()
            rest = self._flex_data.get_rest_positions()
            ...

    # Use in visualizer
    viz = MeshVisualizer(flex_data)
    viz.show(metric.get_scalar_field())

    # Verify assumptions
    report = flex_data.verify_assumptions(flags=VerificationFlags.FAST)
    if not report.is_valid:
        for warning in report.warnings:
            print(f"Warning: {warning}")
        for suggestion in report.suggestions:
            print(f"Suggestion: {suggestion}")

Performance Notes
-----------------
- Face/edge building is O(n_elements) and cached after first call
- Vertex access is O(n_vertices) slice copy
- Rest positions cached until explicit reset
- Use vectorized numpy operations throughout
- Assumption verification is NOT cached (real-time safe)
- Use VerificationFlags.NONE for maximum real-time performance

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag
from typing import TYPE_CHECKING, Optional

import mujoco
import numpy as np

if TYPE_CHECKING:
    from exoforge_evaluation.metrics.deformation_metrics import FlexcompModel

from dataclasses import field

# =============================================================================
# FlexFilter - Flex Body Selection
# =============================================================================


class FlexFilterType(Enum):
    """Types of flex body filtering criteria.

    Used by FlexFilter to specify how flex bodies are matched.
    Operates on compiled flex names from model.flex_* arrays.
    """

    NAME = "name"  # Filter by exact name
    PREFIX = "prefix"  # Filter by name prefix
    ALL = "all"  # Match all flex bodies


@dataclass
class FlexcompInfo:
    """Information about a compiled flex body.

    Contains metadata and index ranges for accessing flex body data from
    MuJoCo's compiled model and data structures.

    Note:
        The name "FlexcompInfo" reflects that flex names typically retain
        their original flexcomp naming from MJCF source files (e.g.,
        "jaw_exo_mask_flexcomp"). The data itself comes from the compiled
        flex representation (model.flex_*, data.flexvert_xpos).

    Attributes:
        flex_id: Index into model.flex_* arrays (0 to model.nflex-1).
        name: Flex body name (usually matches original flexcomp name).
        n_vertices: Number of vertices in this flex body.
        n_elements: Number of elements (triangles for dim=2, tetrahedra for dim=3).
        vertex_indices: Indices into data.flexvert_xpos for this flex's vertices.
        element_connectivity: Element-to-vertex connectivity array,
            shape (n_elements, dim+1) where dim is model.flex_dim[flex_id].
    """

    flex_id: int
    name: str
    n_vertices: int
    n_elements: int
    vertex_indices: np.ndarray
    element_connectivity: np.ndarray


@dataclass
class FlexFilter:
    """Configurable filter for selecting flex bodies from a MuJoCo model.

    Provides flexible matching by exact name, prefix pattern, or selecting all
    flex bodies. Operates on compiled flex data via mujoco.mjtObj.mjOBJ_FLEX.

    Terminology Note:
        While this class is named "FlexFilter" (operating on compiled flex
        bodies), the names being matched typically retain their original
        <flexcomp> naming from MJCF source files. For example, a flexcomp
        defined as ``<flexcomp name="jaw_exo_mask_flexcomp">`` compiles to
        a flex with the same name "jaw_exo_mask_flexcomp".

    Attributes:
        filter_type: Type of filtering (NAME, PREFIX, ALL).
        names: Exact names to match (for NAME filter type).
        prefixes: Name prefixes to match (for PREFIX filter type).
        ids: Specific flex IDs to match (model.flex_* array indices).

    Example:
        # Match specific flex by name (name from original flexcomp definition)
        filter = FlexFilter.from_name("jaw_exo_mask_flexcomp")

        # Match all flex bodies with prefix
        filter = FlexFilter.from_prefix("soft_")

        # Match all flex bodies in model
        filter = FlexFilter.all()

        # Get matching flex info
        matches = filter.get_matching_flexcomps(model)
        for info in matches:
            print(f"Flex '{info.name}' has {info.n_vertices} vertices")
    """

    filter_type: FlexFilterType = FlexFilterType.NAME
    names: list[str] = field(default_factory=list)
    prefixes: list[str] = field(default_factory=list)
    ids: list[int] = field(default_factory=list)

    def get_matching_flexcomps(self, model: mujoco.MjModel) -> list[FlexcompInfo]:
        """Get all flex bodies matching this filter.

        Iterates through compiled flex bodies in the model (model.nflex) and
        returns FlexcompInfo for each that matches the filter criteria.

        Args:
            model: Compiled MuJoCo model containing flex data.

        Returns:
            List of FlexcompInfo objects for matching flex bodies.
            Each contains the flex_id, name, vertex/element counts,
            and index ranges for accessing the compiled flex data.

        Note:
            Uses mujoco.mjtObj.mjOBJ_FLEX to look up flex names from the
            compiled model, not from source MJCF files.
        """
        matches = []

        for flex_id in range(model.nflex):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, flex_id) or ""

            matched = False

            # Check explicit IDs
            if flex_id in self.ids:
                matched = True

            # Check by filter type
            if self.filter_type == FlexFilterType.ALL:
                matched = True
            elif self.filter_type == FlexFilterType.NAME:
                if name in self.names:
                    matched = True
            elif self.filter_type == FlexFilterType.PREFIX:
                for prefix in self.prefixes:
                    if name.startswith(prefix) or prefix.lower() in name.lower():
                        matched = True
                        break

            if matched:
                vert_start = model.flex_vertadr[flex_id]
                n_verts = model.flex_vertnum[flex_id]
                elem_start = model.flex_elemadr[flex_id]
                n_elems = model.flex_elemnum[flex_id]

                # Get element connectivity
                dim = model.flex_dim[flex_id]
                verts_per_elem = dim + 1
                elem_end = elem_start + n_elems * verts_per_elem
                connectivity = model.flex_elem[elem_start:elem_end].reshape(
                    -1, verts_per_elem
                )

                matches.append(
                    FlexcompInfo(
                        flex_id=flex_id,
                        name=name,
                        n_vertices=n_verts,
                        n_elements=n_elems,
                        vertex_indices=np.arange(vert_start, vert_start + n_verts),
                        element_connectivity=connectivity,
                    )
                )

        return matches

    @classmethod
    def from_name(cls, name: str) -> "FlexFilter":
        """Create filter matching a specific flex body by name.

        Args:
            name: Exact flex name to match. This is typically the original
                flexcomp name from the MJCF source file.

        Example:
            filter = FlexFilter.from_name("jaw_exo_mask_flexcomp")
        """
        return cls(filter_type=FlexFilterType.NAME, names=[name])

    @classmethod
    def from_names(cls, names: list[str]) -> "FlexFilter":
        """Create filter matching multiple flex bodies by name.

        Args:
            names: List of exact flex names to match.

        Example:
            filter = FlexFilter.from_names(["mask_flex", "chin_flex"])
        """
        return cls(filter_type=FlexFilterType.NAME, names=names)

    @classmethod
    def from_prefix(cls, prefix: str) -> "FlexFilter":
        """Create filter matching flex bodies by name prefix.

        Args:
            prefix: Prefix string to match against flex names.
                Also matches if prefix is found as substring (case-insensitive).

        Example:
            filter = FlexFilter.from_prefix("soft_")  # Matches "soft_tissue", etc.
        """
        return cls(filter_type=FlexFilterType.PREFIX, prefixes=[prefix])

    @classmethod
    def all(cls) -> "FlexFilter":
        """Create filter matching all flex bodies in the model.

        Example:
            filter = FlexFilter.all()
            all_flex_info = filter.get_matching_flexcomps(model)
        """
        return cls(filter_type=FlexFilterType.ALL)


# =============================================================================
# Assumption Verification Enums and Dataclasses
# =============================================================================


class AssumptionStatus(Enum):
    """Verification status for a single assumption.

    Used by AssumptionCheck to indicate the outcome of assumption verification.

    Values:
        VALID: Assumption holds within acceptable tolerances.
        WARNING: Assumption partially violated; results may be less accurate.
        VIOLATED: Assumption significantly violated; results may be unreliable.
        UNVERIFIABLE: Cannot verify from available data (e.g., model assumption).
        SKIPPED: Verification was skipped (flag not enabled).
    """

    VALID = "valid"
    WARNING = "warning"
    VIOLATED = "violated"
    UNVERIFIABLE = "unverifiable"
    SKIPPED = "skipped"


class VerificationFlags(IntFlag):
    """Flags to selectively enable/disable assumption verification checks.

    Use these flags to control which assumptions are verified, allowing
    real-time performance optimization by skipping expensive checks.

    Individual Flags:
        UNIFORM_MESH: Check edge length variance (O(E), cached via MeshQuality)
        REGULAR_ELEMENTS: Check angle variance and max angle (O(E), cached)
        CENTRAL_FORCE: Mark as unverifiable (model assumption)
        HOMOGENEOUS_STIFFNESS: Check stiffness coefficient of variation (O(E))
        SMALL_STRAIN: Check max edge strain (O(E), not cached)
        AFFINE_SIMPLE: Check edge strain variance within elements (O(E))
        AFFINE_TENSOR: Check deformation gradient variance (O(E×9), expensive)

    Compound Flags:
        NONE: Skip all verification (maximum real-time performance)
        GEOMETRY_ONLY: Only geometry-based checks (cached, fast)
        STRAIN_CHECKS: Only strain-based checks (computed on-demand)
        FAST: Recommended for real-time (geometry + simple strain)
        ALL: All checks including expensive tensor computation

    Example:
        # Real-time visualization - skip all verification
        report = flex_data.verify_assumptions(flags=VerificationFlags.NONE)

        # Real-time with basic checks
        report = flex_data.verify_assumptions(flags=VerificationFlags.FAST)

        # Offline analysis - full verification
        report = flex_data.verify_assumptions(flags=VerificationFlags.ALL)

        # Custom combination
        flags = VerificationFlags.SMALL_STRAIN | VerificationFlags.UNIFORM_MESH
        report = flex_data.verify_assumptions(flags=flags)
    """

    # Individual flags (powers of 2)
    NONE = 0
    UNIFORM_MESH = 1
    REGULAR_ELEMENTS = 2
    CENTRAL_FORCE = 4
    HOMOGENEOUS_STIFFNESS = 8
    SMALL_STRAIN = 16
    AFFINE_SIMPLE = 32
    AFFINE_TENSOR = 64

    # Compound flags
    GEOMETRY_ONLY = UNIFORM_MESH | REGULAR_ELEMENTS
    STRAIN_CHECKS = SMALL_STRAIN | AFFINE_SIMPLE
    FAST = GEOMETRY_ONLY | SMALL_STRAIN | AFFINE_SIMPLE
    ALL = (
        UNIFORM_MESH
        | REGULAR_ELEMENTS
        | CENTRAL_FORCE
        | HOMOGENEOUS_STIFFNESS
        | SMALL_STRAIN
        | AFFINE_SIMPLE
        | AFFINE_TENSOR
    )


@dataclass
class AssumptionCheck:
    """Result of verifying a single assumption.

    Contains the verification status, computed metric value, threshold used,
    human-readable message, and actionable suggestion if violated.

    Attributes:
        name: Assumption name (e.g., "small_strain", "uniform_mesh").
        status: Verification outcome (VALID, WARNING, VIOLATED, etc.).
        metric_value: Computed metric value (e.g., max strain, variance).
            None if not computed or not applicable.
        threshold: Threshold used for evaluation.
        message: Human-readable description of the result.
        suggestion: Actionable suggestion if assumption is violated.
            Includes formula hints where applicable.

    Example:
        check = AssumptionCheck(
            name="small_strain",
            status=AssumptionStatus.WARNING,
            metric_value=0.07,
            threshold=0.05,
            message="Small strain assumption may be violated: max |ε| = 7.0% > 5.0%",
            suggestion="Consider nonlinear hyperelastic model for strains > 5%",
        )
    """

    name: str
    status: AssumptionStatus
    metric_value: Optional[float]
    threshold: float
    message: str
    suggestion: str = ""


@dataclass
class MeshQuality:
    """Mesh quality metrics for lattice-to-continuum correction factors.

    Quantifies deviation from ideal regular mesh geometry, which affects
    the accuracy of material property mapping from constraint-based to
    continuum models.

    The correction factors χ_ν and χ_E adjust the ideal Poisson ratio
    and Young's modulus estimates based on mesh irregularity.

    Attributes:
        angle_variance: Variance of interior angles from ideal (radians²).
            - For 2D triangles: ideal angle = 60° = π/3
            - For 3D tetrahedra: ideal dihedral angle ≈ 70.53° = arccos(1/3)
            Computed as: Var(θ - θ_ideal) = E[(θ - θ_ideal)²]
        aspect_ratio_mean: Mean element aspect ratio (longest/shortest edge).
            Ideal = 1.0 for equilateral/regular elements.
        edge_length_variance: Normalized variance of edge lengths.
            Computed as: Var(L) / E[L]² (coefficient of variation squared).
        max_angle: Maximum interior angle in mesh (radians).
            Used to detect potential auxetic behavior (ν < 0).
        dim: Element dimension (2 for triangles, 3 for tetrahedra).

    Correction Factor Derivations:

        **χ_ν (Poisson ratio correction)**::

            χ_ν = max(0, 1 - 3·σ_α²)

        where σ_α² = angle_variance (in radians²). This correction accounts
        for the fact that non-equilateral elements have anisotropic stiffness,
        reducing the effective Poisson ratio. The factor 3 comes from the
        sensitivity analysis of the Cauchy-Born elasticity tensor to angular
        perturbations. Clamped at 0 to prevent negative corrections.

        **χ_E (Young's modulus correction)**::

            χ_E = 1 / (1 + σ_θ²)

        where σ_θ² = angle_variance. This accounts for reduced effective
        stiffness in irregular meshes due to non-optimal force transmission
        along edges.

    Obtaining Angle Variance:
        Use ``FlexcompData.compute_mesh_quality()`` to automatically compute
        all mesh quality metrics from the rest configuration::

            flex_data = FlexcompData.from_name(model, data, "my_flex")
            quality = flex_data.compute_mesh_quality()

            print(f"Angle variance: {quality.angle_variance:.4f} rad²")
            print(f"χ_ν correction: {quality.chi_nu:.3f}")
            print(f"χ_E correction: {quality.chi_E:.3f}")

            if quality.warnings:
                for warning in quality.warnings:
                    print(f"Warning: {warning}")

    Example:
        # Ideal mesh (equilateral triangles)
        quality = MeshQuality(
            angle_variance=0.0,
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi/3,  # 60°
            dim=2,
        )
        assert quality.chi_nu == 1.0  # No correction needed
        assert quality.chi_E == 1.0

        # Poor quality mesh
        quality = MeshQuality(
            angle_variance=0.1,  # ~18° standard deviation
            aspect_ratio_mean=2.5,
            edge_length_variance=0.3,
            max_angle=2.2,  # ~126° > 120°
            dim=2,
        )
        print(quality.chi_nu)  # 0.7 (30% reduction)
        print(quality.warnings)  # ["Potential auxetic behavior..."]

    See Also:
        FlexcompData.compute_mesh_quality: Compute from mesh geometry
        FlexcompModel: Model type selection and mapping formulas
        estimate_effective_poisson_ratio: Apply corrections to ν estimate
    """

    angle_variance: float
    aspect_ratio_mean: float
    edge_length_variance: float
    max_angle: float
    dim: int

    @property
    def chi_nu(self) -> float:
        """Poisson ratio correction factor χ_ν.

        Computed as: χ_ν = max(0, 1 - 3·σ_α²)

        Returns:
            Correction factor in [0, 1]. Multiply by ideal ν (1/3 or 1/4).
        """
        return max(0.0, 1.0 - 3.0 * self.angle_variance)

    @property
    def chi_E(self) -> float:
        """Young's modulus correction factor χ_E.

        Computed as: χ_E = 1 / (1 + σ_θ²)

        Returns:
            Correction factor in (0, 1]. Multiply by ideal E estimate.
        """
        return 1.0 / (1.0 + self.angle_variance)

    @property
    def warnings(self) -> list[str]:
        """List of mesh quality warnings.

        Checks for conditions that may invalidate material property estimates:
        - Obtuse angles (>120°) can cause auxetic behavior (ν < 0)
        - High aspect ratios indicate poor element quality
        - High edge length variance indicates non-uniform mesh

        Returns:
            List of warning messages (empty if mesh quality is acceptable).
        """
        warnings = []

        # Auxetic warning: angles > 120° (2π/3 radians)
        auxetic_threshold = 2.0 * np.pi / 3.0  # 120°
        if self.max_angle > auxetic_threshold:
            max_angle_deg = np.degrees(self.max_angle)
            warnings.append(
                f"Potential auxetic behavior (ν < 0): max angle {max_angle_deg:.1f}° > 120°. "
                "Lattice-to-continuum Poisson ratio estimates may be invalid."
            )

        # Aspect ratio warning
        if self.aspect_ratio_mean > 3.0:
            warnings.append(
                f"High element aspect ratio ({self.aspect_ratio_mean:.1f}). "
                "Material property estimates may be anisotropic."
            )

        # Edge length variance warning
        if self.edge_length_variance > 0.5:
            warnings.append(
                f"High edge length variance ({self.edge_length_variance:.2f}). "
                "Non-uniform mesh may require local property estimates."
            )

        # Chi_nu going negative (clamped, but warn user)
        if self.angle_variance > 1.0 / 3.0:
            warnings.append(
                f"Angle variance ({self.angle_variance:.3f} rad²) exceeds 1/3. "
                "χ_ν correction is clamped to 0; Poisson ratio estimate unreliable."
            )

        return warnings


@dataclass
class AssumptionReport:
    """Comprehensive verification of all 6 lattice-to-continuum assumptions.

    Centralizes assumption checking with thresholds as class constants.
    Computed on-demand (not cached) to support real-time visualization.

    Use VerificationFlags to control which checks are performed for
    performance optimization.

    Class Constants (Thresholds):
        EDGE_LENGTH_VARIANCE_WARN: 0.25 (25% CV² triggers warning)
        EDGE_LENGTH_VARIANCE_FAIL: 0.5 (50% CV² triggers violation)
        ANGLE_VARIANCE_WARN: 0.1 (~18° std dev)
        ANGLE_VARIANCE_FAIL: 0.333 (χ_ν clamped to 0)
        ASPECT_RATIO_WARN: 2.0 (2:1 ratio)
        ASPECT_RATIO_FAIL: 3.0 (3:1 ratio)
        MAX_ANGLE_AUXETIC: 2.094 (120° in radians)
        STIFFNESS_CV_WARN: 0.1 (10% coefficient of variation)
        STIFFNESS_CV_FAIL: 0.25 (25% coefficient of variation)
        MAX_STRAIN_WARN: 0.05 (5% engineering strain)
        MAX_STRAIN_FAIL: 0.10 (10% engineering strain)
        STRAIN_VARIANCE_WARN: 0.1 (normalized within-element variance)
        STRAIN_VARIANCE_FAIL: 0.25

    Attributes:
        uniform_mesh: Check for edge length uniformity (Assumption #1)
        regular_elements: Check for regular element angles (Assumption #2)
        central_force: Central-force spring assumption (Assumption #3, unverifiable)
        homogeneous_stiffness: Check for uniform edge stiffness (Assumption #4)
        small_strain: Check for small strain regime (Assumption #5)
        affine_simple: Simple affine deformation check (Assumption #6a)
        affine_tensor: Full tensor affine deformation check (Assumption #6b)
        chi_nu: Poisson ratio correction factor from MeshQuality
        chi_E: Young's modulus correction factor from MeshQuality

    Example:
        flex_data = FlexcompData.from_name(model, data, "my_flex")
        report = flex_data.verify_assumptions(flags=VerificationFlags.FAST)

        print(f"All valid: {report.is_valid}")
        print(f"χ_E correction: {report.chi_E:.3f}")

        for warning in report.warnings:
            print(f"Warning: {warning}")
        for suggestion in report.suggestions:
            print(f"Suggestion: {suggestion}")
    """

    # Threshold class constants
    EDGE_LENGTH_VARIANCE_WARN: float = 0.25
    EDGE_LENGTH_VARIANCE_FAIL: float = 0.5
    ANGLE_VARIANCE_WARN: float = 0.1
    ANGLE_VARIANCE_FAIL: float = 0.333
    ASPECT_RATIO_WARN: float = 2.0
    ASPECT_RATIO_FAIL: float = 3.0
    MAX_ANGLE_AUXETIC: float = 2.094  # 120° in radians
    STIFFNESS_CV_WARN: float = 0.1
    STIFFNESS_CV_FAIL: float = 0.25
    MAX_STRAIN_WARN: float = 0.05
    MAX_STRAIN_FAIL: float = 0.10
    STRAIN_VARIANCE_WARN: float = 0.1
    STRAIN_VARIANCE_FAIL: float = 0.25

    # Assumption check results (None if skipped)
    uniform_mesh: Optional[AssumptionCheck] = None
    regular_elements: Optional[AssumptionCheck] = None
    central_force: Optional[AssumptionCheck] = None
    homogeneous_stiffness: Optional[AssumptionCheck] = None
    small_strain: Optional[AssumptionCheck] = None
    affine_simple: Optional[AssumptionCheck] = None
    affine_tensor: Optional[AssumptionCheck] = None

    # Correction factors from MeshQuality
    chi_nu: float = 1.0
    chi_E: float = 1.0

    @property
    def all_checks(self) -> list[AssumptionCheck]:
        """Return all non-None assumption checks as a list."""
        checks = [
            self.uniform_mesh,
            self.regular_elements,
            self.central_force,
            self.homogeneous_stiffness,
            self.small_strain,
            self.affine_simple,
            self.affine_tensor,
        ]
        return [c for c in checks if c is not None]

    @property
    def is_valid(self) -> bool:
        """True if all verified assumptions are VALID or UNVERIFIABLE."""
        return all(
            c.status
            in (
                AssumptionStatus.VALID,
                AssumptionStatus.UNVERIFIABLE,
                AssumptionStatus.SKIPPED,
            )
            for c in self.all_checks
        )

    @property
    def warnings(self) -> list[str]:
        """Get all warning/violation messages."""
        return [
            c.message
            for c in self.all_checks
            if c.status in (AssumptionStatus.WARNING, AssumptionStatus.VIOLATED)
        ]

    @property
    def suggestions(self) -> list[str]:
        """Get all actionable suggestions for violated/warned assumptions."""
        return [
            c.suggestion
            for c in self.all_checks
            if c.suggestion
            and c.status in (AssumptionStatus.WARNING, AssumptionStatus.VIOLATED)
        ]


@dataclass
class FlexcompData:
    """Shared data accessor for a single compiled flex body.

    Provides cached, efficient access to vertex positions, face connectivity,
    and edge lists from MuJoCo's compiled flex representation. Share one
    instance across metrics and visualizers for efficiency.

    Terminology Note:
        The class is named "FlexcompData" to align with user-facing MJCF
        terminology (users define ``<flexcomp>`` elements). However, all data
        access uses MuJoCo's compiled flex arrays (model.flex_*, data.flexvert_*)
        which are populated when the model is compiled.

    Attributes:
        model: Reference to the compiled MuJoCo model.
        data: Reference to MuJoCo simulation data (contains current vertex positions).
        flex_id: Index into model.flex_* arrays (0 to model.nflex-1).
        name: Flex body name (typically matches original flexcomp name from MJCF).
        vertex_start: Start index into data.flexvert_xpos for this flex's vertices.
        n_vertices: Number of vertices in this flex body.
        element_start: Start index into model.flex_elem for this flex's elements.
        n_elements: Number of elements (triangles for dim=2, tetrahedra for dim=3).
        dim: Element dimension (2=triangle surface mesh, 3=tetrahedral volume mesh).
    """

    model: mujoco.MjModel
    data: mujoco.MjData
    flex_id: int
    name: str
    vertex_start: int
    n_vertices: int
    element_start: int
    n_elements: int
    dim: int
    skip_forward: bool = False  # If True, skip mj_fwdKinematics (for replay mode)

    # Cached data (initialized lazily)
    _rest_positions: Optional[np.ndarray] = None
    _faces: Optional[np.ndarray] = None
    _faces_pyvista: Optional[np.ndarray] = None
    _edges: Optional[np.ndarray] = None
    _element_connectivity: Optional[np.ndarray] = None
    _mesh_quality: Optional[MeshQuality] = None
    _model_type: Optional["FlexcompModel"] = None

    def __post_init__(self) -> None:
        """Initialize mutable cache fields and ensure valid vertex data.

        If skip_forward=True, marks forward as already called to prevent
        mj_fwdKinematics call. Use this when replaying recorded states where
        flexvert_xpos is already populated from the recording.
        """
        # Dataclass fields with default None are shared across instances
        # Reset them to ensure each instance has its own cache
        object.__setattr__(self, "_rest_positions", None)
        object.__setattr__(self, "_faces", None)
        object.__setattr__(self, "_faces_pyvista", None)
        object.__setattr__(self, "_edges", None)
        object.__setattr__(self, "_element_connectivity", None)
        object.__setattr__(self, "_mesh_quality", None)
        object.__setattr__(self, "_model_type", None)
        # If skip_forward is True, pretend forward was already called
        # This avoids recomputation when replaying recorded states
        object.__setattr__(self, "_forward_called", self.skip_forward)

    @classmethod
    def from_flex_id(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        flex_id: int,
        skip_forward: bool = False,
    ) -> "FlexcompData":
        """Create FlexcompData from flex ID.

        Args:
            model: Compiled MuJoCo model.
            data: MuJoCo simulation data.
            flex_id: Index into model.flex_* arrays (0 to model.nflex-1).
            skip_forward: If True, skip mj_fwdKinematics on first vertex access.
                Use when replaying recorded states where flexvert_xpos is already
                populated from the recording.

        Returns:
            FlexcompData instance configured for the specified flex body.

        Raises:
            ValueError: If flex_id is out of range [0, model.nflex).
        """
        if flex_id < 0 or flex_id >= model.nflex:
            raise ValueError(
                f"Invalid flex_id {flex_id}, model has {model.nflex} flex bodies"
            )

        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, flex_id) or ""
        vertex_start = int(model.flex_vertadr[flex_id])
        n_vertices = int(model.flex_vertnum[flex_id])
        element_start = int(model.flex_elemadr[flex_id])
        n_elements = int(model.flex_elemnum[flex_id])
        dim = int(model.flex_dim[flex_id])

        return cls(
            model=model,
            data=data,
            flex_id=flex_id,
            name=name,
            vertex_start=vertex_start,
            n_vertices=n_vertices,
            element_start=element_start,
            n_elements=n_elements,
            dim=dim,
            skip_forward=skip_forward,
        )

    @classmethod
    def from_name(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        name: str,
        skip_forward: bool = False,
    ) -> "FlexcompData":
        """Create FlexcompData from flex body name.

        Args:
            model: Compiled MuJoCo model.
            data: MuJoCo simulation data.
            name: Flex body name (typically matches original flexcomp name
                from MJCF source file, e.g., "jaw_exo_mask_flexcomp").
            skip_forward: If True, skip mj_fwdKinematics on first vertex access.
                Use when replaying recorded states where flexvert_xpos is already
                populated from the recording.

        Returns:
            FlexcompData instance for the named flex body.

        Raises:
            ValueError: If no flex body with the given name exists in model.
        """
        flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
        if flex_id < 0:
            raise ValueError(f"Flex body '{name}' not found in model")
        return cls.from_flex_id(model, data, flex_id, skip_forward=skip_forward)

    @classmethod
    def from_filter(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        flex_filter: FlexFilter,
        skip_forward: bool = False,
    ) -> "FlexcompData":
        """Create FlexcompData from FlexFilter (uses first match).

        Args:
            model: Compiled MuJoCo model.
            data: MuJoCo simulation data.
            flex_filter: Filter specifying which flex body/bodies to match.
            skip_forward: If True, skip mj_fwdKinematics on first vertex access.
                Use when replaying recorded states where flexvert_xpos is already
                populated from the recording.

        Returns:
            FlexcompData instance for the first matching flex body.

        Raises:
            ValueError: If no flex bodies match the filter criteria.
        """
        matches = flex_filter.get_matching_flexcomps(model)
        if not matches:
            raise ValueError(f"No flex bodies matched filter: {flex_filter}")
        info = matches[0]
        return cls.from_flex_id(model, data, info.flex_id, skip_forward=skip_forward)

    @classmethod
    def first(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        skip_forward: bool = False,
    ) -> "FlexcompData":
        """Create FlexcompData for first flex body in model.

        Convenience method for models with a single flex body or when
        the first one is the desired target.

        Args:
            model: Compiled MuJoCo model.
            data: MuJoCo simulation data.
            skip_forward: If True, skip mj_fwdKinematics on first vertex access.
                Use when replaying recorded states where flexvert_xpos is already
                populated from the recording.

        Returns:
            FlexcompData instance for flex_id=0.

        Raises:
            ValueError: If model has no flex bodies (model.nflex == 0).
        """
        if model.nflex == 0:
            raise ValueError("Model has no flex bodies")
        return cls.from_flex_id(model, data, 0, skip_forward=skip_forward)

    # =========================================================================
    # Vertex Access
    # =========================================================================

    def _ensure_forward_called(self) -> None:
        """Ensure mj_fwdKinematics has been called at least once.

        MuJoCo's MjData initializes flexvert_xpos to zeros. We need to call
        mj_fwdKinematics to populate valid vertex positions before any access.
        Flex computation is included in mj_fwdKinematics (stage 4).
        """
        if not self._forward_called:
            mujoco.mj_fwdKinematics(self.model, self.data)
            object.__setattr__(self, "_forward_called", True)

    def get_vertices(self) -> np.ndarray:
        """Get current deformed vertex positions.

        Ensures forward kinematics is computed on first call.

        Returns:
            (N, 3) array of vertex positions in world frame.
        """
        self._ensure_forward_called()
        return self.data.flexvert_xpos[
            self.vertex_start : self.vertex_start + self.n_vertices
        ].copy()

    def get_rest_positions(self) -> np.ndarray:
        """Get rest positions (captured on first call or after reset).

        On first call, ensures forward kinematics is computed (via mj_fwdKinematics)
        to populate valid vertex positions before capturing rest state.

        Returns:
            (N, 3) array of rest positions in world frame.
        """
        if self._rest_positions is None:
            # get_vertices() will call _ensure_forward_called() internally
            self._rest_positions = self.get_vertices()
        return self._rest_positions

    def reset_rest_positions(self) -> None:
        """Reset rest positions to current deformed state.

        Also clears the mesh quality cache since it depends on rest positions.
        Note: Does NOT call mj_fwdKinematics - assumes current positions are valid.
        """
        self._rest_positions = self.get_vertices()
        # Clear mesh quality cache (depends on rest positions)
        object.__setattr__(self, "_mesh_quality", None)

    def compute_displacements(self) -> np.ndarray:
        """Compute displacement vectors from rest to current.

        Returns:
            (N, 3) array of displacement vectors.
        """
        return self.get_vertices() - self.get_rest_positions()

    # =========================================================================
    # Element Connectivity
    # =========================================================================

    def get_element_connectivity(self) -> np.ndarray:
        """Get element-to-vertex connectivity with local indices.

        Returns:
            (E, verts_per_elem) array of local vertex indices.
        """
        if self._element_connectivity is None:
            verts_per_elem = self.dim + 1
            end = self.element_start + self.n_elements * verts_per_elem
            global_conn = self.model.flex_elem[self.element_start : end].reshape(
                self.n_elements, verts_per_elem
            )
            # Convert to local indices
            object.__setattr__(
                self, "_element_connectivity", global_conn - self.vertex_start
            )
        assert self._element_connectivity is not None
        return self._element_connectivity

    def get_faces(self) -> np.ndarray:
        """Get face connectivity as (F, 3) array of local vertex indices.

        For triangles (dim=2): Returns elements directly.
        For tetrahedra (dim=3): Extracts 4 triangular faces per tet.

        Returns:
            (F, 3) array of local vertex indices.
        """
        if self._faces is not None:
            return self._faces

        conn = self.get_element_connectivity()

        if self.dim == 2:
            # Triangles - elements are faces directly
            self._faces = conn.copy()
        else:
            # Tetrahedra - extract 4 faces per tet
            # Standard tet face ordering: (0,1,2), (0,1,3), (0,2,3), (1,2,3)
            n_faces = self.n_elements * 4
            faces = np.empty((n_faces, 3), dtype=np.int32)
            faces[0::4] = conn[:, [0, 1, 2]]
            faces[1::4] = conn[:, [0, 1, 3]]
            faces[2::4] = conn[:, [0, 2, 3]]
            faces[3::4] = conn[:, [1, 2, 3]]
            self._faces = faces

        return self._faces

    def get_faces_pyvista(self) -> np.ndarray:
        """Get face connectivity in PyVista format.

        Format: [3, v0, v1, v2, 3, v0, v1, v2, ...]

        Returns:
            1D array in PyVista face format.
        """
        if self._faces_pyvista is not None:
            return self._faces_pyvista

        faces = self.get_faces()
        n_faces = len(faces)
        # Format: [3, v0, v1, v2, 3, v0, v1, v2, ...]
        pv_faces = np.empty(n_faces * 4, dtype=np.int32)
        pv_faces[0::4] = 3
        pv_faces[1::4] = faces[:, 0]
        pv_faces[2::4] = faces[:, 1]
        pv_faces[3::4] = faces[:, 2]

        self._faces_pyvista = pv_faces
        return self._faces_pyvista

    def get_edges(self) -> np.ndarray:
        """Get unique edge list as (E, 2) array of local vertex indices.

        Edges are sorted (v1 < v2) and deduplicated.

        Returns:
            (E, 2) array of local vertex indices forming edges.
        """
        if self._edges is not None:
            return self._edges

        conn = self.get_element_connectivity()
        verts_per_elem = self.dim + 1

        # Generate all edge pairs per element
        # For triangle: 3 edges, for tet: 6 edges
        edge_pairs = []
        for i in range(verts_per_elem):
            for j in range(i + 1, verts_per_elem):
                edge_pairs.append((i, j))

        # Vectorized edge extraction
        all_edges = []
        for i, j in edge_pairs:
            v1 = conn[:, i]
            v2 = conn[:, j]
            # Sort so v1 < v2 for deduplication
            edges = np.column_stack([np.minimum(v1, v2), np.maximum(v1, v2)])
            all_edges.append(edges)

        all_edges = np.vstack(all_edges)

        # Deduplicate using structured array view
        edges_view = all_edges.view(dtype=[("v1", np.int32), ("v2", np.int32)])
        unique_edges = np.unique(edges_view).view(np.int32).reshape(-1, 2)

        self._edges = unique_edges
        return self._edges

    # =========================================================================
    # Geometry Computations
    # =========================================================================

    def compute_edge_lengths(
        self, positions: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute lengths of all edges.

        Args:
            positions: Vertex positions (N, 3). If None, uses current deformed.

        Returns:
            (E,) array of edge lengths.
        """
        if positions is None:
            positions = self.get_vertices()

        edges = self.get_edges()
        v1_pos = positions[edges[:, 0]]
        v2_pos = positions[edges[:, 1]]
        return np.linalg.norm(v2_pos - v1_pos, axis=1)

    def compute_element_volumes(
        self, positions: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute volume/area of each element.

        For triangles (dim=2): Returns area.
        For tetrahedra (dim=3): Returns volume.

        Args:
            positions: Vertex positions (N, 3). If None, uses current deformed.

        Returns:
            (E,) array of element volumes/areas.
        """
        if positions is None:
            positions = self.get_vertices()

        conn = self.get_element_connectivity()

        if self.dim == 2:
            # Triangle area = 0.5 * |cross(v1-v0, v2-v0)|
            v0 = positions[conn[:, 0]]
            v1 = positions[conn[:, 1]]
            v2 = positions[conn[:, 2]]
            cross = np.cross(v1 - v0, v2 - v0)
            return 0.5 * np.linalg.norm(cross, axis=1)
        else:
            # Tetrahedron volume = |det([v1-v0, v2-v0, v3-v0])| / 6
            v0 = positions[conn[:, 0]]
            v1 = positions[conn[:, 1]]
            v2 = positions[conn[:, 2]]
            v3 = positions[conn[:, 3]]
            # Build matrix [v1-v0, v2-v0, v3-v0] for each tet
            mat = np.stack([v1 - v0, v2 - v0, v3 - v0], axis=-1)
            dets = np.linalg.det(mat)
            return np.abs(dets) / 6.0

    def compute_element_centroids(
        self, positions: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute centroid of each element.

        Args:
            positions: Vertex positions (N, 3). If None, uses current deformed.

        Returns:
            (E, 3) array of element centroids.
        """
        if positions is None:
            positions = self.get_vertices()

        conn = self.get_element_connectivity()

        # Average vertex positions per element
        element_verts = positions[conn]  # (E, verts_per_elem, 3)
        return element_verts.mean(axis=1)

    # =========================================================================
    # Mesh Quality and Model Detection
    # =========================================================================

    def compute_mesh_quality(self) -> MeshQuality:
        """Compute mesh quality metrics for lattice-to-continuum corrections.

        Analyzes the rest configuration geometry to compute correction factors
        χ_ν and χ_E for material property mapping from constraint-based to
        continuum models.

        The result is cached until ``reset_rest_positions()`` is called.

        Angle Variance Computation:
            For each element, all interior angles are computed and compared
            to the ideal angle for that element type:

            - **2D Triangles**: Ideal angle = 60° = π/3 radians
              Each triangle contributes 3 angles.

            - **3D Tetrahedra**: Ideal dihedral angle = arccos(1/3) ≈ 70.53°
              This is the angle between adjacent faces of a regular tetrahedron.
              Each tetrahedron contributes 6 dihedral angles.

            The variance is computed as::

                σ² = (1/N) Σ (θᵢ - θ_ideal)²

            where N is the total number of angles across all elements.

        Returns:
            MeshQuality dataclass with:
            - angle_variance: Variance from ideal angles (rad²)
            - aspect_ratio_mean: Mean longest/shortest edge ratio
            - edge_length_variance: Normalized edge length variance
            - max_angle: Maximum angle in mesh (rad)
            - dim: Element dimension (2 or 3)

        Example:
            flex_data = FlexcompData.from_name(model, data, "soft_mask")
            quality = flex_data.compute_mesh_quality()

            print(f"Angle variance: {quality.angle_variance:.4f} rad²")
            print(f"Poisson correction χ_ν: {quality.chi_nu:.3f}")
            print(f"Modulus correction χ_E: {quality.chi_E:.3f}")

            # Check for warnings
            for warning in quality.warnings:
                print(f"⚠ {warning}")

        See Also:
            MeshQuality: Dataclass with correction factor properties
            FlexcompModel: Material property mapping documentation
        """
        # Return cached result if available
        if self._mesh_quality is not None:
            return self._mesh_quality

        rest_positions = self.get_rest_positions()
        conn = self.get_element_connectivity()

        # ----- Compute edge lengths and variance -----
        edge_lengths = self.compute_edge_lengths(rest_positions)
        mean_edge_length = np.mean(edge_lengths)
        edge_length_variance = np.var(edge_lengths) / (mean_edge_length**2 + 1e-10)

        # ----- Compute aspect ratios per element -----
        # For each element, find longest/shortest edge
        verts_per_elem = self.dim + 1
        n_edges_per_elem = verts_per_elem * (verts_per_elem - 1) // 2

        element_edge_lengths = np.zeros((self.n_elements, n_edges_per_elem))
        edge_idx = 0
        for i in range(verts_per_elem):
            for j in range(i + 1, verts_per_elem):
                v1 = rest_positions[conn[:, i]]
                v2 = rest_positions[conn[:, j]]
                element_edge_lengths[:, edge_idx] = np.linalg.norm(v2 - v1, axis=1)
                edge_idx += 1

        max_edges = np.max(element_edge_lengths, axis=1)
        min_edges = np.min(element_edge_lengths, axis=1)
        aspect_ratios = max_edges / (min_edges + 1e-10)
        aspect_ratio_mean = float(np.mean(aspect_ratios))

        # ----- Compute interior angles -----
        if self.dim == 2:
            # Triangle: 3 interior angles per element
            # Ideal angle = 60° = π/3
            ideal_angle = np.pi / 3.0
            angles = self._compute_triangle_angles(rest_positions, conn)
        else:
            # Tetrahedron: 6 dihedral angles per element
            # Ideal dihedral angle = arccos(1/3) ≈ 70.53°
            ideal_angle = np.arccos(1.0 / 3.0)
            angles = self._compute_tetrahedron_dihedral_angles(rest_positions, conn)

        # Angle variance from ideal
        angle_deviations = angles - ideal_angle
        angle_variance = float(np.var(angle_deviations))
        max_angle = float(np.max(angles))

        quality = MeshQuality(
            angle_variance=angle_variance,
            aspect_ratio_mean=aspect_ratio_mean,
            edge_length_variance=float(edge_length_variance),
            max_angle=max_angle,
            dim=self.dim,
        )

        # Cache the result
        object.__setattr__(self, "_mesh_quality", quality)
        return quality

    def _compute_triangle_angles(
        self, positions: np.ndarray, conn: np.ndarray
    ) -> np.ndarray:
        """Compute all interior angles for triangular elements.

        Args:
            positions: (N, 3) vertex positions.
            conn: (E, 3) element connectivity.

        Returns:
            (E*3,) array of all interior angles in radians.
        """
        v0, v1, v2 = positions[conn[:, 0]], positions[conn[:, 1]], positions[conn[:, 2]]

        # Edge vectors for each vertex
        # At v0: angle between (v1-v0) and (v2-v0)
        # At v1: angle between (v0-v1) and (v2-v1)
        # At v2: angle between (v0-v2) and (v1-v2)

        def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            """Compute angle between vectors a and b (row-wise)."""
            a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
            b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
            cos_angle = np.clip(np.sum(a_norm * b_norm, axis=1), -1.0, 1.0)
            return np.arccos(cos_angle)

        angle_at_v0 = angle_between(v1 - v0, v2 - v0)
        angle_at_v1 = angle_between(v0 - v1, v2 - v1)
        angle_at_v2 = angle_between(v0 - v2, v1 - v2)

        return np.concatenate([angle_at_v0, angle_at_v1, angle_at_v2])

    def _compute_tetrahedron_dihedral_angles(
        self, positions: np.ndarray, conn: np.ndarray
    ) -> np.ndarray:
        """Compute all dihedral angles for tetrahedral elements.

        A dihedral angle is the angle between two adjacent faces.
        Each tetrahedron has 6 edges, each edge has one dihedral angle.

        Args:
            positions: (N, 3) vertex positions.
            conn: (E, 4) element connectivity.

        Returns:
            (E*6,) array of all dihedral angles in radians.
        """
        v0 = positions[conn[:, 0]]
        v1 = positions[conn[:, 1]]
        v2 = positions[conn[:, 2]]
        v3 = positions[conn[:, 3]]

        # Compute face normals for the 4 faces
        # Face 0: v0, v1, v2 (opposite v3)
        # Face 1: v0, v1, v3 (opposite v2)
        # Face 2: v0, v2, v3 (opposite v1)
        # Face 3: v1, v2, v3 (opposite v0)

        def face_normal(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
            """Compute normal of triangle (a, b, c)."""
            n = np.cross(b - a, c - a)
            return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-10)

        n0 = face_normal(v0, v1, v2)  # opposite v3
        n1 = face_normal(v0, v1, v3)  # opposite v2
        n2 = face_normal(v0, v2, v3)  # opposite v1
        n3 = face_normal(v1, v2, v3)  # opposite v0

        def dihedral_angle(na: np.ndarray, nb: np.ndarray) -> np.ndarray:
            """Compute dihedral angle between faces with normals na and nb."""
            cos_angle = np.clip(np.sum(na * nb, axis=1), -1.0, 1.0)
            # Dihedral angle is π - arccos(n_a · n_b) for outward normals
            # But for inward-consistent normals, it's just arccos
            return np.arccos(np.abs(cos_angle))

        # 6 edges → 6 dihedral angles
        # Edge (v0,v1): between faces (v0,v1,v2) and (v0,v1,v3) → n0, n1
        # Edge (v0,v2): between faces (v0,v1,v2) and (v0,v2,v3) → n0, n2
        # Edge (v0,v3): between faces (v0,v1,v3) and (v0,v2,v3) → n1, n2
        # Edge (v1,v2): between faces (v0,v1,v2) and (v1,v2,v3) → n0, n3
        # Edge (v1,v3): between faces (v0,v1,v3) and (v1,v2,v3) → n1, n3
        # Edge (v2,v3): between faces (v0,v2,v3) and (v1,v2,v3) → n2, n3

        d01 = dihedral_angle(n0, n1)
        d02 = dihedral_angle(n0, n2)
        d03 = dihedral_angle(n1, n2)
        d12 = dihedral_angle(n0, n3)
        d13 = dihedral_angle(n1, n3)
        d23 = dihedral_angle(n2, n3)

        return np.concatenate([d01, d02, d03, d12, d13, d23])

    def detect_model_type(self) -> "FlexcompModel":
        """Detect the mechanical model type of this flexcomp.

        Heuristically determines whether the flexcomp uses constraint-based
        or continuum elasticity by examining MuJoCo model properties.

        Detection Logic:
            1. Check for ``mjEQ_FLEX`` equality constraints → CONSTRAINT
            2. Check for ``flex_edgestiffness > 0`` → CONTINUUM
            3. Both present → HYBRID
            4. Neither → UNKNOWN

        Note:
            This is a heuristic. For explicit control, specify the model type
            directly when creating metrics.

        Returns:
            FlexcompModel enum value (CONSTRAINT, CONTINUUM, HYBRID, or UNKNOWN).

        Example:
            flex_data = FlexcompData.from_name(model, data, "my_flex")
            model_type = flex_data.detect_model_type()

            if model_type == FlexcompModel.CONSTRAINT:
                print("Using constraint-based elasticity")
            elif model_type == FlexcompModel.CONTINUUM:
                print("Using continuum FEM elasticity")
        """
        # Return cached result if available
        if self._model_type is not None:
            return self._model_type

        # Import here to avoid circular import
        from exoforge_evaluation.metrics.deformation_metrics import FlexcompModel

        has_flex_equality = False
        has_edge_stiffness = False

        # Check for flex equality constraint
        for eq_id in range(self.model.neq):
            if self.model.eq_type[eq_id] == mujoco.mjtEq.mjEQ_FLEX:
                # eq_obj1id contains flex_id for mjEQ_FLEX
                if self.model.eq_obj1id[eq_id] == self.flex_id:
                    has_flex_equality = True
                    break

        # Check edge stiffness (indicates continuum component)
        # Note: flex_edgestiffness may not exist in all MuJoCo versions
        if hasattr(self.model, "flex_edgestiffness"):
            edge_start = self.model.flex_edgeadr[self.flex_id]
            n_edges = self.model.flex_edgenum[self.flex_id]
            if n_edges > 0:
                stiffness = self.model.flex_edgestiffness[
                    edge_start : edge_start + n_edges
                ]
                has_edge_stiffness = bool(np.any(stiffness > 0))

        # Determine model type
        if has_flex_equality and has_edge_stiffness:
            model_type = FlexcompModel.HYBRID
        elif has_flex_equality:
            model_type = FlexcompModel.CONSTRAINT
        elif has_edge_stiffness:
            model_type = FlexcompModel.CONTINUUM
        else:
            model_type = FlexcompModel.UNKNOWN

        # Cache the result
        object.__setattr__(self, "_model_type", model_type)
        return model_type

    # =========================================================================
    # Assumption Verification
    # =========================================================================

    def compute_edge_strains(self) -> np.ndarray:
        """Compute engineering strain for each edge.

        Computes ε = (L - L₀) / L₀ for each edge, where L is the current
        length and L₀ is the rest length.

        This method is NOT cached to support real-time visualization.
        For cached rest lengths, the rest positions are used from
        ``get_rest_positions()``.

        Returns:
            (E,) array of strains (dimensionless). Positive = tensile,
            negative = compressive.

        Example:
            flex_data = FlexcompData.from_name(model, data, "my_flex")
            flex_data.reset_rest_positions()  # Capture rest state

            # After deformation...
            strains = flex_data.compute_edge_strains()
            max_strain = np.max(np.abs(strains))
            print(f"Max strain: {max_strain*100:.1f}%")
        """
        rest_positions = self.get_rest_positions()
        current_positions = self.get_vertices()

        rest_lengths = self.compute_edge_lengths(rest_positions)
        current_lengths = self.compute_edge_lengths(current_positions)

        # Avoid division by zero
        safe_rest = np.maximum(rest_lengths, 1e-10)
        return (current_lengths - rest_lengths) / safe_rest

    def _verify_uniform_mesh(self) -> AssumptionCheck:
        """Verify Assumption #1: Uniform mesh (all elements ~equal size).

        Checks edge length variance against thresholds.

        Returns:
            AssumptionCheck with uniform mesh verification result.
        """
        quality = self.compute_mesh_quality()
        variance = quality.edge_length_variance

        warn_thresh = AssumptionReport.EDGE_LENGTH_VARIANCE_WARN
        fail_thresh = AssumptionReport.EDGE_LENGTH_VARIANCE_FAIL

        if variance > fail_thresh:
            status = AssumptionStatus.VIOLATED
            message = (
                f"Non-uniform mesh: edge length CV² = {variance:.3f} > {fail_thresh:.2f}. "
                "Material property mapping assumes uniform element sizes."
            )
            suggestion = (
                f"Apply mesh quality correction: E_eff = E × χ_E where χ_E = {quality.chi_E:.3f}. "
                "Consider remeshing for more uniform element sizes."
            )
        elif variance > warn_thresh:
            status = AssumptionStatus.WARNING
            message = (
                f"Partially non-uniform mesh: edge length CV² = {variance:.3f} > {warn_thresh:.2f}. "
                "Material property estimates may be less accurate."
            )
            suggestion = f"Apply mesh quality correction: E_eff = E × χ_E where χ_E = {quality.chi_E:.3f}."
        else:
            status = AssumptionStatus.VALID
            message = (
                f"Uniform mesh: edge length CV² = {variance:.3f} ≤ {warn_thresh:.2f}."
            )
            suggestion = ""

        return AssumptionCheck(
            name="uniform_mesh",
            status=status,
            metric_value=variance,
            threshold=warn_thresh,
            message=message,
            suggestion=suggestion,
        )

    def _verify_regular_elements(self) -> AssumptionCheck:
        """Verify Assumption #2: Regular elements (equilateral/regular shapes).

        Checks angle variance and maximum angle against thresholds.
        Detects potential auxetic behavior for angles > 120°.

        Returns:
            AssumptionCheck with regular elements verification result.
        """
        quality = self.compute_mesh_quality()
        angle_var = quality.angle_variance
        max_angle = quality.max_angle

        warn_thresh = AssumptionReport.ANGLE_VARIANCE_WARN
        fail_thresh = AssumptionReport.ANGLE_VARIANCE_FAIL
        auxetic_thresh = AssumptionReport.MAX_ANGLE_AUXETIC

        # Check for auxetic behavior first (most severe)
        if max_angle > auxetic_thresh:
            status = AssumptionStatus.VIOLATED
            max_angle_deg = np.degrees(max_angle)
            message = (
                f"Potential auxetic behavior: max angle = {max_angle_deg:.1f}° > 120°. "
                "Lattice may exhibit negative Poisson ratio (ν < 0)."
            )
            suggestion = (
                "Remesh to eliminate obtuse angles > 120°. "
                "For auxetic materials, use CONTINUUM model with explicit ν specification."
            )
        elif angle_var > fail_thresh:
            status = AssumptionStatus.VIOLATED
            ideal_angle = 60.0 if self.dim == 2 else 70.53
            message = (
                f"Irregular elements: angle variance = {angle_var:.4f} rad² > {fail_thresh:.3f}. "
                f"Ideal angle = {ideal_angle:.1f}°."
            )
            suggestion = (
                f"Apply corrections: ν_eff = ν × χ_ν where χ_ν = {quality.chi_nu:.3f}, "
                f"E_eff = E × χ_E where χ_E = {quality.chi_E:.3f}. "
                "Consider remeshing for more regular elements."
            )
        elif angle_var > warn_thresh:
            status = AssumptionStatus.WARNING
            message = f"Partially irregular elements: angle variance = {angle_var:.4f} rad² > {warn_thresh:.3f}."
            suggestion = (
                f"Apply corrections: ν_eff = ν × χ_ν where χ_ν = {quality.chi_nu:.3f}, "
                f"E_eff = E × χ_E where χ_E = {quality.chi_E:.3f}."
            )
        else:
            status = AssumptionStatus.VALID
            message = f"Regular elements: angle variance = {angle_var:.4f} rad² ≤ {warn_thresh:.3f}."
            suggestion = ""

        return AssumptionCheck(
            name="regular_elements",
            status=status,
            metric_value=angle_var,
            threshold=warn_thresh,
            message=message,
            suggestion=suggestion,
        )

    def _verify_central_force(self) -> AssumptionCheck:
        """Verify Assumption #3: Central-force springs.

        This assumption cannot be verified from geometry alone - it depends
        on the physical model configuration (edge constraints vs bending).

        Returns:
            AssumptionCheck marked as UNVERIFIABLE.
        """
        return AssumptionCheck(
            name="central_force",
            status=AssumptionStatus.UNVERIFIABLE,
            metric_value=None,
            threshold=0.0,
            message=(
                "Central-force spring assumption cannot be verified from geometry. "
                "Requires inspection of model configuration."
            ),
            suggestion=(
                "Ensure flexcomp uses edge constraints without bending stiffness. "
                "Check that flex_edgebending and flex_elembending are 0 or disabled."
            ),
        )

    def _verify_homogeneous_stiffness(
        self, stiffness_array: np.ndarray
    ) -> AssumptionCheck:
        """Verify Assumption #4: Homogeneous stiffness (all edges identical k).

        Args:
            stiffness_array: (E,) array of edge stiffness values.

        Returns:
            AssumptionCheck with homogeneous stiffness verification result.
        """
        if len(stiffness_array) == 0:
            return AssumptionCheck(
                name="homogeneous_stiffness",
                status=AssumptionStatus.SKIPPED,
                metric_value=None,
                threshold=0.0,
                message="No stiffness data provided.",
                suggestion="",
            )

        mean_k = np.mean(stiffness_array)
        if mean_k < 1e-10:
            return AssumptionCheck(
                name="homogeneous_stiffness",
                status=AssumptionStatus.WARNING,
                metric_value=0.0,
                threshold=AssumptionReport.STIFFNESS_CV_WARN,
                message="Mean stiffness is near zero.",
                suggestion="Check stiffness configuration.",
            )

        # Coefficient of variation
        cv = np.std(stiffness_array) / mean_k

        warn_thresh = AssumptionReport.STIFFNESS_CV_WARN
        fail_thresh = AssumptionReport.STIFFNESS_CV_FAIL

        if cv > fail_thresh:
            status = AssumptionStatus.VIOLATED
            message = (
                f"Non-homogeneous stiffness: CV = {cv * 100:.1f}% > {fail_thresh * 100:.0f}%. "
                "Edge stiffness varies significantly across mesh."
            )
            suggestion = (
                f"Use mean stiffness k̄ = {mean_k:.1f} N/m for homogenized analysis, "
                "or use local property estimates for each region."
            )
        elif cv > warn_thresh:
            status = AssumptionStatus.WARNING
            message = f"Partially non-homogeneous stiffness: CV = {cv * 100:.1f}% > {warn_thresh * 100:.0f}%."
            suggestion = f"Consider using mean stiffness k̄ = {mean_k:.1f} N/m."
        else:
            status = AssumptionStatus.VALID
            message = f"Homogeneous stiffness: CV = {cv * 100:.1f}% ≤ {warn_thresh * 100:.0f}%."
            suggestion = ""

        return AssumptionCheck(
            name="homogeneous_stiffness",
            status=status,
            metric_value=cv,
            threshold=warn_thresh,
            message=message,
            suggestion=suggestion,
        )

    def _verify_small_strain(self) -> AssumptionCheck:
        """Verify Assumption #5: Small strain regime (linear elasticity valid).

        Checks maximum edge strain against thresholds.

        Returns:
            AssumptionCheck with small strain verification result.
        """
        strains = self.compute_edge_strains()
        abs_strains = np.abs(strains)
        max_strain = float(np.max(abs_strains))
        mean_strain = float(np.mean(abs_strains))

        warn_thresh = AssumptionReport.MAX_STRAIN_WARN
        fail_thresh = AssumptionReport.MAX_STRAIN_FAIL

        if max_strain > fail_thresh:
            status = AssumptionStatus.VIOLATED
            message = (
                f"Large strain detected: max |ε| = {max_strain * 100:.1f}% > {fail_thresh * 100:.0f}%. "
                "Linear elasticity assumption is significantly violated."
            )
            suggestion = (
                "Consider using nonlinear hyperelastic model (e.g., Neo-Hookean, Mooney-Rivlin). "
                "Energy estimates from linear elasticity may be substantially inaccurate."
            )
        elif max_strain > warn_thresh:
            status = AssumptionStatus.WARNING
            message = (
                f"Small strain assumption may be violated: max |ε| = {max_strain * 100:.1f}% > "
                f"{warn_thresh * 100:.0f}%. Mean |ε| = {mean_strain * 100:.2f}%."
            )
            suggestion = (
                "Consider nonlinear hyperelastic models for improved accuracy. "
                "Linear elastic energy U = ½·E·ε² underestimates true energy at large strains."
            )
        else:
            status = AssumptionStatus.VALID
            message = (
                f"Small strain valid: max |ε| = {max_strain * 100:.2f}% ≤ {warn_thresh * 100:.0f}%. "
                f"Mean |ε| = {mean_strain * 100:.2f}%."
            )
            suggestion = ""

        return AssumptionCheck(
            name="small_strain",
            status=status,
            metric_value=max_strain,
            threshold=warn_thresh,
            message=message,
            suggestion=suggestion,
        )

    def _verify_affine_simple(self) -> AssumptionCheck:
        """Verify Assumption #6a: Affine deformation (simple edge-based check).

        Checks variance of edge strains within each element. High variance
        indicates non-affine deformation where strain is not uniform.

        This is a fast O(E) approximation suitable for real-time use.

        Returns:
            AssumptionCheck with affine deformation verification result.
        """
        strains = self.compute_edge_strains()
        edges = self.get_edges()
        conn = self.get_element_connectivity()

        # For each element, collect strains of its edges
        element_strain_vars = []

        for elem_idx in range(self.n_elements):
            elem_verts = set(conn[elem_idx])
            # Find edges belonging to this element
            elem_edge_mask = np.array(
                [
                    edges[i, 0] in elem_verts and edges[i, 1] in elem_verts
                    for i in range(len(edges))
                ]
            )
            elem_strains = strains[elem_edge_mask]
            if len(elem_strains) > 1:
                element_strain_vars.append(np.var(elem_strains))

        if not element_strain_vars:
            return AssumptionCheck(
                name="affine_simple",
                status=AssumptionStatus.SKIPPED,
                metric_value=None,
                threshold=0.0,
                message="Could not compute element strain variance.",
                suggestion="",
            )

        # Normalize by mean strain squared to get relative variance
        mean_abs_strain = float(np.mean(np.abs(strains)))
        if mean_abs_strain < 1e-10:
            # No significant strain - affine by default
            return AssumptionCheck(
                name="affine_simple",
                status=AssumptionStatus.VALID,
                metric_value=0.0,
                threshold=AssumptionReport.STRAIN_VARIANCE_WARN,
                message="Negligible strain - affine deformation assumed.",
                suggestion="",
            )

        mean_var = float(np.mean(element_strain_vars))
        normalized_var = mean_var / (mean_abs_strain**2 + 1e-10)

        warn_thresh = AssumptionReport.STRAIN_VARIANCE_WARN
        fail_thresh = AssumptionReport.STRAIN_VARIANCE_FAIL

        if normalized_var > fail_thresh:
            status = AssumptionStatus.VIOLATED
            message = (
                f"Non-affine deformation: normalized strain variance = {normalized_var:.3f} > "
                f"{fail_thresh:.2f}. Strain varies significantly within elements."
            )
            suggestion = (
                "Cauchy-Born homogenization assumes affine deformation. "
                "Consider finer mesh or local property estimation."
            )
        elif normalized_var > warn_thresh:
            status = AssumptionStatus.WARNING
            message = (
                f"Partially non-affine deformation: normalized strain variance = {normalized_var:.3f} > "
                f"{warn_thresh:.2f}."
            )
            suggestion = (
                "Consider mesh refinement for more uniform strain distribution."
            )
        else:
            status = AssumptionStatus.VALID
            message = (
                f"Affine deformation valid: normalized strain variance = {normalized_var:.3f} ≤ "
                f"{warn_thresh:.2f}."
            )
            suggestion = ""

        return AssumptionCheck(
            name="affine_simple",
            status=status,
            metric_value=normalized_var,
            threshold=warn_thresh,
            message=message,
            suggestion=suggestion,
        )

    def _verify_affine_tensor(self) -> AssumptionCheck:
        """Verify Assumption #6b: Affine deformation (full tensor check).

        Computes deformation gradient F per element and checks variance
        of F components. More accurate but computationally expensive O(E×9).

        Returns:
            AssumptionCheck with affine deformation verification result.
        """
        rest_positions = self.get_rest_positions()
        current_positions = self.get_vertices()
        conn = self.get_element_connectivity()

        if self.dim == 2:
            # 2D triangles: F is 3x3 (in 3D space) or 2x2 (in-plane)
            # Compute deformation gradient for each triangle
            F_list = []
            for elem_idx in range(self.n_elements):
                v_rest = rest_positions[conn[elem_idx]]  # (3, 3)
                v_curr = current_positions[conn[elem_idx]]  # (3, 3)

                # Edge vectors in rest and current configuration
                e1_rest = v_rest[1] - v_rest[0]
                e2_rest = v_rest[2] - v_rest[0]
                e1_curr = v_curr[1] - v_curr[0]
                e2_curr = v_curr[2] - v_curr[0]

                # Build matrices [e1, e2] and solve for F: F @ rest = curr
                # In 2D (x,y plane): F @ [e1_rest, e2_rest].T = [e1_curr, e2_curr].T
                rest_mat = np.column_stack([e1_rest[:2], e2_rest[:2]])
                curr_mat = np.column_stack([e1_curr[:2], e2_curr[:2]])

                try:
                    F_2d = curr_mat @ np.linalg.inv(rest_mat)
                    F_list.append(F_2d.flatten())
                except np.linalg.LinAlgError:
                    # Singular matrix - degenerate element
                    F_list.append(np.array([1, 0, 0, 1]))  # Identity

            F_array = np.array(F_list)  # (n_elements, 4)

        else:
            # 3D tetrahedra: F is 3x3
            F_list = []
            for elem_idx in range(self.n_elements):
                v_rest = rest_positions[conn[elem_idx]]  # (4, 3)
                v_curr = current_positions[conn[elem_idx]]  # (4, 3)

                # Edge vectors
                e1_rest = v_rest[1] - v_rest[0]
                e2_rest = v_rest[2] - v_rest[0]
                e3_rest = v_rest[3] - v_rest[0]
                e1_curr = v_curr[1] - v_curr[0]
                e2_curr = v_curr[2] - v_curr[0]
                e3_curr = v_curr[3] - v_curr[0]

                rest_mat = np.column_stack([e1_rest, e2_rest, e3_rest])
                curr_mat = np.column_stack([e1_curr, e2_curr, e3_curr])

                try:
                    F_3d = curr_mat @ np.linalg.inv(rest_mat)
                    F_list.append(F_3d.flatten())
                except np.linalg.LinAlgError:
                    F_list.append(np.eye(3).flatten())

            F_array = np.array(F_list)  # (n_elements, 9)

        # Compute variance of each F component across elements
        F_mean = np.mean(F_array, axis=0)
        F_var = np.var(F_array, axis=0)

        # Total variance (Frobenius norm of variance)
        total_var = float(np.sum(F_var))

        # Normalize by deviation from identity
        identity_flat = np.eye(2 if self.dim == 2 else 3).flatten()
        mean_deviation = float(np.linalg.norm(F_mean - identity_flat))

        if mean_deviation < 1e-10:
            # No significant deformation
            return AssumptionCheck(
                name="affine_tensor",
                status=AssumptionStatus.VALID,
                metric_value=0.0,
                threshold=AssumptionReport.STRAIN_VARIANCE_WARN,
                message="Negligible deformation - affine by default.",
                suggestion="",
            )

        normalized_var = total_var / (mean_deviation**2 + 1e-10)

        warn_thresh = AssumptionReport.STRAIN_VARIANCE_WARN
        fail_thresh = AssumptionReport.STRAIN_VARIANCE_FAIL

        if normalized_var > fail_thresh:
            status = AssumptionStatus.VIOLATED
            message = (
                f"Non-affine deformation (tensor): normalized F variance = {normalized_var:.3f} > "
                f"{fail_thresh:.2f}. Deformation gradient varies significantly."
            )
            suggestion = (
                "Cauchy-Born homogenization requires affine deformation. "
                "Consider finer mesh or spatially-varying property estimation."
            )
        elif normalized_var > warn_thresh:
            status = AssumptionStatus.WARNING
            message = (
                f"Partially non-affine deformation: normalized F variance = {normalized_var:.3f} > "
                f"{warn_thresh:.2f}."
            )
            suggestion = "Consider mesh refinement for more uniform deformation."
        else:
            status = AssumptionStatus.VALID
            message = (
                f"Affine deformation valid (tensor): normalized F variance = {normalized_var:.3f} ≤ "
                f"{warn_thresh:.2f}."
            )
            suggestion = ""

        return AssumptionCheck(
            name="affine_tensor",
            status=status,
            metric_value=normalized_var,
            threshold=warn_thresh,
            message=message,
            suggestion=suggestion,
        )

    def verify_model_compatibility(
        self, required_model: "FlexcompModel"
    ) -> AssumptionCheck:
        """Verify that detected model type matches required model.

        Useful for metrics that assume a specific model type (e.g.,
        DeformationEnergyMetric assumes CONTINUUM, ConstraintEnergyMetric
        assumes CONSTRAINT).

        Args:
            required_model: The FlexcompModel type required by the metric.

        Returns:
            AssumptionCheck with model compatibility result.
        """
        from exoforge_evaluation.metrics.deformation_metrics import FlexcompModel

        detected = self.detect_model_type()

        if detected == required_model:
            return AssumptionCheck(
                name="model_compatibility",
                status=AssumptionStatus.VALID,
                metric_value=None,
                threshold=0.0,
                message=f"Model type matches: {detected.value}.",
                suggestion="",
            )
        elif detected == FlexcompModel.HYBRID:
            return AssumptionCheck(
                name="model_compatibility",
                status=AssumptionStatus.WARNING,
                metric_value=None,
                threshold=0.0,
                message=(
                    f"Hybrid model detected, but metric assumes {required_model.value}. "
                    "Results may include contributions from both mechanisms."
                ),
                suggestion=(
                    f"For pure {required_model.value} analysis, disable the other mechanism "
                    "in the MuJoCo model configuration."
                ),
            )
        elif detected == FlexcompModel.UNKNOWN:
            return AssumptionCheck(
                name="model_compatibility",
                status=AssumptionStatus.WARNING,
                metric_value=None,
                threshold=0.0,
                message=(
                    f"Could not detect model type; metric assumes {required_model.value}."
                ),
                suggestion="Verify model configuration matches expected type.",
            )
        else:
            return AssumptionCheck(
                name="model_compatibility",
                status=AssumptionStatus.VIOLATED,
                metric_value=None,
                threshold=0.0,
                message=(
                    f"Model type mismatch: detected {detected.value}, "
                    f"but metric assumes {required_model.value}."
                ),
                suggestion=(
                    f"Use a metric designed for {detected.value} model, or reconfigure "
                    f"the flexcomp to use {required_model.value}."
                ),
            )

    def verify_assumptions(
        self,
        flags: VerificationFlags = VerificationFlags.FAST,
        stiffness_array: Optional[np.ndarray] = None,
    ) -> AssumptionReport:
        """Verify lattice-to-continuum mapping assumptions.

        Performs selective verification of the 6 assumptions required for
        accurate material property mapping from constraint-based to continuum
        models. Use VerificationFlags to control which checks run.

        NOT cached - safe for real-time visualization. Each call recomputes
        strain-based checks from current deformed state.

        Args:
            flags: VerificationFlags controlling which checks to perform.
                Default: FAST (geometry + simple strain checks).
                Use NONE for maximum real-time performance.
                Use ALL for comprehensive offline analysis.
            stiffness_array: Optional (E,) array of edge stiffness values
                for homogeneous stiffness check. If None and
                HOMOGENEOUS_STIFFNESS flag is set, that check is skipped.

        Returns:
            AssumptionReport with verification results. Skipped checks
            have None values.

        Example:
            # Real-time visualization - minimal checks
            report = flex_data.verify_assumptions(flags=VerificationFlags.NONE)

            # Standard real-time - fast checks
            report = flex_data.verify_assumptions(flags=VerificationFlags.FAST)

            # Offline analysis - full verification
            report = flex_data.verify_assumptions(
                flags=VerificationFlags.ALL,
                stiffness_array=edge_stiffnesses,
            )

            if not report.is_valid:
                for warning in report.warnings:
                    print(f"⚠ {warning}")
                for suggestion in report.suggestions:
                    print(f"💡 {suggestion}")

        See Also:
            VerificationFlags: Control which assumptions to verify
            AssumptionReport: Result dataclass with threshold constants
        """
        report = AssumptionReport()

        # Get mesh quality for geometry-based checks and chi factors
        quality = self.compute_mesh_quality()
        report.chi_nu = quality.chi_nu
        report.chi_E = quality.chi_E

        # #1 Uniform mesh
        if flags & VerificationFlags.UNIFORM_MESH:
            report.uniform_mesh = self._verify_uniform_mesh()

        # #2 Regular elements
        if flags & VerificationFlags.REGULAR_ELEMENTS:
            report.regular_elements = self._verify_regular_elements()

        # #3 Central-force springs (always unverifiable)
        if flags & VerificationFlags.CENTRAL_FORCE:
            report.central_force = self._verify_central_force()

        # #4 Homogeneous stiffness
        if flags & VerificationFlags.HOMOGENEOUS_STIFFNESS:
            if stiffness_array is not None:
                report.homogeneous_stiffness = self._verify_homogeneous_stiffness(
                    stiffness_array
                )
            else:
                report.homogeneous_stiffness = AssumptionCheck(
                    name="homogeneous_stiffness",
                    status=AssumptionStatus.SKIPPED,
                    metric_value=None,
                    threshold=0.0,
                    message="Stiffness array not provided.",
                    suggestion="Pass stiffness_array to verify_assumptions() for this check.",
                )

        # #5 Small strain
        if flags & VerificationFlags.SMALL_STRAIN:
            report.small_strain = self._verify_small_strain()

        # #6a Affine deformation (simple)
        if flags & VerificationFlags.AFFINE_SIMPLE:
            report.affine_simple = self._verify_affine_simple()

        # #6b Affine deformation (tensor)
        if flags & VerificationFlags.AFFINE_TENSOR:
            report.affine_tensor = self._verify_affine_tensor()

        return report
