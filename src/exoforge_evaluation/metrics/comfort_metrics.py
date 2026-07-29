#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Comfort and Pressure Distribution Metrics
==========================================

Evaluates wearer comfort for exoskeleton designs by analyzing
contact forces, pressure distribution, and computing composite comfort scores.

Terminology Note (flexcomp vs flex)
-----------------------------------

In MuJoCo's MJCF format:

- **<flexcomp>**: High-level convenience element in source MJCF files that
  defines a deformable body with mesh file, material properties, pin
  constraints, etc.

- **<flex>**: Low-level compiled representation containing explicit vertex
  arrays, edge lists, and element connectivity. This is what MuJoCo's
  runtime API (``mjOBJ_FLEX``) accesses.

This module uses **ContactFilterType.FLEX** to match against compiled flex
bodies via ``model.flex_*`` arrays. The names typically retain their original
flexcomp naming from MJCF source files (e.g., "jaw_exo_mask_flexcomp").

Modular Filter System
---------------------

ContactFilter: Flexible contact selection for arbitrary models
    - ContactFilterType.GEOM: Filter by geom names or prefixes
    - ContactFilterType.FLEX: Filter by flex names (compiled from <flexcomp>)
    - ContactFilterType.BODY: Filter by body names (includes all geoms)
    - include_children option for hierarchical body selection

ContactSource: Identifies contact participants with support for:
    - Geom-geom contacts (rigid body collisions)
    - Flex-geom contacts (deformable body to rigid body)
    - Flex-flex contacts (deformable body to deformable body)
    - Flex vertex contacts (specific vertex collision)
    - Flex element contacts (face/edge collision)

Factory methods:
    - ContactFilter.from_geom_prefix("mask_")
    - ContactFilter.from_geom_names(["chin", "cheek"])
    - ContactFilter.from_flex_name("soft_tissue")
    - ContactFilter.from_flexcomp_name("jaw_exo_mask_flexcomp")  # Alias for clarity
    - ContactFilter.from_body_name("exoskeleton", include_children=True)

Metrics Provided:
    ContactForceMetric: Raw contact force analysis
        - Uses source_filter and target_filter for flexible contact selection
        - Extracts forces from MuJoCo contact data (data.contact, data.efc_force)
        - Reports: total_force, max_force, mean_force, friction_force
        - Returns ContactInfo list with ContactSource for each side

    PressureDistributionMetric: Spatial pressure analysis
        - Classifies contacts into anatomical regions (chin, cheeks, neck)
        - Estimates pressure from force / contact_area
        - Reports: region_pressures, uniformity_index

    ComfortScoreMetric: Composite comfort assessment
        - Combines force and pressure metrics into 0-100 score
        - Configurable thresholds based on comfort research
        - Weights: 40% force, 40% pressure, 20% uniformity

MuJoCo Contact Data Structure:
    data.ncon: Number of active contacts
    data.contact[i]: Contact struct with fields:
        - geom[2]: Contacting geom IDs (geom[0], geom[1])
        - pos: (3,) contact position in world frame
        - frame: (9,) contact frame [normal(3), tangent1(3), tangent2(3)]
        - dist: Penetration distance (negative = penetrating)
        - efc_address: Index into constraint data
        - dim: Contact dimensionality (1=frictionless, 3=friction, 4, or 6)
        - flex[2]: Flex IDs for each side (-1 if not flex contact)
        - vert[2]: Flex vertex IDs for each side (-1 if geom or element contact)
        - elem[2]: Flex element IDs for each side (-1 if geom or vertex contact)

    data.efc_force: Constraint forces (use mj_contactForce for proper decoding)

Usage:
    # Geom-geom contacts with filters
    metric = ContactForceMetric(
        model, data,
        source_filter=ContactFilter.from_geom_prefix("exo_mask_"),
        target_filter=ContactFilter.from_body_name("head"),
    )
    result = metric.compute()

    # Flex-geom contacts
    metric = ContactForceMetric(
        model, data,
        source_filter=ContactFilter.from_flex_name("soft_tissue"),
        target_filter=ContactFilter.from_body_name("mandible"),
    )

    # Composite comfort score
    comfort = ComfortScoreMetric(model, data, max_force_threshold=8.0)
    result = comfort.compute()
    print(f"Comfort score: {result.values['score']:.1f}/100")

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import mujoco
import numpy as np
from numpy.typing import NDArray

from exoforge_evaluation.core.base_metric import (
    BaseMetric,
    MetricResult,
    RecordingArrays,
)
from exoforge_evaluation.core.flexcomp_data import (
    FlexcompData,
    FlexFilter as FlexBodyFilter,  # For flex body selection (mesh data access)
    FlexFilterType as FlexBodyFilterType,
)
from exoforge_evaluation.core.protocols import (
    ScalarFieldData,
    ScalarFieldType,
    VisualizableMetric,
)
from exoforge_evaluation.core.state_extractor import ForceType


class ContactFilterType(Enum):
    """Types of contact filtering criteria.

    Note on FLEX type:
        Matches against compiled flex bodies via ``model.flex_*`` arrays.
        The names typically retain their original <flexcomp> naming from
        MJCF source files. Use ``from_flex_name()`` or ``from_flexcomp_name()``
        factory methods for clarity.
    """

    GEOM = "geom"  # Filter by geom ID or name
    FLEX = "flex"  # Filter by flex ID or name (compiled from <flexcomp>)
    BODY = "body"  # Filter by body ID or name (matches geoms belonging to body)


class ContactAreaStrategy(Enum):
    """Strategies for estimating per-contact area."""

    CONSTANT = "constant"  # Use fixed contact_area_estimate value
    GEOM_BOUNDS = "geom_bounds"  # Estimate from geom bounding box
    MIN_CONTACT_PATCH = "min_contact_patch"  # Minimum contact patch area
    MESH_INTERSECTION = "mesh_intersection"  # Area from mesh intersection


class ContactVisualizationMode(Enum):
    """Visualization modes for contact force metrics."""

    POINTS = "points"  # Point cloud at contact locations (variable size)
    MESH = "mesh"  # Interpolated on flex mesh vertices (fixed topology)
    GEOM_BOUNDS = "geom_bounds"
    MIN_CONTACT_PATCH = "min_contact_patch"
    MESH_INTERSECTION = "mesh_intersection"


class ForceAccumulationStrategy(Enum):
    """How to accumulate forces at vertices with multiple contacts."""

    SUM = "sum"  # Sum all forces at vertex (total load)
    MAX = "max"  # Maximum force at vertex (peak stress)


@dataclass
class ContactFilter:
    """Configurable filter for selecting contacts.

    Supports filtering by geom names/prefixes, flex body names, or body names.
    Multiple filters can be combined with AND/OR logic.

    Terminology Note:
        The FLEX filter type matches against compiled flex bodies accessed via
        ``model.flex_*`` arrays. In MJCF source files, these are defined as
        ``<flexcomp>`` elements. After compilation, the name is preserved
        (e.g., "jaw_exo_mask_flexcomp"). Use either ``from_flex_name()`` or
        the alias ``from_flexcomp_name()`` depending on which terminology
        is clearer in your context.

    Attributes:
        filter_type: Type of element to filter (GEOM, FLEX, BODY).
        names: Exact names to match.
        prefixes: Name prefixes to match.
        ids: Specific IDs to match (geom/flex/body IDs depending on filter_type).
        include_children: For BODY filter, include child bodies.

    Example:
        >>> # Match flex body contacts (using original flexcomp name)
        >>> filter = ContactFilter.from_flexcomp_name("jaw_exo_mask_flexcomp")
        >>>
        >>> # Match geom contacts by prefix
        >>> filter = ContactFilter.from_geom_prefix("collision_")
        >>>
        >>> # Match all geoms belonging to a body hierarchy
        >>> filter = ContactFilter.from_body_name("head", include_children=True)
    """

    filter_type: ContactFilterType = ContactFilterType.GEOM
    names: list[str] = field(default_factory=list)
    prefixes: list[str] = field(default_factory=list)
    ids: list[int] = field(default_factory=list)
    include_children: bool = False

    def build_id_set(self, model: mujoco.MjModel) -> set[int]:
        """Build set of matching IDs from model.

        Args:
            model: MuJoCo model.

        Returns:
            Set of IDs matching the filter criteria. BODY filter also returns geom IDs.
        """
        matching_ids: set[int] = set()

        # Add explicit IDs
        matching_ids.update(self.ids)

        if self.filter_type == ContactFilterType.GEOM:
            for i in range(model.ngeom):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
                if name:
                    if name in self.names:
                        matching_ids.add(i)
                    for prefix in self.prefixes:
                        if name.startswith(prefix) or prefix.lower() in name.lower():
                            matching_ids.add(i)

        elif self.filter_type == ContactFilterType.FLEX:
            for i in range(model.nflex):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, i)
                if name:
                    if name in self.names:
                        matching_ids.add(i)
                    for prefix in self.prefixes:
                        if name.startswith(prefix) or prefix.lower() in name.lower():
                            matching_ids.add(i)

        elif self.filter_type == ContactFilterType.BODY:
            # For body filter, we need to find all geoms belonging to matching bodies
            body_ids: set[int] = set()
            for i in range(model.nbody):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                if name:
                    if name in self.names:
                        body_ids.add(i)
                    for prefix in self.prefixes:
                        if name.startswith(prefix) or prefix.lower() in name.lower():
                            body_ids.add(i)

            # Include child bodies if requested
            if self.include_children:
                all_bodies = set(body_ids)
                for i in range(model.nbody):
                    # Check if body i is a descendant of any body in body_ids
                    parent = model.body_parentid[i]
                    visited: set[int] = set()  # Prevent infinite loops
                    while parent > 0 and parent not in visited:
                        if parent in body_ids:
                            all_bodies.add(i)
                            break
                        visited.add(parent)
                        parent = model.body_parentid[parent]
                body_ids = all_bodies

            # Find geoms belonging to these bodies
            for i in range(model.ngeom):
                if model.geom_bodyid[i] in body_ids:
                    matching_ids.add(i)

        return matching_ids

    @classmethod
    def from_geom_prefix(cls, prefix: str) -> "ContactFilter":
        """Create filter matching geoms by name prefix.

        Args:
            prefix: Prefix to match against geom names.
                Also matches if prefix appears as substring (case-insensitive).

        Example:
            filter = ContactFilter.from_geom_prefix("collision_")
        """
        return cls(filter_type=ContactFilterType.GEOM, prefixes=[prefix])

    @classmethod
    def from_geom_names(cls, names: list[str]) -> "ContactFilter":
        """Create filter matching geoms by exact names.

        Args:
            names: List of exact geom names to match.

        Example:
            filter = ContactFilter.from_geom_names(["chin_collision", "cheek_collision"])
        """
        return cls(filter_type=ContactFilterType.GEOM, names=names)

    @classmethod
    def from_geom_name(cls, name: str) -> "ContactFilter":
        """Create filter matching a single geom by exact name.

        Args:
            name: Exact geom name to match.

        Example:
            filter = ContactFilter.from_geom_name("chin_collision")
        """
        return cls(filter_type=ContactFilterType.GEOM, names=[name])

    @classmethod
    def from_flex_name(cls, name: str) -> "ContactFilter":
        """Create filter matching a compiled flex body by name.

        Matches against flex names in ``model.flex_*`` arrays. These names
        typically match the original ``<flexcomp name="...">`` from MJCF.

        Args:
            name: Exact flex body name to match.

        Example:
            filter = ContactFilter.from_flex_name("jaw_exo_mask_flexcomp")
        """
        return cls(filter_type=ContactFilterType.FLEX, names=[name])

    @classmethod
    def from_flexcomp_name(cls, name: str) -> "ContactFilter":
        """Create filter matching a flex body by its original flexcomp name.

        This is an alias for ``from_flex_name()`` that makes the intent clearer
        when working with MJCF source terminology. The name should match the
        ``name`` attribute of the ``<flexcomp>`` element in your MJCF file.

        Args:
            name: Flexcomp name from MJCF source (e.g., "jaw_exo_mask_flexcomp").

        Example:
            # In MJCF: <flexcomp name="jaw_exo_mask_flexcomp" ...>
            filter = ContactFilter.from_flexcomp_name("jaw_exo_mask_flexcomp")
        """
        return cls(filter_type=ContactFilterType.FLEX, names=[name])

    @classmethod
    def from_flex_names(cls, names: list[str]) -> "ContactFilter":
        """Create filter matching multiple flex bodies by name.

        Args:
            names: List of exact flex body names to match.

        Example:
            filter = ContactFilter.from_flex_names(["soft_tissue", "skin_flex"])
        """
        return cls(filter_type=ContactFilterType.FLEX, names=names)

    @classmethod
    def from_flex_prefix(cls, prefix: str) -> "ContactFilter":
        """Create filter matching flex bodies by name prefix.

        Args:
            prefix: Prefix to match against flex body names.
                Also matches if prefix appears as substring (case-insensitive).

        Example:
            filter = ContactFilter.from_flex_prefix("soft_")  # Matches "soft_tissue", etc.
        """
        return cls(filter_type=ContactFilterType.FLEX, prefixes=[prefix])

    @classmethod
    def from_body_name(
        cls, name: str, include_children: bool = False
    ) -> "ContactFilter":
        """Create filter matching all geoms belonging to a body.

        Args:
            name: Exact body name to match.
            include_children: If True, also match geoms in child bodies.

        Example:
            # Match all collision geoms in the head hierarchy
            filter = ContactFilter.from_body_name("head", include_children=True)
        """
        return cls(
            filter_type=ContactFilterType.BODY,
            names=[name],
            include_children=include_children,
        )

    @classmethod
    def from_body_names(
        cls, names: list[str], include_children: bool = False
    ) -> "ContactFilter":
        """Create filter matching all geoms belonging to multiple bodies.

        Args:
            names: List of exact body names to match.
            include_children: If True, also match geoms in child bodies.

        Example:
            filter = ContactFilter.from_body_names(["head", "neck"], include_children=True)
        """
        return cls(
            filter_type=ContactFilterType.BODY,
            names=names,
            include_children=include_children,
        )

    @classmethod
    def from_flex_filter(cls, flex_filter: FlexBodyFilter) -> "ContactFilter":
        """Create ContactFilter from an existing FlexFilter (FlexBodyFilter).

        Converts a FlexFilter (used for mesh data access in FlexcompData) to a
        ContactFilter for use in contact force metrics. This allows reusing
        the same filter definition across deformation and contact metrics.

        Args:
            flex_filter: FlexFilter instance from flexcomp_data module.

        Returns:
            ContactFilter configured to match the same flex bodies.

        Example:
            # Reuse filter between deformation metrics and contact metrics
            from exoforge_evaluation.core import FlexFilter

            flex_filter = FlexFilter.from_name("jaw_exo_mask_flexcomp")
            flex_data = FlexcompData.from_filter(model, data, flex_filter)

            contact_filter = ContactFilter.from_flex_filter(flex_filter)
            contact_metric = ContactForceMetric(model, data, source_filter=contact_filter)
        """
        if flex_filter.filter_type == FlexBodyFilterType.ALL:
            # Match all flex bodies
            return cls(
                filter_type=ContactFilterType.FLEX,
                ids=list(range(1000)),  # Large range to match all
            )
        elif flex_filter.filter_type == FlexBodyFilterType.PREFIX:
            return cls(
                filter_type=ContactFilterType.FLEX,
                prefixes=flex_filter.prefixes.copy(),
            )
        else:  # NAME
            return cls(
                filter_type=ContactFilterType.FLEX,
                names=flex_filter.names.copy(),
                ids=flex_filter.ids.copy(),
            )


@dataclass
class ContactSource:
    """Identifies one side of a contact (geom or flex vertex/element).

    For flex contacts (deformable bodies compiled from <flexcomp>), MuJoCo can
    report either vertex-based or element-based collisions:

    - **Vertex contacts**: A specific flex vertex collides with another object.
      The ``flex_vert_idx`` gives the local vertex index within the flex body.

    - **Element contacts**: A flex element (triangle face or edge) collides
      with another object. The ``flex_elem_idx`` gives the element index.

    Only one of flex_vert_idx or flex_elem_idx will be >= 0 for a flex contact.

    Terminology Note:
        ``flex_id`` is an index into MuJoCo's compiled ``model.flex_*`` arrays.
        The flex name (accessible via ``mj_id2name``) typically matches the
        original ``<flexcomp name="...">`` from the MJCF source file.

    Attributes:
        geom_id: Geom ID (-1 if this side is a flex contact).
        flex_id: Flex ID, index into model.flex_* arrays (-1 if geom contact).
        flex_vert_idx: Flex vertex index (-1 if not a vertex contact).
        flex_elem_idx: Flex element index (-1 if not an element contact).
        body_id: Body ID the geom belongs to (-1 for flex contacts).
        name: Human-readable name (geom name or flex body name).
    """

    geom_id: int = -1
    flex_id: int = -1
    flex_vert_idx: int = -1
    flex_elem_idx: int = -1
    body_id: int = -1
    name: str = ""

    @property
    def is_flex(self) -> bool:
        """True if this is a flex contact."""
        return self.flex_id >= 0

    @property
    def is_geom(self) -> bool:
        """True if this is a geom contact."""
        return self.geom_id >= 0

    @property
    def is_flex_vertex(self) -> bool:
        """True if this is a flex vertex contact."""
        return self.flex_id >= 0 and self.flex_vert_idx >= 0

    @property
    def is_flex_element(self) -> bool:
        """True if this is a flex element contact."""
        return self.flex_id >= 0 and self.flex_elem_idx >= 0


@dataclass
class ContactInfo:
    """Single contact point information.

    Supports both geom-geom contacts and flex-geom/flex-flex contacts.

    Coordinate Frames:
        All force vectors are expressed in the **world frame**, not the contact
        frame. MuJoCo stores constraint forces in contact/constraint space, but
        we transform them to world frame using the contact.frame rotation matrix.

        The contact frame is defined by:
        - normal: Points from geom1 toward geom2
        - tangent1, tangent2: Orthogonal directions in the contact plane

        The normal force pushes the geoms apart (positive along normal direction).

    Attributes:
        source1: First contact source (geom or flex), corresponds to geom1.
        source2: Second contact source (geom or flex), corresponds to geom2.
        position: (3,) contact position in world frame.
        normal: (3,) contact normal in world frame (points from geom1 to geom2).
        normal_force: (3,) normal force vector in world frame (N).
        tangent_force: (3,) tangent/friction force vector in world frame (N).
        depth: Penetration depth in m (negative = penetrating).
    """

    source1: ContactSource
    source2: ContactSource
    position: np.ndarray
    normal: np.ndarray
    normal_force: np.ndarray
    tangent_force: np.ndarray
    depth: float

    # # Legacy properties for backward compatibility
    # @property
    # def geom1_id(self) -> int:
    #     """First geom ID (legacy, -1 for flex)."""
    #     return self.source1.geom_id

    # @property
    # def geom2_id(self) -> int:
    #     """Second geom ID (legacy, -1 for flex)."""
    #     return self.source2.geom_id

    # @property
    # def geom1_name(self) -> str:
    #     """First geom name (legacy)."""
    #     return self.source1.name if self.source1.is_geom else ""

    # @property
    # def geom2_name(self) -> str:
    #     """Second geom name (legacy)."""
    #     return self.source2.name if self.source2.is_geom else ""

    @property
    def normal_force_magnitude(self) -> float:
        """Normal force magnitude."""
        return float(np.linalg.norm(self.normal_force))

    @property
    def tangent_force_magnitude(self) -> float:
        """Tangent force magnitude."""
        return float(np.linalg.norm(self.tangent_force))

    @property
    def total_force(self) -> np.ndarray:
        """Total force vector (normal + tangent)."""
        return self.normal_force + self.tangent_force

    @property
    def total_force_magnitude(self) -> float:
        """Magnitude of total force."""
        return float(np.linalg.norm(self.total_force))

    def get_force(self, force_type: ForceType = ForceType.TOTAL) -> np.ndarray:
        """Get force component by type.

        Args:
            force_type: Which force component to return.

        Returns:
            Force vector (3,) or magnitude scalar.
        """
        if force_type == ForceType.NORMAL:
            return self.normal_force
        elif force_type == ForceType.TANGENT:
            return self.tangent_force
        elif force_type == ForceType.TOTAL:
            return self.total_force
        else:  # MAGNITUDE
            return np.array([self.total_force_magnitude])


class ContactForceMetric(BaseMetric, VisualizableMetric):
    """Measure contact forces between configurable contact sources.

    Computes normal and tangential forces at contact points between
    specified groups. Supports geom-geom, flex-geom, and flex-flex contacts.

    The metric requires two filters (source_filter and target_filter) to
    identify contacts. A contact is included if one side matches source_filter
    AND the other side matches target_filter.

    Implements VisualizableMetric for point-cloud visualization of contact forces.

    Example (geom-geom contacts):
        # Mask to skin contacts
        metric = ContactForceMetric(
            model, data,
            source_filter=ContactFilter.from_geom_prefix("jaw_exo_mask"),
            target_filter=ContactFilter(
                filter_type=ContactFilterType.GEOM,
                prefixes=["chin", "cheek"],
            ),
        )

    Example (flex-geom contacts):
        # Soft tissue (flex) to bone (geom) contacts
        metric = ContactForceMetric(
            model, data,
            source_filter=ContactFilter.from_flex_name("soft_tissue"),
            target_filter=ContactFilter.from_body_name("mandible"),
        )

    Example (body-based contacts):
        # All geoms belonging to a body and its children
        metric = ContactForceMetric(
            model, data,
            source_filter=ContactFilter.from_body_name("exoskeleton", include_children=True),
            target_filter=ContactFilter.from_body_name("user_head"),
        )
    """

    name = "contact_force"
    description = "Contact forces between specified sources"
    units = "N"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        source_filter: Optional[ContactFilter] = None,
        target_filter: Optional[ContactFilter] = None,
        flex_data: Optional[FlexcompData] = None,
        visualization_mode: ContactVisualizationMode = ContactVisualizationMode.POINTS,
        force_accumulation: ForceAccumulationStrategy = ForceAccumulationStrategy.SUM,
    ):
        """Initialize contact force metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            source_filter: Filter for source side of contacts.
            target_filter: Filter for target side of contacts.
            flex_data: FlexcompData for MESH visualization mode. Required when
                visualization_mode=MESH to map contacts to mesh vertices.
            visualization_mode: How to visualize contact forces:
                - POINTS: Point cloud at contact locations (default)
                - MESH: Interpolated on flex mesh vertices (requires flex_data)
            force_accumulation: How to accumulate forces at vertices:
                - SUM: Sum all forces at vertex (total load, default)
                - MAX: Maximum force at vertex (peak stress)
        """
        self.model = model
        self.data = data

        # Store filters (can be None to match all contacts)
        self.source_filter = source_filter
        self.target_filter = target_filter

        # Visualization settings
        self.flex_data = flex_data
        self.visualization_mode = visualization_mode
        self.force_accumulation = force_accumulation

        # Validate MESH mode requirements
        if visualization_mode == ContactVisualizationMode.MESH and flex_data is None:
            raise ValueError(
                "flex_data is required for MESH visualization mode. "
                "Pass FlexcompData instance or use POINTS mode."
            )

        # Pre-build ID sets for efficiency
        self._source_geom_ids: set[int] = set()
        self._source_flex_ids: set[int] = set()
        self._target_geom_ids: set[int] = set()
        self._target_flex_ids: set[int] = set()

        if source_filter:
            ids = source_filter.build_id_set(model)
            if source_filter.filter_type == ContactFilterType.FLEX:
                self._source_flex_ids = ids
            else:  # GEOM or BODY (body returns geom IDs)
                self._source_geom_ids = ids

        if target_filter:
            ids = target_filter.build_id_set(model)
            if target_filter.filter_type == ContactFilterType.FLEX:
                self._target_flex_ids = ids
            else:
                self._target_geom_ids = ids

    def _build_contact_source(
        self, contact: mujoco._structs.MjContactWrapper, side: int
    ) -> ContactSource:
        """Build ContactSource for one side of a contact.

        Args:
            contact: MuJoCo contact struct.
            side: 0 for first side, 1 for second side.

        Returns:
            ContactSource with relevant IDs and names.
        """
        # Use the newer geom[] array instead of deprecated geom1/geom2
        geom_id = contact.geom[side]

        # Check if this is a flex contact
        # flex[side] is -1 for geom contacts, >= 0 for flex contacts
        flex_id = contact.flex[side]

        if flex_id >= 0:
            # This is a flex contact
            flex_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_FLEX, flex_id) or ""
            )
            # Get vertex or element index from contact
            # vert[side]: vertex id, -1 for geom or flex element contact
            # elem[side]: element id, -1 for geom or flex vertex contact
            # Only one will be >= 0 depending on the contact type
            vert_idx = contact.vert[side]
            elem_idx = contact.elem[side]
            return ContactSource(
                geom_id=-1,
                flex_id=flex_id,
                flex_vert_idx=vert_idx,
                flex_elem_idx=elem_idx,
                body_id=-1,  # Flex doesn't have direct body association
                name=flex_name,
            )
        else:
            # Standard geom contact
            geom_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            )
            body_id = self.model.geom_bodyid[geom_id] if geom_id >= 0 else -1
            return ContactSource(
                geom_id=geom_id,
                flex_id=-1,
                flex_vert_idx=-1,
                body_id=body_id,
                name=geom_name,
            )

    def _matches_filter(
        self, source: ContactSource, filter_obj: Optional[ContactFilter]
    ) -> bool:
        """Check if a contact source matches a filter.

        Args:
            source: ContactSource to check.
            filter_obj: Filter to match against (None matches all).

        Returns:
            True if source matches filter.
        """
        if filter_obj is None:
            return True

        if filter_obj.filter_type == ContactFilterType.FLEX:
            return source.flex_id in self._get_filter_ids(filter_obj, is_flex=True)
        else:
            return source.geom_id in self._get_filter_ids(filter_obj, is_flex=False)

    def _get_filter_ids(self, filter_obj: ContactFilter, is_flex: bool) -> set[int]:
        """Get pre-built ID set for filter."""
        if filter_obj is self.source_filter:
            return self._source_flex_ids if is_flex else self._source_geom_ids
        else:
            return self._target_flex_ids if is_flex else self._target_geom_ids

    def get_contacts(self) -> list[ContactInfo]:
        """Extract relevant contacts from current state.

        Returns:
            List of ContactInfo for contacts matching the filters.

        Note:
            Forces are transformed from contact frame to world frame.
            MuJoCo stores constraint forces in contact/constraint space.
            The contact.frame provides the transformation to world frame.
        """
        contacts = []

        for i in range(self.data.ncon):
            contact = self.data.contact[i]

            # Build source info for both sides
            source1 = self._build_contact_source(contact, 0)
            source2 = self._build_contact_source(contact, 1)

            # Check if contact matches filters (either direction)
            matches = (
                self._matches_filter(source1, self.source_filter)
                and self._matches_filter(source2, self.target_filter)
            ) or (
                self._matches_filter(source2, self.source_filter)
                and self._matches_filter(source1, self.target_filter)
            )

            if not matches:
                continue

            # Get contact force from efc_force
            efc_start = contact.efc_address
            if efc_start < 0:
                continue

            # Use mj_contactForce to properly decode forces (handles pyramidal friction)
            # Returns [normal, tangent1, tangent2, torque1, torque2, torque3] in contact frame
            contact_force = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, contact_force)

            # Contact frame axes in world coordinates
            # frame is stored as 9 floats: [normal(3), tangent1(3), tangent2(3)]
            normal_dir = contact.frame[0:3]  # Contact normal in world frame
            tangent1_dir = contact.frame[3:6]  # First tangent in world frame
            tangent2_dir = contact.frame[6:9]  # Second tangent in world frame

            # Transform forces from contact frame to world frame
            # contact_force[0] is normal force magnitude (scalar in contact frame)
            # contact_force[1:3] are tangent force magnitudes
            normal_force_vec = contact_force[0] * normal_dir
            tangent_force_vec = (
                contact_force[1] * tangent1_dir + contact_force[2] * tangent2_dir
            )

            contacts.append(
                ContactInfo(
                    source1=source1,
                    source2=source2,
                    position=contact.pos.copy(),
                    normal=normal_dir.copy(),
                    normal_force=normal_force_vec.copy(),
                    tangent_force=tangent_force_vec.copy(),
                    depth=contact.dist,
                )
            )

        return contacts

    def compute(self, **kwargs) -> MetricResult:
        """Compute contact force metrics for current simulation state.

        Returns:
            MetricResult with contact force statistics for the current frame.
        """
        contacts = self.get_contacts()

        if not contacts:
            return MetricResult(
                name=self.name,
                value={
                    "num_contacts": 0,
                    "max_normal_force": 0.0,
                    "mean_normal_force": 0.0,
                    "std_normal_force": 0.0,
                    "total_normal_force": 0.0,
                    "max_friction_force": 0.0,
                    "mean_friction_force": 0.0,
                    "std_friction_force": 0.0,
                    "total_friction_force": 0.0,
                },
                units=self.units,
                description=self.description,
                metadata={"contacts": []},
            )

        normal_magnitudes = np.array([c.normal_force_magnitude for c in contacts])
        friction_magnitudes = np.array([c.tangent_force_magnitude for c in contacts])

        n_contacts = len(contacts)

        return MetricResult(
            name=self.name,
            value={
                "num_contacts": n_contacts,
                # Per-contact statistics
                "max_normal_force": float(np.max(normal_magnitudes)),
                "mean_normal_force": float(np.mean(normal_magnitudes)),
                "std_normal_force": float(np.std(normal_magnitudes)),
                "total_normal_force": float(np.sum(normal_magnitudes)),
                "max_friction_force": float(np.max(friction_magnitudes)),
                "mean_friction_force": float(np.mean(friction_magnitudes)),
                "std_friction_force": float(np.std(friction_magnitudes)),
                "total_friction_force": float(np.sum(friction_magnitudes)),
            },
            units=self.units,
            description=self.description,
            metadata={
                "contacts": [
                    {
                        "source1": c.source1.name,
                        "source2": c.source2.name,
                        "position": c.position.tolist(),
                        "normal_force": c.normal_force_magnitude,
                        "tangent_force": c.tangent_force_magnitude,
                        "depth": c.depth,
                    }
                    for c in contacts
                ]
            },
        )

    def _process_contact_arrays(
        self,
        full_contacts: NDArray,
        offsets: NDArray[np.integer],
    ) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.integer]]:
        """Extract normal and friction force magnitudes from recorded contacts.

        Filters contacts based on source/target filters and extracts pre-computed
        force magnitudes from the recorded contact data.

        Args:
            full_contacts: Structured array with contact data (FULL_CONTACT_DTYPE).
                          Must include 'normal_force' and 'tangent_force' fields.
            offsets: (num_frames+1,) offsets into full_contacts per frame.

        Returns:
            Tuple of (normal_magnitudes, friction_magnitudes, frame_indices) arrays.
            frame_indices maps each contact to its frame for per-frame statistics.
        """
        # Access all contacts at once - filtering happens vectorized where possible
        if len(full_contacts) == 0:
            return (
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.int64),
            )

        # Get contact data fields
        geom_ids = full_contacts["geom"]  # (n_contacts, 2)
        flex_ids = full_contacts["flex"]  # (n_contacts, 2)

        # Build frame index array - map each contact to its frame
        num_frames = len(offsets) - 1
        frame_indices = np.zeros(len(full_contacts), dtype=np.int64)
        for frame_idx in range(num_frames):
            start, end = offsets[frame_idx], offsets[frame_idx + 1]
            frame_indices[start:end] = frame_idx

        # Filter contacts by source/target
        n_contacts = len(full_contacts)
        mask = np.ones(n_contacts, dtype=bool)

        # Apply source filter
        if self.source_filter is not None:
            source_mask = np.zeros(n_contacts, dtype=bool)
            for side in [0, 1]:
                if self.source_filter.filter_type == ContactFilterType.FLEX:
                    side_mask = np.isin(flex_ids[:, side], list(self._source_flex_ids))
                else:
                    side_mask = np.isin(geom_ids[:, side], list(self._source_geom_ids))
                source_mask |= side_mask
            mask &= source_mask

        # Apply target filter
        if self.target_filter is not None:
            target_mask = np.zeros(n_contacts, dtype=bool)
            for side in [0, 1]:
                if self.target_filter.filter_type == ContactFilterType.FLEX:
                    side_mask = np.isin(flex_ids[:, side], list(self._target_flex_ids))
                else:
                    side_mask = np.isin(geom_ids[:, side], list(self._target_geom_ids))
                target_mask |= side_mask
            mask &= target_mask

        # Get filtered contacts and their frame indices
        filtered_contacts = full_contacts[mask]
        filtered_frame_indices = frame_indices[mask]

        if len(filtered_contacts) == 0:
            return (
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.int64),
            )

        # Extract pre-computed force vectors from recording
        # These were computed via mj_contactForce during recording and stored
        # in world frame coordinates
        normal_forces = filtered_contacts["normal_force"]  # (n_filtered, 3)
        tangent_forces = filtered_contacts["tangent_force"]  # (n_filtered, 3)

        # Compute magnitudes
        normal_mags = np.linalg.norm(normal_forces, axis=1)
        friction_mags = np.linalg.norm(tangent_forces, axis=1)

        return normal_mags, friction_mags, filtered_frame_indices

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute contact force statistics from recorded arrays.

        Processes pre-recorded contact data to compute aggregate statistics.
        Provides both per-contact statistics (max, mean, percentiles) and
        per-frame aggregated statistics (mean/max total force per frame).

        Args:
            model: MuJoCo model (for filter building).
            arrays: RecordingArrays with full_contacts and full_contacts_offsets.

        Returns:
            MetricResult with contact count and force statistics over the recording.
        """
        full_contacts = arrays.full_contacts
        offsets = arrays.full_contacts_offsets
        num_frames = arrays.num_frames

        empty_result = {
            "num_contacts": 0,
            "max_normal_force": 0.0,
            "mean_normal_force": 0.0,
            "std_normal_force": 0.0,
            "p95_normal_force": 0.0,
            "p99_normal_force": 0.0,
            "max_friction_force": 0.0,
            "mean_friction_force": 0.0,
            "std_friction_force": 0.0,
            "p95_friction_force": 0.0,
            "p99_friction_force": 0.0,
            # Per-frame aggregates
            "mean_contacts_per_frame": 0.0,
            "max_contacts_per_frame": 0,
            "mean_total_normal_per_frame": 0.0,
            "max_total_normal_per_frame": 0.0,
            "mean_total_friction_per_frame": 0.0,
            "max_total_friction_per_frame": 0.0,
        }

        if full_contacts is None or offsets is None or len(full_contacts) == 0:
            return MetricResult(
                name=self.name,
                value=empty_result,
                units=self.units,
                description=self.description,
                metadata={"frames": num_frames, "mode": "vectorized"},
            )

        # Build filter ID sets from model if not already cached
        if (
            self.source_filter
            and not self._source_geom_ids
            and not self._source_flex_ids
        ):
            ids = self.source_filter.build_id_set(model)
            if self.source_filter.filter_type == ContactFilterType.FLEX:
                self._source_flex_ids = ids
            else:
                self._source_geom_ids = ids

        if (
            self.target_filter
            and not self._target_geom_ids
            and not self._target_flex_ids
        ):
            ids = self.target_filter.build_id_set(model)
            if self.target_filter.filter_type == ContactFilterType.FLEX:
                self._target_flex_ids = ids
            else:
                self._target_geom_ids = ids

        # Process all contacts - now returns frame indices
        normal_mags, friction_mags, frame_indices = self._process_contact_arrays(
            full_contacts, offsets
        )

        n_contacts = len(normal_mags)
        if n_contacts == 0:
            return MetricResult(
                name=self.name,
                value=empty_result,
                units=self.units,
                description=self.description,
                metadata={"frames": num_frames, "mode": "vectorized"},
            )

        # Per-contact statistics (individual contact force magnitudes)
        max_normal = float(np.max(normal_mags))
        mean_normal = float(np.mean(normal_mags))
        std_normal = float(np.std(normal_mags))
        p95_normal = float(np.percentile(normal_mags, 95))
        p99_normal = float(np.percentile(normal_mags, 99))

        max_friction = float(np.max(friction_mags))
        mean_friction = float(np.mean(friction_mags))
        std_friction = float(np.std(friction_mags))
        p95_friction = float(np.percentile(friction_mags, 95))
        p99_friction = float(np.percentile(friction_mags, 99))

        # Per-frame statistics (aggregate forces per frame)
        # Use bincount for efficient per-frame aggregation
        unique_frames = np.unique(frame_indices)
        n_unique_frames = len(unique_frames)

        # Count contacts per frame
        contacts_per_frame = np.bincount(frame_indices, minlength=num_frames)
        frames_with_contacts = contacts_per_frame[contacts_per_frame > 0]

        # Sum forces per frame
        total_normal_per_frame = np.bincount(
            frame_indices, weights=normal_mags, minlength=num_frames
        )
        total_friction_per_frame = np.bincount(
            frame_indices, weights=friction_mags, minlength=num_frames
        )

        # Statistics on per-frame totals (only for frames with contacts)
        if len(frames_with_contacts) > 0:
            mean_contacts_per_frame = float(np.mean(frames_with_contacts))
            max_contacts_per_frame = int(np.max(contacts_per_frame))

            # Per-frame force totals (for frames with contacts)
            active_normal = total_normal_per_frame[contacts_per_frame > 0]
            active_friction = total_friction_per_frame[contacts_per_frame > 0]

            mean_total_normal_per_frame = float(np.mean(active_normal))
            max_total_normal_per_frame = float(np.max(active_normal))
            mean_total_friction_per_frame = float(np.mean(active_friction))
            max_total_friction_per_frame = float(np.max(active_friction))
        else:
            mean_contacts_per_frame = 0.0
            max_contacts_per_frame = 0
            mean_total_normal_per_frame = 0.0
            max_total_normal_per_frame = 0.0
            mean_total_friction_per_frame = 0.0
            max_total_friction_per_frame = 0.0

        return MetricResult(
            name=self.name,
            value={
                "num_contacts": n_contacts,
                # Per-contact statistics (individual contact forces)
                "max_normal_force": max_normal,
                "mean_normal_force": mean_normal,
                "std_normal_force": std_normal,
                "p95_normal_force": p95_normal,
                "p99_normal_force": p99_normal,
                "max_friction_force": max_friction,
                "mean_friction_force": mean_friction,
                "std_friction_force": std_friction,
                "p95_friction_force": p95_friction,
                "p99_friction_force": p99_friction,
                # Per-frame aggregates (more meaningful for analysis)
                "mean_contacts_per_frame": mean_contacts_per_frame,
                "max_contacts_per_frame": max_contacts_per_frame,
                "mean_total_normal_per_frame": mean_total_normal_per_frame,
                "max_total_normal_per_frame": max_total_normal_per_frame,
                "mean_total_friction_per_frame": mean_total_friction_per_frame,
                "max_total_friction_per_frame": max_total_friction_per_frame,
            },
            units=self.units,
            description=self.description,
            metadata={
                "frames": num_frames,
                "frames_with_contacts": n_unique_frames,
                "mode": "vectorized",
            },
        )

    def get_scalar_field(
        self, force_type: ForceType = ForceType.NORMAL
    ) -> ScalarFieldData:
        """Get contact force field for visualization.

        Supports two visualization modes:
        - POINTS: Contact points as point cloud with force magnitudes
        - MESH: Forces mapped to flex mesh vertices (interpolated continuous)

        For MESH mode, contacts are mapped to vertices as follows:
        - Vertex contacts (contact.vert >= 0): Force assigned directly to vertex
        - Element contacts (contact.elem >= 0): Force distributed equally to
          the 3 vertices of the contacting face

        Args:
            force_type: Which force component to visualize (NORMAL, TANGENT, TOTAL).

        Returns:
            ScalarFieldData with positions and force magnitudes.
        """
        contacts = self.get_contacts()

        # Choose visualization mode
        if self.visualization_mode == ContactVisualizationMode.MESH:
            return self._get_mesh_scalar_field(contacts, force_type)
        else:
            return self._get_points_scalar_field(contacts, force_type)

    def _get_points_scalar_field(
        self, contacts: list[ContactInfo], force_type: ForceType
    ) -> ScalarFieldData:
        """Get point cloud visualization of contacts."""
        if not contacts:
            return ScalarFieldData(
                positions=np.zeros((0, 3)),
                scalars=np.zeros(0),
                field_type=ScalarFieldType.POINTS,
                field_name="contact_force",
                units="N",
                metadata={"n_contacts": 0},
            )

        positions = np.array([c.position for c in contacts])

        if force_type == ForceType.NORMAL:
            scalars = np.array([c.normal_force_magnitude for c in contacts])
            field_name = "normal_force"
        elif force_type == ForceType.TANGENT:
            scalars = np.array([c.tangent_force_magnitude for c in contacts])
            field_name = "tangent_force"
        elif force_type == ForceType.TOTAL:
            scalars = np.array([c.total_force_magnitude for c in contacts])
            field_name = "total_force"
        elif force_type == ForceType.MAGNITUDE:
            scalars = np.array([c.total_force_magnitude for c in contacts])
            field_name = "force_magnitude"
        else:
            raise ValueError(f"Unknown force type: {force_type}")

        return ScalarFieldData(
            positions=positions,
            scalars=scalars,
            field_type=ScalarFieldType.POINTS,
            field_name=field_name,
            units="N",
            metadata={
                "n_contacts": len(contacts),
                "force_type": force_type.value
                if hasattr(force_type, "value")
                else str(force_type),
            },
        )

    def _get_mesh_scalar_field(
        self, contacts: list[ContactInfo], force_type: ForceType
    ) -> ScalarFieldData:
        """Get mesh-based visualization with per-vertex forces.

        Maps contact forces to flex mesh vertices:
        - Vertex contacts: Direct assignment to vertex
        - Element contacts: Equal distribution to 3 face vertices
        """
        if self.flex_data is None:
            raise ValueError("flex_data required for MESH visualization")

        # Get mesh geometry from flexcomp
        vertices = self.flex_data.get_vertices()
        faces = self.flex_data.get_faces()
        n_verts = len(vertices)

        # Initialize per-vertex force accumulator
        vertex_forces = np.zeros(n_verts, dtype=np.float64)

        # Get the flex ID we're tracking
        flex_id = self.flex_data.flex_id

        for contact in contacts:
            # Determine force magnitude based on type
            # Note: For visualization, we always need scalar values.
            # TOTAL and MAGNITUDE both use total_force_magnitude.
            if force_type == ForceType.NORMAL:
                force_mag = contact.normal_force_magnitude
            elif force_type == ForceType.TANGENT:
                force_mag = contact.tangent_force_magnitude
            elif force_type in (ForceType.TOTAL, ForceType.MAGNITUDE):
                force_mag = contact.total_force_magnitude
            else:
                raise ValueError(f"Unknown force type: {force_type}")

            # Check if this is a self-contact (both sides from same flex body)
            # For self-contacts, halve the force to avoid double-counting
            is_self_contact = (
                contact.source1.flex_id == flex_id
                and contact.source2.flex_id == flex_id
            )
            effective_force = force_mag * 0.5 if is_self_contact else force_mag

            # Check both sides of contact for flex involvement
            for source in [contact.source1, contact.source2]:
                if source.flex_id != flex_id:
                    continue

                # Vertex contact: direct assignment
                if source.flex_vert_idx >= 0:
                    vert_idx = source.flex_vert_idx
                    if 0 <= vert_idx < n_verts:
                        if self.force_accumulation == ForceAccumulationStrategy.MAX:
                            vertex_forces[vert_idx] = max(
                                vertex_forces[vert_idx], effective_force
                            )
                        else:  # SUM
                            vertex_forces[vert_idx] += effective_force

                # Element contact: distribute to face vertices
                elif source.flex_elem_idx >= 0:
                    elem_idx = source.flex_elem_idx
                    if 0 <= elem_idx < len(faces):
                        face_verts = faces[elem_idx]  # (3,) vertex indices
                        # Equal distribution: 1/3 force to each vertex
                        force_per_vert = effective_force / 3.0
                        for v_idx in face_verts:
                            if 0 <= v_idx < n_verts:
                                if (
                                    self.force_accumulation
                                    == ForceAccumulationStrategy.MAX
                                ):
                                    vertex_forces[v_idx] = max(
                                        vertex_forces[v_idx], force_per_vert
                                    )
                                else:  # SUM
                                    vertex_forces[v_idx] += force_per_vert

        # Determine field name
        if force_type == ForceType.NORMAL:
            field_name = "normal_force"
        elif force_type == ForceType.TANGENT:
            field_name = "tangent_force"
        else:
            field_name = "total_force"

        return ScalarFieldData(
            positions=vertices,
            scalars=vertex_forces,
            faces=faces,
            field_type=ScalarFieldType.MESH,
            field_name=field_name,
            units="N",
            metadata={
                "n_contacts": len(contacts),
                "n_vertices": n_verts,
                "visualization_mode": "mesh",
                "force_accumulation": self.force_accumulation.value,
                "force_type": force_type.value
                if hasattr(force_type, "value")
                else str(force_type),
            },
        )


@dataclass
class RegionSpec:
    """Region definition supporting filters and optional bounding boxes.

    Attributes:
        name: Region name.
        filter: ContactFilter applied to either side; if None, matches all contacts.
        bbox: Optional dict with x_range, y_range, z_range tuples; interpreted in the
              attachment frame if attach_to is provided, otherwise world frame.
        attach_to: Optional dict describing the frame to attach the bbox to:
              {"type": "body"|"geom"|"flex", "name": str} or {"type": ..., "id": int}
              When provided, the bbox is evaluated in that local frame.
    """

    name: str
    filter: Optional[ContactFilter] = None
    bbox: Optional[dict] = None
    attach_to: Optional[dict] = None

    @staticmethod
    def from_dict(model: mujoco.MjModel, region_name: str, cfg: dict) -> RegionSpec:
        filt_cfg = cfg.get("filter")
        filt: Optional[ContactFilter] = None
        if isinstance(filt_cfg, ContactFilter):
            filt = filt_cfg
        elif isinstance(filt_cfg, dict):
            # Minimal adapter for dict-based filter configuration
            ftype = ContactFilterType(
                filt_cfg.get("filter_type", ContactFilterType.GEOM)
            )
            filt = ContactFilter(
                filter_type=ftype,
                names=filt_cfg.get("names", []),
                prefixes=filt_cfg.get("prefixes", []),
                ids=filt_cfg.get("ids", []),
                include_children=filt_cfg.get("include_children", False),
            )

        return RegionSpec(
            name=region_name,
            filter=filt,
            bbox=cfg.get("bbox")
            or {
                k: cfg.get(k)
                for k in ("x_range", "y_range", "z_range")
                if cfg.get(k) is not None
            },
            attach_to=cfg.get("attach_to"),
        )


class PressureDistributionMetric(BaseMetric, VisualizableMetric):
    """Analyze spatial distribution of contact pressure.

    Estimates pressure distribution across the element-element interface by
    aggregating contact forces over configurable regions.

    Regions can be defined via:
        - Filters (geom/flex/body) matching either contact side
        - Optional bounding boxes (x/y/z ranges) in world or attached frames
        - Optional attachment to a body/geom/flex frame so boxes move with the model

    Contact pressure uses a selectable force component (normal/total/tangent)
    and a selectable contact-area strategy (constant, geom bounds, min patch,
    or a more precise mesh-based option).

    Visualization Modes:
        - POINTS: Contact points as point cloud with pressure values (default)
        - CELLS: Pressure per element using actual triangle areas (physically accurate)
        - MESH: Pressure interpolated to vertices (smooth visualization)

    For CELLS mode, pressure = force / element_area where element_area is the
    actual triangle area computed from flex mesh geometry. This provides
    physically meaningful pressure values in Pa.

    Difference from ContactForceMetric visualization:
        - ContactForceMetric shows force magnitudes (N) mapped to vertices
        - PressureDistributionMetric shows pressure (Pa = N/m²) using actual areas
        - CELLS mode is unique to PressureDistributionMetric - per-element values

    Example (point cloud):
        metric = PressureDistributionMetric(model, data)
        result = metric.compute()
        print(f"Chin pressure: {result.value['region_pressures']['chin']} Pa")

    Example (per-element pressure on flex mesh):
        flex_data = FlexcompData.from_name(model, data, "jaw_exo_mask_flexcomp")
        metric = PressureDistributionMetric(
            model, data,
            flex_data=flex_data,
            visualization_mode=ScalarFieldType.CELLS,  # or .MESH
            force_mode=ForceType.NORMAL,
        )
        field = metric.get_scalar_field()  # Per-element pressures in Pa
    """

    name = "pressure_distribution"
    description = "Spatial distribution of contact pressure"
    units = "Pa"

    # Region definitions with approximate bounding boxes (x, y, z min/max)
    # These should be adjusted based on actual model geometry
    DEFAULT_REGIONS = {
        "chin": {"bbox": {"y_range": (-0.05, 0.0), "x_range": (-0.03, 0.03)}},
        "left_cheek": {"bbox": {"y_range": (0.0, 0.05), "x_range": (-0.08, -0.02)}},
        "right_cheek": {"bbox": {"y_range": (0.0, 0.05), "x_range": (0.02, 0.08)}},
        "neck": {"bbox": {"y_range": (-0.10, -0.05), "x_range": (-0.05, 0.05)}},
    }

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        contact_force_metric: Optional[ContactForceMetric] = None,
        regions: Optional[Sequence[RegionSpec] | dict] = None,
        contact_area_estimate: float = 1e-4,  # [m²], 1 cm² per contact
        force_mode: ForceType = ForceType.NORMAL,
        area_strategy: ContactAreaStrategy = ContactAreaStrategy.CONSTANT,
        flex_data: Optional[FlexcompData] = None,
        visualization_mode: ScalarFieldType = ScalarFieldType.POINTS,
        force_accumulation: ForceAccumulationStrategy = ForceAccumulationStrategy.SUM,
        force_percentile_cap: Optional[float] = None,
    ):
        """Initialize pressure distribution metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            contact_force_metric: Reuse existing ContactForceMetric.
            regions: RegionSpec list or dict (default regions if None).
            contact_area_estimate: Estimated contact area per contact point (m^2).
            force_mode: Which force component to aggregate.
            area_strategy: Strategy for estimating contact area.
            flex_data: FlexcompData for MESH/CELLS visualization modes. Required when
                visualization_mode is not POINTS to map contacts to mesh elements.
            visualization_mode: How to visualize contact pressure (ScalarFieldType):
                - POINTS: Point cloud at contact locations (default)
                - MESH: Pressure interpolated to vertices (smooth visualization)
                - CELLS: Pressure per element using actual element areas (physically accurate)
            force_accumulation: How to accumulate forces at vertices/elements:
                - SUM: Sum all forces (total load, default)
                - MAX: Maximum force (peak stress)
            force_percentile_cap: Optional percentile (0-100) to cap force values.
                Forces above this percentile are clamped to the threshold value.
                Useful for reducing impact of outliers on pressure calculations.
                Example: 99.0 caps forces at the 99th percentile value.
        """
        self.model = model
        self.data = data
        self.contact_metric = contact_force_metric or ContactForceMetric(model, data)
        self.contact_area = contact_area_estimate
        self.force_mode = force_mode
        self.area_strategy = area_strategy
        self.region_specs = self._resolve_region_specs(regions)
        self._region_filter_cache: dict[int, set[int]] = {}
        self._flex_data_cache: dict[
            int, FlexcompData
        ] = {}  # Cache FlexcompData objects

        # Visualization settings
        self.flex_data = flex_data
        self.visualization_mode = visualization_mode
        self.force_accumulation = force_accumulation
        self.force_percentile_cap = force_percentile_cap

        # Validate MESH/CELLS mode requirements
        if visualization_mode != ScalarFieldType.POINTS and flex_data is None:
            raise ValueError(
                f"flex_data is required for {visualization_mode.value} visualization mode. "
                "Pass FlexcompData instance or use POINTS mode."
            )

        # Pre-compute element areas for CELLS mode (vectorized)
        self._element_areas: Optional[np.ndarray] = None
        if flex_data is not None:
            self._precompute_element_areas()

    def _precompute_element_areas(self) -> None:
        """Pre-compute triangle areas for all elements (vectorized).

        Computes areas once at initialization for efficient pressure calculation.
        Areas are stored in self._element_areas as (n_elements,) array.
        """
        if self.flex_data is None:
            return

        vertices = self.flex_data.get_vertices()  # (n_verts, 3)
        faces = self.flex_data.get_faces()  # (n_elements, 3)

        if len(faces) == 0:
            self._element_areas = np.array([], dtype=np.float64)
            return

        # Vectorized triangle area computation
        # Get vertex positions for all triangles: (n_elements, 3, 3)
        v0 = vertices[faces[:, 0]]  # (n_elements, 3)
        v1 = vertices[faces[:, 1]]  # (n_elements, 3)
        v2 = vertices[faces[:, 2]]  # (n_elements, 3)

        # Edge vectors
        e1 = v1 - v0  # (n_elements, 3)
        e2 = v2 - v0  # (n_elements, 3)

        # Cross product and area: 0.5 * |e1 x e2|
        cross = np.cross(e1, e2)  # (n_elements, 3)
        areas = 0.5 * np.linalg.norm(cross, axis=1)  # (n_elements,)

        # Ensure no zero areas (prevent division by zero)
        self._element_areas = np.asarray(np.maximum(areas, 1e-12), dtype=np.float64)

    def _average_element_to_vertex(self, element_values: np.ndarray) -> np.ndarray:
        """Average element values to vertices (for MESH mode visualization).

        Each vertex receives the average of all elements that share it.
        Vectorized implementation using sparse accumulation.

        Args:
            element_values: (n_elements,) scalar values per element.

        Returns:
            (n_vertices,) averaged values per vertex.
        """
        if self.flex_data is None:
            raise ValueError("flex_data required for vertex averaging")

        vertices = self.flex_data.get_vertices()
        faces = self.flex_data.get_faces()
        n_verts = len(vertices)
        n_elems = len(faces)

        if n_elems == 0:
            return np.zeros(n_verts, dtype=np.float64)

        # Accumulate element values at vertices
        vertex_sum = np.zeros(n_verts, dtype=np.float64)
        vertex_count = np.zeros(n_verts, dtype=np.int32)

        # Each element contributes to its 3 vertices
        for i in range(3):
            np.add.at(vertex_sum, faces[:, i], element_values)
            np.add.at(vertex_count, faces[:, i], 1)

        # Average (avoid division by zero)
        vertex_count = np.maximum(vertex_count, 1)
        return vertex_sum / vertex_count

    def _resolve_region_specs(
        self, regions: Optional[Sequence[RegionSpec] | dict]
    ) -> list[RegionSpec]:
        if regions is None:
            regions = self.DEFAULT_REGIONS

        if isinstance(regions, dict):
            specs: list[RegionSpec] = []
            for name, cfg in regions.items():
                cfg = cfg or {}
                specs.append(RegionSpec.from_dict(self.model, name, cfg))
            return specs

        return list(regions)

    def _get_force_scalar(self, contact: ContactInfo) -> float:
        if self.force_mode == ForceType.NORMAL:
            return contact.normal_force_magnitude
        if self.force_mode == ForceType.TANGENT:
            return contact.tangent_force_magnitude
        if self.force_mode == ForceType.TOTAL:
            return contact.total_force_magnitude
        return contact.total_force_magnitude

    def _point_in_bbox(self, pos: np.ndarray, bbox: dict) -> bool:
        x, y, z = pos
        x_ok = bbox.get("x_range", (-np.inf, np.inf))
        y_ok = bbox.get("y_range", (-np.inf, np.inf))
        z_ok = bbox.get("z_range", (-np.inf, np.inf))
        return (
            x_ok[0] <= x <= x_ok[1]
            and y_ok[0] <= y <= y_ok[1]
            and z_ok[0] <= z <= z_ok[1]
        )

    def _quat_to_mat(self, quat: np.ndarray) -> np.ndarray:
        mat = np.zeros((3, 3))
        mujoco.mju_quat2Mat(mat.ravel(), quat)
        return mat

    def _geom_world_pose(self, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
        world_pos = np.array(self.data.geom_xpos[geom_id], copy=True)
        world_mat = np.array(self.data.geom_xmat[geom_id]).reshape(3, 3).copy()
        return world_pos, world_mat

    def _flex_center(self, flex_id: int) -> Optional[np.ndarray]:
        """Get the centroid of a flex body's vertices.

        Uses cached FlexcompData for efficient vertex access.

        Args:
            flex_id: Flex body ID.

        Returns:
            (3,) centroid position, or None if flex_id is invalid.
        """
        flex_data = self._get_flex_data(flex_id)
        if flex_data is not None:
            try:
                vertices = flex_data.get_vertices()
                if vertices.size > 0:
                    return np.mean(vertices, axis=0)
            except Exception:
                pass

        # Fallback to direct model access
        if not hasattr(self.model, "flex_vertadr") or not hasattr(
            self.model, "flex_vertnum"
        ):
            return None

        if not hasattr(self.data, "flexvert_xpos"):
            return None

        start = int(self.model.flex_vertadr[flex_id])
        count = int(self.model.flex_vertnum[flex_id])
        if count <= 0:
            return None

        verts = self.data.flexvert_xpos[start : start + count]
        if verts.size == 0:
            return None

        return np.mean(verts, axis=0)

    def _attachment_frame(
        self, attach_cfg: dict
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if not attach_cfg:
            return None

        atype = attach_cfg.get("type")
        name = attach_cfg.get("name")
        obj_id = attach_cfg.get("id", -1)

        if atype == "body":
            if obj_id < 0 and name:
                obj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if obj_id < 0:
                return None
            pos = self.data.xpos[obj_id]
            mat = self.data.xmat[obj_id].reshape(3, 3)
            return pos, mat

        if atype == "geom":
            if obj_id < 0 and name:
                obj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if obj_id < 0:
                return None
            return self._geom_world_pose(obj_id)

        if atype == "flex":
            if obj_id < 0 and name:
                obj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_FLEX, name)
            if obj_id < 0:
                return None
            center = self._flex_center(obj_id)
            if center is None:
                return None
            return center, np.eye(3)

        return None

    def _transform_to_attachment(
        self, pos_world: np.ndarray, attach_cfg: dict
    ) -> np.ndarray:
        frame = self._attachment_frame(attach_cfg)
        if frame is None:
            return pos_world
        origin, mat = frame
        return mat.T @ (pos_world - origin)

    def _matches_region(self, contact: ContactInfo, region: RegionSpec) -> bool:
        # Filter check (either side)
        if region.filter:
            target_ids = self._get_region_filter_ids(region.filter)
            if region.filter.filter_type == ContactFilterType.FLEX:
                match = any(
                    src.flex_id in target_ids
                    for src in (contact.source1, contact.source2)
                )
            else:
                match = any(
                    src.geom_id in target_ids
                    for src in (contact.source1, contact.source2)
                )
            if not match:
                return False

        if region.bbox:
            pos_local = self._transform_to_attachment(
                contact.position, region.attach_to
            )
            return self._point_in_bbox(pos_local, region.bbox)

        return True

    def _get_region_filter_ids(self, filt: ContactFilter) -> set[int]:
        key = id(filt)
        if key not in self._region_filter_cache:
            self._region_filter_cache[key] = filt.build_id_set(self.model)
        return self._region_filter_cache[key]

    def _estimate_geom_area(self, geom_id: int) -> float:
        gtype = int(self.model.geom_type[geom_id])
        size = self.model.geom_size[geom_id]
        rbound = (
            float(self.model.geom_rbound[geom_id])
            if hasattr(self.model, "geom_rbound")
            else 0.0
        )

        if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            r = size[0]
            return float(np.pi * r * r)
        if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
            r = size[0]
            return float(np.pi * r * r)
        if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r = size[0]
            return float(np.pi * r * r)
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            a, b, c = size[0], size[1], size[2]
            face_areas = [4 * a * b, 4 * a * c, 4 * b * c]
            return float(min(face_areas))
        if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
            a, b = size[0], size[1]
            return float(4 * a * b)
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            if rbound > 0:
                return float(np.pi * rbound * rbound)
            return float(self.contact_area)

        return float(self.contact_area)

    def _get_flex_data(self, flex_id: int) -> Optional[FlexcompData]:
        """Get or create cached FlexcompData for a flex body.

        Args:
            flex_id: Flex body ID.

        Returns:
            FlexcompData instance, or None if invalid flex_id.
        """
        if flex_id < 0 or flex_id >= self.model.nflex:
            return None

        if flex_id not in self._flex_data_cache:
            try:
                self._flex_data_cache[flex_id] = FlexcompData.from_flex_id(
                    self.model, self.data, flex_id
                )
            except ValueError:
                return None

        return self._flex_data_cache[flex_id]

    def _estimate_flex_area(self, side_flex: ContactSource) -> float:
        """Estimate contact area for a flex contact.

        Uses FlexcompData to access element connectivity and vertex positions
        for accurate triangle area calculation.

        Args:
            side_flex: ContactSource representing a flex contact.

        Returns:
            Estimated contact area in m².
        """
        flex_id = side_flex.flex_id
        elem_idx = side_flex.flex_elem_idx

        # Try to use FlexcompData for element-based contacts
        if elem_idx >= 0 and flex_id >= 0:
            flex_data = self._get_flex_data(flex_id)
            if flex_data is not None:
                try:
                    # Get element connectivity (local indices)
                    faces = flex_data.get_faces()  # (n_elements, 3) for 2D
                    vertices = flex_data.get_vertices()  # (n_vertices, 3)

                    # elem_idx is the local element index within this flex body
                    # Check bounds
                    local_elem_idx = elem_idx - self.model.flex_elemadr[flex_id]
                    if 0 <= local_elem_idx < len(faces):
                        face = faces[local_elem_idx]
                        p0, p1, p2 = (
                            vertices[face[0]],
                            vertices[face[1]],
                            vertices[face[2]],
                        )
                        area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
                        if area > 0:
                            return float(area)
                except Exception:
                    pass

        # Fallback: try direct model access (legacy approach)
        if (
            elem_idx >= 0
            and hasattr(self.model, "flex_elem")
            and hasattr(self.data, "flexvert_xpos")
        ):
            try:
                # elem_idx is global index into model.flex_elem
                dim = self.model.flex_dim[flex_id] if flex_id >= 0 else 2
                verts_per_elem = dim + 1

                # Get element start for this flex body
                elem_start = self.model.flex_elemadr[flex_id] if flex_id >= 0 else 0
                local_elem_idx = elem_idx - elem_start

                if local_elem_idx >= 0:
                    elem_data_start = (
                        elem_start * verts_per_elem + local_elem_idx * verts_per_elem
                    )
                    elem = self.model.flex_elem[
                        elem_data_start : elem_data_start + verts_per_elem
                    ]

                    if len(elem) >= 3:
                        vert_start = (
                            self.model.flex_vertadr[flex_id] if flex_id >= 0 else 0
                        )
                        v0, v1, v2 = (
                            int(elem[0]) + vert_start,
                            int(elem[1]) + vert_start,
                            int(elem[2]) + vert_start,
                        )
                        vpos = self.data.flexvert_xpos
                        p0, p1, p2 = vpos[v0], vpos[v1], vpos[v2]
                        area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
                        if area > 0:
                            return float(area)
            except Exception:
                pass

        return float(self.contact_area)

    def _estimate_contact_area(self, contact: ContactInfo) -> float:
        if self.area_strategy == ContactAreaStrategy.CONSTANT:
            return float(self.contact_area)

        side_areas: list[float] = []
        for src in (contact.source1, contact.source2):
            if src.is_geom:
                side_areas.append(self._estimate_geom_area(src.geom_id))
            elif src.is_flex:
                side_areas.append(self._estimate_flex_area(src))

        if self.area_strategy == ContactAreaStrategy.GEOM_BOUNDS:
            return (
                float(np.mean(side_areas)) if side_areas else float(self.contact_area)
            )

        if self.area_strategy == ContactAreaStrategy.MIN_CONTACT_PATCH:
            if side_areas:
                return float(min(side_areas))
            return float(self.contact_area)

        if self.area_strategy == ContactAreaStrategy.MESH_INTERSECTION:
            if side_areas:
                areas = np.array(side_areas, dtype=float)
                # Use harmonic mean as a conservative intersection proxy
                if np.all(areas > 0):
                    return float(len(areas) / np.sum(1.0 / areas))
                return float(min(areas))
            return float(self.contact_area)

        return float(self.contact_area)

    def _classify_contact_region(self, contact: ContactInfo) -> str:
        """Classify contact into a region based on filters and optional bboxes."""
        for spec in self.region_specs:
            if self._matches_region(contact, spec):
                return spec.name
        return "other"

    def compute(self, **kwargs) -> MetricResult:
        """Compute pressure distribution metrics.

        Returns:
            MetricResult with regional pressure statistics.
        """
        contacts = self.contact_metric.get_contacts()

        # Initialize regional accumulators
        region_names = [spec.name for spec in self.region_specs]
        region_forces = {name: 0.0 for name in region_names}
        region_counts = {name: 0 for name in region_names}
        region_areas = {name: 0.0 for name in region_names}
        region_forces["other"] = 0.0
        region_counts["other"] = 0
        region_areas["other"] = 0.0

        for contact in contacts:
            region = self._classify_contact_region(contact)
            force_val = self._get_force_scalar(contact)
            area_val = self._estimate_contact_area(contact)
            region_forces[region] += force_val
            region_counts[region] += 1
            region_areas[region] += area_val

        # Convert forces to pressures
        region_pressures = {}
        for region, force in region_forces.items():
            total_area = region_areas.get(region, 0.0)
            if total_area > 0:
                region_pressures[region] = force / total_area
            else:
                region_pressures[region] = 0.0

        # Compute uniformity index (lower = more uniform)
        pressures = [p for p in region_pressures.values() if p > 0]
        if len(pressures) > 1:
            uniformity_index = np.std(pressures) / np.mean(pressures)
        else:
            uniformity_index = 0.0

        # Compute total area and aggregate pressure (total_force / total_area)
        total_area_val = float(sum(region_areas.values()))  # m²
        total_force_val = float(sum(region_forces.values()))
        aggregate_pressure = (
            total_force_val / total_area_val if total_area_val > 0 else 0.0
        )  # Pa

        return MetricResult(
            name=self.name,
            value={
                "region_pressures": region_pressures,
                "region_forces": region_forces,
                "region_contact_counts": region_counts,
                "max_element_pressure": float(max(region_pressures.values())),
                "uniformity_index": float(uniformity_index),
                # Aggregate mesh statistics
                "total_area": total_area_val,  # m² - sum of all contact areas
                "aggregate_pressure": aggregate_pressure,  # Pa - total_force / total_area
            },
            units=self.units,
            description=self.description,
            metadata={
                "contact_area_estimate": self.contact_area,
                "area_strategy": self.area_strategy.value,
                "force_mode": self.force_mode.value
                if hasattr(self.force_mode, "value")
                else str(self.force_mode),
                "total_contacts": len(contacts),
            },
        )

    def get_scalar_field(self) -> ScalarFieldData:
        """Get pressure field for visualization.

        Supports three visualization modes:
        - POINTS: Contact points as point cloud with pressure values (default)
        - CELLS: Pressure per element using actual element areas (physically accurate)
        - MESH: Pressure interpolated to vertices (smooth visualization)

        For CELLS mode, pressure = force / element_area where element_area is
        the actual triangle area of the flex element.

        Returns:
            ScalarFieldData with pressure values in Pa.
        """
        contacts = self.contact_metric.get_contacts()

        # Dispatch based on visualization mode
        if self.visualization_mode == ScalarFieldType.CELLS:
            return self._get_cells_scalar_field(contacts)
        elif self.visualization_mode == ScalarFieldType.MESH:
            return self._get_mesh_scalar_field(contacts)
        else:
            # Default to POINTS
            return self._get_points_scalar_field(contacts)

    def _get_points_scalar_field(self, contacts: list[ContactInfo]) -> ScalarFieldData:
        """Get point cloud visualization of contact pressures."""
        if not contacts:
            return ScalarFieldData(
                positions=np.zeros((0, 3)),
                scalars=np.zeros(0),
                field_type=ScalarFieldType.POINTS,
                field_name="pressure",
                units="Pa",
                metadata={"n_contacts": 0},
            )

        positions = []
        pressures = []

        for contact in contacts:
            force_val = self._get_force_scalar(contact)
            area_val = self._estimate_contact_area(contact)
            pressure = force_val / area_val if area_val > 0 else 0.0

            positions.append(contact.position)
            pressures.append(pressure)

        return ScalarFieldData(
            positions=np.array(positions),
            scalars=np.array(pressures),
            field_type=ScalarFieldType.POINTS,
            field_name="pressure",
            units="Pa",
            metadata={
                "n_contacts": len(contacts),
                "area_strategy": self.area_strategy.value,
                "force_mode": self.force_mode.value
                if hasattr(self.force_mode, "value")
                else str(self.force_mode),
            },
        )

    def _get_cells_scalar_field(self, contacts: list[ContactInfo]) -> ScalarFieldData:
        """Get per-element (CELLS) visualization with actual element areas.

        Maps contact forces to flex mesh elements and computes pressure using
        the actual triangle area for each element. This provides physically
        accurate pressure values.

        Pressure = Force / Element_Area

        For multiple contacts on the same element, forces are accumulated
        according to force_accumulation strategy (SUM or MAX).
        """
        if self.flex_data is None:
            raise ValueError("flex_data required for CELLS visualization mode")

        vertices = self.flex_data.get_vertices()
        faces = self.flex_data.get_faces()
        n_elements = len(faces)
        flex_id = self.flex_data.flex_id

        # Initialize per-element force accumulator
        element_forces = np.zeros(n_elements, dtype=np.float64)

        # Global element address offset for this flex body
        elem_adr = int(self.model.flex_elemadr[flex_id]) if flex_id >= 0 else 0

        for contact in contacts:
            force_val = self._get_force_scalar(contact)

            # Check if this is a self-contact (both sides from same flex body)
            # For self-contacts, halve the force to avoid double-counting
            is_self_contact = (
                contact.source1.flex_id == flex_id
                and contact.source2.flex_id == flex_id
            )
            effective_force = force_val * 0.5 if is_self_contact else force_val

            # Check both sides of contact for flex involvement
            for source in [contact.source1, contact.source2]:
                if source.flex_id != flex_id:
                    continue

                # Element contact: assign force to element
                if source.flex_elem_idx >= 0:
                    # Convert global element index to local
                    local_elem_idx = source.flex_elem_idx - elem_adr
                    if 0 <= local_elem_idx < n_elements:
                        if self.force_accumulation == ForceAccumulationStrategy.MAX:
                            element_forces[local_elem_idx] = max(
                                element_forces[local_elem_idx], effective_force
                            )
                        else:  # SUM
                            element_forces[local_elem_idx] += effective_force

                # Vertex contact: distribute to adjacent elements
                elif source.flex_vert_idx >= 0:
                    vert_idx = source.flex_vert_idx
                    # Find all elements containing this vertex
                    # This is vectorized: check all faces at once
                    elem_mask = np.any(faces == vert_idx, axis=1)
                    n_adjacent = np.sum(elem_mask)
                    if n_adjacent > 0:
                        # Distribute force equally to adjacent elements
                        force_per_elem = effective_force / n_adjacent
                        if self.force_accumulation == ForceAccumulationStrategy.MAX:
                            element_forces[elem_mask] = np.maximum(
                                element_forces[elem_mask], force_per_elem
                            )
                        else:  # SUM
                            element_forces[elem_mask] += force_per_elem

        # Compute pressure using actual element areas
        # Pressure = Force / Area
        if self._element_areas is not None and len(self._element_areas) == n_elements:
            element_pressures = element_forces / self._element_areas
        else:
            # Fallback to constant area estimate
            element_pressures = element_forces / self.contact_area

        return ScalarFieldData(
            positions=vertices,
            scalars=element_pressures,
            field_type=ScalarFieldType.CELLS,
            field_name="pressure",
            units="Pa",
            faces=faces,
            metadata={
                "n_contacts": len(contacts),
                "n_elements": n_elements,
                "n_active_elements": int(np.sum(element_forces > 0)),
                "visualization_mode": "cells",
                "force_accumulation": self.force_accumulation.value,
                "force_mode": self.force_mode.value
                if hasattr(self.force_mode, "value")
                else str(self.force_mode),
                "uses_actual_element_areas": self._element_areas is not None,
            },
        )

    def _get_mesh_scalar_field(self, contacts: list[ContactInfo]) -> ScalarFieldData:
        """Get per-vertex (MESH) visualization with smoothed pressure values.

        First computes per-element pressures using actual element areas,
        then averages to vertices for smooth visualization.

        This mode provides visually smooth results but the pressure values
        are interpolated. For physically accurate per-element values,
        use CELLS mode instead.
        """
        if self.flex_data is None:
            raise ValueError("flex_data required for MESH visualization mode")

        # First compute per-element pressures
        cells_field = self._get_cells_scalar_field(contacts)

        # Average element pressures to vertices
        vertex_pressures = self._average_element_to_vertex(cells_field.scalars)

        return ScalarFieldData(
            positions=cells_field.positions,
            scalars=vertex_pressures,
            field_type=ScalarFieldType.MESH,
            field_name="pressure",
            units="Pa",
            faces=cells_field.faces,
            metadata={
                "n_contacts": len(contacts),
                "n_vertices": len(vertex_pressures),
                "visualization_mode": "mesh",
                "force_accumulation": self.force_accumulation.value,
                "force_mode": self.force_mode.value
                if hasattr(self.force_mode, "value")
                else str(self.force_mode),
                "uses_actual_element_areas": self._element_areas is not None,
            },
        )

    def compute_from_recording(
        self, model: mujoco.MjModel, arrays: RecordingArrays
    ) -> MetricResult:
        """Compute pressure distribution from recorded arrays.

        Uses recorded flex vertex positions (flexvert_xpos) and full contact data
        (full_contacts with element indices) to compute proper per-element pressures.

        When flex_data is configured and full_contacts are available:
        - Element areas are computed from recorded flexvert_xpos positions
        - Contacts are mapped to elements via full_contacts["elem"] field
        - Pressure = force / element_area with actual triangle areas

        Falls back to constant contact_area_estimate when:
        - full_contacts are not recorded (uses basic contacts instead)
        - flexvert_xpos is not available
        - No flex body filter is configured

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with contact and flex vertex data.

        Returns:
            MetricResult with per-element pressure statistics.
        """
        has_full_contacts = (
            arrays.full_contacts is not None
            and arrays.full_contacts_offsets is not None
            and len(arrays.full_contacts) > 0
        )
        has_flexvert = (
            arrays.flexvert_xpos is not None and len(arrays.flexvert_xpos) > 0
        )

        # Determine if we can compute proper per-element pressure
        can_compute_element_pressure = (
            has_full_contacts
            and has_flexvert
            and self.flex_data is not None
            and model.nflex > 0
        )

        if can_compute_element_pressure:
            return self._compute_element_pressure_from_recording(model, arrays)
        else:
            # Fall back to aggregate pressure estimates
            return self._compute_aggregate_pressure_from_recording(model, arrays)

    def _compute_element_pressure_from_recording(
        self, model: mujoco.MjModel, arrays: RecordingArrays
    ) -> MetricResult:
        """Compute per-element pressures using recorded flex poses and contacts.

        Vectorized implementation that:
        1. Computes element areas from recorded flexvert_xpos (reference frame)
        2. Maps contacts to elements via full_contacts["elem"] field
        3. Accumulates forces per element across all frames
        4. Computes pressure = force / element_area with actual triangle areas

        Args:
            model: MuJoCo model with flex element connectivity.
            arrays: RecordingArrays with flexvert_xpos and full_contacts.

        Returns:
            MetricResult with per-element pressure statistics.
        """
        assert self.flex_data is not None
        assert arrays.full_contacts is not None
        assert arrays.full_contacts_offsets is not None
        assert arrays.flexvert_xpos is not None

        flex_id = self.flex_data.flex_id
        num_frames = arrays.num_frames

        # Get element connectivity from model (static)
        faces = self.flex_data.get_faces()  # (n_elements, 3) local vertex indices
        n_elements = len(faces)

        if n_elements == 0:
            return self._empty_pressure_result(num_frames)

        # Compute element areas from reference frame (frame 0) of recorded positions
        # Get flex vertex address range
        vert_adr = int(model.flex_vertadr[flex_id])
        vert_num = int(model.flex_vertnum[flex_id])

        # Use first frame as reference for element areas
        flexvert_xpos = arrays.flexvert_xpos[0]  # (nflexvert, 3)
        vertices = flexvert_xpos[vert_adr : vert_adr + vert_num]  # (n_verts, 3)

        # Vectorized triangle area computation
        v0 = vertices[faces[:, 0]]  # (n_elements, 3)
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        cross = np.cross(e1, e2)
        element_areas = np.maximum(0.5 * np.linalg.norm(cross, axis=1), 1e-12)

        # Global element address for this flex body
        elem_adr = int(model.flex_elemadr[flex_id])

        # Process all contacts across all frames
        full_contacts = arrays.full_contacts
        offsets = arrays.full_contacts_offsets

        # Compute force cap threshold if percentile cap is set
        # This requires a first pass through all contacts to collect force values
        force_cap_threshold: Optional[float] = None
        if self.force_percentile_cap is not None and 0 < self.force_percentile_cap < 100:
            all_force_mags: list[np.ndarray] = []
            for frame_idx in range(num_frames):
                start_idx = int(offsets[frame_idx])
                end_idx = int(offsets[frame_idx + 1])
                if start_idx >= end_idx:
                    continue
                frame_contacts = full_contacts[start_idx:end_idx]
                # Get force based on force_mode
                if self.force_mode == ForceType.NORMAL:
                    force_vectors = frame_contacts["normal_force"]
                elif self.force_mode == ForceType.TANGENT:
                    force_vectors = frame_contacts["tangent_force"]
                else:
                    force_vectors = frame_contacts["normal_force"] + frame_contacts["tangent_force"]
                force_mags = np.linalg.norm(force_vectors, axis=1)
                all_force_mags.append(force_mags)
            
            if all_force_mags:
                all_forces = np.concatenate(all_force_mags)
                force_cap_threshold = float(np.percentile(all_forces, self.force_percentile_cap))

        # Accumulate forces per element across all frames
        # Track per-frame for statistics
        per_frame_max_pressure = np.zeros(num_frames, dtype=np.float64)
        per_frame_mean_pressure = np.zeros(num_frames, dtype=np.float64)
        per_frame_total_force = np.zeros(num_frames, dtype=np.float64)
        per_frame_contact_count = np.zeros(num_frames, dtype=np.int32)
        # Track unscaled total force for aggregate pressure calculation
        # (raw sum of contact forces, without halving for self-contacts)
        per_frame_raw_total_force = np.zeros(num_frames, dtype=np.float64)

        # Overall element accumulator (sum across all frames)
        total_element_forces = np.zeros(n_elements, dtype=np.float64)
        total_contacts_on_flex = 0
        
        # Collect all active element pressures for p95/p99 computation
        all_element_pressures: list[np.ndarray] = []

        for frame_idx in range(num_frames):
            start_idx = int(offsets[frame_idx])
            end_idx = int(offsets[frame_idx + 1])

            if start_idx >= end_idx:
                continue

            frame_contacts = full_contacts[start_idx:end_idx]
            per_frame_contact_count[frame_idx] = len(frame_contacts)

            # Initialize per-element forces for this frame
            frame_element_forces = np.zeros(n_elements, dtype=np.float64)

            # Get element indices for both sides of each contact
            # Shape: (n_contacts, 2) - elem[0] and elem[1] for each contact
            elem_indices = frame_contacts["elem"]  # (n_contacts, 2)
            flex_indices = frame_contacts["flex"]  # (n_contacts, 2)

            # Get force based on force_mode
            if self.force_mode == ForceType.NORMAL:
                force_vectors = frame_contacts["normal_force"]  # (n_contacts, 3)
            elif self.force_mode == ForceType.TANGENT:
                force_vectors = frame_contacts["tangent_force"]
            else:  # TOTAL or MAGNITUDE
                normal = frame_contacts["normal_force"]
                tangent = frame_contacts["tangent_force"]
                force_vectors = normal + tangent

            # Compute force magnitudes
            force_mags = np.linalg.norm(force_vectors, axis=1)  # (n_contacts,)

            # Apply force percentile cap if configured
            if force_cap_threshold is not None:
                force_mags = np.minimum(force_mags, force_cap_threshold)

            # Detect self-contacts (both sides are from the same flex body)
            # For self-contacts, we'll halve the force to avoid double-counting
            # when assigning to both participating elements
            is_self_contact = (flex_indices[:, 0] == flex_id) & (
                flex_indices[:, 1] == flex_id
            )
            # Apply halving factor: 0.5 for self-contacts, 1.0 for others
            force_scale = np.where(is_self_contact, 0.5, 1.0)
            scaled_force_mags = force_mags * force_scale

            # Process both sides of each contact
            for side in range(2):
                # Find contacts where this side involves our flex body
                side_flex = flex_indices[:, side]
                side_elem = elem_indices[:, side]

                # Mask for contacts involving our flex body
                flex_mask = side_flex == flex_id

                if not np.any(flex_mask):
                    continue

                # Get local element indices for matching contacts
                global_elem_idx = side_elem[flex_mask]
                local_elem_idx = global_elem_idx - elem_adr
                valid_mask = (local_elem_idx >= 0) & (local_elem_idx < n_elements)

                if not np.any(valid_mask):
                    continue

                # Get forces for valid contacts (using scaled forces to avoid
                # double-counting self-contacts)
                valid_local_idx = local_elem_idx[valid_mask]
                valid_forces = scaled_force_mags[flex_mask][valid_mask]

                # Accumulate forces to elements (vectorized)
                if self.force_accumulation == ForceAccumulationStrategy.MAX:
                    # For MAX, need to process one by one
                    for idx, force in zip(valid_local_idx, valid_forces):
                        frame_element_forces[idx] = max(
                            frame_element_forces[idx], force
                        )
                else:  # SUM
                    np.add.at(frame_element_forces, valid_local_idx, valid_forces)

                total_contacts_on_flex += np.sum(valid_mask)

            # Compute per-frame pressure statistics
            frame_pressures = frame_element_forces / element_areas
            active_mask = frame_element_forces > 0

            if np.any(active_mask):
                per_frame_max_pressure[frame_idx] = float(np.max(frame_pressures))
                per_frame_mean_pressure[frame_idx] = float(
                    np.mean(frame_pressures[active_mask])
                )
                # Collect active element pressures for percentile computation
                all_element_pressures.append(frame_pressures[active_mask].copy())

            per_frame_total_force[frame_idx] = float(np.sum(frame_element_forces))
            
            # Track raw (unscaled) total force for aggregate pressure calculation
            # This is the actual sum of contact forces hitting this flex body.
            # For contacts where flex appears on either side, count the force once.
            # For self-contacts (flex on both sides), we still count once.
            either_side_mask = (flex_indices[:, 0] == flex_id) | (flex_indices[:, 1] == flex_id)
            raw_force_on_flex = float(np.sum(force_mags[either_side_mask]))
            per_frame_raw_total_force[frame_idx] = raw_force_on_flex

            # Accumulate to total
            total_element_forces += frame_element_forces

        # Compute overall statistics
        total_pressures = total_element_forces / element_areas
        active_elements = total_element_forces > 0

        # Compute total area (m²)
        total_area = float(np.sum(element_areas))

        # Compute aggregate pressure statistics (per-frame force / total_area)
        # Use raw (unscaled) total force - this represents the actual sum of
        # contact forces hitting the flex body, not the element-distributed forces
        # which are halved for self-contacts to avoid double-counting per element.
        active_frame_mask = per_frame_raw_total_force > 0
        if np.any(active_frame_mask) and total_area > 0:
            active_forces = per_frame_raw_total_force[active_frame_mask]
            aggregate_pressure_mean = float(np.mean(active_forces) / total_area)
            aggregate_pressure_max = float(np.max(active_forces) / total_area)
            aggregate_pressure_p95 = float(
                np.percentile(active_forces, 95) / total_area
            )
            aggregate_pressure_p99 = float(
                np.percentile(active_forces, 99) / total_area
            )
        else:
            aggregate_pressure_mean = 0.0
            aggregate_pressure_max = 0.0
            aggregate_pressure_p95 = 0.0
            aggregate_pressure_p99 = 0.0

        # Compute uniformity_index: coefficient of variation of element pressures
        # across all active elements (std / mean)
        active_pressures = total_pressures[active_elements]
        if len(active_pressures) > 1:
            uniformity_index = float(
                np.std(active_pressures) / np.mean(active_pressures)
            )
        else:
            uniformity_index = 0.0

        # Compute p95/p99 for per-element pressures across all frames
        if all_element_pressures:
            all_pressures_concat = np.concatenate(all_element_pressures)
            element_pressure_p95 = float(np.percentile(all_pressures_concat, 95))
            element_pressure_p99 = float(np.percentile(all_pressures_concat, 99))
        else:
            element_pressure_p95 = 0.0
            element_pressure_p99 = 0.0

        # Initialize region accumulators (simplified - no spatial filtering in recording)
        region_names = [spec.name for spec in self.region_specs]
        region_pressures = {name: 0.0 for name in region_names}
        region_pressures["other"] = (
            float(np.mean(active_pressures)) if len(active_pressures) > 0 else 0.0
        )
        region_counts = {name: 0 for name in region_names}
        region_counts["other"] = total_contacts_on_flex

        return MetricResult(
            name=self.name,
            value={
                "region_pressures": region_pressures,
                "region_forces": {name: 0.0 for name in list(region_pressures.keys())},
                "region_contact_counts": region_counts,
                "max_element_pressure": float(np.max(per_frame_max_pressure)),
                "mean_element_pressure": float(
                    np.mean(per_frame_mean_pressure[per_frame_mean_pressure > 0])
                )
                if np.any(per_frame_mean_pressure > 0)
                else 0.0,
                "p95_element_pressure": element_pressure_p95,
                "p99_element_pressure": element_pressure_p99,
                "uniformity_index": uniformity_index,
                # Per-element statistics
                "n_active_elements": int(np.sum(active_elements)),
                "total_elements": n_elements,
                "total_contacts_on_flex": total_contacts_on_flex,
                # Aggregate mesh statistics
                "total_area": total_area,  # m² - sum of all element areas
                "aggregate_pressure_mean": aggregate_pressure_mean,  # Pa
                "aggregate_pressure_max": aggregate_pressure_max,  # Pa
                "aggregate_pressure_p95": aggregate_pressure_p95,  # Pa
                "aggregate_pressure_p99": aggregate_pressure_p99,  # Pa
            },
            units=self.units,
            description=self.description,
            metadata={
                "contact_area_estimate": self.contact_area,
                "area_strategy": self.area_strategy.value,
                "force_mode": self.force_mode.value
                if hasattr(self.force_mode, "value")
                else str(self.force_mode),
                "force_accumulation": self.force_accumulation.value
                if hasattr(self.force_accumulation, "value")
                else str(self.force_accumulation),
                "visualization_mode": self.visualization_mode.value
                if hasattr(self.visualization_mode, "value")
                else str(self.visualization_mode),
                "total_contacts": total_contacts_on_flex,
                "uses_actual_element_areas": True,
                "mode": "vectorized_element_pressure",
                "frames": num_frames,
                "flex_id": flex_id,
                "force_percentile_cap": self.force_percentile_cap,
                "force_cap_threshold": force_cap_threshold,
            },
        )

    def _compute_aggregate_pressure_from_recording(
        self, model: mujoco.MjModel, arrays: RecordingArrays
    ) -> MetricResult:
        """Fall back to aggregate pressure estimates when element data unavailable.

        Uses contact_area_estimate constant for pressure calculation.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with contact data.

        Returns:
            MetricResult with aggregate pressure estimates.
        """
        # Get contact statistics from the underlying metric
        contact_result = self.contact_metric.compute_from_recording(model, arrays)

        # Initialize regional accumulators
        region_names = [spec.name for spec in self.region_specs]
        region_pressures = {name: 0.0 for name in region_names}
        region_pressures["other"] = 0.0
        region_counts = {name: 0 for name in region_names}
        region_counts["other"] = int(contact_result.values.get("num_contacts", 0))

        # Estimate aggregate pressure from contact force statistics
        total_contacts = contact_result.values.get("num_contacts", 0)
        mean_normal = contact_result.values.get("mean_normal_force", 0.0)
        max_normal = contact_result.values.get("max_normal_force", 0.0)

        # Estimate pressure using contact_area_estimate constant
        estimated_mean_pressure = (
            mean_normal / self.contact_area if self.contact_area > 0 else 0.0
        )
        estimated_max_pressure = (
            max_normal / self.contact_area if self.contact_area > 0 else 0.0
        )

        # Estimate total area and aggregate pressure using constant contact area
        estimated_total_area = float(total_contacts * self.contact_area)  # m²
        total_normal_force = contact_result.values.get("total_normal_force", 0.0)
        aggregate_pressure = (
            total_normal_force / estimated_total_area
            if estimated_total_area > 0
            else 0.0
        )  # Pa

        return MetricResult(
            name=self.name,
            value={
                "region_pressures": region_pressures,
                "region_forces": {name: 0.0 for name in list(region_pressures.keys())},
                "region_contact_counts": region_counts,
                "max_element_pressure": float(estimated_max_pressure),
                "mean_element_pressure": float(estimated_mean_pressure),
                "p95_element_pressure": 0.0,  # Not available in aggregate estimate mode
                "p99_element_pressure": 0.0,  # Not available in aggregate estimate mode
                "uniformity_index": 0.0,
                # Aggregate mesh statistics (estimated)
                "total_area": estimated_total_area,  # m² - estimated from contact count
                "aggregate_pressure": aggregate_pressure,  # Pa - total_force / total_area
                # Include underlying contact force statistics
                "num_contacts": total_contacts,
                "mean_normal_force": float(mean_normal),
                "max_normal_force": float(max_normal),
            },
            units=self.units,
            description=self.description,
            metadata={
                "contact_area_estimate": self.contact_area,
                "area_strategy": self.area_strategy.value,
                "force_mode": self.force_mode.value
                if hasattr(self.force_mode, "value")
                else str(self.force_mode),
                "visualization_mode": self.visualization_mode.value
                if hasattr(self.visualization_mode, "value")
                else str(self.visualization_mode),
                "total_contacts": total_contacts,
                "uses_actual_element_areas": False,
                "mode": "aggregate_estimate",
                "frames": arrays.num_frames,
            },
        )

    def _empty_pressure_result(self, num_frames: int) -> MetricResult:
        """Return empty result when no elements available."""
        region_names = [spec.name for spec in self.region_specs]
        region_pressures = {name: 0.0 for name in region_names}
        region_pressures["other"] = 0.0
        region_counts = {name: 0 for name in region_names}
        region_counts["other"] = 0

        return MetricResult(
            name=self.name,
            value={
                "region_pressures": region_pressures,
                "region_forces": {name: 0.0 for name in list(region_pressures.keys())},
                "region_contact_counts": region_counts,
                "max_element_pressure": 0.0,
                "mean_element_pressure": 0.0,
                "p95_element_pressure": 0.0,
                "p99_element_pressure": 0.0,
                "uniformity_index": 0.0,
                "n_active_elements": 0,
                "total_elements": 0,
                "total_contacts_on_flex": 0,
                # Aggregate mesh statistics
                "total_area": 0.0,  # m²
                "aggregate_pressure_mean": 0.0,  # Pa
                "aggregate_pressure_max": 0.0,  # Pa
                "aggregate_pressure_p95": 0.0,  # Pa
                "aggregate_pressure_p99": 0.0,  # Pa
            },
            units=self.units,
            description=self.description,
            metadata={
                "uses_actual_element_areas": False,
                "mode": "empty",
                "frames": num_frames,
            },
        )


class ComfortScoreMetric(BaseMetric):
    """Composite comfort score combining multiple factors.

    Combines contact force, pressure distribution, and optionally
    other factors into a single comfort score (0-100, higher=better).

    Example:
        metric = ComfortScoreMetric(model, data)
        result = metric.compute()
        print(f"Comfort score: {result.value['score']:.1f}/100")
    """

    name = "comfort_score"
    description = "Composite comfort score (0-100, higher=better)"
    units = "score"

    # Thresholds for scoring
    MAX_ACCEPTABLE_FORCE = 10.0  # N - forces above this are uncomfortable
    MAX_ACCEPTABLE_PRESSURE = 5000.0  # Pa - pressures above this are uncomfortable

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        max_force_threshold: float = MAX_ACCEPTABLE_FORCE,
        max_pressure_threshold: float = MAX_ACCEPTABLE_PRESSURE,
    ):
        """Initialize comfort score metric.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            max_force_threshold: Force threshold for scoring.
            max_pressure_threshold: Pressure threshold for scoring.
        """
        self.model = model
        self.data = data
        self.max_force = max_force_threshold
        self.max_pressure = max_pressure_threshold

        self.contact_metric = ContactForceMetric(model, data)
        self.pressure_metric = PressureDistributionMetric(
            model, data, contact_force_metric=self.contact_metric
        )

    def compute(self, **kwargs) -> MetricResult:
        """Compute comfort score.

        Returns:
            MetricResult with comfort score and sub-scores.
        """
        contact_result = self.contact_metric.compute()
        pressure_result = self.pressure_metric.compute()

        # Force score (0-100)
        max_force = contact_result.values.get("max_normal_force", 0.0)
        force_score = max(0.0, 100.0 * (1.0 - max_force / self.max_force))

        # Pressure score (0-100)
        max_element_pressure = pressure_result.values.get("max_element_pressure", 0.0)
        pressure_score = max(0.0, 100.0 * (1.0 - max_element_pressure / self.max_pressure))

        # Uniformity score (0-100)
        uniformity_idx = pressure_result.values.get("uniformity_index", 0.0)
        uniformity_score = max(0.0, 100.0 * (1.0 - uniformity_idx))

        # Weighted composite
        composite_score = (
            0.4 * force_score + 0.4 * pressure_score + 0.2 * uniformity_score
        )

        return MetricResult(
            name=self.name,
            value={
                "score": float(composite_score),
                "force_score": float(force_score),
                "pressure_score": float(pressure_score),
                "uniformity_score": float(uniformity_score),
            },
            units=self.units,
            description=self.description,
            metadata={
                "max_force": max_force,
                "max_element_pressure": max_element_pressure,
                "uniformity_index": uniformity_idx,
                "thresholds": {
                    "max_force": self.max_force,
                    "max_pressure": self.max_pressure,
                },
            },
        )

    def compute_from_recording(
        self, model: "mujoco.MjModel", arrays: RecordingArrays
    ) -> MetricResult:
        """Compute comfort score from recorded arrays.

        Aggregates results from ContactForceMetric and PressureDistributionMetric
        compute_from_recording methods.

        Args:
            model: MuJoCo model.
            arrays: RecordingArrays with contact data.

        Returns:
            MetricResult with comfort score computed from recorded data.
        """
        contact_result = self.contact_metric.compute_from_recording(model, arrays)
        pressure_result = self.pressure_metric.compute_from_recording(model, arrays)

        # Force score (0-100)
        max_force = contact_result.values.get("max_normal_force", 0.0)
        force_score = max(0.0, 100.0 * (1.0 - max_force / self.max_force))

        # Pressure score (0-100)
        max_element_pressure = pressure_result.values.get("max_element_pressure", 0.0)
        pressure_score = max(0.0, 100.0 * (1.0 - max_element_pressure / self.max_pressure))

        # Uniformity score (0-100)
        uniformity_idx = pressure_result.values.get("uniformity_index", 0.0)
        uniformity_score = max(0.0, 100.0 * (1.0 - uniformity_idx))

        # Weighted composite
        composite_score = (
            0.4 * force_score + 0.4 * pressure_score + 0.2 * uniformity_score
        )

        return MetricResult(
            name=self.name,
            value={
                "score": float(composite_score),
                "force_score": float(force_score),
                "pressure_score": float(pressure_score),
                "uniformity_score": float(uniformity_score),
            },
            units=self.units,
            description=self.description,
            metadata={
                "max_force": max_force,
                "max_element_pressure": max_element_pressure,
                "uniformity_index": uniformity_idx,
                "thresholds": {
                    "max_force": self.max_force,
                    "max_pressure": self.max_pressure,
                },
                "mode": "vectorized",
                "frames": arrays.num_frames,
            },
        )
