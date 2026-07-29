#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Visualization Protocols and Data Structures
============================================

Defines protocols and data structures for metrics that can provide
visualization data, enabling generic visualization of any metric type.

Protocols:
    VisualizableMetric: Protocol for metrics providing scalar field data
        - get_scalar_field() -> ScalarFieldData

Data Structures:
    ScalarFieldData: Container for visualization-ready scalar fields
        - positions: (N, 3) array of point positions
        - scalars: (N,) or (F,) array of scalar values
        - field_type: MESH, CELLS, or POINTS
        - field_name: Display name for the scalar field
        - units: Units string for display

    ScalarFieldType: Enum for field types
        - MESH: Scalar values on mesh vertices (per-vertex)
        - CELLS: Scalar values on mesh cells/elements (per-face)
        - POINTS: Scalar values on discrete points (point cloud)

Usage:
    # Metric implementing VisualizableMetric protocol
    class MyMetric(BaseMetric):
        def get_scalar_field(self) -> ScalarFieldData:
            positions, scalars = self._compute_field()
            return ScalarFieldData(
                positions=positions,
                scalars=scalars,
                field_type=ScalarFieldType.MESH,
                field_name="my_field",
                units="mm"
            )

    # Visualizer accepting any VisualizableMetric
    def visualize(metric: VisualizableMetric):
        field = metric.get_scalar_field()
        if field.field_type == ScalarFieldType.MESH:
            # Render as mesh with scalar colors
            ...
        else:
            # Render as point cloud
            ...

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    pass


class ScalarFieldType(Enum):
    """Type of scalar field for visualization."""

    MESH = "mesh"  # Scalar values defined on mesh vertices (per-vertex)
    CELLS = "cells"  # Scalar values defined on mesh cells/elements (per-face)
    POINTS = "points"  # Scalar values on discrete points (point cloud)
    EDGES = "edges"  # Scalar values defined on mesh edges (per-edge)


@dataclass
class ScalarFieldData:
    """Container for visualization-ready scalar field data.

    Attributes:
        positions: (N, 3) array of point positions in world frame.
        scalars: Scalar values array. Shape depends on field_type:
            - MESH: (N,) per-vertex scalars
            - CELLS: (F,) per-cell/element scalars
            - POINTS: (N,) per-point scalars
            - EDGES: (E,) per-edge scalars
        field_type: Type of scalar field (MESH, CELLS, POINTS, or EDGES).
        field_name: Human-readable name for the scalar field.
        units: Units string for display (e.g., "mm", "%", "Pa").
        faces: Optional (F, 3) array of face indices for mesh rendering.
            Required when field_type is MESH or CELLS.
        metadata: Optional additional information (e.g., flexcomp name).
    """

    positions: np.ndarray
    scalars: np.ndarray
    field_type: ScalarFieldType = ScalarFieldType.MESH
    field_name: str = "scalar"
    units: str = ""
    faces: Optional[np.ndarray] = None
    metadata: dict = field(default_factory=dict)

    edges: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        """Validate data consistency."""
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError(f"positions must be (N, 3), got {self.positions.shape}")
        if self.scalars.ndim != 1:
            raise ValueError(f"scalars must be (N,), got {self.scalars.shape}")

        # Validate scalars length based on field type
        if self.field_type == ScalarFieldType.CELLS:
            if self.faces is None:
                raise ValueError("CELLS mode requires faces in ScalarFieldData")
            if len(self.scalars) != len(self.faces):
                raise ValueError(
                    f"For CELLS mode, scalars ({len(self.scalars)}) must match "
                    f"faces count ({len(self.faces)})"
                )
        elif self.field_type == ScalarFieldType.EDGES:
            if self.edges is None:
                raise ValueError("EDGES mode requires edges in ScalarFieldData")
            if len(self.scalars) != len(self.edges):
                raise ValueError(
                    f"For EDGES mode, scalars ({len(self.scalars)}) must match "
                    f"edges count ({len(self.edges)})"
                )
        else:
            # MESH or POINTS: scalars match positions
            if len(self.positions) != len(self.scalars):
                raise ValueError(
                    f"positions ({len(self.positions)}) and scalars ({len(self.scalars)}) "
                    "must have same length"
                )


@runtime_checkable
class VisualizableMetric(Protocol):
    """Protocol for metrics that can provide visualization data.

    Any metric implementing this protocol can be visualized using
    the generic MeshVisualizer.

    Example:
        class DisplacementMetric(BaseMetric):
            def get_scalar_field(self) -> ScalarFieldData:
                positions = self.get_deformed_positions()
                magnitudes = np.linalg.norm(self.compute_displacements(), axis=1)
                return ScalarFieldData(
                    positions=positions,
                    scalars=magnitudes * 1000,  # mm
                    field_type=ScalarFieldType.MESH,
                    field_name="displacement",
                    units="mm",
                    faces=self._flex_data.get_faces(),
                )
    """

    def get_scalar_field(self) -> ScalarFieldData:
        """Get scalar field data for visualization.

        Returns:
            ScalarFieldData containing positions, scalars, and metadata.
        """
        ...
