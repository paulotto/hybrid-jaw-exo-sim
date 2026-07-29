#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Metric Viewer - Synchronized Multi-Window Metric Visualization
==============================================================

Manages multiple PyVista windows displaying mesh-based metrics
synchronized with MuJoCo simulation or state replay.

Features:
    - Multiple metric windows with independent colormaps
    - Parallel scalar field computation via ThreadPoolExecutor
    - In-place mesh updates for efficiency (avoids GPU re-upload)
    - Thread-safe: computation parallelized, updates on main thread
    - Video export with side-by-side metric panels
    - Camera preservation during mesh updates (no flickering)
    - Dynamic wireframe overlays for flexcomps and rigid body geoms

Usage:
    from exoforge_evaluation.visualization.metric_viewer import MetricViewer
    from exoforge_evaluation.metrics.deformation_metrics import (
        FlexcompDisplacementMetric,
        ElementStrainMetric,
    )

    # Create viewer
    viewer = MetricViewer()

    # Add metrics
    viewer.add_metric(displacement_metric, title="Displacement")
    viewer.add_metric(strain_metric, title="Strain", cmap="plasma")

    # Update all windows (call after mj_step or state restore)
    viewer.update()

    # Export video
    viewer.export_video("metrics.mp4", frame_iterator, mujoco_renderer)

Wireframe Support:
    from exoforge_evaluation.visualization.metric_viewer import WireframeSource

    # Add metric with wireframe overlays
    wireframes = [
        WireframeSource.from_flexcomp(flex_data),
        WireframeSource.from_body(model, data, "skin_body"),
    ]
    viewer.add_metric(metric, wireframe_sources=wireframes)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, Union

import numpy as np

from exoforge_evaluation.core.protocols import (
    ScalarFieldData,
    ScalarFieldType,
    VisualizableMetric,
)

if TYPE_CHECKING:
    import mujoco
    from pyvistaqt import BackgroundPlotter

    from exoforge_evaluation.core.flexcomp_data import FlexcompData


def _build_pyvista_faces(faces: np.ndarray) -> np.ndarray:
    """Convert (F, 3) face array to PyVista format."""
    n_faces = len(faces)
    faces_pv = np.zeros((n_faces, 4), dtype=np.int64)
    faces_pv[:, 0] = 3
    faces_pv[:, 1:] = faces
    return faces_pv.ravel()


# =============================================================================
# Wireframe Sources
# =============================================================================


class WireframeSource(ABC):
    """Abstract base class for wireframe geometry sources.

    Provides dynamic wireframe geometry that updates each frame,
    supporting both deforming flexcomps and moving rigid body geoms.
    """

    @abstractmethod
    def get_wireframe_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """Get current wireframe vertices and edges.

        Returns:
            Tuple of (vertices, edges) where:
            - vertices: (N, 3) array of vertex positions in world frame
            - edges: (E, 2) array of edge vertex indices
        """
        ...

    @classmethod
    def from_flexcomp(cls, flex_data: "FlexcompData") -> "FlexcompWireframeSource":
        """Create wireframe source from FlexcompData.

        Args:
            flex_data: FlexcompData instance for a deformable body.

        Returns:
            WireframeSource that tracks the deforming mesh.
        """
        return FlexcompWireframeSource(flex_data)

    @classmethod
    def from_geom(
        cls,
        model: "mujoco.MjModel",
        data: "mujoco.MjData",
        geom_name_or_id: Union[str, int],
    ) -> "GeomWireframeSource":
        """Create wireframe source from a single mesh geom.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            geom_name_or_id: Geom name or ID.

        Returns:
            WireframeSource that tracks the geom's world transform.
        """
        return GeomWireframeSource(model, data, [geom_name_or_id])

    @classmethod
    def from_body(
        cls,
        model: "mujoco.MjModel",
        data: "mujoco.MjData",
        body_name_or_id: Union[str, int],
        include_children: bool = False,
    ) -> "GeomWireframeSource":
        """Create wireframe source from all mesh geoms in a body.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            body_name_or_id: Body name or ID.
            include_children: Whether to include child bodies.

        Returns:
            WireframeSource that tracks all mesh geoms in the body.
        """
        import mujoco as mj

        # Resolve body ID
        if isinstance(body_name_or_id, str):
            body_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name_or_id)
            if body_id < 0:
                raise ValueError(f"Body not found: {body_name_or_id}")
        else:
            body_id = body_name_or_id

        # Collect body IDs
        body_ids = {body_id}
        if include_children:
            # BFS to find all children
            queue = [body_id]
            while queue:
                bid = queue.pop(0)
                for child_bid in range(model.nbody):
                    if (
                        model.body_parentid[child_bid] == bid
                        and child_bid not in body_ids
                    ):
                        body_ids.add(child_bid)
                        queue.append(child_bid)

        # Find all mesh geoms in these bodies
        geom_ids: list[int] = []
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] in body_ids:
                # Check if geom is a mesh type
                if model.geom_type[gid] == mj.mjtGeom.mjGEOM_MESH:
                    geom_ids.append(gid)

        return GeomWireframeSource(model, data, geom_ids)


@dataclass
class FlexcompWireframeSource(WireframeSource):
    """Wireframe source for deforming flexcomp meshes."""

    flex_data: "FlexcompData"
    _edges: Optional[np.ndarray] = field(default=None, repr=False)

    def get_wireframe_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """Get current deformed vertices and edges."""
        vertices = self.flex_data.get_vertices()

        if self._edges is None:
            self._edges = self.flex_data.get_edges()

        return vertices, self._edges


@dataclass
class GeomWireframeSource(WireframeSource):
    """Wireframe source for rigid body mesh geoms.

    Batches multiple geoms into a single wireframe mesh for efficiency.
    """

    model: "mujoco.MjModel"
    data: "mujoco.MjData"
    geom_ids: list[int]

    # Cached local geometry (extracted once)
    _local_verts: Optional[list[np.ndarray]] = field(default=None, repr=False)
    _local_edges: Optional[list[np.ndarray]] = field(default=None, repr=False)
    _vert_counts: Optional[list[int]] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Extract local mesh geometry on initialization."""
        self._extract_local_geometry()

    def _extract_local_geometry(self) -> None:
        """Extract vertices and edges from mesh geoms (once)."""
        self._local_verts = []
        self._local_edges = []
        self._vert_counts = []

        for gid in self.geom_ids:
            mesh_id = self.model.geom_dataid[gid]
            if mesh_id < 0:
                continue

            # Get mesh vertex data
            vert_start = self.model.mesh_vertadr[mesh_id]
            vert_count = self.model.mesh_vertnum[mesh_id]
            verts = self.model.mesh_vert[vert_start : vert_start + vert_count].copy()

            # Get mesh face data and extract edges
            face_start = self.model.mesh_faceadr[mesh_id]
            face_count = self.model.mesh_facenum[mesh_id]
            faces = self.model.mesh_face[face_start : face_start + face_count]

            # Extract unique edges from faces
            edges_set: set[tuple[int, int]] = set()
            for f in faces:
                for i in range(3):
                    v1, v2 = int(f[i]), int(f[(i + 1) % 3])
                    edge = (min(v1, v2), max(v1, v2))
                    edges_set.add(edge)
            edges = np.array(list(edges_set), dtype=np.int32)

            self._local_verts.append(verts)
            self._local_edges.append(edges)
            self._vert_counts.append(vert_count)

    def get_wireframe_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """Get world-transformed vertices and combined edges."""
        if not self._local_verts:
            return np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int32)

        all_verts = []
        all_edges = []
        vert_offset = 0

        for i, gid in enumerate(self.geom_ids):
            if i >= len(self._local_verts):
                continue

            local_v = self._local_verts[i]
            local_e = self._local_edges[i]

            # Get world transform
            xpos = self.data.geom_xpos[gid]
            xmat = self.data.geom_xmat[gid].reshape(3, 3)

            # Transform vertices to world frame
            world_v = xpos + (xmat @ local_v.T).T
            all_verts.append(world_v)

            # Offset edges for concatenation
            all_edges.append(local_e + vert_offset)
            vert_offset += len(local_v)

        if not all_verts:
            return np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int32)

        return np.vstack(all_verts), np.vstack(all_edges)


# =============================================================================
# Metric Window
# =============================================================================


@dataclass
class MetricWindow:
    """Container for a single metric visualization window.

    Attributes:
        metric: The VisualizableMetric instance.
        plotter: PyVista BackgroundPlotter window.
        mesh: PyVista mesh object for in-place updates.
        field_name: Name of the scalar field.
        cmap: Colormap name.
        clim: Color limits (min, max) or None for auto.
        title: Window title.
        metric_kwargs: Keyword arguments passed to get_scalar_field().
        wireframe_sources: List of wireframe geometry sources.
        wireframe_mesh: Combined PyVista mesh for wireframes.
        wireframe_color: Wireframe line color.
        wireframe_opacity: Wireframe transparency (0-1).
        wireframe_line_width: Wireframe line width.
    """

    metric: VisualizableMetric
    plotter: "BackgroundPlotter"
    mesh: Any  # pv.PolyData
    field_name: str
    cmap: str = "coolwarm"
    clim: Optional[tuple[float, float]] = None
    title: str = ""
    _field_type: ScalarFieldType = ScalarFieldType.MESH
    metric_kwargs: dict[str, Any] = field(default_factory=dict)

    # Wireframe support
    wireframe_sources: list[WireframeSource] = field(default_factory=list)
    wireframe_mesh: Optional[Any] = None  # pv.PolyData
    wireframe_color: str = "black"
    wireframe_opacity: float = 0.3
    wireframe_line_width: float = 1.0

    # Colormap inversion state
    inverted: bool = False

    # Camera state preservation (to prevent flickering during mesh rebuilds)
    saved_camera_position: Optional[Any] = None

    # Scalar bar title for consistent updates
    scalar_bar_title: str = ""

    # Edge line width for EDGES field type (scaled during export)
    edge_line_width: float = 6.0

    # Pre-allocated buffer for POINTS mode (prevents flickering)
    # Active points count - rest of buffer is hidden via NaN
    _points_buffer_size: int = 0
    _active_points: int = 0


class MetricViewer:
    """Manages multiple synchronized metric visualization windows.

    Creates PyVista BackgroundPlotter windows for each added metric,
    updates them efficiently using parallel computation and in-place
    mesh modifications.

    Thread Safety:
        - get_scalar_field() calls are parallelized via ThreadPoolExecutor
        - Mesh/plotter updates happen on main thread only

    Attributes:
        windows: List of MetricWindow instances.
        max_workers: Maximum threads for parallel computation.

    Example:
        viewer = MetricViewer()
        viewer.add_metric(displacement_metric, title="Displacement (mm)")
        viewer.add_metric(strain_metric, title="Strain (%)", cmap="plasma")

        while running:
            mj_step(model, data)
            viewer.update()

        viewer.close()
    """

    @staticmethod
    def _compute_scalar_bar_title(
        custom_title: Optional[str],
        field_name: str,
        units: str,
    ) -> str:
        """Compute effective scalar bar title.

        Args:
            custom_title: User-provided title. None = default, "" = unit only.
            field_name: Name of the metric field.
            units: Unit string for the metric.

        Returns:
            Effective title string:
                - If custom_title is None: "{field_name} ({units})"
                - If custom_title is "": "({units})" (unit only, no field name)
                - Otherwise: "{custom_title} ({units})" (custom title with units)
        """
        if custom_title is None:
            return f"{field_name} ({units})"
        elif custom_title == "":
            return f"({units})"
        else:
            return f"{custom_title} ({units})"

    def __init__(
        self,
        max_workers: int = 4,
        window_size: tuple[int, int] = (600, 500),
        background: tuple[float, float, float] = (1.0, 1.0, 1.0),
        scalar_bar_text_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        font_scale: float = 1.0,
    ) -> None:
        """Initialize metric viewer.

        Args:
            max_workers: Maximum threads for parallel scalar field computation.
            window_size: Default window size (width, height) for each metric.
            background: Background RGB color (0-1 range).
            scalar_bar_text_color: Text color for scalar bars (0-1 range).
            font_scale: Scale factor for scalar bar fonts (1.0 = default, >1 larger).
        """
        self.windows: list[MetricWindow] = []
        self.max_workers = max_workers
        self._window_size = window_size
        self._background = background
        self._scalar_bar_text_color = scalar_bar_text_color
        self._font_scale = font_scale
        self._edge_line_width_scale = 1.0  # Scale factor for edge line widths
        self._executor: Optional[ThreadPoolExecutor] = None
        self._closed = False
        self._any_window_closed = False  # Set when any window is closed by user

    def add_metric(
        self,
        metric: VisualizableMetric,
        title: Optional[str] = None,
        cmap: str = "viridis",
        clim: Optional[tuple[float, float]] = None,
        position: Optional[tuple[int, int]] = None,
        wireframe_sources: Optional[list[WireframeSource]] = None,
        wireframe_color: str = "black",
        wireframe_opacity: float = 0.3,
        wireframe_line_width: float = 1.0,
        scalar_bar_title: Optional[str] = None,
        **metric_kwargs: Any,
    ) -> MetricWindow:
        """Add a metric to visualize in a new window.

        Creates a BackgroundPlotter window and initializes the mesh
        from the metric's current scalar field.

        Args:
            metric: VisualizableMetric instance to visualize.
            title: Window title. Defaults to metric's field name.
            cmap: Colormap name (e.g., 'coolwarm', 'viridis', 'plasma').
            clim: Fixed color limits (min, max). None for auto-scaling.
            position: Window position (x, y) in pixels. None for auto.
            wireframe_sources: List of WireframeSource objects to overlay.
            wireframe_color: Wireframe line color (default: 'black').
            wireframe_opacity: Wireframe transparency 0-1 (default: 0.3).
            wireframe_line_width: Wireframe line width (default: 1.0).
            scalar_bar_title: Custom title for scalar bar. Supports:
                - None: Default "{field_name} ({units})"
                - "": Empty string shows only "({units})" (unit only)
                - "Custom": Custom title as-is (units NOT auto-appended)
            **metric_kwargs: Additional keyword arguments passed to
                metric.get_scalar_field() (e.g., force_type for ContactForceMetric).

        Returns:
            MetricWindow instance for this metric.
        """
        from pyvistaqt import BackgroundPlotter

        # Get initial scalar field with metric-specific kwargs
        field = metric.get_scalar_field(**metric_kwargs)
        field_name = field.field_name

        # Create plotter
        plotter = BackgroundPlotter(
            window_size=self._window_size,
            title=title or f"{field_name} ({field.units})",
            show=True,
        )
        plotter.set_background(self._background)  # type: ignore

        # Position window if specified
        if position is not None:
            # Note: BackgroundPlotter position is set via Qt
            try:
                plotter.app_window.move(position[0], position[1])
            except AttributeError:
                pass  # Ignore if Qt method not available

        # Note: Window close detection is handled via visibility checks
        # in check_any_window_closed() method, called from playback loop

        # Create initial mesh
        mesh = self._create_mesh(field)

        # Compute color limits, handling empty arrays
        if clim is not None:
            actual_clim = clim
        elif len(field.scalars) > 0:
            actual_clim = (
                float(np.min(field.scalars)),
                float(np.max(field.scalars)),
            )
        else:
            # Default clim for empty data (will be updated on first non-empty frame)
            actual_clim = (0.0, 1.0)

        # Determine scalar bar title: custom, default, or unit-only
        effective_scalar_bar_title = self._compute_scalar_bar_title(
            scalar_bar_title, field_name, field.units
        )

        # Add mesh to plotter based on field type
        self._add_mesh_to_plotter(
            plotter,
            mesh,
            field,
            actual_clim,
            cmap,
            bar_title=effective_scalar_bar_title,
        )

        # Add wireframe overlay if sources provided
        wireframe_mesh = None
        sources = wireframe_sources or []
        if sources:
            wireframe_mesh = self._create_wireframe_mesh(sources)
            if wireframe_mesh is not None and wireframe_mesh.n_points > 0:
                plotter.add_mesh(
                    wireframe_mesh,
                    color=wireframe_color,
                    opacity=wireframe_opacity,
                    line_width=wireframe_line_width,
                    style="wireframe",
                    name="wireframe",
                    reset_camera=False,
                )

        # Determine scalar bar title: custom, default, or unit-only
        effective_scalar_bar_title = self._compute_scalar_bar_title(
            scalar_bar_title, field_name, field.units
        )

        # Create window container
        window = MetricWindow(
            metric=metric,
            plotter=plotter,
            mesh=mesh,
            field_name=field_name,
            cmap=cmap,
            clim=clim,
            title=title or field_name,
            _field_type=field.field_type,
            metric_kwargs=metric_kwargs,
            wireframe_sources=sources,
            wireframe_mesh=wireframe_mesh,
            wireframe_color=wireframe_color,
            wireframe_opacity=wireframe_opacity,
            wireframe_line_width=wireframe_line_width,
            scalar_bar_title=effective_scalar_bar_title,
        )

        # Initialize buffer tracking for POINTS mode
        if field.field_type == ScalarFieldType.POINTS:
            window._points_buffer_size = len(field.positions)
            window._active_points = len(field.positions)

        # Save initial camera position to prevent flickering during future rebuilds
        try:
            window.saved_camera_position = plotter.camera_position
        except Exception:
            pass

        self.windows.append(window)

        return window

    def _create_wireframe_mesh(self, sources: list[WireframeSource]) -> Any:
        """Create combined wireframe mesh from sources.

        Args:
            sources: List of WireframeSource instances.

        Returns:
            PyVista PolyData with combined wireframe geometry.
        """
        import pyvista as pv

        if not sources:
            return None

        all_verts = []
        all_edges = []
        vert_offset = 0

        for source in sources:
            verts, edges = source.get_wireframe_geometry()
            if len(verts) == 0:
                continue
            all_verts.append(verts)
            all_edges.append(edges + vert_offset)
            vert_offset += len(verts)

        if not all_verts:
            return pv.PolyData()

        combined_verts = np.vstack(all_verts)
        combined_edges = np.vstack(all_edges)

        # Convert edges to PyVista line format [2, v1, v2, 2, v1, v2, ...]
        n_edges = len(combined_edges)
        lines = np.zeros((n_edges, 3), dtype=np.int64)
        lines[:, 0] = 2
        lines[:, 1:] = combined_edges

        return pv.PolyData(combined_verts.copy(), lines=lines.ravel())

    def _create_mesh(self, field: ScalarFieldData) -> Any:
        """Create PyVista mesh from scalar field."""
        import pyvista as pv

        if field.field_type == ScalarFieldType.MESH:
            if field.faces is None:
                raise ValueError("MESH mode requires faces")
            faces_pv = _build_pyvista_faces(field.faces)
            mesh = pv.PolyData(field.positions.copy(), faces_pv)
            mesh.point_data[field.field_name] = field.scalars.copy()

        elif field.field_type == ScalarFieldType.CELLS:
            if field.faces is None:
                raise ValueError("CELLS mode requires faces")
            faces_pv = _build_pyvista_faces(field.faces)
            mesh = pv.PolyData(field.positions.copy(), faces_pv)
            mesh.cell_data[field.field_name] = field.scalars.copy()

        elif field.field_type == ScalarFieldType.EDGES:
            if field.edges is None:
                raise ValueError("EDGES mode requires edges")
            n_edges = len(field.edges)
            lines = np.zeros((n_edges, 3), dtype=np.int64)
            lines[:, 0] = 2
            lines[:, 1:] = field.edges
            mesh = pv.PolyData(field.positions.copy(), lines=lines.ravel())
            mesh.cell_data[field.field_name] = field.scalars.copy()

        elif field.field_type == ScalarFieldType.POINTS:
            mesh = pv.PolyData(field.positions.copy())
            mesh.point_data[field.field_name] = field.scalars.copy()

        else:
            raise ValueError(f"Unknown field type: {field.field_type}")

        return mesh

    def _add_mesh_to_plotter(
        self,
        plotter: "BackgroundPlotter",
        mesh: Any,
        field: ScalarFieldData,
        clim: tuple[float, float],
        cmap: str,
        reset_camera: bool = True,
        bar_title: Optional[str] = None,
    ) -> None:
        """Add mesh to plotter with appropriate settings.

        Handles empty meshes gracefully by adding placeholder or skipping.

        Args:
            plotter: BackgroundPlotter instance.
            mesh: PyVista mesh to add.
            field: ScalarFieldData with field info.
            clim: Color limits (min, max).
            cmap: Colormap name.
            reset_camera: Whether to reset camera after adding mesh.
            bar_title: Custom title for scalar bar. Already computed via
                _compute_scalar_bar_title (None=default, ""=unit only).
        """
        # Use the already-computed bar_title, or compute default if not provided
        effective_bar_title = (
            bar_title
            if bar_title is not None
            else self._compute_scalar_bar_title(None, field.field_name, field.units)
        )

        # Build scalar bar args with text color and scaled font sizes
        text_color = self._scalar_bar_text_color
        title_font_size = int(self.DEFAULT_TITLE_FONT_SIZE * self._font_scale)
        label_font_size = int(self.DEFAULT_LABEL_FONT_SIZE * self._font_scale)
        scalar_bar_args = {
            "title": effective_bar_title,
            "title_font_size": title_font_size,
            "label_font_size": label_font_size,
            "bold": True,  # Bold labels
            "color": text_color,  # Sets both title and label color
            "vertical": True,  # Vertical orientation
            "height": 0.6,  # Shorter bar to leave room for title
            "position_y": 0.2,  # Shift bar down slightly
            "position_x": 0.65,  # Shift bar left to keep title in window
        }

        # Handle empty mesh case - still show scalar bar
        if len(field.positions) == 0:
            # Add an invisible point to maintain scalar bar
            import pyvista as pv

            placeholder = pv.PolyData([[0, 0, 0]])
            placeholder.point_data[field.field_name] = [0.0]
            plotter.add_mesh(
                placeholder,
                scalars=field.field_name,
                cmap=cmap,
                clim=clim,
                point_size=0.0,  # Invisible
                show_scalar_bar=True,  # Let PyVista create properly linked scalar bar
                scalar_bar_args=scalar_bar_args,
                reset_camera=reset_camera,
                name="metric_mesh",
            )
            return

        if field.field_type in (ScalarFieldType.MESH, ScalarFieldType.CELLS):
            plotter.add_mesh(
                mesh,
                scalars=field.field_name,
                cmap=cmap,
                clim=clim,
                show_edges=False,
                show_scalar_bar=True,
                scalar_bar_args=scalar_bar_args,
                reset_camera=reset_camera,
                name="metric_mesh",
            )
        elif field.field_type == ScalarFieldType.EDGES:
            # Use scaled edge line width (base 6.0 * scale factor)
            scaled_line_width = 6.0 * self._edge_line_width_scale
            plotter.add_mesh(
                mesh,
                scalars=field.field_name,
                cmap=cmap,
                clim=clim,
                line_width=scaled_line_width,
                render_lines_as_tubes=True,
                show_scalar_bar=True,
                scalar_bar_args=scalar_bar_args,
                reset_camera=reset_camera,
                name="metric_mesh",
            )
        elif field.field_type == ScalarFieldType.POINTS:
            plotter.add_mesh(
                mesh,
                scalars=field.field_name,
                cmap=cmap,
                clim=clim,
                point_size=5.0,
                render_points_as_spheres=True,
                show_scalar_bar=True,
                scalar_bar_args=scalar_bar_args,
                reset_camera=reset_camera,
                name="metric_mesh",
                nan_opacity=0.0,  # Hide NaN points (unused buffer slots)
            )

    def _add_mesh_to_plotter_rebuild(
        self,
        plotter: "BackgroundPlotter",
        mesh: Any,
        field: ScalarFieldData,
        clim: tuple[float, float],
        cmap: str,
    ) -> None:
        """Add mesh during rebuild without creating a new scalar bar.

        Used when rebuilding variable-size meshes (e.g., contact points).
        The scalar bar already exists from initial setup, so we only add
        the mesh with show_scalar_bar=False.

        Args:
            plotter: BackgroundPlotter instance.
            mesh: PyVista mesh to add.
            field: ScalarFieldData with field info.
            clim: Color limits (min, max).
            cmap: Colormap name.
        """
        # Handle empty mesh case
        if len(field.positions) == 0:
            import pyvista as pv

            placeholder = pv.PolyData([[0, 0, 0]])
            placeholder.point_data[field.field_name] = [0.0]
            plotter.add_mesh(
                placeholder,
                scalars=field.field_name,
                cmap=cmap,
                clim=clim,
                point_size=0.0,
                show_scalar_bar=False,
                reset_camera=False,
                name="metric_mesh",
            )
            return

        if field.field_type in (ScalarFieldType.MESH, ScalarFieldType.CELLS):
            plotter.add_mesh(
                mesh,
                scalars=field.field_name,
                cmap=cmap,
                clim=clim,
                show_edges=False,
                show_scalar_bar=False,
                reset_camera=False,
                name="metric_mesh",
            )
        elif field.field_type == ScalarFieldType.EDGES:
            # Use scaled edge line width (base 2.0 * scale factor)
            scaled_line_width = 2.0 * self._edge_line_width_scale
            plotter.add_mesh(
                mesh,
                scalars=field.field_name,
                cmap=cmap,
                clim=clim,
                line_width=scaled_line_width,
                render_lines_as_tubes=True,
                show_scalar_bar=False,
                reset_camera=False,
                name="metric_mesh",
            )
        elif field.field_type == ScalarFieldType.POINTS:
            plotter.add_mesh(
                mesh,
                scalars=field.field_name,
                cmap=cmap,
                clim=clim,
                point_size=5.0,
                render_points_as_spheres=True,
                show_scalar_bar=False,
                reset_camera=False,
                name="metric_mesh",
            )

    def update(self) -> None:
        """Update all metric windows with current data.

        Parallelizes scalar field computation across metrics,
        then updates meshes on the main thread.
        """
        if self._closed or not self.windows:
            return

        # Compute scalar fields in parallel
        fields = self._compute_fields_parallel()

        # Update meshes on main thread (thread-safe)
        for window, scalar_field in zip(self.windows, fields):
            self._update_mesh(window, scalar_field)

    def _compute_fields_parallel(self) -> list[ScalarFieldData]:
        """Compute scalar fields for all metrics in parallel."""
        if len(self.windows) == 1:
            # No parallelization needed for single metric
            w = self.windows[0]
            return [w.metric.get_scalar_field(**w.metric_kwargs)]

        # Use thread pool for parallel computation
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.max_workers)

        futures = {
            self._executor.submit(w.metric.get_scalar_field, **w.metric_kwargs): i
            for i, w in enumerate(self.windows)
        }

        fields: list[Optional[ScalarFieldData]] = [None] * len(self.windows)
        for future in as_completed(futures):
            idx = futures[future]
            fields[idx] = future.result()

        return fields  # type: ignore

    def _update_mesh(self, window: MetricWindow, scalar_field: ScalarFieldData) -> None:
        """Update mesh and refresh plotter.

        For fixed-size meshes (MESH, CELLS, EDGES), updates in-place.
        For POINTS mode, uses a pre-allocated buffer to avoid rebuilds:
        - Buffer grows only when needed (rare after warmup)
        - Unused points are hidden via NaN scalars
        - This eliminates flickering from actor removal/re-adding
        """
        mesh = window.mesh
        n_new = len(scalar_field.positions)

        # Special handling for POINTS mode - use pre-allocated buffer
        if scalar_field.field_type == ScalarFieldType.POINTS:
            self._update_points_buffer(window, scalar_field)
            return

        # For non-POINTS types, use original logic
        n_old = mesh.n_points if mesh.n_points else 0
        needs_rebuild = n_new != n_old

        if needs_rebuild:
            # Get camera position: prefer current position, fall back to saved
            camera_position = None
            try:
                camera_position = window.plotter.camera_position
            except Exception:
                pass
            if camera_position is None:
                camera_position = window.saved_camera_position

            # Remove only the mesh actor, preserving scalar bar and wireframe
            try:
                window.plotter.remove_actor("metric_mesh")
            except Exception:
                pass

            # Create new mesh
            new_mesh = self._create_mesh(scalar_field)
            window.mesh = new_mesh

            # Compute clim
            if window.clim is not None:
                actual_clim = window.clim
            elif len(scalar_field.scalars) > 0:
                smin = float(np.nanmin(scalar_field.scalars))
                smax = float(np.nanmax(scalar_field.scalars))
                if smin == smax:
                    smax = smin + 1e-6
                actual_clim = (smin, smax)
            else:
                actual_clim = (0.0, 1.0)

            # Re-add mesh to plotter without resetting camera
            self._add_mesh_to_plotter_rebuild(
                window.plotter,
                new_mesh,
                scalar_field,
                actual_clim,
                window.cmap,
            )

            # Update scalar bar range
            try:
                window.plotter.update_scalar_bar_range(
                    [actual_clim[0], actual_clim[1]], name=window.scalar_bar_title
                )
            except Exception:
                pass

            # Restore camera position
            if camera_position is not None:
                try:
                    window.plotter.camera_position = camera_position
                    # Update saved position for future rebuilds
                    window.saved_camera_position = camera_position
                except Exception:
                    pass
        else:
            # In-place update for fixed-size meshes (more efficient)
            if n_new > 0:
                mesh.points[:] = scalar_field.positions

                # Update scalars in-place and notify VTK of data change
                if scalar_field.field_type == ScalarFieldType.MESH:
                    mesh.point_data[scalar_field.field_name][:] = scalar_field.scalars
                    # Notify VTK that point data has changed
                    mesh.GetPointData().Modified()
                    # Also notify the specific array
                    arr = mesh.GetPointData().GetArray(scalar_field.field_name)
                    if arr is not None:
                        arr.Modified()
                else:  # CELLS or EDGES
                    mesh.cell_data[scalar_field.field_name][:] = scalar_field.scalars
                    # Notify VTK that cell data has changed
                    mesh.GetCellData().Modified()
                    # Also notify the specific array
                    arr = mesh.GetCellData().GetArray(scalar_field.field_name)
                    if arr is not None:
                        arr.Modified()

            # Signal mesh modification BEFORE updating scalar bar/mapper
            # This ensures VTK pipeline sees the new data
            mesh.Modified()

            # Update color limits if auto-scaling
            if window.clim is None and len(scalar_field.scalars) > 0:
                # Auto-scale: update scalar bar range based on current data
                smin = float(np.nanmin(scalar_field.scalars))
                smax = float(np.nanmax(scalar_field.scalars))
                # Avoid zero-range (causes rendering issues)
                if smin == smax:
                    smax = smin + 1e-6
                # Update scalar bar and all actor mappers with new range
                try:
                    window.plotter.update_scalar_bar_range(
                        [smin, smax], name=window.scalar_bar_title
                    )
                    # Also explicitly update all mappers for this mesh
                    for actor in window.plotter.renderer.actors.values():
                        mapper = actor.GetMapper()
                        if mapper is not None:
                            if hasattr(mapper, "SetScalarRange"):
                                mapper.SetScalarRange(smin, smax)
                            # Mark mapper input as modified
                            if hasattr(mapper, "Modified"):
                                mapper.Modified()
                except Exception:
                    pass  # Ignore errors during scalar bar update
            else:
                # Even without auto-scaling, ensure mappers know data changed
                try:
                    for actor in window.plotter.renderer.actors.values():
                        mapper = actor.GetMapper()
                        if mapper is not None and hasattr(mapper, "Modified"):
                            mapper.Modified()
                except Exception:
                    pass

            # Periodically save camera position for future rebuilds
            # This captures user's manual camera adjustments
            try:
                window.saved_camera_position = window.plotter.camera_position
            except Exception:
                pass

        # Update wireframe positions in-place (if any)
        self._update_wireframe(window)

    def _update_points_buffer(
        self, window: MetricWindow, scalar_field: ScalarFieldData
    ) -> None:
        """Update POINTS visualization using pre-allocated buffer.

        Uses a growing buffer strategy:
        - Active points get real positions and scalars
        - Inactive points (buffer padding) get NaN scalars to be hidden
        - Buffer only grows when needed, never shrinks
        - No actor removal/re-adding = no flickering
        """
        n_new = len(scalar_field.positions)
        buffer_size = window._points_buffer_size

        # Check if we need to grow the buffer
        if n_new > buffer_size:
            # Grow buffer with some headroom to reduce future reallocations
            new_buffer_size = max(n_new * 2, 100)
            self._grow_points_buffer(window, scalar_field, new_buffer_size)
            # _grow_points_buffer already updates all data, so we're done
            return

        # Get mesh (after potential grow)
        mesh = window.mesh

        # Update active points in-place
        if n_new > 0:
            mesh.points[:n_new] = scalar_field.positions
            mesh.point_data[scalar_field.field_name][:n_new] = scalar_field.scalars

        # Set inactive points to NaN (hidden by PyVista)
        if n_new < buffer_size:
            mesh.point_data[scalar_field.field_name][n_new:] = np.nan

        window._active_points = n_new

        # Update color limits if auto-scaling (only consider active points)
        if window.clim is None and n_new > 0:
            active_scalars = scalar_field.scalars
            smin = float(np.nanmin(active_scalars))
            smax = float(np.nanmax(active_scalars))
            if smin == smax:
                smax = smin + 1e-6
            try:
                window.plotter.update_scalar_bar_range(
                    [smin, smax], name=window.scalar_bar_title
                )
                for actor in window.plotter.renderer.actors.values():
                    mapper = actor.GetMapper()
                    if mapper is not None and hasattr(mapper, "SetScalarRange"):
                        mapper.SetScalarRange(smin, smax)
            except Exception:
                pass

        # Signal mesh modification
        mesh.Modified()

        # Save camera position
        try:
            window.saved_camera_position = window.plotter.camera_position
        except Exception:
            pass

        # Update wireframe
        self._update_wireframe(window)

    def _grow_points_buffer(
        self,
        window: MetricWindow,
        scalar_field: ScalarFieldData,
        new_size: int,
    ) -> None:
        """Grow the points buffer to accommodate more points.

        This is the only time we remove/re-add the actor for POINTS mode.
        It should be rare after initial warmup.
        """
        import pyvista as pv

        # Save camera
        camera_position = None
        try:
            camera_position = window.plotter.camera_position
        except Exception:
            pass
        if camera_position is None:
            camera_position = window.saved_camera_position

        # Remove old mesh
        try:
            window.plotter.remove_actor("metric_mesh")
        except Exception:
            pass

        # Create new larger buffer
        n_active = len(scalar_field.positions)
        positions = np.zeros((new_size, 3), dtype=np.float32)
        scalars = np.full(new_size, np.nan, dtype=np.float32)

        # Fill active points
        if n_active > 0:
            positions[:n_active] = scalar_field.positions
            scalars[:n_active] = scalar_field.scalars

        # Create mesh
        new_mesh = pv.PolyData(positions)
        new_mesh.point_data[scalar_field.field_name] = scalars
        window.mesh = new_mesh
        window._points_buffer_size = new_size
        window._active_points = n_active

        # Compute clim
        if window.clim is not None:
            actual_clim = window.clim
        elif n_active > 0:
            smin = float(np.nanmin(scalar_field.scalars))
            smax = float(np.nanmax(scalar_field.scalars))
            if smin == smax:
                smax = smin + 1e-6
            actual_clim = (smin, smax)
        else:
            actual_clim = (0.0, 1.0)

        # Add mesh with NaN handling and scalar bar
        bar_title = window.scalar_bar_title
        window.plotter.add_mesh(
            new_mesh,
            scalars=scalar_field.field_name,
            cmap=window.cmap,
            clim=actual_clim,
            point_size=5.0,
            render_points_as_spheres=True,
            show_scalar_bar=True,
            scalar_bar_args={"title": bar_title},
            reset_camera=False,
            name="metric_mesh",
            nan_opacity=0.0,  # Hide NaN points
        )

        # Restore camera
        if camera_position is not None:
            try:
                window.plotter.camera_position = camera_position
                window.saved_camera_position = camera_position
            except Exception:
                pass

        # Update wireframe
        self._update_wireframe(window)

    def _update_wireframe(self, window: MetricWindow) -> None:
        """Update wireframe positions in-place."""
        if window.wireframe_sources and window.wireframe_mesh is not None:
            try:
                all_verts = []
                for source in window.wireframe_sources:
                    verts, _ = source.get_wireframe_geometry()
                    if len(verts) > 0:
                        all_verts.append(verts)
                if all_verts:
                    combined_verts = np.vstack(all_verts)
                    if len(combined_verts) == window.wireframe_mesh.n_points:
                        window.wireframe_mesh.points[:] = combined_verts
                        window.wireframe_mesh.Modified()
            except Exception:
                pass

        window.plotter.update()

    def set_background_color(self, color: tuple[float, float, float]) -> None:
        """Set background color for all metric windows.

        Args:
            color: RGB color tuple (0-1 range).
        """
        self._background = color
        for window in self.windows:
            try:
                window.plotter.set_background(color)
                window.plotter.update()
            except Exception:
                pass

    def set_colormap(
        self,
        cmap: str,
        window_index: Optional[int] = None,
        inverted: bool = False,
    ) -> None:
        """Set colormap for metric windows.

        Args:
            cmap: Colormap name (e.g., 'viridis', 'plasma', 'coolwarm').
            window_index: Index of specific window to update, or None for all.
            inverted: If True, invert the colormap by appending '_r' suffix.
        """
        import logging

        import pyvista as pv

        logger = logging.getLogger(__name__)

        if window_index is not None:
            if 0 <= window_index < len(self.windows):
                windows = [self.windows[window_index]]
            else:
                return
        else:
            windows = self.windows

        for window in windows:
            try:
                # Store base colormap name (without _r suffix) and inversion state
                base_cmap = cmap.rstrip("_r") if cmap.endswith("_r") else cmap
                window.cmap = base_cmap
                window.inverted = inverted

                # Apply inversion by appending _r suffix
                effective_cmap = f"{base_cmap}_r" if inverted else base_cmap
                logger.debug(
                    "Setting colormap for '%s': %s (inverted=%s)",
                    window.title,
                    effective_cmap,
                    inverted,
                )

                # Create new lookup table with the colormap
                lut = pv.LookupTable(cmap=effective_cmap)
                if window.clim is not None:
                    lut.scalar_range = window.clim

                # Update the mesh actor's mapper
                actor = window.plotter.renderer.GetActors()
                actor.InitTraversal()
                for _ in range(actor.GetNumberOfItems()):
                    act = actor.GetNextActor()
                    if act is not None:
                        mapper = act.GetMapper()
                        if mapper is not None:
                            mapper.SetLookupTable(lut)
                            mapper.Modified()

                # Update the scalar bar's lookup table
                scalar_bar = window.plotter.scalar_bar
                if scalar_bar is not None:
                    scalar_bar.SetLookupTable(lut)
                    scalar_bar.Modified()

                window.plotter.update()
            except Exception as e:
                logger.debug("Colormap update failed for '%s': %s", window.title, e)

    def set_scalar_bar_text_color(self, color: tuple[float, float, float]) -> None:
        """Set text color for scalar bars in all metric windows.

        Args:
            color: RGB color tuple (0-1 range).
        """
        self._scalar_bar_text_color = color
        for window in self.windows:
            try:
                # Access the scalar bar actor and update text properties
                scalar_bar = window.plotter.scalar_bar
                if scalar_bar is not None:
                    # Set title text color
                    title_prop = scalar_bar.GetTitleTextProperty()
                    if title_prop is not None:
                        title_prop.SetColor(color)
                    # Set label text color
                    label_prop = scalar_bar.GetLabelTextProperty()
                    if label_prop is not None:
                        label_prop.SetColor(color)
                    scalar_bar.Modified()
                window.plotter.update()
            except Exception:
                pass  # Silently ignore text color update failures

    @property
    def background_color(self) -> tuple[float, float, float]:
        """Get current background color."""
        return self._background

    @property
    def scalar_bar_text_color(self) -> tuple[float, float, float]:
        """Get current scalar bar text color."""
        return getattr(self, "_scalar_bar_text_color", (0.0, 0.0, 0.0))

    def get_colormap_settings(self) -> list[tuple[str, bool]]:
        """Get colormap settings for all windows.

        Returns:
            List of (colormap_name, inverted) tuples, one per window.
        """
        return [(window.cmap, window.inverted) for window in self.windows]

    def get_clim_settings(self) -> list[Optional[tuple[float, float]]]:
        """Get clim settings for all windows.

        Returns:
            List of clim tuples (min, max), or None if auto-scaling.
        """
        return [window.clim for window in self.windows]

    def set_clim(
        self,
        clim: Optional[tuple[float, float]],
        window_index: Optional[int] = None,
    ) -> None:
        """Set color limits for metric windows.

        Args:
            clim: Color limits (min, max), or None for auto-scaling.
            window_index: Index of specific window to update, or None for all.
        """
        import logging

        logger = logging.getLogger(__name__)

        if window_index is not None:
            # Update single window
            if 0 <= window_index < len(self.windows):
                self._apply_clim(self.windows[window_index], clim, logger)
        else:
            # Update all windows
            for window in self.windows:
                self._apply_clim(window, clim, logger)

    def _apply_clim(
        self,
        window: MetricWindow,
        clim: Optional[tuple[float, float]],
        logger: Any,
    ) -> None:
        """Apply clim to a single window.

        Args:
            window: MetricWindow to update.
            clim: Color limits (min, max), or None for auto-scaling.
            logger: Logger instance.
        """
        import pyvista as pv

        try:
            window.clim = clim
            logger.debug(
                "Setting clim for '%s': %s",
                window.title,
                clim if clim else "auto",
            )

            if clim is not None:
                actual_clim = clim
            else:
                # Auto-scale from current mesh data
                scalars = window.mesh.active_scalars
                if scalars is not None and len(scalars) > 0:
                    actual_clim = (float(np.min(scalars)), float(np.max(scalars)))
                else:
                    actual_clim = (0.0, 1.0)

            # Create lookup table with current colormap and new clim
            effective_cmap = f"{window.cmap}_r" if window.inverted else window.cmap
            lut = pv.LookupTable(cmap=effective_cmap)
            lut.scalar_range = actual_clim

            # Update mesh actor mappers
            actor = window.plotter.renderer.GetActors()
            actor.InitTraversal()
            for _ in range(actor.GetNumberOfItems()):
                act = actor.GetNextActor()
                if act is not None:
                    mapper = act.GetMapper()
                    if mapper is not None:
                        mapper.SetLookupTable(lut)
                        mapper.SetScalarRange(actual_clim)
                        mapper.Modified()

            # Update scalar bar
            scalar_bar = window.plotter.scalar_bar
            if scalar_bar is not None:
                scalar_bar.SetLookupTable(lut)
                scalar_bar.Modified()

            window.plotter.update()
        except Exception as e:
            logger.debug("Clim update failed for '%s': %s", window.title, e)

    # Default font sizes for scalar bar (at default window size 800x450)
    DEFAULT_TITLE_FONT_SIZE = 30
    DEFAULT_LABEL_FONT_SIZE = 26
    DEFAULT_WINDOW_SIZE = (800, 450)

    def resize_windows(
        self, size: tuple[int, int], scale_fonts: bool = True, scale_edges: bool = True
    ) -> None:
        """Resize all metric windows to specified size.

        Useful for temporarily increasing resolution during video export.
        Optionally scales scalar bar font sizes and edge line widths proportionally.

        Args:
            size: New window size (width, height) in pixels.
            scale_fonts: If True, scale scalar bar fonts proportionally.
            scale_edges: If True, scale edge line widths proportionally.
        """
        # Calculate scale factor based on height ratio (used for fonts and edges)
        scale_factor = size[1] / self.DEFAULT_WINDOW_SIZE[1]

        for window in self.windows:
            try:
                window.plotter.window_size = size
                window.plotter.render()
            except Exception:
                pass

        # Scale fonts proportionally if requested
        if scale_fonts:
            # Include user's font_scale to ensure it's applied during export
            title_size = int(
                self.DEFAULT_TITLE_FONT_SIZE * scale_factor * self._font_scale
            )
            label_size = int(
                self.DEFAULT_LABEL_FONT_SIZE * scale_factor * self._font_scale
            )
            self.set_scalar_bar_font_sizes(title_size, label_size)

        # Scale edge line widths proportionally if requested
        # Linear scaling based on resolution ratio (no extra multiplier)
        if scale_edges:
            self.set_edge_line_width_scale(scale_factor)

    def set_scalar_bar_font_sizes(self, title_size: int, label_size: int) -> None:
        """Set font sizes for scalar bars in all metric windows.

        Args:
            title_size: Font size for scalar bar title.
            label_size: Font size for scalar bar labels.
        """
        for window in self.windows:
            try:
                scalar_bar = window.plotter.scalar_bar
                if scalar_bar is not None:
                    # Set title font size and bold
                    title_prop = scalar_bar.GetTitleTextProperty()
                    if title_prop is not None:
                        title_prop.SetFontSize(title_size)
                        title_prop.BoldOn()
                    # Set label font size and bold
                    label_prop = scalar_bar.GetLabelTextProperty()
                    if label_prop is not None:
                        label_prop.SetFontSize(label_size)
                        label_prop.BoldOn()
                    scalar_bar.Modified()
                window.plotter.update()
            except Exception:
                pass

    # Default scalar bar dimensions (at font_scale=1.0)
    DEFAULT_SCALAR_BAR_HEIGHT = 0.6
    DEFAULT_SCALAR_BAR_WIDTH = 0.08

    def set_font_scale(self, scale: float) -> None:
        """Set font scale for scalar bars in all metric windows.

        Dynamically updates all existing windows with the new scale factor.
        Also scales the scalar bar dimensions proportionally.

        Args:
            scale: Font scale factor (1.0 = default size, >1 = larger, <1 = smaller).
        """
        self._font_scale = scale
        title_size = int(self.DEFAULT_TITLE_FONT_SIZE * scale)
        label_size = int(self.DEFAULT_LABEL_FONT_SIZE * scale)
        self.set_scalar_bar_font_sizes(title_size, label_size)

        # Scale scalar bar dimensions
        self._scale_scalar_bars(scale)

    def _scale_scalar_bars(self, scale: float) -> None:
        """Scale scalar bar dimensions for all metric windows.

        Args:
            scale: Scale factor (1.0 = default size).
        """
        # Calculate scaled dimensions
        # Height scales linearly, width scales more conservatively
        scaled_height = min(0.9, self.DEFAULT_SCALAR_BAR_HEIGHT * scale)
        scaled_width = min(0.15, self.DEFAULT_SCALAR_BAR_WIDTH * scale)

        # Calculate position_y to keep bar at bottom and prevent going out of top
        # Default position_y is 0.15, bar grows upward from there
        # When bar is taller, we need to lower position_y to keep it in bounds
        # Total vertical space used = position_y + scaled_height
        # Keep some margin at top (0.05) for the title
        max_top = 0.95  # Leave 5% margin at top for title
        default_position_y = 0.15
        # If bar would exceed top, shift it down
        if default_position_y + scaled_height > max_top:
            position_y = max(0.02, max_top - scaled_height)  # Don't go below 2%
        else:
            position_y = default_position_y

        for window in self.windows:
            try:
                scalar_bar = window.plotter.scalar_bar
                if scalar_bar is not None:
                    # VTK scalar bar uses position and size in normalized viewport coords
                    # Height is the bar length, width is the bar thickness
                    scalar_bar.SetHeight(scaled_height)
                    scalar_bar.SetWidth(scaled_width)
                    # Adjust vertical position to keep bar in window
                    pos = scalar_bar.GetPosition()
                    scalar_bar.SetPosition(pos[0], position_y)
                    scalar_bar.Modified()
                window.plotter.update()
            except Exception:
                pass

    @property
    def font_scale(self) -> float:
        """Get current font scale factor."""
        return self._font_scale

    @property
    def edge_line_width_scale(self) -> float:
        """Get current edge line width scale factor."""
        return self._edge_line_width_scale

    def set_edge_line_width_scale(self, scale: float) -> None:
        """Set scale factor for edge line widths in EDGES field type metrics.

        This affects edge_strain and edge_stress visualizations.
        Updates the VTK actor's line width property immediately.

        Args:
            scale: Scale factor (1.0 = default, >1 = thicker, <1 = thinner).
        """
        self._edge_line_width_scale = scale
        # Update line width for EDGES type windows
        for window in self.windows:
            if window._field_type == ScalarFieldType.EDGES:
                new_line_width = 6.0 * scale
                window.edge_line_width = new_line_width
                # Directly update the VTK actor's line width property
                try:
                    for actor in window.plotter.renderer.actors.values():
                        prop = actor.GetProperty()
                        if prop is not None and hasattr(prop, "SetLineWidth"):
                            prop.SetLineWidth(new_line_width)
                            prop.Modified()
                    window.plotter.render()
                except Exception:
                    pass

    def get_window_size(self) -> tuple[int, int]:
        """Get current window size (from first window or default)."""
        if self.windows:
            try:
                return tuple(self.windows[0].plotter.window_size)  # type: ignore
            except Exception:
                pass
        return self._window_size

    def close(self) -> None:
        """Close all windows and clean up resources."""
        self._closed = True

        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

        for window in self.windows:
            try:
                window.plotter.close()
            except Exception:
                pass  # Ignore errors during cleanup

        self.windows.clear()

    def __enter__(self) -> "MetricViewer":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()

    def export_video(
        self,
        output_path: str | Path,
        frame_generator: Callable[[], Iterator[None]],
        mujoco_renderer: Optional["mujoco.Renderer"] = None,
        fps: int = 30,
        include_mujoco: bool = True,
    ) -> None:
        """Export synchronized video of all metric windows.

        Iterates through frames, captures screenshots from each window,
        stitches them horizontally, and writes to video file.

        Args:
            output_path: Output video path (.mp4, .gif).
            frame_generator: Callable returning iterator that advances
                simulation/playback and yields after each frame.
            mujoco_renderer: Optional MuJoCo Renderer for including
                MuJoCo scene in video. If None, only metrics shown.
            fps: Output video frame rate.
            include_mujoco: Whether to include MuJoCo render (requires renderer).
        """
        import imageio

        output_path = Path(output_path)
        writer = imageio.get_writer(
            str(output_path),
            fps=fps,
            format="FFMPEG" if output_path.suffix == ".mp4" else None,
        )

        try:
            for _ in frame_generator():
                # Update metrics
                self.update()

                # Capture metric screenshots
                frames = []

                # Add MuJoCo render if available
                if include_mujoco and mujoco_renderer is not None:
                    mujoco_frame = mujoco_renderer.render()
                    frames.append(mujoco_frame)

                # Capture each metric window
                for window in self.windows:
                    # Get screenshot as numpy array
                    img = window.plotter.screenshot(return_img=True)
                    frames.append(img)

                # Stitch horizontally
                if frames:
                    # Ensure all frames have same height
                    max_height = max(f.shape[0] for f in frames)
                    padded = []
                    for f in frames:
                        if f.shape[0] < max_height:
                            pad = (
                                np.ones(
                                    (max_height - f.shape[0], f.shape[1], f.shape[2]),
                                    dtype=f.dtype,
                                )
                                * 255
                            )
                            f = np.vstack([f, pad])
                        padded.append(f)

                    combined = np.hstack(padded)
                    writer.append_data(combined)

        finally:
            writer.close()

    @property
    def is_open(self) -> bool:
        """Check if viewer is still open and has windows."""
        return not self._closed and len(self.windows) > 0

    @property
    def any_window_closed(self) -> bool:
        """Check if any metric window was closed by the user.

        Uses Qt isVisible() check which is more reliable than
        the destroyed signal (which fires too late).

        Returns:
            True if any window was closed, False otherwise.
        """
        if self._any_window_closed:
            return True
        # Check visibility of all windows
        for window in self.windows:
            try:
                if not window.plotter.app_window.isVisible():
                    self._any_window_closed = True
                    return True
            except (AttributeError, RuntimeError):
                # Window may have been destroyed
                self._any_window_closed = True
                return True
        return False

    def hide_windows(self) -> None:
        """Hide all metric windows (used during export)."""
        for window in self.windows:
            try:
                window.plotter.app_window.hide()
            except (AttributeError, RuntimeError):
                pass

    def show_windows(self) -> None:
        """Show all metric windows (restore after export)."""
        for window in self.windows:
            try:
                window.plotter.app_window.show()
            except (AttributeError, RuntimeError):
                pass

    def save_camera_views(self, filepath: Union[str, Path]) -> None:
        """Save camera positions and colormap settings for all metric windows to a JSON file.

        Args:
            filepath: Path to save the camera views JSON file.

        Raises:
            IOError: If file cannot be written.
        """
        import json
        import logging

        logger = logging.getLogger(__name__)

        views: dict[str, Any] = {}
        for i, window in enumerate(self.windows):
            try:
                camera_pos = window.plotter.camera_position
                # Convert to serializable format
                # camera_position is typically:
                # ((position), (focal_point), (view_up))
                if camera_pos is not None:
                    views[window.title or f"window_{i}"] = {
                        "position": list(camera_pos[0]),
                        "focal_point": list(camera_pos[1]),
                        "view_up": list(camera_pos[2]),
                        # Include colormap settings for persistence
                        "colormap": window.cmap,
                        "colormap_inverted": window.inverted,
                        # Include clim settings for persistence
                        "clim": list(window.clim) if window.clim is not None else None,
                    }
            except (AttributeError, RuntimeError):
                pass

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(views, f, indent=2)
        logger.debug("Saved camera views and colormap settings to %s", filepath)

    def load_camera_views(self, filepath: Union[str, Path]) -> bool:
        """Load and apply camera positions and colormap settings from a JSON file.

        Matches windows by title (or window_N as fallback).
        Camera positions and colormap settings are applied to all matching windows.

        Args:
            filepath: Path to the camera views JSON file.

        Returns:
            True if at least one camera view was loaded successfully.

        Raises:
            FileNotFoundError: If file does not exist.
            json.JSONDecodeError: If file is not valid JSON.
        """
        import json
        import logging

        logger = logging.getLogger(__name__)

        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Camera view file not found: {filepath}")

        with open(filepath) as f:
            views: dict[str, Any] = json.load(f)

        loaded_any = False
        for i, window in enumerate(self.windows):
            # Try matching by title first, then by fallback name
            key = window.title or f"window_{i}"
            fallback_key = f"window_{i}"

            view_data = views.get(key) or views.get(fallback_key)
            if view_data is not None:
                try:
                    # Apply camera position
                    camera_pos = (
                        tuple(view_data["position"]),
                        tuple(view_data["focal_point"]),
                        tuple(view_data["view_up"]),
                    )
                    window.plotter.camera_position = camera_pos
                    window.saved_camera_position = camera_pos
                    window.plotter.render()
                    loaded_any = True

                    # Apply colormap settings if present
                    if "colormap" in view_data:
                        cmap = view_data["colormap"]
                        inverted = view_data.get("colormap_inverted", False)
                        self.set_colormap(cmap, window_index=i, inverted=inverted)
                        logger.debug(
                            "Loaded colormap for '%s': %s (inverted=%s)",
                            key,
                            cmap,
                            inverted,
                        )

                    # Apply clim settings if present
                    if "clim" in view_data:
                        clim_data = view_data["clim"]
                        clim = tuple(clim_data) if clim_data is not None else None
                        self.set_clim(clim, window_index=i)
                        logger.debug(
                            "Loaded clim for '%s': %s",
                            key,
                            clim,
                        )
                except (KeyError, TypeError, AttributeError, RuntimeError) as e:
                    logger.debug("Failed to load view for '%s': %s", key, e)

        return loaded_any

    def get_camera_views(self) -> dict[str, Any]:
        """Get current camera positions and colormap settings for all windows.

        Returns:
            Dictionary mapping window titles to camera position and colormap data.
        """
        views: dict[str, Any] = {}
        for i, window in enumerate(self.windows):
            try:
                camera_pos = window.plotter.camera_position
                if camera_pos is not None:
                    views[window.title or f"window_{i}"] = {
                        "position": list(camera_pos[0]),
                        "focal_point": list(camera_pos[1]),
                        "view_up": list(camera_pos[2]),
                        "colormap": window.cmap,
                        "colormap_inverted": window.inverted,
                        "clim": list(window.clim) if window.clim is not None else None,
                    }
            except (AttributeError, RuntimeError):
                pass
        return views

    def set_camera_views(self, views: dict[str, Any]) -> bool:
        """Set camera positions and colormap settings for all windows from a dictionary.

        Args:
            views: Dictionary mapping window titles to camera position and colormap data.

        Returns:
            True if at least one camera view was set successfully.
        """
        import logging

        logger = logging.getLogger(__name__)

        loaded_any = False
        for i, window in enumerate(self.windows):
            key = window.title or f"window_{i}"
            fallback_key = f"window_{i}"

            view_data = views.get(key) or views.get(fallback_key)
            if view_data is not None:
                try:
                    # Apply camera position
                    camera_pos = (
                        tuple(view_data["position"]),
                        tuple(view_data["focal_point"]),
                        tuple(view_data["view_up"]),
                    )
                    window.plotter.camera_position = camera_pos
                    window.saved_camera_position = camera_pos
                    window.plotter.render()
                    loaded_any = True

                    # Apply colormap settings if present
                    if "colormap" in view_data:
                        cmap = view_data["colormap"]
                        inverted = view_data.get("colormap_inverted", False)
                        self.set_colormap(cmap, window_index=i, inverted=inverted)
                        logger.debug(
                            "Applied colormap for '%s': %s (inverted=%s)",
                            key,
                            cmap,
                            inverted,
                        )

                    # Apply clim settings if present
                    if "clim" in view_data:
                        clim_data = view_data["clim"]
                        clim = tuple(clim_data) if clim_data is not None else None
                        self.set_clim(clim, window_index=i)
                        logger.debug(
                            "Applied clim for '%s': %s",
                            key,
                            clim,
                        )
                except (KeyError, TypeError, AttributeError, RuntimeError) as e:
                    logger.debug("Failed to set view for '%s': %s", key, e)

        return loaded_any

    def get_metric_titles(self) -> list[str]:
        """Get list of metric window titles.

        Returns:
            List of window titles in order.
        """
        return [window.title or f"window_{i}" for i, window in enumerate(self.windows)]

    def sync_views_from(self, source_title: str) -> bool:
        """Copy camera view from one metric window to all others.

        Args:
            source_title: Title of the source metric window to copy view from.

        Returns:
            True if views were synced successfully, False if source not found.
        """
        # Find source window
        source_camera = None
        for i, window in enumerate(self.windows):
            title = window.title or f"window_{i}"
            if title == source_title:
                try:
                    source_camera = window.plotter.camera_position
                except (AttributeError, RuntimeError):
                    pass
                break

        if source_camera is None:
            return False

        # Apply to all windows
        for window in self.windows:
            try:
                window.plotter.camera_position = source_camera
                window.saved_camera_position = source_camera
                window.plotter.render()
            except (AttributeError, RuntimeError):
                pass

        return True

    def _on_window_destroyed(self) -> None:
        """Callback when any metric window is destroyed/closed."""
        self._any_window_closed = True
