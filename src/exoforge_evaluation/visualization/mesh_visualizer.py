#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Generic Mesh Visualizer for Scalar Field Data
==============================================

Provides a unified visualization system for any metric implementing
the VisualizableMetric protocol. Supports both mesh-based and point-cloud
visualization modes.

Architecture:
    MeshVisualizer: Core visualizer class
        - Consumes ScalarFieldData from any VisualizableMetric
        - Supports MESH mode (surface with per-vertex scalars)
        - Supports CELLS mode (surface with per-cell/element scalars)
        - Supports POINTS mode (point cloud rendering, e.g., contact points)
        - Provides create_animation() for memory-efficient animation

Animation API:
    Uses iterator-based frame generation to avoid memory bloat:

        def frame_iterator():
            for step in range(n_steps):
                mujoco.mj_step(model, data)
                yield metric.get_scalar_field()

        visualizer.create_animation("output.gif", frame_iterator())

Usage:
    from exoforge_evaluation.visualization.mesh_visualizer import MeshVisualizer
    from exoforge_evaluation.core.protocols import VisualizableMetric

    # Any metric implementing VisualizableMetric
    metric: VisualizableMetric = ...

    # Create visualizer
    visualizer = MeshVisualizer()

    # Single frame
    field = metric.get_scalar_field()
    visualizer.plot(field)

    # Or render to file
    visualizer.plot(field, save_path="strain_heatmap.png")

    # Animation with iterator
    def frames():
        for _ in range(100):
            mujoco.mj_step(model, data)
            yield metric.get_scalar_field()

    visualizer.create_animation("animation.gif", frames(), fps=30)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from exoforge_evaluation.core.protocols import ScalarFieldData, ScalarFieldType


def _build_pyvista_faces(faces: np.ndarray) -> np.ndarray:
    """Convert (F, 3) face array to PyVista format.

    PyVista expects: [n_verts, v0, v1, v2, n_verts, v0, v1, v2, ...]

    Args:
        faces: (F, 3) face connectivity array.

    Returns:
        Flattened array in PyVista format.
    """
    n_faces = len(faces)
    faces_pv = np.zeros((n_faces, 4), dtype=np.int64)
    faces_pv[:, 0] = 3  # Triangle = 3 vertices
    faces_pv[:, 1:] = faces
    return faces_pv.ravel()


class MeshVisualizer:
    """Generic visualizer for scalar field data.

    Renders ScalarFieldData from any VisualizableMetric as either:
        - Surface mesh with per-vertex scalar coloring (MESH mode)
        - Point cloud with scalar coloring (POINTS mode)

    Attributes:
        cmap: Colormap name for scalar visualization.
        clim: Color limits (min, max). If None, auto-computed.
        window_size: Size of visualization window.
        background: Background color RGB.

    Example:
        visualizer = MeshVisualizer(cmap="coolwarm", clim=(0, 10))
        field = metric.get_scalar_field()
        visualizer.plot(field, save_path="output.png")
    """

    def __init__(
        self,
        cmap: str = "coolwarm",
        clim: Optional[tuple[float, float]] = None,
        window_size: tuple[int, int] = (1024, 768),
        background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ):
        """Initialize mesh visualizer.

        Args:
            cmap: Colormap name (e.g., 'coolwarm', 'viridis', 'jet').
            clim: Fixed color limits. If None, auto-computed per frame.
            window_size: Window dimensions (width, height).
            background: Background RGB values (0-1 range).
        """
        self.cmap = cmap
        self.clim = clim
        self.window_size = list(window_size)
        self.background = background

    def _create_mesh(
        self,
        field: ScalarFieldData,
    ) -> Any:
        """Create PyVista mesh from scalar field data.

        Args:
            field: Scalar field data from VisualizableMetric.

        Returns:
            PyVista PolyData or PointSet object.
        """
        import pyvista as pv

        if field.field_type == ScalarFieldType.MESH:
            if field.faces is None:
                raise ValueError("MESH mode requires faces in ScalarFieldData")

            # Build PyVista mesh with per-vertex scalars
            faces_pv = _build_pyvista_faces(field.faces)
            mesh = pv.PolyData(field.positions, faces_pv)
            mesh.point_data[field.field_name] = field.scalars

        elif field.field_type == ScalarFieldType.CELLS:
            if field.faces is None:
                raise ValueError("CELLS mode requires faces in ScalarFieldData")

            # Build PyVista mesh with per-cell scalars
            faces_pv = _build_pyvista_faces(field.faces)
            mesh = pv.PolyData(field.positions, faces_pv)
            mesh.cell_data[field.field_name] = field.scalars

        elif field.field_type == ScalarFieldType.EDGES:
            if field.edges is None:
                raise ValueError("EDGES mode requires edges in ScalarFieldData")

            # Build edge segments as line cells
            # PyVista line format: [2, v0, v1, 2, v2, v3, ...]
            n_edges = len(field.edges)
            lines = np.zeros((n_edges, 3), dtype=np.int64)
            lines[:, 0] = 2  # Line = 2 vertices
            lines[:, 1:] = field.edges
            mesh = pv.PolyData(field.positions, lines=lines.ravel())
            mesh.cell_data[field.field_name] = field.scalars

        elif field.field_type == ScalarFieldType.POINTS:
            # Point cloud mode
            mesh = pv.PolyData(field.positions)
            mesh.point_data[field.field_name] = field.scalars

        else:
            raise ValueError(f"Unknown field type: {field.field_type}")

        return mesh

    def _get_clim(self, field: ScalarFieldData) -> tuple[float, float]:
        """Get color limits for field.

        Args:
            field: Scalar field data.

        Returns:
            (min, max) color limits.
        """
        if self.clim is not None:
            return self.clim
        return float(np.min(field.scalars)), float(np.max(field.scalars))

    def plot(
        self,
        field: ScalarFieldData,
        save_path: Optional[str | Path] = None,
        show: bool = True,
        title: Optional[str] = None,
        scalar_bar_title: Optional[str] = None,
    ) -> None:
        """Render scalar field visualization.

        Args:
            field: Scalar field data from VisualizableMetric.
            save_path: Optional path to save screenshot.
            show: Whether to display interactive window.
            title: Optional window title.
            scalar_bar_title: Title for color bar. Defaults to field name.
        """
        import pyvista as pv

        mesh = self._create_mesh(field)
        clim = self._get_clim(field)

        plotter = pv.Plotter(
            window_size=self.window_size,
            off_screen=not show,
        )
        plotter.set_background(self.background)  # type: ignore[arg-type]

        bar_title = scalar_bar_title or f"{field.field_name} ({field.units})"

        if field.field_type in (ScalarFieldType.MESH, ScalarFieldType.CELLS):
            plotter.add_mesh(
                mesh,
                scalars=field.field_name,
                cmap=self.cmap,
                clim=clim,
                scalar_bar_args={"title": bar_title},
                show_edges=False,
            )
        elif field.field_type == ScalarFieldType.EDGES:
            plotter.add_mesh(
                mesh,
                scalars=field.field_name,
                cmap=self.cmap,
                clim=clim,
                line_width=2.0,
                render_lines_as_tubes=True,
                scalar_bar_args={"title": bar_title},
            )
        elif field.field_type == ScalarFieldType.POINTS:
            plotter.add_mesh(
                mesh,
                scalars=field.field_name,
                cmap=self.cmap,
                clim=clim,
                point_size=5.0,
                render_points_as_spheres=True,
                scalar_bar_args={"title": bar_title},
            )

        if title:
            plotter.add_title(title)

        if save_path:
            plotter.screenshot(str(save_path))

        if show:
            plotter.show()
        else:
            plotter.close()

    def create_animation(
        self,
        output_path: str | Path,
        frames: Iterator[ScalarFieldData],
        fps: int = 30,
        fixed_clim: Optional[tuple[float, float]] = None,
    ) -> None:
        """Create animation from iterator of scalar fields.

        Uses iterator-based frame generation for memory efficiency.
        Each frame is rendered immediately without storing all frames.

        Args:
            output_path: Output file path (supports .gif, .mp4).
            frames: Iterator yielding ScalarFieldData per frame.
            fps: Frames per second.
            fixed_clim: Fixed color limits across all frames. If None,
                       uses first frame limits.

        Example:
            def generate_frames():
                for step in range(100):
                    mujoco.mj_step(model, data)
                    yield metric.get_scalar_field()

            visualizer.create_animation("anim.gif", generate_frames(), fps=30)
        """
        import pyvista as pv

        output_path = Path(output_path)

        plotter = pv.Plotter(
            window_size=self.window_size,
            off_screen=True,
        )
        plotter.set_background(self.background)  # type: ignore[arg-type]

        # Open movie file
        if output_path.suffix == ".gif":
            plotter.open_gif(str(output_path))
        else:
            plotter.open_movie(str(output_path), framerate=fps)

        first_frame = True
        clim = fixed_clim or self.clim
        mesh_actor: Any = None
        field_name: Optional[str] = None

        for field in frames:
            if first_frame:
                # Initialize mesh and camera
                mesh = self._create_mesh(field)
                field_name = field.field_name

                if clim is None:
                    clim = self._get_clim(field)

                bar_title = f"{field.field_name} ({field.units})"

                if field.field_type in (ScalarFieldType.MESH, ScalarFieldType.CELLS):
                    mesh_actor = plotter.add_mesh(
                        mesh,
                        scalars=field.field_name,
                        cmap=self.cmap,
                        clim=clim,
                        scalar_bar_args={"title": bar_title},
                        show_edges=False,
                    )
                elif field.field_type == ScalarFieldType.EDGES:
                    mesh_actor = plotter.add_mesh(
                        mesh,
                        scalars=field.field_name,
                        cmap=self.cmap,
                        clim=clim,
                        line_width=2.0,
                        render_lines_as_tubes=True,
                        scalar_bar_args={"title": bar_title},
                    )
                elif field.field_type == ScalarFieldType.POINTS:
                    mesh_actor = plotter.add_mesh(
                        mesh,
                        scalars=field.field_name,
                        cmap=self.cmap,
                        clim=clim,
                        point_size=5.0,
                        render_points_as_spheres=True,
                        scalar_bar_args={"title": bar_title},
                    )

                first_frame = False

            else:
                # Update existing mesh
                # Note: For PyVista, we need to update points and scalars
                mesh = self._create_mesh(field)
                plotter.remove_actor(mesh_actor)

                if field.field_type in (ScalarFieldType.MESH, ScalarFieldType.CELLS):
                    mesh_actor = plotter.add_mesh(
                        mesh,
                        scalars=field_name,
                        cmap=self.cmap,
                        clim=clim,
                        show_edges=False,
                        show_scalar_bar=False,
                    )
                elif field.field_type == ScalarFieldType.EDGES:
                    mesh_actor = plotter.add_mesh(
                        mesh,
                        scalars=field_name,
                        cmap=self.cmap,
                        clim=clim,
                        line_width=2.0,
                        render_lines_as_tubes=True,
                        show_scalar_bar=False,
                    )
                elif field.field_type == ScalarFieldType.POINTS:
                    mesh_actor = plotter.add_mesh(
                        mesh,
                        scalars=field_name,
                        cmap=self.cmap,
                        clim=clim,
                        point_size=5.0,
                        render_points_as_spheres=True,
                        show_scalar_bar=False,
                    )

            plotter.write_frame()

        plotter.close()

    def plot_comparison(
        self,
        fields: list[ScalarFieldData],
        titles: Optional[list[str]] = None,
        save_path: Optional[str | Path] = None,
        show: bool = True,
        shape: Optional[tuple[int, int]] = None,
    ) -> None:
        """Plot multiple scalar fields side-by-side for comparison.

        Args:
            fields: List of ScalarFieldData to compare.
            titles: Optional list of subplot titles.
            save_path: Optional path to save screenshot.
            show: Whether to display interactive window.
            shape: Subplot grid shape (rows, cols). If None, auto-computed.
        """
        import pyvista as pv

        n_fields = len(fields)
        if shape is None:
            cols = min(n_fields, 3)
            rows = (n_fields + cols - 1) // cols
            shape = (rows, cols)

        if titles is None:
            titles = [f.field_name for f in fields]

        window_size = [
            self.window_size[0] * shape[1] // 2,
            self.window_size[1] * shape[0] // 2,
        ]
        plotter = pv.Plotter(
            shape=shape,
            window_size=window_size,
            off_screen=not show,
        )

        for i, (field, title) in enumerate(zip(fields, titles)):
            row, col = divmod(i, shape[1])
            plotter.subplot(row, col)
            plotter.set_background(self.background)  # type: ignore[arg-type]

            mesh = self._create_mesh(field)
            clim = self._get_clim(field)
            bar_title = f"{field.field_name} ({field.units})"

            if field.field_type in (ScalarFieldType.MESH, ScalarFieldType.CELLS):
                plotter.add_mesh(
                    mesh,
                    scalars=field.field_name,
                    cmap=self.cmap,
                    clim=clim,
                    scalar_bar_args={"title": bar_title},
                    show_edges=False,
                )
            elif field.field_type == ScalarFieldType.EDGES:
                plotter.add_mesh(
                    mesh,
                    scalars=field.field_name,
                    cmap=self.cmap,
                    clim=clim,
                    line_width=2.0,
                    render_lines_as_tubes=True,
                    scalar_bar_args={"title": bar_title},
                )
            elif field.field_type == ScalarFieldType.POINTS:
                plotter.add_mesh(
                    mesh,
                    scalars=field.field_name,
                    cmap=self.cmap,
                    clim=clim,
                    point_size=5.0,
                    render_points_as_spheres=True,
                    scalar_bar_args={"title": bar_title},
                )

            plotter.add_title(title)

        plotter.link_views()

        if save_path:
            plotter.screenshot(str(save_path))

        if show:
            plotter.show()
        else:
            plotter.close()
