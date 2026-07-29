#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
"""
Flexcomp Mesh Visualization - Convenience Wrappers
==================================================

This module provides convenience functions for visualizing flexcomp
deformation. It wraps the generic MeshVisualizer with flexcomp-specific
setup.

For new code, prefer using:
    - FlexcompData for data access
    - VisualizableMetric for metric-based visualization
    - MeshVisualizer for rendering

Usage:
    # New recommended approach:
    from exoforge_evaluation.core.flexcomp_data import FlexcompData
    from exoforge_evaluation.metrics.deformation_metrics import (
        FlexcompDisplacementMetric,
    )
    from exoforge_evaluation.visualization.mesh_visualizer import MeshVisualizer

    flex_data = FlexcompData.from_name(model, data, "my_flexcomp")
    flex_data.reset_rest_positions()
    metric = FlexcompDisplacementMetric(flex_data)

    visualizer = MeshVisualizer(cmap="viridis")
    visualizer.plot(metric.get_scalar_field())

    # Legacy approach (still supported):
    from exoforge_evaluation.visualization.flexcomp_viz import (
        quick_show_displacement,
    )
    quick_show_displacement(model, data, "my_flexcomp")

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import mujoco
import numpy as np

from exoforge_evaluation.core.flexcomp_data import FlexcompData
from exoforge_evaluation.core.protocols import ScalarFieldData, ScalarFieldType
from exoforge_evaluation.visualization.mesh_visualizer import MeshVisualizer

# =============================================================================
# FlexcompVisualizer Class (Convenience Wrapper)
# =============================================================================


class FlexcompVisualizer:
    """Convenience class for flexcomp visualization.

    Wraps FlexcompData, FlexcompDisplacementMetric, and MeshVisualizer
    into a single easy-to-use interface.

    Example:
        viz = FlexcompVisualizer(model, data, "my_flexcomp")
        viz.show_displacement()
        viz.show_strain()
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        flexcomp_name: str,
        cmap: str = "viridis",
    ) -> None:
        """Initialize visualizer.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            flexcomp_name: Name of flexcomp to visualize.
            cmap: Default colormap.
        """
        self.flex_data = FlexcompData.from_name(model, data, flexcomp_name)
        self.cmap = cmap
        self._visualizer = MeshVisualizer(cmap=cmap)

    def show_displacement(
        self,
        clim: Optional[tuple[float, float]] = None,
        title: Optional[str] = None,
        save_path: Optional[str | Path] = None,
    ) -> None:
        """Show displacement visualization."""
        from exoforge_evaluation.metrics.deformation_metrics import (
            FlexcompDisplacementMetric,
        )

        metric = FlexcompDisplacementMetric(self.flex_data)
        field = metric.get_scalar_field()

        if clim:
            self._visualizer.clim = clim

        if save_path:
            self._visualizer.plot(field, save_path=save_path, show=False, title=title)
        else:
            self._visualizer.plot(field, show=True, title=title)

    def show_strain(
        self,
        clim: Optional[tuple[float, float]] = None,
        title: Optional[str] = None,
        save_path: Optional[str | Path] = None,
    ) -> None:
        """Show strain visualization."""
        from exoforge_evaluation.metrics.deformation_metrics import EdgeStrainMetric

        metric = EdgeStrainMetric(self.flex_data)
        field = metric.get_scalar_field()

        if clim:
            self._visualizer.clim = clim

        if save_path:
            self._visualizer.plot(field, save_path=save_path, show=False, title=title)
        else:
            self._visualizer.plot(field, show=True, title=title)


def create_flexcomp_displacement_visualizer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    flexcomp_name: str,
    cmap: str = "viridis",
) -> tuple[FlexcompData, MeshVisualizer]:
    """Create FlexcompData and MeshVisualizer for displacement visualization.

    Returns the FlexcompData and MeshVisualizer separately for more control.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        flexcomp_name: Name of flexcomp.
        cmap: Colormap name.

    Returns:
        Tuple of (FlexcompData, MeshVisualizer).

    Example:
        flex_data, viz = create_flexcomp_displacement_visualizer(
            model, data, "my_flexcomp"
        )
        flex_data.reset_rest_positions()
        # ... run simulation ...
        metric = FlexcompDisplacementMetric(flex_data)
        viz.plot(metric.get_scalar_field())
    """
    flex_data = FlexcompData.from_name(model, data, flexcomp_name)
    visualizer = MeshVisualizer(cmap=cmap)
    return flex_data, visualizer


# =============================================================================
# Quick Visualization Functions
# =============================================================================


def quick_show_displacement(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    flexcomp_name: str,
    cmap: str = "viridis",
    clim: Optional[tuple[float, float]] = None,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> None:
    """Quickly visualize flexcomp displacement field.

    Convenience function for quick displacement visualization without
    setting up FlexcompData and metrics manually.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        flexcomp_name: Name of flexcomp to visualize.
        cmap: Colormap name.
        clim: Color limits (min, max). If None, auto-computed.
        title: Optional title.
        save_path: If provided, saves screenshot instead of showing.

    Example:
        quick_show_displacement(model, data, "jaw_exo_mask_flexcomp")
    """
    # Import here to avoid circular imports
    from exoforge_evaluation.metrics.deformation_metrics import (
        FlexcompDisplacementMetric,
    )

    flex_data = FlexcompData.from_name(model, data, flexcomp_name)
    metric = FlexcompDisplacementMetric(flex_data)

    visualizer = MeshVisualizer(cmap=cmap, clim=clim)
    field = metric.get_scalar_field()

    if save_path:
        visualizer.plot(field, save_path=save_path, show=False, title=title)
    else:
        visualizer.plot(field, show=True, title=title)


def quick_show_strain(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    flexcomp_name: str,
    strain_type: str = "edge",
    cmap: str = "coolwarm",
    clim: Optional[tuple[float, float]] = None,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> None:
    """Quickly visualize flexcomp strain field.

    Convenience function for quick strain visualization.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        flexcomp_name: Name of flexcomp to visualize.
        strain_type: Type of strain ('edge' or 'element').
        cmap: Colormap name.
        clim: Color limits. If None, auto-computed.
        title: Optional title.
        save_path: If provided, saves screenshot instead of showing.

    Example:
        quick_show_strain(model, data, "my_flex", strain_type="element")
    """
    from exoforge_evaluation.metrics.deformation_metrics import (
        EdgeStrainMetric,
        ElementStrainMetric,
    )

    flex_data = FlexcompData.from_name(model, data, flexcomp_name)

    if strain_type == "edge":
        metric = EdgeStrainMetric(flex_data)
    elif strain_type == "element":
        metric = ElementStrainMetric(flex_data)
    else:
        raise ValueError(f"Unknown strain_type: {strain_type}")

    visualizer = MeshVisualizer(cmap=cmap, clim=clim)
    field = metric.get_scalar_field()

    if save_path:
        visualizer.plot(field, save_path=save_path, show=False, title=title)
    else:
        visualizer.plot(field, show=True, title=title)


def create_displacement_animation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    flexcomp_name: str,
    frame_generator: Iterator[None],
    output_path: str | Path,
    fps: int = 30,
    cmap: str = "viridis",
    fixed_clim: Optional[tuple[float, float]] = None,
) -> None:
    """Create displacement animation from simulation frames.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        flexcomp_name: Name of flexcomp.
        frame_generator: Iterator that advances simulation state.
            Should call mj_step() or similar for each iteration.
        output_path: Output file path (.gif or .mp4).
        fps: Frames per second.
        cmap: Colormap.
        fixed_clim: Fixed color limits across all frames.

    Example:
        def run_sim():
            for _ in range(100):
                mujoco.mj_step(model, data)
                yield

        create_displacement_animation(
            model, data, "my_flex",
            run_sim(),
            "displacement.gif",
            fps=30,
        )
    """
    from exoforge_evaluation.metrics.deformation_metrics import (
        FlexcompDisplacementMetric,
    )

    flex_data = FlexcompData.from_name(model, data, flexcomp_name)
    flex_data.reset_rest_positions()
    metric = FlexcompDisplacementMetric(flex_data)

    def scalar_field_generator() -> Iterator[ScalarFieldData]:
        for _ in frame_generator:
            yield metric.get_scalar_field()

    visualizer = MeshVisualizer(cmap=cmap)
    visualizer.create_animation(
        output_path,
        scalar_field_generator(),
        fps=fps,
        fixed_clim=fixed_clim,
    )


def visualize_comparison(
    fields: list[ScalarFieldData],
    titles: Optional[list[str]] = None,
    cmap: str = "viridis",
    save_path: Optional[str | Path] = None,
) -> None:
    """Side-by-side comparison of multiple scalar fields.

    Args:
        fields: List of ScalarFieldData to compare.
        titles: Optional list of subplot titles.
        cmap: Colormap name.
        save_path: If provided, saves screenshot instead of showing.

    Example:
        field1 = metric1.get_scalar_field()
        field2 = metric2.get_scalar_field()
        visualize_comparison([field1, field2], ["Before", "After"])
    """
    visualizer = MeshVisualizer(cmap=cmap)
    visualizer.plot_comparison(
        fields,
        titles=titles,
        save_path=save_path,
        show=save_path is None,
    )


# Export helper for building scalar field from raw data
def create_scalar_field(
    positions: np.ndarray,
    scalars: np.ndarray,
    faces: Optional[np.ndarray] = None,
    field_name: str = "values",
    units: str = "",
) -> ScalarFieldData:
    """Create ScalarFieldData from raw arrays.

    Convenience function for creating custom visualization data.

    Args:
        positions: (N, 3) vertex positions.
        scalars: (N,) scalar values per vertex.
        faces: Optional (F, 3) face connectivity for mesh mode.
            If None, uses point cloud mode.
        field_name: Name for the scalar field.
        units: Units string for display.

    Returns:
        ScalarFieldData ready for visualization.

    Example:
        field = create_scalar_field(
            positions=mesh_verts,
            scalars=my_values,
            faces=mesh_faces,
            field_name="pressure",
            units="Pa",
        )
        visualizer.plot(field)
    """
    field_type = ScalarFieldType.MESH if faces is not None else ScalarFieldType.POINTS
    return ScalarFieldData(
        positions=positions,
        scalars=scalars,
        field_type=field_type,
        field_name=field_name,
        units=units,
        faces=faces,
    )
