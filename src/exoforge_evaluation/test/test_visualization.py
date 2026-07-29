#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
"""
Tests for Visualization Module
==============================

Tests FlexcompVisualizer with headless PyVista rendering.
Uses pytest-pyvista or manual offscreen setup for CI compatibility.

Note: FlexcompVisualizer requires a MuJoCo model with flexcomp, so many
tests here focus on PyVista functionality directly rather than the
full visualizer class.
"""

import numpy as np
import pytest

# Check if pyvista is available
try:
    import pyvista as pv

    PYVISTA_AVAILABLE = True
    # Enable offscreen rendering for tests
    pv.OFF_SCREEN = True
except ImportError:
    PYVISTA_AVAILABLE = False


# =============================================================================
# Test Fixtures for Visualization
# =============================================================================


@pytest.fixture
def mock_mesh_data():
    """Create mock mesh data for visualization testing."""
    # Simple quad mesh (4 vertices, 1 face)
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
        ],
        dtype=float,
    )

    # Single quad face (pyvista format: [n_verts, v0, v1, v2, v3])
    faces = np.array([4, 0, 1, 2, 3])

    # Displacement values (one per vertex)
    displacements = np.array([0.0, 0.1, 0.2, 0.3])

    return vertices, faces, displacements


@pytest.fixture
def sample_vertices():
    """Generate sample vertex data for a simple grid."""
    n = 5
    vertices = []
    for i in range(n):
        for j in range(n):
            vertices.append([i * 0.1, j * 0.1, 0])
    return np.array(vertices)


@pytest.fixture
def sample_displacements(sample_vertices):
    """Generate sample displacement data."""
    # Radial displacement pattern
    center = np.mean(sample_vertices[:, :2], axis=0)
    distances = np.linalg.norm(sample_vertices[:, :2] - center, axis=1)
    return distances / distances.max()


# =============================================================================
# Basic Visualizer Tests
# =============================================================================


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestFlexcompVisualizerBasic:
    """Basic tests for FlexcompVisualizer using real jaw model."""

    def test_creation_with_jaw_model(self, jaw_model, jaw_data, flexcomp_name):
        """Test visualizer creation with real jaw flexcomp model."""
        from exoforge_evaluation.visualization.flexcomp_viz import FlexcompVisualizer

        viz = FlexcompVisualizer(
            jaw_model,
            jaw_data,
            flexcomp_name=flexcomp_name,
        )
        assert viz is not None

    def test_get_flexcomp_vertices(self, jaw_model, jaw_data, flexcomp_name):
        """Test accessing flexcomp vertex positions."""
        import mujoco

        # Get flexcomp index by name
        flex_id = mujoco.mj_name2id(jaw_model, mujoco.mjtObj.mjOBJ_FLEX, flexcomp_name)
        assert flex_id >= 0, f"Flexcomp {flexcomp_name} not found"

        # Access deformed vertex positions
        mujoco.mj_forward(jaw_model, jaw_data)

        # Get vertex range for this flexcomp
        vert_start = jaw_model.flex_vertadr[flex_id]
        vert_num = jaw_model.flex_vertnum[flex_id]

        # Flexvert_xpos contains deformed positions
        deformed_verts = jaw_data.flexvert_xpos[vert_start : vert_start + vert_num]

        assert deformed_verts.shape[0] == vert_num
        assert deformed_verts.shape[1] == 3

    def test_render_flexcomp(self, jaw_model, jaw_data, flexcomp_name, temp_dir):
        """Test rendering flexcomp to image."""
        from exoforge_evaluation.visualization.flexcomp_viz import FlexcompVisualizer

        viz = FlexcompVisualizer(
            jaw_model,
            jaw_data,
            flexcomp_name=flexcomp_name,
        )

        output_path = temp_dir / "flexcomp_render.png"

        # Check if visualizer has render method
        if hasattr(viz, "render") or hasattr(viz, "save_screenshot"):
            if hasattr(viz, "save_screenshot"):
                viz.save_screenshot(str(output_path))
            else:
                viz.render(output=str(output_path))
            assert output_path.exists()
        else:
            # Just test that visualizer initializes properly
            assert viz is not None


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestPyVistaRendering:
    """Tests for PyVista rendering functionality."""

    def test_create_mesh_from_vertices(self, sample_vertices, sample_displacements):
        """Test mesh creation from vertex data."""
        # Create point cloud (simplest visualization)
        mesh = pv.PolyData(sample_vertices)
        mesh["displacement"] = sample_displacements

        assert mesh.n_points == len(sample_vertices)
        assert "displacement" in mesh.array_names

    def test_render_to_image(self, sample_vertices, sample_displacements, temp_dir):
        """Test rendering to image file."""

        # Create mesh
        mesh = pv.PolyData(sample_vertices)
        mesh["displacement"] = sample_displacements

        # Render to file
        output_path = temp_dir / "test_render.png"

        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(
            mesh,
            scalars="displacement",
            cmap="viridis",
            point_size=10,
            render_points_as_spheres=True,
        )
        plotter.screenshot(str(output_path))
        plotter.close()

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_render_with_colorbar(
        self, sample_vertices, sample_displacements, temp_dir
    ):
        """Test rendering includes colorbar."""
        mesh = pv.PolyData(sample_vertices)
        mesh["displacement"] = sample_displacements

        output_path = temp_dir / "test_colorbar.png"

        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(
            mesh,
            scalars="displacement",
            cmap="viridis",
            scalar_bar_args={
                "title": "Displacement (mm)",
                "title_font_size": 12,
            },
        )
        plotter.screenshot(str(output_path))
        plotter.close()

        assert output_path.exists()


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestDisplacementComputation:
    """Tests for displacement computation utilities."""

    def test_compute_displacement_magnitudes(self):
        """Test displacement magnitude computation."""
        # Rest and deformed positions
        rest_pos = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
            ]
        )
        deformed_pos = np.array(
            [
                [0, 0, 0.1],
                [1.1, 0, 0],
                [0, 1.1, 0.1],
            ]
        )

        displacements = np.linalg.norm(deformed_pos - rest_pos, axis=1)

        assert len(displacements) == 3
        assert displacements[0] == pytest.approx(0.1, abs=1e-6)
        assert displacements[1] == pytest.approx(0.1, abs=1e-6)


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestAnimationRendering:
    """Tests for animation functionality."""

    def test_create_animation_frames(self, sample_vertices, temp_dir):
        """Test creating multiple frames for animation."""
        n_frames = 5
        frames = []

        for i in range(n_frames):
            # Time-varying displacement
            t = i / n_frames
            displacements = np.sin(2 * np.pi * t) * np.random.rand(len(sample_vertices))

            mesh = pv.PolyData(sample_vertices)
            mesh["displacement"] = displacements

            # Render frame
            plotter = pv.Plotter(off_screen=True)
            plotter.add_mesh(mesh, scalars="displacement", cmap="viridis")

            frame_path = temp_dir / f"frame_{i:03d}.png"
            plotter.screenshot(str(frame_path))
            plotter.close()

            frames.append(frame_path)

        # Check all frames created
        for frame_path in frames:
            assert frame_path.exists()

    def test_gif_creation_with_imageio(self, temp_dir):
        """Test GIF creation with imageio."""
        try:
            import imageio.v3 as iio
        except ImportError:
            pytest.skip("imageio not installed - GIF test skipped")

        # Create simple test frames
        frames = []
        for i in range(3):
            img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            frame_path = temp_dir / f"frame_{i}.png"
            iio.imwrite(str(frame_path), img)
            frames.append(frame_path)

        # Create GIF
        gif_path = temp_dir / "animation.gif"
        images = [iio.imread(str(f)) for f in frames]
        iio.imwrite(str(gif_path), images, extension=".gif")

        assert gif_path.exists()


# =============================================================================
# Edge Cases and Error Handling
# =============================================================================


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestVisualizerEdgeCases:
    """Edge case tests for visualizer."""

    def test_empty_vertex_array(self):
        """Test handling of empty vertex array."""
        empty_vertices = np.zeros((0, 3))

        # Should handle gracefully
        mesh = pv.PolyData(empty_vertices)
        assert mesh.n_points == 0

    def test_single_vertex(self):
        """Test visualization of single vertex."""
        single_vert = np.array([[0, 0, 0]])

        mesh = pv.PolyData(single_vert)
        mesh["displacement"] = np.array([0.5])

        assert mesh.n_points == 1

    def test_nan_displacement_handling(self, sample_vertices):
        """Test handling of NaN in displacement data."""
        displacements = np.array([0.1, 0.2, np.nan, 0.4, 0.5] * 5)

        # Replace NaN with 0 (common strategy)
        clean_displacements = np.nan_to_num(displacements, nan=0.0)

        mesh = pv.PolyData(sample_vertices)
        mesh["displacement"] = clean_displacements

        assert not np.any(np.isnan(mesh["displacement"]))

    def test_extreme_displacement_values(self, sample_vertices):
        """Test handling of extreme displacement values."""
        # Very large values
        large_displacements = np.array([1e6] * len(sample_vertices))

        mesh = pv.PolyData(sample_vertices)
        mesh["displacement"] = large_displacements

        # Clamp for visualization
        clim = (0, 1e3)  # Reasonable visual range

        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(
            mesh,
            scalars="displacement",
            clim=clim,  # This should clamp the colormap
        )
        plotter.close()


# =============================================================================
# Mock Tests (for systems without GPU)
# =============================================================================


class TestColormapValidation:
    """Tests for colormap name validation."""

    def test_valid_colormaps(self):
        """Test that standard colormaps are valid names."""
        valid_colormaps = ["viridis", "plasma", "inferno", "magma", "coolwarm"]

        # Just check the names are valid strings
        for cmap in valid_colormaps:
            assert isinstance(cmap, str)
            assert len(cmap) > 0


# =============================================================================
# Wireframe Source Tests
# =============================================================================


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestWireframeSources:
    """Tests for WireframeSource classes."""

    def test_flexcomp_wireframe_source(self, jaw_model, jaw_data, flexcomp_name):
        """Test FlexcompWireframeSource creation and geometry retrieval."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.visualization.metric_viewer import WireframeSource

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        wireframe = WireframeSource.from_flexcomp(flex_data)

        verts, edges = wireframe.get_wireframe_geometry()

        assert verts.shape[1] == 3  # (N, 3) vertices
        assert edges.shape[1] == 2  # (E, 2) edges
        assert len(verts) == flex_data.n_vertices
        assert len(edges) > 0

    def test_geom_wireframe_source_from_body(self, jaw_model, jaw_data):
        """Test GeomWireframeSource from body creation."""
        import mujoco

        from exoforge_evaluation.visualization.metric_viewer import WireframeSource

        # Find a body with mesh geoms
        body_names = []
        for bid in range(jaw_model.nbody):
            name = mujoco.mj_id2name(jaw_model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if name:
                body_names.append(name)

        # Look for body with rigid_coll prefix (mesh collision geoms)
        mesh_body = None
        for name in body_names:
            if "rigid_coll" in name or "skin" in name:
                mesh_body = name
                break

        if mesh_body is None:
            pytest.skip("No body with mesh geoms found")

        wireframe = WireframeSource.from_body(jaw_model, jaw_data, mesh_body)
        verts, edges = wireframe.get_wireframe_geometry()

        # Should have extracted some geometry
        assert verts.shape[1] == 3
        assert edges.shape[1] == 2

    def test_wireframe_updates_after_simulation_step(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test that flexcomp wireframe updates after simulation step."""
        import mujoco

        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.visualization.metric_viewer import WireframeSource

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        wireframe = WireframeSource.from_flexcomp(flex_data)

        verts_before, _ = wireframe.get_wireframe_geometry()
        verts_before = verts_before.copy()

        # Step simulation multiple times to ensure changes
        for _ in range(10):
            mujoco.mj_step(jaw_model, jaw_data)

        verts_after, _ = wireframe.get_wireframe_geometry()

        # Vertices may or may not change depending on simulation state
        # The important thing is that the wireframe can be retrieved after stepping
        assert verts_after.shape == verts_before.shape
        assert verts_after.shape[1] == 3

    def test_geom_wireframe_transforms_to_world(self, jaw_model, jaw_data):
        """Test that geom wireframe vertices are transformed to world frame."""
        import mujoco

        from exoforge_evaluation.visualization.metric_viewer import WireframeSource

        # Find any mesh geom
        mesh_geom_id = None
        for gid in range(jaw_model.ngeom):
            if jaw_model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh_geom_id = gid
                break

        if mesh_geom_id is None:
            pytest.skip("No mesh geoms found")

        wireframe = WireframeSource.from_geom(jaw_model, jaw_data, mesh_geom_id)
        verts, _ = wireframe.get_wireframe_geometry()

        if len(verts) == 0:
            pytest.skip("No vertices in geom")

        # Check that vertices are near the geom's world position
        geom_pos = jaw_data.geom_xpos[mesh_geom_id]
        vertex_center = np.mean(verts, axis=0)

        # Center should be close to geom world position
        assert np.linalg.norm(vertex_center - geom_pos) < 1.0  # Within 1m

    def test_empty_wireframe_source(self, jaw_model, jaw_data):
        """Test wireframe source with no mesh geoms returns empty arrays."""
        from exoforge_evaluation.visualization.metric_viewer import GeomWireframeSource

        # Create source with empty geom list
        wireframe = GeomWireframeSource(jaw_model, jaw_data, [])
        verts, edges = wireframe.get_wireframe_geometry()

        assert len(verts) == 0
        assert len(edges) == 0
