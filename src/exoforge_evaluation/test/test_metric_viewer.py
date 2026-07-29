#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
"""
Tests for MetricViewer Scalar Field Updates
============================================

Tests verifying that MetricViewer correctly updates scalar field visualization
for different ScalarFieldTypes (MESH/CELLS/EDGES/POINTS).

Key test cases:
1. MESH mode (per-vertex scalars) - uses point_data
2. CELLS mode (per-element scalars) - uses cell_data
3. VTK Modified() notification for dynamic updates
4. Window visibility detection for close handling

These tests ensure that color visualization updates properly when
scalar values change, which was a bug affecting element_stress metrics.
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

from exoforge_evaluation.core.protocols import ScalarFieldData, ScalarFieldType

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def simple_triangle_mesh():
    """Create a simple triangle mesh for testing."""
    # Triangle with 3 vertices
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]], dtype=np.float32
    )
    # Single triangle face
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    return positions, faces


@pytest.fixture
def quad_mesh():
    """Create a 2x2 quad mesh for testing CELLS mode."""
    # 9 vertices in a 3x3 grid
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [1.0, 0.5, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    # 4 quad faces (each triangulated to 2 triangles = 8 triangles)
    faces = np.array(
        [
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [3, 4, 7],
            [3, 7, 6],
            [4, 5, 8],
            [4, 8, 7],
        ],
        dtype=np.int32,
    )
    return positions, faces


@pytest.fixture
def mesh_mode_field(simple_triangle_mesh):
    """Create a ScalarFieldData in MESH mode (per-vertex)."""
    positions, faces = simple_triangle_mesh
    scalars = np.array([0.0, 0.5, 1.0], dtype=np.float32)  # One per vertex
    return ScalarFieldData(
        positions=positions,
        scalars=scalars,
        faces=faces,
        field_name="test_displacement",
        field_type=ScalarFieldType.MESH,
        units="mm",
    )


@pytest.fixture
def cells_mode_field(quad_mesh):
    """Create a ScalarFieldData in CELLS mode (per-element)."""
    positions, faces = quad_mesh
    # One scalar per cell (8 triangles)
    scalars = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float32)
    return ScalarFieldData(
        positions=positions,
        scalars=scalars,
        faces=faces,
        field_name="test_stress",
        field_type=ScalarFieldType.CELLS,
        units="kPa",
    )


# =============================================================================
# VTK Mesh Creation Tests
# =============================================================================


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestVTKMeshCreation:
    """Test that PyVista meshes are created correctly for different field types."""

    def test_mesh_mode_creates_point_data(self, mesh_mode_field):
        """MESH mode should store scalars in point_data."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(mesh_mode_field.faces)
        mesh = pv.PolyData(mesh_mode_field.positions.copy(), faces_pv)
        mesh.point_data[mesh_mode_field.field_name] = mesh_mode_field.scalars.copy()

        assert mesh_mode_field.field_name in mesh.point_data
        assert len(mesh.point_data[mesh_mode_field.field_name]) == 3  # 3 vertices
        np.testing.assert_array_equal(
            mesh.point_data[mesh_mode_field.field_name], mesh_mode_field.scalars
        )

    def test_cells_mode_creates_cell_data(self, cells_mode_field):
        """CELLS mode should store scalars in cell_data."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(cells_mode_field.faces)
        mesh = pv.PolyData(cells_mode_field.positions.copy(), faces_pv)
        mesh.cell_data[cells_mode_field.field_name] = cells_mode_field.scalars.copy()

        assert cells_mode_field.field_name in mesh.cell_data
        assert len(mesh.cell_data[cells_mode_field.field_name]) == 8  # 8 triangles
        np.testing.assert_array_equal(
            mesh.cell_data[cells_mode_field.field_name], cells_mode_field.scalars
        )


# =============================================================================
# VTK Modified Notification Tests
# =============================================================================


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestVTKModifiedNotification:
    """Test that VTK Modified() calls properly signal data changes."""

    def test_point_data_modified_updates_mtime(self, mesh_mode_field):
        """GetPointData().Modified() should update modification time."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(mesh_mode_field.faces)
        mesh = pv.PolyData(mesh_mode_field.positions.copy(), faces_pv)
        mesh.point_data[mesh_mode_field.field_name] = mesh_mode_field.scalars.copy()

        # Get initial modification time
        initial_mtime = mesh.GetPointData().GetMTime()

        # Update scalars in-place
        mesh.point_data[mesh_mode_field.field_name][:] = [1.0, 2.0, 3.0]

        # Call Modified()
        mesh.GetPointData().Modified()

        # Modification time should have increased
        assert mesh.GetPointData().GetMTime() > initial_mtime

    def test_cell_data_modified_updates_mtime(self, cells_mode_field):
        """GetCellData().Modified() should update modification time."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(cells_mode_field.faces)
        mesh = pv.PolyData(cells_mode_field.positions.copy(), faces_pv)
        mesh.cell_data[cells_mode_field.field_name] = cells_mode_field.scalars.copy()

        # Get initial modification time
        initial_mtime = mesh.GetCellData().GetMTime()

        # Update scalars in-place
        new_scalars = np.arange(8, dtype=np.float32) * 0.1
        mesh.cell_data[cells_mode_field.field_name][:] = new_scalars

        # Call Modified()
        mesh.GetCellData().Modified()

        # Modification time should have increased
        assert mesh.GetCellData().GetMTime() > initial_mtime

    def test_array_modified_updates_array_mtime(self, cells_mode_field):
        """Calling Modified() on specific array should update its mtime."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(cells_mode_field.faces)
        mesh = pv.PolyData(cells_mode_field.positions.copy(), faces_pv)
        mesh.cell_data[cells_mode_field.field_name] = cells_mode_field.scalars.copy()

        # Get the VTK array
        arr = mesh.GetCellData().GetArray(cells_mode_field.field_name)
        assert arr is not None

        # Get initial modification time
        initial_mtime = arr.GetMTime()

        # Update scalars
        mesh.cell_data[cells_mode_field.field_name][:] = np.ones(8) * 99.0

        # Call Modified on array
        arr.Modified()

        # Modification time should have increased
        assert arr.GetMTime() > initial_mtime


# =============================================================================
# In-Place Update Simulation Tests
# =============================================================================


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestInPlaceScalarUpdate:
    """Test in-place scalar updates that simulate MetricViewer._update_mesh behavior."""

    def test_mesh_mode_inplace_update_changes_values(self, mesh_mode_field):
        """In-place update of point_data should change scalar values."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(mesh_mode_field.faces)
        mesh = pv.PolyData(mesh_mode_field.positions.copy(), faces_pv)
        mesh.point_data[mesh_mode_field.field_name] = mesh_mode_field.scalars.copy()

        # Simulate update
        new_scalars = np.array([2.0, 3.0, 4.0], dtype=np.float32)
        mesh.point_data[mesh_mode_field.field_name][:] = new_scalars

        # Notify VTK
        mesh.GetPointData().Modified()
        arr = mesh.GetPointData().GetArray(mesh_mode_field.field_name)
        if arr is not None:
            arr.Modified()
        mesh.Modified()

        # Verify values changed
        np.testing.assert_array_equal(
            mesh.point_data[mesh_mode_field.field_name], new_scalars
        )

    def test_cells_mode_inplace_update_changes_values(self, cells_mode_field):
        """In-place update of cell_data should change scalar values."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(cells_mode_field.faces)
        mesh = pv.PolyData(cells_mode_field.positions.copy(), faces_pv)
        mesh.cell_data[cells_mode_field.field_name] = cells_mode_field.scalars.copy()

        # Simulate update - this mirrors MetricViewer._update_mesh for CELLS mode
        new_scalars = np.arange(8, dtype=np.float32) * 10.0
        mesh.cell_data[cells_mode_field.field_name][:] = new_scalars

        # Notify VTK (as done in MetricViewer._update_mesh)
        mesh.GetCellData().Modified()
        arr = mesh.GetCellData().GetArray(cells_mode_field.field_name)
        if arr is not None:
            arr.Modified()
        mesh.Modified()

        # Verify values changed
        np.testing.assert_array_equal(
            mesh.cell_data[cells_mode_field.field_name], new_scalars
        )

    def test_multiple_updates_accumulate(self, cells_mode_field):
        """Multiple in-place updates should all be reflected."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(cells_mode_field.faces)
        mesh = pv.PolyData(cells_mode_field.positions.copy(), faces_pv)
        mesh.cell_data[cells_mode_field.field_name] = cells_mode_field.scalars.copy()

        # Simulate multiple updates (like during playback)
        for i in range(5):
            new_scalars = np.full(8, i * 0.1, dtype=np.float32)
            mesh.cell_data[cells_mode_field.field_name][:] = new_scalars
            mesh.GetCellData().Modified()
            arr = mesh.GetCellData().GetArray(cells_mode_field.field_name)
            if arr is not None:
                arr.Modified()
            mesh.Modified()

        # Final values should be from last update
        expected = np.full(8, 0.4, dtype=np.float32)
        np.testing.assert_array_almost_equal(
            mesh.cell_data[cells_mode_field.field_name], expected
        )


# =============================================================================
# ScalarFieldType Tests
# =============================================================================


class TestScalarFieldType:
    """Test ScalarFieldType enum behavior."""

    def test_mesh_is_for_per_vertex(self):
        """MESH type should be used for per-vertex scalars."""
        assert ScalarFieldType.MESH.value == "mesh"

    def test_cells_is_for_per_element(self):
        """CELLS type should be used for per-element scalars."""
        assert ScalarFieldType.CELLS.value == "cells"

    def test_edges_is_for_per_edge(self):
        """EDGES type should be used for per-edge scalars."""
        assert ScalarFieldType.EDGES.value == "edges"

    def test_points_is_for_point_cloud(self):
        """POINTS type should be used for point clouds."""
        assert ScalarFieldType.POINTS.value == "points"


# =============================================================================
# ScalarFieldData Protocol Tests
# =============================================================================


class TestScalarFieldData:
    """Test ScalarFieldData dataclass."""

    def test_mesh_field_creation(self, mesh_mode_field):
        """Test creating a MESH mode ScalarFieldData."""
        assert mesh_mode_field.field_type == ScalarFieldType.MESH
        assert mesh_mode_field.field_name == "test_displacement"
        assert mesh_mode_field.units == "mm"
        assert len(mesh_mode_field.positions) == 3
        assert len(mesh_mode_field.scalars) == 3

    def test_cells_field_creation(self, cells_mode_field):
        """Test creating a CELLS mode ScalarFieldData."""
        assert cells_mode_field.field_type == ScalarFieldType.CELLS
        assert cells_mode_field.field_name == "test_stress"
        assert cells_mode_field.units == "kPa"
        assert len(cells_mode_field.positions) == 9  # vertices
        assert len(cells_mode_field.scalars) == 8  # cells

    def test_mesh_mode_scalars_match_vertices(self, simple_triangle_mesh):
        """MESH mode should have one scalar per vertex."""
        positions, faces = simple_triangle_mesh
        n_vertices = len(positions)

        field = ScalarFieldData(
            positions=positions,
            scalars=np.zeros(n_vertices),
            faces=faces,
            field_name="test",
            field_type=ScalarFieldType.MESH,
            units="m",
        )

        assert len(field.scalars) == len(field.positions)

    def test_cells_mode_scalars_match_faces(self, quad_mesh):
        """CELLS mode should have one scalar per face/cell."""
        positions, faces = quad_mesh
        n_cells = len(faces)

        field = ScalarFieldData(
            positions=positions,
            scalars=np.zeros(n_cells),
            faces=faces,
            field_name="test",
            field_type=ScalarFieldType.CELLS,
            units="Pa",
        )

        assert len(field.scalars) == len(field.faces)


# =============================================================================
# Integration Tests with Real Metrics
# =============================================================================


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestMetricScalarFieldTypes:
    """Test that metrics produce correct ScalarFieldTypes."""

    def test_displacement_uses_mesh_mode(self, jaw_model, jaw_data, flexcomp_name):
        """FlexcompDisplacementMetric should use MESH mode (per-vertex)."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.metrics.deformation_metrics import (
            FlexcompDisplacementMetric,
        )

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = FlexcompDisplacementMetric(flex_data)
        field = metric.get_scalar_field()

        assert field.field_type == ScalarFieldType.MESH
        # Number of scalars should match number of vertices
        assert len(field.scalars) == len(field.positions)

    def test_element_strain_cells_mode(self, jaw_model, jaw_data, flexcomp_name):
        """ElementStrainMetric with CELLS mode should use cell_data."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.metrics.deformation_metrics import ElementStrainMetric

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ElementStrainMetric(flex_data, visualization_mode=ScalarFieldType.CELLS)
        field = metric.get_scalar_field()

        assert field.field_type == ScalarFieldType.CELLS
        # Number of scalars should match number of cells/faces
        assert len(field.scalars) == len(field.faces)

    def test_element_strain_mesh_mode(self, jaw_model, jaw_data, flexcomp_name):
        """ElementStrainMetric with MESH mode should use point_data."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.metrics.deformation_metrics import ElementStrainMetric

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ElementStrainMetric(flex_data, visualization_mode=ScalarFieldType.MESH)
        field = metric.get_scalar_field()

        assert field.field_type == ScalarFieldType.MESH
        # Number of scalars should match number of vertices
        assert len(field.scalars) == len(field.positions)

    def test_element_stress_cells_mode(self, jaw_model, jaw_data, flexcomp_name):
        """ElementStressMetric with CELLS mode should use cell_data."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.metrics.deformation_metrics import ElementStressMetric

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ElementStressMetric(
            flex_data,
            youngs_modulus=5e6,
            poisson_ratio=0.3,
            visualization_mode=ScalarFieldType.CELLS,
        )
        field = metric.get_scalar_field()

        assert field.field_type == ScalarFieldType.CELLS
        assert len(field.scalars) == len(field.faces)

    def test_element_stress_mesh_mode(self, jaw_model, jaw_data, flexcomp_name):
        """ElementStressMetric with MESH mode should use point_data."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.metrics.deformation_metrics import ElementStressMetric

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ElementStressMetric(
            flex_data,
            youngs_modulus=5e6,
            poisson_ratio=0.3,
            visualization_mode=ScalarFieldType.MESH,
        )
        field = metric.get_scalar_field()

        assert field.field_type == ScalarFieldType.MESH
        assert len(field.scalars) == len(field.positions)


# =============================================================================
# Window Close Detection Tests
# =============================================================================


class TestWindowCloseDetection:
    """Test window close detection via visibility checks."""

    @pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
    def test_any_window_closed_initially_false(self):
        """any_window_closed should be False when no windows exist."""
        from exoforge_evaluation.visualization.metric_viewer import MetricViewer

        viewer = MetricViewer()
        # No windows added, so property should return False
        # (empty windows list means nothing was closed)
        assert viewer.any_window_closed is False
        viewer.close()

    def test_hide_show_windows_methods_exist(self):
        """MetricViewer should have hide_windows and show_windows methods."""
        from exoforge_evaluation.visualization.metric_viewer import MetricViewer

        viewer = MetricViewer()
        assert hasattr(viewer, "hide_windows")
        assert hasattr(viewer, "show_windows")
        assert callable(viewer.hide_windows)
        assert callable(viewer.show_windows)
        viewer.close()


# =============================================================================
# Dynamic Update Simulation Tests (Playback Scenario)
# =============================================================================


@pytest.mark.skipif(not PYVISTA_AVAILABLE, reason="PyVista not installed")
class TestDynamicScalarUpdates:
    """Test dynamic scalar updates that simulate playback behavior.

    These tests verify that when scalars change over time (like during
    playback), the visualization correctly reflects the new values.
    """

    def test_mesh_mode_scalar_values_change_over_frames(self, mesh_mode_field):
        """Simulate playback where MESH mode scalars change each frame."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(mesh_mode_field.faces)
        mesh = pv.PolyData(mesh_mode_field.positions.copy(), faces_pv)
        mesh.point_data[mesh_mode_field.field_name] = mesh_mode_field.scalars.copy()

        # Simulate 5 frames of playback
        for frame in range(5):
            # Generate new scalars (simulating changing stress/displacement)
            new_scalars = np.array([frame * 0.1, frame * 0.2, frame * 0.3], dtype=np.float32)

            # Update in-place (like MetricViewer does)
            mesh.point_data[mesh_mode_field.field_name][:] = new_scalars

            # Call all VTK notifications
            mesh.GetPointData().Modified()
            arr = mesh.GetPointData().GetArray(mesh_mode_field.field_name)
            if arr is not None:
                arr.Modified()
            mesh.Modified()

            # Verify values match expected
            np.testing.assert_array_almost_equal(
                mesh.point_data[mesh_mode_field.field_name], new_scalars
            )

    def test_cells_mode_scalar_values_change_over_frames(self, cells_mode_field):
        """Simulate playback where CELLS mode scalars change each frame."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(cells_mode_field.faces)
        mesh = pv.PolyData(cells_mode_field.positions.copy(), faces_pv)
        mesh.cell_data[cells_mode_field.field_name] = cells_mode_field.scalars.copy()

        # Simulate 5 frames of playback
        for frame in range(5):
            # Generate new cell scalars
            new_scalars = np.arange(8, dtype=np.float32) * (frame + 1) * 0.1

            # Update in-place (like MetricViewer does)
            mesh.cell_data[cells_mode_field.field_name][:] = new_scalars

            # Call all VTK notifications
            mesh.GetCellData().Modified()
            arr = mesh.GetCellData().GetArray(cells_mode_field.field_name)
            if arr is not None:
                arr.Modified()
            mesh.Modified()

            # Verify values match expected
            np.testing.assert_array_almost_equal(
                mesh.cell_data[cells_mode_field.field_name], new_scalars
            )

    def test_vtk_array_values_visible_after_inplace_update(self, cells_mode_field):
        """Verify VTK internal array has correct values after in-place update."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(cells_mode_field.faces)
        mesh = pv.PolyData(cells_mode_field.positions.copy(), faces_pv)
        mesh.cell_data[cells_mode_field.field_name] = cells_mode_field.scalars.copy()

        # Update to new values
        expected = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], dtype=np.float32)
        mesh.cell_data[cells_mode_field.field_name][:] = expected

        # Notify VTK
        mesh.GetCellData().Modified()
        arr = mesh.GetCellData().GetArray(cells_mode_field.field_name)
        arr.Modified()
        mesh.Modified()

        # Check via VTK API
        vtk_values = [arr.GetValue(i) for i in range(8)]
        np.testing.assert_array_almost_equal(vtk_values, expected)

    def test_scalar_range_reflects_new_data(self, cells_mode_field):
        """Verify that scalar min/max correctly reflects updated data."""
        from exoforge_evaluation.visualization.metric_viewer import _build_pyvista_faces

        faces_pv = _build_pyvista_faces(cells_mode_field.faces)
        mesh = pv.PolyData(cells_mode_field.positions.copy(), faces_pv)
        mesh.cell_data[cells_mode_field.field_name] = cells_mode_field.scalars.copy()

        # Initial range
        initial_min = np.min(cells_mode_field.scalars)
        initial_max = np.max(cells_mode_field.scalars)

        # Update to new range
        new_scalars = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0])
        mesh.cell_data[cells_mode_field.field_name][:] = new_scalars

        # New range should be different
        new_min = np.min(mesh.cell_data[cells_mode_field.field_name])
        new_max = np.max(mesh.cell_data[cells_mode_field.field_name])

        assert new_min == 100.0
        assert new_max == 800.0
        assert new_min != initial_min
        assert new_max != initial_max
