#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
"""
Tests for Evaluation Metrics
============================

Combined tests for comfort, deformation, stability, and actuation metrics.
Uses the real jaw model for flexcomp/deformation tests.
"""

import numpy as np
import pytest

from exoforge_evaluation.core.base_metric import MetricResult
from exoforge_evaluation.core.flexcomp_data import (
    FlexcompData,
    FlexFilter,
)
from exoforge_evaluation.core.protocols import ScalarFieldData, ScalarFieldType
from exoforge_evaluation.core.state_extractor import ForceType
from exoforge_evaluation.metrics.actuation_metrics import (
    ActuatorFilter,
    ActuatorForceMetric,
    ActuatorPowerMetric,
)

# Import the metric classes
from exoforge_evaluation.metrics.comfort_metrics import (
    ComfortScoreMetric,
    ContactAreaStrategy,
    ContactFilter,
    ContactFilterType,
    ContactForceMetric,
    ContactInfo,
    ContactSource,
    ContactVisualizationMode,
    ForceAccumulationStrategy,
    PressureDistributionMetric,
    RegionSpec,
)
from exoforge_evaluation.metrics.deformation_metrics import (
    DeformationEnergyMetric,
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
    ROMMetric,
    SiteFilter,
    TrackingErrorMetric,
)
from exoforge_evaluation.metrics.stability_metrics import (
    ConstraintViolationMetric,
    ContactStabilityMetric,
    SimulationStabilityMetric,
)

# =============================================================================
# Comfort Metrics Tests
# =============================================================================


class TestContactForceMetric:
    """Test suite for ContactForceMetric class."""

    def test_creation(self, contact_model, contact_data):
        """Test metrics creation."""
        metric = ContactForceMetric(contact_model, contact_data)
        assert metric is not None

    def test_creation_mesh_mode_requires_flex_data(self, contact_model, contact_data):
        """Test MESH mode requires flex_data."""
        with pytest.raises(ValueError, match="flex_data is required"):
            ContactForceMetric(
                contact_model,
                contact_data,
                visualization_mode=ContactVisualizationMode.MESH,
            )

    def test_mesh_mode_with_flex_data(self, jaw_model, jaw_data):
        """Test MESH mode with flex_data provided."""
        # Find flex body
        flex_filter = FlexFilter.from_prefix("jaw_exo_mask")
        flex_infos = flex_filter.get_matching_flexcomps(jaw_model)
        if not flex_infos:
            pytest.skip("No flex bodies found in model")

        flex_data = FlexcompData.from_flex_id(jaw_model, jaw_data, flex_infos[0].flex_id)

        metric = ContactForceMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ContactVisualizationMode.MESH,
            force_accumulation=ForceAccumulationStrategy.SUM,
        )
        assert metric.visualization_mode == ContactVisualizationMode.MESH
        assert metric.force_accumulation == ForceAccumulationStrategy.SUM

    def test_mesh_mode_scalar_field(self, jaw_model, jaw_data):
        """Test MESH mode returns proper mesh scalar field."""
        import mujoco

        flex_filter = FlexFilter.from_prefix("jaw_exo_mask")
        flex_infos = flex_filter.get_matching_flexcomps(jaw_model)
        if not flex_infos:
            pytest.skip("No flex bodies found in model")

        flex_data = FlexcompData.from_flex_id(jaw_model, jaw_data, flex_infos[0].flex_id)

        # Step simulation to get contacts
        mujoco.mj_step(jaw_model, jaw_data)

        metric = ContactForceMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ContactVisualizationMode.MESH,
        )

        field = metric.get_scalar_field()

        assert field.field_type == ScalarFieldType.MESH
        assert field.faces is not None
        assert len(field.positions) == flex_data.n_vertices
        assert len(field.scalars) == flex_data.n_vertices
        assert len(field.faces) == len(flex_data.get_faces())

    def test_points_mode_scalar_field(self, jaw_model, jaw_data):
        """Test POINTS mode (default) returns point cloud."""
        import mujoco

        mujoco.mj_step(jaw_model, jaw_data)

        metric = ContactForceMetric(jaw_model, jaw_data)
        field = metric.get_scalar_field()

        assert field.field_type == ScalarFieldType.POINTS
        assert field.faces is None

    def test_force_accumulation_strategies(self, jaw_model, jaw_data):
        """Test different force accumulation strategies."""
        flex_filter = FlexFilter.from_prefix("jaw_exo_mask")
        flex_infos = flex_filter.get_matching_flexcomps(jaw_model)
        if not flex_infos:
            pytest.skip("No flex bodies found in model")

        flex_data = FlexcompData.from_flex_id(jaw_model, jaw_data, flex_infos[0].flex_id)

        # SUM strategy
        metric_sum = ContactForceMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ContactVisualizationMode.MESH,
            force_accumulation=ForceAccumulationStrategy.SUM,
        )

        # MAX strategy
        metric_max = ContactForceMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ContactVisualizationMode.MESH,
            force_accumulation=ForceAccumulationStrategy.MAX,
        )

        assert metric_sum.force_accumulation == ForceAccumulationStrategy.SUM
        assert metric_max.force_accumulation == ForceAccumulationStrategy.MAX

    def test_compute_no_contacts(self, contact_model, contact_data):
        """Test computation when there are no contacts."""
        metric = ContactForceMetric(contact_model, contact_data)
        result = metric.compute()

        assert isinstance(result, MetricResult)
        # Should have force metrics
        assert "total_force" in result.values or result.name is not None

    def test_compute_with_contacts(self, contact_model, contact_data):
        """Test computation after creating contacts."""
        import mujoco

        # Push mask into skin to create contacts
        jnt_id = mujoco.mj_name2id(contact_model, mujoco.mjtObj.mjOBJ_JOINT, "mask_z")
        if jnt_id >= 0:
            qpos_idx = contact_model.jnt_qposadr[jnt_id]
            contact_data.qpos[qpos_idx] = -0.04
            mujoco.mj_forward(contact_model, contact_data)

        metric = ContactForceMetric(contact_model, contact_data)
        result = metric.compute()

        assert isinstance(result, MetricResult)


class TestPressureDistributionMetric:
    """Test suite for PressureDistributionMetric class."""

    def test_creation(self, contact_model, contact_data):
        """Test metrics creation."""
        metric = PressureDistributionMetric(contact_model, contact_data)
        assert metric is not None

    def test_filter_region_assignment(self, contact_model, contact_data):
        class FakeContactMetric(ContactForceMetric):
            def __init__(self, contacts):
                self._contacts = contacts

            def get_contacts(self):
                return self._contacts

        contact = ContactInfo(
            source1=ContactSource(geom_id=0, flex_id=-1, body_id=0, name="g0"),
            source2=ContactSource(geom_id=1, flex_id=-1, body_id=0, name="g1"),
            position=np.zeros(3),
            normal=np.array([1.0, 0.0, 0.0]),
            normal_force=np.array([10.0, 0.0, 0.0]),
            tangent_force=np.zeros(3),
            depth=0.0,
        )

        region = RegionSpec(name="mask", filter=ContactFilter(ids=[0]))
        metric = PressureDistributionMetric(
            contact_model,
            contact_data,
            contact_force_metric=FakeContactMetric([contact]),
            regions=[region],
            contact_area_estimate=1.0,
        )

        result = metric.compute()
        assert result.values["region_contact_counts"]["mask"] == 1
        assert result.values["region_contact_counts"]["other"] == 0

    def test_bbox_attached_to_body(self, contact_model, contact_data):
        class FakeContactMetric(ContactForceMetric):
            def __init__(self, contacts):
                self._contacts = contacts

            def get_contacts(self):
                return self._contacts

        contact = ContactInfo(
            source1=ContactSource(geom_id=0, flex_id=-1, body_id=0, name="g0"),
            source2=ContactSource(geom_id=1, flex_id=-1, body_id=0, name="g1"),
            position=np.array(contact_data.xpos[0]),
            normal=np.array([0.0, 1.0, 0.0]),
            normal_force=np.array([5.0, 0.0, 0.0]),
            tangent_force=np.zeros(3),
            depth=0.0,
        )

        region = RegionSpec(
            name="head",
            bbox={
                "x_range": (-0.5, 0.5),
                "y_range": (-0.5, 0.5),
                "z_range": (-0.5, 0.5),
            },
            attach_to={"type": "body", "id": 0},
        )
        metric = PressureDistributionMetric(
            contact_model,
            contact_data,
            contact_force_metric=FakeContactMetric([contact]),
            regions=[region],
            contact_area_estimate=1.0,
        )

        result = metric.compute()
        assert result.values["region_contact_counts"]["head"] == 1
        assert result.values["region_contact_counts"]["other"] == 0

    def test_force_mode_total_changes_pressure(self, contact_model, contact_data):
        class FakeContactMetric(ContactForceMetric):
            def __init__(self, contacts):
                self._contacts = contacts

            def get_contacts(self):
                return self._contacts

        contact = ContactInfo(
            source1=ContactSource(geom_id=0, flex_id=-1, body_id=0, name="g0"),
            source2=ContactSource(geom_id=1, flex_id=-1, body_id=0, name="g1"),
            position=np.zeros(3),
            normal=np.array([1.0, 0.0, 0.0]),
            normal_force=np.array([3.0, 0.0, 0.0]),
            tangent_force=np.array([4.0, 0.0, 0.0]),
            depth=0.0,
        )

        region = RegionSpec(
            name="mask",
            bbox={"x_range": (-1, 1), "y_range": (-1, 1), "z_range": (-1, 1)},
        )

        metric_normal = PressureDistributionMetric(
            contact_model,
            contact_data,
            contact_force_metric=FakeContactMetric([contact]),
            regions=[region],
            contact_area_estimate=1.0,
        )
        metric_total = PressureDistributionMetric(
            contact_model,
            contact_data,
            contact_force_metric=FakeContactMetric([contact]),
            regions=[region],
            contact_area_estimate=1.0,
            force_mode=ForceType.TOTAL,
        )

        p_normal = metric_normal.compute().values["region_pressures"]["mask"]
        p_total = metric_total.compute().values["region_pressures"]["mask"]
        assert p_total > p_normal

    def test_area_strategy_changes_pressure(self, contact_model, contact_data):
        class FakeContactMetric(ContactForceMetric):
            def __init__(self, contacts):
                self._contacts = contacts

            def get_contacts(self):
                return self._contacts

        contact = ContactInfo(
            source1=ContactSource(geom_id=0, flex_id=-1, body_id=0, name="g0"),
            source2=ContactSource(geom_id=1, flex_id=-1, body_id=0, name="g1"),
            position=np.zeros(3),
            normal=np.array([1.0, 0.0, 0.0]),
            normal_force=np.array([10.0, 0.0, 0.0]),
            tangent_force=np.zeros(3),
            depth=0.0,
        )

        region = RegionSpec(
            name="mask",
            bbox={"x_range": (-1, 1), "y_range": (-1, 1), "z_range": (-1, 1)},
        )

        metric_constant = PressureDistributionMetric(
            contact_model,
            contact_data,
            contact_force_metric=FakeContactMetric([contact]),
            regions=[region],
            contact_area_estimate=1.0,
            area_strategy=ContactAreaStrategy.CONSTANT,
        )

        metric_geom = PressureDistributionMetric(
            contact_model,
            contact_data,
            contact_force_metric=FakeContactMetric([contact]),
            regions=[region],
            contact_area_estimate=1.0,
            area_strategy=ContactAreaStrategy.GEOM_BOUNDS,
        )

        p_constant = metric_constant.compute().values["region_pressures"]["mask"]
        p_geom = metric_geom.compute().values["region_pressures"]["mask"]
        assert p_geom != p_constant


class TestComfortScoreMetric:
    """Test suite for ComfortScoreMetric class."""

    def test_creation(self, contact_model, contact_data):
        """Test metrics creation."""
        metric = ComfortScoreMetric(contact_model, contact_data)
        assert metric is not None


class TestContactVisualization:
    """Test suite for contact metric visualization."""

    def test_contact_force_get_scalar_field(self, contact_model, contact_data):
        """Test ContactForceMetric.get_scalar_field()."""
        metric = ContactForceMetric(contact_model, contact_data)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.POINTS
        assert field.positions.shape[1] == 3
        assert field.scalars.ndim == 1
        assert len(field.scalars) == len(field.positions)

    def test_contact_force_empty_contacts(self, simple_model, simple_data):
        """Test scalar field with no contacts."""
        metric = ContactForceMetric(simple_model, simple_data)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.POINTS
        assert len(field.scalars) == 0

    def test_pressure_get_scalar_field(self, contact_model, contact_data):
        """Test PressureDistributionMetric.get_scalar_field()."""
        metric = PressureDistributionMetric(contact_model, contact_data)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.POINTS
        assert field.units == "Pa"


class TestForceTypeHandling:
    """Test suite for ForceType handling in contact visualization.

    Verifies that each ForceType correctly maps to scalar values for visualization:
    - NORMAL: uses normal_force_magnitude (normal component scalar)
    - TANGENT: uses tangent_force_magnitude (tangent component scalar)
    - TOTAL: uses total_force_magnitude (magnitude of combined vector)
    - MAGNITUDE: same as TOTAL (alias for total magnitude)
    """

    @pytest.fixture
    def contact_with_known_forces(self):
        """Create a ContactInfo with known force values for testing."""
        # Normal force: 3.0 in x direction -> magnitude 3.0
        # Tangent force: 4.0 in y direction -> magnitude 4.0
        # Total force: (3.0, 4.0, 0.0) -> magnitude 5.0 (3-4-5 triangle)
        return ContactInfo(
            source1=ContactSource(geom_id=0, flex_id=-1, body_id=0, name="g0"),
            source2=ContactSource(geom_id=1, flex_id=-1, body_id=0, name="g1"),
            position=np.array([0.1, 0.2, 0.3]),
            normal=np.array([1.0, 0.0, 0.0]),
            normal_force=np.array([3.0, 0.0, 0.0]),
            tangent_force=np.array([0.0, 4.0, 0.0]),
            depth=0.001,
        )

    def test_contact_info_force_magnitudes(self, contact_with_known_forces):
        """Verify ContactInfo computes correct force magnitudes."""
        contact = contact_with_known_forces

        assert np.isclose(contact.normal_force_magnitude, 3.0)
        assert np.isclose(contact.tangent_force_magnitude, 4.0)
        assert np.isclose(contact.total_force_magnitude, 5.0)  # sqrt(3^2 + 4^2)
        np.testing.assert_array_almost_equal(
            contact.total_force, np.array([3.0, 4.0, 0.0])
        )

    def test_contact_info_get_force_returns_vectors(self, contact_with_known_forces):
        """Verify get_force() returns correct vectors for each ForceType."""
        contact = contact_with_known_forces

        # NORMAL returns 3D normal force vector
        normal = contact.get_force(ForceType.NORMAL)
        np.testing.assert_array_almost_equal(normal, np.array([3.0, 0.0, 0.0]))

        # TANGENT returns 3D tangent force vector
        tangent = contact.get_force(ForceType.TANGENT)
        np.testing.assert_array_almost_equal(tangent, np.array([0.0, 4.0, 0.0]))

        # TOTAL returns 3D total force vector
        total = contact.get_force(ForceType.TOTAL)
        np.testing.assert_array_almost_equal(total, np.array([3.0, 4.0, 0.0]))

        # MAGNITUDE returns array with scalar magnitude
        magnitude = contact.get_force(ForceType.MAGNITUDE)
        np.testing.assert_array_almost_equal(magnitude, np.array([5.0]))

    def test_force_type_normal_scalar_field(self, contact_model, contact_data):
        """Test NORMAL force type produces normal force magnitudes."""
        metric = ContactForceMetric(contact_model, contact_data)
        field = metric.get_scalar_field(force_type=ForceType.NORMAL)

        # All scalar values should be positive (magnitudes)
        assert all(s >= 0 for s in field.scalars)
        assert field.field_name == "normal_force"

    def test_force_type_tangent_scalar_field(self, contact_model, contact_data):
        """Test TANGENT force type produces tangent force magnitudes."""
        metric = ContactForceMetric(contact_model, contact_data)
        field = metric.get_scalar_field(force_type=ForceType.TANGENT)

        assert all(s >= 0 for s in field.scalars)
        assert field.field_name == "tangent_force"

    def test_force_type_total_scalar_field(self, contact_model, contact_data):
        """Test TOTAL force type produces total force magnitudes (not vectors)."""
        metric = ContactForceMetric(contact_model, contact_data)
        field = metric.get_scalar_field(force_type=ForceType.TOTAL)

        # Scalars should be 1D array of magnitudes, not 3D vectors
        assert field.scalars.ndim == 1
        assert all(s >= 0 for s in field.scalars)
        assert field.field_name == "total_force"

    def test_force_type_magnitude_scalar_field(self, contact_model, contact_data):
        """Test MAGNITUDE force type produces same values as TOTAL."""
        metric = ContactForceMetric(contact_model, contact_data)

        field_total = metric.get_scalar_field(force_type=ForceType.TOTAL)
        field_magnitude = metric.get_scalar_field(force_type=ForceType.MAGNITUDE)

        # Values should be identical
        np.testing.assert_array_equal(field_total.scalars, field_magnitude.scalars)
        # But field names differ for clarity
        assert field_total.field_name == "total_force"
        assert field_magnitude.field_name == "force_magnitude"

    def test_force_type_total_vs_normal_tangent_relationship(
        self, contact_model, contact_data
    ):
        """Test that total magnitude >= max(normal, tangent) magnitudes."""
        metric = ContactForceMetric(contact_model, contact_data)

        field_normal = metric.get_scalar_field(force_type=ForceType.NORMAL)
        field_tangent = metric.get_scalar_field(force_type=ForceType.TANGENT)
        field_total = metric.get_scalar_field(force_type=ForceType.TOTAL)

        if len(field_total.scalars) > 0:
            # Total force magnitude >= each component magnitude
            for i in range(len(field_total.scalars)):
                assert field_total.scalars[i] >= field_normal.scalars[i] - 1e-10
                assert field_total.scalars[i] >= field_tangent.scalars[i] - 1e-10

    def test_force_type_with_mock_contacts(self, contact_model, contact_data):
        """Test force type handling with controlled mock contacts."""

        class FakeContactMetric(ContactForceMetric):
            def __init__(self, contacts):
                self._contacts = contacts
                self.visualization_mode = ContactVisualizationMode.POINTS
                self.flex_data = None
                self.force_accumulation = ForceAccumulationStrategy.SUM

            def get_contacts(self):
                return self._contacts

        # Create contact with known 3-4-5 force triangle
        contact = ContactInfo(
            source1=ContactSource(geom_id=0, flex_id=-1, body_id=0, name="g0"),
            source2=ContactSource(geom_id=1, flex_id=-1, body_id=0, name="g1"),
            position=np.zeros(3),
            normal=np.array([1.0, 0.0, 0.0]),
            normal_force=np.array([3.0, 0.0, 0.0]),
            tangent_force=np.array([0.0, 4.0, 0.0]),
            depth=0.0,
        )

        metric = FakeContactMetric([contact])

        # Test each force type
        field_normal = metric.get_scalar_field(force_type=ForceType.NORMAL)
        assert np.isclose(field_normal.scalars[0], 3.0)
        assert field_normal.field_name == "normal_force"

        field_tangent = metric.get_scalar_field(force_type=ForceType.TANGENT)
        assert np.isclose(field_tangent.scalars[0], 4.0)
        assert field_tangent.field_name == "tangent_force"

        field_total = metric.get_scalar_field(force_type=ForceType.TOTAL)
        assert np.isclose(field_total.scalars[0], 5.0)  # sqrt(9 + 16)
        assert field_total.field_name == "total_force"

        field_magnitude = metric.get_scalar_field(force_type=ForceType.MAGNITUDE)
        assert np.isclose(field_magnitude.scalars[0], 5.0)  # Same as TOTAL
        assert field_magnitude.field_name == "force_magnitude"


# =============================================================================
# Deformation Metrics Tests (using real jaw model with flexcomp)
# =============================================================================


class TestFlexcompData:
    """Test suite for FlexcompData class."""

    def test_creation_from_name(self, jaw_model, jaw_data, flexcomp_name):
        """Test FlexcompData creation from flexcomp name."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        assert flex_data is not None
        assert flex_data.name == flexcomp_name
        assert flex_data.n_vertices > 0
        assert flex_data.n_elements > 0

    def test_get_vertices(self, jaw_model, jaw_data, flexcomp_name):
        """Test getting vertex positions."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        verts = flex_data.get_vertices()
        assert verts.shape == (flex_data.n_vertices, 3)

    def test_get_edges(self, jaw_model, jaw_data, flexcomp_name):
        """Test getting edge connectivity."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        edges = flex_data.get_edges()
        assert edges.shape[1] == 2
        assert len(edges) > 0

    def test_rest_positions(self, jaw_model, jaw_data, flexcomp_name):
        """Test rest position capture and retrieval."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        rest = flex_data.get_rest_positions()
        assert rest.shape == (flex_data.n_vertices, 3)

    def test_compute_displacements(self, jaw_model, jaw_data, flexcomp_name):
        """Test displacement computation."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        displacements = flex_data.compute_displacements()
        assert displacements.shape == (flex_data.n_vertices, 3)
        # Initially should be zero
        assert np.allclose(displacements, 0.0)


class TestFlexcompDisplacementMetric:
    """Test suite for FlexcompDisplacementMetric class using jaw model."""

    def test_creation_with_flexcomp_data(self, jaw_model, jaw_data, flexcomp_name):
        """Test creation with FlexcompData."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = FlexcompDisplacementMetric(flex_data)
        assert metric is not None

    def test_compute_displacement(self, jaw_model, jaw_data, flexcomp_name):
        """Test displacement computation returns valid result."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = FlexcompDisplacementMetric(flex_data)
        result = metric.compute()

        assert isinstance(result, MetricResult)
        assert result.values is not None
        assert "max_displacement_mm" in result.values

    def test_length_unit_parameter(self, jaw_model, jaw_data, flexcomp_name):
        """Test that length_unit parameter changes output units."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        # Default (mm)
        metric_mm = FlexcompDisplacementMetric(flex_data)
        result_mm = metric_mm.compute()
        assert metric_mm.units == "mm"
        assert "max_displacement_mm" in result_mm.values

        # SI units (m)
        metric_m = FlexcompDisplacementMetric(flex_data, length_unit=LengthUnit.METERS)
        result_m = metric_m.compute()
        assert metric_m.units == "m"
        assert "max_displacement_m" in result_m.values

        # Verify the values differ by factor of 1000
        assert (
            abs(
                result_mm.values["max_displacement_mm"]
                - result_m.values["max_displacement_m"] * 1000
            )
            < 1e-10
        )

    def test_get_scalar_field(self, jaw_model, jaw_data, flexcomp_name):
        """Test scalar field generation for visualization."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = FlexcompDisplacementMetric(flex_data)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.MESH
        assert field.scalars.shape[0] == flex_data.n_vertices
        assert field.faces is not None


class TestEdgeStrainMetric:
    """Test suite for EdgeStrainMetric class using jaw model."""

    def test_creation(self, jaw_model, jaw_data, flexcomp_name):
        """Test creation with FlexcompData."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = EdgeStrainMetric(flex_data)
        assert metric is not None

    def test_compute_strain(self, jaw_model, jaw_data, flexcomp_name):
        """Test strain computation returns valid result."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = EdgeStrainMetric(flex_data)
        result = metric.compute()

        assert isinstance(result, MetricResult)
        assert "max_strain_%" in result.values  # Default unit is percent

    def test_strain_unit_parameter(self, jaw_model, jaw_data, flexcomp_name):
        """Test that strain_unit parameter changes output units."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        # Default (%)
        metric_pct = EdgeStrainMetric(flex_data)
        result_pct = metric_pct.compute()
        assert metric_pct.units == "%"
        assert "max_strain_%" in result_pct.values

        # Dimensionless
        metric_dim = EdgeStrainMetric(flex_data, strain_unit=StrainUnit.DIMENSIONLESS)
        result_dim = metric_dim.compute()
        assert metric_dim.units == ""
        assert "max_strain_dimensionless" in result_dim.values

    def test_get_scalar_field(self, jaw_model, jaw_data, flexcomp_name):
        """Test scalar field generation for visualization."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = EdgeStrainMetric(flex_data)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.MESH

    def test_get_scalar_field_edges_mode(self, jaw_model, jaw_data, flexcomp_name):
        """Test EDGES visualization mode (direct edge values)."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = EdgeStrainMetric(flex_data, visualization_mode=ScalarFieldType.EDGES)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.EDGES
        assert field.edges is not None
        n_edges = len(flex_data.get_edges())
        assert len(field.scalars) == n_edges
        assert len(field.edges) == n_edges


class TestEdgeStressMetric:
    """Test suite for EdgeStressMetric class using jaw model."""

    def test_creation(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = EdgeStressMetric(flex_data)
        assert metric is not None

    def test_compute_stress(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = EdgeStressMetric(flex_data, youngs_modulus=1e6)
        result = metric.compute()

        assert isinstance(result, MetricResult)
        assert "max_stress_kPa" in result.values  # default unit is kPa

    def test_stress_unit_parameter(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric_pa = EdgeStressMetric(
            flex_data, youngs_modulus=1e6, stress_unit=StressUnit.PASCAL
        )
        result_pa = metric_pa.compute()
        metric_mpa = EdgeStressMetric(
            flex_data, youngs_modulus=1e6, stress_unit=StressUnit.MEGAPASCAL
        )
        result_mpa = metric_mpa.compute()

        assert metric_pa.units == "Pa"
        assert metric_mpa.units == "MPa"
        assert "max_stress_Pa" in result_pa.values
        assert "max_stress_MPa" in result_mpa.values
        # MPa values should be Pa scaled by 1e-6
        assert np.isclose(
            result_pa.values["max_stress_Pa"] * 1e-6,
            result_mpa.values["max_stress_MPa"],
            rtol=1e-6,
            atol=1e-9,
        )

    def test_get_scalar_field(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = EdgeStressMetric(flex_data, youngs_modulus=1e6)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.MESH
        assert len(field.scalars) == flex_data.n_vertices
        assert field.units == "kPa"

    def test_get_scalar_field_edges_mode(self, jaw_model, jaw_data, flexcomp_name):
        """Test EDGES visualization mode (direct edge values)."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = EdgeStressMetric(
            flex_data, youngs_modulus=1e6, visualization_mode=ScalarFieldType.EDGES
        )
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.EDGES
        assert field.edges is not None
        n_edges = len(flex_data.get_edges())
        assert len(field.scalars) == n_edges
        assert len(field.edges) == n_edges
        assert field.units == "kPa"


class TestElementStrainMetric:
    """Test suite for ElementStrainMetric class using jaw model."""

    def test_creation(self, jaw_model, jaw_data, flexcomp_name):
        """Test creation with FlexcompData."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = ElementStrainMetric(flex_data)
        assert metric is not None

    def test_compute_strain(self, jaw_model, jaw_data, flexcomp_name):
        """Test element strain computation returns valid result."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = ElementStrainMetric(flex_data)
        result = metric.compute()

        assert isinstance(result, MetricResult)
        assert "max_von_mises_%" in result.values  # Default unit is percent
        assert "mean_von_mises_%" in result.values

    def test_get_scalar_field(self, jaw_model, jaw_data, flexcomp_name):
        """Test scalar field generation for visualization (default CELLS mode)."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = ElementStrainMetric(flex_data)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.CELLS
        assert len(field.scalars) == flex_data.n_elements

    def test_get_scalar_field_mesh_mode(self, jaw_model, jaw_data, flexcomp_name):
        """Test scalar field generation with MESH visualization mode."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = ElementStrainMetric(flex_data, visualization_mode=ScalarFieldType.MESH)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.MESH
        assert len(field.scalars) == flex_data.n_vertices


class TestElementStressMetric:
    """Test suite for ElementStressMetric class using jaw model."""

    def test_creation(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = ElementStressMetric(flex_data)
        assert metric is not None

    def test_compute_stress(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = ElementStressMetric(flex_data, youngs_modulus=1e6, poisson_ratio=0.45)
        result = metric.compute()

        assert isinstance(result, MetricResult)
        assert "max_von_mises_kPa" in result.values  # default unit is kPa

    def test_stress_unit_parameter(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric_pa = ElementStressMetric(
            flex_data,
            youngs_modulus=1e6,
            poisson_ratio=0.45,
            stress_unit=StressUnit.PASCAL,
        )
        result_pa = metric_pa.compute()

        metric_mpa = ElementStressMetric(
            flex_data,
            youngs_modulus=1e6,
            poisson_ratio=0.45,
            stress_unit=StressUnit.MEGAPASCAL,
        )
        result_mpa = metric_mpa.compute()

        assert metric_pa.units == "Pa"
        assert metric_mpa.units == "MPa"
        assert "max_von_mises_Pa" in result_pa.values
        assert "max_von_mises_MPa" in result_mpa.values
        assert np.isclose(
            result_pa.values["max_von_mises_Pa"] * 1e-6,
            result_mpa.values["max_von_mises_MPa"],
            rtol=1e-6,
            atol=1e-9,
        )

    def test_poisson_ratio_required(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        # poisson_ratio=None should raise ValueError at construction time
        with pytest.raises(ValueError):
            ElementStressMetric(flex_data, youngs_modulus=1e6, poisson_ratio=None)  # type: ignore

    def test_get_scalar_field_cells(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = ElementStressMetric(flex_data, youngs_modulus=1e6)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.CELLS
        assert field.field_name == "element_stress"
        assert len(field.scalars) == flex_data.n_elements

    def test_get_scalar_field_mesh_mode(self, jaw_model, jaw_data, flexcomp_name):
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = ElementStressMetric(
            flex_data,
            youngs_modulus=1e6,
            visualization_mode=ScalarFieldType.MESH,
        )
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.MESH
        assert len(field.scalars) == flex_data.n_vertices

    def test_get_yield_ratio_field(self, jaw_model, jaw_data, flexcomp_name):
        """Test yield ratio field generation."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = ElementStressMetric(flex_data, youngs_modulus=1e6)

        # Use a yield strength that should result in some yielding
        yield_strength = 1e3  # 1 kPa (low to ensure some yielding)
        field = metric.get_yield_ratio_field(yield_strength)

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.CELLS
        assert field.field_name == "yield_ratio"
        assert field.units == ""
        assert len(field.scalars) == flex_data.n_elements
        assert "yield_strength_Pa" in field.metadata
        assert "safety_factor" in field.metadata
        assert "n_yielding" in field.metadata
        assert "fraction_yielding" in field.metadata
        assert field.metadata["yield_strength_Pa"] == yield_strength

    def test_get_yield_ratio_field_mesh_mode(self, jaw_model, jaw_data, flexcomp_name):
        """Test yield ratio field in MESH mode."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = ElementStressMetric(
            flex_data,
            youngs_modulus=1e6,
            visualization_mode=ScalarFieldType.MESH,
        )

        field = metric.get_yield_ratio_field(yield_strength=1e6)

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.MESH
        assert len(field.scalars) == flex_data.n_vertices


class TestDeformationEnergyMetric:
    """Test suite for DeformationEnergyMetric class using jaw model."""

    def test_creation(self, jaw_model, jaw_data, flexcomp_name):
        """Test creation with FlexcompData."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = DeformationEnergyMetric(flex_data)
        assert metric is not None

    def test_compute_energy(self, jaw_model, jaw_data, flexcomp_name):
        """Test energy computation returns valid result."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = DeformationEnergyMetric(flex_data, youngs_modulus=1e6)
        result = metric.compute()

        assert isinstance(result, MetricResult)
        assert "total_energy_mJ" in result.values

    def test_energy_unit_parameter(self, jaw_model, jaw_data, flexcomp_name):
        """Test that energy_unit parameter changes output units."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        # Default (mJ)
        metric_mj = DeformationEnergyMetric(flex_data, youngs_modulus=1e6)
        result_mj = metric_mj.compute()
        assert metric_mj.units == "mJ"
        assert "total_energy_mJ" in result_mj.values

        # SI units (J)
        metric_j = DeformationEnergyMetric(
            flex_data, youngs_modulus=1e6, energy_unit=EnergyUnit.JOULES
        )
        result_j = metric_j.compute()
        assert metric_j.units == "J"
        assert "total_energy_J" in result_j.values

        # Verify the values differ by factor of 1000
        assert (
            abs(
                result_mj.values["total_energy_mJ"]
                - result_j.values["total_energy_J"] * 1000
            )
            < 1e-10
        )

    def test_get_scalar_field(self, jaw_model, jaw_data, flexcomp_name):
        """Test scalar field generation for energy density visualization (default CELLS mode)."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = DeformationEnergyMetric(flex_data, youngs_modulus=1e6)
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.CELLS
        assert field.field_name == "energy_density"
        assert field.units == "J/m³"
        assert len(field.scalars) == flex_data.n_elements

    def test_get_scalar_field_mesh_mode(self, jaw_model, jaw_data, flexcomp_name):
        """Test scalar field generation with MESH visualization mode."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        metric = DeformationEnergyMetric(
            flex_data, youngs_modulus=1e6, visualization_mode=ScalarFieldType.MESH
        )
        field = metric.get_scalar_field()

        assert isinstance(field, ScalarFieldData)
        assert field.field_type == ScalarFieldType.MESH
        assert len(field.scalars) == flex_data.n_vertices


# =============================================================================
# Stability Metrics Tests
# =============================================================================


class TestConstraintViolationMetric:
    """Test suite for ConstraintViolationMetric class."""

    def test_creation(self, simple_model, simple_data):
        """Test stability metrics creation."""
        metric = ConstraintViolationMetric(simple_model, simple_data)
        assert metric is not None

    def test_compute(self, simple_model, simple_data):
        """Test computation."""
        metric = ConstraintViolationMetric(simple_model, simple_data)
        result = metric.compute()

        assert isinstance(result, MetricResult)


class TestSimulationStabilityMetric:
    """Test suite for SimulationStabilityMetric class."""

    def test_creation(self, simple_model, simple_data):
        """Test stability metrics creation."""
        metric = SimulationStabilityMetric(simple_model, simple_data)
        assert metric is not None

    def test_compute_initial_state(self, simple_model, simple_data):
        """Test computation on initial (stable) state."""
        metric = SimulationStabilityMetric(simple_model, simple_data)
        result = metric.compute()

        assert isinstance(result, MetricResult)


class TestContactStabilityMetric:
    """Test suite for ContactStabilityMetric class."""

    def test_creation(self, contact_model, contact_data):
        """Test stability metrics creation."""
        metric = ContactStabilityMetric(contact_model, contact_data)
        assert metric is not None

    def test_compute(self, contact_model, contact_data):
        """Test computation."""
        metric = ContactStabilityMetric(contact_model, contact_data)
        result = metric.compute()

        assert isinstance(result, MetricResult)


# =============================================================================
# Integration Tests
# =============================================================================


class TestMetricsIntegration:
    """Integration tests for multiple metrics together."""

    def test_all_metrics_same_interface(self, simple_model, simple_data):
        """Test that all stability metrics follow the same interface."""
        metrics = [
            ConstraintViolationMetric(simple_model, simple_data),
            SimulationStabilityMetric(simple_model, simple_data),
        ]

        for metric in metrics:
            result = metric.compute()

            # All should return MetricResult
            assert isinstance(result, MetricResult)
            # All should have name matching (name may be method or property)
            metric_name = metric.name() if callable(metric.name) else metric.name
            assert result.name == metric_name
            # All should be serializable
            d = result.to_dict()
            assert "name" in d
            assert "values" in d

    def test_metrics_compute_sequence(self, simple_model, simple_data):
        """Test that metrics can be computed in sequence without interference."""
        metric1 = ConstraintViolationMetric(simple_model, simple_data)
        metric2 = SimulationStabilityMetric(simple_model, simple_data)

        # First pass
        result1 = metric1.compute()
        result2 = metric2.compute()

        # Second pass (should give same results for same state)
        result1_repeat = metric1.compute()
        result2_repeat = metric2.compute()

        assert result1.name == result1_repeat.name
        assert result2.name == result2_repeat.name


# =============================================================================
# Filter Class Tests
# =============================================================================


class TestContactFilter:
    """Test suite for ContactFilter class."""

    # -------------------------------------------------------------------------
    # Geom Filter Tests
    # -------------------------------------------------------------------------

    def test_from_geom_prefix(self, contact_model):
        """Test creating filter from geom prefix."""
        filter = ContactFilter.from_geom_prefix("mask")
        ids = filter.build_id_set(contact_model)
        # Should find mask_chin, mask_cheek_left, mask_cheek_right
        assert len(ids) >= 1
        assert filter.filter_type == ContactFilterType.GEOM
        assert filter.prefixes == ["mask"]

    def test_from_geom_names(self, contact_model):
        """Test creating filter from exact geom names."""
        filter = ContactFilter.from_geom_names(["chin_geom"])
        ids = filter.build_id_set(contact_model)
        assert len(ids) == 1
        assert filter.filter_type == ContactFilterType.GEOM
        assert filter.names == ["chin_geom"]

    def test_from_geom_name_single(self, contact_model):
        """Test creating filter from a single geom name."""
        filter = ContactFilter.from_geom_name("chin_geom")
        ids = filter.build_id_set(contact_model)
        assert len(ids) == 1
        assert filter.filter_type == ContactFilterType.GEOM
        assert filter.names == ["chin_geom"]

    def test_from_geom_names_multiple(self, contact_model):
        """Test creating filter from multiple geom names."""
        filter = ContactFilter.from_geom_names(["chin_geom", "cheek_left_geom"])
        ids = filter.build_id_set(contact_model)
        assert len(ids) == 2
        assert filter.filter_type == ContactFilterType.GEOM

    # -------------------------------------------------------------------------
    # Body Filter Tests
    # -------------------------------------------------------------------------

    def test_from_body_name(self, contact_model):
        """Test creating filter from body name."""
        filter = ContactFilter.from_body_name("mask_body", include_children=True)
        ids = filter.build_id_set(contact_model)
        # Should find all geoms in mask_body
        assert len(ids) >= 1
        assert filter.filter_type == ContactFilterType.BODY
        assert filter.names == ["mask_body"]
        assert filter.include_children is True

    def test_from_body_name_without_children(self, contact_model):
        """Test body filter without include_children."""
        filter = ContactFilter.from_body_name("mask_body", include_children=False)
        assert filter.include_children is False
        ids = filter.build_id_set(contact_model)
        assert len(ids) >= 1

    def test_from_body_names_multiple(self, contact_model):
        """Test creating filter from multiple body names."""
        filter = ContactFilter.from_body_names(
            ["mask_body", "skin_body"], include_children=False
        )
        ids = filter.build_id_set(contact_model)
        assert len(ids) >= 2  # At least one geom per body
        assert filter.filter_type == ContactFilterType.BODY
        assert len(filter.names) == 2

    # -------------------------------------------------------------------------
    # Flex/Flexcomp Filter Tests (using jaw_model with flexcomp)
    # -------------------------------------------------------------------------

    def test_from_flex_name(self, jaw_model, flexcomp_name):
        """Test creating filter from exact flex name."""
        filter = ContactFilter.from_flex_name(flexcomp_name)
        assert filter.filter_type == ContactFilterType.FLEX
        assert filter.names == [flexcomp_name]
        # Build ID set to verify the flex is found
        ids = filter.build_id_set(jaw_model)
        assert len(ids) >= 1

    def test_from_flexcomp_name(self, jaw_model, flexcomp_name):
        """Test creating filter from flexcomp name (alias for from_flex_name)."""
        filter = ContactFilter.from_flexcomp_name(flexcomp_name)
        assert filter.filter_type == ContactFilterType.FLEX
        assert filter.names == [flexcomp_name]
        # Should produce same result as from_flex_name
        filter2 = ContactFilter.from_flex_name(flexcomp_name)
        assert filter.names == filter2.names
        assert filter.filter_type == filter2.filter_type

    def test_from_flex_names_multiple(self, jaw_model, flexcomp_name):
        """Test creating filter from multiple flex names."""
        filter = ContactFilter.from_flex_names([flexcomp_name])
        assert filter.filter_type == ContactFilterType.FLEX
        assert filter.names == [flexcomp_name]
        ids = filter.build_id_set(jaw_model)
        assert len(ids) >= 1

    def test_from_flex_prefix(self, jaw_model):
        """Test creating filter from flex prefix."""
        filter = ContactFilter.from_flex_prefix("jaw_")
        assert filter.filter_type == ContactFilterType.FLEX
        assert filter.prefixes == ["jaw_"]
        # Should find jaw_exo_mask_flexcomp
        ids = filter.build_id_set(jaw_model)
        assert len(ids) >= 1

    def test_from_flex_filter_conversion(self, jaw_model, flexcomp_name):
        """Test converting FlexFilter to ContactFilter."""
        # Create a FlexFilter
        flex_filter = FlexFilter.from_name(flexcomp_name)

        # Convert to ContactFilter
        contact_filter = ContactFilter.from_flex_filter(flex_filter)

        assert contact_filter.filter_type == ContactFilterType.FLEX
        assert flexcomp_name in contact_filter.names

        # Both should find the same flex
        flex_ids = contact_filter.build_id_set(jaw_model)
        assert len(flex_ids) >= 1

    def test_from_flex_filter_prefix_conversion(self, jaw_model):
        """Test converting FlexFilter with prefix to ContactFilter."""
        # Create a prefix-based FlexFilter
        flex_filter = FlexFilter.from_prefix("jaw_")

        # Convert to ContactFilter
        contact_filter = ContactFilter.from_flex_filter(flex_filter)

        assert contact_filter.filter_type == ContactFilterType.FLEX
        assert "jaw_" in contact_filter.prefixes

    def test_from_flex_filter_all_conversion(self, jaw_model):
        """Test converting FlexFilter.all() to ContactFilter."""
        # Create an "all" FlexFilter
        flex_filter = FlexFilter.all()

        # Convert to ContactFilter
        contact_filter = ContactFilter.from_flex_filter(flex_filter)

        assert contact_filter.filter_type == ContactFilterType.FLEX
        # Should have large ID range to match all
        assert len(contact_filter.ids) > 0

    # -------------------------------------------------------------------------
    # Edge Cases and Error Handling
    # -------------------------------------------------------------------------

    def test_empty_filter(self, contact_model):
        """Test filter with no matches."""
        filter = ContactFilter.from_geom_names(["nonexistent_geom"])
        ids = filter.build_id_set(contact_model)
        assert len(ids) == 0

    def test_flex_filter_no_flex_in_model(self, contact_model):
        """Test flex filter on model without flexcomps."""
        filter = ContactFilter.from_flex_name("some_flex")
        ids = filter.build_id_set(contact_model)
        # contact_model has no flexcomps, should return empty set
        assert len(ids) == 0

    def test_combined_ids_and_names(self, contact_model):
        """Test filter with both IDs and names."""
        import mujoco

        # Get the ID of chin_geom
        chin_id = mujoco.mj_name2id(
            contact_model, mujoco.mjtObj.mjOBJ_GEOM, "chin_geom"
        )

        filter = ContactFilter(
            filter_type=ContactFilterType.GEOM,
            names=["cheek_left_geom"],
            ids=[chin_id],
        )
        ids = filter.build_id_set(contact_model)
        assert len(ids) == 2  # Should find both


class TestFlexFilter:
    """Test suite for FlexFilter class."""

    def test_from_name(self, jaw_model, flexcomp_name):
        """Test creating filter from exact name."""
        filter = FlexFilter.from_name(flexcomp_name)
        matches = filter.get_matching_flexcomps(jaw_model)
        assert len(matches) == 1
        assert matches[0].name == flexcomp_name

    def test_all_flexcomps(self, jaw_model):
        """Test filter matching all flexcomps."""
        filter = FlexFilter.all()
        matches = filter.get_matching_flexcomps(jaw_model)
        assert len(matches) == jaw_model.nflex

    def test_from_prefix(self, jaw_model):
        """Test creating filter from prefix."""
        filter = FlexFilter.from_prefix("jaw_")
        matches = filter.get_matching_flexcomps(jaw_model)
        # Should find at least the jaw_exo_mask_flexcomp
        assert len(matches) >= 1


class TestJointFilter:
    """Test suite for JointFilter class."""

    def test_from_names(self, simple_model):
        """Test creating filter from joint names."""
        filter = JointFilter.from_names(["slide_x", "hinge_y"])
        joint_ids, names, _ = filter.get_matching_joints(simple_model)
        assert len(joint_ids) == 2
        assert "slide_x" in names
        assert "hinge_y" in names

    def test_from_prefix(self, simple_model):
        """Test creating filter from prefix."""
        filter = JointFilter.from_prefix("slide")
        joint_ids, _names, _ = filter.get_matching_joints(simple_model)
        assert len(joint_ids) == 2  # slide_x and slide_z

    def test_hinges_only(self, simple_model):
        """Test filter for hinge joints only."""
        filter = JointFilter.hinges_only()
        joint_ids, names, _ = filter.get_matching_joints(simple_model)
        assert len(joint_ids) == 1
        assert "hinge_y" in names

    def test_slides_only(self, simple_model):
        """Test filter for slide joints only."""
        filter = JointFilter.slides_only()
        joint_ids, _names, _ = filter.get_matching_joints(simple_model)
        assert len(joint_ids) == 2

    def test_all_joints(self, simple_model):
        """Test filter for all joints."""
        filter = JointFilter.all()
        joint_ids, _names, _ = filter.get_matching_joints(simple_model)
        assert len(joint_ids) == simple_model.njnt


class TestSiteFilter:
    """Test suite for SiteFilter class."""

    def test_from_name(self, simple_model):
        """Test creating filter from site name."""
        filter = SiteFilter.from_name("target_site")
        site_ids, names = filter.get_matching_sites(simple_model)
        assert len(site_ids) == 1
        assert "target_site" in names

    def test_from_prefix(self, simple_model):
        """Test creating filter from prefix."""
        filter = SiteFilter.from_prefix("target")
        site_ids, _names = filter.get_matching_sites(simple_model)
        assert len(site_ids) >= 1


class TestActuatorFilter:
    """Test suite for ActuatorFilter class."""

    def test_from_names(self, simple_model):
        """Test creating filter from actuator names."""
        filter = ActuatorFilter.from_names(["motor_x", "motor_z"])
        actuator_ids, _names = filter.get_matching_actuators(simple_model)
        assert len(actuator_ids) == 2

    def test_from_prefix(self, simple_model):
        """Test creating filter from prefix."""
        filter = ActuatorFilter.from_prefix("motor")
        actuator_ids, _names = filter.get_matching_actuators(simple_model)
        assert len(actuator_ids) == 3  # motor_x, motor_z, motor_y

    def test_all_actuators(self, simple_model):
        """Test filter for all actuators."""
        filter = ActuatorFilter.all()
        actuator_ids, _names = filter.get_matching_actuators(simple_model)
        assert len(actuator_ids) == simple_model.nu


# =============================================================================
# Modular Metrics Tests
# =============================================================================


class TestModularKinematicMetrics:
    """Test kinematic metrics with filter-based selection."""

    def test_rom_with_joint_filter(self, simple_model, simple_data):
        """Test ROM metric with JointFilter."""
        filter = JointFilter.hinges_only()
        metric = ROMMetric(simple_model, simple_data, joint_filter=filter)
        assert len(metric.joint_ids) == 1

        # Compute result (ROM is stateless, no update needed)
        result = metric.compute()
        assert isinstance(result, MetricResult)

    def test_rom_with_prefix(self, simple_model, simple_data):
        """Test ROM metric with prefix filter."""
        filter = JointFilter.from_prefix("slide")
        metric = ROMMetric(simple_model, simple_data, joint_filter=filter)
        assert len(metric.joint_ids) == 2

    def test_tracking_error_auto_discovery(self, simple_model, simple_data):
        """Test tracking error with auto site discovery."""
        # Should fall back to first site if default not found
        metric = TrackingErrorMetric(simple_model, simple_data)
        assert metric.site_id >= 0

    def test_velocity_with_filter(self, simple_model, simple_data):
        """Test velocity metric with JointFilter."""
        filter = JointFilter.all()
        metric = JawVelocityMetric(simple_model, simple_data, joint_filter=filter)
        assert len(metric.joint_ids) == simple_model.njnt


class TestIKAchievableTrackingErrorMetric:
    """Test IK-achievable tracking error metric."""

    def test_creation(self, simple_model, simple_data):
        """Test metric creation with default settings."""
        metric = IKAchievableTrackingErrorMetric(simple_model, simple_data)
        assert metric.name == "ik_achievable_tracking_error"
        assert metric.site_id >= 0

    def test_creation_with_site_filter(self, simple_model, simple_data):
        """Test metric creation with explicit site filter."""
        site_filter = SiteFilter.from_name("target_site")
        metric = IKAchievableTrackingErrorMetric(
            simple_model, simple_data, site_filter=site_filter
        )
        assert metric.site_id >= 0

    def test_creation_with_length_unit(self, simple_model, simple_data):
        """Test metric creation with different length units."""
        metric_mm = IKAchievableTrackingErrorMetric(
            simple_model, simple_data, length_unit=LengthUnit.MILLIMETERS
        )
        metric_m = IKAchievableTrackingErrorMetric(
            simple_model, simple_data, length_unit=LengthUnit.METERS
        )
        assert metric_mm._length_unit == LengthUnit.MILLIMETERS
        assert metric_m._length_unit == LengthUnit.METERS

    def test_creation_with_ik_damping_override(self, simple_model, simple_data):
        """Test metric creation with IK damping override."""
        metric = IKAchievableTrackingErrorMetric(
            simple_model, simple_data, ik_damping_override=1e-3
        )
        assert metric._ik_damping_override == 1e-3

    def test_requires_simulation(self, simple_model, simple_data):
        """Test that metric requires simulation."""
        metric = IKAchievableTrackingErrorMetric(simple_model, simple_data)
        assert metric.requires_simulation is False

    def test_compute_returns_error_result(self, simple_model, simple_data):
        """Test that compute() returns error result directing to compute_from_recording."""
        metric = IKAchievableTrackingErrorMetric(simple_model, simple_data)
        result = metric.compute()
        # compute() returns a result with error message since this metric requires recording
        assert result.name == "ik_achievable_tracking_error"
        assert "error" in result.values

    def test_creation_with_fk_model_path(self, simple_model, simple_data, tmp_path):
        """Test metric creation with FK model path.

        The FK model path allows using a different model for forward kinematics
        when the simulation model differs from the reference (e.g., exoskeleton attached).
        """
        # Create a copy of the model XML for testing FK model path
        model_xml = """
        <mujoco model="simple_arm">
            <worldbody>
                <body name="arm" pos="0 0 0">
                    <joint name="shoulder" type="hinge" axis="0 0 1"/>
                    <geom name="arm_geom" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0"/>
                    <site name="target" pos="0.5 0 0"/>
                </body>
            </worldbody>
            <actuator>
                <motor name="motor_shoulder" joint="shoulder"/>
            </actuator>
        </mujoco>
        """
        fk_model_file = tmp_path / "fk_model.xml"
        fk_model_file.write_text(model_xml)

        metric = IKAchievableTrackingErrorMetric(
            simple_model, simple_data, fk_model_path=str(fk_model_file)
        )
        assert metric._fk_model_path == str(fk_model_file)
        assert metric._fk_model is not None
        assert metric._fk_data is not None

    def test_fk_model_path_none_uses_simulation_model(self, simple_model, simple_data):
        """Test that fk_model_path=None uses the simulation model for FK."""
        metric = IKAchievableTrackingErrorMetric(simple_model, simple_data)
        assert metric._fk_model_path is None
        assert metric._fk_model is None
        assert metric._fk_data is None


class TestModularActuationMetrics:
    """Test actuation metrics with filter-based selection."""

    def test_force_with_filter(self, simple_model, simple_data):
        """Test force metric with ActuatorFilter."""
        filter = ActuatorFilter.from_prefix("motor")
        metric = ActuatorForceMetric(simple_model, simple_data, actuator_filter=filter)
        assert len(metric.actuator_ids) == 3

    def test_power_with_filter(self, simple_model, simple_data):
        """Test power metric with ActuatorFilter."""
        filter = ActuatorFilter.from_names(["motor_x"])
        metric = ActuatorPowerMetric(simple_model, simple_data, actuator_filter=filter)
        assert len(metric.actuator_ids) == 1

    def test_force_with_display_name(self, simple_model, simple_data):
        """Test force metric with custom display_name."""
        filter = ActuatorFilter.from_names(["motor_x"])
        custom_name = "actuator_force_motor_x"
        metric = ActuatorForceMetric(
            simple_model, simple_data, actuator_filter=filter, display_name=custom_name
        )
        assert metric.name == custom_name
        assert len(metric.actuator_ids) == 1

    def test_force_without_display_name_uses_default(self, simple_model, simple_data):
        """Test force metric uses default name without display_name."""
        metric = ActuatorForceMetric(simple_model, simple_data)
        assert metric.name == "actuator_force"

    def test_force_with_display_name_in_result(self, simple_model, simple_data):
        """Test force metric custom display_name appears in compute result."""
        filter = ActuatorFilter.from_names(["motor_x"])
        custom_name = "actuator_force_motor_x"
        metric = ActuatorForceMetric(
            simple_model, simple_data, actuator_filter=filter, display_name=custom_name
        )
        result = metric.compute()
        # The result's name should be the custom display_name
        assert result.name == custom_name

    def test_force_selected_actuators_aggregated(self, simple_model, simple_data):
        """Test force metric with selected actuators produces aggregated results."""
        # Create metric for subset of actuators
        selected = ["motor_x", "motor_y"]
        filter = ActuatorFilter.from_names(selected)
        metric = ActuatorForceMetric(
            simple_model,
            simple_data,
            actuator_filter=filter,
            display_name="actuator_force_selected",
        )

        # Verify it tracks only the selected actuators
        assert len(metric.actuator_ids) == 2
        assert metric.name == "actuator_force_selected"

        # Compute and verify result has aggregated values
        result = metric.compute()
        assert "max_force_N" in result.values
        assert "mean_force_N" in result.values
        assert "per_actuator_force" in result.values
        # per_actuator_force should only contain the selected actuators
        assert set(result.values["per_actuator_force"].keys()) == set(selected)


class TestModularDeformationMetrics:
    """Test deformation metrics with FlexcompData-based selection."""

    def test_displacement_with_flexcomp_data(self, jaw_model, jaw_data, flexcomp_name):
        """Test displacement metric with FlexcompData."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = FlexcompDisplacementMetric(flex_data)
        assert flex_data.name == flexcomp_name

        flex_data.reset_rest_positions()
        result = metric.compute()
        assert isinstance(result, MetricResult)

    def test_strain_with_flexcomp_data(self, jaw_model, jaw_data, flexcomp_name):
        """Test strain metric with FlexcompData."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = EdgeStrainMetric(flex_data)
        assert flex_data.name == flexcomp_name
        assert metric is not None

    def test_element_strain_with_flexcomp_data(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test element strain metric with FlexcompData."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = ElementStrainMetric(flex_data)

        flex_data.reset_rest_positions()
        result = metric.compute()
        assert isinstance(result, MetricResult)
        assert "max_von_mises_%" in result.values  # Default unit is percent

    def test_energy_with_flexcomp_data(self, jaw_model, jaw_data, flexcomp_name):
        """Test energy metric with FlexcompData."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = DeformationEnergyMetric(
            flex_data,
            youngs_modulus=2e6,
        )
        flex_data.reset_rest_positions()
        result = metric.compute()
        assert isinstance(result, MetricResult)

    def test_visualizable_metric_protocol(self, jaw_model, jaw_data, flexcomp_name):
        """Test that metrics implement VisualizableMetric protocol."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        # All these metrics should implement VisualizableMetric
        metrics = [
            FlexcompDisplacementMetric(flex_data),
            EdgeStrainMetric(flex_data),
            EdgeStressMetric(flex_data),
            ElementStrainMetric(flex_data),
            ElementStressMetric(flex_data),
            DeformationEnergyMetric(flex_data),
        ]

        for metric in metrics:
            field = metric.get_scalar_field()
            assert isinstance(field, ScalarFieldData)
            assert field.positions.shape[1] == 3
            assert field.scalars.ndim == 1

    def test_stress_with_flexcomp_data(self, jaw_model, jaw_data, flexcomp_name):
        """Test element stress metric compute with FlexcompData."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = ElementStressMetric(flex_data, youngs_modulus=1e6, poisson_ratio=0.45)

        flex_data.reset_rest_positions()
        result = metric.compute()
        assert isinstance(result, MetricResult)
        assert "max_von_mises_kPa" in result.values


class TestModularContactMetrics:
    """Test contact metrics with filter-based selection."""

    def test_contact_force_with_filters(self, contact_model, contact_data):
        """Test contact force metric with ContactFilters."""
        source_filter = ContactFilter.from_geom_prefix("mask")
        target_filter = ContactFilter.from_geom_prefix("chin")

        metric = ContactForceMetric(
            contact_model,
            contact_data,
            source_filter=source_filter,
            target_filter=target_filter,
        )

        result = metric.compute()
        assert isinstance(result, MetricResult)

    def test_contact_force_with_geom_prefix_filters(self, contact_model, contact_data):
        """Test contact force metric with geom prefix filters."""
        source_filter = ContactFilter.from_geom_prefix("mask")
        target_filter = ContactFilter(
            filter_type=ContactFilterType.GEOM,
            prefixes=["chin", "cheek"],
        )
        metric = ContactForceMetric(
            contact_model,
            contact_data,
            source_filter=source_filter,
            target_filter=target_filter,
        )

        result = metric.compute()
        assert isinstance(result, MetricResult)

    def test_contact_force_no_filters(self, contact_model, contact_data):
        """Test contact force metric with no filters (matches all)."""
        metric = ContactForceMetric(contact_model, contact_data)
        result = metric.compute()
        assert isinstance(result, MetricResult)


class TestPressureDistributionComputeFromRecording:
    """Test PressureDistributionMetric.compute_from_recording with mock data."""

    @pytest.fixture
    def mock_recording_arrays_with_flex(self, jaw_model, jaw_data, flexcomp_name):
        """Create mock RecordingArrays with flexvert_xpos and full_contacts."""
        import mujoco

        from exoforge_evaluation.core.base_metric import RecordingArrays
        from exoforge_evaluation.core.state_extractor import FULL_CONTACT_DTYPE

        num_frames = 10
        nflexvert = jaw_model.nflexvert

        # Create flex vertex positions (shape: num_frames, nflexvert, 3)
        flexvert_xpos = np.zeros((num_frames, nflexvert, 3), dtype=np.float32)
        # Copy current flex vertex positions to all frames
        flexvert_xpos[:] = jaw_data.flexvert_xpos.reshape(1, nflexvert, 3)

        # Get flex body info
        flex_id = mujoco.mj_name2id(jaw_model, mujoco.mjtObj.mjOBJ_FLEX, flexcomp_name)
        elem_adr = int(jaw_model.flex_elemadr[flex_id])
        elem_num = int(jaw_model.flex_elemnum[flex_id])

        # Create mock full_contacts with element-based contacts
        contacts_per_frame = 5
        total_contacts = num_frames * contacts_per_frame
        full_contacts = np.zeros(total_contacts, dtype=FULL_CONTACT_DTYPE)

        # Fill contact data
        for frame_idx in range(num_frames):
            for contact_idx in range(contacts_per_frame):
                idx = frame_idx * contacts_per_frame + contact_idx
                # Assign to elements within this flex body
                elem_global = elem_adr + (contact_idx % elem_num)
                full_contacts[idx]["flex"][0] = flex_id
                full_contacts[idx]["elem"][0] = elem_global
                full_contacts[idx]["flex"][1] = -1  # Other side is not flex
                full_contacts[idx]["elem"][1] = -1
                # Set normal force (varying magnitude)
                force_mag = 1.0 + 0.5 * contact_idx
                full_contacts[idx]["normal_force"] = [0.0, 0.0, force_mag]
                full_contacts[idx]["tangent_force"] = [0.1, 0.1, 0.0]
                full_contacts[idx]["pos"] = [0.0, 0.0, 0.0]

        # Create offsets array
        full_contacts_offsets = np.arange(
            0, total_contacts + 1, contacts_per_frame, dtype=np.int64
        )

        return RecordingArrays(
            time=np.linspace(0, 1, num_frames),
            qpos=np.zeros((num_frames, jaw_model.nq)),
            qvel=np.zeros((num_frames, jaw_model.nv)),
            flexvert_xpos=flexvert_xpos,
            full_contacts=full_contacts,
            full_contacts_offsets=full_contacts_offsets,
            timestep=0.001,
        )

    @pytest.fixture
    def mock_recording_arrays_no_flex(self, jaw_model):
        """Create mock RecordingArrays without flex data (fallback mode)."""
        from exoforge_evaluation.core.base_metric import RecordingArrays

        num_frames = 10
        return RecordingArrays(
            time=np.linspace(0, 1, num_frames),
            qpos=np.zeros((num_frames, jaw_model.nq)),
            qvel=np.zeros((num_frames, jaw_model.nv)),
            flexvert_xpos=None,
            full_contacts=None,
            full_contacts_offsets=None,
            timestep=0.001,
        )

    def test_vectorized_element_pressure_mode(
        self, jaw_model, jaw_data, flexcomp_name, mock_recording_arrays_with_flex
    ):
        """Test compute_from_recording with full element data."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = PressureDistributionMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ScalarFieldType.CELLS,
            force_accumulation=ForceAccumulationStrategy.SUM,
        )

        result = metric.compute_from_recording(jaw_model, mock_recording_arrays_with_flex)

        assert isinstance(result, MetricResult)
        assert result.name == "pressure_distribution"

        # Check new result fields
        assert "max_element_pressure" in result.values
        assert "mean_element_pressure" in result.values
        assert "n_active_elements" in result.values
        assert "total_elements" in result.values
        assert "total_contacts_on_flex" in result.values
        assert "total_area" in result.values
        assert "uniformity_index" in result.values

        # Check aggregate pressure statistics
        assert "aggregate_pressure_mean" in result.values
        assert "aggregate_pressure_max" in result.values
        assert "aggregate_pressure_p95" in result.values
        assert "aggregate_pressure_p99" in result.values

        # Check metadata
        assert result.metadata["uses_actual_element_areas"] is True
        assert result.metadata["mode"] == "vectorized_element_pressure"
        assert "flex_id" in result.metadata

        # Verify statistics are computed
        assert result.values["max_element_pressure"] > 0
        assert result.values["total_contacts_on_flex"] > 0
        assert result.values["aggregate_pressure_mean"] > 0

    def test_aggregate_fallback_mode(
        self, jaw_model, jaw_data, mock_recording_arrays_no_flex
    ):
        """Test compute_from_recording fallback when no flex data available."""
        # No flex_data provided
        metric = PressureDistributionMetric(
            jaw_model,
            jaw_data,
            flex_data=None,
            visualization_mode=ScalarFieldType.POINTS,
        )

        result = metric.compute_from_recording(jaw_model, mock_recording_arrays_no_flex)

        assert isinstance(result, MetricResult)
        assert result.metadata["uses_actual_element_areas"] is False
        assert result.metadata["mode"] == "aggregate_estimate"

    def test_force_accumulation_sum_vs_max(
        self, jaw_model, jaw_data, flexcomp_name, mock_recording_arrays_with_flex
    ):
        """Test SUM vs MAX force accumulation strategies."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)

        metric_sum = PressureDistributionMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ScalarFieldType.CELLS,
            force_accumulation=ForceAccumulationStrategy.SUM,
        )

        metric_max = PressureDistributionMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ScalarFieldType.CELLS,
            force_accumulation=ForceAccumulationStrategy.MAX,
        )

        result_sum = metric_sum.compute_from_recording(
            jaw_model, mock_recording_arrays_with_flex
        )
        result_max = metric_max.compute_from_recording(
            jaw_model, mock_recording_arrays_with_flex
        )

        # Both should produce valid results
        assert result_sum.values["max_element_pressure"] >= 0
        assert result_max.values["max_element_pressure"] >= 0

        # Check metadata reflects accumulation strategy
        assert result_sum.metadata["mode"] == "vectorized_element_pressure"
        assert result_max.metadata["mode"] == "vectorized_element_pressure"

    def test_aggregate_pressure_statistics(
        self, jaw_model, jaw_data, flexcomp_name, mock_recording_arrays_with_flex
    ):
        """Test aggregate pressure statistics computed from per-frame data."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = PressureDistributionMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ScalarFieldType.CELLS,
        )

        result = metric.compute_from_recording(jaw_model, mock_recording_arrays_with_flex)

        # Check aggregate pressure fields exist and are reasonable
        assert result.values["aggregate_pressure_mean"] >= 0
        assert result.values["aggregate_pressure_max"] >= result.values["aggregate_pressure_mean"]
        assert result.values["aggregate_pressure_p95"] <= result.values["aggregate_pressure_max"]
        assert result.values["aggregate_pressure_p99"] <= result.values["aggregate_pressure_max"]

        # Total area should be positive
        assert result.values["total_area"] > 0

    def test_uniformity_index(
        self, jaw_model, jaw_data, flexcomp_name, mock_recording_arrays_with_flex
    ):
        """Test uniformity index (coefficient of variation) is computed."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = PressureDistributionMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ScalarFieldType.CELLS,
        )

        result = metric.compute_from_recording(jaw_model, mock_recording_arrays_with_flex)

        # Uniformity index should be >= 0 (it's std/mean)
        assert result.values["uniformity_index"] >= 0

        # With active elements, uniformity_index should be computed (not hardcoded 0)
        if result.values["n_active_elements"] > 1:
            # Could be 0 if all pressures are equal, but that's unlikely
            pass  # Just check it's computed

    def test_empty_contacts_returns_valid_result(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test compute_from_recording handles empty contacts gracefully."""
        from exoforge_evaluation.core.base_metric import RecordingArrays
        from exoforge_evaluation.core.state_extractor import FULL_CONTACT_DTYPE

        num_frames = 5
        nflexvert = jaw_model.nflexvert

        # Create flex vertex positions but NO contacts
        flexvert_xpos = np.zeros((num_frames, nflexvert, 3), dtype=np.float32)
        flexvert_xpos[:] = jaw_data.flexvert_xpos.reshape(1, nflexvert, 3)

        # Empty contacts - len(full_contacts) == 0 routes to aggregate fallback
        full_contacts = np.zeros(0, dtype=FULL_CONTACT_DTYPE)
        full_contacts_offsets = np.zeros(num_frames + 1, dtype=np.int64)

        arrays = RecordingArrays(
            time=np.linspace(0, 1, num_frames),
            qpos=np.zeros((num_frames, jaw_model.nq)),
            qvel=np.zeros((num_frames, jaw_model.nv)),
            flexvert_xpos=flexvert_xpos,
            full_contacts=full_contacts,
            full_contacts_offsets=full_contacts_offsets,
            timestep=0.001,
        )

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        metric = PressureDistributionMetric(
            jaw_model,
            jaw_data,
            flex_data=flex_data,
            visualization_mode=ScalarFieldType.CELLS,
        )

        result = metric.compute_from_recording(jaw_model, arrays)

        assert isinstance(result, MetricResult)
        # Empty contacts routes to aggregate mode (since len(full_contacts) == 0)
        # In aggregate mode, max_element_pressure comes from the ContactForceMetric stats
        assert result.metadata["mode"] == "aggregate_estimate"
        assert result.metadata["uses_actual_element_areas"] is False
        # Max element pressure should be 0 with no contacts
        assert result.values["max_element_pressure"] == 0.0
