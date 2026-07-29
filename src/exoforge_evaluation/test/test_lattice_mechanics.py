#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
"""
Tests for Lattice Mechanics and Material Property Mapping
=========================================================

Tests the Cauchy-Born homogenization utilities for mapping between
constraint-based and continuum material properties in MuJoCo flexcomps.

Covers:
    - FlexcompModel enum
    - MeshQuality dataclass and correction factors (χ_ν, χ_E)
    - estimate_effective_poisson_ratio() - lattice to continuum ν
    - estimate_youngs_modulus_from_stiffness() - lattice to continuum E
    - estimate_constraint_params_from_material() - continuum to lattice k
    - ConstraintSolverParams dataclass
    - FlexcompData.compute_mesh_quality() method
    - FlexcompData.detect_model_type() method

Mathematical Background:
    These tests verify the Cauchy-Born homogenization formulas:

    2D Triangular Lattice:
        E_eff = (2/√3) · (k/t) · χ_E  ≈ 1.155 · (k/t) · χ_E
        ν_eff = (1/3) · χ_ν

    3D Tetrahedral Lattice:
        E_eff = (8/9√2) · (k/L) · χ_E  ≈ 0.629 · (k/L) · χ_E
        ν_eff = (1/4) · χ_ν

    Correction Factors:
        χ_ν = max(0, 1 - 3·σ_α²)
        χ_E = 1 / (1 + σ_θ²)
"""

import numpy as np
import pytest

from exoforge_evaluation.metrics.deformation_metrics import (
    ConstraintEnergyMetric,
    ConstraintSolverParams,
    EnergyUnit,
    FlexcompModel,
    MeshQuality,
    SolrefFormat,
    estimate_constraint_params_from_material,
    estimate_effective_poisson_ratio,
    estimate_youngs_modulus_from_stiffness,
)

# =============================================================================
# FlexcompModel Enum Tests
# =============================================================================


class TestFlexcompModel:
    """Tests for FlexcompModel enum."""

    def test_enum_values(self):
        """Test that all expected enum values exist."""
        assert FlexcompModel.CONSTRAINT.value == "constraint"
        assert FlexcompModel.CONTINUUM.value == "continuum"
        assert FlexcompModel.HYBRID.value == "hybrid"
        assert FlexcompModel.UNKNOWN.value == "unknown"

    def test_enum_iteration(self):
        """Test that enum has exactly 4 members."""
        members = list(FlexcompModel)
        assert len(members) == 4

    def test_enum_comparison(self):
        """Test enum comparison works correctly."""
        model = FlexcompModel.CONSTRAINT
        assert model == FlexcompModel.CONSTRAINT
        assert model != FlexcompModel.CONTINUUM


# =============================================================================
# SolrefFormat Enum Tests
# =============================================================================


class TestSolrefFormat:
    """Tests for SolrefFormat enum."""

    def test_enum_values(self):
        """Test that both expected enum values exist."""
        assert SolrefFormat.DIRECT.value == "direct"
        assert SolrefFormat.TIMECONST.value == "timeconst"

    def test_enum_iteration(self):
        """Test that enum has exactly 2 members."""
        members = list(SolrefFormat)
        assert len(members) == 2

    def test_enum_comparison(self):
        """Test enum comparison works correctly."""
        fmt = SolrefFormat.DIRECT
        assert fmt == SolrefFormat.DIRECT
        assert fmt != SolrefFormat.TIMECONST


# =============================================================================
# MeshQuality Dataclass Tests
# =============================================================================


class TestMeshQuality:
    """Tests for MeshQuality dataclass and correction factors."""

    def test_ideal_mesh_2d(self):
        """Test ideal 2D triangular mesh has χ_ν = χ_E = 1.0."""
        quality = MeshQuality(
            angle_variance=0.0,
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi / 3,  # 60°
            dim=2,
        )
        assert quality.chi_nu == 1.0
        assert quality.chi_E == 1.0
        assert len(quality.warnings) == 0

    def test_ideal_mesh_3d(self):
        """Test ideal 3D tetrahedral mesh has χ_ν = χ_E = 1.0."""
        ideal_dihedral = np.arccos(1.0 / 3.0)  # ~70.53°
        quality = MeshQuality(
            angle_variance=0.0,
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=ideal_dihedral,
            dim=3,
        )
        assert quality.chi_nu == 1.0
        assert quality.chi_E == 1.0
        assert len(quality.warnings) == 0

    def test_chi_nu_formula(self):
        """Test χ_ν = max(0, 1 - 3·σ_α²) formula."""
        # σ² = 0.1 → χ_ν = 1 - 0.3 = 0.7
        quality = MeshQuality(
            angle_variance=0.1,
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi / 3,
            dim=2,
        )
        assert pytest.approx(quality.chi_nu, rel=1e-6) == 0.7

    def test_chi_nu_clamped_to_zero(self):
        """Test χ_ν is clamped to 0 for high variance."""
        # σ² = 0.5 → 1 - 1.5 = -0.5 → clamped to 0
        quality = MeshQuality(
            angle_variance=0.5,
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi / 3,
            dim=2,
        )
        assert quality.chi_nu == 0.0

    def test_chi_E_formula(self):
        """Test χ_E = 1 / (1 + σ_θ²) formula."""
        # σ² = 0.1 → χ_E = 1/1.1 ≈ 0.909
        quality = MeshQuality(
            angle_variance=0.1,
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi / 3,
            dim=2,
        )
        assert pytest.approx(quality.chi_E, rel=1e-6) == 1.0 / 1.1

    def test_auxetic_warning(self):
        """Test warning for obtuse angles > 120°."""
        quality = MeshQuality(
            angle_variance=0.0,
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=2.2,  # ~126° > 120°
            dim=2,
        )
        warnings = quality.warnings
        assert len(warnings) >= 1
        assert any("auxetic" in w.lower() for w in warnings)

    def test_high_aspect_ratio_warning(self):
        """Test warning for high aspect ratio elements."""
        quality = MeshQuality(
            angle_variance=0.0,
            aspect_ratio_mean=4.0,  # > 3.0 threshold
            edge_length_variance=0.0,
            max_angle=np.pi / 3,
            dim=2,
        )
        warnings = quality.warnings
        assert len(warnings) >= 1
        assert any("aspect ratio" in w.lower() for w in warnings)

    def test_high_edge_variance_warning(self):
        """Test warning for non-uniform edge lengths."""
        quality = MeshQuality(
            angle_variance=0.0,
            aspect_ratio_mean=1.0,
            edge_length_variance=0.6,  # > 0.5 threshold
            max_angle=np.pi / 3,
            dim=2,
        )
        warnings = quality.warnings
        assert len(warnings) >= 1
        assert any("edge length" in w.lower() for w in warnings)

    def test_chi_nu_clamped_warning(self):
        """Test warning when angle variance exceeds 1/3."""
        quality = MeshQuality(
            angle_variance=0.4,  # > 1/3
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi / 3,
            dim=2,
        )
        warnings = quality.warnings
        assert len(warnings) >= 1
        assert any("clamped" in w.lower() for w in warnings)

    def test_multiple_warnings(self):
        """Test that multiple warnings can be triggered."""
        quality = MeshQuality(
            angle_variance=0.5,  # High variance
            aspect_ratio_mean=5.0,  # High aspect ratio
            edge_length_variance=0.7,  # High edge variance
            max_angle=2.5,  # Obtuse angle
            dim=2,
        )
        warnings = quality.warnings
        assert len(warnings) >= 3  # At least 3 warnings


# =============================================================================
# Poisson Ratio Estimation Tests
# =============================================================================


class TestEstimateEffectivePoissonRatio:
    """Tests for estimate_effective_poisson_ratio function."""

    def test_ideal_2d_mesh(self):
        """Test ideal 2D mesh gives ν = 1/3."""
        nu = estimate_effective_poisson_ratio(dim=2)
        assert pytest.approx(nu, rel=1e-6) == 1.0 / 3.0

    def test_ideal_3d_mesh(self):
        """Test ideal 3D mesh gives ν = 1/4."""
        nu = estimate_effective_poisson_ratio(dim=3)
        assert pytest.approx(nu, rel=1e-6) == 1.0 / 4.0

    def test_with_mesh_quality_correction(self):
        """Test mesh quality correction is applied."""
        quality = MeshQuality(
            angle_variance=0.1,  # χ_ν = 0.7
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi / 3,
            dim=2,
        )
        nu = estimate_effective_poisson_ratio(dim=2, mesh_quality=quality)
        expected = (1.0 / 3.0) * 0.7  # ν₀ · χ_ν
        assert pytest.approx(nu, rel=1e-6) == expected

    def test_invalid_dim_raises(self):
        """Test that invalid dimension raises ValueError."""
        with pytest.raises(ValueError, match="dim must be 2 or 3"):
            estimate_effective_poisson_ratio(dim=1)
        with pytest.raises(ValueError, match="dim must be 2 or 3"):
            estimate_effective_poisson_ratio(dim=4)

    def test_clamped_to_valid_range(self):
        """Test result is clamped to [0, 0.499]."""
        # High variance → chi_nu = 0 → nu = 0
        quality = MeshQuality(
            angle_variance=1.0,  # χ_ν = max(0, 1-3) = 0
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi / 3,
            dim=2,
        )
        nu = estimate_effective_poisson_ratio(dim=2, mesh_quality=quality)
        assert nu >= 0.0
        assert nu < 0.5


# =============================================================================
# Young's Modulus Estimation Tests
# =============================================================================


class TestEstimateYoungsModulusFromStiffness:
    """Tests for estimate_youngs_modulus_from_stiffness function."""

    def test_2d_ideal_mesh(self):
        """Test 2D formula: E = (2/√3) · (k/t)."""
        k = 1000.0  # N/m
        t = 0.002  # 2mm
        E = estimate_youngs_modulus_from_stiffness(
            edge_stiffness=k,
            thickness=t,
            dim=2,
        )
        # E = (2/√3) · (1000/0.002) = 1.1547 · 500000 ≈ 577350 Pa
        expected = (2.0 / np.sqrt(3.0)) * (k / t)
        assert pytest.approx(E, rel=1e-6) == expected

    def test_3d_ideal_mesh(self):
        """Test 3D formula: E = (8/9√2) · (k/L)."""
        k = 1000.0  # N/m
        L = 0.01  # 10mm characteristic length
        E = estimate_youngs_modulus_from_stiffness(
            edge_stiffness=k,
            thickness=L,
            dim=3,
        )
        # E = (8/9√2) · (1000/0.01) = 0.6285 · 100000 ≈ 62850 Pa
        expected = (8.0 / (9.0 * np.sqrt(2.0))) * (k / L)
        assert pytest.approx(E, rel=1e-6) == expected

    def test_with_mesh_quality_correction(self):
        """Test mesh quality correction is applied."""
        quality = MeshQuality(
            angle_variance=0.1,  # χ_E = 1/1.1 ≈ 0.909
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi / 3,
            dim=2,
        )
        k = 1000.0
        t = 0.002
        E = estimate_youngs_modulus_from_stiffness(
            edge_stiffness=k,
            thickness=t,
            dim=2,
            mesh_quality=quality,
        )
        expected = (2.0 / np.sqrt(3.0)) * (k / t) * quality.chi_E
        assert pytest.approx(E, rel=1e-6) == expected

    def test_invalid_dim_raises(self):
        """Test that invalid dimension raises ValueError."""
        with pytest.raises(ValueError, match="dim must be 2 or 3"):
            estimate_youngs_modulus_from_stiffness(
                edge_stiffness=1000.0,
                thickness=0.002,
                dim=1,
            )

    def test_invalid_thickness_raises(self):
        """Test that non-positive thickness raises ValueError."""
        with pytest.raises(ValueError, match="thickness must be positive"):
            estimate_youngs_modulus_from_stiffness(
                edge_stiffness=1000.0,
                thickness=0.0,
                dim=2,
            )
        with pytest.raises(ValueError, match="thickness must be positive"):
            estimate_youngs_modulus_from_stiffness(
                edge_stiffness=1000.0,
                thickness=-0.001,
                dim=2,
            )


# =============================================================================
# Constraint Parameter Estimation Tests (Inverse Mapping)
# =============================================================================


class TestEstimateConstraintParamsFromMaterial:
    """Tests for estimate_constraint_params_from_material function."""

    def test_returns_constraint_solver_params(self):
        """Test that function returns ConstraintSolverParams."""
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
        )
        assert isinstance(params, ConstraintSolverParams)

    def test_2d_inverse_formula(self):
        """Test 2D inverse: k = E · t · (√3/2)."""
        E = 1e6  # 1 MPa
        t = 0.002  # 2mm
        params = estimate_constraint_params_from_material(
            youngs_modulus=E,
            thickness=t,
            dim=2,
        )
        # k = E · t · (√3/2) = 1e6 · 0.002 · 0.866 = 1732 N/m
        expected_k = E * t * (np.sqrt(3.0) / 2.0)
        assert pytest.approx(params.edge_stiffness, rel=1e-6) == expected_k

    def test_3d_inverse_formula(self):
        """Test 3D inverse: k = E · L · (9√2/8)."""
        E = 1e6  # 1 MPa
        L = 0.01  # 10mm characteristic length
        params = estimate_constraint_params_from_material(
            youngs_modulus=E,
            thickness=L,
            dim=3,
        )
        # k = E · L · (9√2/8) = 1e6 · 0.01 · 1.591 = 15910 N/m
        expected_k = E * L * (9.0 * np.sqrt(2.0) / 8.0)
        assert pytest.approx(params.edge_stiffness, rel=1e-6) == expected_k

    def test_round_trip_2d(self):
        """Test round-trip: E → k → E gives original E (2D)."""
        E_original = 1e6
        t = 0.002

        # Forward: E → k
        params = estimate_constraint_params_from_material(
            youngs_modulus=E_original,
            thickness=t,
            dim=2,
        )

        # Backward: k → E
        E_recovered = estimate_youngs_modulus_from_stiffness(
            edge_stiffness=params.edge_stiffness,
            thickness=t,
            dim=2,
        )

        assert pytest.approx(E_recovered, rel=1e-6) == E_original

    def test_round_trip_3d(self):
        """Test round-trip: E → k → E gives original E (3D)."""
        E_original = 1e6
        L = 0.01

        # Forward: E → k
        params = estimate_constraint_params_from_material(
            youngs_modulus=E_original,
            thickness=L,
            dim=3,
        )

        # Backward: k → E
        E_recovered = estimate_youngs_modulus_from_stiffness(
            edge_stiffness=params.edge_stiffness,
            thickness=L,
            dim=3,
        )

        assert pytest.approx(E_recovered, rel=1e-6) == E_original

    def test_solref_format(self):
        """Test solref_direct is tuple of (-k, -damping)."""
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
        )
        # Test DIRECT format (negative values)
        assert isinstance(params.solref_direct, tuple)
        assert len(params.solref_direct) == 2
        assert params.solref_direct[0] < 0  # -stiffness
        assert params.solref_direct[1] < 0  # -damping
        assert params.solref_direct[0] == pytest.approx(
            -params.edge_stiffness, rel=1e-6
        )

        # Test TIMECONST format (positive values)
        assert isinstance(params.solref_timeconst, tuple)
        assert len(params.solref_timeconst) == 2
        assert params.solref_timeconst[0] > 0  # timeconst
        assert params.solref_timeconst[1] > 0  # dampratio

    def test_solimp_default(self):
        """Test default solimp values."""
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
        )
        assert params.solimp == (0.9, 0.95, 0.001, 0.5, 2.0)

    def test_custom_solimp(self):
        """Test custom solimp is preserved."""
        custom_solimp = (0.8, 0.9, 0.002, 0.6, 3.0)
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
            solimp=custom_solimp,
        )
        assert params.solimp == custom_solimp

    def test_effective_poisson_ratio_2d(self):
        """Test effective Poisson ratio is ~1/3 for 2D."""
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
        )
        assert pytest.approx(params.effective_poisson_ratio, rel=1e-6) == 1.0 / 3.0

    def test_effective_poisson_ratio_3d(self):
        """Test effective Poisson ratio is ~1/4 for 3D."""
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.01,
            dim=3,
        )
        assert pytest.approx(params.effective_poisson_ratio, rel=1e-6) == 1.0 / 4.0

    def test_poisson_mismatch_warning(self):
        """Test warning when target ν differs from lattice-intrinsic ν."""
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
            target_poisson_ratio=0.45,  # Silicone-like, differs from 1/3
        )
        assert params.poisson_ratio_warning is not None
        assert "differs" in params.poisson_ratio_warning.lower()

    def test_no_warning_for_matching_poisson(self):
        """Test no warning when target ν matches lattice-intrinsic ν."""
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
            target_poisson_ratio=1.0 / 3.0,  # Matches 2D lattice
        )
        assert params.poisson_ratio_warning is None

    def test_damping_ratio(self):
        """Test custom damping ratio affects damping coefficient."""
        params_crit = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
            damping_ratio=1.0,  # Critical damping
        )
        params_under = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
            damping_ratio=0.5,  # Underdamped
        )
        # Damping coefficient scales with damping_ratio
        assert params_crit.damping_coefficient > params_under.damping_coefficient
        # DIRECT format: more damping = more negative
        assert params_crit.solref_direct[1] < params_under.solref_direct[1]
        assert params_crit.damping_ratio == 1.0
        assert params_under.damping_ratio == 0.5

    def test_invalid_youngs_modulus_raises(self):
        """Test that non-positive E raises ValueError."""
        with pytest.raises(ValueError, match="youngs_modulus must be positive"):
            estimate_constraint_params_from_material(
                youngs_modulus=0.0,
                thickness=0.002,
                dim=2,
            )
        with pytest.raises(ValueError, match="youngs_modulus must be positive"):
            estimate_constraint_params_from_material(
                youngs_modulus=-1e6,
                thickness=0.002,
                dim=2,
            )

    def test_invalid_thickness_raises(self):
        """Test that non-positive thickness raises ValueError."""
        with pytest.raises(ValueError, match="thickness must be positive"):
            estimate_constraint_params_from_material(
                youngs_modulus=1e6,
                thickness=0.0,
                dim=2,
            )

    def test_invalid_dim_raises(self):
        """Test that invalid dimension raises ValueError."""
        with pytest.raises(ValueError, match="dim must be 2 or 3"):
            estimate_constraint_params_from_material(
                youngs_modulus=1e6,
                thickness=0.002,
                dim=1,
            )

    def test_with_mesh_quality_correction(self):
        """Test mesh quality correction affects edge stiffness."""
        quality = MeshQuality(
            angle_variance=0.1,  # χ_E = 1/1.1 ≈ 0.909
            aspect_ratio_mean=1.0,
            edge_length_variance=0.0,
            max_angle=np.pi / 3,
            dim=2,
        )

        params_ideal = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
        )
        params_corrected = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
            mesh_quality=quality,
        )

        # Corrected stiffness should be higher (dividing by χ_E < 1)
        assert params_corrected.edge_stiffness > params_ideal.edge_stiffness
        ratio = params_corrected.edge_stiffness / params_ideal.edge_stiffness
        expected_ratio = 1.0 / quality.chi_E
        assert pytest.approx(ratio, rel=1e-6) == expected_ratio


# =============================================================================
# ConstraintSolverParams Dataclass Tests
# =============================================================================


class TestConstraintSolverParams:
    """Tests for ConstraintSolverParams dataclass."""

    def test_all_fields_present(self):
        """Test all required fields are accessible."""
        params = ConstraintSolverParams(
            edge_stiffness=1000.0,
            damping_coefficient=50.0,
            damping_ratio=1.0,
            time_constant=0.04,
            time_constant_unclamped=0.04,
            solref_direct=(-1000.0, -50.0),
            solref_timeconst=(0.04, 1.0),
            solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
            target_youngs_modulus=1e6,
            effective_poisson_ratio=1.0 / 3.0,
            poisson_ratio_warning=None,
        )
        assert params.edge_stiffness == 1000.0
        assert params.damping_coefficient == 50.0
        assert params.damping_ratio == 1.0
        assert params.time_constant == 0.04
        assert params.time_constant_unclamped == 0.04
        assert params.solref_direct == (-1000.0, -50.0)
        assert params.solref_timeconst == (0.04, 1.0)
        assert len(params.solimp) == 5
        assert params.target_youngs_modulus == 1e6
        assert params.effective_poisson_ratio == pytest.approx(1.0 / 3.0, rel=1e-6)
        assert params.poisson_ratio_warning is None

    def test_optional_warning_field(self):
        """Test poisson_ratio_warning can be set."""
        params = ConstraintSolverParams(
            edge_stiffness=1000.0,
            damping_coefficient=50.0,
            damping_ratio=1.0,
            time_constant=0.04,
            time_constant_unclamped=0.04,
            solref_direct=(-1000.0, -50.0),
            solref_timeconst=(0.04, 1.0),
            solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
            target_youngs_modulus=1e6,
            effective_poisson_ratio=1.0 / 3.0,
            poisson_ratio_warning="Test warning message",
        )
        assert params.poisson_ratio_warning == "Test warning message"

    def test_solref_formats_consistency(self):
        """Test that both solref formats are internally consistent."""
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
            damping_ratio=1.0,
        )
        # DIRECT format has negative values
        assert params.solref_direct[0] < 0
        assert params.solref_direct[1] < 0

        # TIMECONST format has positive values
        assert params.solref_timeconst[0] > 0
        assert params.solref_timeconst[1] > 0

        # DIRECT stiffness should match edge_stiffness
        assert params.solref_direct[0] == pytest.approx(
            -params.edge_stiffness, rel=1e-6
        )

        # DIRECT damping should match damping_coefficient
        assert params.solref_direct[1] == pytest.approx(
            -params.damping_coefficient, rel=1e-6
        )

        # TIMECONST dampratio should match damping_ratio
        assert params.solref_timeconst[1] == pytest.approx(
            params.damping_ratio, rel=1e-6
        )

        # time_constant should match solref_timeconst[0]
        assert params.time_constant == pytest.approx(
            params.solref_timeconst[0], rel=1e-6
        )


# =============================================================================
# FlexcompData Mesh Quality Tests (requires real model)
# =============================================================================


class TestFlexcompDataMeshQuality:
    """Tests for FlexcompData.compute_mesh_quality() method."""

    def test_compute_mesh_quality_returns_mesh_quality(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test compute_mesh_quality returns MeshQuality instance."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        quality = flex_data.compute_mesh_quality()

        assert isinstance(quality, MeshQuality)

    def test_mesh_quality_has_valid_values(self, jaw_model, jaw_data, flexcomp_name):
        """Test computed mesh quality has physically reasonable values."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        quality = flex_data.compute_mesh_quality()

        # Angle variance should be non-negative
        assert quality.angle_variance >= 0.0
        # Aspect ratio should be >= 1.0
        assert quality.aspect_ratio_mean >= 1.0
        # Edge length variance should be non-negative
        assert quality.edge_length_variance >= 0.0
        # Max angle should be positive and < π
        assert 0.0 < quality.max_angle < np.pi
        # Dimension should match mesh
        assert quality.dim == flex_data.dim

    def test_mesh_quality_is_cached(self, jaw_model, jaw_data, flexcomp_name):
        """Test that mesh quality is cached after first computation."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)

        quality1 = flex_data.compute_mesh_quality()
        quality2 = flex_data.compute_mesh_quality()

        # Should return same cached object
        assert quality1 is quality2

    def test_mesh_quality_cache_cleared_on_reset(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test that reset_rest_positions clears mesh quality cache."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)

        quality1 = flex_data.compute_mesh_quality()
        flex_data.reset_rest_positions()
        quality2 = flex_data.compute_mesh_quality()

        # Should be different objects (cache was cleared)
        # Values might be same if mesh didn't change, but objects should differ
        assert quality1 is not quality2

    def test_correction_factors_are_bounded(self, jaw_model, jaw_data, flexcomp_name):
        """Test that χ_ν ∈ [0,1] and χ_E ∈ (0,1]."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        quality = flex_data.compute_mesh_quality()

        assert 0.0 <= quality.chi_nu <= 1.0
        assert 0.0 < quality.chi_E <= 1.0


# =============================================================================
# FlexcompData Model Detection Tests (requires real model)
# =============================================================================


class TestFlexcompDataModelDetection:
    """Tests for FlexcompData.detect_model_type() method."""

    def test_detect_model_type_returns_enum(self, jaw_model, jaw_data, flexcomp_name):
        """Test detect_model_type returns FlexcompModel enum."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        model_type = flex_data.detect_model_type()

        assert isinstance(model_type, FlexcompModel)
        assert model_type in list(FlexcompModel)

    def test_model_type_is_cached(self, jaw_model, jaw_data, flexcomp_name):
        """Test that model type detection is cached."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)

        type1 = flex_data.detect_model_type()
        type2 = flex_data.detect_model_type()

        # Should return same enum value
        assert type1 == type2


# =============================================================================
# Integration Tests
# =============================================================================


class TestLatticeHomogenizationIntegration:
    """Integration tests combining multiple lattice mechanics functions."""

    def test_typical_silicone_material_workflow(self):
        """Test workflow for configuring silicone-like material (E~1MPa, ν~0.45)."""
        # Silicone properties
        E_target = 1e6  # 1 MPa
        nu_target = 0.45  # Silicone Poisson ratio
        thickness = 0.002  # 2mm shell

        # Get constraint parameters
        params = estimate_constraint_params_from_material(
            youngs_modulus=E_target,
            thickness=thickness,
            dim=2,
            target_poisson_ratio=nu_target,
        )

        # Should get a warning about Poisson mismatch
        assert params.poisson_ratio_warning is not None

        # Edge stiffness should be reasonable
        assert params.edge_stiffness > 0

        # Effective ν should be lattice-intrinsic (~1/3)
        assert pytest.approx(params.effective_poisson_ratio, abs=0.01) == 1.0 / 3.0

        # Round-trip should preserve E
        E_recovered = estimate_youngs_modulus_from_stiffness(
            edge_stiffness=params.edge_stiffness,
            thickness=thickness,
            dim=2,
        )
        assert pytest.approx(E_recovered, rel=0.01) == E_target

    def test_mesh_quality_affects_material_mapping(self):
        """Test that mesh quality corrections affect both forward and inverse."""
        E_target = 1e6
        thickness = 0.002

        # Create mesh quality with some variance
        quality = MeshQuality(
            angle_variance=0.05,  # Moderate variance
            aspect_ratio_mean=1.5,
            edge_length_variance=0.1,
            max_angle=np.pi / 2.5,  # 72°
            dim=2,
        )

        # Get constraint parameters with correction
        params = estimate_constraint_params_from_material(
            youngs_modulus=E_target,
            thickness=thickness,
            dim=2,
            mesh_quality=quality,
        )

        # Verify E is preserved in round-trip with same quality
        E_recovered = estimate_youngs_modulus_from_stiffness(
            edge_stiffness=params.edge_stiffness,
            thickness=thickness,
            dim=2,
            mesh_quality=quality,
        )
        assert pytest.approx(E_recovered, rel=0.01) == E_target

        # Verify ν is corrected
        nu = estimate_effective_poisson_ratio(dim=2, mesh_quality=quality)
        expected_nu = (1.0 / 3.0) * quality.chi_nu
        assert pytest.approx(nu, rel=0.01) == expected_nu

    def test_geometric_factor_values(self):
        """Test that geometric factors match documented values."""
        # 2D factor: 2/√3 ≈ 1.155
        factor_2d = 2.0 / np.sqrt(3.0)
        assert pytest.approx(factor_2d, rel=0.01) == 1.155

        # 3D factor: 8/(9√2) ≈ 0.629
        factor_3d = 8.0 / (9.0 * np.sqrt(2.0))
        assert pytest.approx(factor_3d, rel=0.01) == 0.629

        # Inverse 2D factor: √3/2 ≈ 0.866
        inv_factor_2d = np.sqrt(3.0) / 2.0
        assert pytest.approx(inv_factor_2d, rel=0.01) == 0.866

        # Inverse 3D factor: 9√2/8 ≈ 1.591
        inv_factor_3d = 9.0 * np.sqrt(2.0) / 8.0
        assert pytest.approx(inv_factor_3d, rel=0.01) == 1.591

        # Verify forward * inverse = 1
        assert pytest.approx(factor_2d * inv_factor_2d, rel=1e-10) == 1.0
        assert pytest.approx(factor_3d * inv_factor_3d, rel=1e-10) == 1.0

    def test_ideal_dihedral_angle_value(self):
        """Test that ideal tetrahedral dihedral angle is arccos(1/3)."""
        ideal_dihedral = np.arccos(1.0 / 3.0)
        # Should be approximately 70.53°
        ideal_degrees = np.degrees(ideal_dihedral)
        assert pytest.approx(ideal_degrees, abs=0.1) == 70.53


# =============================================================================
# ConstraintEnergyMetric Tests
# =============================================================================


class TestConstraintEnergyMetric:
    """Tests for ConstraintEnergyMetric class."""

    def test_creates_metric_with_edge_stiffness(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test basic metric creation with edge stiffness."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=1000.0)

        assert metric.edge_stiffness == 1000.0
        assert metric.name == "constraint_energy"
        assert metric.units == "mJ"  # Default

    def test_energy_unit_selection(self, jaw_model, jaw_data, flexcomp_name):
        """Test different energy unit selections."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric_mJ = ConstraintEnergyMetric(
            flex_data, edge_stiffness=1000.0, energy_unit=EnergyUnit.MILLIJOULES
        )
        metric_J = ConstraintEnergyMetric(
            flex_data, edge_stiffness=1000.0, energy_unit=EnergyUnit.JOULES
        )

        assert metric_mJ.units == "mJ"
        assert metric_J.units == "J"

    def test_negative_stiffness_converted_to_positive(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test that negative stiffness (from DIRECT solref) is converted."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        # DIRECT format: solref = (-stiffness, -damping)
        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=-1000.0)

        assert metric.edge_stiffness == 1000.0  # Converted to positive

    def test_compute_edge_elongations(self, jaw_model, jaw_data, flexcomp_name):
        """Test edge elongation computation."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=1000.0)
        elongations = metric.compute_edge_elongations()

        # At rest, elongations should be ~0 (within numerical precision)
        n_edges = len(flex_data.get_edges())
        assert len(elongations) == n_edges
        assert np.allclose(elongations, 0.0, atol=1e-10)

    def test_compute_edge_energies(self, jaw_model, jaw_data, flexcomp_name):
        """Test per-edge energy computation."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=1000.0)
        energies = metric.compute_edge_energies()

        # At rest, energies should be ~0
        assert len(energies) == len(flex_data.get_edges())
        assert np.allclose(energies, 0.0, atol=1e-15)
        # All energies should be non-negative (U = 0.5*k*dl^2 >= 0)
        assert np.all(energies >= 0)

    def test_compute_returns_metric_result(self, jaw_model, jaw_data, flexcomp_name):
        """Test compute() returns properly structured MetricResult."""
        from exoforge_evaluation.core.base_metric import MetricResult
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=1000.0)
        result = metric.compute()

        assert isinstance(result, MetricResult)
        assert result.name == "constraint_energy"
        assert "total_energy_mJ" in result.values
        assert "tensile_energy_mJ" in result.values
        assert "compressive_energy_mJ" in result.values
        assert "max_edge_energy_mJ" in result.values
        assert "mean_edge_energy_mJ" in result.values

    def test_compute_metadata(self, jaw_model, jaw_data, flexcomp_name):
        """Test compute() returns correct metadata."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=1234.0)
        result = metric.compute()

        assert result.metadata["edge_stiffness_N_per_m"] == 1234.0
        assert result.metadata["n_edges"] == len(flex_data.get_edges())
        assert "n_tensile_edges" in result.metadata
        assert "n_compressive_edges" in result.metadata
        assert "max_elongation_m" in result.metadata

    def test_get_scalar_field_edges_mode(self, jaw_model, jaw_data, flexcomp_name):
        """Test get_scalar_field in EDGES mode (default)."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.core.protocols import ScalarFieldType

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(
            flex_data,
            edge_stiffness=1000.0,
            visualization_mode=ScalarFieldType.EDGES,
        )
        field = metric.get_scalar_field()

        assert field.field_type == ScalarFieldType.EDGES
        assert field.field_name == "constraint_energy"
        assert len(field.scalars) == len(flex_data.get_edges())
        assert field.edges is not None

    def test_get_scalar_field_mesh_mode(self, jaw_model, jaw_data, flexcomp_name):
        """Test get_scalar_field in MESH mode."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.core.protocols import ScalarFieldType

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(
            flex_data,
            edge_stiffness=1000.0,
            visualization_mode=ScalarFieldType.MESH,
        )
        field = metric.get_scalar_field()

        assert field.field_type == ScalarFieldType.MESH
        assert len(field.scalars) == flex_data.n_vertices
        assert field.faces is not None

    def test_reset_rest_lengths(self, jaw_model, jaw_data, flexcomp_name):
        """Test reset_rest_lengths clears cached lengths."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=1000.0)

        # First call populates cache
        _ = metric.compute_edge_elongations()
        assert metric._rest_lengths is not None

        # Reset should clear cache
        metric.reset_rest_lengths()
        assert metric._rest_lengths is None

    def test_energy_formula_correctness(self, jaw_model, jaw_data, flexcomp_name):
        """Test that energy formula U = 0.5 * k * dl^2 is applied correctly."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        k = 1000.0  # N/m
        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=k)

        elongations = metric.compute_edge_elongations()
        energies = metric.compute_edge_energies()

        # Verify formula: U = 0.5 * k * dl^2
        expected = 0.5 * k * elongations**2
        np.testing.assert_allclose(energies, expected, rtol=1e-10)

    def test_with_constraint_params(self, jaw_model, jaw_data, flexcomp_name):
        """Test using edge_stiffness from ConstraintSolverParams."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        # Get stiffness from material estimation
        params = estimate_constraint_params_from_material(
            youngs_modulus=1e6,
            thickness=0.002,
            dim=2,
        )

        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=params.edge_stiffness)

        assert metric.edge_stiffness == params.edge_stiffness
        result = metric.compute()
        assert result.metadata["edge_stiffness_N_per_m"] == params.edge_stiffness

    def test_energy_unit_scaling(self, jaw_model, jaw_data, flexcomp_name):
        """Test that energy unit scaling is applied correctly."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric_J = ConstraintEnergyMetric(
            flex_data, edge_stiffness=1000.0, energy_unit=EnergyUnit.JOULES
        )
        metric_mJ = ConstraintEnergyMetric(
            flex_data, edge_stiffness=1000.0, energy_unit=EnergyUnit.MILLIJOULES
        )

        result_J = metric_J.compute()
        result_mJ = metric_mJ.compute()

        # mJ should be 1000x larger than J
        energy_J = result_J.values["total_energy_J"]
        energy_mJ = result_mJ.values["total_energy_mJ"]
        assert pytest.approx(energy_mJ, rel=1e-10) == energy_J * 1000.0

    def test_tensile_compressive_breakdown(self, jaw_model, jaw_data, flexcomp_name):
        """Test that tensile + compressive energy equals total."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(flex_data, edge_stiffness=1000.0)
        result = metric.compute()

        total = result.values["total_energy_mJ"]
        tensile = result.values["tensile_energy_mJ"]
        compressive = result.values["compressive_energy_mJ"]

        # Total should equal sum of tensile and compressive
        assert pytest.approx(total, rel=1e-10) == tensile + compressive

    def test_compute_edge_strains_via_flex_data(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test edge strain computation via FlexcompData."""
        from exoforge_evaluation.core.flexcomp_data import FlexcompData

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        strains = flex_data.compute_edge_strains()

        # At rest, strains should be ~0
        n_edges = len(flex_data.get_edges())
        assert len(strains) == n_edges
        assert np.allclose(strains, 0.0, atol=1e-10)

    def test_verify_assumptions_at_rest(self, jaw_model, jaw_data, flexcomp_name):
        """Test assumption verification at rest configuration."""
        from exoforge_evaluation.core.flexcomp_data import (
            AssumptionReport,
            AssumptionStatus,
            FlexcompData,
            VerificationFlags,
        )

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        report = flex_data.verify_assumptions(flags=VerificationFlags.ALL)

        # At rest, small strain should be valid (below warning threshold)
        assert report.small_strain is not None
        assert report.small_strain.status == AssumptionStatus.VALID
        assert report.small_strain.metric_value is not None
        assert report.small_strain.metric_value < AssumptionReport.MAX_STRAIN_WARN
        assert report.is_valid

    def test_verification_flags_parameter(self, jaw_model, jaw_data, flexcomp_name):
        """Test that verification flags control which checks run."""
        from exoforge_evaluation.core.flexcomp_data import (
            FlexcompData,
            VerificationFlags,
        )

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        # With NONE flag, no checks should run
        report_none = flex_data.verify_assumptions(flags=VerificationFlags.NONE)
        assert len(report_none.all_checks) == 0

        # With SMALL_STRAIN only
        report_strain = flex_data.verify_assumptions(
            flags=VerificationFlags.SMALL_STRAIN
        )
        assert report_strain.small_strain is not None
        assert report_strain.uniform_mesh is None  # Not requested

    def test_compute_metadata_includes_assumption_info(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test that compute() metadata includes assumption verification info."""
        from exoforge_evaluation.core.flexcomp_data import (
            FlexcompData,
            VerificationFlags,
        )

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        metric = ConstraintEnergyMetric(
            flex_data,
            edge_stiffness=1000.0,
            verification_flags=VerificationFlags.FAST,
        )
        result = metric.compute()

        # Check assumption info in metadata
        assert "max_strain" in result.metadata
        assert "mean_abs_strain" in result.metadata
        assert "assumptions_valid" in result.metadata
        assert "chi_E" in result.metadata
        assert "chi_nu" in result.metadata

    def test_no_warnings_at_rest(self, jaw_model, jaw_data, flexcomp_name):
        """Test that no warnings are generated when assumptions hold."""
        from exoforge_evaluation.core.flexcomp_data import (
            FlexcompData,
            VerificationFlags,
        )

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        # At rest configuration should have no warnings
        metric = ConstraintEnergyMetric(
            flex_data,
            edge_stiffness=1000.0,
            verification_flags=VerificationFlags.FAST,
        )
        result = metric.compute()

        # At rest, no warnings should be present
        assert "warnings" not in result.metadata

    def test_assumption_report_structure(self, jaw_model, jaw_data, flexcomp_name):
        """Test AssumptionReport returns all expected fields."""
        from exoforge_evaluation.core.flexcomp_data import (
            FlexcompData,
            VerificationFlags,
        )

        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()

        report = flex_data.verify_assumptions(flags=VerificationFlags.ALL)

        # Check all expected properties exist
        assert hasattr(report, "uniform_mesh")
        assert hasattr(report, "regular_elements")
        assert hasattr(report, "central_force")
        assert hasattr(report, "homogeneous_stiffness")
        assert hasattr(report, "small_strain")
        assert hasattr(report, "affine_simple")
        assert hasattr(report, "affine_tensor")
        assert hasattr(report, "chi_nu")
        assert hasattr(report, "chi_E")
        assert hasattr(report, "all_checks")
        assert hasattr(report, "is_valid")
        assert hasattr(report, "warnings")
        assert hasattr(report, "suggestions")

    def test_assumption_report_threshold_constants(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Test that AssumptionReport has threshold class constants."""
        from exoforge_evaluation.core.flexcomp_data import AssumptionReport

        # Check threshold constants exist
        assert AssumptionReport.MAX_STRAIN_WARN == 0.05
        assert AssumptionReport.MAX_STRAIN_FAIL == 0.10
        assert AssumptionReport.EDGE_LENGTH_VARIANCE_WARN == 0.25
        assert AssumptionReport.EDGE_LENGTH_VARIANCE_FAIL == 0.5
