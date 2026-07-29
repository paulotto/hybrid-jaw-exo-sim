#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Material Property Converter - Bidirectional Conversion Tool.

Converts between continuum material properties (Young's modulus E, Poisson's
ratio ν) and MuJoCo constraint parameters (solref stiffness/damping) for
flexcomp bodies.

Two conversion modes:
    to-constraint: E + thickness → solref (stiffness, damping)
    to-continuum:  solref + thickness → E + ν_effective

Usage Examples:
    # Convert Young's modulus to constraint parameters (2D shell)
    python material_property_converter.py to-constraint \\
        --youngs-modulus 1e6 --thickness 0.002 --dim 2

    # Convert constraint parameters to continuum properties
    python material_property_converter.py to-continuum \\
        --solref -1000 -63.2 --thickness 0.002 --dim 2

    # With mesh quality from MuJoCo model
    python material_property_converter.py to-constraint \\
        --youngs-modulus 1e6 --thickness 0.002 --dim 2 \\
        --model path/to/model.xml --flex-name face_left_flex

    # With manual mesh quality correction factors
    python material_property_converter.py to-constraint \\
        --youngs-modulus 1e6 --thickness 0.002 --dim 2 \\
        --chi-e 0.95 --chi-nu 0.90

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

# Add parent paths for imports when running as script
if __name__ == "__main__":
    sys.path.insert(
        0, str(Path(__file__).parent.parent.parent.parent.parent / "exoforge_control")
    )
    sys.path.insert(
        0,
        str(Path(__file__).parent.parent.parent.parent.parent / "exoforge_evaluation"),
    )

from exoforge_evaluation.core.flexcomp_data import MeshQuality
from exoforge_evaluation.metrics.deformation_metrics import (
    ConstraintSolverParams,
    ParsedSolref,
    estimate_constraint_params_from_material,
    estimate_effective_poisson_ratio,
    estimate_youngs_modulus_from_stiffness,
    parse_solref,
)


def format_si_value(value: float, unit: str) -> str:
    """Format a value with SI prefix for readability."""
    if abs(value) >= 1e9:
        return f"{value / 1e9:.3g} G{unit}"
    elif abs(value) >= 1e6:
        return f"{value / 1e6:.3g} M{unit}"
    elif abs(value) >= 1e3:
        return f"{value / 1e3:.3g} k{unit}"
    elif abs(value) >= 1:
        return f"{value:.3g} {unit}"
    elif abs(value) >= 1e-3:
        return f"{value * 1e3:.3g} m{unit}"
    elif abs(value) >= 1e-6:
        return f"{value * 1e6:.3g} μ{unit}"
    else:
        return f"{value:.3g} {unit}"


def load_mesh_quality(
    model_path: Path,
    flex_name: str,
) -> MeshQuality:
    """Load MuJoCo model and compute mesh quality for a flex body."""
    import mujoco

    from exoforge_evaluation.core.flexcomp_data import FlexcompData

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    flex_data = FlexcompData.from_name(model, data, flex_name)
    return flex_data.compute_mesh_quality()


def create_mesh_quality_from_chi(chi_e: float, chi_nu: float, dim: int) -> MeshQuality:
    """Create a MeshQuality object from manual chi values.

    This creates a synthetic MeshQuality with the given correction factors.
    The underlying geometry values are back-computed to produce the desired chi.
    """
    # chi_E = 1 / (1 + angle_variance)  =>  angle_variance = (1 - chi_E) / chi_E
    # chi_nu = max(0, 1 - 3*angle_variance)
    # These formulas assume ideal aspect ratio and edge length variance

    # Back-compute angle_variance from chi_E
    if chi_e > 0:
        angle_variance = (1.0 - chi_e) / chi_e
    else:
        angle_variance = float("inf")

    return MeshQuality(
        angle_variance=max(0.0, angle_variance),
        aspect_ratio_mean=1.0,  # Ideal
        edge_length_variance=0.0,  # Ideal
        max_angle=1.047 if dim == 2 else 1.231,  # ~60° for tri, ~70.5° for tet
        dim=dim,
    )


def to_constraint(
    youngs_modulus: float,
    thickness: float,
    dim: int,
    damping_ratio: float = 1.0,
    target_poisson_ratio: Optional[float] = None,
    mesh_quality: Optional[MeshQuality] = None,
) -> ConstraintSolverParams:
    """Convert continuum properties to constraint parameters."""
    return estimate_constraint_params_from_material(
        youngs_modulus=youngs_modulus,
        thickness=thickness,
        dim=dim,
        target_poisson_ratio=target_poisson_ratio,
        damping_ratio=damping_ratio,
        mesh_quality=mesh_quality,
    )


def to_continuum(
    solref: tuple[float, float],
    thickness: float,
    dim: int,
    mesh_quality: Optional[MeshQuality] = None,
    d_width: float = 0.95,
) -> tuple[ParsedSolref, float, float]:
    """Convert constraint parameters to continuum properties.

    Returns:
        Tuple of (parsed_solref, youngs_modulus, poisson_ratio).
    """
    parsed = parse_solref(solref, d_width=d_width)

    youngs_modulus = estimate_youngs_modulus_from_stiffness(
        edge_stiffness=parsed.stiffness,
        thickness=thickness,
        dim=dim,
        mesh_quality=mesh_quality,
    )

    poisson_ratio = estimate_effective_poisson_ratio(dim, mesh_quality)

    return parsed, youngs_modulus, poisson_ratio


def print_constraint_results(params: ConstraintSolverParams, dim: int) -> None:
    """Print constraint parameter conversion results."""
    print("\n" + "=" * 60)
    print("CONTINUUM → CONSTRAINT CONVERSION")
    print("=" * 60)

    print("\n📥 Input:")
    print(
        f"   Young's modulus E = {format_si_value(params.target_youngs_modulus, 'Pa')}"
    )
    print(
        f"   Element dimension = {dim}D ({'triangular shell' if dim == 2 else 'tetrahedral solid'})"
    )

    print("\n📤 Output:")
    print(f"   Edge stiffness k = {format_si_value(params.edge_stiffness, 'N/m')}")
    print(
        f"   Damping coefficient b = {format_si_value(params.damping_coefficient, 'N·s/m')}"
    )
    print(f"   Damping ratio ζ = {params.damping_ratio:.2f}")
    print(f"   Time constant τ = {params.time_constant * 1000:.2f} ms")

    print("\n📊 Effective Poisson ratio:")
    nu_label = "1/3" if dim == 2 else "1/4"
    print(f"   ν_eff ≈ {nu_label} = {params.effective_poisson_ratio:.4f}")
    print("   (Lattice-intrinsic, cannot be independently controlled)")

    if params.poisson_ratio_warning:
        print(f"\n⚠️  Warning: {params.poisson_ratio_warning}")

    print("\n🔧 MuJoCo solref (choose one format):")
    print(
        f'   DIRECT format:    solref="{params.solref_direct[0]:.6g} {params.solref_direct[1]:.6g}"'
    )
    # Use scientific notation for timeconst to preserve precision
    print(
        f'   TIMECONST format: solref="{params.solref_timeconst[0]:.6e} {params.solref_timeconst[1]:.4g}"'
    )
    if params.time_constant_was_clamped:
        print(
            f"   ⚠️  Time constant clamped: {params.time_constant_unclamped * 1000:.4f} ms → "
            f"{params.time_constant * 1000:.2f} ms (min for stability)"
        )

    print("\n📋 MJCF snippet (DIRECT format, recommended):")
    print("   " + "-" * 50)
    print('   <flex name="your_flex" ...')
    print(
        f'         solref="{params.solref_direct[0]:.6g} {params.solref_direct[1]:.6g}"'
    )
    print(
        f'         solimp="{params.solimp[0]} {params.solimp[1]} {params.solimp[2]} {params.solimp[3]} {params.solimp[4]}">'
    )
    print("   " + "-" * 50)


def print_continuum_results(
    parsed: ParsedSolref,
    youngs_modulus: float,
    poisson_ratio: float,
    thickness: float,
    dim: int,
) -> None:
    """Print continuum property conversion results."""
    print("\n" + "=" * 60)
    print("CONSTRAINT → CONTINUUM CONVERSION")
    print("=" * 60)

    print("\n📥 Input:")
    print(f"   solref = ({parsed.original[0]}, {parsed.original[1]})")
    print(f"   Format detected: {parsed.format.value.upper()}")
    print(f"   Thickness/length = {thickness * 1000:.2f} mm")
    print(f"   Element dimension = {dim}D")

    print("\n📤 Parsed constraint parameters:")
    print(f"   Edge stiffness k = {format_si_value(parsed.stiffness, 'N/m')}")
    print(f"   Damping coefficient b = {format_si_value(parsed.damping, 'N·s/m')}")
    print(f"   Damping ratio ζ = {parsed.damping_ratio:.2f}")

    print("\n📊 Equivalent continuum properties:")
    print(f"   Young's modulus E = {format_si_value(youngs_modulus, 'Pa')}")
    nu_label = "1/3" if dim == 2 else "1/4"
    print(f"   Poisson ratio ν ≈ {nu_label} = {poisson_ratio:.4f}")
    print("   (Lattice-intrinsic, fixed by mesh topology)")


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Convert between continuum material properties and MuJoCo constraint parameters.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Silicone-like material (E = 1 MPa) to constraint params
  %(prog)s to-constraint -E 1e6 -t 0.002 -d 2

  # Parse existing constraint and get equivalent E
  %(prog)s to-continuum --solref -1000 -63.2 -t 0.002 -d 2

  # With mesh quality from model
  %(prog)s to-constraint -E 1e6 -t 0.002 -d 2 --model jaw.xml --flex-name face_flex
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Conversion direction")

    # --- to-constraint subcommand ---
    p_to_constraint = subparsers.add_parser(
        "to-constraint",
        help="Convert E (Young's modulus) to solref constraint parameters",
    )
    p_to_constraint.add_argument(
        "-E",
        "--youngs-modulus",
        type=float,
        required=True,
        help="Young's modulus in Pascals (e.g., 1e6 for 1 MPa)",
    )
    p_to_constraint.add_argument(
        "-t",
        "--thickness",
        type=float,
        required=True,
        help="Shell thickness (m) for 2D, or characteristic length V^(1/3) for 3D",
    )
    p_to_constraint.add_argument(
        "-d",
        "--dim",
        type=int,
        choices=[2, 3],
        default=2,
        help="Element dimension: 2 for triangular shell, 3 for tetrahedral (default: 2)",
    )
    p_to_constraint.add_argument(
        "--damping-ratio",
        type=float,
        default=1.0,
        help="Damping ratio ζ: <1 underdamped, 1 critical, >1 overdamped (default: 1.0)",
    )
    p_to_constraint.add_argument(
        "--target-nu",
        type=float,
        default=None,
        help="Target Poisson ratio (for warning only, cannot be controlled)",
    )

    # Mesh quality options (mutually exclusive)
    mq_group = p_to_constraint.add_mutually_exclusive_group()
    mq_group.add_argument(
        "--model",
        type=Path,
        help="Path to MuJoCo XML model (requires --flex-name)",
    )
    mq_group.add_argument(
        "--chi-e",
        type=float,
        help="Manual χ_E correction factor (requires --chi-nu)",
    )

    p_to_constraint.add_argument(
        "--flex-name",
        type=str,
        help="Flex body name in model (required with --model)",
    )
    p_to_constraint.add_argument(
        "--chi-nu",
        type=float,
        help="Manual χ_ν correction factor (requires --chi-e)",
    )

    # --- to-continuum subcommand ---
    p_to_continuum = subparsers.add_parser(
        "to-continuum",
        help="Convert solref constraint parameters to E (Young's modulus)",
    )
    p_to_continuum.add_argument(
        "--solref",
        type=float,
        nargs=2,
        required=True,
        metavar=("VAL1", "VAL2"),
        help="MuJoCo solref values (negative for DIRECT, positive for TIMECONST)",
    )
    p_to_continuum.add_argument(
        "-t",
        "--thickness",
        type=float,
        required=True,
        help="Shell thickness (m) for 2D, or characteristic length V^(1/3) for 3D",
    )
    p_to_continuum.add_argument(
        "-d",
        "--dim",
        type=int,
        choices=[2, 3],
        default=2,
        help="Element dimension: 2 for triangular shell, 3 for tetrahedral (default: 2)",
    )
    p_to_continuum.add_argument(
        "--d-width",
        type=float,
        default=0.95,
        help="solimp d_width parameter for TIMECONST parsing (default: 0.95)",
    )

    # Mesh quality options (mutually exclusive)
    mq_group2 = p_to_continuum.add_mutually_exclusive_group()
    mq_group2.add_argument(
        "--model",
        type=Path,
        help="Path to MuJoCo XML model (requires --flex-name)",
    )
    mq_group2.add_argument(
        "--chi-e",
        type=float,
        help="Manual χ_E correction factor (requires --chi-nu)",
    )

    p_to_continuum.add_argument(
        "--flex-name",
        type=str,
        help="Flex body name in model (required with --model)",
    )
    p_to_continuum.add_argument(
        "--chi-nu",
        type=float,
        help="Manual χ_ν correction factor (requires --chi-e)",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    # Resolve mesh quality
    mesh_quality: Optional[MeshQuality] = None

    if hasattr(args, "model") and args.model is not None:
        if not hasattr(args, "flex_name") or args.flex_name is None:
            print("Error: --flex-name is required when using --model")
            return 1
        print(f"Loading mesh quality from {args.model} (flex: {args.flex_name})...")
        mesh_quality = load_mesh_quality(args.model, args.flex_name)
        print(f"   χ_E = {mesh_quality.chi_E:.4f}")
        print(f"   χ_ν = {mesh_quality.chi_nu:.4f}")

    elif hasattr(args, "chi_e") and args.chi_e is not None:
        if not hasattr(args, "chi_nu") or args.chi_nu is None:
            print("Error: --chi-nu is required when using --chi-e")
            return 1
        mesh_quality = create_mesh_quality_from_chi(args.chi_e, args.chi_nu, args.dim)
        print(f"Using manual mesh quality: χ_E = {args.chi_e}, χ_ν = {args.chi_nu}")

    # Execute conversion
    if args.command == "to-constraint":
        params = to_constraint(
            youngs_modulus=args.youngs_modulus,
            thickness=args.thickness,
            dim=args.dim,
            damping_ratio=args.damping_ratio,
            target_poisson_ratio=args.target_nu,
            mesh_quality=mesh_quality,
        )
        print_constraint_results(params, args.dim)

    elif args.command == "to-continuum":
        solref_tuple = tuple(args.solref)
        parsed, E, nu = to_continuum(
            solref=solref_tuple,  # type: ignore
            thickness=args.thickness,
            dim=args.dim,
            mesh_quality=mesh_quality,
            d_width=args.d_width,
        )
        print_continuum_results(parsed, E, nu, args.thickness, args.dim)

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
