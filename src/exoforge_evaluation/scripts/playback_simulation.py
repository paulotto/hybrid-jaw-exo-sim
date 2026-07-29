#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Synced Simulation Playback CLI
==============================

Command-line interface for replaying recorded simulations with synchronized
metric visualization and video-player-style controls.

Features:
    - Replay recorded simulations (.npz files) with MuJoCo viewer
    - Optional metric visualization windows
    - Video-player-style controller with timeline, transport, speed control
    - Export to video (MP4, GIF) or screenshot sequences
    - Support for fast replay mode (direct state restoration)

Usage:
    # Basic playback with controller
    python playback_simulation.py recording.npz model.xml

    # Without controller (headless mode for export only)
    python playback_simulation.py recording.npz model.xml --no-controller

    # Export video
    python playback_simulation.py recording.npz model.xml \\
        --export-video output.mp4 --fps 30 --resolution 1920x1080

    # Export screenshot sequence
    python playback_simulation.py recording.npz model.xml \\
        --export-screenshots "frames/frame_{frame:05d}.png" --frame-range 0:100

    # With metrics
    python playback_simulation.py recording.npz model.xml \\
        --metrics displacement stress

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mujoco
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from exoforge_evaluation.core.state_reader import AsyncStateLoader, StateReader
from exoforge_evaluation.visualization.metric_viewer import WireframeSource
from exoforge_evaluation.visualization.synced_simulation import (
    SyncedPlayback,
    VideoLayout,
)

# =============================================================================
# Configuration Models (Pydantic v2)
# =============================================================================

# All visualizable metrics from metrics module
VISUALIZABLE_METRICS = [
    "displacement",
    "edge_strain",
    "edge_stress",
    "element_strain",
    "element_stress",
    "deformation_energy",
    "contact_force",
    "pressure_distribution",
]

# Valid enum values for metric parameters
LENGTH_UNITS = ["m", "mm"]
STRAIN_UNITS = ["", "%"]  # dimensionless or percent
STRESS_UNITS = ["Pa", "kPa", "MPa"]
ENERGY_UNITS = ["J", "mJ"]
DISPLACEMENT_MODES = ["absolute", "relative"]
VISUALIZATION_MODES = ["mesh", "cells", "points", "edges"]
CONTACT_VIZ_MODES = ["points", "mesh"]
FORCE_ACCUMULATION = ["sum", "max"]
FLEXCOMP_MODELS = ["unknown", "constraint", "continuum", "hybrid"]
FORCE_TYPES = ["normal", "tangent", "total"]

# Common colormaps supported by matplotlib/PyVista
COLORMAPS = [
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",  # Perceptually uniform
    "coolwarm",
    "RdBu",
    "RdYlBu",
    "Spectral",  # Diverging
    "Reds",
    "Blues",
    "Greens",
    "Oranges",
    "Purples",  # Sequential
    "hot",
    "cool",
    "jet",
    "turbo",  # Classic
]


class PlaybackSettings(BaseModel):
    """Playback behavior settings."""

    base_fps: float = Field(default=30.0, gt=0, description="Base playback rate in FPS")
    viz_fps: float = Field(
        default=30.0, gt=0, description="Visualization update rate in FPS"
    )
    loop: bool = Field(default=False, description="Loop playback continuously")
    fast_replay: bool = Field(
        default=True, description="Use fast replay mode (mj_kinematics only)"
    )
    pure_visual: bool = Field(
        default=True,
        description="Skip ALL MuJoCo computation by directly assigning stored transforms",
    )
    show_controller: bool = Field(
        default=True, description="Show video-player controller widget"
    )
    camera: Optional[str] = Field(
        default=None, description="Camera name for rendering (None = free camera)"
    )
    tendon_scale: float = Field(
        default=1.0,
        gt=0,
        description="Scale factor for tendon width visualization. "
        "Values > 1.0 make tendons thicker (more visible).",
    )
    viewer: str = Field(
        default="auto",
        description="Viewer type: 'fast' (custom GLFW), 'passive' (MuJoCo viewer), "
        "or 'auto' (fast if pure_visual, else passive)",
    )
    auto_clim: bool = Field(
        default=False,
        description="Enable automatic percentile-based color limits for metrics. "
        "Pre-scans recording to compute clim values that make colors pop.",
    )
    clim_percentile: float = Field(
        default=95.0,
        ge=50.0,
        le=100.0,
        description="Percentile for auto-clim computation (default: 95). "
        "Lower values clip more outliers, making colors more vivid.",
    )
    clim_sample_frames: int = Field(
        default=100,
        ge=10,
        le=1000,
        description="Number of frames to sample for auto-clim computation (default: 100).",
    )

    @field_validator("viewer")
    @classmethod
    def validate_viewer(cls, v: str) -> str:
        valid = ["auto", "fast", "passive"]
        if v not in valid:
            raise ValueError(f"viewer must be one of {valid}, got '{v}'")
        return v


class TrajectorySettings(BaseModel):
    """Trajectory visualization settings for playback.

    Visualizes reference (target) and actual (recorded) trajectories
    as 3D paths in the MuJoCo viewer.
    """

    enabled: bool = Field(
        default=False,
        description="Enable trajectory visualization in viewer.",
    )
    show_reference: bool = Field(
        default=True,
        description="Show reference/target trajectory path.",
    )
    show_actual: bool = Field(
        default=True,
        description="Show actual/recorded trajectory path.",
    )
    show_actual_complete: bool = Field(
        default=False,
        description="Show complete actual trajectory statically (all frames, like reference). "
        "When False, uses trail_length for sliding window.",
    )
    trail_length: int = Field(
        default=100,
        ge=1,
        description="Number of frames to show in actual trajectory trail (sliding window). "
        "Only used when show_actual_complete is False.",
    )
    reference_subsample: int = Field(
        default=5,
        ge=1,
        description="LOD subsampling for reference path (every Nth point). "
        "Higher values = fewer line segments = faster rendering.",
    )
    actual_subsample: int = Field(
        default=5,
        ge=1,
        description="LOD subsampling for complete actual path (every Nth point). "
        "Only used when show_actual_complete is True.",
    )
    line_width: float = Field(
        default=2.0,
        gt=0,
        description="Width of trajectory lines in pixels (MuJoCo mjGEOM_LINE uses pixels).",
    )
    reference_color: Tuple[float, float, float, float] = Field(
        default=(0.0, 0.8, 1.0, 0.5),
        description="RGBA color for reference trajectory (0-1 range). Default: cyan.",
    )
    actual_color: Tuple[float, float, float, float] = Field(
        default=(0.4, 1.0, 0.2, 0.9),
        description="RGBA color for actual trajectory (0-1 range). Default: lime green.",
    )
    marker_size: float = Field(
        default=0.003,
        gt=0,
        description="Radius of current position marker spheres in world units.",
    )
    show_markers: bool = Field(
        default=True,
        description="Show current position as spheres on both trajectories.",
    )
    tracking_site: Optional[str] = Field(
        default=None,
        description="Override tracking site name. If None, uses 'tracking_site' from recording metadata.",
    )
    compute_ik_achievable: bool = Field(
        default=False,
        description="Compute IK-achievable reference trajectory instead of showing raw targets. "
        "Uses IK parameters from recording metadata to re-run IK solver and FK. "
        "Shows what the mechanism could actually reach, not the requested targets. "
        "May be slow on first load as IK is computed for all frames.",
    )
    fk_model_path: Optional[str] = Field(
        default=None,
        description="Path to a simpler model for IK/FK computations (e.g., without flexcomp). "
        "When using flex models for simulation, IK is MUCH faster on rigid models. "
        "This model is used for BOTH inverse kinematics and forward kinematics. "
        "Only used when compute_ik_achievable is True. "
        "Alias: ik_model_path.",
    )
    # Alias for fk_model_path (more accurate name since it's used for BOTH IK and FK)
    ik_model_path: Optional[str] = Field(
        default=None,
        description="Alias for fk_model_path. Path to a simpler model for IK/FK computations.",
    )
    reference_path: Optional[str] = Field(
        default=None,
        description="Path to pre-computed reference H5 file with IK-solved joint positions. "
        "If provided, loads positions from file instead of re-computing IK (much faster). "
        "Only used when compute_ik_achievable is True.",
    )

    @field_validator("reference_color", "actual_color", mode="before")
    @classmethod
    def parse_color(cls, v: Any) -> Tuple[float, float, float, float]:
        """Parse color from various formats."""
        if isinstance(v, str):
            # Parse comma-separated string: "0.0, 0.8, 1.0, 0.5"
            parts = [float(x.strip()) for x in v.split(",")]
            if len(parts) == 4:
                return (parts[0], parts[1], parts[2], parts[3])
            elif len(parts) == 3:
                return (parts[0], parts[1], parts[2], 1.0)
            raise ValueError(f"Color string must have 3 or 4 values, got: {v}")
        if isinstance(v, (list, tuple)) and len(v) == 4:
            return tuple(float(x) for x in v)  # type: ignore
        if isinstance(v, (list, tuple)) and len(v) == 3:
            # RGB -> RGBA with default alpha
            return (float(v[0]), float(v[1]), float(v[2]), 1.0)
        raise ValueError(f"Color must be [r, g, b, a] (0-1 range), got: {v}")

    @model_validator(mode="after")
    def handle_ik_model_path_alias(self) -> "TrajectorySettings":
        """Handle ik_model_path as an alias for fk_model_path."""
        # ik_model_path takes precedence if set (it's the more accurate name)
        if self.ik_model_path is not None and self.fk_model_path is None:
            self.fk_model_path = self.ik_model_path
        return self


class ExportSettings(BaseModel):
    """Export settings for video and screenshots."""

    fps: int = Field(default=30, gt=0, description="Output video FPS")
    resolution: Tuple[int, int] = Field(
        default=(1920, 1080), description="Output resolution (width, height)"
    )
    speed: float = Field(default=1.0, gt=0, description="Playback speed multiplier")
    layout: str = Field(
        default="horizontal",
        description="Video layout mode",
    )
    grid_cols: Optional[int] = Field(
        default=None, ge=1, description="Number of columns for grid layout"
    )
    frame_step: int = Field(default=1, ge=1, description="Export every Nth frame")

    @field_validator("layout")
    @classmethod
    def validate_layout(cls, v: str) -> str:
        valid = ["horizontal", "vertical", "grid", "separate"]
        if v not in valid:
            raise ValueError(f"layout must be one of {valid}")
        return v

    @field_validator("resolution", mode="before")
    @classmethod
    def parse_resolution(cls, v: Any) -> Tuple[int, int]:
        if isinstance(v, str):
            parts = v.lower().split("x")
            if len(parts) != 2:
                raise ValueError("Resolution must be WIDTHxHEIGHT (e.g., 1920x1080)")
            return int(parts[0]), int(parts[1])
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (int(v[0]), int(v[1]))
        if isinstance(v, tuple) and len(v) == 2:
            return v  # type: ignore[return-value]
        raise ValueError(f"Invalid resolution format: {v}")


# -----------------------------------------------------------------------------
# Per-Metric Configuration Models
# -----------------------------------------------------------------------------


class DisplacementMetricConfig(BaseModel):
    """Configuration for FlexcompDisplacementMetric."""

    length_unit: str = Field(
        default="mm",
        description="Output unit for displacements: 'm' (meters) or 'mm' (millimeters)",
    )
    mode: str = Field(
        default="absolute",
        description="Displacement mode: 'absolute' (includes rigid body motion) or 'relative' (filters out rigid body motion)",
    )
    # Visualization parameters
    title: Optional[str] = Field(
        default=None,
        description="Custom title for scalar bar. Units are auto-appended. None uses default.",
    )
    cmap: Optional[str] = Field(
        default="plasma",
        description="Colormap for this metric. 'plasma' recommended for deformation metrics (brighter low-end).",
    )
    clim: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Fixed color limits (min, max). None for auto-scaling based on data.",
    )
    clim_mode: str = Field(
        default="auto",
        description="Color limit mode: 'auto' (percentile-based), 'fixed' (use clim), 'minmax' (per-frame).",
    )
    clim_percentile: float = Field(
        default=95.0,
        ge=50.0,
        le=100.0,
        description="Percentile for auto clim (default: 95). Lower = more vivid colors.",
    )

    @field_validator("length_unit")
    @classmethod
    def validate_length_unit(cls, v: str) -> str:
        if v not in LENGTH_UNITS:
            raise ValueError(f"length_unit must be one of {LENGTH_UNITS}")
        return v

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        if v not in DISPLACEMENT_MODES:
            raise ValueError(f"mode must be one of {DISPLACEMENT_MODES}")
        return v

    @field_validator("clim", mode="before")
    @classmethod
    def parse_clim(cls, v: Any) -> Optional[Tuple[float, float]]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
        raise ValueError(f"clim must be [min, max] or null, got: {v}")


class EdgeStrainMetricConfig(BaseModel):
    """Configuration for EdgeStrainMetric."""

    strain_unit: str = Field(
        default="%",
        description="Output unit for strain: '' (dimensionless) or '%' (percent)",
    )
    visualization_mode: str = Field(
        default="mesh",
        description="Visualization mode: 'mesh' (vertex-averaged) or 'edges' (direct edge values)",
    )
    # Visualization parameters
    title: Optional[str] = Field(
        default=None,
        description="Custom title for scalar bar. Units are auto-appended. None uses default.",
    )
    cmap: Optional[str] = Field(
        default="plasma",
        description="Colormap for this metric. 'plasma' recommended for strain (brighter low-end).",
    )
    clim: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Fixed color limits (min, max). None for auto-scaling.",
    )
    clim_mode: str = Field(
        default="auto",
        description="Color limit mode: 'auto' (percentile-based), 'fixed' (use clim), 'minmax' (per-frame).",
    )
    clim_percentile: float = Field(
        default=95.0,
        ge=50.0,
        le=100.0,
        description="Percentile for auto clim (default: 95). Lower = more vivid colors.",
    )

    @field_validator("strain_unit")
    @classmethod
    def validate_strain_unit(cls, v: str) -> str:
        if v not in STRAIN_UNITS:
            raise ValueError(f"strain_unit must be one of {STRAIN_UNITS}")
        return v

    @field_validator("visualization_mode")
    @classmethod
    def validate_viz_mode(cls, v: str) -> str:
        valid = ["mesh", "edges"]
        if v not in valid:
            raise ValueError(f"visualization_mode must be one of {valid}")
        return v

    @field_validator("clim", mode="before")
    @classmethod
    def parse_clim(cls, v: Any) -> Optional[Tuple[float, float]]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
        raise ValueError(f"clim must be [min, max] or null, got: {v}")


class EdgeStressMetricConfig(BaseModel):
    """Configuration for EdgeStressMetric."""

    youngs_modulus: float = Field(
        default=5e6,
        gt=0,
        description="Young's modulus (Pa) for stress calculation. Default: 5 MPa",
    )
    stress_unit: str = Field(
        default="kPa",
        description="Output unit for stress: 'Pa', 'kPa', or 'MPa'",
    )
    visualization_mode: str = Field(
        default="mesh",
        description="Visualization mode: 'mesh' (vertex-averaged) or 'edges' (direct edge values)",
    )
    flexcomp_model: str = Field(
        default="unknown",
        description="Mechanical model type: 'unknown', 'constraint', 'continuum', or 'hybrid'",
    )
    # Visualization parameters
    title: Optional[str] = Field(
        default=None,
        description="Custom title for scalar bar. Units are auto-appended. None uses default.",
    )
    cmap: Optional[str] = Field(
        default="plasma",
        description="Colormap for this metric. 'plasma' recommended for stress (brighter low-end).",
    )
    clim: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Fixed color limits (min, max). None for auto-scaling.",
    )
    clim_mode: str = Field(
        default="auto",
        description="Color limit mode: 'auto' (percentile-based), 'fixed' (use clim), 'minmax' (per-frame).",
    )
    clim_percentile: float = Field(
        default=95.0,
        ge=50.0,
        le=100.0,
        description="Percentile for auto clim (default: 95). Lower = more vivid colors.",
    )

    @field_validator("stress_unit")
    @classmethod
    def validate_stress_unit(cls, v: str) -> str:
        if v not in STRESS_UNITS:
            raise ValueError(f"stress_unit must be one of {STRESS_UNITS}")
        return v

    @field_validator("visualization_mode")
    @classmethod
    def validate_viz_mode(cls, v: str) -> str:
        valid = ["mesh", "edges"]
        if v not in valid:
            raise ValueError(f"visualization_mode must be one of {valid}")
        return v

    @field_validator("flexcomp_model")
    @classmethod
    def validate_flexcomp_model(cls, v: str) -> str:
        if v not in FLEXCOMP_MODELS:
            raise ValueError(f"flexcomp_model must be one of {FLEXCOMP_MODELS}")
        return v

    @field_validator("clim", mode="before")
    @classmethod
    def parse_clim(cls, v: Any) -> Optional[Tuple[float, float]]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
        raise ValueError(f"clim must be [min, max] or null, got: {v}")


class ElementStrainMetricConfig(BaseModel):
    """Configuration for ElementStrainMetric."""

    poisson_ratio: Optional[float] = Field(
        default=None,
        gt=0,
        lt=0.5,
        description="Poisson's ratio for stress estimation. If None, uses pure strain-based von Mises.",
    )
    strain_unit: str = Field(
        default="%",
        description="Output unit for strain: '' (dimensionless) or '%' (percent)",
    )
    visualization_mode: str = Field(
        default="cells",
        description="Visualization mode: 'cells' (per-element) or 'mesh' (vertex-averaged)",
    )
    # Visualization parameters
    title: Optional[str] = Field(
        default=None,
        description="Custom title for scalar bar. Units are auto-appended. None uses default.",
    )
    cmap: Optional[str] = Field(
        default="plasma",
        description="Colormap for this metric. 'plasma' recommended for strain (brighter low-end).",
    )
    clim: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Fixed color limits (min, max). None for auto-scaling.",
    )
    clim_mode: str = Field(
        default="auto",
        description="Color limit mode: 'auto' (percentile-based), 'fixed' (use clim), 'minmax' (per-frame).",
    )
    clim_percentile: float = Field(
        default=95.0,
        ge=50.0,
        le=100.0,
        description="Percentile for auto clim (default: 95). Lower = more vivid colors.",
    )

    @field_validator("strain_unit")
    @classmethod
    def validate_strain_unit(cls, v: str) -> str:
        if v not in STRAIN_UNITS:
            raise ValueError(f"strain_unit must be one of {STRAIN_UNITS}")
        return v

    @field_validator("visualization_mode")
    @classmethod
    def validate_viz_mode(cls, v: str) -> str:
        valid = ["mesh", "cells"]
        if v not in valid:
            raise ValueError(f"visualization_mode must be one of {valid}")
        return v

    @field_validator("clim", mode="before")
    @classmethod
    def parse_clim(cls, v: Any) -> Optional[Tuple[float, float]]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
        raise ValueError(f"clim must be [min, max] or null, got: {v}")


class ElementStressMetricConfig(BaseModel):
    """Configuration for ElementStressMetric."""

    youngs_modulus: float = Field(
        default=5e6,
        gt=0,
        description="Young's modulus (Pa) for stress calculation. Default: 5 MPa",
    )
    poisson_ratio: float = Field(
        default=0.3,
        gt=0,
        lt=0.5,
        description="Poisson's ratio for isotropic elasticity. Required for stress.",
    )
    stress_unit: str = Field(
        default="kPa",
        description="Output unit for stress: 'Pa', 'kPa', or 'MPa'",
    )
    visualization_mode: str = Field(
        default="cells",
        description="Visualization mode: 'cells' (per-element) or 'mesh' (vertex-averaged)",
    )
    flexcomp_model: str = Field(
        default="unknown",
        description="Mechanical model type: 'unknown', 'constraint', 'continuum', or 'hybrid'",
    )
    # Visualization parameters
    title: Optional[str] = Field(
        default=None,
        description="Custom title for scalar bar. Units are auto-appended. None uses default.",
    )
    cmap: Optional[str] = Field(
        default="plasma",
        description="Colormap for this metric. 'plasma' recommended for stress (brighter low-end).",
    )
    clim: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Fixed color limits (min, max). None for auto-scaling.",
    )
    clim_mode: str = Field(
        default="auto",
        description="Color limit mode: 'auto' (percentile-based), 'fixed' (use clim), 'minmax' (per-frame).",
    )
    clim_percentile: float = Field(
        default=95.0,
        ge=50.0,
        le=100.0,
        description="Percentile for auto clim (default: 95). Lower = more vivid colors.",
    )

    @field_validator("stress_unit")
    @classmethod
    def validate_stress_unit(cls, v: str) -> str:
        if v not in STRESS_UNITS:
            raise ValueError(f"stress_unit must be one of {STRESS_UNITS}")
        return v

    @field_validator("visualization_mode")
    @classmethod
    def validate_viz_mode(cls, v: str) -> str:
        valid = ["mesh", "cells"]
        if v not in valid:
            raise ValueError(f"visualization_mode must be one of {valid}")
        return v

    @field_validator("flexcomp_model")
    @classmethod
    def validate_flexcomp_model(cls, v: str) -> str:
        if v not in FLEXCOMP_MODELS:
            raise ValueError(f"flexcomp_model must be one of {FLEXCOMP_MODELS}")
        return v

    @field_validator("clim", mode="before")
    @classmethod
    def parse_clim(cls, v: Any) -> Optional[Tuple[float, float]]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
        raise ValueError(f"clim must be [min, max] or null, got: {v}")


class DeformationEnergyMetricConfig(BaseModel):
    """Configuration for DeformationEnergyMetric."""

    youngs_modulus: float = Field(
        default=5e6,
        gt=0,
        description="Young's modulus (Pa) for energy calculation. Default: 5 MPa",
    )
    energy_unit: str = Field(
        default="mJ",
        description="Output unit for energy: 'J' (Joules) or 'mJ' (millijoules)",
    )
    visualization_mode: str = Field(
        default="cells",
        description="Visualization mode: 'cells' (per-element) or 'mesh' (vertex-averaged)",
    )
    flexcomp_model: str = Field(
        default="unknown",
        description="Mechanical model type: 'unknown', 'constraint', 'continuum', or 'hybrid'",
    )
    # Visualization parameters
    title: Optional[str] = Field(
        default=None,
        description="Custom title for scalar bar. Units are auto-appended. None uses default.",
    )
    cmap: Optional[str] = Field(
        default="inferno",
        description="Colormap for this metric. 'inferno' recommended for energy (high contrast).",
    )
    clim: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Fixed color limits (min, max). None for auto-scaling.",
    )
    clim_mode: str = Field(
        default="auto",
        description="Color limit mode: 'auto' (percentile-based), 'fixed' (use clim), 'minmax' (per-frame).",
    )
    clim_percentile: float = Field(
        default=95.0,
        ge=50.0,
        le=100.0,
        description="Percentile for auto clim (default: 95). Lower = more vivid colors.",
    )

    @field_validator("energy_unit")
    @classmethod
    def validate_energy_unit(cls, v: str) -> str:
        if v not in ENERGY_UNITS:
            raise ValueError(f"energy_unit must be one of {ENERGY_UNITS}")
        return v

    @field_validator("visualization_mode")
    @classmethod
    def validate_viz_mode(cls, v: str) -> str:
        valid = ["mesh", "cells"]
        if v not in valid:
            raise ValueError(f"visualization_mode must be one of {valid}")
        return v

    @field_validator("flexcomp_model")
    @classmethod
    def validate_flexcomp_model(cls, v: str) -> str:
        if v not in FLEXCOMP_MODELS:
            raise ValueError(f"flexcomp_model must be one of {FLEXCOMP_MODELS}")
        return v

    @field_validator("clim", mode="before")
    @classmethod
    def parse_clim(cls, v: Any) -> Optional[Tuple[float, float]]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
        raise ValueError(f"clim must be [min, max] or null, got: {v}")


class ContactForceMetricConfig(BaseModel):
    """Configuration for ContactForceMetric."""

    visualization_mode: str = Field(
        default="points",
        description="Visualization mode: 'points' (contact locations) or 'mesh' (interpolated on flex mesh)",
    )
    force_accumulation: str = Field(
        default="sum",
        description="Force accumulation strategy: 'sum' (total load) or 'max' (peak stress)",
    )
    force_type: str = Field(
        default="normal",
        description="Force component to visualize: 'normal', 'tangent', or 'total'",
    )
    source_filter_prefix: Optional[str] = Field(
        default=None,
        description="Geom name prefix for source side of contacts",
    )
    target_filter_prefix: Optional[str] = Field(
        default=None,
        description="Geom name prefix for target side of contacts",
    )
    # Visualization parameters
    title: Optional[str] = Field(
        default=None,
        description="Custom title for scalar bar. Units are auto-appended. None uses default.",
    )
    cmap: Optional[str] = Field(
        default="YlOrRd",
        description="Colormap for this metric. 'YlOrRd' recommended for force (intuitive heat mapping).",
    )
    clim: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Fixed color limits (min, max). None for auto-scaling.",
    )
    clim_mode: str = Field(
        default="auto",
        description="Color limit mode: 'auto' (percentile-based), 'fixed' (use clim), 'minmax' (per-frame).",
    )
    clim_percentile: float = Field(
        default=95.0,
        ge=50.0,
        le=100.0,
        description="Percentile for auto clim (default: 95). Lower = more vivid colors.",
    )

    @field_validator("visualization_mode")
    @classmethod
    def validate_viz_mode(cls, v: str) -> str:
        if v not in CONTACT_VIZ_MODES:
            raise ValueError(f"visualization_mode must be one of {CONTACT_VIZ_MODES}")
        return v

    @field_validator("force_accumulation")
    @classmethod
    def validate_force_accum(cls, v: str) -> str:
        if v not in FORCE_ACCUMULATION:
            raise ValueError(f"force_accumulation must be one of {FORCE_ACCUMULATION}")
        return v

    @field_validator("force_type")
    @classmethod
    def validate_force_type(cls, v: str) -> str:
        if v not in FORCE_TYPES:
            raise ValueError(f"force_type must be one of {FORCE_TYPES}")
        return v

    @field_validator("clim", mode="before")
    @classmethod
    def parse_clim(cls, v: Any) -> Optional[Tuple[float, float]]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
        raise ValueError(f"clim must be [min, max] or null, got: {v}")


class PressureDistributionMetricConfig(BaseModel):
    """Configuration for PressureDistributionMetric."""

    contact_area_estimate: float = Field(
        default=1e-4,
        gt=0,
        description="Estimated contact area per contact point (m²). Default: 1 cm². "
        "Only used as fallback when 'points' mode or when element data unavailable.",
    )
    force_mode: str = Field(
        default="normal",
        description="Force component to aggregate: 'normal', 'tangent', or 'total'",
    )
    visualization_mode: str = Field(
        default="points",
        description="Visualization mode: 'points' (contact locations), "
        "'cells' (per-element with actual areas), 'mesh' (vertex-averaged)",
    )
    force_accumulation: str = Field(
        default="sum",
        description="Force accumulation at elements: 'sum' (total load) or 'max' (peak)",
    )
    flex_name: Optional[str] = Field(
        default=None,
        description="Override flexcomp name for element-based pressure computation. "
        "If set, overrides the global 'flexcomp' setting from metrics config.",
    )
    # Visualization parameters
    title: Optional[str] = Field(
        default=None,
        description="Custom title for scalar bar. Units are auto-appended. None uses default.",
    )
    cmap: Optional[str] = Field(
        default="YlOrRd",
        description="Colormap for this metric. 'YlOrRd' recommended for pressure (intuitive heat mapping).",
    )
    clim: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Fixed color limits (min, max). None for auto-scaling.",
    )
    clim_mode: str = Field(
        default="auto",
        description="Color limit mode: 'auto' (percentile-based), 'fixed' (use clim), 'minmax' (per-frame).",
    )
    clim_percentile: float = Field(
        default=95.0,
        ge=50.0,
        le=100.0,
        description="Percentile for auto clim (default: 95). Lower = more vivid colors.",
    )
    force_percentile_cap: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Percentile (0-100) to cap force values. Forces above this percentile "
        "are clamped to the threshold value, reducing impact of outliers on pressure. "
        "Example: 99.0 caps forces at the 99th percentile. None = no capping.",
    )

    @field_validator("force_mode")
    @classmethod
    def validate_force_mode(cls, v: str) -> str:
        valid = ["normal", "tangent", "total"]
        if v not in valid:
            raise ValueError(f"force_mode must be one of {valid}")
        return v

    @field_validator("visualization_mode")
    @classmethod
    def validate_visualization_mode(cls, v: str) -> str:
        valid = ["points", "cells", "mesh"]
        if v not in valid:
            raise ValueError(f"visualization_mode must be one of {valid}")
        return v

    @field_validator("force_accumulation")
    @classmethod
    def validate_force_accumulation(cls, v: str) -> str:
        valid = ["sum", "max"]
        if v not in valid:
            raise ValueError(f"force_accumulation must be one of {valid}")
        return v

    @field_validator("clim", mode="before")
    @classmethod
    def parse_clim(cls, v: Any) -> Optional[Tuple[float, float]]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
        raise ValueError(f"clim must be [min, max] or null, got: {v}")


class MetricSettings(BaseModel):
    """Metric visualization settings."""

    flexcomp: Optional[str] = Field(
        default=None, description="Name of flexcomp body for metric visualization"
    )
    metrics: List[str] = Field(
        default_factory=list, description="List of metrics to visualize"
    )
    colormap: str = Field(
        default="viridis", description="Default colormap for all metrics"
    )

    # Window appearance settings
    background_color: Tuple[float, float, float] = Field(
        default=(1.0, 1.0, 1.0),
        description="Background color as RGB tuple (0-1 range). E.g., (1,1,1) for white, (0,0,0) for black",
    )
    text_color: Tuple[float, float, float] = Field(
        default=(0.0, 0.0, 0.0),
        description="Colorbar text color as RGB tuple (0-1 range). Use white (1,1,1) for dark backgrounds",
    )
    window_size: Tuple[int, int] = Field(
        default=(600, 500),
        description="Metric window size (width, height) in pixels",
    )
    font_scale: float = Field(
        default=1.0,
        gt=0,
        description="Scale factor for scalar bar fonts (1.0 = default, >1 = larger text)",
    )

    # Wireframe overlay settings
    wireframe_enabled: bool = Field(
        default=False, description="Enable wireframe overlay on metric visualizations"
    )
    wireframe_color: str = Field(default="black", description="Wireframe line color")
    wireframe_opacity: float = Field(
        default=0.3,
        ge=0,
        le=1,
        description="Wireframe transparency (0=transparent, 1=opaque)",
    )
    wireframe_line_width: float = Field(
        default=1.0, gt=0, description="Wireframe line width in pixels"
    )

    # Per-metric configuration (optional, uses defaults if not specified)
    displacement: DisplacementMetricConfig = Field(
        default_factory=DisplacementMetricConfig
    )
    edge_strain: EdgeStrainMetricConfig = Field(default_factory=EdgeStrainMetricConfig)
    edge_stress: EdgeStressMetricConfig = Field(default_factory=EdgeStressMetricConfig)
    element_strain: ElementStrainMetricConfig = Field(
        default_factory=ElementStrainMetricConfig
    )
    element_stress: ElementStressMetricConfig = Field(
        default_factory=ElementStressMetricConfig
    )
    deformation_energy: DeformationEnergyMetricConfig = Field(
        default_factory=DeformationEnergyMetricConfig
    )
    contact_force: ContactForceMetricConfig = Field(
        default_factory=ContactForceMetricConfig
    )
    pressure_distribution: PressureDistributionMetricConfig = Field(
        default_factory=PressureDistributionMetricConfig
    )

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, v: List[str]) -> List[str]:
        for m in v:
            if m not in VISUALIZABLE_METRICS:
                raise ValueError(
                    f"Unknown metric '{m}'. Available: {VISUALIZABLE_METRICS}"
                )
        return v

    @field_validator("background_color", mode="before")
    @classmethod
    def parse_background_color(
        cls, v: Any
    ) -> Tuple[float, float, float]:
        """Parse background_color from various formats."""
        if v is None:
            return (1.0, 1.0, 1.0)
        if isinstance(v, (list, tuple)) and len(v) == 3:
            return tuple(float(x) for x in v)  # type: ignore
        if isinstance(v, str):
            # Support common color names
            color_map = {
                "white": (1.0, 1.0, 1.0),
                "black": (0.0, 0.0, 0.0),
                "gray": (0.5, 0.5, 0.5),
                "grey": (0.5, 0.5, 0.5),
                "lightgray": (0.8, 0.8, 0.8),
                "darkgray": (0.3, 0.3, 0.3),
            }
            if v.lower() in color_map:
                return color_map[v.lower()]
        raise ValueError(
            f"background_color must be [r, g, b] (0-1 range) or color name, got: {v}"
        )

    @field_validator("window_size", mode="before")
    @classmethod
    def parse_window_size(cls, v: Any) -> Tuple[int, int]:
        """Parse window_size from various formats."""
        if v is None:
            return (600, 500)
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (int(v[0]), int(v[1]))
        if isinstance(v, str) and "x" in v.lower():
            parts = v.lower().split("x")
            return (int(parts[0]), int(parts[1]))
        raise ValueError(f"window_size must be [width, height] or 'WxH', got: {v}")

    @field_validator("text_color", mode="before")
    @classmethod
    def parse_text_color(cls, v: Any) -> Tuple[float, float, float]:
        """Parse text_color from various formats."""
        if v is None:
            return (0.0, 0.0, 0.0)
        if isinstance(v, (list, tuple)) and len(v) == 3:
            return tuple(float(x) for x in v)  # type: ignore
        if isinstance(v, str):
            # Support common color names
            color_map = {
                "white": (1.0, 1.0, 1.0),
                "black": (0.0, 0.0, 0.0),
                "gray": (0.5, 0.5, 0.5),
                "grey": (0.5, 0.5, 0.5),
                "red": (1.0, 0.0, 0.0),
                "green": (0.0, 1.0, 0.0),
                "blue": (0.0, 0.0, 1.0),
            }
            if v.lower() in color_map:
                return color_map[v.lower()]
        raise ValueError(
            f"text_color must be [r, g, b] (0-1 range) or color name, got: {v}"
        )


class PlaybackConfig(BaseModel):
    """Root configuration model for playback settings.

    Supports inheritance via 'extends' field and environment variable
    substitution using ${VAR_NAME} syntax in string values.
    """

    extends: Optional[str] = Field(
        default=None, description="Path to base config file to inherit from"
    )
    playback: PlaybackSettings = Field(default_factory=PlaybackSettings)
    export: ExportSettings = Field(default_factory=ExportSettings)
    metrics: MetricSettings = Field(default_factory=MetricSettings)
    trajectory: TrajectorySettings = Field(default_factory=TrajectorySettings)

    model_config = {"extra": "forbid"}


# =============================================================================
# Config Loading
# =============================================================================


def _substitute_env_vars(obj: Any) -> Any:
    """Recursively substitute ${VAR} patterns with environment variables.

    Args:
        obj: Any Python object (dict, list, str, etc.)

    Returns:
        Object with environment variables substituted in strings.
    """
    if isinstance(obj, str):
        # Match ${VAR} or ${VAR:-default} patterns
        pattern = r"\$\{([^}:]+)(?::-([^}]*))?\}"

        def replace(match: re.Match) -> str:
            var_name = match.group(1)
            default = match.group(2)
            return os.environ.get(var_name, default if default is not None else "")

        return re.sub(pattern, replace, obj)
    elif isinstance(obj, dict):
        return {k: _substitute_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_substitute_env_vars(item) for item in obj]
    return obj


def _resolve_repo_relative_path(path: Optional[str]) -> Optional[str]:
    """Resolve a config path against the repo root when it is not absolute."""
    if not path:
        return path
    from exoforge_evaluation.scripts._repo_paths import resolve_path

    resolved = resolve_path(path)
    return str(resolved) if resolved is not None else path


def _resolve_trajectory_paths(data: dict[str, Any]) -> dict[str, Any]:
    """Resolve trajectory.* path fields relative to the repository root."""
    traj = data.get("trajectory")
    if not isinstance(traj, dict):
        return data
    for key in ("reference_path", "ik_model_path", "fk_model_path"):
        if key in traj and traj[key]:
            traj[key] = _resolve_repo_relative_path(traj[key])
    return data


def load_config(
    config_path: Union[str, Path],
    *,
    _loaded_paths: Optional[set] = None,
) -> PlaybackConfig:
    """Load playback configuration from YAML file.

    Supports:
        - Environment variable substitution: ${VAR} or ${VAR:-default}
        - Relative path resolution against repo root (HYBRID_JAW_EXO_SIM_ROOT)
        - Config inheritance via 'extends' field
        - Circular dependency detection

    Args:
        config_path: Path to YAML configuration file.
        _loaded_paths: Internal set for circular dependency detection.

    Returns:
        Validated PlaybackConfig instance.

    Raises:
        FileNotFoundError: If config file doesn't exist.
        ValueError: If circular dependency detected.
        ValidationError: If config validation fails.
    """
    config_path = Path(config_path)
    if _loaded_paths is None:
        _loaded_paths = set()

    # Circular dependency check
    abs_path = config_path.resolve()
    if abs_path in _loaded_paths:
        raise ValueError(f"Circular config dependency detected: {config_path}")
    _loaded_paths.add(abs_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        raw_data = yaml.safe_load(f) or {}

    # Substitute environment variables
    data = _substitute_env_vars(raw_data)
    data = _resolve_trajectory_paths(data)

    # Handle inheritance
    extends = data.pop("extends", None)
    if extends:
        # Resolve relative to current config file
        base_path = config_path.parent / extends
        base_config = load_config(base_path, _loaded_paths=_loaded_paths)
        base_dict = base_config.model_dump()
        # Deep merge: data overrides base
        data = _deep_merge(base_dict, data)

    return PlaybackConfig.model_validate(data)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge two dictionaries, with override taking precedence.

    Args:
        base: Base dictionary.
        override: Override dictionary (takes precedence).

    Returns:
        Merged dictionary.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def merge_config_with_args(
    config: Optional[PlaybackConfig], args: argparse.Namespace
) -> argparse.Namespace:
    """Merge config file settings with CLI arguments.

    CLI arguments take precedence over config file settings.

    Args:
        config: Optional PlaybackConfig from config file.
        args: Parsed CLI arguments.

    Returns:
        Updated args namespace with config defaults applied.
    """
    if config is None:
        return args

    # Apply config defaults where CLI didn't override
    # Playback settings
    if not hasattr(args, "_cli_base_fps") or args.base_fps == 30.0:
        args.base_fps = config.playback.base_fps
    if not hasattr(args, "_cli_viz_fps") or args.viz_fps == 30.0:
        args.viz_fps = config.playback.viz_fps
    if not args.loop:
        args.loop = config.playback.loop
    if not args.no_fast_replay and not config.playback.fast_replay:
        args.no_fast_replay = True
    if not args.no_pure_visual and not config.playback.pure_visual:
        args.no_pure_visual = True
    if not args.no_controller and not config.playback.show_controller:
        args.no_controller = True
    if not hasattr(args, "camera") or args.camera is None:
        args.camera = config.playback.camera
    if not hasattr(args, "tendon_scale") or args.tendon_scale == 1.0:
        args.tendon_scale = config.playback.tendon_scale
    if not hasattr(args, "viewer") or args.viewer == "auto":
        args.viewer = config.playback.viewer

    # Export settings
    if args.fps == 30:
        args.fps = config.export.fps
    if args.resolution == (1920, 1080):
        args.resolution = config.export.resolution
    if args.speed == 1.0:
        args.speed = config.export.speed
    if args.layout == "horizontal":
        args.layout = config.export.layout
    if args.grid_cols is None:
        args.grid_cols = config.export.grid_cols
    if args.frame_step == 1:
        args.frame_step = config.export.frame_step

    # Metric settings
    if not args.flexcomp:
        args.flexcomp = config.metrics.flexcomp
    if not args.metrics:
        args.metrics = config.metrics.metrics if config.metrics.metrics else None
    if args.colormap == "viridis":
        args.colormap = config.metrics.colormap

    # Store per-metric config for use in add_metrics
    args.metric_config = config.metrics

    # Trajectory settings
    args.trajectory_config = config.trajectory
    # CLI overrides
    cli_show_traj = hasattr(args, "show_trajectory") and args.show_trajectory
    cli_ik_achievable = hasattr(args, "compute_ik_achievable") and args.compute_ik_achievable
    cli_ik_model = getattr(args, "ik_model_path", None)
    cli_fk_model = getattr(args, "fk_model_path", None)
    # ik_model_path takes precedence over fk_model_path
    cli_model = cli_ik_model or cli_fk_model
    if cli_show_traj or cli_ik_achievable or cli_model:
        args.trajectory_config = TrajectorySettings(
            enabled=cli_show_traj or config.trajectory.enabled,
            show_reference=config.trajectory.show_reference,
            show_actual=config.trajectory.show_actual,
            show_actual_complete=config.trajectory.show_actual_complete,
            trail_length=getattr(args, "trail_length", config.trajectory.trail_length),
            reference_subsample=config.trajectory.reference_subsample,
            line_width=config.trajectory.line_width,
            reference_color=config.trajectory.reference_color,
            actual_color=config.trajectory.actual_color,
            marker_size=config.trajectory.marker_size,
            show_markers=config.trajectory.show_markers,
            tracking_site=getattr(args, "trajectory_site", None) or config.trajectory.tracking_site,
            compute_ik_achievable=cli_ik_achievable or config.trajectory.compute_ik_achievable,
            fk_model_path=str(cli_model) if cli_model else config.trajectory.fk_model_path,
        )

    return args


logger = logging.getLogger(__name__)


# =============================================================================
# Argument Parsing
# =============================================================================


def parse_resolution(value: str) -> Tuple[int, int]:
    """Parse resolution string like '1920x1080' into (width, height) tuple."""
    try:
        parts = value.lower().split("x")
        if len(parts) != 2:
            raise ValueError()
        return int(parts[0]), int(parts[1])
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid resolution format: {value}. Use WIDTHxHEIGHT (e.g., 1920x1080)"
        )


def parse_frame_range(value: str) -> Tuple[Optional[int], Optional[int]]:
    """Parse frame range string like '0:100' into (start, end) tuple."""
    try:
        if ":" in value:
            parts = value.split(":")
            start = int(parts[0]) if parts[0] else None
            end = int(parts[1]) if parts[1] else None
            return start, end
        else:
            # Single frame
            frame = int(value)
            return frame, frame + 1
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid frame range: {value}. Use START:END (e.g., 0:100) or single frame"
        )


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for playback CLI."""
    parser = argparse.ArgumentParser(
        description="Replay recorded simulations with synchronized visualization.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic playback with controller
  %(prog)s recording.npz model.xml

  # Load settings from config file
  %(prog)s recording.npz model.xml --config playback.yaml

  # Export entire recording to video
  %(prog)s recording.npz model.xml --export-video output.mp4

  # Export specific frame range at 2x speed
  %(prog)s recording.npz model.xml --export-video fast.mp4 \\
      --frame-range 100:500 --speed 2.0

  # Export screenshots every 10th frame
  %(prog)s recording.npz model.xml \\
      --export-screenshots "frames/frame_{frame:05d}.png" \\
      --frame-step 10

  # Playback with metric visualization
  %(prog)s recording.npz model.xml \\
      --flexcomp jaw_lower \\
      --metrics displacement element_stress
        """,
    )

    # Required arguments
    parser.add_argument(
        "recording",
        type=Path,
        help="Path to recording file (.npz)",
    )
    parser.add_argument(
        "model",
        type=Path,
        help="Path to MuJoCo model file (.xml)",
    )

    # Config file
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        metavar="PATH",
        help="Path to YAML configuration file (CLI args override config)",
    )

    # Playback options
    playback_group = parser.add_argument_group("Playback Options")
    playback_group.add_argument(
        "--no-controller",
        action="store_true",
        help="Disable video-player controller widget",
    )
    playback_group.add_argument(
        "--base-fps",
        type=float,
        default=30.0,
        help="Base playback rate in FPS (default: 30)",
    )
    playback_group.add_argument(
        "--viz-fps",
        type=float,
        default=30.0,
        help="Visualization update rate in FPS (default: 30)",
    )
    playback_group.add_argument(
        "--loop",
        action="store_true",
        help="Loop playback continuously",
    )
    playback_group.add_argument(
        "--no-fast-replay",
        action="store_true",
        help="Disable fast replay mode (use mj_fwdKinematics recomputation)",
    )
    playback_group.add_argument(
        "--no-pure-visual",
        action="store_true",
        dest="no_pure_visual",
        help=(
            "Disable pure visual mode and use fast replay instead. "
            "Pure visual mode (default) skips ALL MuJoCo computation by "
            "directly assigning stored visual transforms. Use this flag "
            "if the recording doesn't have visual components."
        ),
    )
    playback_group.add_argument(
        "--camera",
        type=str,
        default=None,
        help="Camera name for rendering (default: free camera)",
    )
    playback_group.add_argument(
        "--viewer",
        type=str,
        choices=["auto", "fast", "passive"],
        default="auto",
        help=(
            "Viewer type: 'fast' (custom GLFW), 'passive' (MuJoCo viewer), "
            "or 'auto' (fast if pure_visual, else passive). Default: auto"
        ),
    )
    playback_group.add_argument(
        "--tendon-scale",
        type=float,
        default=1.0,
        dest="tendon_scale",
        help=(
            "Scale factor for tendon width visualization. "
            "Values > 1.0 make tendons thicker (more visible). Default: 1.0"
        ),
    )

    # Export video options
    video_group = parser.add_argument_group("Video Export")
    video_group.add_argument(
        "--export-video",
        type=Path,
        metavar="PATH",
        help="Export playback to video file (.mp4 or .gif)",
    )
    video_group.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Output video FPS (default: 30)",
    )
    video_group.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (default: 1.0)",
    )

    # Export screenshot options
    screenshot_group = parser.add_argument_group("Screenshot Export")
    screenshot_group.add_argument(
        "--export-screenshots",
        type=str,
        metavar="TEMPLATE",
        help='Export screenshots with template (use {frame} placeholder, e.g., "frame_{frame:05d}.png")',
    )
    screenshot_group.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Export every Nth frame (default: 1)",
    )

    # Common export options
    export_group = parser.add_argument_group("Export Options (Common)")
    export_group.add_argument(
        "--resolution",
        type=parse_resolution,
        default=(1920, 1080),
        metavar="WxH",
        help="Output resolution (default: 1920x1080)",
    )
    export_group.add_argument(
        "--layout",
        choices=["horizontal", "vertical", "grid", "separate"],
        default="horizontal",
        help="Video layout mode (default: horizontal)",
    )
    export_group.add_argument(
        "--grid-cols",
        type=int,
        default=None,
        help="Number of columns for grid layout",
    )
    export_group.add_argument(
        "--frame-range",
        type=parse_frame_range,
        default=(None, None),
        metavar="START:END",
        help="Frame range to export (default: all frames)",
    )

    # Metric options
    metric_group = parser.add_argument_group("Metric Visualization")
    metric_group.add_argument(
        "--flexcomp",
        type=str,
        help="Name of flexcomp body for metric visualization",
    )
    metric_group.add_argument(
        "--metrics",
        nargs="+",
        choices=VISUALIZABLE_METRICS,
        help="Metrics to visualize (available: %(choices)s)",
    )
    metric_group.add_argument(
        "--colormap",
        type=str,
        default="viridis",
        help="Colormap for metric visualization (default: viridis)",
    )
    metric_group.add_argument(
        "--youngs-modulus",
        type=float,
        default=None,
        metavar="PA",
        help="Young's modulus (Pa) for stress calculation",
    )
    metric_group.add_argument(
        "--poisson-ratio",
        type=float,
        default=None,
        metavar="NU",
        help="Poisson's ratio for stress calculation",
    )
    metric_group.add_argument(
        "--auto-clim",
        action="store_true",
        help="Enable automatic percentile-based color limits. Pre-scans recording "
        "to compute clims that make colors pop by clipping outliers.",
    )
    metric_group.add_argument(
        "--clim-percentile",
        type=float,
        default=95.0,
        metavar="PCT",
        help="Percentile for auto-clim upper limit (default: 95). "
        "Lower values clip more outliers, making colors more vivid.",
    )
    metric_group.add_argument(
        "--clim-samples",
        type=int,
        default=100,
        metavar="N",
        help="Number of frames to sample for auto-clim computation (default: 100).",
    )

    # Camera view options
    view_group = parser.add_argument_group("Camera View Options")
    view_group.add_argument(
        "--save-view",
        type=Path,
        metavar="PATH",
        help="Save metric window camera views to JSON file on exit",
    )
    view_group.add_argument(
        "--load-view",
        type=Path,
        metavar="PATH",
        help="Load metric window camera views from JSON file on startup",
    )

    # Trajectory visualization options
    trajectory_group = parser.add_argument_group("Trajectory Visualization")
    trajectory_group.add_argument(
        "--show-trajectory",
        action="store_true",
        dest="show_trajectory",
        help="Enable trajectory visualization (reference and actual paths)",
    )
    trajectory_group.add_argument(
        "--trail-length",
        type=int,
        default=100,
        dest="trail_length",
        metavar="N",
        help="Number of frames to show in actual trajectory trail (default: 100)",
    )
    trajectory_group.add_argument(
        "--trajectory-site",
        type=str,
        default=None,
        dest="trajectory_site",
        metavar="NAME",
        help="Override tracking site name for trajectory (default: from recording metadata)",
    )
    trajectory_group.add_argument(
        "--compute-ik-achievable",
        action="store_true",
        dest="compute_ik_achievable",
        help=(
            "Compute IK-achievable reference trajectory instead of raw targets. "
            "Uses IK parameters from recording metadata. May be slow as IK is "
            "computed for all frames at startup."
        ),
    )
    trajectory_group.add_argument(
        "--ik-model-path",
        type=Path,
        default=None,
        dest="ik_model_path",
        metavar="PATH",
        help=(
            "Path to a simpler model (e.g., without flexcomp) for IK/FK computations. "
            "IK is MUCH faster on rigid models than flex models. "
            "This model is used for BOTH inverse kinematics and forward kinematics. "
            "Preferred over --fk-model-path."
        ),
    )
    trajectory_group.add_argument(
        "--fk-model-path",
        type=Path,
        default=None,
        dest="fk_model_path",
        metavar="PATH",
        help=(
            "DEPRECATED: Use --ik-model-path instead. "
            "Path to a different model for IK/FK when computing IK-achievable trajectory."
        ),
    )

    # Logging options
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v for INFO, -vv for DEBUG)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress all output except errors",
    )

    return parser


# =============================================================================
# Main Functions
# =============================================================================


def compute_recording_clims(
    reader: "StateReader",
    model: mujoco.MjModel,
    data: mujoco.MjData,
    metric_names: List[str],
    flexcomp_name: Optional[str],
    metric_config: Optional[MetricSettings] = None,
    percentile: float = 95.0,
    sample_frames: int = 100,
) -> Dict[str, Tuple[float, float]]:
    """Pre-scan recording to compute percentile-based color limits for metrics.

    Samples frames evenly across the recording, computes scalar field values
    for each metric, and returns percentile-based color limits that make
    colors "pop" by clipping outliers.

    Args:
        reader: StateReader for the recording.
        model: MuJoCo model.
        data: MuJoCo data.
        metric_names: List of metric names to compute clims for.
        flexcomp_name: Name of flexcomp body, or None.
        metric_config: Per-metric configuration.
        percentile: Percentile for upper limit (default: 95). Lower = more vivid.
        sample_frames: Number of frames to sample (default: 100).

    Returns:
        Dictionary mapping metric names to (min, max) color limits.
        Min is always 0.0 for positive-only metrics.
    """
    import numpy as np

    logger.info(
        "Computing auto-clim from recording (percentile=%.1f, samples=%d)...",
        percentile,
        sample_frames,
    )

    clims: Dict[str, Tuple[float, float]] = {}

    if not metric_names:
        return clims

    # Import metric classes
    try:
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.core.protocols import ScalarFieldType
        from exoforge_evaluation.metrics import (
            ContactForceMetric,
            DeformationEnergyMetric,
            DisplacementMode,
            EdgeStrainMetric,
            EdgeStressMetric,
            ElementStrainMetric,
            ElementStressMetric,
            EnergyUnit,
            FlexcompDisplacementMetric,
            LengthUnit,
            PressureDistributionMetric,
            StrainUnit,
            StressUnit,
        )
        from exoforge_evaluation.metrics.comfort_metrics import (
            ContactVisualizationMode,
            ForceAccumulationStrategy,
            ForceType,
        )
        from exoforge_evaluation.metrics.deformation_metrics import FlexcompModel
    except ImportError as e:
        logger.error("Failed to import metric classes for auto-clim: %s", e)
        return clims

    # Create FlexcompData if needed
    flex_data = None
    FLEXCOMP_METRICS = {
        "displacement", "edge_strain", "edge_stress",
        "element_strain", "element_stress", "deformation_energy",
    }
    needs_flexcomp = any(m in FLEXCOMP_METRICS for m in metric_names)

    if needs_flexcomp and flexcomp_name:
        # Restore frame 0 for initial positions
        if reader.num_frames > 0:
            frame0 = reader.get_frame(0)
            if "flexvert_xpos" in frame0 and model.nflexvert > 0:
                data.flexvert_xpos[:] = frame0["flexvert_xpos"]
        flex_data = FlexcompData.from_name(model, data, flexcomp_name, skip_forward=True)
        flex_data.reset_rest_positions()

    # Config and mappings
    cfg = metric_config or MetricSettings()
    length_unit_map = {"m": LengthUnit.METERS, "mm": LengthUnit.MILLIMETERS}
    strain_unit_map = {"": StrainUnit.DIMENSIONLESS, "%": StrainUnit.PERCENT}
    stress_unit_map = {
        "Pa": StressUnit.PASCAL, "kPa": StressUnit.KILOPASCAL, "MPa": StressUnit.MEGAPASCAL
    }
    energy_unit_map = {"J": EnergyUnit.JOULES, "mJ": EnergyUnit.MILLIJOULES}
    disp_mode_map = {"absolute": DisplacementMode.ABSOLUTE, "relative": DisplacementMode.RELATIVE}
    scalar_field_map = {
        "mesh": ScalarFieldType.MESH, "cells": ScalarFieldType.CELLS,
        "points": ScalarFieldType.POINTS, "edges": ScalarFieldType.EDGES,
    }
    flexcomp_model_map = {
        "unknown": FlexcompModel.UNKNOWN, "constraint": FlexcompModel.CONSTRAINT,
        "continuum": FlexcompModel.CONTINUUM, "hybrid": FlexcompModel.HYBRID,
    }
    contact_viz_map = {
        "points": ContactVisualizationMode.POINTS, "mesh": ContactVisualizationMode.MESH
    }
    force_accum_map = {
        "sum": ForceAccumulationStrategy.SUM, "max": ForceAccumulationStrategy.MAX
    }
    force_type_map = {
        "normal": ForceType.NORMAL, "tangent": ForceType.TANGENT, "total": ForceType.TOTAL
    }

    # Create metric instances
    metrics: Dict[str, Any] = {}
    metric_kwargs_map: Dict[str, Dict[str, Any]] = {}

    for name in metric_names:
        try:
            mc = getattr(cfg, name.replace("-", "_"), None)
            metric = None
            metric_kwargs: Dict[str, Any] = {}

            if name == "displacement" and flex_data:
                mc = cfg.displacement
                metric = FlexcompDisplacementMetric(
                    flex_data,
                    length_unit=length_unit_map.get(mc.length_unit, LengthUnit.MILLIMETERS),
                    mode=disp_mode_map.get(mc.mode, DisplacementMode.ABSOLUTE),
                )
            elif name == "edge_strain" and flex_data:
                mc = cfg.edge_strain
                metric = EdgeStrainMetric(
                    flex_data,
                    strain_unit=strain_unit_map.get(mc.strain_unit, StrainUnit.PERCENT),
                    visualization_mode=scalar_field_map.get(mc.visualization_mode, ScalarFieldType.MESH),
                )
            elif name == "edge_stress" and flex_data:
                mc = cfg.edge_stress
                metric = EdgeStressMetric(
                    flex_data,
                    youngs_modulus=mc.youngs_modulus,
                    stress_unit=stress_unit_map.get(mc.stress_unit, StressUnit.KILOPASCAL),
                    visualization_mode=scalar_field_map.get(mc.visualization_mode, ScalarFieldType.MESH),
                    flexcomp_model=flexcomp_model_map.get(mc.flexcomp_model, FlexcompModel.UNKNOWN),
                )
            elif name == "element_strain" and flex_data:
                mc = cfg.element_strain
                metric = ElementStrainMetric(
                    flex_data,
                    poisson_ratio=mc.poisson_ratio,
                    strain_unit=strain_unit_map.get(mc.strain_unit, StrainUnit.PERCENT),
                    visualization_mode=scalar_field_map.get(mc.visualization_mode, ScalarFieldType.CELLS),
                )
            elif name == "element_stress" and flex_data:
                mc = cfg.element_stress
                metric = ElementStressMetric(
                    flex_data,
                    youngs_modulus=mc.youngs_modulus,
                    poisson_ratio=mc.poisson_ratio,
                    stress_unit=stress_unit_map.get(mc.stress_unit, StressUnit.KILOPASCAL),
                    visualization_mode=scalar_field_map.get(mc.visualization_mode, ScalarFieldType.CELLS),
                    flexcomp_model=flexcomp_model_map.get(mc.flexcomp_model, FlexcompModel.UNKNOWN),
                )
            elif name == "deformation_energy" and flex_data:
                mc = cfg.deformation_energy
                metric = DeformationEnergyMetric(
                    flex_data,
                    youngs_modulus=mc.youngs_modulus,
                    energy_unit=energy_unit_map.get(mc.energy_unit, EnergyUnit.MILLIJOULES),
                    visualization_mode=scalar_field_map.get(mc.visualization_mode, ScalarFieldType.CELLS),
                    flexcomp_model=flexcomp_model_map.get(mc.flexcomp_model, FlexcompModel.UNKNOWN),
                )
            elif name == "contact_force":
                mc = cfg.contact_force
                metric = ContactForceMetric(
                    model, data,
                    visualization_mode=contact_viz_map.get(mc.visualization_mode, ContactVisualizationMode.POINTS),
                    force_accumulation=force_accum_map.get(mc.force_accumulation, ForceAccumulationStrategy.SUM),
                    flex_data=flex_data if mc.visualization_mode == "mesh" else None,
                )
                metric_kwargs["force_type"] = force_type_map.get(mc.force_type, ForceType.NORMAL)
            elif name == "pressure_distribution":
                mc = cfg.pressure_distribution
                needs_flex = mc.visualization_mode in ("mesh", "cells")
                pressure_flex_data = flex_data if needs_flex else None
                metric = PressureDistributionMetric(
                    model, data,
                    contact_area_estimate=mc.contact_area_estimate,
                    force_mode=force_type_map.get(mc.force_mode, ForceType.NORMAL),
                    flex_data=pressure_flex_data,
                    visualization_mode=scalar_field_map.get(mc.visualization_mode, ScalarFieldType.POINTS),
                    force_accumulation=force_accum_map.get(mc.force_accumulation, ForceAccumulationStrategy.SUM),
                    force_percentile_cap=mc.force_percentile_cap,
                )

            if metric is not None:
                metrics[name] = metric
                metric_kwargs_map[name] = metric_kwargs

        except Exception as e:
            logger.warning("Failed to create metric '%s' for auto-clim: %s", name, e)

    if not metrics:
        logger.warning("No metrics created for auto-clim computation")
        return clims

    # Sample frames evenly
    num_frames = reader.num_frames
    actual_samples = min(sample_frames, num_frames)
    if actual_samples < num_frames:
        frame_indices = np.linspace(0, num_frames - 1, actual_samples, dtype=int)
    else:
        frame_indices = np.arange(num_frames)

    # Check for full_contacts availability (needed for contact-based metrics)
    has_full_contacts = "full_contacts" in reader.components
    CONTACT_METRICS = {"contact_force", "pressure_distribution"}

    # Warn if contact metrics requested but full_contacts not available
    contact_metrics_requested = CONTACT_METRICS.intersection(set(metric_names))
    if contact_metrics_requested and not has_full_contacts:
        logger.warning(
            "Contact metrics %s requested but recording lacks 'full_contacts'. "
            "Auto-clim will fall back to get_scalar_field (may return zeros).",
            contact_metrics_requested
        )

    # Collect scalar values per metric
    all_scalars: Dict[str, List[np.ndarray]] = {name: [] for name in metrics}

    for i, frame_idx in enumerate(frame_indices):
        # Restore frame state
        frame_data = reader.get_frame(int(frame_idx))
        if "flexvert_xpos" in frame_data and model.nflexvert > 0:
            data.flexvert_xpos[:] = frame_data["flexvert_xpos"]
        if "qpos" in frame_data:
            data.qpos[:] = frame_data["qpos"]

        # Compute scalar fields for each metric
        for name, metric in metrics.items():
            try:
                kwargs = metric_kwargs_map.get(name, {})

                # Contact-based metrics need special handling:
                # data.contact[] is read-only and can't be populated from recording,
                # so we extract force values directly from recorded full_contacts
                if name in CONTACT_METRICS and has_full_contacts:
                    if "full_contacts" in frame_data:
                        full_contacts = frame_data["full_contacts"]
                        if len(full_contacts) > 0:
                            # Extract force magnitudes from recorded contacts
                            # full_contacts has 'normal_force' and 'tangent_force' fields
                            normal_forces = full_contacts["normal_force"]  # (n, 3)
                            tangent_forces = full_contacts["tangent_force"]  # (n, 3)
                            normal_mags = np.linalg.norm(normal_forces, axis=1)
                            tangent_mags = np.linalg.norm(tangent_forces, axis=1)
                            total_mags = np.sqrt(normal_mags**2 + tangent_mags**2)

                            if name == "contact_force":
                                # Use the configured force type
                                force_type = kwargs.get("force_type", ForceType.NORMAL)
                                if force_type == ForceType.NORMAL:
                                    scalars = normal_mags
                                elif force_type == ForceType.TANGENT:
                                    scalars = tangent_mags
                                else:  # TOTAL or MAGNITUDE
                                    scalars = total_mags
                                all_scalars[name].append(scalars)
                            elif name == "pressure_distribution":
                                # For pressure, we need force / area
                                # Get force based on configured force_mode
                                mc = getattr(cfg, "pressure_distribution", None)
                                force_mode_str = mc.force_mode if mc else "normal"
                                force_mode = force_type_map.get(force_mode_str, ForceType.NORMAL)
                                
                                if force_mode == ForceType.NORMAL:
                                    force_mags = normal_mags
                                elif force_mode == ForceType.TANGENT:
                                    force_mags = tangent_mags
                                else:  # TOTAL
                                    force_mags = total_mags
                                
                                area_estimate = mc.contact_area_estimate if mc else 1e-6
                                pressures = force_mags / area_estimate
                                all_scalars[name].append(pressures)
                else:
                    # Standard path: use get_scalar_field for deformation metrics
                    field = metric.get_scalar_field(**kwargs)
                    if len(field.scalars) > 0:
                        all_scalars[name].append(field.scalars.copy())
            except Exception as e:
                logger.debug("Frame %d: failed to get scalars for '%s': %s", frame_idx, name, e)

        # Progress logging every 25%
        if (i + 1) % max(1, actual_samples // 4) == 0:
            logger.debug("Auto-clim progress: %d/%d frames", i + 1, actual_samples)

    # Compute percentile-based clims
    for name, scalar_list in all_scalars.items():
        if not scalar_list:
            logger.warning("No valid scalar data for metric '%s'", name)
            continue

        combined = np.concatenate(scalar_list)
        if len(combined) == 0:
            continue

        # All metrics are positive-only (magnitude-based), so min is 0
        p_max = float(np.percentile(combined, percentile))

        # Ensure non-zero range
        if p_max <= 0:
            p_max = float(np.max(combined)) if np.max(combined) > 0 else 1.0

        clims[name] = (0.0, p_max)
        logger.info(
            "Auto-clim for '%s': [0.0, %.4g] (p%.0f from %d values)",
            name, p_max, percentile, len(combined)
        )

    return clims


def setup_logging(verbose: int, quiet: bool) -> None:
    """Configure logging based on verbosity flags."""
    if quiet:
        level = logging.ERROR
    elif verbose >= 2:
        level = logging.DEBUG
    elif verbose >= 1:
        level = logging.INFO
    else:
        level = logging.WARNING

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )


def add_metrics(
    playback: SyncedPlayback,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    flexcomp_name: Optional[str],
    metric_names: Optional[List[str]],
    colormap: str,
    metric_config: Optional[MetricSettings] = None,
    auto_clims: Optional[Dict[str, Tuple[float, float]]] = None,
) -> None:
    """Add metric visualizations to playback instance.

    Args:
        playback: SyncedPlayback instance.
        model: MuJoCo model.
        data: MuJoCo data.
        flexcomp_name: Name of flexcomp body, or None.
        metric_names: List of metric names to add.
        colormap: Colormap name.
        metric_config: Per-metric configuration from config file.
        auto_clims: Optional dict of pre-computed auto-clim values per metric.
    """
    if not metric_names:
        return

    # Metrics that always require flexcomp
    FLEXCOMP_METRICS = {
        "displacement",
        "edge_strain",
        "edge_stress",
        "element_strain",
        "element_stress",
        "deformation_energy",
    }

    # Check if any requested metrics require flexcomp
    needs_flexcomp = any(m in FLEXCOMP_METRICS for m in metric_names)
    
    # Also check optional flexcomp metrics based on their config
    cfg_check = metric_config or MetricSettings()
    if "contact_force" in metric_names:
        if cfg_check.contact_force.visualization_mode == "mesh":
            needs_flexcomp = True
    if "pressure_distribution" in metric_names:
        if cfg_check.pressure_distribution.visualization_mode in ("mesh", "cells"):
            needs_flexcomp = True

    if needs_flexcomp and not flexcomp_name:
        logger.error(
            "Flexcomp name required for metrics: %s",
            [m for m in metric_names if m in FLEXCOMP_METRICS],
        )
        return

    try:
        from exoforge_evaluation.core.flexcomp_data import FlexcompData
        from exoforge_evaluation.core.protocols import ScalarFieldType
        from exoforge_evaluation.metrics import (
            ContactForceMetric,
            DeformationEnergyMetric,
            DisplacementMode,
            EdgeStrainMetric,
            EdgeStressMetric,
            ElementStrainMetric,
            ElementStressMetric,
            EnergyUnit,
            FlexcompDisplacementMetric,
            LengthUnit,
            PressureDistributionMetric,
            StrainUnit,
            StressUnit,
        )
        from exoforge_evaluation.metrics.comfort_metrics import (
            ContactVisualizationMode,
            ForceAccumulationStrategy,
            ForceType,
        )
        from exoforge_evaluation.metrics.deformation_metrics import FlexcompModel

        # Create FlexcompData if needed
        flex_data = None
        if flexcomp_name and needs_flexcomp:
            # First, restore frame 0 to get valid vertex positions
            # This is critical: MjData starts with zeros/uninitialized flexvert_xpos
            # We need the actual first frame data before capturing rest positions
            if playback.reader.num_frames > 0:
                frame0 = playback.reader.get_frame(0)
                if "flexvert_xpos" in frame0 and model.nflexvert > 0:
                    data.flexvert_xpos[:] = frame0["flexvert_xpos"]
                    logger.debug(
                        "Restored frame 0 flexvert_xpos for rest position capture"
                    )

            # Now create FlexcompData with skip_forward=True since we've
            # already populated flexvert_xpos from the recording
            flex_data = FlexcompData.from_name(
                model, data, flexcomp_name, skip_forward=True
            )

            # Capture the first frame as the rest state for strain/stress metrics
            # This ensures displacement = current - rest is computed correctly
            flex_data.reset_rest_positions()
            logger.debug("Captured rest positions from frame 0 for %s", flexcomp_name)

        # Helper to get per-metric config or use defaults
        cfg = metric_config or MetricSettings()

        # Unit/enum mappings
        length_unit_map = {"m": LengthUnit.METERS, "mm": LengthUnit.MILLIMETERS}
        strain_unit_map = {"": StrainUnit.DIMENSIONLESS, "%": StrainUnit.PERCENT}
        stress_unit_map = {
            "Pa": StressUnit.PASCAL,
            "kPa": StressUnit.KILOPASCAL,
            "MPa": StressUnit.MEGAPASCAL,
        }
        energy_unit_map = {"J": EnergyUnit.JOULES, "mJ": EnergyUnit.MILLIJOULES}
        disp_mode_map = {
            "absolute": DisplacementMode.ABSOLUTE,
            "relative": DisplacementMode.RELATIVE,
        }
        scalar_field_map = {
            "mesh": ScalarFieldType.MESH,
            "cells": ScalarFieldType.CELLS,
            "points": ScalarFieldType.POINTS,
            "edges": ScalarFieldType.EDGES,
        }
        flexcomp_model_map = {
            "unknown": FlexcompModel.UNKNOWN,
            "constraint": FlexcompModel.CONSTRAINT,
            "continuum": FlexcompModel.CONTINUUM,
            "hybrid": FlexcompModel.HYBRID,
        }
        contact_viz_map = {
            "points": ContactVisualizationMode.POINTS,
            "mesh": ContactVisualizationMode.MESH,
        }
        force_accum_map = {
            "sum": ForceAccumulationStrategy.SUM,
            "max": ForceAccumulationStrategy.MAX,
        }
        force_type_map = {
            "normal": ForceType.NORMAL,
            "tangent": ForceType.TANGENT,
            "total": ForceType.TOTAL,
        }

        for name in metric_names:
            try:
                metric = None
                mc = None  # Per-metric config
                metric_kwargs = {}  # Additional kwargs for get_scalar_field
                title = name.replace("_", " ").title()

                if name == "displacement":
                    assert flex_data is not None  # Checked earlier
                    mc = cfg.displacement
                    metric = FlexcompDisplacementMetric(
                        flex_data,
                        length_unit=length_unit_map.get(
                            mc.length_unit, LengthUnit.MILLIMETERS
                        ),
                        mode=disp_mode_map.get(mc.mode, DisplacementMode.ABSOLUTE),
                    )

                elif name == "edge_strain":
                    assert flex_data is not None  # Checked earlier
                    mc = cfg.edge_strain
                    metric = EdgeStrainMetric(
                        flex_data,
                        strain_unit=strain_unit_map.get(
                            mc.strain_unit, StrainUnit.PERCENT
                        ),
                        visualization_mode=scalar_field_map.get(
                            mc.visualization_mode, ScalarFieldType.MESH
                        ),
                    )

                elif name == "edge_stress":
                    assert flex_data is not None  # Checked earlier
                    mc = cfg.edge_stress
                    metric = EdgeStressMetric(
                        flex_data,
                        youngs_modulus=mc.youngs_modulus,
                        stress_unit=stress_unit_map.get(
                            mc.stress_unit, StressUnit.KILOPASCAL
                        ),
                        visualization_mode=scalar_field_map.get(
                            mc.visualization_mode, ScalarFieldType.MESH
                        ),
                        flexcomp_model=flexcomp_model_map.get(
                            mc.flexcomp_model, FlexcompModel.UNKNOWN
                        ),
                    )

                elif name == "element_strain":
                    assert flex_data is not None  # Checked earlier
                    mc = cfg.element_strain
                    metric = ElementStrainMetric(
                        flex_data,
                        poisson_ratio=mc.poisson_ratio,
                        strain_unit=strain_unit_map.get(
                            mc.strain_unit, StrainUnit.PERCENT
                        ),
                        visualization_mode=scalar_field_map.get(
                            mc.visualization_mode, ScalarFieldType.CELLS
                        ),
                    )

                elif name == "element_stress":
                    assert flex_data is not None  # Checked earlier
                    mc = cfg.element_stress
                    metric = ElementStressMetric(
                        flex_data,
                        youngs_modulus=mc.youngs_modulus,
                        poisson_ratio=mc.poisson_ratio,
                        stress_unit=stress_unit_map.get(
                            mc.stress_unit, StressUnit.KILOPASCAL
                        ),
                        visualization_mode=scalar_field_map.get(
                            mc.visualization_mode, ScalarFieldType.CELLS
                        ),
                        flexcomp_model=flexcomp_model_map.get(
                            mc.flexcomp_model, FlexcompModel.UNKNOWN
                        ),
                    )

                elif name == "deformation_energy":
                    assert flex_data is not None  # Checked earlier
                    mc = cfg.deformation_energy
                    metric = DeformationEnergyMetric(
                        flex_data,
                        youngs_modulus=mc.youngs_modulus,
                        energy_unit=energy_unit_map.get(
                            mc.energy_unit, EnergyUnit.MILLIJOULES
                        ),
                        visualization_mode=scalar_field_map.get(
                            mc.visualization_mode, ScalarFieldType.CELLS
                        ),
                        flexcomp_model=flexcomp_model_map.get(
                            mc.flexcomp_model, FlexcompModel.UNKNOWN
                        ),
                    )

                elif name == "contact_force":
                    mc = cfg.contact_force
                    metric = ContactForceMetric(
                        model,
                        data,
                        visualization_mode=contact_viz_map.get(
                            mc.visualization_mode, ContactVisualizationMode.POINTS
                        ),
                        force_accumulation=force_accum_map.get(
                            mc.force_accumulation, ForceAccumulationStrategy.SUM
                        ),
                        flex_data=flex_data
                        if mc.visualization_mode == "mesh"
                        else None,
                    )
                    # Pass force_type to get_scalar_field via metric_kwargs
                    metric_kwargs["force_type"] = force_type_map.get(
                        mc.force_type, ForceType.NORMAL
                    )

                elif name == "pressure_distribution":
                    mc = cfg.pressure_distribution
                    # Determine if we need flex_data for mesh/cells modes
                    needs_flex = mc.visualization_mode in ("mesh", "cells")

                    # Use flex_name override if provided, else use global flex_data
                    pressure_flex_data = None
                    if needs_flex:
                        if mc.flex_name:
                            # Create FlexcompData from override name
                            pressure_flex_data = FlexcompData.from_name(
                                model, data, mc.flex_name
                            )
                            logger.debug(
                                "Using flex_name override for pressure: %s",
                                mc.flex_name,
                            )
                        else:
                            # Use global flex_data
                            pressure_flex_data = flex_data

                    metric = PressureDistributionMetric(
                        model,
                        data,
                        contact_area_estimate=mc.contact_area_estimate,
                        force_mode=force_type_map.get(mc.force_mode, ForceType.NORMAL),
                        flex_data=pressure_flex_data,
                        visualization_mode=scalar_field_map.get(
                            mc.visualization_mode, ScalarFieldType.POINTS
                        ),
                        force_accumulation=force_accum_map.get(
                            mc.force_accumulation, ForceAccumulationStrategy.SUM
                        ),
                        force_percentile_cap=mc.force_percentile_cap,
                    )

                if metric is not None:
                    # Determine colormap: per-metric cmap overrides global colormap
                    effective_cmap = mc.cmap if (mc and mc.cmap) else colormap

                    # Determine clim based on clim_mode:
                    # - 'fixed': use explicitly set clim
                    # - 'auto': use pre-computed auto_clims (if available)
                    # - 'minmax': use None for per-frame auto-scaling
                    effective_clim = None
                    clim_mode = mc.clim_mode if (mc and hasattr(mc, "clim_mode")) else "auto"

                    if clim_mode == "fixed" and mc and mc.clim:
                        effective_clim = mc.clim
                        logger.debug("Using fixed clim for '%s': %s", name, effective_clim)
                    elif clim_mode == "auto" and auto_clims and name in auto_clims:
                        effective_clim = auto_clims[name]
                        logger.debug("Using auto-clim for '%s': %s", name, effective_clim)
                    elif clim_mode == "minmax":
                        effective_clim = None  # Per-frame auto-scaling
                        logger.debug("Using per-frame minmax for '%s'", name)
                    else:
                        # Fallback: use fixed clim if set, else None
                        effective_clim = mc.clim if mc else None

                    # Build wireframe sources if enabled
                    wireframe_sources = None
                    if cfg.wireframe_enabled and flex_data is not None:
                        wireframe_sources = [WireframeSource.from_flexcomp(flex_data)]

                    # Determine scalar bar title from config
                    # - None: Use default "{field_name} ({units})"
                    # - "": Empty string shows only "({units})" (unit only)
                    # - "Custom": Custom title as-is (units NOT auto-appended)
                    scalar_bar_title = None
                    if mc and hasattr(mc, "title") and mc.title is not None:
                        # Pass title as-is - MetricViewer handles empty string
                        scalar_bar_title = mc.title

                    playback.add_metric(
                        metric,
                        title=title,
                        cmap=effective_cmap,
                        clim=effective_clim,
                        wireframe_sources=wireframe_sources,
                        wireframe_color=cfg.wireframe_color,
                        wireframe_opacity=cfg.wireframe_opacity,
                        wireframe_line_width=cfg.wireframe_line_width,
                        scalar_bar_title=scalar_bar_title,
                        **metric_kwargs,
                    )
                    logger.info("Added %s metric", name)
                else:
                    logger.warning("Unknown metric: %s", name)

            except Exception as e:
                logger.error("Failed to add %s metric: %s", name, e)

    except ImportError as e:
        logger.error("Failed to import metric classes: %s", e)
    except Exception as e:
        logger.error("Failed to add metrics: %s", e)


def print_recording_info(reader: StateReader, model: mujoco.MjModel) -> None:
    """Print information about the recording."""
    print("\n" + "=" * 60)
    print("Recording Information")
    print("=" * 60)
    print(f"  Frames:     {reader.num_frames}")
    timestep = reader._timestep if reader._timestep is not None else 0.0
    print(f"  Timestep:   {timestep:.6f}s")
    print(f"  Duration:   {reader.num_frames * timestep:.3f}s")
    print(f"  Components: {', '.join(sorted(reader.components))}")

    if reader.metadata:
        print("\n  Metadata:")
        for key, value in reader.metadata.items():
            if isinstance(value, (int, float, str, bool)):
                print(f"    {key}: {value}")

    print("\n  Model:")
    print(f"    nq:       {model.nq}")
    print(f"    nv:       {model.nv}")
    print(f"    nu:       {model.nu}")
    print(f"    nbody:    {model.nbody}")
    print(f"    nflex:    {model.nflex}")
    print(f"    nflexvert:{model.nflexvert}")
    print("=" * 60 + "\n")


def run_playback(args: argparse.Namespace) -> int:
    """Run playback with given arguments.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    # Load config file if specified
    config: Optional[PlaybackConfig] = None
    if args.config:
        if not args.config.exists():
            logger.error("Config file not found: %s", args.config)
            return 1
        try:
            config = load_config(args.config)
            logger.info("Loaded config from: %s", args.config)
        except Exception as e:
            logger.error("Failed to load config: %s", e)
            return 1

    # Merge config with CLI args (CLI takes precedence)
    args = merge_config_with_args(config, args)

    # Mutual exclusion check for export modes
    if args.export_video and args.export_screenshots:
        logger.error(
            "Cannot use --export-video and --export-screenshots together. "
            "Choose one export mode."
        )
        return 1

    # Framebuffer warning for large resolutions in export mode
    if args.export_video or args.export_screenshots:
        width, height = args.resolution
        if width > 640 or height > 480:
            logger.warning(
                "Using resolution %dx%d for export. "
                "Large resolutions may require significant GPU memory. "
                "If you encounter framebuffer errors, try a smaller resolution.",
                width,
                height,
            )

    # Validate inputs
    if not args.recording.exists():
        logger.error("Recording file not found: %s", args.recording)
        return 1

    if not args.model.exists():
        logger.error("Model file not found: %s", args.model)
        return 1

    # Load model and data
    print("  [1/5] Loading MuJoCo model...", flush=True)
    try:
        model = mujoco.MjModel.from_xml_path(str(args.model))
        data = mujoco.MjData(model)
        print(
            f"        Model loaded: {model.nbody} bodies, {model.nflex} flexcomps, {model.nflexvert} flex vertices",
            flush=True,
        )
    except Exception as e:
        logger.error("Failed to load model: %s", e)
        return 1

    # Load recording with async background decompression and progress bar
    print("  [2/5] Loading recording (decompressing NPZ)...", flush=True)
    try:
        # Use async loading for better UX - shows tqdm progress bar
        loader = AsyncStateLoader.load_async(args.recording, use_tqdm=True)
        loader.wait()  # Block until loading complete
        reader = loader.get_reader()

        if loader.cache_used:
            print("        Loaded from cache (fast)", flush=True)
        else:
            print("        Decompressed and cached for future runs", flush=True)
    except Exception as e:
        logger.error("Failed to load recording: %s", e)
        return 1

    # Print info
    print_recording_info(reader, model)

    # Determine frame range
    start_frame = args.frame_range[0] or 0
    end_frame = args.frame_range[1] or reader.num_frames

    # Validate frame range
    if start_frame < 0 or start_frame >= reader.num_frames:
        logger.error(
            "Invalid start frame: %d (recording has %d frames)",
            start_frame,
            reader.num_frames,
        )
        reader.close()
        return 1

    if end_frame > reader.num_frames:
        end_frame = reader.num_frames
        logger.warning("End frame clamped to %d", end_frame)

    # Create playback instance
    print("  [3/5] Creating playback instance...", flush=True)
    
    # Get metric viewer settings from config
    metric_cfg = getattr(args, "metric_config", None)
    metric_background = (1.0, 1.0, 1.0)  # Default white
    metric_window_size = (600, 500)  # Default size
    metric_text_color = (0.0, 0.0, 0.0)  # Default black
    font_scale = 1.0  # Default font scale
    if metric_cfg is not None:
        metric_background = metric_cfg.background_color
        metric_window_size = metric_cfg.window_size
        metric_text_color = metric_cfg.text_color
        font_scale = metric_cfg.font_scale
    
    playback = SyncedPlayback(
        model,
        data,
        flex_data=None,  # Will be set if metrics are added
        reader=reader,
        fast_replay=not args.no_fast_replay,
        pure_visual=not args.no_pure_visual,
        metric_background=metric_background,
        metric_window_size=metric_window_size,
        metric_text_color=metric_text_color,
        font_scale=font_scale,
    )
    print(
        f"        Mode: {'pure_visual' if not args.no_pure_visual else 'fast_replay' if not args.no_fast_replay else 'recompute'}",
        flush=True,
    )

    # Skip preloading when using cached data - the cache already provides fast access
    # Preloading is only beneficial for uncached NPZ files
    if loader.cache_used:
        print("  [4/5] Skipping frame preload (cache provides fast access)", flush=True)
    else:
        # Preload sparse frames based on display FPS for smoother playback
        # This reduces GC pressure by reusing frame buffers
        display_fps = args.base_fps if not args.export_video else args.fps
        display_indices = reader.compute_display_indices(display_fps)
        if len(display_indices) < reader.num_frames:
            print(
                f"  [4/5] Preloading {len(display_indices)} display frames ({100.0 * len(display_indices) / reader.num_frames:.1f}% at {display_fps:.0f} FPS)...",
                flush=True,
            )

            # Add progress bar for preloading
            try:
                from tqdm import tqdm

                pbar = tqdm(
                    total=len(display_indices),
                    desc="        Preloading",
                    unit="frame",
                    leave=True,
                )

                def preload_progress(p: float) -> None:
                    current = int(p * len(display_indices))
                    pbar.update(current - pbar.n)

                reader.preload_frames(
                    display_indices, progress_callback=preload_progress
                )
                pbar.close()
            except ImportError:
                reader.preload_frames(display_indices)
                print("        Preload complete", flush=True)
        else:
            print(
                f"  [4/5] Using all {reader.num_frames} frames (recording FPS <= display FPS)",
                flush=True,
            )

    # Add metrics if requested
    auto_clims: Optional[Dict[str, Tuple[float, float]]] = None
    if args.metrics:
        print(f"  [5/5] Adding metrics: {', '.join(args.metrics)}...", flush=True)

        # Compute auto-clims if enabled (via CLI flag or config)
        auto_clim_enabled = getattr(args, "auto_clim", False)
        if not auto_clim_enabled and hasattr(args, "metric_config") and args.metric_config:
            # Check if any metric has clim_mode="auto" without explicit clim
            cfg = args.metric_config
            for m in args.metrics:
                mc = getattr(cfg, m.replace("-", "_"), None)
                if mc and hasattr(mc, "clim_mode") and mc.clim_mode == "auto" and not mc.clim:
                    auto_clim_enabled = True
                    break

        if auto_clim_enabled:
            percentile = getattr(args, "clim_percentile", 95.0)
            sample_frames = getattr(args, "clim_samples", 100)
            print(
                f"        Computing auto-clim (p{percentile:.0f}, {sample_frames} samples)...",
                flush=True,
            )
            auto_clims = compute_recording_clims(
                reader,
                model,
                data,
                args.metrics,
                args.flexcomp,
                metric_config=getattr(args, "metric_config", None),
                percentile=percentile,
                sample_frames=sample_frames,
            )
            if auto_clims:
                print(f"        Auto-clim computed for {len(auto_clims)} metrics", flush=True)
                for name, clim in auto_clims.items():
                    print(f"          {name}: [0.0, {clim[1]:.4g}]", flush=True)

    else:
        print("  [5/5] No metrics requested", flush=True)
    add_metrics(
        playback,
        model,
        data,
        args.flexcomp,
        args.metrics,
        args.colormap,
        metric_config=getattr(args, "metric_config", None),
        auto_clims=auto_clims,
    )

    # Enable trajectory visualization if requested
    trajectory_cfg = getattr(args, "trajectory_config", None)
    if trajectory_cfg is not None and trajectory_cfg.enabled:
        from exoforge_evaluation.visualization.trajectory_visualizer import (
            TrajectoryConfig,
        )
        
        traj_config = TrajectoryConfig(
            show_reference=trajectory_cfg.show_reference,
            show_actual=trajectory_cfg.show_actual,
            show_actual_complete=trajectory_cfg.show_actual_complete,
            trail_length=trajectory_cfg.trail_length,
            reference_subsample=trajectory_cfg.reference_subsample,
            actual_subsample=trajectory_cfg.actual_subsample,
            line_width=trajectory_cfg.line_width,
            reference_color=trajectory_cfg.reference_color,
            actual_color=trajectory_cfg.actual_color,
            marker_size=trajectory_cfg.marker_size,
            show_markers=trajectory_cfg.show_markers,
        )
        
        site_override = trajectory_cfg.tracking_site
        compute_ik_achievable = getattr(trajectory_cfg, "compute_ik_achievable", False)
        fk_model_path = getattr(trajectory_cfg, "fk_model_path", None)
        reference_path = getattr(trajectory_cfg, "reference_path", None)
        enabled = playback.enable_trajectory_visualization(
            config=traj_config,
            tracking_site=site_override,
            compute_ik_achievable=compute_ik_achievable,
            fk_model_path=fk_model_path,
            reference_path=reference_path,
        )
        if enabled:
            ik_msg = " (IK-achievable)" if compute_ik_achievable else ""
            fk_msg = f", FK model: {fk_model_path}" if fk_model_path else ""
            ref_msg = f", reference: {reference_path}" if reference_path else ""
            print(f"  Trajectory visualization enabled{ik_msg}{fk_msg}{ref_msg} (trail={traj_config.trail_length})", flush=True)
        else:
            print("  Warning: Trajectory data not found in recording", flush=True)

    # Load camera views if specified
    if hasattr(args, "load_view") and args.load_view:
        try:
            if args.load_view.exists():
                playback.load_camera_views(args.load_view)
                print(f"  Loaded camera views from: {args.load_view}", flush=True)
            else:
                logger.warning("Camera view file not found: %s", args.load_view)
        except Exception as e:
            logger.warning("Failed to load camera views: %s", e)

    print("\n  Starting playback viewer...", flush=True)

    try:
        # Handle video export
        if args.export_video:
            logger.info("Exporting video to: %s", args.export_video)

            layout = VideoLayout(
                mode=args.layout,
                grid_cols=args.grid_cols,
            )

            def progress_callback(progress: float) -> None:
                """Print export progress."""
                bar_width = 40
                filled = int(bar_width * progress)
                bar = "█" * filled + "░" * (bar_width - filled)
                print(
                    f"\r  Exporting: [{bar}] {progress * 100:.1f}%", end="", flush=True
                )

            playback.export_video(
                output_path=args.export_video,
                fps=args.fps,
                resolution=args.resolution,
                speed=args.speed,
                start_frame=start_frame,
                end_frame=end_frame,
                layout=layout,
                progress_callback=progress_callback,
                camera=args.camera,
            )
            print()  # Newline after progress bar
            logger.info("Video export complete: %s", args.export_video)

        # Handle screenshot export
        elif args.export_screenshots:
            logger.info("Exporting screenshots to: %s", args.export_screenshots)

            # Determine frame indices
            frame_indices = list(range(start_frame, end_frame, args.frame_step))
            logger.info("Exporting %d frames", len(frame_indices))

            def progress_callback(progress: float) -> None:
                """Print export progress."""
                bar_width = 40
                filled = int(bar_width * progress)
                bar = "█" * filled + "░" * (bar_width - filled)
                print(
                    f"\r  Exporting: [{bar}] {progress * 100:.1f}%", end="", flush=True
                )

            layout = VideoLayout(
                mode=args.layout,
                grid_cols=args.grid_cols,
            )

            playback.export_screenshot_sequence(
                output_template=args.export_screenshots,
                frame_indices=frame_indices,
                resolution=args.resolution,
                layout=layout,
                progress_callback=progress_callback,
                camera=args.camera,
            )
            print()  # Newline after progress bar
            logger.info("Screenshot export complete")

        # Interactive playback
        else:
            logger.info("Starting interactive playback...")
            playback.run(
                base_fps=args.base_fps,
                viz_fps=args.viz_fps,
                loop=args.loop,
                pure_visual=not args.no_pure_visual,
                show_controller=not args.no_controller,
                viewer=args.viewer,
            )

    except KeyboardInterrupt:
        logger.info("Playback interrupted by user")
    except Exception as e:
        logger.error("Playback error: %s", e)
        raise
    finally:
        # Save camera views if specified
        if hasattr(args, "save_view") and args.save_view:
            try:
                playback.save_camera_views(args.save_view)
                print(f"  Saved camera views to: {args.save_view}", flush=True)
            except Exception as e:
                logger.warning("Failed to save camera views: %s", e)

        reader.close()
        playback.close()

    return 0


def main() -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    setup_logging(args.verbose, args.quiet)

    return run_playback(args)


if __name__ == "__main__":
    sys.exit(main())
