#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Evaluation Runner - Compute Metrics from Recorded Simulations.

High-level module for loading recorded simulations and computing evaluation
metrics. Supports all metric categories: kinematic, actuation, comfort,
deformation, and stability.

Architecture:
    - Loads NPZ recording files created by SimulationRecorder
    - Uses vectorized numpy operations for efficient metric computation
    - Computes configured metrics from recorded arrays
    - Aggregates results into summary statistics

Metric Categories:
    Kinematic: ROMMetric, TrackingErrorMetric, JawVelocityMetric
    Actuation: ActuatorForceMetric, ActuatorPowerMetric, ActuatorEfficiencyMetric
    Comfort: ContactForceMetric, PressureDistributionMetric, ComfortScoreMetric
    Deformation: FlexcompDisplacementMetric, EdgeStrainMetric, ElementStressMetric
    Stability: ConstraintViolationMetric, SimulationStabilityMetric

Usage:
    from exoforge_evaluation.core.evaluation_runner import (
        EvaluationRunner,
        EvaluationConfig,
        MetricSpec,
    )

    # Configure evaluation
    config = EvaluationConfig(
        recording_path=Path("recording.npz"),
        metrics=[
            MetricSpec("tracking_error", site_name="incisal_point"),
            MetricSpec("actuator_force"),
            MetricSpec("contact_force", flex_name="face_pad"),
        ],
    )

    # Run evaluation
    runner = EvaluationRunner(model, config)
    results = runner.run()
    results.save(Path("evaluation_results.json"))

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Type, Union

import mujoco
import numpy as np
from numpy.typing import NDArray

from exoforge_evaluation.core.base_metric import (
    BaseMetric,
    MetricResult,
    RecordingArrays,
)

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

logger = logging.getLogger(__name__)


def _serialize_param(value: Any) -> Any:
    """Serialize a parameter value to JSON-compatible format.

    Handles enums, custom objects, and standard types.
    """
    if value is None:
        return None
    elif isinstance(value, bool) or isinstance(value, np.bool_):
        # Handle bool before checking for Enum since bool is technically an Enum
        return bool(value)
    elif isinstance(value, (int, np.integer)):
        return int(value)
    elif isinstance(value, (float, np.floating)):
        return float(value)
    elif isinstance(value, Enum):
        # For enums with tuple values (like LengthUnit), use the name
        # For simple enums, use the value if it's a string
        if isinstance(value.value, (tuple, list)):
            # Enum with complex value - use the name (e.g., "MILLIMETERS")
            return value.name
        elif isinstance(value.value, str):
            # Simple string enum - use the value
            return value.value
        else:
            # Fallback to name
            return value.name
    elif hasattr(value, "__dict__") and not isinstance(value, (str, bytes, bytearray)):
        # Custom object - convert to dict representation
        result = {}
        if hasattr(value, "__dataclass_fields__"):
            # Dataclass
            from dataclasses import fields as dc_fields

            for f in dc_fields(value):
                result[f.name] = _serialize_param(getattr(value, f.name))
        elif hasattr(value, "_asdict"):
            # NamedTuple
            result = value._asdict()
            result = {k: _serialize_param(v) for k, v in result.items()}
        else:
            # Generic object - use attributes
            for k, v in value.__dict__.items():
                if not k.startswith("_"):
                    result[k] = _serialize_param(v)
        return result
    elif isinstance(value, (list, tuple)):
        # Recursively serialize sequences
        return [_serialize_param(v) for v in value]
    elif isinstance(value, dict):
        # Recursively serialize dictionaries
        return {k: _serialize_param(v) for k, v in value.items()}
    elif isinstance(value, np.ndarray):
        # Convert numpy arrays to lists
        return value.tolist()
    else:
        # Return as-is for standard types
        return value


class MetricCategory(Enum):
    """Metric category for organization and filtering."""

    KINEMATIC = "kinematic"
    ACTUATION = "actuation"
    COMFORT = "comfort"
    DEFORMATION = "deformation"
    STABILITY = "stability"
    TRACKING = "tracking"  # Special category for tracking-specific metrics


@dataclass
class MetricSpec:
    """Specification for a metric to compute.

    Attributes:
        name: Metric name (matches BaseMetric.name or alias).
        category: Optional category filter.
        params: Parameters to pass to metric constructor.
    """

    name: str
    category: Optional[MetricCategory] = None
    params: dict[str, Any] = field(default_factory=dict)


# Registry mapping metric names to classes
_METRIC_REGISTRY: dict[str, Type[BaseMetric]] = {}


def register_metric(name: str, metric_class: Type[BaseMetric]) -> None:
    """Register a metric class by name.

    Args:
        name: Metric name/alias.
        metric_class: BaseMetric subclass.
    """
    _METRIC_REGISTRY[name] = metric_class


def get_metric_class(name: str) -> Optional[Type[BaseMetric]]:
    """Get metric class by name.

    Args:
        name: Metric name.

    Returns:
        Metric class or None if not found.
    """
    return _METRIC_REGISTRY.get(name)


def _populate_registry() -> None:
    """Populate metric registry with available metrics."""
    # Import metrics lazily to avoid circular imports
    from exoforge_evaluation.metrics import (
        ActuatorEfficiencyMetric,
        # Actuation
        ActuatorForceMetric,
        ActuatorPowerMetric,
        ComfortScoreMetric,
        # Stability
        ConstraintViolationMetric,
        # Comfort
        ContactForceMetric,
        ContactStabilityMetric,
        DeformationEnergyMetric,
        EdgeStrainMetric,
        EdgeStressMetric,
        ElementStrainMetric,
        ElementStressMetric,
        # Deformation
        FlexcompDisplacementMetric,
        IKAchievableTrackingErrorMetric,
        JawVelocityMetric,
        PressureDistributionMetric,
        # Kinematic
        ROMMetric,
        SimulationStabilityMetric,
        TrackingErrorMetric,
    )

    # Register by class name attribute
    for metric_cls in [
        ROMMetric,
        TrackingErrorMetric,
        IKAchievableTrackingErrorMetric,
        JawVelocityMetric,
        ActuatorForceMetric,
        ActuatorPowerMetric,
        ActuatorEfficiencyMetric,
        ContactForceMetric,
        PressureDistributionMetric,
        ComfortScoreMetric,
        FlexcompDisplacementMetric,
        EdgeStrainMetric,
        EdgeStressMetric,
        ElementStrainMetric,
        ElementStressMetric,
        DeformationEnergyMetric,
        ConstraintViolationMetric,
        SimulationStabilityMetric,
        ContactStabilityMetric,
    ]:
        if hasattr(metric_cls, "name"):
            _METRIC_REGISTRY[metric_cls.name] = metric_cls

    # Add convenient aliases
    _METRIC_REGISTRY["rom"] = ROMMetric
    _METRIC_REGISTRY["tracking_error"] = TrackingErrorMetric
    _METRIC_REGISTRY["ik_achievable_tracking_error"] = IKAchievableTrackingErrorMetric
    _METRIC_REGISTRY["jaw_velocity"] = JawVelocityMetric
    _METRIC_REGISTRY["actuator_force"] = ActuatorForceMetric
    _METRIC_REGISTRY["actuator_power"] = ActuatorPowerMetric
    _METRIC_REGISTRY["actuator_efficiency"] = ActuatorEfficiencyMetric
    _METRIC_REGISTRY["contact_force"] = ContactForceMetric
    _METRIC_REGISTRY["pressure_distribution"] = PressureDistributionMetric
    _METRIC_REGISTRY["comfort_score"] = ComfortScoreMetric
    _METRIC_REGISTRY["displacement"] = FlexcompDisplacementMetric
    _METRIC_REGISTRY["edge_strain"] = EdgeStrainMetric
    _METRIC_REGISTRY["edge_stress"] = EdgeStressMetric
    _METRIC_REGISTRY["element_strain"] = ElementStrainMetric
    _METRIC_REGISTRY["element_stress"] = ElementStressMetric
    _METRIC_REGISTRY["deformation_energy"] = DeformationEnergyMetric
    _METRIC_REGISTRY["constraint_violation"] = ConstraintViolationMetric
    _METRIC_REGISTRY["simulation_stability"] = SimulationStabilityMetric
    _METRIC_REGISTRY["contact_stability"] = ContactStabilityMetric


@dataclass
class EvaluationConfig:
    """Configuration for evaluation run.

    Attributes:
        recording_path: Path to NPZ recording file.
        metrics: List of metrics to compute (MetricSpec or names).
        output_path: Optional path to save results.
        downsample: Compute metrics every N frames (1 = every frame).
        start_frame: First frame to evaluate (0-indexed).
        end_frame: Last frame to evaluate (None = end).
        model_path: Optional absolute path to the MuJoCo model XML file.
    """

    recording_path: Path
    metrics: list[Union[MetricSpec, str]]
    output_path: Optional[Path] = None
    downsample: int = 1
    start_frame: int = 0
    end_frame: Optional[int] = None
    model_path: Optional[Path] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization (for reproducibility)."""
        metrics_serialized = []
        for m in self.metrics:
            if isinstance(m, str):
                metrics_serialized.append({"name": m, "params": {}})
            else:
                # Serialize params with proper handling of enums and custom objects
                serialized_params = {}
                for key, value in m.params.items():
                    serialized_params[key] = _serialize_param(value)

                metric_dict: dict[str, Any] = {
                    "name": m.name,
                    "params": serialized_params,
                }
                # Only include category if it's set
                if m.category is not None:
                    metric_dict["category"] = m.category.value
                metrics_serialized.append(metric_dict)
        return {
            "recording_path": str(self.recording_path),
            "metrics": metrics_serialized,
            "output_path": str(self.output_path) if self.output_path else None,
            "downsample": self.downsample,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "model_path": str(self.model_path) if self.model_path else None,
        }


@dataclass
class MetricTimeSeries:
    """Time series of a single metric's values.

    Attributes:
        name: Metric name.
        times: Timestamps for each value.
        values: List of MetricResult for each frame.
        aggregated: Aggregated statistics over all frames.
    """

    name: str
    times: NDArray[np.floating]
    values: list[MetricResult]
    aggregated: Optional[MetricResult] = None

    @property
    def num_frames(self) -> int:
        """Number of frames evaluated."""
        return len(self.values)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result: dict[str, Any] = {
            "name": self.name,
            "num_frames": self.num_frames,
        }
        if self.aggregated:
            result["aggregated"] = {
                "values": _convert_numpy_types(self.aggregated.values),
                "units": self.aggregated.units,
                "description": self.aggregated.description,
            }
        return result


@dataclass
class EvaluationResults:
    """Results from an evaluation run.

    Attributes:
        recording_path: Path to evaluated recording.
        metrics: Dict of metric name -> MetricTimeSeries.
        metadata: Recording metadata (model info, tracker config, etc.).
        eval_duration_s: Total evaluation computation time in seconds.
        config: Evaluation configuration used (for reproducibility).
    """

    recording_path: Path
    metrics: dict[str, MetricTimeSeries]
    metadata: dict[str, Any] = field(default_factory=dict)
    eval_duration_s: float = 0.0
    config: Optional[EvaluationConfig] = None

    def get_metric(self, name: str) -> Optional[MetricTimeSeries]:
        """Get time series for a specific metric.

        Args:
            name: Metric name.

        Returns:
            MetricTimeSeries or None if not found.
        """
        return self.metrics.get(name)

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            f"Evaluation Results for: {self.recording_path}",
            f"  Evaluation duration: {self.eval_duration_s:.3f} s",
            f"  Metrics computed: {len(self.metrics)}",
        ]

        def format_value(val: Any, indent: int = 4) -> list[str]:
            """Format a value, handling nested dicts."""
            result_lines: list[str] = []
            prefix = " " * indent
            if isinstance(val, dict):
                for k, v in val.items():
                    if isinstance(v, dict):
                        result_lines.append(f"{prefix}{k}:")
                        result_lines.extend(format_value(v, indent + 2))
                    elif isinstance(v, (int, float)):
                        result_lines.append(f"{prefix}{k}: {v:.6f}")
                    else:
                        result_lines.append(f"{prefix}{k}: {v}")
            elif isinstance(val, (int, float)):
                result_lines.append(f"{prefix}{val:.6f}")
            else:
                result_lines.append(f"{prefix}{val}")
            return result_lines

        for name, series in self.metrics.items():
            lines.append(f"  {name} ({series.num_frames} frames):")

            # Use aggregated if available, otherwise use last per-frame result
            values_to_show = None
            if series.aggregated and series.aggregated.values:
                values_to_show = series.aggregated.values
            elif series.values:
                # For aggregate metrics (like ROM), show the single result
                values_to_show = series.values[-1].values if series.values[-1] else None

            if values_to_show:
                lines.extend(format_value(values_to_show))

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Includes all configuration for full reproducibility.
        """
        # Build recording info from metadata
        recording_info: dict[str, Any] = {
            "path": str(self.recording_path),
        }
        # Add simulation timing from metadata if available
        if "simulation" in self.metadata:
            sim_info = self.metadata["simulation"]
            recording_info["sim_duration_s"] = sim_info.get("duration_s")
            recording_info["sim_start_time_s"] = sim_info.get("start_time_s")
            recording_info["sim_end_time_s"] = sim_info.get("end_time_s")
            recording_info["num_frames"] = sim_info.get("num_frames")
            recording_info["record_interval"] = sim_info.get("record_interval")
            recording_info["recording_timestep_s"] = sim_info.get(
                "recording_timestep_s"
            )
            # Add realtime performance metrics
            recording_info["wall_clock_duration_s"] = sim_info.get(
                "wall_clock_duration_s"
            )
            recording_info["realtime_factor"] = sim_info.get("realtime_factor")

        result = {
            "recording": recording_info,
            "eval_duration_s": self.eval_duration_s,
            "metadata": _convert_numpy_types(self.metadata),
            "metrics": {
                name: series.to_dict() for name, series in self.metrics.items()
            },
        }
        # Include evaluation config for reproducibility
        if self.config is not None:
            result["evaluation_config"] = self.config.to_dict()
        return result

    def save(self, path: Path) -> None:
        """Save results to JSON file.

        Args:
            path: Output path for JSON file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved evaluation results to {path}")

    @classmethod
    def load(cls, path: Path) -> EvaluationResults:
        """Load results from JSON file.

        Args:
            path: Path to JSON file.

        Returns:
            Loaded EvaluationResults.
        """
        with open(path) as f:
            data = json.load(f)

        # Reconstruct (partial - aggregated values only)
        metrics = {}
        for name, series_data in data.get("metrics", {}).items():
            agg_data = series_data.get("aggregated")
            aggregated = None
            if agg_data:
                aggregated = MetricResult(
                    name=name,
                    values=agg_data.get("values", {}),
                    units=agg_data.get("units", ""),
                    description=agg_data.get("description", ""),
                )
            metrics[name] = MetricTimeSeries(
                name=name,
                times=np.array([]),  # Times not stored in JSON
                values=[],  # Per-frame values not stored in JSON
                aggregated=aggregated,
            )

        # Handle both new "recording" field and old "recording_path" for compatibility
        if "recording" in data:
            recording_path = Path(data["recording"]["path"])
        else:
            recording_path = Path(data["recording_path"])

        return cls(
            recording_path=recording_path,
            metrics=metrics,
            metadata=data.get("metadata", {}),
            eval_duration_s=data.get("eval_duration_s", data.get("duration", 0.0)),
        )


def _convert_numpy_types(obj: Any) -> Any:
    """Convert numpy types to Python types for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: _convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numpy_types(v) for v in obj]
    elif isinstance(obj, bool):
        # Standard Python bool
        return obj
    return obj


class RecordingReader:
    """Reader for NPZ recording files.

    Provides frame-by-frame access to recorded states for metric computation.
    """

    def __init__(self, path: Path):
        """Initialize reader.

        Args:
            path: Path to NPZ recording file.
        """
        self.path = Path(path)
        self._data: Optional[dict[str, NDArray]] = None
        self._metadata: dict[str, Any] = {}
        self._num_frames = 0
        self._timestep = 0.0
        self._load()

    def _load(self) -> None:
        """Load recording data."""
        npz = np.load(self.path, allow_pickle=True)
        self._data = dict(npz)

        # Parse metadata
        if "metadata" in self._data:
            meta_str = str(self._data["metadata"])
            self._metadata = json.loads(meta_str)

        # Determine number of frames from qpos shape
        if "qpos" in self._data:
            self._num_frames = self._data["qpos"].shape[0]

        # Get timestep
        self._timestep = self._metadata.get("timestep", 0.001)

    @property
    def num_frames(self) -> int:
        """Number of frames in recording."""
        return self._num_frames

    @property
    def timestep(self) -> float:
        """Simulation timestep."""
        return self._timestep

    @property
    def metadata(self) -> dict[str, Any]:
        """Recording metadata."""
        return self._metadata

    @property
    def has_tracking_data(self) -> bool:
        """Whether recording has tracking data."""
        return self._data is not None and "tracking_targets" in self._data

    @property
    def has_target_site_positions(self) -> bool:
        """Whether recording has Cartesian target site positions."""
        return self._data is not None and "target_site_positions" in self._data

    def get_target_site_position(self, idx: int) -> Optional[NDArray[np.floating]]:
        """Get target site position for a frame.

        Args:
            idx: Frame index.

        Returns:
            Target position (3,) or None if not available.
        """
        if not self.has_target_site_positions or self._data is None:
            return None
        return self._data["target_site_positions"][idx]

    def get_times(self) -> NDArray[np.floating]:
        """Get time array for all frames."""
        if self._data is not None and "time" in self._data:
            return self._data["time"]
        # Reconstruct from timestep
        return np.arange(self._num_frames) * self._timestep

    def get_tracking_data(self) -> Optional[dict[str, Optional[NDArray]]]:
        """Get tracking data arrays if available.

        Returns:
            Dict with tracking_targets, tracking_actuals, tracking_errors,
            tracking_controls, or None if not available.
        """
        if not self.has_tracking_data or self._data is None:
            return None

        return {
            "targets": self._data.get("tracking_targets"),
            "actuals": self._data.get("tracking_actuals"),
            "errors": self._data.get("tracking_errors"),
            "controls": self._data.get("tracking_controls"),
        }

    def get_frame(self, idx: int) -> dict[str, Any]:
        """Get state dict for a single frame.

        Args:
            idx: Frame index (0-based).

        Returns:
            Dict with state components for the frame.

        Raises:
            IndexError: If idx is out of range.
        """
        if idx < 0 or idx >= self._num_frames:
            raise IndexError(f"Frame {idx} out of range [0, {self._num_frames})")

        if self._data is None:
            return {}

        frame: dict[str, Any] = {}

        # Fixed-shape components: index first axis
        for key in [
            "qpos",
            "qvel",
            "qacc",
            "ctrl",
            "act",
            "site_xpos",
            "flexvert_xpos",
            "actuator_force",
            "actuator_velocity",
            "qfrc_actuator",
            "qfrc_bias",
            "xfrc_applied",
            "sensordata",
            "ncon",
            "nefc",
        ]:
            if key in self._data:
                frame[key] = self._data[key][idx]

        # Variable-length: use offsets
        for key, offset_key in [
            ("contacts", "contact_offsets"),
            ("full_contacts", "full_contacts_offsets"),
            ("efc_force", "efc_force_offsets"),
            ("efc_pos", "efc_pos_offsets"),
        ]:
            if key in self._data and offset_key in self._data:
                offsets = self._data[offset_key]
                start, end = offsets[idx], offsets[idx + 1]
                frame[key] = self._data[key][start:end]

        # Time
        times = self.get_times()
        frame["time"] = times[idx]

        return frame

    def apply_state(self, model: MjModel, data: MjData, idx: int) -> None:
        """Apply recorded state to MuJoCo data.

        Sets qpos, qvel, ctrl, act from recorded frame. Does NOT call
        mj_forward - caller should do that if needed.

        Args:
            model: MuJoCo model.
            data: MuJoCo data to modify.
            idx: Frame index.
        """
        frame = self.get_frame(idx)

        if "qpos" in frame:
            data.qpos[:] = frame["qpos"]
        if "qvel" in frame:
            data.qvel[:] = frame["qvel"]
        if "ctrl" in frame:
            data.ctrl[:] = frame["ctrl"]
        if "act" in frame:
            data.act[:] = frame["act"]
        if "time" in frame:
            data.time = frame["time"]

    def to_recording_arrays(
        self,
        frame_indices: Optional[list[int]] = None,
    ) -> RecordingArrays:
        """Build RecordingArrays from loaded data for vectorized evaluation.

        Args:
            frame_indices: Optional list of frame indices to include.
                          If None, includes all frames.

        Returns:
            RecordingArrays container with all recorded arrays.
        """
        if self._data is None:
            raise ValueError("No data loaded")

        # Determine frame indices
        if frame_indices is not None:
            indices = np.array(frame_indices)
        else:
            indices = np.arange(self._num_frames)

        # Extract arrays with frame slicing
        time = self.get_times()[indices]
        qpos = self._data["qpos"][indices] if "qpos" in self._data else np.array([])
        qvel = self._data["qvel"][indices] if "qvel" in self._data else np.array([])

        # Optional arrays
        site_xpos = None
        if "site_xpos" in self._data:
            site_xpos = self._data["site_xpos"][indices]

        target_site_positions = None
        if "target_site_positions" in self._data:
            target_site_positions = self._data["target_site_positions"][indices]

        flexvert_xpos = None
        if "flexvert_xpos" in self._data:
            flexvert_xpos = self._data["flexvert_xpos"][indices]

        actuator_force = None
        if "actuator_force" in self._data:
            actuator_force = self._data["actuator_force"][indices]

        actuator_velocity = None
        if "actuator_velocity" in self._data:
            actuator_velocity = self._data["actuator_velocity"][indices]

        # Variable-length arrays with offsets
        efc_force = None
        efc_force_offsets = None
        if "efc_force" in self._data and "efc_force_offsets" in self._data:
            efc_force = self._data["efc_force"]
            efc_force_offsets = self._data["efc_force_offsets"]

        full_contacts = None
        full_contacts_offsets = None
        if "full_contacts" in self._data and "full_contacts_offsets" in self._data:
            full_contacts = self._data["full_contacts"]
            full_contacts_offsets = self._data["full_contacts_offsets"]

        return RecordingArrays(
            time=time,
            qpos=qpos,
            qvel=qvel,
            site_xpos=site_xpos,
            target_site_positions=target_site_positions,
            flexvert_xpos=flexvert_xpos,
            actuator_force=actuator_force,
            actuator_velocity=actuator_velocity,
            efc_force=efc_force,
            efc_force_offsets=efc_force_offsets,
            full_contacts=full_contacts,
            full_contacts_offsets=full_contacts_offsets,
            timestep=self._timestep,
        )


class EvaluationRunner:
    """Runs metric evaluation on recorded simulations.

    Loads a recorded simulation, instantiates configured metrics, and
    computes them using vectorized numpy operations where possible.

    Evaluation Modes:
        1. Vectorized (preferred): Metrics implement compute_from_recording()
           for efficient batch computation without mj_forward calls.
        2. Simulation-based: Metrics with requires_simulation=True need
           mj_forward for each frame (e.g., ROMMetric for theoretical ROM).

    Example:
        >>> config = EvaluationConfig(
        ...     recording_path=Path("recording.npz"),
        ...     metrics=["tracking_error", "actuator_force"],
        ... )
        >>> runner = EvaluationRunner(model, config)
        >>> results = runner.run()
    """

    def __init__(self, model: MjModel, config: EvaluationConfig):
        """Initialize evaluation runner.

        Args:
            model: MuJoCo model (must match recorded simulation).
            config: Evaluation configuration.
        """
        self._model = model
        self._config = config

        # Create MjData for metric initialization (some metrics need it)
        # This is only used during metric __init__, not for evaluation
        self._data = mujoco.MjData(model)

        # Load recording
        self._reader = RecordingReader(config.recording_path)

        # Initialize metric registry if needed
        if not _METRIC_REGISTRY:
            _populate_registry()

        # Instantiate metrics
        self._metrics = self._create_metrics()

        logger.info(
            f"Initialized evaluation with {len(self._metrics)} metrics "
            f"for {self._reader.num_frames} frames"
        )

    def _create_metrics(self) -> list[BaseMetric]:
        """Create metric instances from config."""
        metrics: list[BaseMetric] = []

        # Metrics that require FlexcompData instead of model/data
        FLEXCOMP_METRICS = {
            "displacement",
            "edge_strain",
            "edge_stress",
            "element_strain",
            "element_stress",
            "deformation_energy",
        }

        # Metrics that optionally use FlexcompData for enhanced functionality
        # (e.g., pressure_distribution uses flex_data for per-element pressure)
        FLEX_OPTIONAL_METRICS = {
            "pressure_distribution",
            "contact_force",
        }

        # Actuation metrics that support selected_actuators param
        ACTUATION_METRICS = {"actuator_force"}

        for spec in self._config.metrics:
            if isinstance(spec, str):
                spec = MetricSpec(name=spec)

            metric_cls = get_metric_class(spec.name)
            if metric_cls is None:
                logger.warning(f"Unknown metric: {spec.name}, skipping")
                continue

            try:
                # Check if this is a FlexcompData-based metric
                if spec.name in FLEXCOMP_METRICS:
                    # These metrics require flex_data parameter
                    if "flex_data" not in spec.params:
                        # Try to create FlexcompData from model/data
                        # User must specify flex_name or flex_id in params
                        # Use .get() to avoid mutating the original spec.params
                        flex_name = spec.params.get("flex_name")
                        flex_id = spec.params.get("flex_id")
                        # Filter out flex_name/flex_id from params passed to constructor
                        metric_params = {
                            k: v
                            for k, v in spec.params.items()
                            if k not in ("flex_name", "flex_id")
                        }

                        if flex_name is not None:
                            from exoforge_evaluation.core.flexcomp_data import (
                                FlexcompData,
                            )

                            flex_data = FlexcompData.from_name(
                                self._model, self._data, flex_name
                            )
                            metric = metric_cls(flex_data=flex_data, **metric_params)
                            metrics.append(metric)
                            logger.debug(
                                f"Created metric: {spec.name} (flex: {flex_name})"
                            )
                        elif flex_id is not None:
                            from exoforge_evaluation.core.flexcomp_data import (
                                FlexcompData,
                            )

                            flex_data = FlexcompData.from_flex_id(
                                self._model, self._data, flex_id
                            )
                            metric = metric_cls(flex_data=flex_data, **metric_params)
                            metrics.append(metric)
                            logger.debug(
                                f"Created metric: {spec.name} (flex_id: {flex_id})"
                            )
                        else:
                            logger.warning(
                                f"Metric {spec.name} requires 'flex_name' or 'flex_id' "
                                f"in params (no flex bodies in model or none specified)"
                            )
                    else:
                        metric = metric_cls(**spec.params)
                        metrics.append(metric)
                        logger.debug(f"Created metric: {spec.name}")
                    continue

                # Check if this is a flex-optional metric (pressure_distribution, contact_force)
                if spec.name in FLEX_OPTIONAL_METRICS:
                    flex_name = spec.params.get("flex_name")
                    flex_id = spec.params.get("flex_id")
                    visualization_mode = spec.params.get("visualization_mode", "points")

                    # Filter out flex_name/flex_id from params passed to constructor
                    metric_params = {
                        k: v
                        for k, v in spec.params.items()
                        if k not in ("flex_name", "flex_id")
                    }

                    # Create flex_data if specified and mode requires it
                    flex_data = None
                    needs_flex = visualization_mode in ("mesh", "cells")

                    if needs_flex and (flex_name is not None or flex_id is not None):
                        from exoforge_evaluation.core.flexcomp_data import FlexcompData

                        if flex_name is not None:
                            flex_data = FlexcompData.from_name(
                                self._model, self._data, flex_name
                            )
                            logger.debug(
                                f"Created FlexcompData for {spec.name}: {flex_name}"
                            )
                        elif flex_id is not None:
                            flex_data = FlexcompData.from_flex_id(
                                self._model, self._data, flex_id
                            )
                            logger.debug(
                                f"Created FlexcompData for {spec.name}: flex_id={flex_id}"
                            )

                    metric = metric_cls(
                        model=self._model,
                        data=self._data,
                        flex_data=flex_data,
                        **metric_params,
                    )
                    metrics.append(metric)
                    logger.debug(
                        f"Created metric: {spec.name} (flex_data={flex_data is not None})"
                    )
                    continue

                # Check if this is an actuation metric with selected_actuators
                if spec.name in ACTUATION_METRICS:
                    selected_actuators = spec.params.get("selected_actuators")
                    # Filter out selected_actuators from params passed to constructor
                    metric_params = {
                        k: v
                        for k, v in spec.params.items()
                        if k != "selected_actuators"
                    }

                    # Always create the default metric for ALL actuators
                    metric = metric_cls(
                        model=self._model, data=self._data, **metric_params
                    )
                    metrics.append(metric)
                    logger.debug(f"Created metric: {spec.name} (all actuators)")

                    # If selected_actuators provided, create additional metrics for each subset
                    if selected_actuators:
                        from exoforge_evaluation.metrics.actuation_metrics import (
                            ActuatorFilter,
                        )

                        # Handle both list of lists and single list (backwards compat)
                        if selected_actuators and isinstance(
                            selected_actuators[0], list
                        ):
                            # List of lists: create metric for each subset
                            for idx, actuator_group in enumerate(selected_actuators):
                                selected_params = dict(metric_params)
                                selected_params[
                                    "actuator_filter"
                                ] = ActuatorFilter.from_names(actuator_group)
                                selected_params[
                                    "display_name"
                                ] = f"{spec.name}_selected_{idx}"

                                selected_metric = metric_cls(
                                    model=self._model,
                                    data=self._data,
                                    **selected_params,
                                )
                                metrics.append(selected_metric)
                                logger.debug(
                                    f"Created metric: {spec.name}_selected_{idx} "
                                    f"(actuators: {actuator_group})"
                                )
                        else:
                            # Single list: create one metric for the subset
                            selected_params = dict(metric_params)
                            selected_params[
                                "actuator_filter"
                            ] = ActuatorFilter.from_names(selected_actuators)
                            selected_params["display_name"] = f"{spec.name}_selected"

                            selected_metric = metric_cls(
                                model=self._model, data=self._data, **selected_params
                            )
                            metrics.append(selected_metric)
                            logger.debug(
                                f"Created metric: {spec.name}_selected "
                                f"(actuators: {selected_actuators})"
                            )
                    continue

                # Standard metrics: try with model and data
                metric = metric_cls(model=self._model, data=self._data, **spec.params)
                metrics.append(metric)
                logger.debug(f"Created metric: {spec.name}")
            except TypeError:
                # Some metrics may not accept data parameter
                try:
                    metric = metric_cls(model=self._model, **spec.params)
                    metrics.append(metric)
                    logger.debug(f"Created metric (no data): {spec.name}")
                except Exception as e:
                    logger.warning(f"Failed to create metric {spec.name}: {e}")
            except Exception as e:
                logger.warning(f"Failed to create metric {spec.name}: {e}")

        return metrics

    def run(self) -> EvaluationResults:
        """Run evaluation on recorded simulation.

        Uses two evaluation modes:
        1. Vectorized: Metrics with compute_from_recording() - efficient batch processing
        2. All metrics must implement compute_from_recording() for vectorized
           evaluation from recorded arrays. No mj_forward calls are made.

        Returns:
            EvaluationResults with computed metrics.
        """
        import time

        start_time = time.time()

        # Determine frame range
        start = self._config.start_frame
        end = self._config.end_frame or self._reader.num_frames
        downsample = self._config.downsample

        frame_indices = list(range(start, end, downsample))
        times = self._reader.get_times()

        # Verify all metrics support vectorized evaluation
        unsupported_metrics: list[str] = []
        for metric in self._metrics:
            if not self._has_vectorized_impl(metric):
                unsupported_metrics.append(metric.name)
                logger.warning(
                    f"Metric '{metric.name}' does not implement compute_from_recording()"
                )

        if unsupported_metrics:
            logger.warning(
                f"The following metrics do not support vectorized evaluation and "
                f"will be skipped: {unsupported_metrics}"
            )

        # Filter to only metrics with vectorized implementations
        vectorized_metrics = [m for m in self._metrics if self._has_vectorized_impl(m)]

        logger.info(
            f"Computing {len(vectorized_metrics)} metrics over {len(frame_indices)} frames"
        )

        # Initialize results storage
        results_storage: dict[str, list[MetricResult]] = {
            m.name: [] for m in self._metrics
        }

        # =====================================================================
        # Vectorized metrics (efficient batch computation from recorded arrays)
        # =====================================================================
        if vectorized_metrics:
            arrays = self._reader.to_recording_arrays(frame_indices)

            for metric in vectorized_metrics:
                try:
                    result = metric.compute_from_recording(
                        model=self._model, arrays=arrays
                    )
                    results_storage[metric.name] = [result]
                    logger.debug(f"  {metric.name}: OK")
                except Exception as e:
                    logger.warning(f"  {metric.name}: FAILED - {e}")

        # =====================================================================
        # Build MetricTimeSeries
        # =====================================================================
        metric_series: dict[str, MetricTimeSeries] = {}
        times_array = times[frame_indices]

        for metric in self._metrics:
            values = results_storage.get(metric.name, [])

            # Vectorized metrics return single aggregated result
            # Simulation metrics return per-frame results that need aggregation
            if metric in vectorized_metrics:
                aggregated = values[0] if values else None
            elif values and hasattr(metric, "aggregate"):
                try:
                    aggregated = metric.aggregate(values)
                except Exception as e:
                    logger.warning(f"Failed to aggregate {metric.name}: {e}")
                    aggregated = None
            else:
                aggregated = None

            metric_series[metric.name] = MetricTimeSeries(
                name=metric.name,
                times=times_array,
                values=values,
                aggregated=aggregated,
            )

        eval_duration = time.time() - start_time

        results = EvaluationResults(
            recording_path=self._config.recording_path,
            metrics=metric_series,
            metadata=self._reader.metadata,
            eval_duration_s=eval_duration,
            config=self._config,
        )

        # Save if output path specified
        if self._config.output_path:
            results.save(self._config.output_path)

        logger.info(
            f"Evaluation complete in {eval_duration:.2f}s - "
            f"{len(metric_series)} metrics, {len(frame_indices)} frames, "
            f"{len(vectorized_metrics)} vectorized"
        )

        return results

    def _has_vectorized_impl(self, metric: BaseMetric) -> bool:
        """Check if metric has a vectorized compute_from_recording implementation.

        Args:
            metric: Metric to check.

        Returns:
            True if metric implements compute_from_recording (not just base class).
        """
        # Check if compute_from_recording is overridden from BaseMetric
        method = getattr(metric, "compute_from_recording", None)
        if method is None:
            return False

        # Check if it's the base class implementation (which raises NotImplementedError)
        # by comparing method's class to BaseMetric
        method_class = (
            method.__func__.__qualname__.split(".")[0]
            if hasattr(method, "__func__")
            else None
        )
        return method_class != "BaseMetric"


def evaluate_recording(
    model: MjModel,
    recording_path: Path,
    metrics: list[Union[MetricSpec, str]],
    output_path: Optional[Path] = None,
    downsample: int = 1,
) -> EvaluationResults:
    """Convenience function to evaluate a recording.

    Args:
        model: MuJoCo model.
        recording_path: Path to NPZ recording.
        metrics: List of metric names or MetricSpecs.
        output_path: Optional path to save results.
        downsample: Evaluate every N frames.

    Returns:
        EvaluationResults.
    """
    config = EvaluationConfig(
        recording_path=Path(recording_path),
        metrics=metrics,
        output_path=output_path,
        downsample=downsample,
    )
    runner = EvaluationRunner(model, config)
    return runner.run()
