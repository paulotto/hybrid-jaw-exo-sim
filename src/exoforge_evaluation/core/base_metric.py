#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Base Metric Framework for Exoskeleton Evaluation
=================================================

Provides the foundational classes for implementing evaluation metrics
in the exoforge_evaluation package. All concrete metrics inherit from
BaseMetric and return MetricResult containers.

Architecture:
    MetricResult: Immutable container for metric outputs
        - name: Identifier string (e.g., "contact_force")
        - values: Dict of computed values (scalars, arrays, nested dicts)
        - metadata: Optional context (timestamps, parameters, warnings)

    BaseMetric: Abstract base class for all metrics
        - name: Class-level identifier
        - compute(model, data) -> MetricResult: Main computation method
        - compute_batch(): Process multiple states efficiently
        - aggregate(): Combine results into summary statistics

Design Principles:
    1. Immutability: MetricResult is a dataclass, values should not be mutated
    2. Serializability: Results can be exported to JSON/YAML for reports
    3. Composability: Metrics can be combined via aggregation
    4. Extensibility: New metrics just subclass BaseMetric

Type Hints:
    MuJoCo's Python bindings use dynamically generated types that static
    analyzers cannot resolve. We suppress these warnings with pyright
    directives at the module level.

Usage:
    from exoforge_evaluation.core import BaseMetric, MetricResult

    class MyCustomMetric(BaseMetric):
        name = "my_metric"
        description = "Measures something important"
        units = "N"

        def compute(self, model, data):
            value = data.qpos[0]  # Example computation
            return MetricResult(
                name=self.name,
                values={"position": value, "is_valid": value > 0},
                metadata={"timestamp": data.time}
            )

    # Use the metric
    metric = MyCustomMetric()
    result = metric.compute(model, data)
    print(result.to_json())

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import mujoco


@dataclass
class RecordingArrays:
    """Container for recorded simulation arrays for vectorized metric computation.

    Holds all recorded arrays with shape (num_frames, ...) for efficient
    vectorized computation of metrics without needing to call mj_forward.

    Attributes:
        time: (num_frames,) simulation timestamps
        qpos: (num_frames, nq) joint positions
        qvel: (num_frames, nv) joint velocities
        site_xpos: (num_frames, nsite, 3) site positions in world frame
        target_site_positions: (num_frames, 3) target positions for tracking
        flexvert_xpos: (num_frames, nflexvert, 3) flex vertex positions
        actuator_force: (num_frames, nu) actuator forces
        actuator_velocity: (num_frames, nu) actuator velocities
        efc_force: Variable-length constraint forces (use offsets for indexing)
        efc_force_offsets: (num_frames+1,) offsets into efc_force array
        full_contacts: Variable-length contact structs (use offsets for indexing)
        full_contacts_offsets: (num_frames+1,) offsets into full_contacts array
        timestep: Simulation timestep in seconds
        num_frames: Number of recorded frames
    """

    time: NDArray[np.floating]
    qpos: NDArray[np.floating]
    qvel: NDArray[np.floating]
    site_xpos: Optional[NDArray[np.floating]] = None
    target_site_positions: Optional[NDArray[np.floating]] = None
    flexvert_xpos: Optional[NDArray[np.floating]] = None
    actuator_force: Optional[NDArray[np.floating]] = None
    actuator_velocity: Optional[NDArray[np.floating]] = None
    efc_force: Optional[NDArray[np.floating]] = None
    efc_force_offsets: Optional[NDArray[np.integer]] = None
    full_contacts: Optional[NDArray] = None  # Structured array
    full_contacts_offsets: Optional[NDArray[np.integer]] = None
    timestep: float = 0.001

    @property
    def num_frames(self) -> int:
        """Number of recorded frames."""
        return len(self.time)


@dataclass
class MetricResult:
    """Container for metric computation results.

    Attributes:
        name: Metric name identifier.
        values: Dict of computed metric values (scalars or arrays).
        units: Optional units string (e.g., "N", "mm", "%").
        description: Optional human-readable description.
        metadata: Optional additional information.

    Note:
        The `values` parameter accepts a dict. For convenience, you can also
        pass a dict directly to 'value' (without 's') and it will be assigned
        to 'values'. This is handled in __post_init__.
    """

    name: str
    values: dict[str, Any] = field(default_factory=dict)
    units: str = ""
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    # Allow 'value' as alias for 'values' in constructor
    value: dict[str, Any] = field(default=None, repr=False)  # type: ignore

    def __post_init__(self):
        """Handle 'value' alias for backwards compatibility."""
        if self.value is not None:
            if not self.values:
                self.values = self.value
            self.value = None  # Clear the alias field

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary, handling numpy arrays."""
        result = {
            "name": self.name,
            "values": self._convert_numpy(self.values),
            "units": self.units,
            "description": self.description,
            "metadata": self._convert_numpy(self.metadata),
        }
        return result

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @staticmethod
    def _convert_numpy(obj: Any) -> Any:
        """Recursively convert numpy types to Python native types."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: MetricResult._convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [MetricResult._convert_numpy(v) for v in obj]
        return obj

    def get_scalar(self, key: str, default: float = 0.0) -> float:
        """Get a scalar value from results."""
        val = self.values.get(key, default)
        if isinstance(val, np.ndarray):
            return float(val.mean())
        return float(val)


class BaseMetric(ABC):
    """Abstract base class for evaluation metrics.

    Subclasses must implement:
        - name: Metric identifier string
        - compute(): Compute metric from MuJoCo model/data (online evaluation)

    Two Evaluation Modes:
        1. Online (compute): Called during simulation with live model/data.
           Use for real-time monitoring or when you need mj_forward.

        2. Offline (compute_from_recording): Called with RecordingArrays for
           efficient vectorized computation from recorded data. Preferred for
           post-simulation analysis.

    Implementation Guide:
        - For metrics that CAN work from recorded arrays (most metrics):
          Override `compute_from_recording()` for vectorized batch processing.

        - For metrics that NEED live simulation (e.g., theoretical ROM sampling):
          Set `requires_simulation = True`. These will use compute() per frame.

    Example (Vectorized - preferred):
        class MyMetric(BaseMetric):
            name = "my_metric"

            def compute(self, model, data):
                # Online: single frame computation
                return MetricResult(name=self.name, values={"value": data.qpos[0]})

            def compute_from_recording(self, model, arrays, frame_indices=None):
                # Offline: vectorized computation from all frames
                qpos = arrays.qpos if frame_indices is None else arrays.qpos[frame_indices]
                return MetricResult(name=self.name, values={"mean": float(np.mean(qpos))})

    Example (Simulation-based):
        class MySimulationMetric(BaseMetric):
            name = "my_simulation_metric"

            @property
            def requires_simulation(self) -> bool:
                return True  # Needs mj_forward for each frame

            def compute(self, model, data):
                # Will be called per-frame with mj_forward
                return MetricResult(...)
    """

    name: str = "base_metric"
    description: str = ""
    units: str = ""

    def __init__(self, **kwargs):
        """Initialize metric with optional configuration."""
        self.config = kwargs

    @property
    def requires_simulation(self) -> bool:
        """Whether this metric requires live simulation (mj_forward).

        Returns False by default. Override to return True for metrics that
        need to call mj_forward, such as:
        - Metrics that sample joint space (e.g., theoretical ROM)
        - Metrics that need quantities not stored in recordings

        Metrics with requires_simulation=False can use compute_from_recording()
        for efficient vectorized offline evaluation.

        Returns:
            True if metric needs mj_forward, False if it can use recorded arrays.
        """
        return False

    @abstractmethod
    def compute(self, model: mujoco.MjModel, data: mujoco.MjData) -> MetricResult:
        """Compute metric from current simulation state.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (current state).

        Returns:
            MetricResult with computed values.
        """
        pass

    def compute_from_recording(
        self,
        model: mujoco.MjModel,
        arrays: RecordingArrays,
        frame_indices: Optional[NDArray[np.integer]] = None,
    ) -> MetricResult:
        """Compute metric from recorded arrays (vectorized).

        Override this method to enable efficient offline evaluation without
        needing to call mj_forward for each frame. The default implementation
        raises NotImplementedError.

        Args:
            model: MuJoCo model (for metadata like joint names, site names).
            arrays: RecordingArrays container with all recorded data.
            frame_indices: Optional array of frame indices to evaluate.
                          If None, evaluate all frames.

        Returns:
            MetricResult with aggregated values over all frames.

        Raises:
            NotImplementedError: If metric doesn't support offline evaluation.
        """
        raise NotImplementedError(
            f"Metric '{self.name}' does not implement compute_from_recording(). "
            f"Set requires_simulation=True or implement this method."
        )

    def compute_batch(
        self, model: mujoco.MjModel, data_list: list[mujoco.MjData]
    ) -> list[MetricResult]:
        """Compute metric for multiple states.

        Args:
            model: MuJoCo model.
            data_list: List of MuJoCo data states.

        Returns:
            List of MetricResult for each state.
        """
        return [self.compute(model, d) for d in data_list]

    def aggregate(self, results: list[MetricResult]) -> MetricResult:
        """Aggregate multiple results into summary statistics.

        Default implementation computes mean/std/min/max for scalar values.
        Override for custom aggregation logic.

        Args:
            results: List of MetricResult from compute_batch.

        Returns:
            Aggregated MetricResult with statistics.
        """
        if not results:
            return MetricResult(name=f"{self.name}_aggregate", values={})

        # Collect all scalar keys
        all_keys = set()
        for r in results:
            for k, v in r.values.items():
                if isinstance(v, (int, float, np.integer, np.floating)):
                    all_keys.add(k)

        # Compute statistics
        agg_values = {}
        for key in all_keys:
            vals = [r.values[key] for r in results if key in r.values]
            if vals:
                arr = np.array(vals)
                agg_values[f"{key}_mean"] = float(np.mean(arr))
                agg_values[f"{key}_std"] = float(np.std(arr))
                agg_values[f"{key}_min"] = float(np.min(arr))
                agg_values[f"{key}_max"] = float(np.max(arr))

        return MetricResult(
            name=f"{self.name}_aggregate",
            values=agg_values,
            metadata={"num_samples": len(results)},
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
