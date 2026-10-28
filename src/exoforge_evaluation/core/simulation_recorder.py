#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Simulation Recorder - Record PID-Controlled Simulations.

High-level module that combines ActuatorLengthTracker with StateRecorder
for comprehensive simulation recording during PID-controlled trajectory
tracking. Records both MuJoCo state and tracking-specific data (targets,
errors, PID outputs).

Architecture:
    - Wraps ActuatorLengthTracker for trajectory tracking
    - Wraps StateRecorder for state persistence
    - Adds tracking data buffers (targets, errors, controls)
    - Records at physics timestep (every mj_step)
    - Signal handlers for graceful interruption (SIGINT/SIGTERM)

Recording Components:
    State Data (from StateRecorder):
        - MuJoCo state (qpos, qvel, ctrl, act, site_xpos, flexvert_xpos)
        - Contact data (for comfort metrics)
        - Extended data (actuator_force, efc_force for evaluation metrics)

    Tracking Data (additional):
        - target_lengths: Reference actuator lengths at each timestep
        - actual_lengths: Measured actuator lengths
        - tracking_errors: target - actual (for error analysis)
        - pid_outputs: Raw PID controller outputs

Crash Recovery:
    Recordings can be recovered after interruption:
    - Signal handlers save pending data on SIGINT/SIGTERM
    - finalize_partial() saves checkpoint without cleanup
    - recover_partial_recording() reconstructs NPZ from temp files
    - find_recoverable_recordings() scans /tmp for checkpoints
    - resume_from_recording() continues from a partial recording

Usage:
    from exoforge_evaluation.core.simulation_recorder import (
        SimulationRecorder,
        RecordingConfig,
    )

    config = RecordingConfig(
        output_path=Path("recording.npz"),
        components=EVALUATION_COMPONENTS,
    )

    with SimulationRecorder.from_reference(
        model, data, reference, config
    ) as recorder:
        while data.time < reference.duration:
            mujoco.mj_step(model, data)
            recorder.record_step()

    # Results saved automatically on context exit

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import json
import logging
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union

import mujoco
import numpy as np
from numpy.typing import NDArray

from exoforge_evaluation.core.state_extractor import (
    EVALUATION_COMPONENTS,
    extract_state,
)
from exoforge_evaluation.core.state_recorder import StateRecorder

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

    from exoforge_control.tracking.reference_generator import ActuatorLengthReference
    from exoforge_control.tracking.tracker import (
        ActuatorLengthTracker,
        TrackerConfig,
    )

logger = logging.getLogger(__name__)


def _serialize_value(value: Any) -> Any:
    """Serialize a value to JSON-compatible format.

    Handles numpy types, arrays, dataclasses, and nested structures.

    Args:
        value: Value to serialize.

    Returns:
        JSON-serializable representation.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    elif isinstance(value, (np.integer, np.floating)):
        return value.item()
    elif isinstance(value, (np.bool_,)):
        return bool(value)
    elif isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        return [_serialize_value(v) for v in value]
    elif hasattr(value, "__dataclass_fields__"):
        # Dataclass - serialize all fields
        return {
            field: _serialize_value(getattr(value, field))
            for field in value.__dataclass_fields__
        }
    elif value is None or isinstance(value, (bool, int, float, str)):
        return value
    else:
        # Fallback to string representation
        return str(value)


def _parse_flex_elasticity_from_xml(
    xml_path: Optional[Union[Path, str]], flex_name: str
) -> Optional[dict[str, Any]]:
    """Parse elasticity parameters from XML for a specific flex body.

    MuJoCo does not expose elasticity FEM parameters (young, poisson, thickness)
    in the compiled model - they are only available in the XML source.

    Args:
        xml_path: Path to the model XML file (str or Path).
        flex_name: Name of the flex body to find elasticity params for.

    Returns:
        Dictionary with elasticity params if found, None otherwise.
    """
    if xml_path is None:
        return None

    xml_path = Path(xml_path)
    if not xml_path.exists():
        return None

    try:
        import xml.etree.ElementTree as ET

        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Search in deformable/flex elements (compiled models)
        for flex in root.findall(".//deformable/flex"):
            if flex.get("name") == flex_name:
                elasticity = flex.find("elasticity")
                if elasticity is not None:
                    return {
                        "young": float(elasticity.get("young", 0)),
                        "poisson": float(elasticity.get("poisson", 0)),
                        "thickness": float(elasticity.get("thickness", 0)),
                        "damping": float(elasticity.get("damping", 0)),
                        "elastic2d": elasticity.get("elastic2d", "stretch"),
                    }

        # Search in worldbody/body/flexcomp elements (source models)
        for flexcomp in root.findall(".//flexcomp"):
            if flexcomp.get("name") == flex_name:
                elasticity = flexcomp.find("elasticity")
                if elasticity is not None:
                    return {
                        "young": float(elasticity.get("young", 0)),
                        "poisson": float(elasticity.get("poisson", 0)),
                        "thickness": float(elasticity.get("thickness", 0)),
                        "damping": float(elasticity.get("damping", 0)),
                        "elastic2d": elasticity.get("elastic2d", "stretch"),
                    }

    except Exception as e:
        logger.warning(f"Failed to parse elasticity from XML for {flex_name}: {e}")

    return None


def _extract_flex_material_params(
    model: MjModel, xml_path: Optional[Path] = None
) -> dict[str, Any]:
    """Extract material parameters from all flex bodies in the model.

    Extracts parameters from MuJoCo's compiled model arrays and optionally
    parses the XML for elasticity FEM parameters not available in compiled form.

    Detects material type:
        - Edge mode: Constraint-based (flex_edgestiffness or flex_bending non-zero)
        - Elasticity mode: FEM-based (requires XML parsing for full params)

    Args:
        model: Compiled MuJoCo model.
        xml_path: Optional path to XML for elasticity parameter extraction.

    Returns:
        Dictionary mapping flex names to their material parameters.
    """
    if model.nflex == 0:
        return {}

    flex_materials: dict[str, Any] = {}

    for flex_id in range(model.nflex):
        try:
            # Get flex name
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, flex_id)
            if name is None:
                name = f"flex_{flex_id}"

            # Common parameters from model arrays
            flex_info: dict[str, Any] = {
                "flex_id": int(flex_id),
            }

            # Safely extract optional parameters
            try:
                flex_info["dim"] = int(model.flex_dim[flex_id])
                flex_info["radius"] = float(model.flex_radius[flex_id])
                flex_info["n_vertices"] = int(model.flex_vertnum[flex_id])
                flex_info["n_elements"] = int(model.flex_elemnum[flex_id])
                flex_info["n_edges"] = int(model.flex_edgenum[flex_id])
                flex_info["rigid"] = bool(model.flex_rigid[flex_id])
                flex_info["centered"] = bool(model.flex_centered[flex_id])
            except (IndexError, AttributeError) as e:
                logger.debug(f"Could not extract basic flex params for {name}: {e}")

            # Contact parameters
            try:
                flex_info["contact"] = {
                    "contype": int(model.flex_contype[flex_id]),
                    "conaffinity": int(model.flex_conaffinity[flex_id]),
                    "condim": int(model.flex_condim[flex_id]),
                    "priority": int(model.flex_priority[flex_id]),
                    "friction": model.flex_friction[flex_id].tolist(),
                    "solref": model.flex_solref[flex_id].tolist(),
                    "solimp": model.flex_solimp[flex_id].tolist(),
                    "margin": float(model.flex_margin[flex_id]),
                    "gap": float(model.flex_gap[flex_id]),
                    "selfcollide": int(model.flex_selfcollide[flex_id]),
                    "internal": bool(model.flex_internal[flex_id]),
                }
            except (IndexError, AttributeError) as e:
                logger.debug(f"Could not extract contact params for {name}: {e}")

            # Detect material type: edge mode if edgestiffness is non-zero
            # Note: flex_bending is per-edge (not per-flex), check edgestiffness for mode detection
            try:
                edge_stiffness = float(model.flex_edgestiffness[flex_id])
                edge_damping = float(model.flex_edgedamping[flex_id])

                # Also check if any edges in this flex have bending stiffness
                edge_adr = model.flex_edgeadr[flex_id]
                edge_num = model.flex_edgenum[flex_id]
                # flex_bending has shape (n_edges, 17) where 17 is bending stiffness coeffs
                edge_bending_slice = model.flex_bending[edge_adr : edge_adr + edge_num]
                has_bending = (
                    edge_bending_slice.any() if edge_bending_slice.size > 0 else False
                )

                is_edge_mode = edge_stiffness != 0 or edge_damping != 0 or has_bending
            except (IndexError, AttributeError) as e:
                logger.debug(f"Could not detect material type for {name}: {e}")
                # Default to unknown mode
                is_edge_mode = False
                edge_stiffness = 0.0
                edge_damping = 0.0
                has_bending = False

            if is_edge_mode:
                flex_info["material_type"] = "edge_constraint"
                try:
                    flex_info["edge"] = {
                        "stiffness": edge_stiffness,
                        "damping": edge_damping,
                        "has_bending": bool(has_bending),
                        "equality": bool(model.flex_edgeequality[flex_id]),
                    }
                except (IndexError, AttributeError) as e:
                    flex_info["edge"] = {
                        "stiffness": edge_stiffness,
                        "damping": edge_damping,
                        "has_bending": bool(has_bending),
                    }
                    logger.debug(f"Could not extract edge equality for {name}: {e}")

                # Rayleigh damping (also available in edge mode)
                try:
                    flex_info["damping"] = float(model.flex_damping[flex_id])
                except (IndexError, AttributeError):
                    pass

                # Find matching equality constraint for edge mode
                # Equality type mjEQ_FLEX = 4
                try:
                    for eq_id in range(model.neq):
                        if model.eq_type[eq_id] == 4:  # mjEQ_FLEX
                            eq_obj_id = model.eq_obj1id[eq_id]
                            if eq_obj_id == flex_id:
                                flex_info["equality_constraint"] = {
                                    "solref": model.eq_solref[eq_id].tolist(),
                                    "solimp": model.eq_solimp[eq_id].tolist(),
                                }
                                break
                except (IndexError, AttributeError) as e:
                    logger.debug(
                        f"Could not extract equality constraint for {name}: {e}"
                    )
            else:
                flex_info["material_type"] = "elasticity_fem"
                # Rayleigh damping (only param available in compiled model)
                try:
                    flex_info["damping"] = float(model.flex_damping[flex_id])
                except (IndexError, AttributeError):
                    pass

                # Try to parse elasticity params from XML
                if xml_path is not None:
                    elasticity_params = _parse_flex_elasticity_from_xml(xml_path, name)
                    if elasticity_params is not None:
                        flex_info["elasticity"] = elasticity_params
                    else:
                        flex_info["elasticity"] = {
                            "note": "Elasticity params not available in compiled model. "
                            "Provide XML path or check original model file."
                        }
                else:
                    flex_info["elasticity"] = {
                        "note": "Elasticity params require XML parsing. "
                        "Pass xml_path to extract young, poisson, thickness."
                    }

            flex_materials[name] = flex_info

        except Exception as e:
            # Catch-all for any unexpected errors to prevent crashes
            logger.warning(
                f"Failed to extract flex material params for flex {flex_id}: {e}"
            )
            flex_materials[f"flex_{flex_id}"] = {
                "flex_id": flex_id,
                "error": str(e),
            }

    return flex_materials


def _build_comprehensive_metadata(
    model: MjModel,
    tracker: ActuatorLengthTracker,
    config: RecordingConfig,
    tracker_config: Optional[TrackerConfig] = None,
    reference: Optional[ActuatorLengthReference] = None,
    reference_path: Optional[Path] = None,
    tracking_site: Optional[str] = None,
    xml_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Build comprehensive metadata for full reproducibility.

    Stores all configuration parameters needed to reproduce the recording.

    Args:
        model: MuJoCo model.
        tracker: Configured tracker.
        config: Recording configuration.
        tracker_config: Tracker configuration (if available).
        reference: Reference trajectory (if available).
        reference_path: Path to reference file (if loaded from file).
        tracking_site: Tracking site name.
        xml_path: Path to model XML for flex elasticity parameter extraction.

    Returns:
        Comprehensive metadata dictionary.
    """
    # Get tracker's internal config if not provided
    if tracker_config is None:
        tracker_config = tracker._config

    # Model information
    model_info = {
        "timestep": float(model.opt.timestep),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "nsite": int(model.nsite),
        "njnt": int(model.njnt),
        "ntendon": int(model.ntendon),
        "nflex": int(model.nflex),
        "gravity": model.opt.gravity.tolist(),
        "integrator": int(model.opt.integrator),
    }

    # Extract flex material parameters if model has flex bodies
    if model.nflex > 0:
        model_info["flex_materials"] = _extract_flex_material_params(model, xml_path)

    # Actuator information
    actuator_info = {
        "num_actuators": int(tracker.num_actuators),
        "actuator_names": tracker.actuator_names,
        "actuator_ids": [int(i) for i in tracker.actuator_ids],
    }

    # PID configuration (crucial for reproducibility)
    pid_config = tracker_config.pid_config
    pid_info = {
        "kp": _serialize_value(pid_config.kp),
        "ki": _serialize_value(pid_config.ki),
        "kd": _serialize_value(pid_config.kd),
        "anti_windup_limit": pid_config.anti_windup_limit,  # Can be None (auto)
        "anti_windup_limit_effective": float(pid_config.get_anti_windup_limit()),
        "derivative_filter_tau": float(pid_config.derivative_filter_tau),
        "error_deadband": float(pid_config.error_deadband),
        "output_limits": list(pid_config.output_limits),
        "invert_error": bool(pid_config.invert_error),
    }

    # Tracker configuration
    tracker_info = {
        "interpolation_kind": tracker_config.interpolation_kind,
        "loop_trajectory": tracker_config.loop_trajectory,
        "record_history": tracker_config.record_history,
        "history_downsample": tracker_config.history_downsample,
        "pid_config": pid_info,
    }

    # Recording configuration
    recording_info = {
        "components": config.components,
        "buffer_size": config.buffer_size,
        "precision": config.precision,
        "record_tracking_data": config.record_tracking_data,
    }

    # Reference information
    reference_info: dict[str, Any] = {}
    if reference is not None:
        reference_info = {
            "num_frames": reference.num_frames,
            "num_actuators": reference.num_actuators,
            "duration": float(reference.duration),
            "sample_rate": float(reference.sample_rate),
            "actuator_names": reference.actuator_names,
            "actuator_ids": (
                [int(i) for i in reference.actuator_ids]
                if reference.actuator_ids
                else None
            ),
            "metadata": _serialize_value(reference.metadata),
        }
    if reference_path is not None:
        reference_info["file_path"] = str(reference_path)

    # Tracking site
    if tracking_site:
        actuator_info["tracking_site"] = tracking_site

    # Combine all metadata
    metadata = {
        "format_version": 2,  # Bumped version for comprehensive metadata
        "model": model_info,
        "actuator": actuator_info,
        "tracker": tracker_info,
        "recording": recording_info,
        "reference": reference_info,
        # Include any user-provided metadata
        **config.metadata,
    }

    return metadata


@dataclass
class RecordingConfig:
    """Configuration for simulation recording.

    Attributes:
        output_path: Path to save recording (NPZ file).
        components: State components to record (default: EVALUATION_COMPONENTS).
        buffer_size: Frames to buffer before flushing to disk.
        precision: Float precision for storage ("float32" or "float64").
        record_tracking_data: Whether to record tracking-specific data.
        record_interval: Record every N simulation steps (1 = every step).
            Use this to downsample recordings when using small timesteps.
            The effective recording timestep becomes model.opt.timestep * record_interval.
        tracking_buffer_size: Flush tracking data every N frames (default: same as buffer_size).
            Set to match state buffer for consistent checkpointing.
        install_signal_handlers: Install SIGINT/SIGTERM handlers for graceful recovery.
        metadata: Additional metadata to store in recording.
    """

    output_path: Path
    components: list[str] = field(default_factory=lambda: list(EVALUATION_COMPONENTS))
    buffer_size: int = 100
    precision: str = "float32"
    record_tracking_data: bool = True
    record_interval: int = 1
    tracking_buffer_size: Optional[int] = None  # Default: same as buffer_size
    install_signal_handlers: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecordingResult:
    """Results from a simulation recording session.

    Attributes:
        output_path: Path to saved recording.
        num_frames: Number of frames recorded.
        sim_duration_s: Total simulation duration in seconds.
        sim_start_time_s: Simulation start time in seconds.
        sim_end_time_s: Simulation end time in seconds.
        record_interval: Recording interval (steps between recorded frames).
        recording_timestep_s: Effective timestep between recorded frames.
        wall_clock_duration_s: Wall-clock time taken for recording (None if not tracked).
        realtime_factor: Ratio of simulation time to wall-clock time (None if not tracked).
            Values > 1.0 mean faster than realtime, < 1.0 slower.
    """

    output_path: Path
    num_frames: int
    sim_duration_s: float
    sim_start_time_s: float = 0.0
    sim_end_time_s: float = 0.0
    record_interval: int = 1
    recording_timestep_s: float = 0.0
    wall_clock_duration_s: Optional[float] = None
    realtime_factor: Optional[float] = None

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            f"Recording saved to: {self.output_path}",
            f"  Frames: {self.num_frames}",
            f"  Simulation time: {self.sim_start_time_s:.3f}s - {self.sim_end_time_s:.3f}s",
            f"  Simulation duration: {self.sim_duration_s:.3f}s",
        ]
        if self.wall_clock_duration_s is not None and self.wall_clock_duration_s > 0:
            lines.append(f"  Wall-clock duration: {self.wall_clock_duration_s:.3f}s")
            if self.realtime_factor is not None:
                lines.append(f"  Realtime factor: {self.realtime_factor:.2f}x")
        if self.record_interval > 1:
            lines.append(f"  Record interval: every {self.record_interval} steps")
            lines.append(
                f"  Recording timestep: {self.recording_timestep_s * 1000:.3f} ms"
            )
        return "\n".join(lines)


class SimulationRecorder:
    """Records PID-controlled simulations with tracking data.

    Combines ActuatorLengthTracker with StateRecorder to capture both
    MuJoCo state and PID tracking data during trajectory following.

    The recorder captures data at every physics timestep. Call record_step()
    after each mj_step() to capture the current state.

    Example:
        >>> config = RecordingConfig(output_path=Path("sim.npz"))
        >>> with SimulationRecorder.from_reference(
        ...     model, data, reference, config
        ... ) as recorder:
        ...     while data.time < reference.duration:
        ...         mujoco.mj_step(model, data)
        ...         recorder.record_step()
        >>> print(recorder.result.summary())
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        tracker: ActuatorLengthTracker,
        config: RecordingConfig,
        *,
        tracker_config: Optional[TrackerConfig] = None,
        reference: Optional[ActuatorLengthReference] = None,
        reference_path: Optional[Path] = None,
        tracking_site: Optional[str] = None,
        xml_path: Optional[Path] = None,
    ):
        """Initialize simulation recorder.

        Prefer using factory methods (from_reference, from_reference_file)
        instead of direct construction.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (modified during simulation).
            tracker: Configured ActuatorLengthTracker.
            config: Recording configuration.
            tracker_config: Tracker configuration (for metadata).
            reference: Reference trajectory (for metadata).
            reference_path: Path to reference file (for metadata).
            tracking_site: Tracking site name (for metadata).
            xml_path: Path to model XML for flex elasticity parameter extraction.
        """
        self._model = model
        self._data = data
        self._tracker = tracker
        self._config = config

        # Build comprehensive metadata for full reproducibility
        metadata = _build_comprehensive_metadata(
            model=model,
            tracker=tracker,
            config=config,
            tracker_config=tracker_config,
            reference=reference,
            reference_path=reference_path,
            tracking_site=tracking_site,
            xml_path=xml_path,
        )

        # Calculate effective recording timestep (accounting for downsampling)
        self._record_interval = config.record_interval
        self._recording_timestep = model.opt.timestep * self._record_interval
        self._step_counter = 0  # Track simulation steps for downsampling

        # Initialize state recorder with effective recording timestep
        self._state_recorder = StateRecorder(
            path=config.output_path,
            metadata=metadata,
            buffer_size=config.buffer_size,
            precision=config.precision,  # type: ignore[arg-type]
            uniform_time=True,
            timestep=self._recording_timestep,  # Use effective timestep
        )

        # Tracking data buffers (if enabled)
        self._record_tracking = config.record_tracking_data
        self._tracking_targets: list[NDArray[np.floating]] = []
        self._tracking_actuals: list[NDArray[np.floating]] = []
        self._tracking_errors: list[NDArray[np.floating]] = []
        self._tracking_controls: list[NDArray[np.floating]] = []
        self._target_site_positions: list[
            NDArray[np.floating]
        ] = []  # Cartesian targets

        # Store reference for target position interpolation
        self._reference = reference
        self._target_pos_interpolator: Optional[Any] = None
        if reference is not None and reference.target_positions is not None:
            from scipy.interpolate import interp1d

            self._target_pos_interpolator = interp1d(
                reference.times,
                reference.target_positions,
                axis=0,
                kind="linear",
                bounds_error=False,
                fill_value=(
                    reference.target_positions[0],
                    reference.target_positions[-1],
                ),  # type: ignore[arg-type]
            )

        # Tracking buffer configuration
        self._tracking_buffer_size = (
            config.tracking_buffer_size
            if config.tracking_buffer_size is not None
            else config.buffer_size
        )
        self._tracking_chunk_idx = 0

        # Recording state
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
        self._wall_clock_start: Optional[float] = None  # Wall-clock start time
        self._finalized = False
        self._result: Optional[RecordingResult] = None
        self._interrupted = False

        # Signal handling
        self._install_signal_handlers = config.install_signal_handlers
        self._original_handlers: dict[int, Any] = {}
        self._signal_received: Optional[int] = None

    # =========================================================================
    # Factory methods
    # =========================================================================

    @classmethod
    def from_reference(
        cls,
        model: MjModel,
        data: MjData,
        reference: ActuatorLengthReference,
        config: RecordingConfig,
        tracker_config: Optional[TrackerConfig] = None,
        tracking_site: Optional[str] = None,
        actuator_ids: Optional[Sequence[int]] = None,
        xml_path: Optional[Path] = None,
        actuator_names: Optional[Sequence[str]] = None,
    ) -> SimulationRecorder:
        """Create recorder from pre-generated reference.

        If tracker_config or tracking_site are not provided explicitly,
        they will be loaded from the reference if available.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            reference: Pre-generated actuator length reference.
            config: Recording configuration.
            tracker_config: Optional tracker/PID configuration. If None and
                reference has tracker_config stored, uses that.
            tracking_site: Site name to record position (for kinematics). If None
                and reference has tracking_site stored, uses that.
            actuator_ids: Expected actuator IDs (must match the reference).
            xml_path: Path to model XML for flex elasticity parameter extraction.
            actuator_names: Expected actuator names (must match the reference).

        Returns:
            Configured SimulationRecorder.
        """
        # Import here to avoid circular imports
        from exoforge_control.tracking.tracker import ActuatorLengthTracker

        # Use config from reference if not explicitly provided
        effective_tracker_config = tracker_config
        if effective_tracker_config is None and reference.tracker_config is not None:
            effective_tracker_config = reference.get_tracker_config()
            logger.debug("Using tracker_config from reference")

        effective_tracking_site = tracking_site
        if effective_tracking_site is None and reference.tracking_site is not None:
            effective_tracking_site = reference.tracking_site
            logger.debug(
                f"Using tracking_site from reference: {effective_tracking_site}"
            )

        tracker = ActuatorLengthTracker.from_reference(
            model,
            data,
            reference,
            config=effective_tracker_config,
            tracking_site=effective_tracking_site,
            actuator_ids=actuator_ids,
            actuator_names=actuator_names,
        )
        return cls(
            model,
            data,
            tracker,
            config,
            tracker_config=effective_tracker_config,
            reference=reference,
            tracking_site=effective_tracking_site,
            xml_path=xml_path,
        )

    @classmethod
    def from_reference_file(
        cls,
        model: MjModel,
        data: MjData,
        reference_path: Path | str,
        config: RecordingConfig,
        tracker_config: Optional[TrackerConfig] = None,
        tracking_site: Optional[str] = None,
        actuator_ids: Optional[Sequence[int]] = None,
        xml_path: Optional[Path] = None,
        actuator_names: Optional[Sequence[str]] = None,
    ) -> SimulationRecorder:
        """Create recorder from reference H5 file.

        If tracker_config or tracking_site are not provided explicitly,
        they will be loaded from the reference file if available.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            reference_path: Path to reference H5 file.
            config: Recording configuration.
            tracker_config: Optional tracker/PID configuration. If None and
                reference file has tracker_config stored, uses that.
            tracking_site: Site name to record position. If None and reference
                file has tracking_site stored, uses that.
            actuator_ids: Expected actuator IDs (must match the reference).
            xml_path: Path to model XML for flex elasticity parameter extraction.
            actuator_names: Expected actuator names (must match the reference).

        Returns:
            Configured SimulationRecorder.
        """
        from exoforge_control.tracking.reference_generator import (
            ActuatorLengthReference,
        )

        reference_path = Path(reference_path)
        reference = ActuatorLengthReference.load(reference_path)

        # Use config from reference if not explicitly provided
        effective_tracker_config = tracker_config
        if effective_tracker_config is None and reference.tracker_config is not None:
            from exoforge_control.tracking.tracker import TrackerConfig

            effective_tracker_config = TrackerConfig.from_dict(reference.tracker_config)
            logger.debug("Using tracker_config from reference file")

        effective_tracking_site = tracking_site
        if effective_tracking_site is None and reference.tracking_site is not None:
            effective_tracking_site = reference.tracking_site
            logger.debug(
                f"Using tracking_site from reference file: {effective_tracking_site}"
            )

        # Use the from_reference factory which handles the rest
        recorder = cls.from_reference(
            model,
            data,
            reference,
            config,
            tracker_config=effective_tracker_config,
            tracking_site=effective_tracking_site,
            actuator_ids=actuator_ids,
            xml_path=xml_path,
            actuator_names=actuator_names,
        )
        # Update reference_path in metadata (from_reference doesn't know the path)
        recorder._state_recorder.metadata["reference"]["file_path"] = str(
            reference_path
        )
        return recorder

    @classmethod
    def from_tracker(
        cls,
        model: MjModel,
        data: MjData,
        tracker: ActuatorLengthTracker,
        config: RecordingConfig,
    ) -> SimulationRecorder:
        """Create recorder from existing tracker.

        Use this when you have a pre-configured tracker.

        Note: Some metadata (tracker_config, reference_path) may be incomplete
        when using this method. For full reproducibility, use from_reference
        or from_reference_file.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            tracker: Pre-configured ActuatorLengthTracker with reference set.
            config: Recording configuration.

        Returns:
            Configured SimulationRecorder.

        Raises:
            ValueError: If tracker has no reference set.
        """
        if tracker.reference is None:
            raise ValueError("Tracker must have a reference set")
        return cls(
            model,
            data,
            tracker,
            config,
            reference=tracker.reference,
        )

    @classmethod
    def resume_from_recording(
        cls,
        model: MjModel,
        data: MjData,
        recording_path: Path,
        config: RecordingConfig,
        validate: bool = True,
        frame_tolerance: int = 10,
    ) -> SimulationRecorder:
        """Resume recording from a partial/complete recording.

        Loads the recording, validates consistency with current setup,
        initializes MuJoCo state to the last recorded frame, and creates
        a recorder starting from that point.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (will be set to last recorded state).
            recording_path: Path to existing recording NPZ file.
            config: Recording configuration (output_path for new recording).
            validate: Validate model/reference consistency (default: True).
            frame_tolerance: Allowed frame count mismatch for validation.

        Returns:
            SimulationRecorder ready to continue from last frame.

        Raises:
            FileNotFoundError: If recording file not found.
            ValueError: If validation fails (model mismatch, etc.).
        """
        from exoforge_control.tracking.reference_generator import (
            ActuatorLengthReference,
        )
        from exoforge_control.tracking.tracker import (
            ActuatorLengthTracker,
            TrackerConfig,
        )

        recording_path = Path(recording_path)
        if not recording_path.exists():
            raise FileNotFoundError(f"Recording not found: {recording_path}")

        # Load recording
        recording = np.load(recording_path, allow_pickle=True)
        metadata = json.loads(str(recording.get("metadata", "{}")))

        # Extract last frame state
        qpos = recording.get("qpos")
        qvel = recording.get("qvel")
        if qpos is None or qvel is None:
            raise ValueError("Recording missing qpos/qvel - cannot resume")

        num_frames = qpos.shape[0]
        last_frame_idx = num_frames - 1

        # Validate model compatibility
        if validate:
            model_info = metadata.get("model", {})
            if model_info.get("nq") != model.nq:
                raise ValueError(
                    f"Model nq mismatch: recording has {model_info.get('nq')}, "
                    f"current model has {model.nq}"
                )
            if model_info.get("nv") != model.nv:
                raise ValueError(
                    f"Model nv mismatch: recording has {model_info.get('nv')}, "
                    f"current model has {model.nv}"
                )
            if model_info.get("nu") != model.nu:
                raise ValueError(
                    f"Model nu mismatch: recording has {model_info.get('nu')}, "
                    f"current model has {model.nu}"
                )

        # Set MuJoCo state to last recorded frame
        data.qpos[:] = qpos[last_frame_idx]
        data.qvel[:] = qvel[last_frame_idx]

        if "ctrl" in recording:
            ctrl = recording["ctrl"]
            data.ctrl[:] = ctrl[last_frame_idx]

        if "act" in recording:
            act = recording["act"]
            if act.shape[1] > 0:
                data.act[:] = act[last_frame_idx]

        # Calculate resume time
        sim_info = metadata.get("simulation", {})
        recording_timestep = sim_info.get("recording_timestep_s", model.opt.timestep)
        resume_time = num_frames * recording_timestep
        data.time = resume_time

        # Forward dynamics to make state consistent
        mujoco.mj_forward(model, data)

        # Load reference from metadata
        ref_info = metadata.get("reference", {})
        ref_path = ref_info.get("file_path")
        if ref_path is None:
            raise ValueError("Recording missing reference file path - cannot resume")

        reference = ActuatorLengthReference.load(Path(ref_path))

        # Validate reference consistency
        if validate:
            rec_ref_frames = ref_info.get("num_frames")
            if rec_ref_frames is not None:
                if abs(rec_ref_frames - reference.num_frames) > frame_tolerance:
                    raise ValueError(
                        f"Reference frame count mismatch: recording has {rec_ref_frames}, "
                        f"file has {reference.num_frames}"
                    )

        # Load tracker config from metadata
        tracker_info = metadata.get("tracker", {})
        pid_info = tracker_info.get("pid_config", {})

        from exoforge_control.pid import PIDConfig

        pid_config = PIDConfig(
            kp=np.array(pid_info.get("kp", [100.0])),
            ki=np.array(pid_info.get("ki", [10.0])),
            kd=np.array(pid_info.get("kd", [1.0])),
            anti_windup_limit=pid_info.get("anti_windup_limit"),
            derivative_filter_tau=pid_info.get("derivative_filter_tau", 0.01),
            error_deadband=pid_info.get("error_deadband", 0.0),
            output_limits=tuple(pid_info.get("output_limits", (-1.0, 1.0))),
            invert_error=pid_info.get("invert_error", False),
        )

        tracker_config = TrackerConfig(
            pid_config=pid_config,
            interpolation_kind=tracker_info.get("interpolation_kind", "linear"),
            loop_trajectory=tracker_info.get("loop_trajectory", False),
            record_history=tracker_info.get("record_history", False),
            history_downsample=tracker_info.get("history_downsample", 1),
        )

        # Get tracking site
        actuator_info = metadata.get("actuator", {})
        tracking_site = actuator_info.get("tracking_site")

        # Create tracker
        tracker = ActuatorLengthTracker.from_reference(
            model,
            data,
            reference,
            config=tracker_config,
            tracking_site=tracking_site,
        )

        # Update config metadata to indicate resume
        config.metadata["resumed_from"] = str(recording_path)
        config.metadata["resume_frame"] = num_frames
        config.metadata["resume_time"] = resume_time

        logger.info(
            f"Resuming from frame {num_frames} (t={resume_time:.3f}s) of {recording_path}"
        )

        return cls(
            model,
            data,
            tracker,
            config,
            tracker_config=tracker_config,
            reference=reference,
            reference_path=Path(ref_path) if ref_path else None,
            tracking_site=tracking_site,
        )

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def tracker(self) -> ActuatorLengthTracker:
        """Underlying actuator length tracker."""
        return self._tracker

    @property
    def state_recorder(self) -> StateRecorder:
        """Underlying state recorder."""
        return self._state_recorder

    @property
    def num_frames(self) -> int:
        """Number of frames recorded so far."""
        return self._state_recorder.num_frames

    @property
    def result(self) -> Optional[RecordingResult]:
        """Recording result (available after finalize)."""
        return self._result

    @property
    def reference(self) -> Optional[ActuatorLengthReference]:
        """Reference trajectory being tracked."""
        return self._tracker.reference

    # =========================================================================
    # Context manager
    # =========================================================================

    def __enter__(self) -> SimulationRecorder:
        """Context manager entry - install tracker callback and signal handlers."""
        self._tracker.__enter__()
        self._start_time = self._data.time
        self._wall_clock_start = time.perf_counter()  # Track wall-clock time

        # Install signal handlers for graceful interruption
        if self._install_signal_handlers:
            self._install_signal_handlers_impl()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - finalize recording."""
        # Compute wall-clock duration
        wall_clock_duration = None
        if self._wall_clock_start is not None:
            wall_clock_duration = time.perf_counter() - self._wall_clock_start

        # Restore original signal handlers
        if self._install_signal_handlers:
            self._restore_signal_handlers()

        self._tracker.__exit__(exc_type, exc_val, exc_tb)
        if not self._finalized:
            if exc_type is None and not self._interrupted:
                self.finalize(wall_clock_duration_s=wall_clock_duration)
            elif self._interrupted:
                # Graceful interruption - save partial recording
                logger.info("Interrupted - saving partial recording...")
                self.finalize_partial(wall_clock_duration_s=wall_clock_duration)
            else:
                # Exception occurred, save partial if possible
                logger.warning(f"Exception occurred: {exc_type.__name__}: {exc_val}")
                try:
                    self.finalize_partial(wall_clock_duration_s=wall_clock_duration)
                except Exception as e:
                    logger.error(f"Failed to save partial recording: {e}")
                    self._state_recorder._cleanup_temp()

    # =========================================================================
    # Signal handling
    # =========================================================================

    def _install_signal_handlers_impl(self) -> None:
        """Install signal handlers for SIGINT and SIGTERM."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._original_handlers[sig] = signal.signal(sig, self._signal_handler)
            except (ValueError, OSError) as e:
                # Can't set signal handler (e.g., not main thread)
                logger.debug(f"Could not install handler for {sig.name}: {e}")

    def _restore_signal_handlers(self) -> None:
        """Restore original signal handlers."""
        for sig, handler in self._original_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        self._original_handlers.clear()

    def _signal_handler(self, signum: int, frame: Optional[FrameType]) -> None:
        """Handle interruption signals (SIGINT/SIGTERM).

        Sets interrupted flag and raises KeyboardInterrupt for SIGINT
        or SystemExit for SIGTERM to trigger cleanup.
        """
        self._signal_received = signum
        self._interrupted = True
        sig_name = signal.Signals(signum).name
        logger.info(f"Received {sig_name} - will save partial recording")

        # Re-raise to trigger context manager exit
        if signum == signal.SIGINT:
            raise KeyboardInterrupt(f"Recording interrupted by {sig_name}")
        else:
            raise SystemExit(f"Recording terminated by {sig_name}")

    # =========================================================================
    # Recording methods
    # =========================================================================

    def record_step(self) -> None:
        """Record current simulation state and tracking data.

        Call this after each mj_step() to capture the current state.
        Records both MuJoCo state components and tracking-specific data.

        When record_interval > 1, only records every N-th step to reduce
        file size for simulations with small timesteps.

        Raises:
            RuntimeError: If recorder is already finalized.
        """
        if self._finalized:
            raise RuntimeError("Recorder already finalized")

        # Increment step counter and check if we should record this step
        self._step_counter += 1
        if self._step_counter < self._record_interval:
            return  # Skip this step
        self._step_counter = 0  # Reset counter

        # Extract and record state
        state = extract_state(self._model, self._data, self._config.components)
        self._state_recorder.append(state)

        # Record tracking data
        if self._record_tracking:
            self._record_tracking_step()

    def _record_tracking_step(self) -> None:
        """Record tracking-specific data for current step."""
        # Get current time (with loop/clamp handling)
        current_time = self._data.time
        if self._tracker._interpolator is not None:
            if self._tracker._config.loop_trajectory:
                duration = self._tracker._reference_duration
                if duration > 0:
                    current_time = current_time % duration
            else:
                current_time = np.clip(
                    current_time, 0.0, self._tracker._reference_duration
                )

        # Get current actuator length targets from tracker's interpolator
        if self._tracker._interpolator is not None:
            targets = self._tracker._interpolator(current_time)
        else:
            targets = np.zeros(self._tracker.num_actuators)

        # Get actual lengths for tracked actuators
        actuals = self._data.actuator_length[self._tracker.actuator_ids]

        # Compute errors
        errors = targets - actuals

        # Get controls for tracked actuators
        controls = self._data.ctrl[self._tracker.actuator_ids]

        # Append actuator tracking data to buffers
        self._tracking_targets.append(targets.copy())
        self._tracking_actuals.append(actuals.copy())
        self._tracking_errors.append(errors.copy())
        self._tracking_controls.append(controls.copy())

        # Record target site position (Cartesian) if available
        if self._target_pos_interpolator is not None:
            target_site_pos = self._target_pos_interpolator(current_time)
            self._target_site_positions.append(target_site_pos.copy())

        # Periodic flush of tracking data (sync with state buffer for recovery)
        if len(self._tracking_targets) >= self._tracking_buffer_size:
            self._flush_tracking_buffer()

    def _flush_tracking_buffer(self) -> None:
        """Flush tracking buffers to temp files for crash recovery.

        Called periodically to ensure tracking data is persisted alongside
        state data checkpoints. Enables recovery of tracking data on crash.
        """
        if not self._tracking_targets:
            return

        temp_dir = self._state_recorder.temp_dir
        chunk_idx = self._tracking_chunk_idx

        # Stack and save each buffer
        targets = np.stack(self._tracking_targets, axis=0)
        actuals = np.stack(self._tracking_actuals, axis=0)
        errors = np.stack(self._tracking_errors, axis=0)
        controls = np.stack(self._tracking_controls, axis=0)

        np.save(temp_dir / f"tracking_targets_{chunk_idx:06d}.npy", targets)
        np.save(temp_dir / f"tracking_actuals_{chunk_idx:06d}.npy", actuals)
        np.save(temp_dir / f"tracking_errors_{chunk_idx:06d}.npy", errors)
        np.save(temp_dir / f"tracking_controls_{chunk_idx:06d}.npy", controls)

        # Save target positions if present
        if self._target_site_positions:
            target_pos = np.stack(self._target_site_positions, axis=0)
            np.save(temp_dir / f"target_site_positions_{chunk_idx:06d}.npy", target_pos)
            self._target_site_positions.clear()

        # Clear buffers
        self._tracking_targets.clear()
        self._tracking_actuals.clear()
        self._tracking_errors.clear()
        self._tracking_controls.clear()
        self._tracking_chunk_idx += 1

        logger.debug(
            f"Flushed tracking buffer chunk {chunk_idx} ({targets.shape[0]} frames)"
        )

    def _save_pending_tracking_buffer(self) -> None:
        """Save unflushed tracking data to pending_tracking.npz for recovery."""
        if not self._tracking_targets:
            return

        temp_dir = self._state_recorder.temp_dir
        pending_data = {
            "tracking_targets": np.stack(self._tracking_targets, axis=0),
            "tracking_actuals": np.stack(self._tracking_actuals, axis=0),
            "tracking_errors": np.stack(self._tracking_errors, axis=0),
            "tracking_controls": np.stack(self._tracking_controls, axis=0),
        }
        if self._target_site_positions:
            pending_data["target_site_positions"] = np.stack(
                self._target_site_positions, axis=0
            )

        pending_path = temp_dir / "pending_tracking.npz"
        np.savez(pending_path, **pending_data)  # type: ignore[arg-type]
        logger.debug(
            f"Saved {len(self._tracking_targets)} pending tracking frames to {pending_path}"
        )

    def finalize_partial(
        self, wall_clock_duration_s: Optional[float] = None
    ) -> Optional[RecordingResult]:
        """Save partial recording on interruption to original output location.

        On interruption (signal or exception), saves a complete NPZ file
        to the original output path with a '_partial' suffix. This ensures
        data is immediately usable without needing manual recovery.

        Also saves checkpoint and temp files for potential future recovery
        or debugging.

        Args:
            wall_clock_duration_s: Optional wall-clock duration for realtime factor.

        Returns:
            RecordingResult if any frames were recorded, None otherwise.
        """
        if self._finalized:
            return self._result

        self._end_time = self._data.time
        num_frames = self._state_recorder.num_frames

        if num_frames == 0:
            logger.warning("No frames recorded - nothing to save")
            return None

        # Save checkpoint FIRST with current state (before pending buffer)
        # This ensures total_frames doesn't include pending frames (they're separate)
        self._state_recorder._save_checkpoint()

        # Now save pending state buffer
        self._state_recorder._save_pending_buffer()

        # Save pending tracking buffer
        if self._record_tracking:
            self._save_pending_tracking_buffer()

        # Mark as partial in metadata
        temp_dir = self._state_recorder.temp_dir
        checkpoint_path = temp_dir / "checkpoint.json"
        if checkpoint_path.exists():
            with open(checkpoint_path) as f:
                checkpoint = json.load(f)
            checkpoint["partial"] = True
            checkpoint["interrupted"] = self._interrupted
            checkpoint["signal_received"] = self._signal_received
            checkpoint["end_time"] = self._end_time
            checkpoint["start_time"] = self._start_time
            checkpoint["has_tracking_data"] = self._record_tracking
            with open(checkpoint_path, "w") as f:
                json.dump(checkpoint, f)

        # Compute output path with _partial suffix
        original_path = self._config.output_path
        partial_path = (
            original_path.parent / f"{original_path.stem}_partial{original_path.suffix}"
        )

        # Recover and save to the partial path in the original location
        try:
            recovered_path = recover_partial_recording(
                checkpoint_path=checkpoint_path,
                output_path=partial_path,
                include_tracking=self._record_tracking,
                cleanup=False,  # Keep temp files for debugging
            )
            logger.info(
                f"Partial recording saved ({num_frames} frames) to {recovered_path}"
            )
            logger.info(f"Temp files preserved at: {temp_dir}")
        except Exception as e:
            logger.error(f"Failed to save partial recording to {partial_path}: {e}")
            logger.info(f"Temp files available at: {temp_dir}")
            # Fall back to just logging the temp dir location
            partial_path = checkpoint_path  # Use checkpoint path as reference

        self._finalized = True
        start_time = self._start_time if self._start_time else 0.0
        end_time = self._end_time if self._end_time else 0.0
        sim_duration = end_time - start_time

        # Calculate realtime factor if wall-clock duration provided
        realtime_factor = None
        if wall_clock_duration_s is not None and wall_clock_duration_s > 0:
            realtime_factor = sim_duration / wall_clock_duration_s

        self._result = RecordingResult(
            output_path=partial_path,
            num_frames=num_frames,
            sim_duration_s=sim_duration,
            sim_start_time_s=start_time,
            sim_end_time_s=end_time,
            record_interval=self._record_interval,
            recording_timestep_s=self._recording_timestep,
            wall_clock_duration_s=wall_clock_duration_s,
            realtime_factor=realtime_factor,
        )
        return self._result

    def finalize(
        self, wall_clock_duration_s: Optional[float] = None
    ) -> RecordingResult:
        """Finalize recording and save to disk.

        Merges all buffered data into final NPZ file, including tracking
        data arrays (both flushed chunks and pending buffer).

        Args:
            wall_clock_duration_s: Wall-clock time taken for the recording.
                Used to compute realtime factor. If None, realtime factor
                will not be calculated.

        Returns:
            RecordingResult with path and summary metrics.

        Raises:
            RuntimeError: If no frames were recorded.
        """
        if self._finalized:
            if self._result is not None:
                return self._result
            raise RuntimeError("Already finalized but no result available")

        self._end_time = self._data.time
        start_time = self._start_time if self._start_time else 0.0
        end_time = self._end_time if self._end_time else 0.0
        duration = end_time - start_time

        # Calculate realtime factor
        realtime_factor: Optional[float] = None
        if wall_clock_duration_s is not None and wall_clock_duration_s > 0:
            realtime_factor = duration / wall_clock_duration_s

        # Add simulation timing to metadata
        self._state_recorder.metadata["simulation"] = {
            "start_time_s": start_time,
            "end_time_s": end_time,
            "duration_s": duration,
            "num_frames": self._state_recorder.num_frames,
            "record_interval": self._record_interval,
            "recording_timestep_s": self._recording_timestep,
            "wall_clock_duration_s": wall_clock_duration_s,
            "realtime_factor": realtime_factor,
        }

        # Merge tracking data from flushed chunks and pending buffer
        tracking_arrays: Optional[tuple[NDArray, NDArray, NDArray, NDArray]] = None
        target_site_positions: Optional[NDArray] = None

        if self._record_tracking:
            tracking_arrays, target_site_positions = self._merge_tracking_data()
            if tracking_arrays is not None:
                self._state_recorder.metadata["has_tracking_data"] = True

        # Finalize state recorder
        self._state_recorder.finalize()

        # Save tracking data separately (append to NPZ)
        if tracking_arrays is not None:
            targets, actuals, errors, controls = tracking_arrays
            self._save_tracking_data(
                targets, actuals, errors, controls, target_site_positions
            )

        self._finalized = True
        self._result = RecordingResult(
            output_path=self._config.output_path,
            num_frames=self._state_recorder.num_frames,
            sim_duration_s=duration,
            sim_start_time_s=start_time,
            sim_end_time_s=end_time,
            record_interval=self._record_interval,
            recording_timestep_s=self._recording_timestep,
            wall_clock_duration_s=wall_clock_duration_s,
            realtime_factor=realtime_factor,
        )

        logger.info(self._result.summary())
        return self._result

    def _merge_tracking_data(
        self,
    ) -> tuple[Optional[tuple[NDArray, NDArray, NDArray, NDArray]], Optional[NDArray]]:
        """Merge flushed tracking chunks with pending buffer.

        Returns:
            Tuple of (tracking_arrays, target_site_positions) where tracking_arrays
            is (targets, actuals, errors, controls), or (None, None) if no data.
        """
        temp_dir = self._state_recorder.temp_dir

        # Load flushed chunks
        targets_chunks = [
            np.load(p) for p in sorted(temp_dir.glob("tracking_targets_*.npy"))
        ]
        actuals_chunks = [
            np.load(p) for p in sorted(temp_dir.glob("tracking_actuals_*.npy"))
        ]
        errors_chunks = [
            np.load(p) for p in sorted(temp_dir.glob("tracking_errors_*.npy"))
        ]
        controls_chunks = [
            np.load(p) for p in sorted(temp_dir.glob("tracking_controls_*.npy"))
        ]
        target_pos_chunks = [
            np.load(p) for p in sorted(temp_dir.glob("target_site_positions_*.npy"))
        ]

        # Add pending buffer data
        if self._tracking_targets:
            targets_chunks.append(np.stack(self._tracking_targets, axis=0))
            actuals_chunks.append(np.stack(self._tracking_actuals, axis=0))
            errors_chunks.append(np.stack(self._tracking_errors, axis=0))
            controls_chunks.append(np.stack(self._tracking_controls, axis=0))
            if self._target_site_positions:
                target_pos_chunks.append(np.stack(self._target_site_positions, axis=0))

        if not targets_chunks:
            return None, None

        # Concatenate all chunks
        targets = np.concatenate(targets_chunks, axis=0)
        actuals = np.concatenate(actuals_chunks, axis=0)
        errors = np.concatenate(errors_chunks, axis=0)
        controls = np.concatenate(controls_chunks, axis=0)
        target_site_positions = (
            np.concatenate(target_pos_chunks, axis=0) if target_pos_chunks else None
        )

        return (targets, actuals, errors, controls), target_site_positions

    def _save_tracking_data(
        self,
        targets: NDArray[np.floating],
        actuals: NDArray[np.floating],
        errors: NDArray[np.floating],
        controls: NDArray[np.floating],
        target_site_positions: Optional[NDArray[np.floating]] = None,
    ) -> None:
        """Save tracking data arrays to the NPZ file.

        Appends tracking-specific arrays to the existing NPZ file.

        Args:
            targets: Target actuator lengths (n_frames, num_actuators).
            actuals: Actual actuator lengths (n_frames, num_actuators).
            errors: Tracking errors (n_frames, num_actuators).
            controls: Applied controls (n_frames, num_actuators).
            target_site_positions: Optional target site positions (n_frames, 3).
        """
        # Load existing NPZ and add tracking arrays
        path = self._config.output_path
        existing = dict(np.load(path, allow_pickle=True))

        # Add tracking arrays
        existing["tracking_targets"] = targets
        existing["tracking_actuals"] = actuals
        existing["tracking_errors"] = errors
        existing["tracking_controls"] = controls

        # Add target site positions if available
        if target_site_positions is not None:
            existing["target_site_positions"] = target_site_positions
            logger.debug(f"Added target_site_positions: {target_site_positions.shape}")

        # Re-save with tracking data
        np.savez_compressed(path, **existing)
        logger.debug(f"Added tracking data to {path}")


def run_recorded_simulation(
    model: MjModel,
    data: MjData,
    reference: ActuatorLengthReference,
    output_path: Path,
    tracker_config: Optional[TrackerConfig] = None,
    tracking_site: Optional[str] = None,
    actuator_ids: Optional[Sequence[int]] = None,
    components: Optional[list[str]] = None,
    max_duration: Optional[float] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> RecordingResult:
    """Run a complete recorded simulation.

    Convenience function that sets up recorder, runs simulation, and returns
    results.

    Args:
        model: MuJoCo model.
        data: MuJoCo data (will be modified).
        reference: Actuator length reference trajectory.
        output_path: Path to save recording.
        tracker_config: Optional PID/tracker configuration.
        tracking_site: Site name to record position.
        actuator_ids: Actuator IDs to control.
        components: State components to record (default: EVALUATION_COMPONENTS).
        max_duration: Maximum simulation duration (default: reference duration).
        metadata: Additional metadata to store.

    Returns:
        RecordingResult with path and metrics.
    """
    config = RecordingConfig(
        output_path=Path(output_path),
        components=components or list(EVALUATION_COMPONENTS),
        metadata=metadata or {},
    )

    duration = max_duration or reference.duration
    timestep = model.opt.timestep
    num_steps = int(duration / timestep)

    with SimulationRecorder.from_reference(
        model,
        data,
        reference,
        config,
        tracker_config=tracker_config,
        tracking_site=tracking_site,
        actuator_ids=actuator_ids,
    ) as recorder:
        for _ in range(num_steps):
            mujoco.mj_step(model, data)
            recorder.record_step()

    return recorder.result  # type: ignore[return-value]


# =============================================================================
# Recovery Functions
# =============================================================================


def find_recoverable_recordings(
    search_dir: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Find recordings in temp directories that can be recovered.

    Scans /tmp (or specified directory) for state_recorder_* directories
    containing checkpoint.json files.

    Args:
        search_dir: Directory to search (default: /tmp).

    Returns:
        List of checkpoint info dicts with 'temp_dir', 'checkpoint_path',
        and checkpoint contents.
    """
    search_dir = search_dir or Path("/tmp")
    recoverable = []

    for temp_dir in search_dir.glob("state_recorder_*"):
        if not temp_dir.is_dir():
            continue

        checkpoint_path = temp_dir / "checkpoint.json"
        if not checkpoint_path.exists():
            continue

        try:
            with open(checkpoint_path) as f:
                checkpoint = json.load(f)
            recoverable.append(
                {
                    "temp_dir": temp_dir,
                    "checkpoint_path": checkpoint_path,
                    **checkpoint,
                }
            )
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Could not read checkpoint {checkpoint_path}: {e}")

    return recoverable


def recover_partial_recording(
    checkpoint_path: Path,
    output_path: Optional[Path] = None,
    include_tracking: bool = True,
    cleanup: bool = False,
) -> Path:
    """Recover a partial recording from checkpoint.

    Reconstructs NPZ file from temp chunks and pending buffers.

    Args:
        checkpoint_path: Path to checkpoint.json file.
        output_path: Override output path (default: from checkpoint).
        include_tracking: Include tracking data in recovery.
        cleanup: Delete temp directory after recovery.

    Returns:
        Path to recovered NPZ file.

    Raises:
        FileNotFoundError: If checkpoint not found.
        ValueError: If checkpoint format incompatible.
    """
    checkpoint_path = Path(checkpoint_path)
    temp_dir = checkpoint_path.parent

    # First recover state data
    recovered_path = StateRecorder.recover_from_checkpoint(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
    )

    # Add tracking data if available
    if include_tracking:
        with open(checkpoint_path) as f:
            checkpoint = json.load(f)

        if checkpoint.get("has_tracking_data", False):
            _recover_tracking_data(temp_dir, recovered_path)

    # Cleanup temp directory if requested
    if cleanup:
        import shutil

        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.info(f"Cleaned up temp directory: {temp_dir}")

    return recovered_path


def _recover_tracking_data(temp_dir: Path, npz_path: Path) -> None:
    """Recover tracking data from temp files and append to NPZ.

    Args:
        temp_dir: Temp directory containing tracking chunks.
        npz_path: Path to NPZ file to append tracking data to.
    """
    # Load tracking chunks
    targets_chunks = [
        np.load(p) for p in sorted(temp_dir.glob("tracking_targets_*.npy"))
    ]
    actuals_chunks = [
        np.load(p) for p in sorted(temp_dir.glob("tracking_actuals_*.npy"))
    ]
    errors_chunks = [np.load(p) for p in sorted(temp_dir.glob("tracking_errors_*.npy"))]
    controls_chunks = [
        np.load(p) for p in sorted(temp_dir.glob("tracking_controls_*.npy"))
    ]
    target_pos_chunks = [
        np.load(p) for p in sorted(temp_dir.glob("target_site_positions_*.npy"))
    ]

    # Load pending tracking buffer if exists
    pending_path = temp_dir / "pending_tracking.npz"
    if pending_path.exists():
        pending = np.load(pending_path)
        if "tracking_targets" in pending:
            targets_chunks.append(pending["tracking_targets"])
        if "tracking_actuals" in pending:
            actuals_chunks.append(pending["tracking_actuals"])
        if "tracking_errors" in pending:
            errors_chunks.append(pending["tracking_errors"])
        if "tracking_controls" in pending:
            controls_chunks.append(pending["tracking_controls"])
        if "target_site_positions" in pending:
            target_pos_chunks.append(pending["target_site_positions"])

    if not targets_chunks:
        return

    # Concatenate all chunks
    targets = np.concatenate(targets_chunks, axis=0)
    actuals = np.concatenate(actuals_chunks, axis=0)
    errors = np.concatenate(errors_chunks, axis=0)
    controls = np.concatenate(controls_chunks, axis=0)

    # Load existing NPZ and add tracking data
    existing = dict(np.load(npz_path, allow_pickle=True))
    existing["tracking_targets"] = targets
    existing["tracking_actuals"] = actuals
    existing["tracking_errors"] = errors
    existing["tracking_controls"] = controls

    if target_pos_chunks:
        target_site_positions = np.concatenate(target_pos_chunks, axis=0)
        existing["target_site_positions"] = target_site_positions

    np.savez_compressed(npz_path, **existing)
    logger.info(f"Recovered tracking data ({targets.shape[0]} frames) to {npz_path}")


def merge_recordings(
    recording_paths: Sequence[Path],
    output_path: Path,
    validate: bool = True,
) -> Path:
    """Merge multiple recording NPZ files into one.

    Concatenates recordings sequentially. Useful for combining partial
    recordings or stitching together sessions.

    Args:
        recording_paths: Paths to recording NPZ files in order.
        output_path: Path for merged output NPZ.
        validate: Validate consistency between recordings (default: True).

    Returns:
        Path to merged NPZ file.

    Raises:
        ValueError: If recordings have incompatible formats (when validate=True).
        FileNotFoundError: If any recording file not found.
    """
    if not recording_paths:
        raise ValueError("At least one recording path required")

    recording_paths = [Path(p) for p in recording_paths]
    for p in recording_paths:
        if not p.exists():
            raise FileNotFoundError(f"Recording not found: {p}")

    # Load first recording as base
    merged: dict[str, Any] = dict(np.load(recording_paths[0], allow_pickle=True))
    base_metadata = json.loads(str(merged.get("metadata", "{}")))

    # Get array keys (excluding metadata and format_version)
    exclude_keys = {"format_version", "metadata"}
    offset_keys = {k for k in merged if k.endswith("_offsets")}
    array_keys = set(merged.keys()) - exclude_keys - offset_keys

    # Track total frames for offset recalculation
    total_frames = 0
    for key in array_keys:
        arr = merged[key]
        if arr.ndim >= 1 and key not in (
            "contacts",
            "full_contacts",
            "efc_force",
            "efc_pos",
        ):
            total_frames = max(total_frames, arr.shape[0])

    # Merge subsequent recordings
    for rec_path in recording_paths[1:]:
        rec_data = dict(np.load(rec_path, allow_pickle=True))

        if validate:
            # Validate compatible formats
            if merged.get("format_version") != rec_data.get("format_version"):
                raise ValueError(
                    f"Format version mismatch: {merged.get('format_version')} vs "
                    f"{rec_data.get('format_version')}"
                )

        # Concatenate arrays
        for key in array_keys:
            if key not in rec_data:
                continue
            if key in merged:
                merged[key] = np.concatenate([merged[key], rec_data[key]], axis=0)
            else:
                merged[key] = rec_data[key]

        # Update frame count
        rec_frames = 0
        for key in array_keys:
            if key in rec_data:
                arr = rec_data[key]
                if arr.ndim >= 1 and key not in (
                    "contacts",
                    "full_contacts",
                    "efc_force",
                    "efc_pos",
                ):
                    rec_frames = max(rec_frames, arr.shape[0])
        total_frames += rec_frames

    # Recalculate offset arrays if present
    for offset_key in offset_keys:
        data_key = offset_key.replace("_offsets", "")
        if offset_key == "contact_offsets":
            data_key = "contacts"

        if data_key in merged and offset_key in merged:
            # Need per-frame counts to rebuild offsets
            # For now, just concatenate offsets with adjustment
            logger.warning(f"Offset array {offset_key} may need manual recalculation")

    # Update merged metadata
    base_metadata["merged"] = True
    base_metadata["merged_from"] = [str(p) for p in recording_paths]
    base_metadata["total_frames"] = total_frames
    merged["metadata"] = np.array(json.dumps(base_metadata))

    # Save merged recording
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **merged)
    logger.info(f"Merged {len(recording_paths)} recordings -> {output_path}")

    return output_path
