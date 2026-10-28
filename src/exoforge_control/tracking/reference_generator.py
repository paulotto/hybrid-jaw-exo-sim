# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Actuator Length Reference Generator.

Generates target actuator lengths from Cartesian trajectories via IK.
This is the offline "geometry pass" that computes perfect lengths without
running dynamics.

The workflow:
    1. Load Cartesian trajectory (H5 file)
    2. Solve IK for each point → joint configurations (qpos)
    3. For each qpos: call mj_forward → extract actuator_length
    4. Save time-indexed reference lengths

Supports selective actuator tracking - you can specify which actuators to
include (e.g., muscles only, excluding tendon actuators).

Example:
    >>> # Track all actuators
    >>> generator = ActuatorLengthReferenceGenerator.for_all_actuators(model, data)
    >>>
    >>> # Track only specific actuators by name
    >>> generator = ActuatorLengthReferenceGenerator.from_actuator_names(
    ...     model, data, ["muscle_masseter_l", "muscle_masseter_r"]
    ... )
    >>>
    >>> # Track actuators matching a prefix
    >>> generator = ActuatorLengthReferenceGenerator.from_actuator_prefix(
    ...     model, data, "muscle_"
    ... )
    >>>
    >>> reference = generator.from_trajectory(
    ...     trajectory_path="jaw_motion.h5",
    ...     tracking_site="incisal_point",
    ... )
    >>> reference.save("actuator_references.h5")

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import h5py
import mujoco
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mujoco import MjData, MjModel

logger = logging.getLogger(__name__)


class IKFailureStrategy:
    """Strategy for handling IK failures."""

    SKIP = "skip"  # Skip failed frames (reduce output length)
    INTERPOLATE = "interpolate"  # Interpolate from neighboring successful frames
    USE_BEST = "use_best"  # Use best IK result even if not converged


@dataclass
class ReferenceGeneratorConfig:
    """Configuration for reference generation.

    Attributes:
        ik_max_iterations: Maximum IK solver iterations.
        ik_tolerance: Position error tolerance for IK convergence (meters).
        ik_damping: Damping factor for DLS algorithm.
        ik_failure_strategy: How to handle IK failures (skip, interpolate, use_best).
        unit_conversion: Scale factor for trajectory translations (e.g., 0.001 for mm→m).
        trajectory_group: Group name within H5 file. Defaults to
            'T_model_origin_mand_landmark_t_smooth'.
        coordinate_transform: Optional axis remapping (i, j, k) indices.
        start_time: Start time in seconds (None = beginning).
        end_time: End time in seconds (None = end).
    """

    ik_max_iterations: int = 500
    ik_tolerance: float = 1e-4
    ik_damping: float = 1e-4
    ik_failure_strategy: str = IKFailureStrategy.INTERPOLATE
    unit_conversion: float = 1.0
    trajectory_group: Optional[str] = "T_model_origin_mand_landmark_t_smooth"
    coordinate_transform: Optional[tuple[int, int, int]] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None


@dataclass
class ActuatorLengthReference:
    """Container for generated actuator length references.

    Attributes:
        times: Time stamps for each frame (N,).
        lengths: Actuator lengths at each time (N, num_actuators).
        actuator_names: Names of actuators in order.
        actuator_ids: Actuator IDs in the source model (for validation).
        joint_positions: IK solutions (N, nq) - optional, for debugging.
        ik_errors: Position errors from IK (N,) - optional.
        target_positions: Cartesian target positions (N, 3) - for tracking error eval.
        sample_rate: Original trajectory sample rate in Hz.
        metadata: Additional metadata dict.
        tracker_config: Recommended TrackerConfig for this reference.
        tracking_site: Site name used for trajectory tracking.
    """

    times: NDArray[np.floating]
    lengths: NDArray[np.floating]
    actuator_names: list[str]
    actuator_ids: Optional[list[int]] = None
    joint_positions: Optional[NDArray[np.floating]] = None
    ik_errors: Optional[NDArray[np.floating]] = None
    target_positions: Optional[NDArray[np.floating]] = None
    sample_rate: float = 100.0
    metadata: dict = field(default_factory=dict)
    tracker_config: Optional[dict[str, Any]] = None  # Serialized TrackerConfig
    tracking_site: Optional[str] = None

    @property
    def num_frames(self) -> int:
        """Number of trajectory frames."""
        return len(self.times)

    @property
    def num_actuators(self) -> int:
        """Number of actuators."""
        return self.lengths.shape[1]

    @property
    def duration(self) -> float:
        """Total duration in seconds."""
        return float(self.times[-1] - self.times[0]) if len(self.times) > 0 else 0.0

    @property
    def _has_usable_names(self) -> bool:
        # Unnamed actuators come back from mj_id2name as None
        return bool(self.actuator_names) and all(self.actuator_names)

    @property
    def has_actuator_selection(self) -> bool:
        """Whether the reference records which actuators it was generated for."""
        return self._has_usable_names or self.actuator_ids is not None

    def get_tracker_config(self) -> Optional[Any]:
        """Get TrackerConfig from stored configuration.

        Returns:
            TrackerConfig instance if tracker_config is stored, None otherwise.

        Note:
            Import is deferred to avoid circular imports.
        """
        if self.tracker_config is None:
            return None
        from exoforge_control.tracking.tracker import TrackerConfig

        return TrackerConfig.from_dict(self.tracker_config)

    def set_tracker_config(self, config: Any, tracking_site: Optional[str] = None) -> None:
        """Set tracker configuration for this reference.

        Args:
            config: TrackerConfig instance to store.
            tracking_site: Optional tracking site name.
        """
        self.tracker_config = config.to_dict()
        if tracking_site is not None:
            self.tracking_site = tracking_site

    def resolve_actuator_ids(self, model: MjModel) -> list[int]:
        """Map this reference's actuator columns onto actuator IDs of ``model``.

        Actuators are matched by ``actuator_names`` (accepting names with or
        without the ``_`` attach prefix), so a reference stays valid for any
        model with the same actuator names, regardless of actuator order. The
        stored ``actuator_ids`` are only used when the reference has no names.
        If neither is stored, all actuators of the model are used.

        Args:
            model: MuJoCo model the reference will be tracked on.

        Returns:
            Actuator IDs, one per column of ``lengths``.

        Raises:
            ValueError: If stored names are missing from the model, or the
                number of resolved actuators does not match ``num_actuators``.
        """
        from exoforge_control.model_names import resolve_actuator_ids

        if self._has_usable_names:
            try:
                ids = resolve_actuator_ids(model, self.actuator_names)
            except ValueError as e:
                raise ValueError(
                    f"Reference actuators do not match the model: {e}. "
                    "Regenerate the reference for this model."
                ) from None
            if self.actuator_ids is not None and list(self.actuator_ids) != ids:
                logger.info(
                    "Reference actuator IDs %s differ from IDs resolved by name "
                    "%s; using names.",
                    list(self.actuator_ids),
                    ids,
                )
        elif self.actuator_ids is not None:
            ids = [int(i) for i in self.actuator_ids]
        else:
            ids = list(range(model.nu))

        if len(ids) != self.num_actuators:
            raise ValueError(
                f"Reference has {self.num_actuators} actuator columns but "
                f"{len(ids)} actuators were resolved in the model."
            )
        return ids

    def save(self, filepath: Path | str) -> None:
        """Save reference to H5 file.

        Args:
            filepath: Output file path.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with h5py.File(filepath, "w") as f:
            f.create_dataset("times", data=self.times)
            f.create_dataset("lengths", data=self.lengths)
            # Names are the primary actuator key on load; IDs are a fallback
            f.create_dataset(
                "actuator_names",
                data=[(n or "").encode("utf-8") for n in self.actuator_names],
            )
            f.attrs["sample_rate"] = self.sample_rate
            f.attrs["num_actuators"] = self.num_actuators

            # Store actuator IDs if available
            if self.actuator_ids is not None:
                f.create_dataset("actuator_ids", data=self.actuator_ids)

            if self.joint_positions is not None:
                f.create_dataset("joint_positions", data=self.joint_positions)
            if self.ik_errors is not None:
                f.create_dataset("ik_errors", data=self.ik_errors)
            if self.target_positions is not None:
                f.create_dataset("target_positions", data=self.target_positions)

            # Store tracker configuration as JSON (preserves nested structure)
            if self.tracker_config is not None:
                f.attrs["tracker_config_json"] = json.dumps(self.tracker_config)

            # Store tracking site
            if self.tracking_site is not None:
                f.attrs["tracking_site"] = self.tracking_site

            # Store metadata
            for key, value in self.metadata.items():
                if isinstance(value, str):
                    f.attrs[key] = value
                elif isinstance(value, (int, float, bool)):
                    f.attrs[key] = value

        logger.info(f"Saved reference to {filepath}")

    @classmethod
    def load(cls, filepath: Path | str) -> ActuatorLengthReference:
        """Load reference from H5 file.

        Args:
            filepath: Input file path.

        Returns:
            Loaded ActuatorLengthReference.
        """
        filepath = Path(filepath)

        with h5py.File(filepath, "r") as f:
            times = np.asarray(f["times"])
            lengths = np.asarray(f["lengths"])
            # Names are the primary actuator key (see resolve_actuator_ids)
            actuator_names = (
                [
                    n.decode("utf-8") if isinstance(n, bytes) else str(n)
                    for n in np.asarray(f["actuator_names"])
                ]
                if "actuator_names" in f
                else []
            )
            sample_rate = float(f.attrs.get("sample_rate", 100.0))

            # Load actuator IDs if available (backward compat: may be missing)
            actuator_ids = (
                [int(i) for i in np.asarray(f["actuator_ids"])]
                if "actuator_ids" in f
                else None
            )

            joint_positions = (
                np.asarray(f["joint_positions"]) if "joint_positions" in f else None
            )
            ik_errors = np.asarray(f["ik_errors"]) if "ik_errors" in f else None
            target_positions = (
                np.asarray(f["target_positions"]) if "target_positions" in f else None
            )

            # Load tracker config (as JSON, backward compat: may be missing)
            tracker_config = None
            if "tracker_config_json" in f.attrs:
                tracker_config = json.loads(str(f.attrs["tracker_config_json"]))

            # Load tracking site (backward compat: may be missing)
            tracking_site_attr = f.attrs.get("tracking_site", None)
            tracking_site = str(tracking_site_attr) if tracking_site_attr is not None else None

            # Reserved keys that are not user metadata
            reserved_keys = {
                "sample_rate",
                "num_actuators",
                "tracker_config_json",
                "tracking_site",
            }
            metadata = {
                k: v for k, v in f.attrs.items() if k not in reserved_keys
            }

        logger.info(
            f"Loaded reference from {filepath}: {len(times)} frames, "
            f"{len(actuator_names)} actuators"
        )

        return cls(
            times=times,
            lengths=lengths,
            actuator_names=actuator_names,
            actuator_ids=actuator_ids,
            joint_positions=joint_positions,
            ik_errors=ik_errors,
            target_positions=target_positions,
            sample_rate=sample_rate,
            metadata=metadata,
            tracker_config=tracker_config,
            tracking_site=tracking_site,
        )


def _resolve_actuator_ids(
    model: MjModel,
    actuator_ids: Optional[Sequence[int]] = None,
) -> NDArray[np.intp]:
    """Resolve and validate actuator IDs.

    Args:
        model: MuJoCo model.
        actuator_ids: Optional sequence of actuator IDs. If None, use all.

    Returns:
        Validated array of actuator IDs.

    Raises:
        ValueError: If any ID is invalid or list is empty.
    """
    if actuator_ids is None:
        return np.arange(model.nu, dtype=np.intp)

    ids = np.asarray(actuator_ids, dtype=np.intp)

    if len(ids) == 0:
        raise ValueError("At least one actuator required")

    # Validate IDs
    invalid = ids[(ids < 0) | (ids >= model.nu)]
    if len(invalid) > 0:
        raise ValueError(
            f"Invalid actuator IDs: {invalid.tolist()}. "
            f"Model has {model.nu} actuators (IDs 0-{model.nu - 1})."
        )

    return ids


def _get_actuator_names(model: MjModel, actuator_ids: NDArray[np.intp]) -> list[str]:
    """Get actuator names for given IDs."""
    return [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(aid))
        for aid in actuator_ids
    ]


class ActuatorLengthReferenceGenerator:
    """Generates actuator length references from Cartesian trajectories.

    Uses IK to convert Cartesian targets to joint configurations, then
    extracts actuator lengths via mj_forward (which computes tendon
    paths including wrapping).

    Supports selective actuator tracking - specify which actuators to include.

    Example:
        >>> model = mujoco.MjModel.from_xml_path("jaw_model.xml")
        >>> data = mujoco.MjData(model)
        >>>
        >>> # All actuators
        >>> generator = ActuatorLengthReferenceGenerator.for_all_actuators(model, data)
        >>>
        >>> # Only specific actuators by name
        >>> generator = ActuatorLengthReferenceGenerator.from_actuator_names(
        ...     model, data, ["muscle_masseter_l", "muscle_temporalis_l"]
        ... )
        >>>
        >>> # Actuators matching prefix
        >>> generator = ActuatorLengthReferenceGenerator.from_actuator_prefix(
        ...     model, data, "muscle_"
        ... )
        >>>
        >>> reference = generator.from_trajectory(
        ...     trajectory_path="jaw_motion.h5",
        ...     tracking_site="incisal_point",
        ... )
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        actuator_ids: Optional[Sequence[int]] = None,
        config: Optional[ReferenceGeneratorConfig] = None,
    ):
        """Initialize generator.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (will be modified during generation).
            actuator_ids: Actuator IDs to track. If None, tracks all actuators.
            config: Generation configuration.

        Raises:
            ValueError: If actuator_ids contains invalid IDs or is empty.
        """
        self._model = model
        self._data = data
        self._config = config or ReferenceGeneratorConfig()

        # Resolve and validate actuator IDs
        self._actuator_ids = _resolve_actuator_ids(model, actuator_ids)
        self._actuator_names = _get_actuator_names(model, self._actuator_ids)

        # Pre-allocate extraction buffer
        self._length_buffer = np.zeros(len(self._actuator_ids), dtype=np.float64)

        logger.debug(
            f"Generator initialized for {len(self._actuator_ids)} actuators: "
            f"{self._actuator_names}"
        )

    # =========================================================================
    # Factory methods
    # =========================================================================

    @classmethod
    def for_all_actuators(
        cls,
        model: MjModel,
        data: MjData,
        config: Optional[ReferenceGeneratorConfig] = None,
    ) -> ActuatorLengthReferenceGenerator:
        """Create generator for all actuators in the model.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            config: Generation configuration.

        Returns:
            Generator tracking all actuators.
        """
        return cls(model, data, actuator_ids=None, config=config)

    @classmethod
    def from_actuator_names(
        cls,
        model: MjModel,
        data: MjData,
        names: Sequence[str],
        config: Optional[ReferenceGeneratorConfig] = None,
    ) -> ActuatorLengthReferenceGenerator:
        """Create generator for actuators specified by name.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            names: List of actuator names (with or without ``_`` prefix).
            config: Generation configuration.

        Returns:
            Generator tracking specified actuators.

        Raises:
            ValueError: If any name is not found.
        """
        from exoforge_control.model_names import resolve_actuator_ids

        actuator_ids = resolve_actuator_ids(model, names)
        return cls(model, data, actuator_ids=actuator_ids, config=config)

    @classmethod
    def from_actuator_prefix(
        cls,
        model: MjModel,
        data: MjData,
        prefix: str,
        config: Optional[ReferenceGeneratorConfig] = None,
    ) -> ActuatorLengthReferenceGenerator:
        """Create generator for actuators matching a name prefix.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            prefix: Name prefix to match (e.g., "muscle_").
            config: Generation configuration.

        Returns:
            Generator tracking matched actuators.

        Raises:
            ValueError: If no actuators match the prefix.
        """
        actuator_ids = []
        for i in range(model.nu):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if name and name.startswith(prefix):
                actuator_ids.append(i)

        if not actuator_ids:
            raise ValueError(f"No actuators found matching prefix '{prefix}'")

        logger.info(f"Found {len(actuator_ids)} actuators matching prefix '{prefix}'")
        return cls(model, data, actuator_ids=actuator_ids, config=config)

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def actuator_ids(self) -> NDArray[np.intp]:
        """IDs of tracked actuators."""
        return self._actuator_ids

    @property
    def actuator_names(self) -> list[str]:
        """Names of tracked actuators."""
        return self._actuator_names

    @property
    def num_actuators(self) -> int:
        """Number of tracked actuators."""
        return len(self._actuator_ids)

    # =========================================================================
    # Length extraction
    # =========================================================================

    def extract_lengths_at_qpos(
        self, qpos: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """Extract actuator lengths for a given joint configuration.

        Sets qpos, calls mj_forward (computes tendon/actuator lengths), and returns
        actuator_length for tracked actuators. This is the core geometric computation.

        Note: mj_forward is required instead of mj_kinematics because actuator_length
        depends on tendon paths which are computed during the forward pass.

        Args:
            qpos: Joint configuration (nq,).

        Returns:
            Actuator lengths (num_actuators,) for tracked actuators only.
        """
        self._data.qpos[:] = qpos
        self._data.qvel[:] = 0  # Zero velocity for pure kinematics
        self._data.ctrl[:] = 0  # Zero control
        mujoco.mj_forward(self._model, self._data)
        np.copyto(self._length_buffer, self._data.actuator_length[self._actuator_ids])
        return self._length_buffer.copy()

    def extract_lengths_batch(
        self,
        qpos_batch: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """Extract actuator lengths for a batch of joint configurations.

        Vectorized extraction over N configurations.

        Args:
            qpos_batch: Joint configurations (N, nq).

        Returns:
            Actuator lengths (N, num_actuators) for tracked actuators only.
        """
        n_frames = len(qpos_batch)
        lengths = np.zeros((n_frames, self.num_actuators), dtype=np.float64)

        for i, qpos in enumerate(qpos_batch):
            lengths[i] = self.extract_lengths_at_qpos(qpos)

        return lengths

    # =========================================================================
    # Reference generation methods
    # =========================================================================

    def from_positions(
        self,
        positions: NDArray[np.floating],
        times: NDArray[np.floating],
        tracking_site: str,
        sample_rate: Optional[float] = None,
    ) -> ActuatorLengthReference:
        """Generate reference from Cartesian positions.

        Handles IK failures based on ik_failure_strategy:
        - SKIP: Remove frames where IK failed (output may be shorter)
        - INTERPOLATE: Interpolate lengths from neighboring successful frames
        - USE_BEST: Use best IK result even if not fully converged

        Args:
            positions: Cartesian target positions (N, 3) in meters.
            times: Time stamps for each position (N,).
            tracking_site: Site name to track (e.g., "incisal_point").
            sample_rate: Sample rate in Hz (inferred from times if None).

        Returns:
            ActuatorLengthReference with extracted lengths.
        """
        from scipy.interpolate import interp1d

        from exoforge_control.inverse import IKConfig, IKTarget, MuJoCoIKSolver

        n_frames = len(positions)
        logger.info(
            f"Generating reference for {n_frames} frames, site='{tracking_site}', "
            f"{self.num_actuators} actuators"
        )

        # Infer sample rate
        if sample_rate is None and len(times) > 1:
            sample_rate = float(1.0 / np.mean(np.diff(times)))
        elif sample_rate is None:
            sample_rate = 100.0

        # Configure IK solver
        ik_config = IKConfig(
            max_iterations=self._config.ik_max_iterations,
            tolerance=self._config.ik_tolerance,
            damping=self._config.ik_damping,
            line_search=True,
            track_best=True,
        )
        ik_solver = MuJoCoIKSolver(self._model, self._data, config=ik_config)

        # Solve IK for all positions (batch)
        target = IKTarget.from_site_name(
            self._model,
            tracking_site,
            position=positions,
        )
        ik_result = ik_solver.solve(target)

        # Get joint positions - handle both single and batch results
        joint_positions = ik_result.joint_positions
        if joint_positions.ndim == 1:
            joint_positions = joint_positions.reshape(1, -1)

        # Get convergence mask and position errors
        converged = np.atleast_1d(ik_result.converged)
        position_errors = np.atleast_1d(ik_result.position_errors)

        n_converged = np.sum(converged)
        n_failed = n_frames - n_converged
        if n_failed > 0:
            logger.warning(
                f"IK failed to converge for {n_failed}/{n_frames} frames "
                f"(strategy: {self._config.ik_failure_strategy})"
            )

        # Determine failure handling strategy
        strategy = self._config.ik_failure_strategy
        if strategy == IKFailureStrategy.SKIP:
            # SKIP strategy: remove failed frames
            valid_mask = converged
            if n_failed > 0:
                times = times[valid_mask]
                positions = positions[valid_mask]
                joint_positions = joint_positions[valid_mask]
                position_errors = position_errors[valid_mask]

            lengths = self.extract_lengths_batch(joint_positions)

        elif strategy == IKFailureStrategy.INTERPOLATE:
            # INTERPOLATE strategy: compute lengths for converged frames,
            # then interpolate to fill failed frames
            if n_converged == 0:
                raise ValueError(
                    "IK failed for all frames - cannot interpolate. "
                    "Try relaxing IK tolerance or using USE_BEST strategy."
                )

            # Extract lengths only for converged frames
            _converged_indices = np.where(converged)[0]  # noqa: F841
            converged_qpos = joint_positions[converged]
            converged_lengths = self.extract_lengths_batch(converged_qpos)
            converged_times = times[converged]

            # Interpolate to get lengths at all time points
            if n_failed > 0 and len(converged_times) > 1:
                logger.info(
                    f"Interpolating {n_failed} failed frames from "
                    f"{n_converged} converged frames"
                )
                interpolator = interp1d(
                    converged_times,
                    converged_lengths,
                    axis=0,
                    kind="linear",
                    bounds_error=False,
                    fill_value=(converged_lengths[0], converged_lengths[-1]),  # type: ignore[arg-type]
                )
                lengths = interpolator(times)

                # Also interpolate joint positions for debugging
                qpos_interpolator = interp1d(
                    converged_times,
                    converged_qpos,
                    axis=0,
                    kind="linear",
                    bounds_error=False,
                    fill_value=(converged_qpos[0], converged_qpos[-1]),  # type: ignore[arg-type]
                )
                joint_positions = qpos_interpolator(times)
            else:
                # All converged or only one point - no interpolation needed
                lengths = converged_lengths
                times = converged_times
                joint_positions = converged_qpos
                position_errors = position_errors[converged]

        else:
            # USE_BEST strategy: use all IK results regardless of convergence
            lengths = self.extract_lengths_batch(joint_positions)

        logger.info(
            f"Generated reference: {len(times)} frames, {self.num_actuators} actuators, "
            f"duration={times[-1] - times[0]:.2f}s"
        )

        return ActuatorLengthReference(
            times=times,
            lengths=lengths,
            actuator_names=self._actuator_names.copy(),
            actuator_ids=list(self._actuator_ids),
            joint_positions=joint_positions,
            ik_errors=position_errors,
            target_positions=positions,  # Store Cartesian targets for tracking error eval
            sample_rate=sample_rate if sample_rate is not None else 100.0,
            metadata={
                "tracking_site": tracking_site,
                "ik_tolerance": self._config.ik_tolerance,
                "ik_max_iterations": self._config.ik_max_iterations,
                "ik_failure_strategy": self._config.ik_failure_strategy,
                "n_ik_converged": int(n_converged),
                "n_ik_failed": int(n_failed),
            },
        )

    def from_trajectory(
        self,
        trajectory_path: Path | str,
        tracking_site: str,
        config: Optional[ReferenceGeneratorConfig] = None,
    ) -> ActuatorLengthReference:
        """Generate reference from H5 trajectory file.

        Loads trajectory, applies transformations, and generates reference.

        Args:
            trajectory_path: Path to H5 trajectory file.
            tracking_site: Site name to track.
            config: Override configuration (uses instance config if None).

        Returns:
            ActuatorLengthReference with extracted lengths.
        """
        from exoforge_evaluation.core.trajectory_loader import TrajectoryLoader

        cfg = config or self._config

        # Load trajectory
        loader = TrajectoryLoader(unit_conversion=cfg.unit_conversion)
        trajectory = loader.load(
            trajectory_path,
            group_name=cfg.trajectory_group,
        )

        positions = trajectory.translations
        sample_rate = trajectory.sample_rate

        # Apply coordinate transform if specified
        if cfg.coordinate_transform is not None:
            i, j, k = cfg.coordinate_transform
            positions = np.stack(
                [positions[:, i], positions[:, j], positions[:, k]], axis=-1
            )

        # Generate time array
        times = np.arange(len(positions)) / sample_rate

        # Apply time filtering
        if cfg.start_time is not None or cfg.end_time is not None:
            start_idx = 0
            end_idx = len(times)

            if cfg.start_time is not None:
                start_idx = int(cfg.start_time * sample_rate)
            if cfg.end_time is not None:
                end_idx = int(cfg.end_time * sample_rate)

            times = times[start_idx:end_idx]
            positions = positions[start_idx:end_idx]
            times = times - times[0]  # Reset to start at 0

        logger.info(
            f"Loaded trajectory: {len(positions)} frames @ {sample_rate} Hz "
            f"({times[-1]:.2f}s)"
        )

        return self.from_positions(
            positions=positions,
            times=times,
            tracking_site=tracking_site,
            sample_rate=sample_rate,
        )

    def from_joint_positions(
        self,
        joint_positions: NDArray[np.floating],
        times: NDArray[np.floating],
        sample_rate: Optional[float] = None,
    ) -> ActuatorLengthReference:
        """Generate reference directly from joint positions (skip IK).

        Useful when joint trajectory is already known.

        Args:
            joint_positions: Joint configurations (N, nq).
            times: Time stamps (N,).
            sample_rate: Sample rate in Hz.

        Returns:
            ActuatorLengthReference with extracted lengths.
        """
        if sample_rate is None and len(times) > 1:
            sample_rate = float(1.0 / np.mean(np.diff(times)))
        elif sample_rate is None:
            sample_rate = 100.0

        logger.info(
            f"Extracting lengths from {len(joint_positions)} joint configurations..."
        )
        lengths = self.extract_lengths_batch(joint_positions)

        return ActuatorLengthReference(
            times=times,
            lengths=lengths,
            actuator_names=self._actuator_names.copy(),
            actuator_ids=list(self._actuator_ids),
            joint_positions=joint_positions,
            sample_rate=sample_rate,
            metadata={"source": "joint_positions"},
        )
