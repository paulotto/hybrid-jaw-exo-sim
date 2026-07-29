#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Trajectory Visualizer
=====================

Visualizes reference and actual trajectories in the MuJoCo viewer as 3D paths.

Features:
    - Pre-computes line segments at configurable LOD for efficient rendering
    - Zero per-frame memory allocation using pre-allocated buffers
    - Sliding-window trail for actual path (last N frames)
    - Static reference path with configurable subsampling
    - Current position markers as spheres

Usage:
    visualizer = TrajectoryVisualizer.from_reader(reader, model, "incisal_point")

    # In render loop, after mjv_updateScene:
    visualizer.render_to_scene(scene, current_frame)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    import mujoco

    from exoforge_evaluation.core.state_reader import StateReader

logger = logging.getLogger(__name__)


@dataclass
class TrajectoryConfig:
    """Configuration for trajectory visualization.

    Attributes:
        enabled: Whether trajectory visualization is enabled.
        show_reference: Show the reference/target trajectory.
        show_actual: Show the actual/recorded trajectory.
        show_actual_complete: Show complete actual trajectory statically (all frames, like reference).
        trail_length: Number of frames to show in actual trail (sliding window, when show_actual_complete=False).
        reference_subsample: LOD subsampling for reference path (every Nth point).
        line_width: Width of trajectory lines in world units.
        reference_color: RGBA color for reference trajectory (0-1 range).
        actual_color: RGBA color for actual trajectory (0-1 range).
        marker_size: Radius of current position markers.
        show_markers: Whether to show current position spheres.
        actual_subsample: LOD subsampling for actual path when show_actual_complete=True.
    """

    enabled: bool = True
    show_reference: bool = True
    show_actual: bool = True
    show_actual_complete: bool = False
    trail_length: int = 100
    reference_subsample: int = 5
    actual_subsample: int = 5  # Subsampling for complete actual path
    line_width: float = 2.0  # Line width in pixels (MuJoCo mjGEOM_LINE uses pixels)
    reference_color: Tuple[float, float, float, float] = (0.0, 0.8, 1.0, 0.5)  # Cyan
    actual_color: Tuple[float, float, float, float] = (0.4, 1.0, 0.2, 0.9)  # Lime
    marker_size: float = 0.003
    show_markers: bool = True


class TrajectoryVisualizer:
    """Visualizes reference and actual trajectories in MuJoCo viewer.

    Pre-computes trajectory data on initialization for zero-allocation
    per-frame rendering. Uses MuJoCo's custom geometry system (mjvGeom)
    to draw lines and spheres.

    The visualizer supports two paths:
    - Reference path: The target/desired trajectory (static, subsampled)
    - Actual path: The recorded/tracked trajectory (sliding window trail)

    Attributes:
        config: TrajectoryConfig with visualization settings.
        reference_path: Pre-loaded reference positions (N, 3) or None.
        actual_path: Pre-loaded actual positions (N, 3) or None.
        site_name: Name of the tracking site.
    """

    def __init__(
        self,
        reference_path: Optional[np.ndarray],
        actual_path: Optional[np.ndarray],
        site_name: str,
        config: Optional[TrajectoryConfig] = None,
    ) -> None:
        """Initialize trajectory visualizer with pre-loaded paths.

        Args:
            reference_path: Reference/target positions as (N, 3) float64 array,
                or None if not available.
            actual_path: Actual/recorded positions as (N, 3) float64 array,
                or None if not available.
            site_name: Name of the tracking site (for logging/debugging).
            config: Visualization configuration. Uses defaults if None.
        """
        self.config = config or TrajectoryConfig()
        self.site_name = site_name

        # Store paths as contiguous float64 for MuJoCo compatibility
        self.reference_path: Optional[np.ndarray] = None
        self.actual_path: Optional[np.ndarray] = None

        if reference_path is not None and len(reference_path) > 0:
            self.reference_path = np.ascontiguousarray(reference_path, dtype=np.float64)
            logger.info(
                f"TrajectoryVisualizer: Loaded {len(self.reference_path)} reference points"
            )

        if actual_path is not None and len(actual_path) > 0:
            self.actual_path = np.ascontiguousarray(actual_path, dtype=np.float64)
            logger.info(
                f"TrajectoryVisualizer: Loaded {len(self.actual_path)} actual points"
            )

        # Pre-compute subsampled reference segments for LOD
        self._reference_segments: Optional[np.ndarray] = None
        if self.reference_path is not None and self.config.show_reference:
            self._precompute_reference_segments()

        # Pre-compute subsampled actual segments for complete mode
        self._actual_segments: Optional[np.ndarray] = None
        if self.actual_path is not None and self.config.show_actual_complete:
            self._precompute_actual_segments()

        # Pre-allocate color arrays for MuJoCo (float32 RGBA)
        self._reference_rgba = np.array(self.config.reference_color, dtype=np.float32)
        self._actual_rgba = np.array(self.config.actual_color, dtype=np.float32)

        # Pre-allocate identity rotation matrix for sphere markers
        self._identity_mat = np.eye(3, dtype=np.float64).flatten()

        # Track number of geoms added (for debugging)
        self._last_geom_count = 0

    def _precompute_reference_segments(self) -> None:
        """Pre-compute subsampled line segments for reference path.

        Creates (N_segments, 2, 3) array of start/end points for efficient
        rendering. Subsampling controlled by config.reference_subsample.
        """
        if self.reference_path is None:
            return

        subsample = max(1, self.config.reference_subsample)
        indices = np.arange(0, len(self.reference_path), subsample)

        # Need at least 2 points for segments
        if len(indices) < 2:
            indices = np.array([0, len(self.reference_path) - 1])

        # Create segment pairs: [(p0, p1), (p1, p2), ...]
        n_segments = len(indices) - 1
        segments = np.zeros((n_segments, 2, 3), dtype=np.float64)

        for i in range(n_segments):
            segments[i, 0] = self.reference_path[indices[i]]
            segments[i, 1] = self.reference_path[indices[i + 1]]

        self._reference_segments = segments
        logger.debug(
            f"Pre-computed {n_segments} reference segments (subsample={subsample})"
        )

    def _precompute_actual_segments(self) -> None:
        """Pre-compute subsampled line segments for actual path (complete mode).

        Creates (N_segments, 2, 3) array of start/end points for efficient
        rendering. Subsampling controlled by config.actual_subsample.
        Only used when show_actual_complete=True.
        """
        if self.actual_path is None:
            return

        subsample = max(1, self.config.actual_subsample)
        indices = np.arange(0, len(self.actual_path), subsample)

        # Need at least 2 points for segments
        if len(indices) < 2:
            indices = np.array([0, len(self.actual_path) - 1])

        # Create segment pairs: [(p0, p1), (p1, p2), ...]
        n_segments = len(indices) - 1
        segments = np.zeros((n_segments, 2, 3), dtype=np.float64)

        for i in range(n_segments):
            segments[i, 0] = self.actual_path[indices[i]]
            segments[i, 1] = self.actual_path[indices[i + 1]]

        self._actual_segments = segments
        logger.debug(
            f"Pre-computed {n_segments} actual segments (subsample={subsample})"
        )

    @classmethod
    def from_reader(
        cls,
        reader: "StateReader",
        model: "mujoco.MjModel",
        tracking_site: Optional[str] = None,
        config: Optional[TrajectoryConfig] = None,
    ) -> Optional["TrajectoryVisualizer"]:
        """Create TrajectoryVisualizer from a StateReader.

        Loads trajectory data from recording and resolves tracking site.

        Args:
            reader: StateReader with loaded recording.
            model: MuJoCo model for site resolution.
            tracking_site: Override tracking site name. If None, uses
                'tracking_site' from recording metadata.
            config: Visualization configuration.

        Returns:
            TrajectoryVisualizer instance, or None if no trajectory data available.

        Raises:
            ValueError: If tracking site cannot be resolved.
        """
        # Resolve tracking site name
        site_name = tracking_site
        if site_name is None:
            site_name = reader.metadata.get("tracking_site")

        if site_name is None:
            logger.warning(
                "TrajectoryVisualizer: No tracking site specified and none in metadata. "
                "Set 'tracking_site' in recording or config."
            )
            return None

        # Resolve site index
        try:
            site_id = model.site(site_name).id
        except KeyError:
            logger.warning(
                f"TrajectoryVisualizer: Site '{site_name}' not found in model. "
                f"Available sites: {[model.site(i).name for i in range(model.nsite)]}"
            )
            return None

        # Load reference trajectory (target_site_positions)
        reference_path: Optional[np.ndarray] = None
        if "target_site_positions" in reader.components:
            logger.info("Loading reference trajectory from 'target_site_positions'...")
            reference_frames = []
            for i in range(reader.num_frames):
                frame = reader.get_frame(i)
                if "target_site_positions" in frame:
                    reference_frames.append(frame["target_site_positions"])
            if reference_frames:
                reference_path = np.array(reference_frames, dtype=np.float64)

        # Load actual trajectory (site_xpos for tracking site)
        actual_path: Optional[np.ndarray] = None
        if "site_xpos" in reader.components:
            logger.info(
                f"Loading actual trajectory from 'site_xpos' (site '{site_name}', id={site_id})..."
            )
            actual_frames = []
            for i in range(reader.num_frames):
                frame = reader.get_frame(i)
                if "site_xpos" in frame:
                    site_xpos = frame["site_xpos"]
                    if site_id < len(site_xpos):
                        actual_frames.append(site_xpos[site_id])
            if actual_frames:
                actual_path = np.array(actual_frames, dtype=np.float64)

        # Check if we have any data
        if reference_path is None and actual_path is None:
            logger.warning(
                "TrajectoryVisualizer: No trajectory data found. "
                "Recording needs 'target_site_positions' and/or 'site_xpos'."
            )
            return None

        return cls(reference_path, actual_path, site_name, config)

    @classmethod
    def from_reader_with_ik_achievable(
        cls,
        reader: "StateReader",
        model: "mujoco.MjModel",
        data: "mujoco.MjData",
        tracking_site: Optional[str] = None,
        config: Optional[TrajectoryConfig] = None,
        fk_model_path: Optional[str] = None,
        reference_path: Optional[str] = None,
    ) -> Optional["TrajectoryVisualizer"]:
        """Create TrajectoryVisualizer with IK-achievable reference trajectory.

        Instead of showing raw target positions, this computes what the IK solver
        could actually achieve by re-running IK for each target position and
        performing forward kinematics to get the actual achievable site positions.

        If reference_path is provided, loads pre-computed joint positions from the
        reference H5 file and computes FK - this is MUCH faster than re-computing IK.

        This separates two sources of error:
        1. Kinematic limitation: target vs IK-achievable (mechanism can't reach)
        2. Controller/dynamics error: IK-achievable vs actual (tracking error)

        The reference path shown is the IK-achievable trajectory (after source 1).

        Args:
            reader: StateReader with loaded recording.
            model: MuJoCo model for site resolution and IK.
            data: MuJoCo data for FK computation.
            tracking_site: Override tracking site name. If None, uses
                'tracking_site' from recording metadata.
            config: Visualization configuration.
            fk_model_path: Optional path to a different model to use for forward
                kinematics. Useful when the simulation model differs from the
                reference model (e.g., with exoskeleton attached).
            reference_path: Optional path to pre-computed reference H5 file with
                IK-solved joint positions. If provided, loads positions from file
                instead of re-computing IK (much faster).

        Returns:
            TrajectoryVisualizer instance with IK-achievable reference,
            or None if no trajectory data available.
        """
        import mujoco as mj

        # Resolve tracking site name
        site_name = tracking_site
        if site_name is None:
            site_name = reader.metadata.get("tracking_site")

        if site_name is None:
            logger.warning(
                "TrajectoryVisualizer: No tracking site specified and none in metadata."
            )
            return None

        # Resolve site index
        try:
            site_id = model.site(site_name).id
        except KeyError:
            logger.warning(f"TrajectoryVisualizer: Site '{site_name}' not found in model.")
            return None

        # Load raw target positions
        if "target_site_positions" not in reader.components:
            logger.warning(
                "TrajectoryVisualizer: 'target_site_positions' not in recording. "
                "Cannot compute IK-achievable trajectory."
            )
            return None

        logger.info("Loading target positions for IK-achievable computation...")
        target_frames = []
        for i in range(reader.num_frames):
            frame = reader.get_frame(i)
            if "target_site_positions" in frame:
                target_frames.append(frame["target_site_positions"])
        if not target_frames:
            logger.warning("No target_site_positions found in recording frames.")
            return None
        target_positions = np.array(target_frames, dtype=np.float64)

        # Get IK parameters from recording metadata
        ref_metadata = reader.metadata.get("reference", {}).get("metadata", {})
        ik_tolerance = ref_metadata.get("ik_tolerance", 1e-4)
        ik_max_iterations = ref_metadata.get("ik_max_iterations", 500)
        # TODO: ik_damping is not stored in recording metadata - using default
        ik_damping = 1e-4

        logger.info(
            f"Computing IK-achievable trajectory ({len(target_positions)} frames) "
            f"with tolerance={ik_tolerance}, max_iter={ik_max_iterations}, damping={ik_damping}"
        )

        # Import IK solver
        try:
            from exoforge_control.inverse.inverse_kinematics import (
                IKConfig,
                IKTarget,
                MuJoCoIKSolver,
            )
        except ImportError:
            logger.warning(
                "IK solver not available (exoforge_control.inverse.inverse_kinematics). "
                "Falling back to raw target positions."
            )
            return cls.from_reader(reader, model, tracking_site, config)

        # Try to import tqdm for progress bar
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None  # type: ignore

        # Determine which model/data to use for IK and FK
        # If fk_model_path is provided, use it for BOTH IK and FK
        # This is important for performance: flex models are much slower for IK
        ik_fk_model = model
        ik_fk_data = data
        ik_fk_site_id = site_id
        if fk_model_path is not None:
            logger.info(f"Loading IK/FK model from: {fk_model_path}")
            ik_fk_model = mj.MjModel.from_xml_path(fk_model_path)
            ik_fk_data = mj.MjData(ik_fk_model)
            # Get site ID in IK/FK model
            try:
                ik_fk_site_id = ik_fk_model.site(site_name).id
                logger.info(
                    f"Using IK/FK model for inverse and forward kinematics "
                    f"(site '{site_name}'). This is faster than using flex models."
                )
            except KeyError:
                logger.warning(
                    f"Site '{site_name}' not found in IK/FK model. "
                    "Using simulation model (will be slow for flex models!)."
                )
                ik_fk_model = model
                ik_fk_data = data
                ik_fk_site_id = site_id

        # Store initial state
        ik_fk_initial_qpos = ik_fk_data.qpos.copy()
        ik_fk_initial_qvel = ik_fk_data.qvel.copy()

        n_frames = len(target_positions)
        ik_achievable: Optional[np.ndarray] = None

        # Try to load IK-achievable positions from reference file first
        if reference_path is not None:
            try:
                import h5py
                from scipy.interpolate import interp1d

                logger.info(f"Loading IK-achievable positions from reference: {reference_path}")
                with h5py.File(reference_path, "r") as f:
                    if "joint_positions" in f and "times" in f:
                        ref_joint_positions = np.asarray(f["joint_positions"])
                        ref_times = np.asarray(f["times"])
                        ref_sample_rate = float(f.attrs.get("sample_rate", 200.0))
                        logger.info(
                            f"Loaded {len(ref_joint_positions)} joint positions from reference "
                            f"(sample_rate={ref_sample_rate} Hz)."
                        )

                        # Get recording timestep from metadata
                        recording_timestep = None
                        metadata = reader.metadata
                        if metadata is not None:
                            recording_timestep = metadata.get("recording_timestep_s")
                            if recording_timestep is None:
                                recording_timestep = metadata.get("timestep")
                            if recording_timestep is None:
                                sim_meta = metadata.get("simulation", {})
                                recording_timestep = sim_meta.get("recording_timestep_s")

                        if recording_timestep is None:
                            # Estimate from reference duration and recording frames
                            ref_duration = ref_times[-1] - ref_times[0]
                            recording_timestep = ref_duration / max(n_frames - 1, 1)
                            logger.warning(
                                f"Recording timestep not in metadata, estimated: "
                                f"{recording_timestep*1000:.3f} ms"
                            )

                        # Generate recording times
                        recording_times = np.arange(n_frames) * recording_timestep

                        # Clamp recording times to reference range
                        ref_t_min, ref_t_max = ref_times[0], ref_times[-1]
                        recording_times_clamped = np.clip(recording_times, ref_t_min, ref_t_max)

                        logger.info(
                            f"Interpolating {len(ref_joint_positions)} reference frames to "
                            f"{n_frames} recording frames "
                            f"(ref: {ref_sample_rate} Hz, rec: {1/recording_timestep:.1f} Hz)"
                        )

                        # Build interpolator for joint positions (vectorized)
                        qpos_interpolator = interp1d(
                            ref_times,
                            ref_joint_positions,
                            axis=0,
                            kind="linear",
                            bounds_error=False,
                            fill_value=(  # type: ignore[arg-type]
                                ref_joint_positions[0],
                                ref_joint_positions[-1],
                            ),
                        )

                        # Interpolate joint positions to recording times
                        interpolated_qpos = qpos_interpolator(recording_times_clamped)
                        logger.info(f"Interpolated joint positions: {interpolated_qpos.shape}")

                        # Compute FK for each interpolated joint position
                        ik_achievable = np.zeros((n_frames, 3), dtype=np.float64)
                        for i in range(n_frames):
                            qpos = interpolated_qpos[i]
                            n_copy = min(len(qpos), len(ik_fk_data.qpos))
                            ik_fk_data.qpos[:n_copy] = qpos[:n_copy]
                            mj.mj_forward(ik_fk_model, ik_fk_data)
                            ik_achievable[i] = ik_fk_data.site_xpos[ik_fk_site_id].copy()

                        logger.info(
                            "Loaded IK-achievable positions from reference with interpolation."
                        )
                    elif "joint_positions" in f:
                        logger.warning(
                            f"Reference file '{reference_path}' has 'joint_positions' but no "
                            "'times'. Cannot interpolate - falling back to IK computation."
                        )
                    else:
                        logger.warning(
                            f"Reference file '{reference_path}' does not contain 'joint_positions'. "
                            "Falling back to IK computation."
                        )
            except Exception as e:
                logger.warning(f"Failed to load reference file: {e}. Falling back to IK computation.")

        # If reference loading failed or not provided, compute IK
        if ik_achievable is None:
            # Configure IK solver (uses IK/FK model - non-flex if provided)
            ik_config = IKConfig(
                max_iterations=ik_max_iterations,
                tolerance=ik_tolerance,
                damping=ik_damping,
                line_search=True,
                track_best=True,
            )
            solver = MuJoCoIKSolver(ik_fk_model, ik_fk_data, config=ik_config)

            # Compute IK-achievable positions
            ik_achievable = np.zeros((n_frames, 3), dtype=np.float64)

            iterator = range(n_frames)
            if tqdm is not None:
                iterator = tqdm(
                    iterator,
                    desc="Computing IK-achievable trajectory",
                    unit="frames",
                )

            for i in iterator:
                target = IKTarget.from_site_name(ik_fk_model, site_name, position=target_positions[i])
                result = solver.solve(target)

                # Apply solved joint positions and run FK
                ik_fk_data.qpos[: len(result.joint_positions)] = result.joint_positions[
                    : len(ik_fk_data.qpos)
                ]
                mj.mj_forward(ik_fk_model, ik_fk_data)
                ik_achievable[i] = ik_fk_data.site_xpos[ik_fk_site_id].copy()

            logger.info("IK-achievable trajectory computation complete.")

        # Restore initial state
        ik_fk_data.qpos[:] = ik_fk_initial_qpos
        ik_fk_data.qvel[:] = ik_fk_initial_qvel
        mj.mj_forward(ik_fk_model, ik_fk_data)

        # Load actual trajectory (site_xpos for tracking site)
        actual_path: Optional[np.ndarray] = None
        if "site_xpos" in reader.components:
            logger.info(f"Loading actual trajectory from 'site_xpos' (site '{site_name}')...")
            actual_frames = []
            for i in range(reader.num_frames):
                frame = reader.get_frame(i)
                if "site_xpos" in frame:
                    site_xpos = frame["site_xpos"]
                    if site_id < len(site_xpos):
                        actual_frames.append(site_xpos[site_id])
            if actual_frames:
                actual_path = np.array(actual_frames, dtype=np.float64)

        return cls(ik_achievable, actual_path, site_name, config)

    def render_to_scene(
        self,
        scene: "mujoco.MjvScene",
        frame_idx: int,
        geom_offset: int = 0,
    ) -> int:
        """Render trajectory geometry to MuJoCo scene.

        Call this after mjv_updateScene() to add trajectory visualization
        to the scene before rendering.

        Args:
            scene: MuJoCo scene to add geometry to.
            frame_idx: Current playback frame index.
            geom_offset: Starting offset in scene.geoms array.
                Use this if other custom geometry is already added.

        Returns:
            Number of geoms added to scene.
        """
        import mujoco

        if not self.config.enabled:
            return 0

        geom_idx = geom_offset
        max_geoms = scene.maxgeom

        # Draw reference path (static, subsampled)
        if self.config.show_reference and self._reference_segments is not None:
            for segment in self._reference_segments:
                if geom_idx >= max_geoms:
                    logger.warning(
                        f"TrajectoryVisualizer: Reached maxgeom limit ({max_geoms})"
                    )
                    break

                # Draw line segment
                mujoco.mjv_connector(
                    scene.geoms[geom_idx],
                    mujoco.mjtGeom.mjGEOM_LINE,
                    self.config.line_width,
                    segment[0],  # start point
                    segment[1],  # end point
                )
                scene.geoms[geom_idx].rgba[:] = self._reference_rgba
                geom_idx += 1

        # Draw actual path (sliding window trail or complete static trajectory)
        if self.config.show_actual and self.actual_path is not None:
            if self.config.show_actual_complete and self._actual_segments is not None:
                # Use pre-computed subsampled segments for complete trajectory
                for segment in self._actual_segments:
                    if geom_idx >= max_geoms:
                        logger.warning(
                            f"TrajectoryVisualizer: Reached maxgeom limit ({max_geoms})"
                        )
                        break

                    mujoco.mjv_connector(
                        scene.geoms[geom_idx],
                        mujoco.mjtGeom.mjGEOM_LINE,
                        self.config.line_width,
                        segment[0],
                        segment[1],
                    )
                    scene.geoms[geom_idx].rgba[:] = self._actual_rgba
                    geom_idx += 1
            else:
                # Show sliding window trail (dynamic, only if we have frames to show)
                if frame_idx > 0:
                    trail_start = max(0, frame_idx - self.config.trail_length)
                    trail_end = frame_idx

                    # Draw line segments
                    for i in range(trail_start, trail_end - 1):
                        if geom_idx >= max_geoms:
                            break

                        mujoco.mjv_connector(
                            scene.geoms[geom_idx],
                            mujoco.mjtGeom.mjGEOM_LINE,
                            self.config.line_width,
                            self.actual_path[i],
                            self.actual_path[i + 1],
                        )
                        scene.geoms[geom_idx].rgba[:] = self._actual_rgba
                        geom_idx += 1

        # Draw current position markers
        if self.config.show_markers and geom_idx + 2 <= max_geoms:
            # Reference marker
            if (
                self.config.show_reference
                and self.reference_path is not None
                and frame_idx < len(self.reference_path)
            ):
                mujoco.mjv_initGeom(
                    scene.geoms[geom_idx],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([self.config.marker_size, 0.0, 0.0], dtype=np.float64),
                    self.reference_path[frame_idx],
                    self._identity_mat,
                    self._reference_rgba,
                )
                geom_idx += 1

            # Actual marker
            if (
                self.config.show_actual
                and self.actual_path is not None
                and frame_idx < len(self.actual_path)
            ):
                mujoco.mjv_initGeom(
                    scene.geoms[geom_idx],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([self.config.marker_size, 0.0, 0.0], dtype=np.float64),
                    self.actual_path[frame_idx],
                    self._identity_mat,
                    self._actual_rgba,
                )
                geom_idx += 1

        num_geoms = geom_idx - geom_offset
        self._last_geom_count = num_geoms
        return num_geoms

    def render_to_user_scene(
        self,
        scene: "mujoco.MjvScene",
        frame_idx: int,
    ) -> int:
        """Render trajectory to passive viewer's user scene.

        Similar to render_to_scene(), but designed for MuJoCo passive viewer's
        _user_scn which is automatically merged with the main scene.

        The caller should set scene.ngeom = 0 before calling to clear previous
        trajectory geometry.

        Args:
            scene: MuJoCo user scene (viewer._user_scn).
            frame_idx: Current playback frame index.

        Returns:
            Number of geoms added to scene.
        """
        import mujoco

        if not self.config.enabled:
            return 0

        max_geoms = scene.maxgeom

        # Draw reference path (static, subsampled)
        if self.config.show_reference and self._reference_segments is not None:
            for segment in self._reference_segments:
                if scene.ngeom >= max_geoms:
                    logger.warning(
                        f"TrajectoryVisualizer: Reached maxgeom limit ({max_geoms})"
                    )
                    break

                mujoco.mjv_connector(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_LINE,
                    self.config.line_width,
                    segment[0],
                    segment[1],
                )
                scene.geoms[scene.ngeom].rgba[:] = self._reference_rgba
                scene.ngeom += 1

        # Draw actual path (sliding window trail or complete static trajectory)
        if self.config.show_actual and self.actual_path is not None:
            if self.config.show_actual_complete and self._actual_segments is not None:
                # Use pre-computed subsampled segments for complete trajectory
                for segment in self._actual_segments:
                    if scene.ngeom >= max_geoms:
                        logger.warning(
                            f"TrajectoryVisualizer: Reached maxgeom limit ({max_geoms})"
                        )
                        break

                    mujoco.mjv_connector(
                        scene.geoms[scene.ngeom],
                        mujoco.mjtGeom.mjGEOM_LINE,
                        self.config.line_width,
                        segment[0],
                        segment[1],
                    )
                    scene.geoms[scene.ngeom].rgba[:] = self._actual_rgba
                    scene.ngeom += 1
            else:
                # Show sliding window trail (dynamic, only if we have frames to show)
                if frame_idx > 0:
                    trail_start = max(0, frame_idx - self.config.trail_length)
                    trail_end = frame_idx

                    for i in range(trail_start, trail_end - 1):
                        if scene.ngeom >= max_geoms:
                            break

                        mujoco.mjv_connector(
                            scene.geoms[scene.ngeom],
                            mujoco.mjtGeom.mjGEOM_LINE,
                            self.config.line_width,
                            self.actual_path[i],
                            self.actual_path[i + 1],
                        )
                        scene.geoms[scene.ngeom].rgba[:] = self._actual_rgba
                        scene.ngeom += 1

        # Draw current position markers
        if self.config.show_markers:
            # Reference marker
            if (
                self.config.show_reference
                and self.reference_path is not None
                and frame_idx < len(self.reference_path)
                and scene.ngeom < max_geoms
            ):
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([self.config.marker_size, 0.0, 0.0], dtype=np.float64),
                    self.reference_path[frame_idx],
                    self._identity_mat,
                    self._reference_rgba,
                )
                scene.ngeom += 1

            # Actual marker
            if (
                self.config.show_actual
                and self.actual_path is not None
                and frame_idx < len(self.actual_path)
                and scene.ngeom < max_geoms
            ):
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([self.config.marker_size, 0.0, 0.0], dtype=np.float64),
                    self.actual_path[frame_idx],
                    self._identity_mat,
                    self._actual_rgba,
                )
                scene.ngeom += 1

        self._last_geom_count = scene.ngeom
        return scene.ngeom

    def update_config(self, config: TrajectoryConfig) -> None:
        """Update visualization configuration.

        Re-computes reference/actual segments if subsample or show_complete changed.

        Args:
            config: New configuration.
        """
        old_ref_subsample = self.config.reference_subsample
        old_actual_subsample = self.config.actual_subsample
        old_show_actual_complete = self.config.show_actual_complete
        self.config = config

        # Update color arrays
        self._reference_rgba = np.array(config.reference_color, dtype=np.float32)
        self._actual_rgba = np.array(config.actual_color, dtype=np.float32)

        # Recompute reference segments if subsample changed
        if config.reference_subsample != old_ref_subsample:
            self._precompute_reference_segments()

        # Recompute actual segments if subsample changed or show_complete toggled
        if (
            config.show_actual_complete
            and (
                config.actual_subsample != old_actual_subsample
                or config.show_actual_complete != old_show_actual_complete
            )
        ):
            self._precompute_actual_segments()
        elif not config.show_actual_complete:
            # Clear pre-computed segments when switching to trail mode
            self._actual_segments = None

    @property
    def has_reference(self) -> bool:
        """Whether reference trajectory is available."""
        return self.reference_path is not None

    @property
    def has_actual(self) -> bool:
        """Whether actual trajectory is available."""
        return self.actual_path is not None

    @property
    def num_frames(self) -> int:
        """Number of frames in trajectory data."""
        if self.actual_path is not None:
            return len(self.actual_path)
        if self.reference_path is not None:
            return len(self.reference_path)
        return 0
