#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Trajectory Visualization Helper.

Visualizes loaded and transformed trajectories in MuJoCo to debug
coordinate transforms, unit conversions, and trajectory slicing.

Features:
    - Shows trajectory points as spheres in 3D space
    - Draws path lines connecting consecutive points
    - Highlights start (green) and end (red) points
    - Shows tracking site position for reference
    - Supports animation through trajectory points
    - Color-codes points by IK convergence status (if computed)

Usage:
    # Basic visualization
    python visualize_trajectory.py \\
        --model jaw_model_rigid.xml \\
        --trajectory jaw_motion.h5 \\
        --site incisal_point

    # With coordinate transform
    python visualize_trajectory.py \\
        --model jaw_model_rigid.xml \\
        --trajectory jaw_motion.h5 \\
        --site incisal_point \\
        --coordinate-transform 2,0,1

    # With trajectory slicing
    python visualize_trajectory.py \\
        --model jaw_model_rigid.xml \\
        --trajectory jaw_motion.h5 \\
        --site incisal_point \\
        --start-time 1.0 --end-time 5.0

    # Animate through trajectory
    python visualize_trajectory.py \\
        --model jaw_model_rigid.xml \\
        --trajectory jaw_motion.h5 \\
        --site incisal_point \\
        --animate --speed 0.5

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import mujoco.viewer
import numpy as np
from numpy.typing import NDArray

from exoforge_control.inverse.inverse_kinematics.inverse_kinematics_solver_abc import (
    IKAlgorithm,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# =============================================================================
# Trajectory Visualization
# =============================================================================


class TrajectoryVisualizer:
    """Visualizes trajectory points in MuJoCo viewer.

    Uses MuJoCo's visualization API to render trajectory points as spheres
    and connecting lines without modifying the model.

    Attributes:
        model: MuJoCo model.
        data: MuJoCo data.
        trajectory_points: (N, 3) array of trajectory positions.
        site_name: Name of tracking site to highlight.
    """

    def __init__(
        self,
        model_path: Path | str,
        trajectory_path: Path | str,
        site_name: str,
        trajectory_group: str | None = None,
        unit_conversion: float = 1.0,
        coordinate_transform: tuple[int, int, int] | None = None,
        trajectory_offset: tuple[float, float, float] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        point_size: float = 0.002,
        line_width: float = 1.0,
        max_points: int = 500,
        show_path: bool = True,
        show_points: bool = True,
    ):
        """Initialize visualizer.

        Args:
            model_path: Path to MuJoCo XML model.
            trajectory_path: Path to H5 trajectory file.
            site_name: MuJoCo site name to track.
            trajectory_group: Group name within H5 file.
            unit_conversion: Scale factor for trajectory (e.g., 0.001 for mm->m).
            coordinate_transform: Axis remapping as (i, j, k).
            trajectory_offset: Position offset (x, y, z) in meters added to all points.
            start_time: Start time in seconds for slicing.
            end_time: End time in seconds for slicing.
            point_size: Radius of trajectory point spheres.
            line_width: Width of path lines.
            max_points: Maximum points to display (downsamples if exceeded).
            show_path: Whether to draw lines connecting points.
            show_points: Whether to draw spheres at trajectory points.
        """
        self.model_path = Path(model_path)
        self.trajectory_path = Path(trajectory_path)
        self.site_name = site_name
        self.trajectory_group = trajectory_group
        self.unit_conversion = unit_conversion
        self.coordinate_transform = coordinate_transform
        self.trajectory_offset = trajectory_offset
        self.start_time = start_time
        self.end_time = end_time
        self.point_size = point_size
        self.line_width = line_width
        self.max_points = max_points
        self.show_path = show_path
        self.show_points = show_points

        # Load model
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)

        # Get site ID
        self.site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, self.site_name
        )
        if self.site_id < 0:
            raise ValueError(f"Site '{self.site_name}' not found in model")

        # Load and process trajectory
        self.trajectory_points: NDArray[np.floating] = np.array([])
        self.timestamps: NDArray[np.floating] = np.array([])
        self.original_num_points: int = 0
        self._load_trajectory()

        # Animation state
        self.current_frame: int = 0
        self.is_animating: bool = False
        self.animation_speed: float = 1.0

        # IK convergence status (optional, for color coding)
        self.ik_converged: NDArray[np.bool_] | None = None

    def _load_trajectory(self) -> None:
        """Load and transform trajectory from H5 file."""
        # Import here to avoid circular dependencies
        sys.path.insert(0, str(self.model_path.parent.parent.parent.parent))

        from exoforge_evaluation.core.trajectory_loader import TrajectoryLoader

        loader = TrajectoryLoader(unit_conversion=self.unit_conversion)
        trajectory_data = loader.load(
            self.trajectory_path,
            group_name=self.trajectory_group,
        )

        # Get positions
        positions = trajectory_data.translations.copy()
        self.original_num_points = len(positions)

        # Generate timestamps
        timestamps = np.arange(len(positions)) / trajectory_data.sample_rate
        full_duration = timestamps[-1]

        # Apply time slicing
        start = self.start_time or 0.0
        end = self.end_time or full_duration

        mask = (timestamps >= start) & (timestamps <= end)
        positions = positions[mask]
        timestamps = timestamps[mask] - start

        # Apply coordinate transform
        if self.coordinate_transform is not None:
            i, j, k = self.coordinate_transform
            positions = positions[:, [i, j, k]]
            logger.info(f"Applied coordinate transform: ({i}, {j}, {k})")

        # Apply position offset
        if self.trajectory_offset is not None:
            offset = np.array(self.trajectory_offset)
            positions = positions + offset
            logger.info(
                f"Applied trajectory offset: [{offset[0]:.4f}, {offset[1]:.4f}, {offset[2]:.4f}] m"
            )

        # Downsample if too many points
        if len(positions) > self.max_points:
            indices = np.linspace(0, len(positions) - 1, self.max_points, dtype=int)
            positions = positions[indices]
            timestamps = timestamps[indices]
            logger.info(
                f"Downsampled from {self.original_num_points} to {len(positions)} points"
            )

        self.trajectory_points = positions
        self.timestamps = timestamps

        logger.info(
            f"Loaded trajectory: {len(positions)} points, "
            f"duration: {timestamps[-1]:.2f}s"
        )

        # Log bounding box
        bbox_min = positions.min(axis=0)
        bbox_max = positions.max(axis=0)
        bbox_center = (bbox_min + bbox_max) / 2
        bbox_size = bbox_max - bbox_min

        logger.info("Trajectory bounding box:")
        logger.info(f"  Min: [{bbox_min[0]:.4f}, {bbox_min[1]:.4f}, {bbox_min[2]:.4f}]")
        logger.info(f"  Max: [{bbox_max[0]:.4f}, {bbox_max[1]:.4f}, {bbox_max[2]:.4f}]")
        logger.info(
            f"  Center: [{bbox_center[0]:.4f}, {bbox_center[1]:.4f}, {bbox_center[2]:.4f}]"
        )
        logger.info(
            f"  Size: [{bbox_size[0]:.4f}, {bbox_size[1]:.4f}, {bbox_size[2]:.4f}]"
        )

    def compute_ik_convergence(self) -> None:
        """Optionally compute IK to color-code points by convergence."""
        try:
            from exoforge_control.inverse import IKConfig, IKTarget, MuJoCoIKSolver

            logger.info("Computing IK convergence for color coding...")

            solver = MuJoCoIKSolver(
                self.model,
                self.data,
                config=IKConfig(
                    algorithm=IKAlgorithm.DLS, max_iterations=500, tolerance=1e-3
                ),
            )

            converged = np.zeros(len(self.trajectory_points), dtype=bool)

            for i, pos in enumerate(self.trajectory_points):
                target = IKTarget.from_site_name(
                    self.model, self.site_name, pos.reshape(1, 3)
                )
                result = solver.solve(target)
                if isinstance(result.converged, np.ndarray):
                    converged[i] = bool(result.converged[0])
                else:
                    converged[i] = bool(result.converged)

            self.ik_converged = converged
            n_failed = (~converged).sum()
            logger.info(
                f"IK convergence: {converged.sum()}/{len(converged)} points ({n_failed} failures)"
            )

        except ImportError:
            logger.warning(
                "Could not import IK solver, skipping convergence computation"
            )

    def _add_trajectory_geoms(self, viewer: mujoco.viewer.Handle) -> None:
        """Add trajectory visualization geometry to viewer scene."""
        scene = viewer._user_scn

        # Colors
        color_default = np.array([0.2, 0.6, 1.0, 0.8])  # Blue
        color_start = np.array([0.2, 1.0, 0.2, 1.0])  # Green
        color_end = np.array([1.0, 0.2, 0.2, 1.0])  # Red
        color_failed = np.array([1.0, 0.5, 0.0, 0.8])  # Orange (IK failed)
        color_path = np.array([0.5, 0.5, 0.5, 0.5])  # Gray
        color_current = np.array([1.0, 1.0, 0.0, 1.0])  # Yellow (current frame)

        n_points = len(self.trajectory_points)

        # Draw path lines using mjv_connector
        if self.show_path and n_points > 1:
            for i in range(n_points - 1):
                if scene.ngeom >= scene.maxgeom:
                    break

                p1 = self.trajectory_points[i].astype(np.float64)
                p2 = self.trajectory_points[i + 1].astype(np.float64)

                mujoco.mjv_connector(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_LINE,
                    self.line_width,  # width
                    p1,  # from point
                    p2,  # to point
                )
                scene.geoms[scene.ngeom].rgba[:] = color_path
                scene.ngeom += 1

        # Draw trajectory points as spheres
        if self.show_points:
            for i, pos in enumerate(self.trajectory_points):
                if scene.ngeom >= scene.maxgeom:
                    break

                # Determine color
                if i == 0:
                    color = color_start
                elif i == n_points - 1:
                    color = color_end
                elif self.is_animating and i == self.current_frame:
                    color = color_current
                elif self.ik_converged is not None and not self.ik_converged[i]:
                    color = color_failed
                else:
                    color = color_default

                # Size varies for special points
                size = self.point_size
                if i == 0 or i == n_points - 1:
                    size = self.point_size * 1.5
                if self.is_animating and i == self.current_frame:
                    size = self.point_size * 2.0

                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([size, 0, 0]),  # size
                    pos,  # pos
                    np.eye(3).flatten(),  # mat
                    color,
                )
                scene.ngeom += 1

        # Draw current tracking site position
        site_pos = self.data.site_xpos[self.site_id].copy()
        if scene.ngeom < scene.maxgeom:
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([self.point_size * 2.5, 0, 0]),
                site_pos,
                np.eye(3).flatten(),
                np.array([1.0, 0.0, 1.0, 1.0]),  # Magenta for site
            )
            scene.ngeom += 1

        # Draw line from site to current target (if animating)
        if self.is_animating and scene.ngeom < scene.maxgeom:
            target_pos = self.trajectory_points[self.current_frame].astype(np.float64)
            mujoco.mjv_connector(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_LINE,
                self.line_width * 2,  # width
                site_pos.astype(np.float64),  # from point
                target_pos,  # to point
            )
            scene.geoms[scene.ngeom].rgba[:] = np.array([1.0, 1.0, 0.0, 1.0])  # Yellow
            scene.ngeom += 1

    def run(
        self,
        animate: bool = False,
        animation_speed: float = 1.0,
        compute_ik: bool = False,
    ) -> None:
        """Run interactive visualization.

        Args:
            animate: Whether to animate through trajectory points.
            animation_speed: Speed multiplier for animation.
            compute_ik: Whether to compute IK convergence for color coding.
        """
        if compute_ik:
            self.compute_ik_convergence()

        self.is_animating = animate
        self.animation_speed = animation_speed
        self.current_frame = 0

        # Reset model to initial state
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        print("\n" + "=" * 60)
        print("Trajectory Visualization")
        print("=" * 60)
        print(f"Model: {self.model_path.name}")
        print(f"Trajectory: {self.trajectory_path.name}")
        print(f"Tracking site: {self.site_name}")
        print(f"Points displayed: {len(self.trajectory_points)}")
        if self.original_num_points != len(self.trajectory_points):
            print(f"  (downsampled from {self.original_num_points})")
        print("-" * 60)
        print("Color legend:")
        print("  🟢 Green  = Start point")
        print("  🔴 Red    = End point")
        print("  🔵 Blue   = Trajectory points")
        print("  🟠 Orange = IK failed (if computed)")
        print("  🟣 Magenta = Current site position")
        if animate:
            print("  🟡 Yellow = Current animation frame")
        print("-" * 60)
        print("Controls:")
        print("  Mouse: Rotate/zoom view")
        print("  ESC: Close viewer")
        if animate:
            print(f"  Animation speed: {animation_speed}x")
        print("=" * 60)

        last_frame_time = time.time()
        frame_duration = 1.0 / 30.0  # 30 fps for animation

        with mujoco.viewer.launch_passive(
            self.model,
            self.data,
            show_left_ui=True,
            show_right_ui=True,
        ) as viewer:
            # Configure scene for custom geometry
            viewer._user_scn.maxgeom = 10000

            while viewer.is_running():
                # Update animation frame
                if self.is_animating:
                    current_time = time.time()
                    if (
                        current_time - last_frame_time
                        >= frame_duration / self.animation_speed
                    ):
                        self.current_frame = (self.current_frame + 1) % len(
                            self.trajectory_points
                        )
                        last_frame_time = current_time

                # Clear user scene and add trajectory geometry
                viewer._user_scn.ngeom = 0
                self._add_trajectory_geoms(viewer)

                # Sync viewer
                viewer.sync()
                time.sleep(0.01)


# =============================================================================
# CLI Interface
# =============================================================================


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="visualize-trajectory",
        description="Visualize loaded trajectory in MuJoCo viewer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--model",
        "-m",
        type=Path,
        required=True,
        help="Path to MuJoCo XML model file.",
    )
    parser.add_argument(
        "--trajectory",
        "-t",
        type=Path,
        required=True,
        help="Path to H5 trajectory file.",
    )
    parser.add_argument(
        "--site",
        "-s",
        type=str,
        required=True,
        help="MuJoCo site name to track.",
    )
    parser.add_argument(
        "--trajectory-group",
        type=str,
        default=None,
        help="Group name within H5 file.",
    )
    parser.add_argument(
        "--unit-conversion",
        type=float,
        default=1.0,
        help="Scale factor for trajectory (default: 1.0).",
    )
    parser.add_argument(
        "--coordinate-transform",
        type=str,
        default=None,
        help="Axis remapping as comma-separated indices, e.g., '2,0,1'.",
    )
    parser.add_argument(
        "--offset",
        type=str,
        default=None,
        help="Position offset as comma-separated values in meters, e.g., '0.0,0.0,0.1'.",
    )
    parser.add_argument(
        "--start-time",
        type=float,
        default=None,
        help="Start time in seconds for slicing.",
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=None,
        help="End time in seconds for slicing.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=0.0005,
        help="Radius of trajectory point spheres (default: 0.0005).",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=500,
        help="Maximum points to display (default: 500).",
    )
    parser.add_argument(
        "--animate",
        "-a",
        action="store_true",
        help="Animate through trajectory points.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Animation speed multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--no-path",
        action="store_true",
        help="Don't draw path lines.",
    )
    parser.add_argument(
        "--no-points",
        action="store_true",
        help="Don't draw point spheres (only path).",
    )
    parser.add_argument(
        "--compute-ik",
        action="store_true",
        help="Compute IK to color-code reachable points.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging.",
    )

    return parser.parse_args(args)


def main(args: list[str] | None = None) -> int:
    """Main entry point."""
    parsed = parse_args(args)

    # Setup logging
    log_level = logging.DEBUG if parsed.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Parse coordinate transform
    coord_transform = None
    if parsed.coordinate_transform:
        coord_transform = tuple(
            int(x.strip()) for x in parsed.coordinate_transform.split(",")
        )
        if len(coord_transform) != 3:
            logger.error("coordinate-transform must have 3 values")
            return 1

    # Parse offset
    traj_offset = None
    if parsed.offset:
        traj_offset = tuple(float(x.strip()) for x in parsed.offset.split(","))
        if len(traj_offset) != 3:
            logger.error("offset must have 3 values")
            return 1

    try:
        visualizer = TrajectoryVisualizer(
            model_path=parsed.model,
            trajectory_path=parsed.trajectory,
            site_name=parsed.site,
            trajectory_group=parsed.trajectory_group,
            unit_conversion=parsed.unit_conversion,
            coordinate_transform=coord_transform,
            trajectory_offset=traj_offset,
            start_time=parsed.start_time,
            end_time=parsed.end_time,
            point_size=parsed.point_size,
            max_points=parsed.max_points,
            show_path=not parsed.no_path,
            show_points=not parsed.no_points,
        )

        visualizer.run(
            animate=parsed.animate,
            animation_speed=parsed.speed,
            compute_ik=parsed.compute_ik,
        )

        return 0

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Visualization failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
