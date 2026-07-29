#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportArgumentType=false
# pyright: reportAttributeAccessIssue=false
"""
Synchronized Simulation and Playback
=====================================

Provides synchronized visualization of mesh-based metrics alongside
MuJoCo viewer, for both live simulation and state replay modes.

Classes:
    SyncedSimulation: Live simulation with metric visualization and recording
    SyncedPlayback: Replay recorded states with metric visualization

Features:
    - MuJoCo passive viewer integration
    - Multiple synchronized metric windows
    - Keyboard controls (pause, step, speed, reset)
    - Decoupled physics/visualization rates
    - Video export capability
    - Live recording during simulation

Usage:
    # Live simulation with recording
    from exoforge_evaluation.visualization.synced_simulation import (
        SyncedSimulation,
        SyncedPlayback,
    )

    sim = SyncedSimulation(model, data, flex_data)
    sim.add_metric(displacement_metric)
    sim.add_metric(strain_metric)
    sim.run(record_path="simulation.mp4")  # Record during simulation

    # Replay recorded states with speed control
    playback = SyncedPlayback(model, data, flex_data, state_reader)
    playback.add_metric(stress_metric)
    playback.run()
    playback.export_video("fast.mp4", speed=2.0)  # 2x speed

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Union

import numpy as np

from exoforge_evaluation.core.protocols import VisualizableMetric
from exoforge_evaluation.visualization.frame_pacer import FramePacer, VariableRatePacer
from exoforge_evaluation.visualization.key_handler import KeyHandler, PlaybackState
from exoforge_evaluation.visualization.metric_viewer import MetricViewer
from exoforge_evaluation.visualization.trajectory_visualizer import (
    TrajectoryConfig,
    TrajectoryVisualizer,
)

logger = logging.getLogger(__name__)


def _load_playback_controller():
    """Import PlaybackController lazily (requires optional qtpy/PyQt)."""
    from exoforge_evaluation.visualization.playback_controller import (
        ExportConfig,
        PlaybackController,
        ScreenshotConfig,
    )

    return ExportConfig, PlaybackController, ScreenshotConfig



if TYPE_CHECKING:
    import mujoco

    from exoforge_evaluation.core.flexcomp_data import FlexcompData
    from exoforge_evaluation.core.state_reader import StateReader
    from exoforge_evaluation.visualization.playback_controller import (
        ExportConfig,
        PlaybackController,
        ScreenshotConfig,
    )


@dataclass
class SimulationConfig:
    """Configuration for simulation execution.

    Aggregates settings for running simulations with synchronized visualization,
    recording, and timing control. Used by SyncedSimulation.run() and
    TrajectoryReproductionValidator.

    Attributes:
        viz_fps: Visualization update rate in frames per second.
        max_steps: Maximum simulation steps, or None for unlimited.
        max_duration: Maximum simulation duration in seconds, or None for unlimited.
            If both max_steps and max_duration are set, simulation stops at whichever
            limit is reached first.
        realtime_factor: Target ratio of wall-clock time to simulation time.
            1.0 = realtime, 2.0 = 2x faster, 0.5 = half speed.
            Note: This is a target; actual speed depends on computation.
        record_path: If provided, record video to this path.
        record_fps: Recording frame rate.
        record_resolution: Recording resolution (width, height).
        record_layout: Video layout configuration for recording.
        record_realtime_factor: Ratio of video time to simulation time.
            1.0 = realtime playback, 2.0 = 2x speed in video.

    Example:
        >>> # Basic simulation config
        >>> config = SimulationConfig(max_duration=10.0, viz_fps=60.0)

        >>> # With recording
        >>> config = SimulationConfig(
        ...     max_duration=5.0,
        ...     record_path="simulation.mp4",
        ...     record_fps=30,
        ...     record_resolution=(1280, 720),
        ... )

        >>> # Fast-forward recording (2x speed video)
        >>> config = SimulationConfig(
        ...     max_duration=10.0,
        ...     record_path="fast.mp4",
        ...     record_realtime_factor=2.0,
        ... )
    """

    # Timing settings
    viz_fps: float = 30.0
    max_steps: Optional[int] = None
    max_duration: Optional[float] = None
    realtime_factor: float = 1.0

    # Recording settings
    record_path: Optional[Union[str, Path]] = None
    record_fps: int = 30
    record_resolution: tuple[int, int] = (640, 480)
    record_layout: Optional["VideoLayout"] = None
    record_realtime_factor: float = 1.0

    def __post_init__(self) -> None:
        """Convert record_path to Path if string."""
        if isinstance(self.record_path, str):
            self.record_path = Path(self.record_path)

    @property
    def should_record(self) -> bool:
        """Whether recording is enabled."""
        return self.record_path is not None

    def to_run_kwargs(self) -> dict[str, Any]:
        """Convert to kwargs dict for SyncedSimulation.run() backward compatibility.

        Returns:
            Dict of keyword arguments matching run() signature.
        """
        return {
            "viz_fps": self.viz_fps,
            "max_steps": self.max_steps,
            "record_path": self.record_path,
            "record_fps": self.record_fps,
            "record_resolution": self.record_resolution,
            "record_layout": self.record_layout,
            "record_realtime_factor": self.record_realtime_factor,
        }


@dataclass
class VideoLayout:
    """Configuration for video frame layout.

    Attributes:
        mode: Layout mode ('horizontal', 'vertical', 'grid', 'separate').
        grid_cols: Number of columns for grid layout. None for auto.
        padding: Padding between frames in pixels.
        background_color: Background color for padding (R, G, B).
    """

    mode: str = "horizontal"
    grid_cols: Optional[int] = None
    padding: int = 0
    background_color: tuple[int, int, int] = (255, 255, 255)


@dataclass
class VideoRecorder:
    """Internal video recording state.

    Attributes:
        writers: Dict of imageio writers (one per output or "combined").
        renderer: MuJoCo renderer for scene capture.
        output_path: Output file path (base path for separate mode).
        fps: Recording frame rate.
        resolution: Video resolution (width, height).
        layout: Video layout configuration.
        realtime_factor: Ratio of video time to simulation time.
            1.0 = realtime (1s video = 1s simulation).
            2.0 = 2x speed (1s video = 2s simulation).
            0.5 = half speed (1s video = 0.5s simulation).
        last_capture_sim_time: Simulation time of last captured frame.
        is_recording: Whether currently recording.
    """

    writers: dict[str, Any]  # imageio writers
    renderer: Any  # mujoco.Renderer
    output_path: Path
    fps: int
    resolution: tuple[int, int]
    layout: VideoLayout
    realtime_factor: float = 1.0
    last_capture_sim_time: float = -1.0
    is_recording: bool = True

    def should_capture(self, sim_time: float) -> bool:
        """Check if a frame should be captured based on simulation time.

        Args:
            sim_time: Current simulation time in seconds.

        Returns:
            True if enough simulation time has passed to capture a frame.
        """
        # Interval between frames in simulation time
        # For realtime (factor=1.0): capture every 1/fps seconds of sim time
        # For 2x speed (factor=2.0): capture every 2/fps seconds of sim time
        frame_interval_sim = self.realtime_factor / self.fps

        if self.last_capture_sim_time < 0:
            # First frame - always capture
            return True

        return (sim_time - self.last_capture_sim_time) >= frame_interval_sim

    def mark_captured(self, sim_time: float) -> None:
        """Mark that a frame was captured at given simulation time."""
        self.last_capture_sim_time = sim_time

    def close(self) -> None:
        """Close all writers and renderer."""
        for writer in self.writers.values():
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
        self.writers.clear()
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
        self.is_recording = False


def _clamp_resolution_to_framebuffer(
    model: "mujoco.MjModel",
    resolution: tuple[int, int],
    context: str = "rendering",
) -> tuple[int, int]:
    """Clamp resolution to model's offscreen framebuffer limits.

    Args:
        model: MuJoCo model with vis.global_.offwidth/offheight.
        resolution: Requested resolution (width, height).
        context: Context string for warning message.

    Returns:
        Clamped resolution (width, height).
    """
    max_width = model.vis.global_.offwidth
    max_height = model.vis.global_.offheight
    actual_width = min(resolution[0], max_width)
    actual_height = min(resolution[1], max_height)

    if (actual_width, actual_height) != resolution:
        logger.warning(
            "%s: Requested resolution %dx%d exceeds model's offscreen framebuffer "
            "(%dx%d). Clamping to %dx%d. To use higher resolutions, set "
            '<visual><global offwidth="..." offheight="..."/> in your model XML.',
            context,
            resolution[0], resolution[1],
            max_width, max_height,
            actual_width, actual_height,
        )
        return (actual_width, actual_height)
    return resolution


def _pad_to_macro_block(frame: np.ndarray, macro_block_size: int = 16) -> np.ndarray:
    """Pad frame dimensions to be divisible by macro_block_size.

    Args:
        frame: Image array (H, W, C).
        macro_block_size: Block size for codec compatibility.

    Returns:
        Padded image array with dimensions divisible by macro_block_size.
    """
    h, w = frame.shape[:2]
    new_h = ((h + macro_block_size - 1) // macro_block_size) * macro_block_size
    new_w = ((w + macro_block_size - 1) // macro_block_size) * macro_block_size

    if new_h == h and new_w == w:
        return frame

    # Create padded frame with white background
    if frame.ndim == 3:
        padded = np.full((new_h, new_w, frame.shape[2]), 255, dtype=frame.dtype)
        padded[:h, :w, :] = frame
    else:
        padded = np.full((new_h, new_w), 255, dtype=frame.dtype)
        padded[:h, :w] = frame

    return padded


def _stitch_frames_horizontal(frames: List[np.ndarray]) -> np.ndarray:
    """Stitch frames horizontally with height matching.

    Args:
        frames: List of image arrays (H, W, C).

    Returns:
        Combined image array.
    """
    if not frames:
        return np.array([])

    max_height = max(f.shape[0] for f in frames)
    padded: List[np.ndarray] = []
    for f in frames:
        if f.shape[0] < max_height:
            pad_height = max_height - f.shape[0]
            pad = np.full(
                (pad_height, f.shape[1], f.shape[2]),
                255,
                dtype=f.dtype,
            )
            f = np.vstack([f, pad])
        padded.append(f)

    return np.hstack(padded)


def _stitch_frames_vertical(frames: List[np.ndarray]) -> np.ndarray:
    """Stitch frames vertically with width matching.

    Args:
        frames: List of image arrays (H, W, C).

    Returns:
        Combined image array.
    """
    if not frames:
        return np.array([])

    max_width = max(f.shape[1] for f in frames)
    padded: List[np.ndarray] = []
    for f in frames:
        if f.shape[1] < max_width:
            pad_width = max_width - f.shape[1]
            pad = np.full(
                (f.shape[0], pad_width, f.shape[2]),
                255,
                dtype=f.dtype,
            )
            f = np.hstack([f, pad])
        padded.append(f)

    return np.vstack(padded)


def _stitch_frames_grid(
    frames: List[np.ndarray],
    cols: Optional[int] = None,
    background: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Stitch frames in a grid layout.

    Args:
        frames: List of image arrays (H, W, C).
        cols: Number of columns. None for auto (sqrt).
        background: Background color (R, G, B).

    Returns:
        Combined image array in grid layout.
    """
    if not frames:
        return np.array([])

    n = len(frames)
    if cols is None:
        cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))

    # Find max dimensions
    max_h = max(f.shape[0] for f in frames)
    max_w = max(f.shape[1] for f in frames)
    channels = frames[0].shape[2] if frames[0].ndim == 3 else 1

    # Create output grid
    grid_h = rows * max_h
    grid_w = cols * max_w
    if channels > 1:
        grid = np.full((grid_h, grid_w, channels), background, dtype=frames[0].dtype)
    else:
        grid = np.full((grid_h, grid_w), background[0], dtype=frames[0].dtype)

    # Place frames in grid
    for idx, frame in enumerate(frames):
        row = idx // cols
        col = idx % cols
        y = row * max_h
        x = col * max_w
        fh, fw = frame.shape[:2]
        if frame.ndim == 3:
            grid[y : y + fh, x : x + fw, :] = frame
        else:
            grid[y : y + fh, x : x + fw] = frame

    return grid


def _process_qt_events() -> None:
    """Process pending Qt events to prevent UI freeze."""
    try:
        from qtpy.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            app.processEvents()
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# FastVisualViewer: High-performance viewer for pure visual playback
# ---------------------------------------------------------------------------


class FastVisualViewer:
    """Lightweight GLFW-based viewer for pure visual playback.

    Bypasses MuJoCo's passive viewer data copy overhead by rendering directly
    from pre-populated mjData visual transforms using mjv_updateScene().

    This viewer achieves zero MuJoCo computation overhead when used with
    pure_visual mode, where all visual transforms (xpos, xmat, geom_xpos,
    geom_xmat, flexvert_xpos, etc.) are directly assigned from recording.

    Features:
        - Direct mjv_updateScene() calls (no data copy)
        - Full mouse camera controls (rotate, pan, zoom)
        - Keyboard handling via KeyHandler integration
        - Efficient OpenGL rendering via GLFW

    Performance:
        - No mjModel/mjData copy on each frame (unlike passive viewer sync())
        - No mj_forward() calls
        - Only mjv_updateScene() + mjr_render() per frame

    Attributes:
        model: MuJoCo model.
        data: MuJoCo data (with visual transforms pre-populated).
        is_running: Whether the viewer window is open.
        cam: MuJoCo camera (mjvCamera).
        opt: MuJoCo visualization options (mjvOption).

    Example:
        viewer = FastVisualViewer(model, data, width=1280, height=720)
        while viewer.is_running():
            # Populate data.xpos, data.geom_xpos, etc. from recording
            restore_visual_state(data, frame)
            viewer.render()
            viewer.poll_events()
        viewer.close()
    """

    # Mouse button constants
    _BUTTON_LEFT = 0
    _BUTTON_RIGHT = 1
    _BUTTON_MIDDLE = 2

    def __init__(
        self,
        model: "mujoco.MjModel",
        data: "mujoco.MjData",
        width: int = 1280,
        height: int = 720,
        title: str = "MuJoCo Playback",
        key_callback: Optional[Callable[[int], None]] = None,
        tendon_scale: float = 1.0,
    ) -> None:
        """Initialize fast visual viewer.

        Args:
            model: MuJoCo model.
            data: MuJoCo data (visual transforms will be read from here).
            width: Window width in pixels.
            height: Window height in pixels.
            title: Window title.
            key_callback: Optional callback for key events. Called with keycode.
            tendon_scale: Scale factor for tendon width visualization.
                Values > 1.0 make tendons thicker (more visible).
                Default 1.0 uses model's original tendon widths.

        Raises:
            RuntimeError: If GLFW initialization fails (e.g., no display).
        """
        import glfw
        import mujoco

        self.model = model
        self.data = data
        self._key_callback = key_callback
        self._is_running = True
        self._original_tendon_width: Optional[np.ndarray] = None

        # Scale tendon widths if requested (for better visibility)
        if tendon_scale != 1.0 and model.ntendon > 0:
            self._original_tendon_width = model.tendon_width.copy()
            model.tendon_width[:] *= tendon_scale

        # Initialize GLFW
        if not glfw.init():
            raise RuntimeError(
                "Failed to initialize GLFW. Ensure a display is available."
            )

        # Create window with OpenGL context
        glfw.window_hint(glfw.SAMPLES, 4)  # 4x MSAA
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        self._window = glfw.create_window(width, height, title, None, None)
        if not self._window:
            glfw.terminate()
            raise RuntimeError("Failed to create GLFW window.")

        glfw.make_context_current(self._window)
        glfw.swap_interval(1)  # V-sync

        # Initialize MuJoCo visualization structures
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self._pert = mujoco.MjvPerturb()
        self._scn = mujoco.MjvScene(model, maxgeom=10000)
        self._con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

        mujoco.mjv_defaultCamera(self.cam)
        mujoco.mjv_defaultOption(self.opt)
        mujoco.mjv_defaultPerturb(self._pert)

        # Mouse state for camera control
        self._last_mouse_x = 0.0
        self._last_mouse_y = 0.0
        self._button_left = False
        self._button_right = False
        self._button_middle = False

        # Set up GLFW callbacks
        glfw.set_window_close_callback(self._window, self._close_callback)
        glfw.set_key_callback(self._window, self._key_callback_wrapper)
        glfw.set_cursor_pos_callback(self._window, self._mouse_move_callback)
        glfw.set_mouse_button_callback(self._window, self._mouse_button_callback)
        glfw.set_scroll_callback(self._window, self._scroll_callback)
        glfw.set_framebuffer_size_callback(
            self._window, self._framebuffer_size_callback
        )

        # Store initial framebuffer size
        self._fb_width, self._fb_height = glfw.get_framebuffer_size(self._window)

    @property
    def is_running(self) -> bool:
        """Whether the viewer window is open."""
        return self._is_running and not self._should_close()

    @property
    def scene(self) -> "mujoco.MjvScene":
        """Access to the MuJoCo scene for custom geometry injection."""
        return self._scn

    def _should_close(self) -> bool:
        """Check if window should close."""
        import glfw

        return bool(glfw.window_should_close(self._window))

    def render(
        self,
        scene_callback: Optional[Callable[["mujoco.MjvScene"], None]] = None,
    ) -> None:
        """Render current frame from mjData visual transforms.

        Calls mjv_updateScene() to read visual data from mjData, then
        mjr_render() to display. This is the zero-computation path -
        no mj_* functions are called, only visualization.

        Args:
            scene_callback: Optional callback invoked after mjv_updateScene()
                but before mjr_render(). Use this to inject custom geometry
                (e.g., trajectory lines) into the scene.
        """
        import mujoco

        # Update scene from current mjData (reads xpos, xmat, geom_xpos, etc.)
        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self.opt,
            self._pert,
            self.cam,
            mujoco.mjtCatBit.mjCAT_ALL,
            self._scn,
        )

        # Invoke scene callback for custom geometry injection
        if scene_callback is not None:
            scene_callback(self._scn)

        # Get current viewport
        viewport = mujoco.MjrRect(0, 0, self._fb_width, self._fb_height)

        # Render to screen
        mujoco.mjr_render(viewport, self._scn, self._con)

        # Swap buffers
        import glfw

        glfw.swap_buffers(self._window)

    def poll_events(self) -> None:
        """Process pending window events."""
        import glfw

        glfw.poll_events()

    def close(self) -> None:
        """Close viewer and release resources."""
        import glfw

        if not self._is_running:
            return

        self._is_running = False

        # Restore original tendon widths if we scaled them
        if self._original_tendon_width is not None:
            self.model.tendon_width[:] = self._original_tendon_width
            self._original_tendon_width = None

        # MjrContext and MjvScene are automatically freed by Python GC
        # when their Python objects are deleted. We just need to make
        # context not current before destroying window.
        try:
            glfw.make_context_current(None)
        except Exception:
            pass

        # Destroy window and terminate GLFW
        try:
            glfw.destroy_window(self._window)
        except Exception:
            pass

    def __enter__(self) -> "FastVisualViewer":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - close viewer."""
        self.close()

    # -----------------------------------------------------------------------
    # GLFW Callbacks
    # -----------------------------------------------------------------------

    def _close_callback(self, window) -> None:
        """Handle window close request."""
        self._is_running = False

    def _key_callback_wrapper(self, window, key, scancode, action, mods) -> None:
        """Handle keyboard events."""
        import glfw

        if action == glfw.PRESS or action == glfw.REPEAT:
            # ESC to close
            if key == glfw.KEY_ESCAPE:
                self._is_running = False
                return

            # Forward to user callback if provided
            if self._key_callback is not None:
                # Map GLFW key to character code for compatibility with KeyHandler
                if key < 256:
                    self._key_callback(key)
                else:
                    # Map special keys
                    key_map = {
                        glfw.KEY_SPACE: ord(" "),
                        glfw.KEY_RIGHT: 262,  # Keep as-is for arrow keys
                        glfw.KEY_LEFT: 263,
                        glfw.KEY_UP: 265,
                        glfw.KEY_DOWN: 264,
                    }
                    mapped = key_map.get(key, key)
                    self._key_callback(mapped)

    def _mouse_move_callback(self, window, xpos: float, ypos: float) -> None:
        """Handle mouse movement for camera control."""
        import mujoco

        # Calculate delta from last position
        dx = xpos - self._last_mouse_x
        dy = ypos - self._last_mouse_y
        self._last_mouse_x = xpos
        self._last_mouse_y = ypos

        # Get window size for normalization
        import glfw

        width, height = glfw.get_window_size(window)
        if width == 0 or height == 0:
            return

        # Determine action based on button state
        if self._button_left:
            if self._button_right:
                # Left + Right: Pan
                action = mujoco.mjtMouse.mjMOUSE_MOVE_H
            else:
                # Left only: Rotate
                action = mujoco.mjtMouse.mjMOUSE_ROTATE_H
        elif self._button_right:
            # Right only: Zoom
            action = mujoco.mjtMouse.mjMOUSE_ZOOM
        elif self._button_middle:
            # Middle: Pan
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H
        else:
            return

        # Apply camera movement
        mujoco.mjv_moveCamera(
            self.model,
            action,
            dx / height,
            dy / height,
            self._scn,
            self.cam,
        )

    def _mouse_button_callback(
        self, window, button: int, action: int, mods: int
    ) -> None:
        """Handle mouse button press/release."""
        import glfw

        pressed = action == glfw.PRESS

        if button == glfw.MOUSE_BUTTON_LEFT:
            self._button_left = pressed
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            self._button_right = pressed
        elif button == glfw.MOUSE_BUTTON_MIDDLE:
            self._button_middle = pressed

        # Update cursor position on button press
        if pressed:
            self._last_mouse_x, self._last_mouse_y = glfw.get_cursor_pos(window)

    def _scroll_callback(self, window, xoffset: float, yoffset: float) -> None:
        """Handle scroll wheel for zoom."""
        import mujoco

        # Zoom in/out
        mujoco.mjv_moveCamera(
            self.model,
            mujoco.mjtMouse.mjMOUSE_ZOOM,
            0,
            -0.05 * yoffset,
            self._scn,
            self.cam,
        )

    def _framebuffer_size_callback(self, window, width: int, height: int) -> None:
        """Handle framebuffer resize."""
        self._fb_width = width
        self._fb_height = height


class SyncedSimulation:
    """Live simulation with synchronized metric visualization.

    Runs MuJoCo simulation while displaying real-time metric updates
    in synchronized PyVista windows. Visualization rate is decoupled
    from physics rate for efficiency.

    Supports video recording during simulation via run(record_path=...)
    or manual start_recording()/stop_recording() control.

    Attributes:
        model: MuJoCo model.
        data: MuJoCo data.
        flex_data: FlexcompData for deformable mesh access.
        metric_viewer: MetricViewer managing visualization windows.
        key_handler: KeyHandler for keyboard controls.

    Keyboard Controls:
        SPACE: Toggle pause
        RIGHT/LEFT: Step forward/backward (when paused)
        +/-: Increase/decrease speed display
        R: Reset
        Q: Quit

    Example:
        model = mujoco.MjModel.from_xml_path("model.xml")
        data = mujoco.MjData(model)
        flex_data = FlexcompData.from_name(model, data, "my_flex")

        sim = SyncedSimulation(model, data, flex_data)
        sim.add_metric(FlexcompDisplacementMetric(flex_data))
        sim.add_metric(ElementStrainMetric(flex_data))

        # Run with automatic recording
        sim.run(viz_fps=30, record_path="simulation.mp4")

        # Or manual recording control
        sim.start_recording("output.mp4", fps=30)
        sim.run(viz_fps=30)
        sim.stop_recording()
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        flex_data: Optional[FlexcompData] = None,
        viewer_title: str = "MuJoCo Simulation",
    ) -> None:
        """Initialize synchronized simulation.

        Args:
            model: MuJoCo model.
            data: MuJoCo data.
            flex_data: FlexcompData for deformable mesh. Optional if
                metrics don't require it.
            viewer_title: Title for MuJoCo viewer window.
        """
        self.model = model
        self.data = data
        self.flex_data = flex_data
        self._viewer_title = viewer_title

        # Create components
        self.key_handler = KeyHandler()
        self.metric_viewer = MetricViewer()
        self._frame_pacer = FramePacer()
        self._qt_pacer = FramePacer()  # Rate-limit Qt event processing

        # MuJoCo viewer (created on run)
        self._viewer: Optional[Any] = None
        self._step_callback: Optional[Callable[[], None]] = None

        # Recording state
        self._recorder: Optional[VideoRecorder] = None

    def add_metric(
        self,
        metric: VisualizableMetric,
        title: Optional[str] = None,
        cmap: str = "viridis",
        clim: Optional[tuple[float, float]] = None,
        scalar_bar_title: Optional[str] = None,
        **metric_kwargs,
    ) -> None:
        """Add a metric for synchronized visualization.

        Args:
            metric: VisualizableMetric instance.
            title: Window title.
            cmap: Colormap name.
            clim: Fixed color limits, or None for auto.
            scalar_bar_title: Custom title for scalar bar. Units NOT auto-appended.
            **metric_kwargs: Additional keyword arguments passed to
                metric.get_scalar_field() (e.g., force_type for ContactForceMetric).
        """
        self.metric_viewer.add_metric(
            metric, title=title, cmap=cmap, clim=clim, scalar_bar_title=scalar_bar_title, **metric_kwargs
        )

    def set_step_callback(self, callback: Callable[[], None]) -> None:
        """Set callback to run after each simulation step.

        Args:
            callback: Function called after mj_step.
        """
        self._step_callback = callback

    def start_recording(
        self,
        output_path: Union[str, Path],
        fps: int = 30,
        resolution: tuple[int, int] = (640, 480),
        layout: Optional[VideoLayout] = None,
        metric_names: Optional[List[str]] = None,
        realtime_factor: float = 1.0,
    ) -> None:
        """Start recording video during simulation.

        Call before run() or during an active run loop.

        Args:
            output_path: Output video path (.mp4, .gif). For 'separate' layout,
                this is the base path and metric names are appended.
            fps: Recording frame rate (frames per second in the output video).
            resolution: MuJoCo render resolution (width, height). Must not
                exceed model's offscreen framebuffer size (default 640x480).
                For larger resolutions, set <visual><global offwidth="..." offheight="..."/>
                in your model XML.
            layout: Video layout configuration. Defaults to horizontal stitching.
                Use VideoLayout(mode='separate') for separate files,
                VideoLayout(mode='grid', grid_cols=2) for grid layout.
            metric_names: Names for metric videos in 'separate' mode.
                Defaults to metric field names.
            realtime_factor: Ratio of video time to simulation time.
                - 1.0 (default): Realtime - 1 second of video = 1 second of simulation.
                - 2.0: Fast-forward - 1 second of video = 2 seconds of simulation.
                - 0.5: Slow-motion - 1 second of video = 0.5 seconds of simulation.

        Example:
            # Record at realtime (1s video = 1s sim)
            sim.start_recording("realtime.mp4", fps=30, realtime_factor=1.0)

            # Record at 2x speed (1s video = 2s sim)
            sim.start_recording("fast.mp4", fps=30, realtime_factor=2.0)

            # Record in slow motion (1s video = 0.25s sim)
            sim.start_recording("slowmo.mp4", fps=60, realtime_factor=0.25)
        """
        import imageio
        import mujoco

        if self._recorder is not None and self._recorder.is_recording:
            self.stop_recording()

        output_path = Path(output_path)
        layout = layout or VideoLayout()

        # Clamp resolution to model's offscreen framebuffer limits
        resolution = _clamp_resolution_to_framebuffer(
            self.model, resolution, "start_recording"
        )

        # Create renderer
        renderer = mujoco.Renderer(
            self.model, height=resolution[1], width=resolution[0]
        )

        # Create writers based on layout mode
        writers: dict[str, Any] = {}

        if layout.mode == "separate":
            # Create separate writer for MuJoCo view
            mujoco_path = (
                output_path.parent / f"{output_path.stem}_mujoco{output_path.suffix}"
            )
            writers["mujoco"] = imageio.get_writer(
                str(mujoco_path),
                fps=fps,
                format="FFMPEG" if output_path.suffix == ".mp4" else None,
                macro_block_size=1,  # Avoid resizing warning
            )

            # Create separate writers for each metric
            for i, window in enumerate(self.metric_viewer.windows):
                name = (
                    metric_names[i]
                    if metric_names and i < len(metric_names)
                    else window.field_name.replace(" ", "_").replace("/", "_")
                )
                metric_path = (
                    output_path.parent
                    / f"{output_path.stem}_{name}{output_path.suffix}"
                )
                writers[f"metric_{i}"] = imageio.get_writer(
                    str(metric_path),
                    fps=fps,
                    format="FFMPEG" if output_path.suffix == ".mp4" else None,
                    macro_block_size=1,
                )
        else:
            # Single combined writer
            writers["combined"] = imageio.get_writer(
                str(output_path),
                fps=fps,
                format="FFMPEG" if output_path.suffix == ".mp4" else None,
                macro_block_size=1,  # Avoid resizing warning
            )

        self._recorder = VideoRecorder(
            writers=writers,
            renderer=renderer,
            output_path=output_path,
            fps=fps,
            resolution=resolution,
            layout=layout,
            realtime_factor=realtime_factor,
            last_capture_sim_time=-1.0,
            is_recording=True,
        )

    def stop_recording(self) -> Optional[Path]:
        """Stop recording and finalize video.

        Returns:
            Path to recorded video, or None if not recording.
        """
        if self._recorder is None:
            return None

        output_path = self._recorder.output_path
        self._recorder.close()
        self._recorder = None
        return output_path

    @property
    def is_recording(self) -> bool:
        """Whether currently recording video."""
        return self._recorder is not None and self._recorder.is_recording

    def _capture_frame(self, sim_time: Optional[float] = None) -> None:
        """Capture and write current frame to video.

        Args:
            sim_time: Current simulation time. If provided, uses time-based
                frame capture (for realtime_factor). If None, captures unconditionally.
        """
        if self._recorder is None or not self._recorder.is_recording:
            return

        # Check if we should capture based on simulation time
        if sim_time is not None:
            if not self._recorder.should_capture(sim_time):
                return
            self._recorder.mark_captured(sim_time)

        # Capture MuJoCo render
        self._recorder.renderer.update_scene(self.data)
        mujoco_frame = self._recorder.renderer.render()

        # Capture metric screenshots
        metric_frames: List[np.ndarray] = []
        for window in self.metric_viewer.windows:
            img = window.plotter.screenshot(return_img=True)
            metric_frames.append(img)

        layout = self._recorder.layout

        if layout.mode == "separate":
            # Write to separate files
            self._recorder.writers["mujoco"].append_data(
                _pad_to_macro_block(mujoco_frame)
            )
            for i, frame in enumerate(metric_frames):
                key = f"metric_{i}"
                if key in self._recorder.writers:
                    self._recorder.writers[key].append_data(_pad_to_macro_block(frame))
        else:
            # Combine frames based on layout mode
            all_frames = [mujoco_frame] + metric_frames

            if layout.mode == "vertical":
                combined = _stitch_frames_vertical(all_frames)
            elif layout.mode == "grid":
                combined = _stitch_frames_grid(
                    all_frames,
                    cols=layout.grid_cols,
                    background=layout.background_color,
                )
            else:  # horizontal (default)
                combined = _stitch_frames_horizontal(all_frames)

            if combined.size > 0:
                # Pad to avoid FFMPEG warning
                combined = _pad_to_macro_block(combined)
                self._recorder.writers["combined"].append_data(combined)

    def run(
        self,
        config: Optional[SimulationConfig] = None,
        *,
        viz_fps: float = 30.0,
        max_steps: Optional[int] = None,
        record_path: Optional[Union[str, Path]] = None,
        record_fps: int = 30,
        record_resolution: tuple[int, int] = (640, 480),
        record_layout: Optional[VideoLayout] = None,
        record_realtime_factor: float = 1.0,
    ) -> None:
        """Run simulation with synchronized visualization.

        Simulation runs at model timestep rate, visualization updates
        at viz_fps rate. Exits when viewer is closed or max_steps reached.

        Can be called with a SimulationConfig object or individual kwargs.
        If config is provided, kwargs are ignored (with deprecation warning
        if both are specified).

        Args:
            config: SimulationConfig object with all settings. If provided,
                other kwargs are ignored.
            viz_fps: Visualization update rate in frames per second.
            max_steps: Maximum simulation steps, or None for unlimited.
            record_path: If provided, automatically record video to this path.
            record_fps: Recording frame rate (if recording).
            record_resolution: Recording resolution (if recording).
            record_layout: Video layout configuration (if recording).
                Use VideoLayout(mode='separate') for separate files,
                VideoLayout(mode='grid', grid_cols=2) for grid layout,
                VideoLayout(mode='vertical') for vertical stacking.
            record_realtime_factor: Ratio of video time to simulation time.
                - 1.0 (default): Realtime - 1 second of video = 1 second of simulation.
                - 2.0: Fast-forward - 1 second of video shows 2 seconds of simulation.
                - 0.5: Slow-motion - 1 second of video shows 0.5 seconds of simulation.

        Example:
            # Using SimulationConfig (recommended)
            config = SimulationConfig(
                max_duration=10.0,
                record_path="simulation.mp4",
                record_resolution=(1280, 720),
            )
            sim.run(config)

            # Using kwargs (backward compatible)
            sim.run(record_path="realtime.mp4", record_realtime_factor=1.0)

            # Record 10 seconds of simulation as 5 seconds of video (2x speed)
            sim.run(record_path="fast.mp4", record_realtime_factor=2.0)
        """
        import warnings

        import mujoco
        import mujoco.viewer

        # Handle config vs kwargs
        if config is not None:
            # Check if kwargs were also provided (deprecation warning)
            kwargs_provided = (
                viz_fps != 30.0
                or max_steps is not None
                or record_path is not None
                or record_fps != 30
                or record_resolution != (640, 480)
                or record_layout is not None
                or record_realtime_factor != 1.0
            )
            if kwargs_provided:
                warnings.warn(
                    "Both config and kwargs provided to run(). "
                    "Using config; kwargs are ignored. "
                    "Use config only for clarity.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            # Use config values
            viz_fps = config.viz_fps
            max_steps = config.max_steps
            record_path = config.record_path
            record_fps = config.record_fps
            record_resolution = config.record_resolution
            record_layout = config.record_layout
            record_realtime_factor = config.record_realtime_factor
            max_duration = config.max_duration
        else:
            max_duration = None

        # Start recording if path provided
        if record_path is not None:
            self.start_recording(
                record_path,
                fps=record_fps,
                resolution=record_resolution,
                layout=record_layout,
                realtime_factor=record_realtime_factor,
            )

        # Create passive viewer with key callback
        with mujoco.viewer.launch_passive(
            self.model,
            self.data,
            key_callback=self.key_handler.handle,
        ) as viewer:
            self._viewer = viewer
            self._frame_pacer.reset()

            step_count = 0
            state = self.key_handler.state
            timestep = self.model.opt.timestep

            while viewer.is_running():
                # Check quit request
                if state.quit_requested:
                    break

                # Check max steps
                if max_steps is not None and step_count >= max_steps:
                    break

                # Check max duration
                sim_time = step_count * timestep
                if max_duration is not None and sim_time >= max_duration:
                    break

                # Handle pause
                if not state.paused:
                    # Run simulation step
                    mujoco.mj_step(self.model, self.data)
                    step_count += 1

                    # Run step callback
                    if self._step_callback is not None:
                        self._step_callback()

                # Handle step requests (when paused)
                steps = self.key_handler.clear_step_request()
                if steps != 0 and state.paused:
                    for _ in range(abs(steps)):
                        mujoco.mj_step(self.model, self.data)
                        step_count += 1
                        if self._step_callback is not None:
                            self._step_callback()

                # Sync MuJoCo viewer
                viewer.sync()

                # Process Qt events at reduced rate (~30 Hz) to prevent CPU spinning
                if self._qt_pacer.should_update(30.0):
                    _process_qt_events()

                # Update metric visualization at reduced rate
                if self._frame_pacer.should_update(viz_fps):
                    self.metric_viewer.update()

                # Capture frame if recording (based on simulation time)
                if self.is_recording:
                    self._capture_frame(sim_time)

                # Pace loop to prevent CPU spinning (target 60+ Hz)
                self._frame_pacer.pace(max(60.0, viz_fps))

        # Stop recording if active
        self.stop_recording()

        # Cleanup
        self.metric_viewer.close()

    def close(self) -> None:
        """Close viewer and metric windows."""
        self.stop_recording()
        self.metric_viewer.close()


class SyncedPlayback:
    """Replay recorded states with synchronized metric visualization.

    Loads states from StateReader and displays them through MuJoCo
    viewer while updating metric visualizations. Supports variable
    playback speed and frame stepping.

    Replay Modes:
        Three replay modes are available, ordered from fastest to most compatible:

        1. Pure Visual Mode (pure_visual=True):
           - Skips ALL mj_* calls (including mj_kinematics)
           - Directly assigns all visual transforms from recording
           - Requires recording with FULL_REPLAY_COMPONENTS (includes xpos, xmat,
             geom_xpos, geom_xmat, site_xpos, site_xmat, cam_xpos, cam_xmat, etc.)
           - Fastest mode - pure data display with zero computation
           - Falls back to fast_replay if visual components missing

        2. Fast Replay Mode (fast_replay=True, default):
           - Calls mj_kinematics (stage 2 only) for body/geom/site positions
           - Directly assigns stored computed quantities (flexvert_xpos, qacc, etc.)
           - Requires FULL_REPLAY_COMPONENTS or EVALUATION_COMPONENTS
           - Good balance of speed and compatibility
           - Falls back to recompute mode if components missing

        3. Recompute Mode (fast_replay=False):
           - Calls mj_fwdKinematics (stages 2-5) which recomputes:
             kinematics (2), COM (3), camlight (2), flex (4), tendon (5)
           - Most compatible but slowest, especially for flex-heavy models
           - Works with any recording that has qpos/qvel

    Metric Compatibility Table:
        The following table shows which metrics work with each mode and which
        components they require from FULL_REPLAY_COMPONENTS:

        | Metric Category        | Required Components        | Pure Visual | Fast Replay |
        |------------------------|----------------------------|-------------|-------------|
        | Deformation metrics    | flexvert_xpos              | ✅ Full     | ✅ Full     |
        | Kinematic metrics      | qpos, site_xpos            | ✅ Full     | ✅ Full     |
        | Actuation force        | actuator_force             | ✅ Full     | ✅ Full     |
        | Actuation power        | actuator_force,            | ✅ Full     | ✅ Full     |
        |                        | actuator_velocity          |             |             |
        | Contact force          | full_contacts, efc_force   | ✅ Full     | ✅ Full     |
        | Pressure distribution  | full_contacts, efc_force   | ✅ Full     | ✅ Full     |
        | Constraint violation   | efc_pos                    | ✅ Full     | ✅ Full     |
        | Stability metrics      | qpos, qvel, ncon           | ✅ Full     | ✅ Full     |

        Note: FlexcompData instances used by metrics should be created with
        skip_forward=True during replay to prevent redundant mj_fwdKinematics
        calls. SyncedPlayback already restores flexvert_xpos from the recording.

    Video Export:
        Videos are exported at a fixed frame rate independent of how fast
        the original simulation ran. Use the `speed` parameter in export_video()
        to adjust playback speed. For more flexible post-processing, use ffmpeg:
            ffmpeg -i input.mp4 -filter:v "setpts=0.5*PTS" -an output.mp4  # 2x

    Attributes:
        model: MuJoCo model.
        data: MuJoCo data.
        flex_data: FlexcompData for deformable mesh access.
        reader: StateReader for recorded states.
        metric_viewer: MetricViewer managing visualization windows.
        key_handler: KeyHandler for keyboard controls.
        fast_replay: Whether fast replay mode is enabled.
        pure_visual: Whether pure visual mode is enabled (fastest).

    Example:
        reader = StateReader.load("recording.npz")

        # Pure visual mode (fastest) - zero MuJoCo computation
        playback = SyncedPlayback(model, data, flex_data, reader, pure_visual=True)
        playback.run(base_fps=30)

        # Fast replay (default) - uses stored computed quantities
        playback = SyncedPlayback(model, data, flex_data, reader)
        playback.add_metric(ElementStressMetric(flex_data))
        playback.run(base_fps=30)

        # Force recomputation mode
        playback = SyncedPlayback(model, data, flex_data, reader, fast_replay=False)
        playback.run()

        # Export at 2x speed
        playback.export_video("fast.mp4", speed=2.0)

        reader.close()
    """

    # Components required for pure visual mode (skip ALL mj_* calls)
    PURE_VISUAL_REQUIRED_COMPONENTS = {
        "xpos",  # Body positions
        "xmat",  # Body orientations
        "geom_xpos",  # Geom positions
        "geom_xmat",  # Geom orientations
    }

    # Additional visual components that enhance pure visual mode
    PURE_VISUAL_OPTIONAL_COMPONENTS = {
        "xquat",  # Body quaternions
        "xipos",  # Body COM positions
        "ximat",  # Body inertia orientations
        "xanchor",  # Joint anchor positions
        "xaxis",  # Joint axes
        "site_xpos",  # Site positions (also in DEFAULT_COMPONENTS)
        "site_xmat",  # Site orientations
        "cam_xpos",  # Camera positions
        "cam_xmat",  # Camera orientations
        "light_xpos",  # Light positions
        "light_xdir",  # Light directions
        "subtree_com",  # Subtree COM positions
        "flexvert_xpos",  # Flex vertex positions (also in DEFAULT_COMPONENTS)
        "ten_length",  # Tendon lengths
        "wrap_xpos",  # Tendon wrap points
    }

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        flex_data: Optional[FlexcompData],
        reader: StateReader,
        viewer_title: str = "MuJoCo Playback",
        fast_replay: bool = True,
        pure_visual: bool = True,
        metric_background: tuple[float, float, float] = (1.0, 1.0, 1.0),
        metric_window_size: tuple[int, int] = (600, 500),
        metric_text_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        font_scale: float = 1.0,
    ) -> None:
        """Initialize synchronized playback.

        Args:
            model: MuJoCo model (must match recording).
            data: MuJoCo data.
            flex_data: FlexcompData for deformable mesh.
            reader: StateReader with recorded states.
            viewer_title: Title for MuJoCo viewer window.
            fast_replay: If True (default), use fast replay mode that directly
                restores stored computed quantities (flexvert_xpos, site_xpos,
                qacc, etc.) without MuJoCo recomputation. Requires recording
                to include these components. Falls back to recompute mode if
                model dimensions don't match stored arrays.
            pure_visual: If True (default), use pure visual mode that skips ALL
                mj_* calls and directly assigns visual transforms from recording.
                Requires recording with FULL_REPLAY_COMPONENTS (xpos, xmat,
                geom_xpos, etc.). Falls back to fast_replay if visual components
                missing. This is the fastest mode for viewing recorded simulations.
            metric_background: Background color for metric windows (R, G, B) 0-1.
            metric_window_size: Size of metric windows (width, height) in pixels.
            metric_text_color: Text color for metric scalar bars (R, G, B) 0-1.
            font_scale: Scale factor for scalar bar fonts (1.0 = default, >1 = larger).
        """
        self.model = model
        self.data = data
        self.flex_data = flex_data
        self.reader = reader
        self._viewer_title = viewer_title
        self._metric_text_color = metric_text_color

        # Validate and configure replay modes
        self._pure_visual = pure_visual
        self._pure_visual_validated = False
        self._fast_replay = fast_replay
        self._fast_replay_validated = False

        # Pure visual mode takes precedence if enabled
        if pure_visual:
            self._validate_pure_visual()
        elif fast_replay:
            self._validate_fast_replay()

        # Create components with shared state
        self._playback_state = PlaybackState(max_frames=reader.num_frames)
        self.key_handler = KeyHandler(state=self._playback_state)
        self.metric_viewer = MetricViewer(
            background=metric_background,
            window_size=metric_window_size,
            scalar_bar_text_color=self._metric_text_color,
            font_scale=font_scale,
        )

        # Calculate recording FPS from timestep (default 30 if no timestep)
        recording_fps = 1.0 / reader.timestep if reader.timestep else 30.0
        self._rate_pacer = VariableRatePacer(recording_fps=recording_fps)
        self._frame_pacer = FramePacer()
        self._qt_pacer = FramePacer()  # Rate-limit Qt event processing
        self._last_metric_frame: int = -1  # Track frame for metric update optimization

        self._viewer: Optional[Any] = None
        self._controller: Optional[PlaybackController] = None
        self._export_font_scale = font_scale  # Track font scale for exports

        # Trajectory visualization (disabled by default)
        self._trajectory_visualizer: Optional[TrajectoryVisualizer] = None

    def enable_trajectory_visualization(
        self,
        config: Optional[TrajectoryConfig] = None,
        tracking_site: Optional[str] = None,
        compute_ik_achievable: bool = False,
        fk_model_path: Optional[str] = None,
        reference_path: Optional[str] = None,
    ) -> bool:
        """Enable trajectory visualization overlay.

        Creates a TrajectoryVisualizer from the current StateReader to show
        reference (target) and actual (recorded) trajectory paths in the viewer.

        Args:
            config: TrajectoryConfig with visualization settings (colors, trail length,
                line width, etc.). Uses defaults if None.
            tracking_site: Override tracking site name. If None, uses site from
                recording metadata ('tracking_site' key). Falls back to 'chin_tracker'.
            compute_ik_achievable: If True, compute IK-achievable reference trajectory
                instead of showing raw targets. Uses IK parameters from recording
                metadata. May be slow as IK is computed for all frames.
            fk_model_path: Optional path to a different model to use for forward
                kinematics when computing IK-achievable trajectory. Useful when
                simulation model differs from reference model (e.g., with exoskeleton).
                Only used when compute_ik_achievable is True.
            reference_path: Optional path to pre-computed reference H5 file with
                IK-solved joint positions. If provided, loads positions from file
                instead of re-computing IK (much faster). Only used when
                compute_ik_achievable is True.

        Returns:
            True if trajectory visualization was enabled, False if required data
            is missing from recording (target_site_positions, site_xpos).

        Note:
            Must be called before run() for visualization to appear.
        """
        config = config or TrajectoryConfig()

        if compute_ik_achievable:
            visualizer = TrajectoryVisualizer.from_reader_with_ik_achievable(
                self.reader,
                self.model,
                self.data,
                config=config,
                tracking_site=tracking_site,
                fk_model_path=fk_model_path,
                reference_path=reference_path,
            )
        else:
            visualizer = TrajectoryVisualizer.from_reader(
                self.reader,
                self.model,
                config=config,
                tracking_site=tracking_site,
            )

        if visualizer is None:
            logger.warning(
                "Could not enable trajectory visualization: "
                "missing target_site_positions or site_xpos in recording"
            )
            return False

        self._trajectory_visualizer = visualizer
        logger.info(
            "Trajectory visualization enabled: trail_length=%d, reference_subsample=%d",
            config.trail_length,
            config.reference_subsample,
        )
        return True

    @classmethod
    def from_recording_path(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        flex_data: Optional[FlexcompData],
        recording_path: Union[str, Path],
        base_fps: float = 30.0,
        preload_frames: bool = True,
        async_load: bool = True,
        **kwargs,
    ) -> tuple["SyncedPlayback", StateReader]:
        """Create SyncedPlayback from a recording file path.

        Convenience factory method that handles async loading with progress,
        sparse frame preloading for display FPS, and StateReader lifecycle.

        Args:
            model: MuJoCo model (must match recording).
            data: MuJoCo data.
            flex_data: FlexcompData for deformable mesh.
            recording_path: Path to NPZ recording file.
            base_fps: Target display FPS for preloading frames.
            preload_frames: If True, preload only frames needed for display FPS.
            async_load: If True, use async loading with progress bar.
            **kwargs: Additional arguments passed to SyncedPlayback constructor.

        Returns:
            Tuple of (SyncedPlayback instance, StateReader).
            Caller is responsible for closing the reader when done.

        Example:
            playback, reader = SyncedPlayback.from_recording_path(
                model, data, flex_data, "recording.npz", base_fps=30
            )
            playback.run(base_fps=30)
            reader.close()
        """
        from exoforge_evaluation.core.state_reader import AsyncStateLoader, StateReader

        recording_path = Path(recording_path)

        # Load reader (async with progress or sync)
        if async_load:
            loader = AsyncStateLoader.load_async(recording_path)
            loader.wait()
            reader = loader.get_reader()
        else:
            reader = StateReader.load(recording_path)

        # Preload sparse frames for target display FPS
        if preload_frames:
            display_indices = reader.compute_display_indices(base_fps)
            logger.info(
                f"Preloading {len(display_indices)} frames for {base_fps} fps "
                f"(from {reader.num_frames} total)"
            )
            reader.preload_frames(display_indices)

        # Create playback instance
        playback = cls(model, data, flex_data, reader, **kwargs)

        return playback, reader

    def add_metric(
        self,
        metric: VisualizableMetric,
        title: Optional[str] = None,
        cmap: str = "coolwarm",
        clim: Optional[tuple[float, float]] = None,
        scalar_bar_title: Optional[str] = None,
        **metric_kwargs,
    ) -> None:
        """Add a metric for synchronized visualization.

        Args:
            metric: VisualizableMetric instance.
            title: Window title.
            cmap: Colormap name.
            clim: Fixed color limits, or None for auto.
            scalar_bar_title: Custom title for scalar bar. Units NOT auto-appended.
            **metric_kwargs: Additional keyword arguments passed to
                metric.get_scalar_field() (e.g., force_type for ContactForceMetric).
        """
        self.metric_viewer.add_metric(
            metric, title=title, cmap=cmap, clim=clim, scalar_bar_title=scalar_bar_title, **metric_kwargs
        )

    def _validate_fast_replay(self) -> None:
        """Validate that fast replay is possible with current model/recording.

        Checks that stored array dimensions match model dimensions.
        Disables fast replay and logs warning if mismatch detected.

        Also checks for new variable-length components (actuator_velocity,
        efc_force, efc_pos, full_contacts) and logs info if missing.
        """
        if self._fast_replay_validated:
            return

        # Get a sample frame to check dimensions
        if self.reader.num_frames == 0:
            self._fast_replay = False
            logger.warning("Fast replay disabled: no frames in recording")
            self._fast_replay_validated = True
            return

        sample = self.reader.get_frame(0)
        mismatches: list[str] = []
        missing_optional: list[str] = []

        # Check flexvert_xpos dimensions
        if "flexvert_xpos" in sample:
            stored_shape = sample["flexvert_xpos"].shape
            expected_shape = (self.model.nflexvert, 3)
            if stored_shape != expected_shape:
                mismatches.append(
                    f"flexvert_xpos: stored {stored_shape} vs model {expected_shape}"
                )

        # Check site_xpos dimensions
        if "site_xpos" in sample:
            stored_shape = sample["site_xpos"].shape
            expected_shape = (self.model.nsite, 3)
            if stored_shape != expected_shape:
                mismatches.append(
                    f"site_xpos: stored {stored_shape} vs model {expected_shape}"
                )

        # Check qacc dimensions
        if "qacc" in sample:
            stored_len = len(sample["qacc"])
            if stored_len != self.model.nv:
                mismatches.append(
                    f"qacc: stored length {stored_len} vs model nv={self.model.nv}"
                )

        # Check actuator_force dimensions
        if "actuator_force" in sample:
            stored_len = len(sample["actuator_force"])
            if stored_len != self.model.nu:
                mismatches.append(
                    f"actuator_force: stored length {stored_len} vs model nu={self.model.nu}"
                )

        # Check actuator_velocity dimensions (new component)
        if "actuator_velocity" in sample:
            stored_len = len(sample["actuator_velocity"])
            if stored_len != self.model.nu:
                mismatches.append(
                    f"actuator_velocity: stored length {stored_len} vs model nu={self.model.nu}"
                )
        elif self.model.nu > 0:
            missing_optional.append("actuator_velocity (needed by ActuatorPowerMetric)")

        # Check for optional variable-length components
        if "efc_force" not in self.reader.components:
            missing_optional.append("efc_force (needed by contact force metrics)")
        if "efc_pos" not in self.reader.components:
            missing_optional.append("efc_pos (needed by ConstraintViolationMetric)")
        if "full_contacts" not in self.reader.components:
            missing_optional.append("full_contacts (needed by ContactForceMetric)")

        if mismatches:
            self._fast_replay = False
            logger.warning(
                "Fast replay disabled due to dimension mismatches:\n  %s\n"
                "Falling back to mj_fwdKinematics recomputation.",
                "\n  ".join(mismatches),
            )

        if missing_optional:
            logger.info(
                "Optional fast replay components not in recording:\n  %s\n"
                "Some metrics may trigger recomputation or be unavailable.",
                "\n  ".join(missing_optional),
            )

        self._fast_replay_validated = True

    def _validate_pure_visual(self) -> None:
        """Validate that pure visual mode is possible with current recording.

        Checks for required visual components (xpos, xmat, geom_xpos, geom_xmat).
        Falls back to fast_replay with warning if any required components are missing.
        """
        if self._pure_visual_validated:
            return

        # Get a sample frame to check available components
        if self.reader.num_frames == 0:
            self._pure_visual = False
            logger.warning("Pure visual mode disabled: no frames in recording")
            self._pure_visual_validated = True
            return

        sample = self.reader.get_frame(0)
        missing_required: list[str] = []
        missing_optional: list[str] = []

        # Check required visual components
        for comp in self.PURE_VISUAL_REQUIRED_COMPONENTS:
            if comp not in sample:
                missing_required.append(comp)
            else:
                # Also validate dimensions match model
                stored_shape = sample[comp].shape
                if comp == "xpos":
                    expected = (self.model.nbody, 3)
                elif comp == "xmat":
                    expected = (self.model.nbody, 9)
                elif comp == "geom_xpos":
                    expected = (self.model.ngeom, 3)
                elif comp == "geom_xmat":
                    expected = (self.model.ngeom, 9)
                else:
                    continue
                if stored_shape != expected:
                    missing_required.append(
                        f"{comp} (shape mismatch: {stored_shape} vs {expected})"
                    )

        # Check optional visual components
        for comp in self.PURE_VISUAL_OPTIONAL_COMPONENTS:
            if comp not in sample:
                missing_optional.append(comp)

        if missing_required:
            self._pure_visual = False
            logger.warning(
                "Pure visual mode disabled: missing required components:\n  %s\n"
                "Falling back to fast_replay mode.",
                "\n  ".join(missing_required),
            )
            # Validate fast_replay as fallback
            self._validate_fast_replay()
        else:
            logger.info("Pure visual mode enabled: skipping ALL MuJoCo computation.")
            if missing_optional:
                logger.debug(
                    "Optional pure visual components not in recording:\n  %s",
                    "\n  ".join(missing_optional),
                )

        self._pure_visual_validated = True

    @property
    def fast_replay(self) -> bool:
        """Whether fast replay mode is enabled."""
        return self._fast_replay

    @property
    def pure_visual(self) -> bool:
        """Whether pure visual mode is enabled (zero MuJoCo computation)."""
        return self._pure_visual

    def _restore_state(
        self,
        frame_idx: int,
        fast_replay: Optional[bool] = None,
        pure_visual: Optional[bool] = None,
    ) -> None:
        """Restore MuJoCo state from recorded frame.

        Args:
            frame_idx: Frame index to restore.
            fast_replay: Override fast replay setting. If None, uses instance setting.
            pure_visual: Override pure visual setting. If None, uses instance setting.
                Pure visual mode takes precedence over fast_replay.

        Three replay modes (from fastest to most compatible):

        Pure Visual Mode (ZERO MuJoCo computation):
            - Directly assigns stored visual transforms
            - Skips ALL mj_* calls including mj_kinematics
            - Required components: xpos, xmat, geom_xpos, geom_xmat
            - Optional: flexvert_xpos, site_xpos, site_xmat, cam_xpos, cam_xmat, etc.
            - Best for: playback-only visualization, very large models

        Fast Replay Mode (mj_kinematics + direct assignment):
            - Calls mj_kinematics (stage 2 only) for body/geom/site positions
            - Directly assigns stored computed quantities:
              * flexvert_xpos: skip stage 4 (mj_flex) - major savings
              * site_xpos: redundant with mj_kinematics but stored for safety
              * qacc: skip stages 21-22 (mj_fwdAcceleration, mj_fwdConstraint)
              * actuator_force, qfrc_actuator: skip stage 20 (mj_fwdActuation)
              * qfrc_bias: skip stage 18 (mj_rne)
              * sensordata: skip stages 12, 16, 23

        Recompute Mode (mj_fwdKinematics):
            - Calls mj_fwdKinematics (stages 2-5) which recomputes:
              kinematics (2), COM (3), camlight (2), flex (4), tendon (5)
            - Most compatible but slower, especially for flex-heavy models

        MuJoCo Pipeline Reference (26 stages total):
            See state_extractor.py docstring for full pipeline breakdown.
        """
        import mujoco

        state = self.reader.get_frame(frame_idx)
        use_pure_visual = pure_visual if pure_visual is not None else self._pure_visual
        use_fast = fast_replay if fast_replay is not None else self._fast_replay

        # Restore input state (these are never overwritten by forward functions)
        if "qpos" in state:
            self.data.qpos[:] = state["qpos"]
        if "qvel" in state:
            self.data.qvel[:] = state["qvel"]
        if "act" in state:
            self.data.act[:] = state["act"]
        if "ctrl" in state:
            self.data.ctrl[:] = state["ctrl"]
        if "xfrc_applied" in state:
            self.data.xfrc_applied[:] = state["xfrc_applied"]

        if use_pure_visual:
            # Pure visual path: ZERO MuJoCo computation
            # Directly assign all visual transforms from recording.
            # The viewer's sync() will call mjv_updateScene() which reads
            # directly from these mjData fields (xpos, xmat, geom_xpos, etc.)
            # without requiring any mj_* computation functions.

            # Required body transforms (for rendering)
            if "xpos" in state and self.model.nbody > 0:
                self.data.xpos[:] = state["xpos"]
            if "xmat" in state and self.model.nbody > 0:
                self.data.xmat[:] = state["xmat"]

            # Required geom transforms (for rendering)
            if "geom_xpos" in state and self.model.ngeom > 0:
                self.data.geom_xpos[:] = state["geom_xpos"]
            if "geom_xmat" in state and self.model.ngeom > 0:
                self.data.geom_xmat[:] = state["geom_xmat"]

            # Optional body transforms
            if "xquat" in state and self.model.nbody > 0:
                self.data.xquat[:] = state["xquat"]
            if "xipos" in state and self.model.nbody > 0:
                self.data.xipos[:] = state["xipos"]
            if "ximat" in state and self.model.nbody > 0:
                self.data.ximat[:] = state["ximat"]

            # Joint/DOF transforms
            if "xanchor" in state and self.model.njnt > 0:
                self.data.xanchor[:] = state["xanchor"]
            if "xaxis" in state and self.model.njnt > 0:
                self.data.xaxis[:] = state["xaxis"]

            # Flex vertices (major savings for flexcomp models)
            if "flexvert_xpos" in state and self.model.nflexvert > 0:
                self.data.flexvert_xpos[:] = state["flexvert_xpos"]

            # Site transforms
            if "site_xpos" in state and self.model.nsite > 0:
                self.data.site_xpos[:] = state["site_xpos"]
            if "site_xmat" in state and self.model.nsite > 0:
                self.data.site_xmat[:] = state["site_xmat"]

            # Camera transforms
            if "cam_xpos" in state and self.model.ncam > 0:
                self.data.cam_xpos[:] = state["cam_xpos"]
            if "cam_xmat" in state and self.model.ncam > 0:
                self.data.cam_xmat[:] = state["cam_xmat"]

            # Light transforms
            if "light_xpos" in state and self.model.nlight > 0:
                self.data.light_xpos[:] = state["light_xpos"]
            if "light_xdir" in state and self.model.nlight > 0:
                self.data.light_xdir[:] = state["light_xdir"]

            # Subtree center of mass
            if "subtree_com" in state and self.model.nbody > 0:
                self.data.subtree_com[:] = state["subtree_com"]

            # Tendon state
            if "ten_length" in state and self.model.ntendon > 0:
                self.data.ten_length[:] = state["ten_length"]

            # Wrap state (variable length, handle carefully)
            if "ten_wrapadr" in state and self.model.ntendon > 0:
                self.data.ten_wrapadr[:] = state["ten_wrapadr"]
            if "ten_wrapnum" in state and self.model.ntendon > 0:
                self.data.ten_wrapnum[:] = state["ten_wrapnum"]
            if "wrap_xpos" in state and self.model.nwrap > 0:
                nwrap = min(len(state["wrap_xpos"]), self.model.nwrap)
                if nwrap > 0:
                    self.data.wrap_xpos[:nwrap] = state["wrap_xpos"][:nwrap]

            # Also restore computed quantities for metrics (if available)
            if "qacc" in state:
                self.data.qacc[:] = state["qacc"]
            if "actuator_force" in state and self.model.nu > 0:
                self.data.actuator_force[:] = state["actuator_force"]
            if "actuator_velocity" in state and self.model.nu > 0:
                self.data.actuator_velocity[:] = state["actuator_velocity"]
            if "qfrc_actuator" in state:
                self.data.qfrc_actuator[:] = state["qfrc_actuator"]
            if "qfrc_bias" in state:
                self.data.qfrc_bias[:] = state["qfrc_bias"]
            if "sensordata" in state and self.model.nsensordata > 0:
                self.data.sensordata[:] = state["sensordata"]

            # Variable-length constraint/contact state
            if "efc_force" in state:
                nefc = len(state["efc_force"])
                if nefc > 0 and nefc <= len(self.data.efc_force):
                    self.data.efc_force[:nefc] = state["efc_force"]
            if "efc_pos" in state:
                nefc = len(state["efc_pos"])
                if nefc > 0 and nefc <= len(self.data.efc_pos):
                    self.data.efc_pos[:nefc] = state["efc_pos"]

        elif use_fast:
            # Fast path: mj_kinematics (stage 2 only) + direct assignment
            # This computes body/geom/site xpos/xmat but NOT flex vertices
            mujoco.mj_kinematics(self.model, self.data)

            # Directly restore computed quantities from recording
            # These skip stages 3-5 (COM, flex, tendon) and stages 18-22 (forces)
            if "flexvert_xpos" in state and self.model.nflexvert > 0:
                self.data.flexvert_xpos[:] = state["flexvert_xpos"]
            if "site_xpos" in state and self.model.nsite > 0:
                self.data.site_xpos[:] = state["site_xpos"]
            if "qacc" in state:
                self.data.qacc[:] = state["qacc"]
            if "actuator_force" in state and self.model.nu > 0:
                self.data.actuator_force[:] = state["actuator_force"]
            if "actuator_velocity" in state and self.model.nu > 0:
                self.data.actuator_velocity[:] = state["actuator_velocity"]
            if "qfrc_actuator" in state:
                self.data.qfrc_actuator[:] = state["qfrc_actuator"]
            if "qfrc_bias" in state:
                self.data.qfrc_bias[:] = state["qfrc_bias"]
            if "sensordata" in state and self.model.nsensordata > 0:
                self.data.sensordata[:] = state["sensordata"]

            # Restore variable-length constraint/contact state
            # Note: data.ncon and data.nefc are read-only, but the arrays are writable
            # The ncon/nefc values stored indicate the valid portion of efc_* arrays
            if "efc_force" in state:
                nefc = len(state["efc_force"])
                if nefc > 0 and nefc <= len(self.data.efc_force):
                    self.data.efc_force[:nefc] = state["efc_force"]
            if "efc_pos" in state:
                nefc = len(state["efc_pos"])
                if nefc > 0 and nefc <= len(self.data.efc_pos):
                    self.data.efc_pos[:nefc] = state["efc_pos"]

            # Note: full_contacts is a structured array for metrics to use directly
            # It doesn't get restored to data.contact[] since that's read-only
            # Metrics should access state["full_contacts"] from the reader instead
        else:
            # Recompute path: mj_fwdKinematics (stages 2-5)
            # This recomputes kinematics + COM + camlight + flex + tendon
            mujoco.mj_fwdKinematics(self.model, self.data)

    def run(
        self,
        base_fps: float = 30.0,
        viz_fps: float = 30.0,
        loop: bool = False,
        fast_replay: Optional[bool] = None,
        pure_visual: Optional[bool] = None,
        show_controller: bool = True,
        tendon_scale: float = 2.0,
        viewer: str = "auto",
    ) -> None:
        """Run playback with synchronized visualization.

        Args:
            base_fps: Base playback rate (recording FPS).
            viz_fps: Visualization update rate.
            loop: Whether to loop playback.
            fast_replay: Override fast replay setting. If None, uses instance
                setting. True uses mj_kinematics + direct assignment (fast),
                False uses mj_fwdKinematics (recompute).
            pure_visual: Override pure visual setting. If None, uses instance
                setting. True skips ALL MuJoCo computation (fastest, requires
                visual components in recording). Takes precedence over fast_replay.
            show_controller: Whether to show the playback controller widget
                with timeline slider, transport buttons, and export options.
            tendon_scale: Scale factor for tendon width visualization.
                Values > 1.0 make tendons thicker (more visible).
                Useful when tendons are hidden inside soft tissue meshes.
            viewer: Viewer type to use. Options:
                - 'auto': Use FastVisualViewer if pure_visual, else passive viewer.
                - 'fast': Force FastVisualViewer (custom GLFW-based).
                - 'passive': Force MuJoCo passive viewer.
        """
        # Determine replay mode for this run
        use_pure_visual = pure_visual if pure_visual is not None else self._pure_visual
        use_fast = fast_replay if fast_replay is not None else self._fast_replay

        state = self._playback_state
        state.frame_index = 0

        # Create playback controller if requested
        self._controller: Optional[PlaybackController] = None
        if show_controller:
            from qtpy.QtWidgets import QApplication

            # Ensure Qt app exists
            app = QApplication.instance()
            if app is None:
                app = QApplication([])

            timestep = self.reader._timestep
            ExportConfig, PlaybackController, ScreenshotConfig = _load_playback_controller()
            self._controller = PlaybackController(
                state=state,
                timestep=timestep,
                max_frames=self.reader.num_frames,
            )
            self._controller.export_requested.connect(self._handle_export_request)
            self._controller.screenshot_requested.connect(self._handle_screenshot_request)
            self._controller.colormap_changed.connect(self._handle_colormap_change)
            self._controller.per_metric_colormap_changed.connect(self._handle_per_metric_colormap_change)
            self._controller.clim_changed.connect(self._handle_clim_change)
            self._controller.auto_clim_changed.connect(self._handle_auto_clim_change)
            self._controller.background_changed.connect(self._handle_background_change)
            self._controller.text_color_changed.connect(self._handle_text_color_change)
            self._controller.font_scale_changed.connect(self._handle_font_scale_change)
            self._controller.save_view_requested.connect(self._handle_save_view)
            self._controller.load_view_requested.connect(self._handle_load_view)
            self._controller.sync_views_requested.connect(self._handle_sync_views)
            self._controller.trajectory_settings_changed.connect(
                self._handle_trajectory_settings_change
            )
            # Populate metric titles with default colormaps and clims
            self._controller.set_metric_titles(
                self.metric_viewer.get_metric_titles(),
                default_colormaps=[w.cmap for w in self.metric_viewer.windows],
                default_clims=self.metric_viewer.get_clim_settings(),
            )
            # Initialize trajectory settings from current state
            if self._trajectory_visualizer is not None:
                cfg = self._trajectory_visualizer.config
                self._controller.set_trajectory_settings(
                    enabled=cfg.enabled,
                    show_reference=cfg.show_reference,
                    show_actual=cfg.show_actual,
                    show_actual_complete=cfg.show_actual_complete,
                    show_markers=cfg.show_markers,
                    trail_length=cfg.trail_length,
                    reference_subsample=cfg.reference_subsample,
                    line_width=cfg.line_width,
                    marker_size=cfg.marker_size,
                )
            self._controller.show()
            self._controller.position_bottom_center()

        # Select viewer based on viewer parameter
        if viewer == "auto":
            use_fast_viewer = use_pure_visual
        elif viewer == "fast":
            use_fast_viewer = True
        else:  # "passive"
            use_fast_viewer = False

        if use_fast_viewer:
            self._run_with_fast_visual_viewer(
                state, base_fps, viz_fps, loop, use_fast, use_pure_visual, self._controller,
                tendon_scale=tendon_scale,
            )
        else:
            self._run_with_passive_viewer(
                state, base_fps, viz_fps, loop, use_fast, use_pure_visual, self._controller
            )

        # Cleanup
        if self._controller is not None:
            self._controller.close()
        self.metric_viewer.close()

    def _run_with_fast_visual_viewer(
        self,
        state: PlaybackState,
        base_fps: float,
        viz_fps: float,
        loop: bool,
        use_fast: bool,
        use_pure_visual: bool,
        controller: Optional[PlaybackController],
        tendon_scale: float = 1.0,
    ) -> None:
        """Run playback using FastVisualViewer (zero MuJoCo computation).

        Uses custom GLFW-based viewer that calls mjv_updateScene() directly
        on pre-populated mjData visual transforms, bypassing all data copy
        overhead of the passive viewer.
        """
        try:
            viewer = FastVisualViewer(
                self.model,
                self.data,
                width=1280,
                height=720,
                title=self._viewer_title,
                key_callback=self.key_handler.handle,
                tendon_scale=tendon_scale,
            )
        except RuntimeError as e:
            logger.warning(
                "Failed to create FastVisualViewer: %s. "
                "Falling back to passive viewer with sync(state_only=True).",
                e,
            )
            self._run_with_passive_viewer(
                state, base_fps, viz_fps, loop, use_fast, use_pure_visual, controller
            )
            return

        self._viewer = viewer
        self._rate_pacer.reset()
        self._frame_pacer.reset()

        # Restore initial frame
        self._restore_state(0, fast_replay=use_fast, pure_visual=use_pure_visual)

        try:
            while viewer.is_running and not self.metric_viewer.any_window_closed:
                # Check quit request
                if state.quit_requested:
                    break

                # Check if controller window was closed
                if controller is not None:
                    try:
                        if not controller.isVisible():
                            break
                    except RuntimeError:
                        break  # Widget was deleted

                # Handle reset request
                if self.key_handler.clear_reset_request():
                    state.frame_index = 0
                    self._restore_state(
                        0, fast_replay=use_fast, pure_visual=use_pure_visual
                    )
                    self._rate_pacer.reset()

                # Handle step requests (when paused)
                steps = self.key_handler.clear_step_request()
                if steps != 0:
                    for _ in range(abs(steps)):
                        if steps > 0:
                            if not state.advance_frame():
                                if loop:
                                    state.frame_index = 0
                        else:
                            state.retreat_frame()
                    self._restore_state(
                        state.frame_index,
                        fast_replay=use_fast,
                        pure_visual=use_pure_visual,
                    )

                # Advance frame based on playback speed (when not paused)
                if not state.paused:
                    self._rate_pacer.speed = state.speed
                    frames_to_advance = self._rate_pacer.get_frame_advance(base_fps)
                    if frames_to_advance > 0:
                        # Advance by calculated frame skip for real-time playback
                        for _ in range(frames_to_advance):
                            if not state.advance_frame():
                                if loop:
                                    state.frame_index = 0
                                else:
                                    state.paused = True
                                break
                        self._restore_state(
                            state.frame_index,
                            fast_replay=use_fast,
                            pure_visual=use_pure_visual,
                        )

                # Create trajectory render callback if enabled
                def _trajectory_callback(scn: "mujoco.MjvScene") -> None:
                    if self._trajectory_visualizer is not None:
                        self._trajectory_visualizer.render_to_scene(
                            scn, state.frame_index
                        )

                # Render (calls mjv_updateScene + trajectory + mjr_render)
                viewer.render(scene_callback=_trajectory_callback)

                # Poll window events
                viewer.poll_events()

                # Process Qt events at reduced rate (~30 Hz) to prevent CPU spinning
                if self._qt_pacer.should_update(30.0):
                    _process_qt_events()

                # Update metric visualization at reduced rate (only if frame changed)
                if (
                    self._frame_pacer.should_update(viz_fps)
                    and state.frame_index != self._last_metric_frame
                ):
                    self.metric_viewer.update()
                    self._last_metric_frame = state.frame_index

                # Pace loop to prevent CPU spinning (target 60+ Hz)
                self._frame_pacer.pace(max(60.0, viz_fps))
        finally:
            viewer.close()

    def _run_with_passive_viewer(
        self,
        state: PlaybackState,
        base_fps: float,
        viz_fps: float,
        loop: bool,
        use_fast: bool,
        use_pure_visual: bool,
        controller: Optional[PlaybackController],
    ) -> None:
        """Run playback using MuJoCo passive viewer.

        Uses sync(state_only=True) for fast_replay mode to minimize data copy
        overhead. Falls back to sync() for full recompute mode.

        Note:
            Trajectory visualization uses viewer._user_scn which is merged
            with the main scene by the passive viewer.
        """
        import mujoco.viewer

        # Determine sync mode: state_only=True avoids full data copy
        # but still calls mj_forward(). Use it for fast_replay where we've
        # already restored most computed quantities.
        use_state_only_sync = use_fast and not use_pure_visual

        with mujoco.viewer.launch_passive(
            self.model,
            self.data,
            key_callback=self.key_handler.handle,
        ) as viewer:
            self._viewer = viewer
            self._rate_pacer.reset()
            self._frame_pacer.reset()

            # Configure user scene for trajectory visualization
            if self._trajectory_visualizer is not None:
                viewer._user_scn.maxgeom = 10000

            # Restore initial frame
            self._restore_state(0, fast_replay=use_fast, pure_visual=use_pure_visual)

            while viewer.is_running() and not self.metric_viewer.any_window_closed:
                # Check quit request
                if state.quit_requested:
                    break

                # Check if controller window was closed
                if controller is not None:
                    try:
                        if not controller.isVisible():
                            break
                    except RuntimeError:
                        break  # Widget was deleted

                # Handle reset request
                if self.key_handler.clear_reset_request():
                    state.frame_index = 0
                    self._restore_state(
                        0, fast_replay=use_fast, pure_visual=use_pure_visual
                    )
                    self._rate_pacer.reset()

                # Handle step requests (when paused)
                steps = self.key_handler.clear_step_request()
                if steps != 0:
                    for _ in range(abs(steps)):
                        if steps > 0:
                            if not state.advance_frame():
                                if loop:
                                    state.frame_index = 0
                        else:
                            state.retreat_frame()
                    self._restore_state(
                        state.frame_index,
                        fast_replay=use_fast,
                        pure_visual=use_pure_visual,
                    )

                # Advance frame based on playback speed (when not paused)
                if not state.paused:
                    self._rate_pacer.speed = state.speed
                    frames_to_advance = self._rate_pacer.get_frame_advance(base_fps)
                    if frames_to_advance > 0:
                        # Advance by calculated frame skip for real-time playback
                        for _ in range(frames_to_advance):
                            if not state.advance_frame():
                                if loop:
                                    state.frame_index = 0
                                else:
                                    state.paused = True
                                break
                        self._restore_state(
                            state.frame_index,
                            fast_replay=use_fast,
                            pure_visual=use_pure_visual,
                        )

                # Render trajectory to user scene (before sync)
                if self._trajectory_visualizer is not None:
                    viewer._user_scn.ngeom = 0  # Clear previous trajectory geoms
                    self._trajectory_visualizer.render_to_user_scene(
                        viewer._user_scn, state.frame_index
                    )

                # Sync MuJoCo viewer
                # state_only=True: faster sync, only copies integration state
                # + calls mj_forward(). Skips full mjData copy.
                if use_state_only_sync:
                    viewer.sync(state_only=True)
                else:
                    viewer.sync()

                # Process Qt events at reduced rate (~30 Hz) to prevent CPU spinning
                if self._qt_pacer.should_update(30.0):
                    _process_qt_events()

                # Update metric visualization at reduced rate (only if frame changed)
                if (
                    self._frame_pacer.should_update(viz_fps)
                    and state.frame_index != self._last_metric_frame
                ):
                    self.metric_viewer.update()
                    self._last_metric_frame = state.frame_index

                # Pace loop to prevent CPU spinning (target 60+ Hz)
                self._frame_pacer.pace(max(60.0, viz_fps))

    def export_video(
        self,
        output_path: Union[str, Path],
        fps: int = 30,
        resolution: tuple[int, int] = (640, 480),
        speed: float = 1.0,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        layout: Optional[VideoLayout] = None,
        fast_replay: Optional[bool] = None,
        pure_visual: Optional[bool] = None,
        progress_callback: Optional[Callable[[float], None]] = None,
        camera: Optional[Union[int, str, "mujoco.MjvCamera"]] = None,
    ) -> None:
        """Export playback as video with all metric panels.

        Video timing is calculated based on recording FPS, output FPS, and speed:
        - Recording at 1000Hz, output at 30fps, speed=1.0: every ~33rd frame
        - Recording at 1000Hz, output at 30fps, speed=2.0: every ~66th frame

        Args:
            output_path: Output video path (.mp4, .gif). For 'separate' layout,
                this is the base path and metric names are appended.
            fps: Output video frame rate.
            resolution: MuJoCo render resolution (width, height).
            speed: Playback speed multiplier. Values > 1.0 result in faster
                playback (more simulation time per video second), values < 1.0
                result in slower playback.
            start_frame: First frame to export (0-indexed).
            end_frame: Last frame to export (exclusive). None for all frames.
            layout: Video layout configuration.
                Use VideoLayout(mode='separate') for separate files,
                VideoLayout(mode='grid', grid_cols=2) for grid layout,
                VideoLayout(mode='vertical') for vertical stacking.
            fast_replay: Override fast replay setting. If None, uses instance
                setting. True uses mj_kinematics + direct assignment (fast),
                False uses mj_fwdKinematics (recompute).
            pure_visual: Override pure visual setting. If None, uses instance
                setting. True skips ALL MuJoCo computation (fastest).
            progress_callback: Optional callback called with progress (0.0 to 1.0)
                during export. Useful for updating progress bars.
            camera: Camera for rendering. Can be:
                - None: Use current viewer camera if available, else free camera
                - int: Camera ID (-1 for free camera, 0+ for named cameras)
                - str: Camera name from model
                - MjvCamera: Camera struct instance
        """
        import imageio
        import mujoco

        output_path = Path(output_path)
        end_frame = end_frame or self.reader.num_frames
        layout = layout or VideoLayout()

        # Clamp resolution to model's offscreen framebuffer limits
        resolution = _clamp_resolution_to_framebuffer(
            self.model, resolution, "export_video"
        )

        # Determine camera to use
        # If not specified, copy from current viewer camera if available
        export_camera: Optional[mujoco.MjvCamera] = None
        export_options: Optional[mujoco.MjvOption] = None
        if camera is None and self._viewer is not None:
            # Deep copy current viewer camera state
            try:
                viewer_cam = self._viewer.cam
                export_camera = mujoco.MjvCamera()
                export_camera.type = viewer_cam.type
                export_camera.fixedcamid = viewer_cam.fixedcamid
                export_camera.trackbodyid = viewer_cam.trackbodyid
                export_camera.lookat[:] = viewer_cam.lookat
                export_camera.distance = viewer_cam.distance
                export_camera.azimuth = viewer_cam.azimuth
                export_camera.elevation = viewer_cam.elevation
                logger.info("Using current viewer camera for video export")
            except (AttributeError, TypeError):
                export_camera = None
            # Copy visualization options (geom flags, etc.) from viewer
            try:
                viewer_opt = self._viewer.opt
                export_options = mujoco.MjvOption()
                # Copy all visualization flags
                export_options.flags[:] = viewer_opt.flags
                export_options.geomgroup[:] = viewer_opt.geomgroup
                export_options.sitegroup[:] = viewer_opt.sitegroup
                export_options.jointgroup[:] = viewer_opt.jointgroup
                export_options.tendongroup[:] = viewer_opt.tendongroup
                export_options.actuatorgroup[:] = viewer_opt.actuatorgroup
                export_options.skingroup[:] = viewer_opt.skingroup
                export_options.label = viewer_opt.label
                export_options.frame = viewer_opt.frame
                logger.info("Using current viewer visualization options for export")
            except (AttributeError, TypeError):
                export_options = None
        elif isinstance(camera, mujoco.MjvCamera):
            # Deep copy provided camera
            export_camera = mujoco.MjvCamera()
            export_camera.type = camera.type
            export_camera.fixedcamid = camera.fixedcamid
            export_camera.trackbodyid = camera.trackbodyid
            export_camera.lookat[:] = camera.lookat
            export_camera.distance = camera.distance
            export_camera.azimuth = camera.azimuth
            export_camera.elevation = camera.elevation
        elif camera is not None:
            # int or str - pass directly to update_scene
            export_camera = camera  # type: ignore

        # Create MuJoCo renderer
        renderer = mujoco.Renderer(
            self.model, height=resolution[1], width=resolution[0]
        )

        # Create writers based on layout mode
        writers: dict[str, Any] = {}

        if layout.mode == "separate":
            # Create separate writer for MuJoCo view
            mujoco_path = (
                output_path.parent / f"{output_path.stem}_mujoco{output_path.suffix}"
            )
            writers["mujoco"] = imageio.get_writer(
                str(mujoco_path),
                fps=fps,
                format="FFMPEG" if output_path.suffix == ".mp4" else None,
                macro_block_size=1,
            )

            # Create separate writers for each metric
            for i, window in enumerate(self.metric_viewer.windows):
                name = window.field_name.replace(" ", "_").replace("/", "_")
                metric_path = (
                    output_path.parent
                    / f"{output_path.stem}_{name}{output_path.suffix}"
                )
                writers[f"metric_{i}"] = imageio.get_writer(
                    str(metric_path),
                    fps=fps,
                    format="FFMPEG" if output_path.suffix == ".mp4" else None,
                    macro_block_size=1,
                )
        else:
            writers["combined"] = imageio.get_writer(
                str(output_path),
                fps=fps,
                format="FFMPEG" if output_path.suffix == ".mp4" else None,
                macro_block_size=1,
            )

        # Determine replay mode for this export
        use_fast = fast_replay if fast_replay is not None else self._fast_replay
        use_pure_visual = pure_visual if pure_visual is not None else self._pure_visual

        # Save original metric window size, font scale, and edge line width scale
        original_metric_size = self.metric_viewer.get_window_size()
        original_font_scale = self.metric_viewer._font_scale
        original_edge_scale = self.metric_viewer._edge_line_width_scale

        # Set font scale first so resize_windows uses it
        self.metric_viewer._font_scale = self._export_font_scale
        # Resize metric windows to match export resolution for consistent quality
        # (this also scales edge line widths proportionally)
        self.metric_viewer.resize_windows(resolution)
        # Force render on each window to ensure font changes are applied
        for window in self.metric_viewer.windows:
            try:
                window.plotter.render()
            except Exception:
                pass
        logger.info("Resized metric windows to %dx%d for export with font scale %.1f", resolution[0], resolution[1], self._export_font_scale)

        # Hide metric windows during export to prevent visual distraction
        self.metric_viewer.hide_windows()

        try:
            # Calculate frame sampling based on recording FPS, output FPS, and speed
            # recording_fps = 1 / timestep (e.g., 1000 Hz for 0.001s timestep)
            # At speed=1.0, 1 second of video = 1 second of simulation
            # frame_step = how many simulation frames to advance per video frame
            recording_fps = 1.0 / self.reader.timestep if self.reader.timestep else 1000.0
            frame_step = (recording_fps / fps) * speed

            # Calculate total video frames
            sim_frames = end_frame - start_frame
            total_video_frames = int(sim_frames / frame_step) if frame_step > 0 else sim_frames

            logger.info(
                "Exporting video: %d simulation frames → %d video frames "
                "(recording %.1f Hz, output %d fps, speed %.1fx)",
                sim_frames, total_video_frames, recording_fps, fps, speed,
            )

            # Sample simulation frames for video
            accumulated_frame = 0.0
            video_frame_count = 0

            while accumulated_frame < sim_frames:
                sim_frame_idx = start_frame + int(accumulated_frame)

                # Report progress
                progress = accumulated_frame / max(1, sim_frames)
                if progress_callback is not None:
                    progress_callback(progress)

                # Process Qt events every 10 video frames to keep UI responsive
                if video_frame_count % 10 == 0:
                    _process_qt_events()

                # Restore state
                self._restore_state(
                    sim_frame_idx, fast_replay=use_fast, pure_visual=use_pure_visual
                )

                # Update metrics
                self.metric_viewer.update()

                # Capture MuJoCo render with camera and visualization options
                if export_camera is not None:
                    renderer.update_scene(
                        self.data, camera=export_camera, scene_option=export_options
                    )
                else:
                    renderer.update_scene(self.data, scene_option=export_options)
                mujoco_frame = renderer.render()

                # Capture metric screenshots
                # Force render() before screenshot() to ensure GPU completes
                # the mesh update before capturing the frame
                metric_frames: List[np.ndarray] = []
                for window in self.metric_viewer.windows:
                    window.plotter.render()  # Sync GPU rendering
                    img = window.plotter.screenshot(return_img=True)
                    metric_frames.append(img)

                # Write frame
                if layout.mode == "separate":
                    writers["mujoco"].append_data(_pad_to_macro_block(mujoco_frame))
                    for i, frame in enumerate(metric_frames):
                        key = f"metric_{i}"
                        if key in writers:
                            writers[key].append_data(_pad_to_macro_block(frame))
                else:
                    # Combine frames based on layout mode
                    all_frames = [mujoco_frame] + metric_frames

                    if layout.mode == "vertical":
                        combined = _stitch_frames_vertical(all_frames)
                    elif layout.mode == "grid":
                        combined = _stitch_frames_grid(
                            all_frames,
                            cols=layout.grid_cols,
                            background=layout.background_color,
                        )
                    else:  # horizontal (default)
                        combined = _stitch_frames_horizontal(all_frames)

                    combined = _pad_to_macro_block(combined)
                    writers["combined"].append_data(combined)

                # Advance to next video frame
                accumulated_frame += frame_step
                video_frame_count += 1

            # Final progress callback
            if progress_callback is not None:
                progress_callback(1.0)

            logger.info("Export complete: %d video frames written", video_frame_count)

        finally:
            for writer in writers.values():
                writer.close()
            renderer.close()
            # Restore font scale and edge scale FIRST, then resize (resize uses these)
            self.metric_viewer._font_scale = original_font_scale
            self.metric_viewer._edge_line_width_scale = original_edge_scale
            self.metric_viewer.resize_windows(original_metric_size)
            self.metric_viewer.show_windows()

    def close(self) -> None:
        """Close viewer and metric windows."""
        self.metric_viewer.close()

    @property
    def current_frame(self) -> int:
        """Current frame index in playback."""
        return self._playback_state.frame_index

    @property
    def num_frames(self) -> int:
        """Total number of frames in recording."""
        return self.reader.num_frames

    @property
    def is_paused(self) -> bool:
        """Whether playback is paused."""
        return self._playback_state.paused

    @property
    def playback_speed(self) -> float:
        """Current playback speed multiplier."""
        return self._playback_state.speed

    def export_screenshot(
        self,
        output_path: Union[str, Path],
        frame_index: Optional[int] = None,
        resolution: tuple[int, int] = (1920, 1080),
        layout: Optional[VideoLayout] = None,
        include_mujoco: bool = True,
        include_metrics: bool = True,
        fast_replay: Optional[bool] = None,
        pure_visual: Optional[bool] = None,
        camera: Optional[Union[int, str, "mujoco.MjvCamera"]] = None,
    ) -> None:
        """Export a single frame as screenshot.

        Args:
            output_path: Output image path (.png, .jpg).
            frame_index: Frame to export, or None for current frame.
            resolution: MuJoCo render resolution (width, height).
            layout: Video layout configuration for combining frames.
            include_mujoco: Whether to include MuJoCo viewer in screenshot.
            include_metrics: Whether to include metric windows in screenshot.
            fast_replay: Override fast replay setting.
            pure_visual: Override pure visual setting for fastest export.
            camera: Camera for rendering. Can be:
                - None: Use current viewer camera if available, else free camera
                - int: Camera ID (-1 for free camera, 0+ for named cameras)
                - str: Camera name from model
                - MjvCamera: Camera struct instance
        """
        import imageio
        import mujoco

        output_path = Path(output_path)
        frame_index = frame_index if frame_index is not None else self.current_frame
        layout = layout or VideoLayout()

        use_fast = fast_replay if fast_replay is not None else self._fast_replay
        use_pure_visual = pure_visual if pure_visual is not None else self._pure_visual

        # Clamp resolution to model's offscreen framebuffer limits
        resolution = _clamp_resolution_to_framebuffer(
            self.model, resolution, "export_screenshot"
        )

        # Determine camera and visualization options to use
        export_camera: Optional[mujoco.MjvCamera] = None
        export_options: Optional[mujoco.MjvOption] = None
        if camera is None and self._viewer is not None:
            try:
                viewer_cam = self._viewer.cam
                export_camera = mujoco.MjvCamera()
                export_camera.type = viewer_cam.type
                export_camera.fixedcamid = viewer_cam.fixedcamid
                export_camera.trackbodyid = viewer_cam.trackbodyid
                export_camera.lookat[:] = viewer_cam.lookat
                export_camera.distance = viewer_cam.distance
                export_camera.azimuth = viewer_cam.azimuth
                export_camera.elevation = viewer_cam.elevation
            except (AttributeError, TypeError):
                export_camera = None
            # Copy visualization options (geom flags, etc.) from viewer
            try:
                viewer_opt = self._viewer.opt
                export_options = mujoco.MjvOption()
                export_options.flags[:] = viewer_opt.flags
                export_options.geomgroup[:] = viewer_opt.geomgroup
                export_options.sitegroup[:] = viewer_opt.sitegroup
                export_options.jointgroup[:] = viewer_opt.jointgroup
                export_options.tendongroup[:] = viewer_opt.tendongroup
                export_options.actuatorgroup[:] = viewer_opt.actuatorgroup
                export_options.skingroup[:] = viewer_opt.skingroup
                export_options.label = viewer_opt.label
                export_options.frame = viewer_opt.frame
            except (AttributeError, TypeError):
                export_options = None
        elif isinstance(camera, mujoco.MjvCamera):
            export_camera = mujoco.MjvCamera()
            export_camera.type = camera.type
            export_camera.fixedcamid = camera.fixedcamid
            export_camera.trackbodyid = camera.trackbodyid
            export_camera.lookat[:] = camera.lookat
            export_camera.distance = camera.distance
            export_camera.azimuth = camera.azimuth
            export_camera.elevation = camera.elevation
        elif camera is not None:
            export_camera = camera  # type: ignore

        # Restore state for target frame
        self._restore_state(
            frame_index, fast_replay=use_fast, pure_visual=use_pure_visual
        )
        
        # Save original metric window size and resize for export if including metrics
        original_metric_size = None
        original_font_scale = None
        original_edge_scale = None
        if include_metrics:
            original_metric_size = self.metric_viewer.get_window_size()
            original_font_scale = self.metric_viewer._font_scale
            original_edge_scale = self.metric_viewer._edge_line_width_scale
            # Set font scale first so resize_windows uses it
            self.metric_viewer._font_scale = self._export_font_scale
            # Resize also scales edge line widths proportionally
            self.metric_viewer.resize_windows(resolution)
            # Force render on each window to ensure font changes are applied
            for window in self.metric_viewer.windows:
                try:
                    window.plotter.render()
                except Exception:
                    pass
        
        self.metric_viewer.update()

        frames: List[np.ndarray] = []

        # Capture MuJoCo render
        if include_mujoco:
            renderer = mujoco.Renderer(
                self.model, height=resolution[1], width=resolution[0]
            )
            try:
                if export_camera is not None:
                    renderer.update_scene(
                        self.data, camera=export_camera, scene_option=export_options
                    )
                else:
                    renderer.update_scene(self.data, scene_option=export_options)
                mujoco_frame = renderer.render()
                frames.append(mujoco_frame)
            finally:
                renderer.close()

        # Capture metric screenshots
        metric_frames: List[np.ndarray] = []
        if include_metrics:
            for window in self.metric_viewer.windows:
                img = window.plotter.screenshot(return_img=True)
                metric_frames.append(img)
            # Restore original scales FIRST, then resize (resize uses these)
            if original_font_scale is not None:
                self.metric_viewer._font_scale = original_font_scale
            if original_edge_scale is not None:
                self.metric_viewer._edge_line_width_scale = original_edge_scale
            if original_metric_size is not None:
                self.metric_viewer.resize_windows(original_metric_size)

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Handle separate mode - save each source as individual file
        if layout.mode == "separate":
            base_path = output_path.with_suffix("")
            suffix = output_path.suffix
            if frames:  # MuJoCo frame
                mujoco_path = Path(f"{base_path}_mujoco{suffix}")
                imageio.imwrite(str(mujoco_path), frames[0])
                logger.info("MuJoCo screenshot saved to %s", mujoco_path)
            for i, metric_frame in enumerate(metric_frames):
                title = self.metric_viewer.windows[i].title or f"metric_{i}"
                # Sanitize title for filename
                safe_title = title.replace(" ", "_").replace("/", "_")
                metric_path = Path(f"{base_path}_{safe_title}{suffix}")
                imageio.imwrite(str(metric_path), metric_frame)
                logger.info("Metric screenshot saved to %s", metric_path)
            return

        # Combine all frames for non-separate modes
        frames.extend(metric_frames)

        if not frames:
            logger.warning("No frames to export - both MuJoCo and metrics disabled")
            return

        # Combine frames based on layout
        if len(frames) == 1:
            combined = frames[0]
        elif layout.mode == "vertical":
            combined = _stitch_frames_vertical(frames)
        elif layout.mode == "grid":
            combined = _stitch_frames_grid(
                frames,
                cols=layout.grid_cols,
                background=layout.background_color,
            )
        else:  # horizontal (default)
            combined = _stitch_frames_horizontal(frames)

        # Save image
        imageio.imwrite(str(output_path), combined)
        logger.info("Screenshot saved to %s", output_path)

    def export_screenshot_sequence(
        self,
        output_template: str,
        frame_indices: Optional[List[int]] = None,
        resolution: tuple[int, int] = (1920, 1080),
        layout: Optional[VideoLayout] = None,
        include_mujoco: bool = True,
        include_metrics: bool = True,
        fast_replay: Optional[bool] = None,
        pure_visual: Optional[bool] = None,
        progress_callback: Optional[Callable[[float], None]] = None,
        camera: Optional[Union[int, str, "mujoco.MjvCamera"]] = None,
    ) -> None:
        """Export multiple frames as screenshot sequence.

        Args:
            output_template: Output path template with {frame} placeholder.
                E.g., "output/frame_{frame:05d}.png"
            frame_indices: List of frame indices to export. None exports all frames.
            resolution: MuJoCo render resolution (width, height).
            layout: Video layout configuration for combining frames.
            include_mujoco: Whether to include MuJoCo viewer in screenshots.
            include_metrics: Whether to include metric windows in screenshots.
            fast_replay: Override fast replay setting.
            pure_visual: Override pure visual setting for fastest export.
            progress_callback: Optional callback called with progress (0.0 to 1.0).
            camera: Camera for rendering. Can be:
                - None: Use current viewer camera if available, else free camera
                - int: Camera ID (-1 for free camera, 0+ for named cameras)
                - str: Camera name from model
                - MjvCamera: Camera struct instance
        """
        import imageio
        import mujoco

        layout = layout or VideoLayout()
        use_fast = fast_replay if fast_replay is not None else self._fast_replay
        use_pure_visual = pure_visual if pure_visual is not None else self._pure_visual

        # Clamp resolution to model's offscreen framebuffer limits
        resolution = _clamp_resolution_to_framebuffer(
            self.model, resolution, "export_screenshot_sequence"
        )

        # Determine camera and visualization options to use
        export_camera: Optional[mujoco.MjvCamera] = None
        export_options: Optional[mujoco.MjvOption] = None
        if camera is None and self._viewer is not None:
            try:
                viewer_cam = self._viewer.cam
                export_camera = mujoco.MjvCamera()
                export_camera.type = viewer_cam.type
                export_camera.fixedcamid = viewer_cam.fixedcamid
                export_camera.trackbodyid = viewer_cam.trackbodyid
                export_camera.lookat[:] = viewer_cam.lookat
                export_camera.distance = viewer_cam.distance
                export_camera.azimuth = viewer_cam.azimuth
                export_camera.elevation = viewer_cam.elevation
            except (AttributeError, TypeError):
                export_camera = None
            # Copy visualization options (geom flags, etc.) from viewer
            try:
                viewer_opt = self._viewer.opt
                export_options = mujoco.MjvOption()
                export_options.flags[:] = viewer_opt.flags
                export_options.geomgroup[:] = viewer_opt.geomgroup
                export_options.sitegroup[:] = viewer_opt.sitegroup
                export_options.jointgroup[:] = viewer_opt.jointgroup
                export_options.tendongroup[:] = viewer_opt.tendongroup
                export_options.actuatorgroup[:] = viewer_opt.actuatorgroup
                export_options.skingroup[:] = viewer_opt.skingroup
                export_options.label = viewer_opt.label
                export_options.frame = viewer_opt.frame
            except (AttributeError, TypeError):
                export_options = None
        elif isinstance(camera, mujoco.MjvCamera):
            export_camera = mujoco.MjvCamera()
            export_camera.type = camera.type
            export_camera.fixedcamid = camera.fixedcamid
            export_camera.trackbodyid = camera.trackbodyid
            export_camera.lookat[:] = camera.lookat
            export_camera.distance = camera.distance
            export_camera.azimuth = camera.azimuth
            export_camera.elevation = camera.elevation
        elif camera is not None:
            export_camera = camera  # type: ignore

        # Default to all frames if not specified
        if frame_indices is None:
            frame_indices = list(range(self.reader.num_frames))

        total_frames = len(frame_indices)

        # Create renderer if needed
        renderer: Optional[Any] = None
        if include_mujoco:
            renderer = mujoco.Renderer(
                self.model, height=resolution[1], width=resolution[0]
            )

        # Save original metric window size and resize for export if including metrics
        original_metric_size = None
        original_font_scale = None
        original_edge_scale = None
        if include_metrics:
            original_metric_size = self.metric_viewer.get_window_size()
            original_font_scale = self.metric_viewer._font_scale
            original_edge_scale = self.metric_viewer._edge_line_width_scale
            # Set font scale first so resize_windows uses it
            self.metric_viewer._font_scale = self._export_font_scale
            # Resize also scales edge line widths proportionally
            self.metric_viewer.resize_windows(resolution)
            # Force render on each window to ensure font changes are applied
            for window in self.metric_viewer.windows:
                try:
                    window.plotter.render()
                except Exception:
                    pass
            logger.info("Resized metric windows to %dx%d for export with font scale %.1f", resolution[0], resolution[1], self._export_font_scale)

        # Hide metric windows during export to prevent visual distraction
        self.metric_viewer.hide_windows()

        try:
            for i, frame_index in enumerate(frame_indices):
                # Report progress
                progress = i / max(1, total_frames)
                if progress_callback is not None:
                    progress_callback(progress)

                # Process Qt events every 10 frames
                if i % 10 == 0:
                    _process_qt_events()

                # Restore state for target frame
                self._restore_state(
                    frame_index, fast_replay=use_fast, pure_visual=use_pure_visual
                )
                self.metric_viewer.update()

                frames: List[np.ndarray] = []

                # Capture MuJoCo render with visualization options
                if renderer is not None:
                    if export_camera is not None:
                        renderer.update_scene(
                            self.data, camera=export_camera, scene_option=export_options
                        )
                    else:
                        renderer.update_scene(self.data, scene_option=export_options)
                    mujoco_frame = renderer.render()
                    frames.append(mujoco_frame)

                # Capture metric screenshots
                metric_frames: List[np.ndarray] = []
                if include_metrics:
                    for window in self.metric_viewer.windows:
                        img = window.plotter.screenshot(return_img=True)
                        metric_frames.append(img)

                # Generate base output path for this frame
                output_path = Path(output_template.format(frame=frame_index))
                output_path.parent.mkdir(parents=True, exist_ok=True)

                # Handle separate mode - save each source as individual file
                if layout.mode == "separate":
                    base_path = output_path.with_suffix("")
                    suffix = output_path.suffix
                    if frames:  # MuJoCo frame
                        mujoco_path = Path(f"{base_path}_mujoco{suffix}")
                        imageio.imwrite(str(mujoco_path), frames[0])
                    for j, metric_frame in enumerate(metric_frames):
                        title = self.metric_viewer.windows[j].title or f"metric_{j}"
                        # Sanitize title for filename
                        safe_title = title.replace(" ", "_").replace("/", "_")
                        metric_path = Path(f"{base_path}_{safe_title}{suffix}")
                        imageio.imwrite(str(metric_path), metric_frame)
                    continue

                # Combine all frames for non-separate modes
                frames.extend(metric_frames)

                if not frames:
                    continue

                # Combine frames based on layout
                if len(frames) == 1:
                    combined = frames[0]
                elif layout.mode == "vertical":
                    combined = _stitch_frames_vertical(frames)
                elif layout.mode == "grid":
                    combined = _stitch_frames_grid(
                        frames,
                        cols=layout.grid_cols,
                        background=layout.background_color,
                    )
                else:  # horizontal (default)
                    combined = _stitch_frames_horizontal(frames)

                # Save image
                imageio.imwrite(str(output_path), combined)

            # Final progress callback
            if progress_callback is not None:
                progress_callback(1.0)

            logger.info(
                "Screenshot sequence saved: %d frames to %s",
                total_frames,
                output_template,
            )

        finally:
            if renderer is not None:
                renderer.close()
            # Restore scales FIRST, then resize (resize uses these)
            if original_font_scale is not None:
                self.metric_viewer._font_scale = original_font_scale
            if original_edge_scale is not None:
                self.metric_viewer._edge_line_width_scale = original_edge_scale
            if original_metric_size is not None:
                self.metric_viewer.resize_windows(original_metric_size)
            self.metric_viewer.show_windows()

    def _handle_export_request(self, config: ExportConfig) -> None:
        """Handle export request from PlaybackController.

        Args:
            config: Export configuration from dialog.
        """
        output_path = str(config.output_path)
        logger.info("Starting video export to: %s", output_path)
        print(f"\n  🎬 Starting video export to: {output_path}", flush=True)

        # Notify controller of export start
        if self._controller is not None:
            self._controller.start_export("video", output_path)

        def progress_with_ui(progress: float) -> None:
            """Update both controller UI and terminal progress."""
            # Update controller progress bar
            if self._controller is not None:
                self._controller.update_export_progress(progress)
            # Terminal progress bar
            bar_width = 40
            filled = int(bar_width * progress)
            bar = "█" * filled + "░" * (bar_width - filled)
            print(f"\r  Exporting: [{bar}] {progress * 100:.1f}%", end="", flush=True)
            # Also call original callback if provided
            if config.progress_callback is not None:
                config.progress_callback(progress)

        layout = VideoLayout(mode=config.layout_mode)
        try:
            self.export_video(
                output_path=config.output_path,
                fps=config.fps,
                resolution=config.resolution,
                speed=config.speed,
                start_frame=config.start_frame,
                end_frame=config.end_frame,
                layout=layout,
                progress_callback=progress_with_ui,
            )
            print()  # Newline after progress bar
            logger.info("Video export complete: %s", output_path)
            print(f"  ✓ Video export complete: {output_path}", flush=True)

            # Notify controller of success
            if self._controller is not None:
                self._controller.finish_export(success=True, message=output_path)
        except Exception as e:
            print()  # Newline after progress bar
            logger.error("Video export failed: %s", e)
            print(f"  ✗ Video export failed: {e}", flush=True)

            # Notify controller of failure
            if self._controller is not None:
                self._controller.finish_export(success=False, message=str(e))

    def _handle_screenshot_request(self, config: ScreenshotConfig) -> None:
        """Handle screenshot request from PlaybackController.

        Args:
            config: Screenshot configuration from dialog.
        """
        layout = VideoLayout(mode=config.layout_mode)

        if config.frame_indices is not None and len(config.frame_indices) == 1:
            # Single screenshot
            output_path = str(config.get_output_path(config.frame_indices[0]))
            logger.info("Saving screenshot to: %s", output_path)
            print(f"\n  📷 Saving screenshot to: {output_path}", flush=True)

            try:
                self.export_screenshot(
                    output_path=config.get_output_path(config.frame_indices[0]),
                    frame_index=config.frame_indices[0],
                    resolution=config.resolution,
                    layout=layout,
                    include_mujoco=config.include_mujoco,
                    include_metrics=config.include_metrics,
                )
                logger.info("Screenshot saved: %s", output_path)
                print(f"  ✓ Screenshot saved: {output_path}", flush=True)
            except Exception as e:
                logger.error("Screenshot failed: %s", e)
                print(f"  ✗ Screenshot failed: {e}", flush=True)
        else:
            # Sequence export
            num_frames = len(config.frame_indices) if config.frame_indices else 0
            logger.info(
                "Starting screenshot sequence export: %d frames to %s",
                num_frames,
                config.output_template,
            )
            print(
                f"\n  📷 Starting screenshot sequence export: {num_frames} frames",
                flush=True,
            )
            print(f"     Output template: {config.output_template}", flush=True)

            # Notify controller of export start
            if self._controller is not None:
                self._controller.start_export("screenshots", config.output_template)

            def progress_with_ui(progress: float) -> None:
                """Update both controller UI and terminal progress."""
                # Update controller progress bar
                if self._controller is not None:
                    self._controller.update_export_progress(progress)
                # Terminal progress bar
                bar_width = 40
                filled = int(bar_width * progress)
                bar = "█" * filled + "░" * (bar_width - filled)
                print(
                    f"\r  Exporting: [{bar}] {progress * 100:.1f}%", end="", flush=True
                )
                # Also call original callback if provided
                if config.progress_callback is not None:
                    config.progress_callback(progress)

            try:
                self.export_screenshot_sequence(
                    output_template=config.output_template,
                    frame_indices=config.frame_indices,
                    resolution=config.resolution,
                    layout=layout,
                    include_mujoco=config.include_mujoco,
                    include_metrics=config.include_metrics,
                    progress_callback=progress_with_ui,
                )
                print()  # Newline after progress bar
                logger.info("Screenshot sequence export complete: %d frames", num_frames)
                print(
                    f"  ✓ Screenshot sequence complete: {num_frames} frames exported",
                    flush=True,
                )

                # Notify controller of success
                if self._controller is not None:
                    self._controller.finish_export(
                        success=True, message=f"{num_frames} frames"
                    )
            except Exception as e:
                print()  # Newline after progress bar
                logger.error("Screenshot sequence export failed: %s", e)
                print(f"  ✗ Screenshot sequence export failed: {e}", flush=True)

                # Notify controller of failure
                if self._controller is not None:
                    self._controller.finish_export(success=False, message=str(e))

    def _handle_colormap_change(self, colormap: str) -> None:
        """Handle colormap change from PlaybackController.

        Args:
            colormap: New colormap name.
        """
        logger.info("Changing colormap to: %s", colormap)
        self.metric_viewer.set_colormap(colormap)

    def _handle_per_metric_colormap_change(self, colormap: str, index: int, inverted: bool) -> None:
        """Handle per-metric colormap change from PlaybackController.

        Args:
            colormap: New colormap name.
            index: Metric window index.
            inverted: Whether to invert the colormap.
        """
        logger.info("Changing colormap for metric %d to: %s (inverted=%s)", index, colormap, inverted)
        self.metric_viewer.set_colormap(colormap, window_index=index, inverted=inverted)

    def _handle_clim_change(self, min_val: float, max_val: float, index: int) -> None:
        """Handle clim change from PlaybackController.

        Args:
            min_val: Minimum color limit.
            max_val: Maximum color limit.
            index: Metric window index.
        """
        logger.info("Changing clim for metric %d to: (%.3f, %.3f)", index, min_val, max_val)
        self.metric_viewer.set_clim((min_val, max_val), window_index=index)

    def _handle_auto_clim_change(self, index: int, is_auto: bool) -> None:
        """Handle auto-clim toggle from PlaybackController.

        Args:
            index: Metric window index.
            is_auto: Whether to use auto-scaling.
        """
        if is_auto:
            logger.info("Enabling auto-clim for metric %d", index)
            self.metric_viewer.set_clim(None, window_index=index)
        # When disabling auto, clim_changed signal will be emitted with current values

    def _handle_background_change(self, color: tuple) -> None:
        """Handle background color change from PlaybackController.

        Args:
            color: RGB color tuple (0-1 range).
        """
        logger.info("Changing background color to: %s", color)
        self.metric_viewer.set_background_color(color)

    def _handle_text_color_change(self, color: tuple) -> None:
        """Handle text color change from PlaybackController.

        Args:
            color: RGB color tuple (0-1 range).
        """
        logger.info("Changing text color to: %s", color)
        self.metric_viewer.set_scalar_bar_text_color(color)

    def _handle_font_scale_change(self, scale: float) -> None:
        """Handle font scale change from PlaybackController.

        Args:
            scale: Font scale factor (1.0 = default).
        """
        logger.info("Changing font scale to: %s", scale)
        self.metric_viewer.set_font_scale(scale)
        self._export_font_scale = scale  # Track for exports

    def _handle_save_view(self, filepath: str) -> None:
        """Handle save view request from PlaybackController.

        Saves both metric window camera views and MuJoCo viewer camera.

        Args:
            filepath: Path to save camera views JSON file.
        """
        import json

        try:
            # First save metric viewer cameras
            self.metric_viewer.save_camera_views(filepath)

            # Now append MuJoCo viewer camera if available
            if self._viewer is not None:
                try:
                    viewer_cam = self._viewer.cam
                    mujoco_camera = {
                        "type": int(viewer_cam.type),
                        "fixedcamid": int(viewer_cam.fixedcamid),
                        "trackbodyid": int(viewer_cam.trackbodyid),
                        "lookat": list(viewer_cam.lookat),
                        "distance": float(viewer_cam.distance),
                        "azimuth": float(viewer_cam.azimuth),
                        "elevation": float(viewer_cam.elevation),
                    }

                    # Load existing file and add mujoco_camera entry
                    with open(filepath) as f:
                        views = json.load(f)

                    views["_mujoco_viewer"] = mujoco_camera

                    with open(filepath, "w") as f:
                        json.dump(views, f, indent=2)

                    logger.info(
                        "Camera views saved (including MuJoCo viewer) to: %s", filepath
                    )
                except (AttributeError, TypeError) as e:
                    logger.debug("Could not save MuJoCo viewer camera: %s", e)
                    logger.info("Camera views saved to: %s", filepath)
            else:
                logger.info("Camera views saved to: %s", filepath)
        except Exception as e:
            logger.error("Failed to save camera views: %s", e)

    def _handle_load_view(self, filepath: str) -> None:
        """Handle load view request from PlaybackController.

        Loads both metric window camera views and MuJoCo viewer camera.

        Args:
            filepath: Path to load camera views JSON file.
        """
        import json

        try:
            loaded_metric_views = self.metric_viewer.load_camera_views(filepath)

            # Also try to load MuJoCo viewer camera
            mujoco_cam_loaded = False
            if self._viewer is not None:
                try:
                    with open(filepath) as f:
                        views = json.load(f)

                    if "_mujoco_viewer" in views:
                        mj_cam_data = views["_mujoco_viewer"]
                        viewer_cam = self._viewer.cam

                        viewer_cam.type = mj_cam_data["type"]
                        viewer_cam.fixedcamid = mj_cam_data["fixedcamid"]
                        viewer_cam.trackbodyid = mj_cam_data["trackbodyid"]
                        viewer_cam.lookat[:] = mj_cam_data["lookat"]
                        viewer_cam.distance = mj_cam_data["distance"]
                        viewer_cam.azimuth = mj_cam_data["azimuth"]
                        viewer_cam.elevation = mj_cam_data["elevation"]
                        mujoco_cam_loaded = True
                        logger.debug("MuJoCo viewer camera restored")
                except (AttributeError, TypeError, KeyError) as e:
                    logger.debug("Could not restore MuJoCo viewer camera: %s", e)

            if loaded_metric_views or mujoco_cam_loaded:
                if mujoco_cam_loaded:
                    logger.info(
                        "Camera views loaded (including MuJoCo viewer) from: %s",
                        filepath,
                    )
                else:
                    logger.info("Camera views loaded from: %s", filepath)
                # Update controller's per-metric colormap and clim controls
                if self._controller is not None:
                    colormap_settings = self.metric_viewer.get_colormap_settings()
                    self._controller.update_colormap_settings(colormap_settings)
                    clim_settings = self.metric_viewer.get_clim_settings()
                    self._controller.update_clim_settings(clim_settings)
            else:
                logger.warning("No matching camera views found in: %s", filepath)
        except FileNotFoundError:
            logger.warning("Camera view file not found: %s", filepath)
        except Exception as e:
            logger.error("Failed to load camera views: %s", e)

    def _handle_sync_views(self, source_title: str) -> None:
        """Handle sync views request from PlaybackController.

        Args:
            source_title: Title of the source metric window to copy view from.
        """
        if self.metric_viewer.sync_views_from(source_title):
            logger.info("Camera views synced from: %s", source_title)
        else:
            logger.warning("Could not sync views from: %s", source_title)

    def _handle_trajectory_settings_change(self, settings: dict) -> None:
        """Handle trajectory settings change from PlaybackController.

        Creates or updates the trajectory visualizer based on the new settings.

        Args:
            settings: Dictionary with trajectory configuration keys:
                - enabled: bool
                - show_reference: bool
                - show_actual: bool
                - show_markers: bool
                - trail_length: int
                - reference_subsample: int
                - line_width: float
                - marker_size: float
                - compute_ik_achievable: bool (if True, computes IK-achievable
                    reference trajectory using IK params from recording metadata)
        """
        if not settings.get("enabled", False):
            # Disable trajectory visualization
            self._trajectory_visualizer = None
            return

        # Create or update trajectory visualizer
        if self._trajectory_visualizer is None:
            # Need to create new visualizer
            config = TrajectoryConfig(
                enabled=True,
                show_reference=settings.get("show_reference", True),
                show_actual=settings.get("show_actual", True),
                show_actual_complete=settings.get("show_actual_complete", False),
                show_markers=settings.get("show_markers", True),
                trail_length=settings.get("trail_length", 100),
                reference_subsample=settings.get("reference_subsample", 5),
                actual_subsample=settings.get("actual_subsample", 5),
                line_width=settings.get("line_width", 2.0),
                marker_size=settings.get("marker_size", 0.003),
            )
            compute_ik_achievable = settings.get("compute_ik_achievable", False)
            fk_model_path = settings.get("fk_model_path")
            reference_path = settings.get("reference_path")
            if compute_ik_achievable:
                visualizer = TrajectoryVisualizer.from_reader_with_ik_achievable(
                    self.reader,
                    self.model,
                    self.data,
                    config=config,
                    fk_model_path=fk_model_path,
                    reference_path=reference_path,
                )
            else:
                visualizer = TrajectoryVisualizer.from_reader(
                    self.reader,
                    self.model,
                    config=config,
                )
            if visualizer is None:
                logger.warning(
                    "Could not create trajectory visualizer: "
                    "missing target_site_positions or site_xpos in recording"
                )
                return
            self._trajectory_visualizer = visualizer
        else:
            # Update existing visualizer config
            new_config = TrajectoryConfig(
                enabled=True,
                show_reference=settings.get("show_reference", True),
                show_actual=settings.get("show_actual", True),
                show_actual_complete=settings.get("show_actual_complete", False),
                show_markers=settings.get("show_markers", True),
                trail_length=settings.get("trail_length", 100),
                reference_subsample=settings.get("reference_subsample", 5),
                actual_subsample=settings.get("actual_subsample", 5),
                line_width=settings.get("line_width", 2.0),
                marker_size=settings.get("marker_size", 0.003),
            )
            self._trajectory_visualizer.update_config(new_config)

    def save_camera_views(self, filepath: Union[str, Path]) -> None:
        """Save metric window camera views to file.

        Args:
            filepath: Path to save camera views JSON file.
        """
        self.metric_viewer.save_camera_views(filepath)

    def load_camera_views(self, filepath: Union[str, Path]) -> bool:
        """Load metric window camera views from file.

        Args:
            filepath: Path to camera views JSON file.

        Returns:
            True if at least one view was loaded successfully.
        """
        return self.metric_viewer.load_camera_views(filepath)
