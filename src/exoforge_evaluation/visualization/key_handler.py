#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Keyboard Handler for MuJoCo Viewer Integration
===============================================

Provides a flexible, extensible keyboard handling system for synchronized
visualization. Maps GLFW key codes to callbacks, with pre-registered
standard controls matching MuJoCo viewer conventions.

Standard Controls:
    SPACE: Toggle pause
    RIGHT: Step forward (when paused)
    LEFT: Step backward (when paused)
    +/=: Increase playback speed
    -: Decrease playback speed
    R: Reset to beginning
    Q: Quit

Usage:
    from exoforge_evaluation.visualization.key_handler import KeyHandler
    import glfw

    handler = KeyHandler()

    # Register custom callback
    handler.register(glfw.KEY_S, handler.PRESS, lambda: save_screenshot())

    # Use with MuJoCo passive viewer
    viewer = mujoco.viewer.launch_passive(
        model, data, key_callback=handler.handle
    )

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

# GLFW key constants (avoid hard dependency on glfw import)
# These match GLFW key codes used by MuJoCo viewer
KEY_SPACE = 32
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_UP = 265
KEY_DOWN = 264
KEY_EQUAL = 61  # + key (unshifted)
KEY_MINUS = 45
KEY_R = 82
KEY_Q = 81
KEY_V = 86
KEY_S = 83

# GLFW action constants
ACTION_RELEASE = 0
ACTION_PRESS = 1
ACTION_REPEAT = 2


@dataclass
class PlaybackState:
    """Shared playback state controlled by keyboard.

    Attributes:
        paused: Whether playback is paused.
        speed: Playback speed multiplier (1.0 = normal).
        frame_index: Current frame index for playback.
        step_requested: Number of frames to step (positive=forward, negative=back).
        reset_requested: Whether reset to beginning was requested.
        quit_requested: Whether quit was requested.
        max_frames: Maximum frame index (for bounds checking).
    """

    paused: bool = False
    speed: float = 1.0
    frame_index: int = 0
    step_requested: int = 0
    reset_requested: bool = False
    quit_requested: bool = False
    max_frames: int = 0

    # Speed limits
    min_speed: float = 0.1
    max_speed: float = 10.0
    speed_step: float = 0.25

    def increase_speed(self) -> None:
        """Increase playback speed."""
        self.speed = min(self.speed + self.speed_step, self.max_speed)

    def decrease_speed(self) -> None:
        """Decrease playback speed."""
        self.speed = max(self.speed - self.speed_step, self.min_speed)

    def toggle_pause(self) -> None:
        """Toggle pause state."""
        self.paused = not self.paused

    def request_step(self, frames: int = 1) -> None:
        """Request stepping by given number of frames."""
        self.step_requested = frames

    def request_reset(self) -> None:
        """Request reset to beginning."""
        self.reset_requested = True
        self.frame_index = 0

    def request_quit(self) -> None:
        """Request application quit."""
        self.quit_requested = True

    def advance_frame(self) -> bool:
        """Advance frame index, respecting max_frames.

        Returns:
            True if frame was advanced, False if at end.
        """
        if self.frame_index < self.max_frames - 1:
            self.frame_index += 1
            return True
        return False

    def retreat_frame(self) -> bool:
        """Move frame index backward.

        Returns:
            True if frame was moved, False if at beginning.
        """
        if self.frame_index > 0:
            self.frame_index -= 1
            return True
        return False


class KeyHandler:
    """Extensible keyboard handler for MuJoCo viewer integration.

    Maps (key, action) tuples to callback functions. Pre-registers
    standard playback controls that modify a shared PlaybackState.

    Attributes:
        state: Shared PlaybackState modified by key callbacks.
        PRESS: Action constant for key press.
        RELEASE: Action constant for key release.
        REPEAT: Action constant for key repeat (held down).

    Example:
        handler = KeyHandler()

        # Access state
        if handler.state.paused:
            print("Paused")

        # Register custom callback
        handler.register(KEY_S, handler.PRESS, my_callback)

        # Use with MuJoCo viewer
        viewer = mujoco.viewer.launch_passive(
            model, data, key_callback=handler.handle
        )
    """

    # Action constants for convenient access
    PRESS = ACTION_PRESS
    RELEASE = ACTION_RELEASE
    REPEAT = ACTION_REPEAT

    def __init__(self, state: Optional[PlaybackState] = None):
        """Initialize key handler with optional shared state.

        Args:
            state: Shared PlaybackState. Created if not provided.
        """
        self.state = state or PlaybackState()
        self._callbacks: dict[tuple[int, int], Callable[[], None]] = {}

        # Register standard controls
        self._register_standard_controls()

    def _register_standard_controls(self) -> None:
        """Register default playback controls."""
        # Space: toggle pause
        self.register(KEY_SPACE, self.PRESS, self.state.toggle_pause)

        # Arrow keys: step when paused
        self.register(KEY_RIGHT, self.PRESS, lambda: self.state.request_step(1))
        self.register(KEY_RIGHT, self.REPEAT, lambda: self.state.request_step(1))
        self.register(KEY_LEFT, self.PRESS, lambda: self.state.request_step(-1))
        self.register(KEY_LEFT, self.REPEAT, lambda: self.state.request_step(-1))

        # +/-: speed control
        self.register(KEY_EQUAL, self.PRESS, self.state.increase_speed)
        self.register(KEY_EQUAL, self.REPEAT, self.state.increase_speed)
        self.register(KEY_MINUS, self.PRESS, self.state.decrease_speed)
        self.register(KEY_MINUS, self.REPEAT, self.state.decrease_speed)

        # R: reset
        self.register(KEY_R, self.PRESS, self.state.request_reset)

        # Q: quit
        self.register(KEY_Q, self.PRESS, self.state.request_quit)

    def register(
        self,
        key: int,
        action: int,
        callback: Callable[[], None],
    ) -> None:
        """Register a callback for a key/action combination.

        Args:
            key: GLFW key code.
            action: GLFW action (PRESS, RELEASE, REPEAT).
            callback: Function to call when key/action occurs.
        """
        self._callbacks[(key, action)] = callback

    def unregister(self, key: int, action: int) -> bool:
        """Remove a registered callback.

        Args:
            key: GLFW key code.
            action: GLFW action.

        Returns:
            True if callback was removed, False if not found.
        """
        return self._callbacks.pop((key, action), None) is not None

    def handle(self, key: int, action: int = ACTION_PRESS) -> None:
        """Handle a key event from MuJoCo viewer.

        This method signature is compatible with MuJoCo's launch_passive
        key_callback (single keycode argument, called on press).

        Args:
            key: GLFW key code.
            action: GLFW action (PRESS, RELEASE, REPEAT). Defaults to PRESS
                for compatibility with MuJoCo viewer which only sends key code.
        """
        callback = self._callbacks.get((key, action))
        if callback is not None:
            callback()

    def clear_step_request(self) -> int:
        """Get and clear the step request.

        Returns:
            Number of frames requested to step (0 if none).
        """
        steps = self.state.step_requested
        self.state.step_requested = 0
        return steps

    def clear_reset_request(self) -> bool:
        """Get and clear the reset request.

        Returns:
            True if reset was requested.
        """
        requested = self.state.reset_requested
        self.state.reset_requested = False
        return requested
