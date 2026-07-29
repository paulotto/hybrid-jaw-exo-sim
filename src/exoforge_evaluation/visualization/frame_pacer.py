#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Frame Pacer - Timing Utilities for Visualization
=================================================

Provides efficient frame pacing for synchronized visualization,
avoiding busy-waiting while maintaining accurate timing.

Features:
    - Accurate timing using perf_counter
    - Conditional updates based on target FPS
    - Sleep-based pacing to reduce CPU usage
    - Support for variable visualization rates

Usage:
    from exoforge_evaluation.visualization.frame_pacer import FramePacer

    pacer = FramePacer()

    while running:
        # Physics at high rate
        mj_step(model, data)

        # Visualization at lower rate
        if pacer.should_update(target_fps=30):
            update_visualization()

        # Or pace the entire loop
        pacer.pace(target_fps=60)

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import time
from typing import Optional


class FramePacer:
    """Frame timing utilities for visualization loops.

    Provides two main functions:
    1. should_update(): Check if enough time has passed for next frame
    2. pace(): Sleep to maintain target frame rate

    Uses time.perf_counter() for high-resolution timing.

    Attributes:
        last_update_time: Time of last visualization update.
        last_pace_time: Time of last pace() call.

    Example:
        pacer = FramePacer()

        while viewer.is_running():
            # Run physics
            mj_step(model, data)

            # Update visualization at 30 FPS
            if pacer.should_update(30):
                metric_viewer.update()

            # Pace entire loop to 60 FPS
            pacer.pace(60)
    """

    def __init__(self) -> None:
        """Initialize frame pacer."""
        self._last_update_time: float = 0.0
        self._last_pace_time: float = 0.0
        self._frame_count: int = 0

    def should_update(self, target_fps: float) -> bool:
        """Check if enough time has passed for visualization update.

        Call this to decouple visualization rate from physics rate.
        Returns True when at least 1/target_fps seconds have elapsed
        since last True return.

        Args:
            target_fps: Target visualization frames per second.

        Returns:
            True if update should occur, False otherwise.
        """
        if target_fps <= 0:
            return True

        current_time = time.perf_counter()
        target_interval = 1.0 / target_fps

        if current_time - self._last_update_time >= target_interval:
            self._last_update_time = current_time
            self._frame_count += 1
            return True
        return False

    def pace(self, target_fps: float) -> None:
        """Sleep to maintain target frame rate.

        Call at end of loop iteration to limit overall loop rate.
        Sleeps for remaining time to hit target interval.

        Args:
            target_fps: Target frames per second for the loop.
        """
        if target_fps <= 0:
            return

        current_time = time.perf_counter()
        target_interval = 1.0 / target_fps
        elapsed = current_time - self._last_pace_time

        sleep_time = target_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

        self._last_pace_time = time.perf_counter()

    def reset(self) -> None:
        """Reset timing state.

        Call when starting/restarting visualization to avoid
        accumulated time affecting first few frames.
        """
        current_time = time.perf_counter()
        self._last_update_time = current_time
        self._last_pace_time = current_time
        self._frame_count = 0

    @property
    def frame_count(self) -> int:
        """Number of frames since reset or creation."""
        return self._frame_count

    def get_actual_fps(self, window_seconds: float = 1.0) -> Optional[float]:
        """Estimate actual FPS over recent window.

        Note: This is a simple estimate. For accurate FPS tracking,
        use a dedicated profiler.

        Args:
            window_seconds: Time window for estimation.

        Returns:
            Estimated FPS, or None if insufficient data.
        """
        if self._frame_count < 2:
            return None
        # Simple estimate - for accurate tracking use external profiler
        return None  # Placeholder - implement if needed


class VariableRatePacer:
    """Frame pacer supporting variable playback speeds with frame skipping.

    Handles the case where recording frame rate differs from display rate.
    For example, a 1000 Hz recording displayed at 30 fps needs to skip
    ~33 frames per display update for real-time playback.

    Example:
        pacer = VariableRatePacer(recording_fps=1000.0)  # 1ms timestep
        pacer.speed = 2.0  # 2x speed

        while playing:
            frames_to_advance = pacer.get_frame_advance(display_fps=30)
            if frames_to_advance > 0:
                frame_index += frames_to_advance
    """

    def __init__(self, speed: float = 1.0, recording_fps: float = 1000.0) -> None:
        """Initialize with playback speed and recording frame rate.

        Args:
            speed: Playback speed multiplier (1.0 = normal).
            recording_fps: Frame rate of the recording (1.0 / timestep).
        """
        self.speed = speed
        self.recording_fps = recording_fps
        self._last_frame_time: float = 0.0
        self._accumulated_time: float = 0.0

    def should_advance_frame(self, base_fps: float) -> bool:
        """Check if next frame should be displayed (legacy single-frame mode).

        Note: For recordings with different frame rates than display rate,
        use get_frame_advance() instead for proper frame skipping.

        Args:
            base_fps: Display frame rate (NOT recording rate).

        Returns:
            True if should advance to next frame.
        """
        if base_fps <= 0:
            return True

        current_time = time.perf_counter()
        if self._last_frame_time == 0.0:
            self._last_frame_time = current_time
            return True

        elapsed = current_time - self._last_frame_time
        self._accumulated_time += elapsed * self.speed
        self._last_frame_time = current_time

        frame_duration = 1.0 / base_fps
        if self._accumulated_time >= frame_duration:
            self._accumulated_time -= frame_duration
            return True
        return False

    def get_frame_advance(self, display_fps: float) -> int:
        """Get number of recording frames to advance for this display update.

        Calculates proper frame skip based on recording FPS vs display FPS.
        At 1x speed, advances enough frames to maintain real-time playback.
        At 2x speed, advances twice as many frames, etc.

        Args:
            display_fps: Target display frame rate (e.g., 30 or 60).

        Returns:
            Number of recording frames to advance (0 if not time yet).
        """
        if display_fps <= 0:
            return 1

        current_time = time.perf_counter()
        if self._last_frame_time == 0.0:
            self._last_frame_time = current_time
            # First call: advance by frame skip amount
            return max(1, int(self.recording_fps / display_fps * self.speed))

        elapsed = current_time - self._last_frame_time
        self._accumulated_time += elapsed * self.speed
        self._last_frame_time = current_time

        # Time per display frame
        display_interval = 1.0 / display_fps

        if self._accumulated_time >= display_interval:
            self._accumulated_time -= display_interval
            # Number of recording frames to advance for real-time playback
            # At 1x speed with 1000 Hz recording and 30 fps display: ~33 frames
            frame_skip = max(1, int(self.recording_fps / display_fps))
            return frame_skip
        return 0

    def reset(self) -> None:
        """Reset timing state."""
        self._last_frame_time = 0.0
        self._accumulated_time = 0.0
