"""Deterministic engine loop for the NC-1 core kernel.

Phases per frame:

    poll / frame start
        -> zero or more fixed updates
        -> one variable update
        -> main-thread task finalization
        -> event flush
        -> frame end

There is no rendering during NC-1. A generic ``on_frame_end`` hook is provided
for future stages to participate without the kernel knowing about graphics.
"""

from __future__ import annotations

import time
from typing import Callable, Optional


class EngineLoop:
    """Fixed-accumulator engine loop driven by the Application."""

    def __init__(self, app: "Application") -> None:
        from engine.shared.time import Time

        self.app = app
        self.time: Time = app.time
        self.fixed_dt: float = app.time.fixed_dt
        self.max_delta_time: float = app.time.max_delta_time

        self._accumulator: float = 0.0
        self.is_running: bool = False
        self.total_frames: int = 0
        self.frame_time_ms: float = 0.0

        # Optional generic frame-end hook for future stages (not graphics).
        self.on_frame_end: Optional[Callable[[float], None]] = None

    @property
    def fixed_tick_count(self) -> int:
        return self.time.fixed_tick_count

    def step_frame(self, frame_time: Optional[float] = None) -> int:
        """Execute one deterministic engine frame.

        If ``frame_time`` is None, the real elapsed time since the last frame is
        used. Passing an explicit value is useful for deterministic headless
        testing.

        Returns the number of fixed sub-ticks executed this frame.
        """
        # Frame start / poll phase: measure real delta and advance clocks.
        if frame_time is None:
            start = time.perf_counter()
            raw_dt = start - getattr(self, "_last_frame_time", start)
            self._last_frame_time = start
        else:
            raw_dt = float(frame_time)

        real_dt, game_dt = self.time.tick(raw_dt)
        self.frame_time_ms = real_dt * 1000.0
        self._accumulator += game_dt
        # Max-delta protection: prevent accumulator death-spiral on hitches.
        if self._accumulator > self.max_delta_time:
            self._accumulator = self.max_delta_time

        sub_ticks = 0
        # Fixed updates: as many fixed_dt steps as fit in the accumulator.
        while self._accumulator >= self.fixed_dt:
            for record in self.app.modules.attached:
                module = record.instance
                if module is None or not getattr(module, "enabled", True):
                    continue
                hook = getattr(module, "on_fixed_update", None)
                if callable(hook):
                    hook(self.app, self.fixed_dt)
            self.time.step_fixed_tick()
            sub_ticks += 1
            self._accumulator -= self.fixed_dt

        # Variable update: one per frame.
        for record in self.app.modules.attached:
            module = record.instance
            if module is None or not getattr(module, "enabled", True):
                continue
            hook = getattr(module, "on_update", None)
            if callable(hook):
                hook(self.app, game_dt)

        # Main-thread task finalization at a deterministic frame point.
        self.app.tasks.finalize_main_thread()

        # Event flush.
        self.app.events.flush()

        # Generic frame-end hook.
        if self.on_frame_end is not None:
            self.on_frame_end(game_dt)

        self.total_frames = self.time.frame_count
        return sub_ticks

    def run(self, max_frames: Optional[int] = None) -> None:
        """Run the real-time loop until stopped or max_frames is reached."""
        self.is_running = True
        self._last_frame_time = time.perf_counter()
        frame_count = 0

        while self.is_running and not self.app._stopping:
            self.step_frame()
            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                self.is_running = False

    def stop(self) -> None:
        self.is_running = False


__all__ = ["EngineLoop"]
