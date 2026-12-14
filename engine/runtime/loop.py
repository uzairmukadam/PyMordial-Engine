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

        # Input: begin frame and process pending backend events.
        if self.app.input is not None:
            self.app.input.begin_frame()
            for event in self._poll_input_events():
                self.app.input.process_event(event)

        sub_ticks = 0
        # Fixed updates: as many fixed_dt steps as fit in the accumulator.
        while self._accumulator >= self.fixed_dt:
            # Pre-physics sync: ECS-owned transforms (static/kinematic) -> Physics.
            if self.app.physics is not None:
                self._sync_ecs_to_physics()
            for record in self.app.modules.attached:
                module = record.instance
                if module is None or not getattr(module, "enabled", True):
                    continue
                hook = getattr(module, "on_fixed_update", None)
                if callable(hook):
                    hook(self.app, self.fixed_dt)
            # Physics simulation step.
            if self.app.physics is not None:
                self.app.physics.step(self.fixed_dt)
            # Post-physics sync: Physics-owned dynamic transforms -> ECS.
            if self.app.physics is not None:
                self._sync_physics_to_ecs()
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

        # Input: end frame.
        if self.app.input is not None:
            self.app.input.end_frame()

        # World: per-frame update.
        self.app.world.update(self.fixed_dt)

        # Audio: per-frame update.
        if self.app.audio is not None:
            self.app.audio.update(self.fixed_dt)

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

    # ------------------------------------------------------------------ input polling
    def _poll_input_events(self):
        """Yield pending backend input events for the input device.

        Uses pygame.event.get() so the backend event queue is drained each
        frame and does not grow unboundedly.
        """
        import pygame

        for event in pygame.event.get():
            yield event

    # ------------------------------------------------------------------ physics sync
    def _sync_ecs_to_physics(self) -> None:
        """Write ECS-owned transforms (static/kinematic bodies) to Physics."""
        physics = self.app.physics
        sync = self.app.physics_sync
        if physics is None or sync is None:
            return
        world = self.app.ecs
        positions = world.positions_view()
        rotations = world.rotations_view()
        entities = world.active_transform_entities()
        entity_to_slot = {e.index: i for i, e in enumerate(entities)}
        sync.sync_to_physics(positions, rotations, [e.index for e in entities], entity_to_slot)

    def _sync_physics_to_ecs(self) -> None:
        """Write Physics-owned dynamic body transforms to ECS."""
        physics = self.app.physics
        sync = self.app.physics_sync
        if physics is None or sync is None:
            return
        world = self.app.ecs
        positions = world.positions_view()
        rotations = world.rotations_view()
        entities = world.active_transform_entities()
        entity_to_slot = {e.index: i for i, e in enumerate(entities)}
        sync.sync_to_ecs(positions, rotations, [e.index for e in entities], entity_to_slot)


__all__ = ["EngineLoop"]
