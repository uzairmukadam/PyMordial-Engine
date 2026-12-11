"""Generic time system for the engine core.

Distinguishes real time, game time, and fixed simulation time. Provides frame
delta, scaled game delta, time scale, pause, fixed-timestep support, and a
simple Stopwatch helper.
"""

from __future__ import annotations

import time


class Time:
    """Multi-domain clock: real time, game time, and fixed simulation time."""

    def __init__(self, fixed_dt: float = 1.0 / 60.0, max_delta_time: float = 0.20) -> None:
        if fixed_dt <= 0.0:
            raise ValueError("fixed_dt must be positive")
        if max_delta_time <= 0.0:
            raise ValueError("max_delta_time must be positive")

        self.fixed_dt: float = fixed_dt
        self.max_delta_time: float = max_delta_time

        self.real_time: float = 0.0
        self.real_delta_time: float = 0.0
        self.game_time: float = 0.0
        self.game_delta_time: float = 0.0
        self.fixed_time: float = 0.0
        self.time_scale: float = 1.0
        self.is_paused: bool = False

        self.frame_count: int = 0
        self.fixed_tick_count: int = 0

    def tick(self, raw_dt: float) -> tuple[float, float]:
        """Advance the clocks by ``raw_dt`` wall-clock seconds.

        Returns the clamped real delta and the effective game delta.
        """
        clamped = max(0.0, min(float(raw_dt), self.max_delta_time))
        self.real_delta_time = clamped
        self.real_time += clamped
        self.frame_count += 1

        if self.is_paused:
            self.game_delta_time = 0.0
        else:
            self.game_delta_time = clamped * self.time_scale
            self.game_time += self.game_delta_time

        return self.real_delta_time, self.game_delta_time

    def step_fixed_tick(self) -> float:
        """Advance fixed simulation time by one ``fixed_dt`` step."""
        self.fixed_time += self.fixed_dt
        self.fixed_tick_count += 1
        return self.fixed_dt

    def set_time_scale(self, scale: float) -> None:
        """Set the game time dilation factor (clamped to [0, 10])."""
        self.time_scale = max(0.0, min(10.0, float(scale)))

    def pause(self) -> None:
        self.is_paused = True

    def resume(self) -> None:
        self.is_paused = False

    def toggle_pause(self) -> bool:
        self.is_paused = not self.is_paused
        return self.is_paused

    def reset(self) -> None:
        self.real_time = 0.0
        self.real_delta_time = 0.0
        self.game_time = 0.0
        self.game_delta_time = 0.0
        self.fixed_time = 0.0
        self.frame_count = 0
        self.fixed_tick_count = 0


class Stopwatch:
    """High-resolution elapsed-time measurement."""

    __slots__ = ("_start", "_accum", "_running")

    def __init__(self) -> None:
        self._start: float = 0.0
        self._accum: float = 0.0
        self._running: bool = False

    def start(self) -> None:
        if not self._running:
            self._start = time.perf_counter()
            self._running = True

    def stop(self) -> float:
        if self._running:
            self._accum += time.perf_counter() - self._start
            self._running = False
        return self._accum

    def reset(self) -> None:
        self._start = 0.0
        self._accum = 0.0
        self._running = False

    def restart(self) -> float:
        elapsed = self.elapsed_seconds
        self.reset()
        self.start()
        return elapsed

    @property
    def elapsed_seconds(self) -> float:
        if self._running:
            return self._accum + (time.perf_counter() - self._start)
        return self._accum

    @property
    def elapsed_ms(self) -> float:
        return self.elapsed_seconds * 1000.0


__all__ = ["Time", "Stopwatch"]
