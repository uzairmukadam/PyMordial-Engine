"""Lightweight diagnostics and profiling instrumentation for the engine core.

Provides named timing scopes, counters, frame timing, and metric snapshots.
Overhead is minimal when scopes are unused or disabled.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass(slots=True)
class TimingScope:
    """Accumulated timing statistics for a named scope."""

    name: str
    total_time: float = 0.0
    call_count: int = 0
    min_time: float = float("inf")
    max_time: float = 0.0

    @property
    def average_time(self) -> float:
        return self.total_time / self.call_count if self.call_count else 0.0


@dataclass(slots=True)
class Counter:
    """A named integer counter."""

    name: str
    value: int = 0


class Diagnostics:
    """Collects lightweight timing and counter metrics."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._scopes: dict[str, TimingScope] = {}
        self._counters: dict[str, Counter] = {}
        self._active: dict[str, float] = {}
        self._lock = __import__("threading").Lock()

    def scope(self, name: str) -> "Scope":
        """Return a context manager that times the named scope.

        Usage::

            with diagnostics.scope("module.update"):
                ...
        """
        return Scope(self, name)

    def _begin(self, name: str) -> Optional[float]:
        if not self.enabled:
            return None
        with self._lock:
            scope = self._scopes.get(name)
            if scope is None:
                scope = TimingScope(name=name)
                self._scopes[name] = scope
            self._active[name] = time.perf_counter()
        return None

    def _end(self, name: str, start: Optional[float]) -> None:
        if not self.enabled or start is None:
            return
        end = time.perf_counter()
        elapsed = end - start
        with self._lock:
            scope = self._scopes.get(name)
            if scope is None:
                scope = TimingScope(name=name)
                self._scopes[name] = scope
            scope.total_time += elapsed
            scope.call_count += 1
            if elapsed < scope.min_time:
                scope.min_time = elapsed
            if elapsed > scope.max_time:
                scope.max_time = elapsed
            self._active.pop(name, None)

    def increment(self, name: str, amount: int = 1) -> None:
        if not self.enabled:
            return
        with self._lock:
            counter = self._counters.get(name)
            if counter is None:
                counter = Counter(name=name)
                self._counters[name] = counter
            counter.value += amount

    def set_counter(self, name: str, value: int) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._counters[name] = Counter(name=name, value=value)

    def get_counter(self, name: str) -> int:
        with self._lock:
            counter = self._counters.get(name)
            return counter.value if counter is not None else 0

    def snapshot(self) -> dict[str, object]:
        """Return a read-only snapshot of all scopes and counters."""
        with self._lock:
            scopes = {
                name: {
                    "total_time": s.total_time,
                    "call_count": s.call_count,
                    "average_time": s.average_time,
                    "min_time": s.min_time if s.call_count else 0.0,
                    "max_time": s.max_time,
                }
                for name, s in self._scopes.items()
            }
            counters = {name: c.value for name, c in self._counters.items()}
        return {"scopes": scopes, "counters": counters}

    def reset(self) -> None:
        with self._lock:
            self._scopes.clear()
            self._counters.clear()
            self._active.clear()


class Scope:
    """Context manager returned by :meth:`Diagnostics.scope`."""

    __slots__ = ("_diagnostics", "_name", "_start")

    def __init__(self, diagnostics: Diagnostics, name: str) -> None:
        self._diagnostics = diagnostics
        self._name = name
        self._start: Optional[float] = None

    def __enter__(self) -> "Scope":
        self._start = time.perf_counter() if self._diagnostics.enabled else None
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._start is None:
            return
        elapsed = time.perf_counter() - self._start
        with self._diagnostics._lock:
            scope = self._diagnostics._scopes.get(self._name)
            if scope is None:
                scope = TimingScope(name=self._name)
                self._diagnostics._scopes[self._name] = scope
            scope.total_time += elapsed
            scope.call_count += 1
            if elapsed < scope.min_time:
                scope.min_time = elapsed
            if elapsed > scope.max_time:
                scope.max_time = elapsed


__all__ = ["Diagnostics", "TimingScope", "Counter", "Scope"]
