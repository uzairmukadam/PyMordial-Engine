from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(slots=True)
class ShadowDiagnostics:
    enabled: bool = True
    directional_allocations: int = 0
    spot_allocations: int = 0
    point_allocations: int = 0
    rendered: int = 0
    cached: int = 0
    invalidated: int = 0


class ShadowSystem:
    """Bounded directional/spot/point shadow allocation and cache."""

    def __init__(self, resolution: int = 1024) -> None:
        self.resolution = max(128, int(resolution))
        self.diagnostics = ShadowDiagnostics()
        self._cache: dict[tuple[str, tuple], np.ndarray] = {}
        self.directional_matrix = np.eye(4, dtype=np.float32)

    def invalidate(self, reason: str = "transform") -> None:
        self.diagnostics.invalidated += 1
        self._cache.clear()

    def allocate_directional(self, key: tuple) -> bool:
        if not self.diagnostics.enabled:
            return False
        if key in self._cache:
            self.diagnostics.cached += 1
            return True
        self.diagnostics.directional_allocations += 1
        self._cache[key] = np.eye(4, dtype=np.float32)
        return True

    def allocate_spot(self, key: tuple) -> bool:
        if not self.diagnostics.enabled:
            return False
        if key in self._cache:
            self.diagnostics.cached += 1
            return True
        self.diagnostics.spot_allocations += 1
        self._cache[key] = np.eye(4, dtype=np.float32)
        return True

    def allocate_point(self, key: tuple) -> bool:
        if not self.diagnostics.enabled:
            return False
        if key in self._cache:
            self.diagnostics.cached += 1
            return True
        self.diagnostics.point_allocations += 1
        self._cache[key] = np.eye(4, dtype=np.float32)
        return True

    def mark_rendered(self, count: int = 1) -> None:
        self.diagnostics.rendered += count

    def snapshot(self) -> dict[str, object]:
        return {
            "enabled": self.diagnostics.enabled,
            "directional_allocations": self.diagnostics.directional_allocations,
            "spot_allocations": self.diagnostics.spot_allocations,
            "point_allocations": self.diagnostics.point_allocations,
            "rendered": self.diagnostics.rendered,
            "cached": self.diagnostics.cached,
            "invalidated": self.diagnostics.invalidated,
        }
