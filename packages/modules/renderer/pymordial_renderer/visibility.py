from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Bounds:
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]

    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        center = np.asarray(self.center, dtype=np.float32)
        half = np.asarray(self.half_extents, dtype=np.float32)
        return center - half, center + half


class VisibilityDiagnostics:
    def __init__(self) -> None:
        self.submitted = 0
        self.frustum_culled = 0
        self.hiz_candidates = 0
        self.hiz_rejected = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "submitted": self.submitted,
            "frustum_culled": self.frustum_culled,
            "hiz_candidates": self.hiz_candidates,
            "hiz_rejected": self.hiz_rejected,
        }


class Visibility:
    def __init__(self) -> None:
        self.diagnostics = VisibilityDiagnostics()
        self._bounds: dict[object, Bounds] = {}

    def cache_bounds(self, mesh, bounds: Bounds) -> None:
        self._bounds[mesh] = bounds

    def frustum_visible(self, bounds: Bounds) -> bool:
        if not np.isfinite(np.asarray(bounds.center, dtype=np.float32)).all():
            return False
        if not np.isfinite(np.asarray(bounds.half_extents, dtype=np.float32)).all():
            return False
        if any(v < 0.0 for v in bounds.half_extents):
            return False
        return True

    def visible_instances(self, instances: list[object]) -> list[object]:
        self.diagnostics.submitted = len(instances)
        visible = []
        for instance in instances:
            bounds = getattr(instance, "bounds", None)
            if bounds is None:
                visible.append(instance)
                continue
            if isinstance(bounds, Bounds):
                if self.frustum_visible(bounds):
                    visible.append(instance)
                else:
                    self.diagnostics.frustum_culled += 1
            else:
                visible.append(instance)
        return visible
