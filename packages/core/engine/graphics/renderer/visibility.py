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

    def visible_instances(self, instances: list[object], view_projection=None) -> list[object]:
        self.diagnostics.submitted = len(instances)
        self.diagnostics.frustum_culled = 0
        if view_projection is None:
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

        # Vectorized AABB vs frustum-plane test for all bounded instances.
        vp = np.asarray(view_projection, dtype=np.float32).reshape(4, 4)
        planes = np.stack(
            [
                vp[3] + vp[0],
                vp[3] - vp[0],
                vp[3] + vp[1],
                vp[3] - vp[1],
                vp[3] + vp[2],
                vp[3] - vp[2],
            ]
        )
        lengths = np.sqrt(np.sum(planes[:, :3] ** 2, axis=1))
        lengths[lengths < 1e-9] = 1.0
        planes = planes / lengths[:, None]

        bounded_orig: list[int] = []
        aabbs: list[tuple[float, float, float, float, float, float]] = []
        for idx, instance in enumerate(instances):
            bounds = getattr(instance, "bounds", None)
            if bounds is None:
                continue
            if isinstance(bounds, Bounds):
                c = bounds.center
                h = bounds.half_extents
                aabbs.append((c[0], c[1], c[2], h[0], h[1], h[2]))
            elif hasattr(bounds, "__len__") and len(bounds) == 6:
                try:
                    aabbs.append(
                        (
                            float(bounds[0]),
                            float(bounds[1]),
                            float(bounds[2]),
                            float(bounds[3]),
                            float(bounds[4]),
                            float(bounds[5]),
                        )
                    )
                except (TypeError, ValueError):
                    continue
            else:
                continue
            bounded_orig.append(idx)

        if not aabbs:
            return list(instances)

        arr = np.asarray(aabbs, dtype=np.float32)
        centers = arr[:, :3]
        extents = arr[:, 3:6]
        d = centers @ planes[:, :3].T + planes[:, 3]
        r = extents @ np.abs(planes[:, :3]).T
        mask = np.all(d >= -r, axis=1)
        culled = {bounded_orig[i] for i in range(len(bounded_orig)) if not bool(mask[i])}
        visible = []
        for idx, instance in enumerate(instances):
            if idx in culled:
                self.diagnostics.frustum_culled += 1
            else:
                visible.append(instance)
        return visible

    def visible_instances_fast(
        self,
        instances: list[object],
        bounds_array: np.ndarray | None,
        view_projection,
    ) -> list[object]:
        """Vectorized frustum cull using a flat (N, 6) bounds array.

        Rows must be ``(cx, cy, cz, hx, hy, hz)``; NaN rows are treated as
        unbounded and always kept (conservative).
        """
        self.diagnostics.submitted = len(instances)
        self.diagnostics.frustum_culled = 0
        count = len(instances)
        if count == 0 or bounds_array is None:
            return list(instances)
        arr = np.asarray(bounds_array, dtype=np.float32)
        if arr.shape != (count, 6):
            return self.visible_instances(instances, view_projection)
        vp = np.asarray(view_projection, dtype=np.float32).reshape(4, 4)
        planes = np.stack(
            [
                vp[3] + vp[0],
                vp[3] - vp[0],
                vp[3] + vp[1],
                vp[3] - vp[1],
                vp[3] + vp[2],
                vp[3] - vp[2],
            ]
        )
        lengths = np.sqrt(np.sum(planes[:, :3] ** 2, axis=1))
        lengths[lengths < 1e-9] = 1.0
        planes = planes / lengths[:, None]
        valid = np.isfinite(arr).all(axis=1)
        centers = np.where(valid[:, None], arr[:, :3], 0.0)
        extents = np.where(valid[:, None], arr[:, 3:6], 0.0)
        d = centers @ planes[:, :3].T + planes[:, 3]
        r = extents @ np.abs(planes[:, :3]).T
        visible_mask = np.all(d >= -r, axis=1) | ~valid
        culled = int(count - int(visible_mask.sum()))
        self.diagnostics.frustum_culled = culled
        if culled <= 0:
            return list(instances)
        return [inst for inst, keep in zip(instances, visible_mask) if keep]
