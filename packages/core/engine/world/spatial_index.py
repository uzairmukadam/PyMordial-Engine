"""Simple uniform-grid spatial index for Core world queries."""

from __future__ import annotations

import math
from typing import Any, Iterator


class SpatialIndex:
    """Uniform-grid AABB spatial index.

    Items are identified by any hashable id and inserted with an AABB
    ``(min_x, min_y, min_z, max_x, max_y, max_z)``.
    """

    def __init__(self, cell_size: float = 8.0) -> None:
        self.cell_size = max(0.001, float(cell_size))
        self._entries: dict[Any, tuple[float, float, float, float, float, float]] = {}
        self._cells: dict[tuple[int, int, int], set[Any]] = {}

    def _cells_for(self, aabb) -> Iterator[tuple[int, int, int]]:
        min_x, min_y, min_z, max_x, max_y, max_z = aabb
        cs = self.cell_size
        x0 = math.floor(min_x / cs)
        x1 = math.floor(max_x / cs)
        y0 = math.floor(min_y / cs)
        y1 = math.floor(max_y / cs)
        z0 = math.floor(min_z / cs)
        z1 = math.floor(max_z / cs)
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                for cz in range(z0, z1 + 1):
                    yield (cx, cy, cz)

    def insert(self, item_id: Any, aabb) -> None:
        if item_id in self._entries:
            self.remove(item_id)
        box = tuple(float(v) for v in aabb)
        if len(box) != 6:
            raise ValueError("aabb must be (min_x, min_y, min_z, max_x, max_y, max_z)")
        self._entries[item_id] = box
        for cell in self._cells_for(box):
            self._cells.setdefault(cell, set()).add(item_id)

    def update(self, item_id: Any, aabb) -> None:
        self.insert(item_id, aabb)

    def remove(self, item_id: Any) -> bool:
        box = self._entries.pop(item_id, None)
        if box is None:
            return False
        for cell in self._cells_for(box):
            bucket = self._cells.get(cell)
            if bucket is not None:
                bucket.discard(item_id)
                if not bucket:
                    self._cells.pop(cell, None)
        return True

    def contains(self, item_id: Any) -> bool:
        return item_id in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def query_aabb(self, min_xyz, max_xyz) -> list[Any]:
        q = (
            float(min_xyz[0]),
            float(min_xyz[1]),
            float(min_xyz[2]),
            float(max_xyz[0]),
            float(max_xyz[1]),
            float(max_xyz[2]),
        )
        candidates: set[Any] = set()
        for cell in self._cells_for(q):
            bucket = self._cells.get(cell)
            if bucket:
                candidates.update(bucket)
        results = []
        for item_id in candidates:
            box = self._entries[item_id]
            if (
                box[0] <= q[3]
                and box[3] >= q[0]
                and box[1] <= q[4]
                and box[4] >= q[1]
                and box[2] <= q[5]
                and box[5] >= q[2]
            ):
                results.append(item_id)
        return results

    def query_point(self, point) -> list[Any]:
        x, y, z = float(point[0]), float(point[1]), float(point[2])
        return self.query_aabb((x, y, z), (x, y, z))

    def query_radius(self, center, radius: float) -> list[Any]:
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        r = max(0.0, float(radius))
        candidates = self.query_aabb((cx - r, cy - r, cz - r), (cx + r, cy + r, cz + r))
        results = []
        r2 = r * r
        for item_id in candidates:
            box = self._entries[item_id]
            nx = max(box[0], min(cx, box[3]))
            ny = max(box[1], min(cy, box[4]))
            nz = max(box[2], min(cz, box[5]))
            dx = nx - cx
            dy = ny - cy
            dz = nz - cz
            if dx * dx + dy * dy + dz * dz <= r2:
                results.append(item_id)
        return results

    def clear(self) -> None:
        self._entries.clear()
        self._cells.clear()


__all__ = ["SpatialIndex"]
