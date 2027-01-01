"""Spatial hash index for irregular map cells.

Uniform grids use integer neighbor rings; irregular/linear maps (arbitrary
bounds, 3D volumes) use this spatial hash to restrict distance queries to
nearby cells instead of scanning every cell each frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ChunkSpatialIndex:
    """Buckets chunk bounds into a uniform 3D hash grid."""

    definition: Any
    bucket_size: float = 32.0
    _buckets: dict[tuple[int, int, int], set[str]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.bucket_size = max(float(self.bucket_size), 1e-3)
        self.build()

    def _range(self, low: float, high: float) -> range:
        start = int(math.floor(float(low) / self.bucket_size))
        end = int(math.floor(float(high) / self.bucket_size))
        return range(start, end + 1)

    def build(self) -> None:
        self._buckets.clear()
        for chunk_id, chunk in self.definition.chunks.items():
            b = chunk.bounds
            for ix in self._range(b[0], b[3]):
                for iy in self._range(b[1], b[4]):
                    for iz in self._range(b[2], b[5]):
                        self._buckets.setdefault((ix, iy, iz), set()).add(chunk_id)

    def query_bounds(
        self, bounds: tuple[float, float, float, float, float, float]
    ) -> set[str]:
        result: set[str] = set()
        for ix in self._range(bounds[0], bounds[3]):
            for iy in self._range(bounds[1], bounds[4]):
                for iz in self._range(bounds[2], bounds[5]):
                    bucket = self._buckets.get((ix, iy, iz))
                    if bucket:
                        result.update(bucket)
        return result

    def query_sphere(self, center, radius: float) -> set[str]:
        r = max(float(radius), 0.0)
        x, y, z = float(center[0]), float(center[1]), float(center[2])
        return self.query_bounds((x - r, y - r, z - r, x + r, y + r, z + r))


def chunk_center_distance(chunk, position) -> float:
    b = chunk.bounds
    cx = (b[0] + b[3]) * 0.5
    cy = (b[1] + b[4]) * 0.5
    cz = (b[2] + b[5]) * 0.5
    return math.sqrt(
        (cx - float(position[0])) ** 2
        + (cy - float(position[1])) ** 2
        + (cz - float(position[2])) ** 2
    )


def min_chunk_center_distance(chunk, positions) -> float:
    return min(chunk_center_distance(chunk, position) for position in positions)


__all__ = ["ChunkSpatialIndex", "chunk_center_distance", "min_chunk_center_distance"]
