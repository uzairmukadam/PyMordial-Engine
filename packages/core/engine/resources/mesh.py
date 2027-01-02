"""CPU-side mesh resource representation.

A CPU mesh holds vertex/index data and metadata for future GPU upload. It
contains no GPU objects, buffers, VAOs, shaders, materials, or draw calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True, slots=True)
class MeshBounds:
    """Precomputed bounding volumes for culling and spatial queries."""

    sphere_center: tuple[float, float, float]
    sphere_radius: float
    aabb_min: tuple[float, float, float]
    aabb_max: tuple[float, float, float]


@dataclass(slots=True)
class CpuMesh:
    """CPU-side mesh data.

    Attributes:
        vertex_count: number of vertices.
        index_count: number of indices.
        vertex_format: descriptive name of the vertex layout (e.g. "p3n3t2").
        vertices: contiguous vertex array.
        indices: contiguous uint32 index array, or None for non-indexed mesh.
        bounds: precomputed bounding volumes.
    """

    vertex_count: int
    index_count: int
    vertex_format: str
    vertices: np.ndarray
    indices: Optional[np.ndarray] = None
    bounds: Optional[MeshBounds] = None
    skin_indices: Optional[np.ndarray] = None
    skin_weights: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.vertices.ndim != 1:
            raise ValueError("vertices must be a 1-D contiguous array")
        if self.indices is not None and self.indices.ndim != 1:
            raise ValueError("indices must be a 1-D contiguous array")
        index_len = len(self.indices) if self.indices is not None else 0
        if self.index_count < 0 or self.index_count != index_len:
            raise ValueError("index_count must match index array length")
        if self.vertex_count < 0 or self.vertex_count != len(self.vertices):
            raise ValueError("vertex_count must match vertex array length")

    @property
    def is_indexed(self) -> bool:
        return self.indices is not None and self.index_count > 0

    @property
    def vertex_bytes(self) -> bytes:
        return np.ascontiguousarray(self.vertices).tobytes()

    @property
    def index_bytes(self) -> bytes:
        if self.indices is None:
            return b""
        return np.ascontiguousarray(self.indices).tobytes()


def compute_bounds(positions: np.ndarray) -> MeshBounds:
    """Compute AABB and bounding sphere from an (N, 3) float32 position array."""
    if positions.size == 0:
        return MeshBounds((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    pos = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    min_xyz = np.min(pos, axis=0)
    max_xyz = np.max(pos, axis=0)
    center = (min_xyz + max_xyz) * 0.5
    deltas = pos - center
    radius = float(np.sqrt(float(np.max(np.sum(deltas * deltas, axis=1)))))
    return MeshBounds(
        sphere_center=(float(center[0]), float(center[1]), float(center[2])),
        sphere_radius=radius,
        aabb_min=(float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2])),
        aabb_max=(float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2])),
    )


__all__ = ["CpuMesh", "MeshBounds", "compute_bounds"]
