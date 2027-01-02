"""Minimal CPU mesh binary format for round-trip fixtures.

This is a small, explicitly versioned format used to prove loader registration,
sync/async load, cache deduplication, unload, and error handling. It is not a
general asset interchange format and is not required for production use.

Format (little-endian):
  Header: 4s magic "PMCM" + I version + I vertex_count + I index_count
          + H format_len + format_bytes
          + 4f sphere_center + f sphere_radius
          + 3f aabb_min + 3f aabb_max
  Payload: vertex_bytes + index_bytes
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

import numpy as np

from engine.resources.mesh import CpuMesh, MeshBounds, compute_bounds

CPU_MESH_MAGIC = b"PMCM"
CPU_MESH_VERSION = 1

# Fixed vertex layout: position(3) + normal(3) + uv(2) float32 = 32 bytes/vertex
VERTEX_DTYPE = np.dtype(
    [("position", np.float32, 3), ("normal", np.float32, 3), ("uv", np.float32, 2)]
)
VERTEX_STRIDE = VERTEX_DTYPE.itemsize  # 32


# Skinned vertex layout: adds 4 float bone indices + 4 float weights (64 bytes).
SKINNED_VERTEX_DTYPE = np.dtype(
    [
        ("position", np.float32, 3),
        ("normal", np.float32, 3),
        ("uv", np.float32, 2),
        ("boneIndices", np.float32, 4),
        ("boneWeights", np.float32, 4),
    ]
)


@dataclass(frozen=True, slots=True)
class CpuMeshHeader:
    version: int
    vertex_count: int
    index_count: int
    vertex_format: str
    bounds: MeshBounds


def serialize_mesh(mesh: CpuMesh) -> bytes:
    """Serialize a CpuMesh into the CPU mesh binary format."""
    vertices = np.ascontiguousarray(mesh.vertices, dtype=VERTEX_DTYPE)
    if vertices.dtype != VERTEX_DTYPE:
        # Convert a structured array with matching fields
        converted = np.zeros(len(vertices), dtype=VERTEX_DTYPE)
        for name in ("position", "normal", "uv"):
            if name in vertices.dtype.names:
                converted[name] = vertices[name]
        vertices = converted

    indices = np.ascontiguousarray(mesh.indices or np.zeros(0, dtype=np.uint32), dtype=np.uint32)

    fmt_bytes = mesh.vertex_format.encode("utf-8")
    bounds = mesh.bounds or MeshBounds((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    header = struct.pack(
        "<4sIIIH",
        CPU_MESH_MAGIC,
        CPU_MESH_VERSION,
        len(vertices),
        len(indices),
        len(fmt_bytes),
    )
    header += fmt_bytes
    header += struct.pack(
        "<3f f 3f 3f",
        *bounds.sphere_center,
        bounds.sphere_radius,
        *bounds.aabb_min,
        *bounds.aabb_max,
    )
    return header + vertices.tobytes() + indices.tobytes()


def deserialize_mesh(data: bytes | memoryview, key) -> CpuMesh:
    """Deserialize a CPU mesh binary buffer into a CpuMesh."""
    if not isinstance(data, memoryview):
        mv = memoryview(data)
    else:
        mv = data

    if len(mv) < 20:
        raise ValueError("CPU mesh data smaller than minimum header")

    magic, version, v_count, i_count, fmt_len = struct.unpack("<4sIIIH", mv[:18])
    if magic != CPU_MESH_MAGIC:
        raise ValueError(f"Invalid CPU mesh magic: {magic!r}")
    if version != CPU_MESH_VERSION:
        raise ValueError(f"Unsupported CPU mesh version: {version}")

    pos = 18
    if pos + fmt_len > len(mv):
        raise ValueError("Truncated CPU mesh vertex format string")
    vertex_format = bytes(mv[pos : pos + fmt_len]).decode("utf-8")
    pos += fmt_len

    if pos + 40 > len(mv):
        raise ValueError("Truncated CPU mesh bounds")
    sc_x, sc_y, sc_z, s_rad, min_x, min_y, min_z, max_x, max_y, max_z = struct.unpack(
        "<3f f 3f 3f", mv[pos : pos + 40]
    )
    pos += 40
    bounds = MeshBounds(
        sphere_center=(sc_x, sc_y, sc_z),
        sphere_radius=s_rad,
        aabb_min=(min_x, min_y, min_z),
        aabb_max=(max_x, max_y, max_z),
    )

    v_byte_len = v_count * VERTEX_STRIDE
    i_byte_len = i_count * 4
    expected = pos + v_byte_len + i_byte_len
    if len(mv) < expected:
        raise ValueError(f"Truncated CPU mesh payload: expected {expected} bytes, got {len(mv)}")

    vertices = np.frombuffer(mv[pos : pos + v_byte_len], dtype=VERTEX_DTYPE, count=v_count)
    indices = np.frombuffer(mv[pos + v_byte_len : expected], dtype=np.uint32, count=i_count)

    return CpuMesh(
        vertex_count=v_count,
        index_count=i_count,
        vertex_format=vertex_format,
        vertices=np.array(vertices, copy=True),
        indices=np.array(indices, copy=True),
        bounds=bounds,
    )


def build_cpu_mesh(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: Optional[np.ndarray] = None,
    vertex_format: str = "p3n3t2",
) -> CpuMesh:
    """Build a CpuMesh from component arrays."""
    positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    uvs = np.asarray(uvs, dtype=np.float32).reshape(-1, 2)
    v_count = len(positions)

    vertices = np.zeros(v_count, dtype=VERTEX_DTYPE)
    vertices["position"] = positions
    vertices["normal"] = normals
    vertices["uv"] = uvs

    idx = None
    if indices is not None:
        idx = np.asarray(indices, dtype=np.uint32).flatten()

    return CpuMesh(
        vertex_count=v_count,
        index_count=len(idx) if idx is not None else 0,
        vertex_format=vertex_format,
        vertices=vertices,
        indices=idx,
        bounds=compute_bounds(positions),
    )


def build_skinned_cpu_mesh(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: Optional[np.ndarray],
    bone_indices: np.ndarray,
    bone_weights: np.ndarray,
    vertex_format: str = "p3n3t2b4w4",
) -> CpuMesh:
    """Build a CpuMesh carrying per-vertex skin indices and weights."""
    positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    uvs = np.asarray(uvs, dtype=np.float32).reshape(-1, 2)
    count = len(positions)
    bone_indices = np.asarray(bone_indices, dtype=np.float32).reshape(-1, 4)
    bone_weights = np.asarray(bone_weights, dtype=np.float32).reshape(-1, 4)
    weights_sum = bone_weights.sum(axis=1, keepdims=True)
    weights_sum[weights_sum < 1e-8] = 1.0
    bone_weights = bone_weights / weights_sum
    vertices = np.zeros(count, dtype=SKINNED_VERTEX_DTYPE)
    vertices["position"] = positions
    vertices["normal"] = normals
    vertices["uv"] = uvs
    vertices["boneIndices"] = bone_indices
    vertices["boneWeights"] = bone_weights
    idx = None if indices is None else np.asarray(indices, dtype=np.uint32).reshape(-1)
    return CpuMesh(
        vertex_count=count,
        index_count=len(idx) if idx is not None else 0,
        vertex_format=vertex_format,
        vertices=vertices,
        indices=idx,
        bounds=compute_bounds(positions),
        skin_indices=bone_indices.astype(np.uint32),
        skin_weights=bone_weights,
    )


__all__ = [
    "SKINNED_VERTEX_DTYPE",
    "build_skinned_cpu_mesh",
    "CPU_MESH_MAGIC",
    "CPU_MESH_VERSION",
    "VERTEX_DTYPE",
    "VERTEX_STRIDE",
    "CpuMeshHeader",
    "serialize_mesh",
    "deserialize_mesh",
    "build_cpu_mesh",
]
