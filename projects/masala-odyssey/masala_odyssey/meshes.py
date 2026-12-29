"""Small CPU mesh generators used by the village demo."""

from __future__ import annotations

import math

import numpy as np

from engine.resources.mesh_format import build_cpu_mesh


def _trimesh_cpu_mesh(vertices, indices, normals=None):
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    idx = np.asarray(indices, dtype=np.uint32).reshape(-1)
    if normals is None:
        normals = np.zeros_like(verts)
        for i0, i1, i2 in idx.reshape(-1, 3):
            n = np.cross(verts[i1] - verts[i0], verts[i2] - verts[i0])
            normals[i0] += n
            normals[i1] += n
            normals[i2] += n
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        lengths[lengths < 1e-8] = 1.0
        normals = (normals / lengths).astype(np.float32)
    else:
        normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    uvs = np.zeros((len(verts), 2), dtype=np.float32)
    return build_cpu_mesh(verts, normals, uvs, idx)


def sphere_cpu_mesh(radius: float = 1.0, segments: int = 24, rings: int = 16):
    verts = []
    normals = []
    indices = []
    for i in range(rings + 1):
        theta = math.pi * i / rings
        y = math.cos(theta)
        r = math.sin(theta)
        for j in range(segments + 1):
            phi = 2.0 * math.pi * j / segments
            x = r * math.cos(phi)
            z = r * math.sin(phi)
            verts.append((x * radius, y * radius, z * radius))
            normals.append((x, y, z))
    for i in range(rings):
        for j in range(segments):
            a = i * (segments + 1) + j
            b = a + 1
            c = a + (segments + 1)
            d = c + 1
            indices.extend((a, b, c, b, d, c))
    return _trimesh_cpu_mesh(verts, indices, normals)


def capsule_cpu_mesh(radius: float, half_height: float, segments: int = 24, rings: int = 8):
    profile = []
    for i in range(rings + 1):
        ang = (math.pi / 2.0) * i / rings
        profile.append(
            (half_height + radius * math.cos(ang), radius * math.sin(ang), half_height)
        )
    cyl_rings = 4
    for i in range(1, cyl_rings + 1):
        y = half_height - (2.0 * half_height) * i / cyl_rings
        profile.append((y, radius, None))
    for i in range(1, rings + 1):
        ang = math.pi / 2.0 + (math.pi / 2.0) * i / rings
        profile.append(
            (-half_height + radius * math.cos(ang), radius * math.sin(ang), -half_height)
        )

    verts = []
    normals = []
    indices = []
    for y, r, center_y in profile:
        for j in range(segments + 1):
            phi = 2.0 * math.pi * j / segments
            x = r * math.cos(phi)
            z = r * math.sin(phi)
            verts.append((x, y, z))
            if center_y is None:
                nx, ny, nz = x, 0.0, z
            else:
                nx, ny, nz = x, y - center_y, z
            length = math.sqrt(nx * nx + ny * ny + nz * nz)
            if length < 1e-8:
                nx, ny, nz = 0.0, (1.0 if y >= 0.0 else -1.0), 0.0
                length = 1.0
            normals.append((nx / length, ny / length, nz / length))
    rows = len(profile)
    for i in range(rows - 1):
        for j in range(segments):
            a = i * (segments + 1) + j
            b = a + 1
            c = a + (segments + 1)
            d = c + 1
            indices.extend((a, b, c, b, d, c))
    return _trimesh_cpu_mesh(verts, indices, normals)


__all__ = ["sphere_cpu_mesh", "capsule_cpu_mesh"]
