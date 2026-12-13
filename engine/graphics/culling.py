"""Frustum culling for bounded 3D renderables (NC-3).

Vectorized AABB vs frustum planes test. No per-item object hierarchy traversal.
"""

from __future__ import annotations

import numpy as np


class FrustumCuller:
    """Extracts 6 frustum planes and evaluates vectorized AABB visibility."""

    __slots__ = (
        "planes",
        "_planes_xyz",
        "_planes_d",
        "_abs_planes_xyz",
        "stats_visible",
        "stats_culled",
    )

    def __init__(self) -> None:
        # 6 planes: [Left, Right, Bottom, Top, Near, Far], layout (6, 4): [A, B, C, D]
        self.planes = np.zeros((6, 4), dtype=np.float32)
        self._planes_xyz = self.planes[:, 0:3]
        self._planes_d = self.planes[:, 3]
        self._abs_planes_xyz = np.zeros((6, 3), dtype=np.float32)
        self.stats_visible = 0
        self.stats_culled = 0

    def extract_planes(self, view_projection: np.ndarray) -> None:
        """Extract and normalize the 6 frustum planes from a column-major VP matrix."""
        m = np.asarray(view_projection, dtype=np.float32).reshape((4, 4), order="F")
        r0, r1, r2, r3 = m[0], m[1], m[2], m[3]

        self.planes[0] = r3 + r0   # Left
        self.planes[1] = r3 - r0   # Right
        self.planes[2] = r3 + r1   # Bottom
        self.planes[3] = r3 - r1   # Top
        self.planes[4] = r3 - r2   # Near (GL_ZERO_TO_ONE)
        self.planes[5] = r2        # Far

        lengths = np.sqrt(np.sum(self.planes[:, 0:3] ** 2, axis=1))
        lengths[lengths < 1e-7] = 1.0
        self.planes /= lengths[:, np.newaxis]
        np.abs(self._planes_xyz, out=self._abs_planes_xyz)

    def cull_aabbs(self, aabbs: np.ndarray, count: int) -> np.ndarray:
        """Return boolean mask (count,) of AABBs inside/intersecting frustum.

        aabbs: (N, 6) float32 [cx, cy, cz, ex, ey, ez].
        """
        if count <= 0:
            self.stats_visible = 0
            self.stats_culled = 0
            return np.zeros(0, dtype=bool)

        count = min(count, len(aabbs))
        centers = aabbs[:count, 0:3]
        extents = aabbs[:count, 3:6]

        d = np.matmul(centers, self._planes_xyz.T) + self._planes_d
        r = np.matmul(extents, self._abs_planes_xyz.T)
        mask = np.all(d >= -r, axis=1)

        self.stats_visible = int(np.count_nonzero(mask))
        self.stats_culled = count - self.stats_visible
        return mask


__all__ = ["FrustumCuller"]
