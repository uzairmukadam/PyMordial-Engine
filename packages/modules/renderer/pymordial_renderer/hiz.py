from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(slots=True)
class HiZDiagnostics:
    enabled: bool = True
    mip_count: int = 0
    build_count: int = 0
    query_count: int = 0
    coarse_reject_count: int = 0
    fine_test_count: int = 0


class HiZPyramid:
    """CPU-verified conservative Hi-Z hierarchy with GPU-build resource seam."""

    def __init__(self, width: int, height: int) -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.mip_count = max(1, int(math.floor(math.log2(max(self.width, self.height)))) + 1)
        self.diagnostics = HiZDiagnostics(mip_count=self.mip_count)
        self._mips: list[np.ndarray] = []

    def resize(self, width: int, height: int) -> bool:
        """Update pyramid dimensions and mip count for a new source size.

        Returns True when the dimensions changed. Cached CPU reference mips
        are invalidated because they no longer match the source depth.
        """
        width = max(1, int(width))
        height = max(1, int(height))
        if width == self.width and height == self.height:
            return False
        self.width = width
        self.height = height
        self.mip_count = max(1, int(math.floor(math.log2(max(self.width, self.height)))) + 1)
        self.diagnostics.mip_count = self.mip_count
        self._mips = []
        return True

    def mip_dimensions(self) -> tuple[tuple[int, int], ...]:
        result = []
        width, height = self.width, self.height
        for _ in range(self.mip_count):
            result.append((width, height))
            width = max(1, (width + 1) // 2)
            height = max(1, (height + 1) // 2)
        return tuple(result)

    def build_reference(self, depth: np.ndarray) -> tuple[np.ndarray, ...]:
        """Deterministic CPU reference for reduction and tests; normal GPU path uses mips."""
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim != 2:
            raise ValueError("depth must be a 2D array")
        mips = [np.array(depth, copy=True)]
        for _ in range(1, self.mip_count):
            previous = mips[-1]
            h, w = previous.shape
            nh, nw = max(1, (h + 1) // 2), max(1, (w + 1) // 2)
            reduced = np.full((nh, nw), 1.0, dtype=np.float32)
            for y in range(nh):
                for x in range(nw):
                    block = previous[y * 2:min(h, y * 2 + 2), x * 2:min(w, x * 2 + 2)]
                    reduced[y, x] = float(np.min(block))
            mips.append(reduced)
        self._mips = mips
        self.diagnostics.build_count += 1
        return tuple(mips)

    def conservative_reject(self, depth_value: float, mip_value: float) -> bool:
        """Return True when the ray is conservatively in front of the cell.

        Hi-Z stores the minimum (nearest) depth in each cell. A ray sample
        whose depth is smaller than that minimum is closer to the camera than
        every surface in the cell, so the cell is empty and can be skipped.
        A ray at or behind the minimum depth must be fine-tested.
        """
        self.diagnostics.query_count += 1
        rejected = float(depth_value) < float(mip_value)
        if rejected:
            self.diagnostics.coarse_reject_count += 1
        else:
            self.diagnostics.fine_test_count += 1
        return rejected
