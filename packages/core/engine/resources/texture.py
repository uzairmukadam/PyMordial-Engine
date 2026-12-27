"""CPU-side texture/image resource representation.

A CPU texture holds pixel data and metadata for future GPU upload. It contains
no GPU texture, sampler, texture unit, or framebuffer objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True, slots=True)
class MipLevel:
    """A single mip level of a CPU texture."""

    width: int
    height: int
    data: np.ndarray  # contiguous (h, w, channels) uint8


@dataclass(slots=True)
class CpuTexture:
    """CPU-side texture data.

    Attributes:
        width: base level width.
        height: base level height.
        format: descriptive format string (e.g. "rgba8", "rgb8", "r8").
        mip_levels: ordered mip levels, level 0 is the base.
    """

    width: int
    height: int
    format: str
    mip_levels: list[MipLevel] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("texture dimensions must be positive")
        if not self.mip_levels:
            raise ValueError("at least one mip level (base) is required")
        base = self.mip_levels[0]
        if base.width != self.width or base.height != self.height:
            raise ValueError("base mip level dimensions must match width/height")

    @property
    def base(self) -> MipLevel:
        return self.mip_levels[0]

    @property
    def mip_count(self) -> int:
        return len(self.mip_levels)

    @property
    def channels(self) -> int:
        return int(self.base.data.shape[2]) if self.base.data.ndim == 3 else 1

    @property
    def base_bytes(self) -> bytes:
        return np.ascontiguousarray(self.base.data).tobytes()


__all__ = ["CpuTexture", "MipLevel"]
