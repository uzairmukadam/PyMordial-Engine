from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GEAAQuality(str, Enum):
    OFF = "off"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(slots=True)
class GEAAConfig:
    quality: GEAAQuality = GEAAQuality.MEDIUM
    fxaa_cleanup: bool = True

    @property
    def enabled(self) -> bool:
        return self.quality is not GEAAQuality.OFF


def internal_edge(depth_delta: float, normal_delta: float, identity_delta: int) -> bool:
    """Conservative edge classification for geometry-aware resolve."""
    if identity_delta != 0:
        return True
    if depth_delta > 1e-3:
        return True
    return normal_delta > 0.35
