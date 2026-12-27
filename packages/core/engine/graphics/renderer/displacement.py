from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DisplacementMode(str, Enum):
    NONE = "none"
    POM = "pom"
    SILHOUETTE_POM = "silhouette_pom"
    TESSELLATION = "tessellation"


@dataclass(slots=True)
class DisplacementSettings:
    mode: DisplacementMode = DisplacementMode.NONE
    height_texture: str | None = None
    height_scale: float = 0.08
    height_bias: float = 0.5
    min_steps: int = 8
    max_steps: int = 64
    self_shadow_strength: float = 0.0

    def validate(self) -> None:
        self.height_scale = max(0.0, float(self.height_scale))
        self.height_bias = max(0.0, min(1.0, float(self.height_bias)))
        self.min_steps = max(1, int(self.min_steps))
        self.max_steps = max(self.min_steps, int(self.max_steps))
        self.self_shadow_strength = max(0.0, min(1.0, float(self.self_shadow_strength)))


def reference_pom_uv(
    uv: tuple[float, float],
    view_tangent: tuple[float, float, float],
    height_scale: float,
    steps: int,
) -> tuple[float, float]:
    steps = max(1, int(steps))
    hx, hy = uv
    vz = max(0.05, abs(float(view_tangent[2])))
    dx = float(view_tangent[0]) / vz * height_scale / steps
    dy = float(view_tangent[1]) / vz * height_scale / steps
    return (hx - dx * steps * 0.5, hy - dy * steps * 0.5)
