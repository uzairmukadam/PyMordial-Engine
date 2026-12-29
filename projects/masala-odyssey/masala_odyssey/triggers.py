"""Small gameplay area triggers for Masala Odyssey."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class AreaTrigger:
    """Spherical area used for proximity interactions and checkpoints."""

    trigger_id: str
    position: tuple[float, float, float]
    radius: float = 3.0

    def __post_init__(self) -> None:
        self.trigger_id = str(self.trigger_id)
        self.position = tuple(float(v) for v in self.position)
        self.radius = max(0.0, float(self.radius))

    def set_position(self, position) -> None:
        self.position = tuple(float(v) for v in position)

    def distance_sq(self, position) -> float:
        dx = float(position[0]) - self.position[0]
        dy = float(position[1]) - self.position[1]
        dz = float(position[2]) - self.position[2]
        return dx * dx + dy * dy + dz * dz

    def contains(self, position) -> bool:
        return self.distance_sq(position) <= self.radius * self.radius


@dataclass(slots=True)
class BoxTrigger:
    """Axis-aligned box area (min_x, min_y, min_z, max_x, max_y, max_z)."""

    trigger_id: str
    bounds: tuple[float, float, float, float, float, float]

    def __post_init__(self) -> None:
        self.trigger_id = str(self.trigger_id)
        self.bounds = tuple(float(v) for v in self.bounds)

    def contains(self, position) -> bool:
        x, y, z = float(position[0]), float(position[1]), float(position[2])
        b = self.bounds
        return b[0] <= x <= b[3] and b[1] <= y <= b[4] and b[2] <= z <= b[5]


__all__ = ["AreaTrigger", "BoxTrigger"]
