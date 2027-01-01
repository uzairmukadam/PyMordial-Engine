"""Map triggers and volumes (schema v2).

A trigger is a world-space volume (box or sphere) evaluated against streaming
anchors. Entering/leaving can load or unload cells, set map state and dispatch
named game events (cutscenes, dialog, gates, ...). Triggers can be one-shot,
cooldown-limited and condition-gated, and may run enter/exit/stay callbacks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional


def _bounds6(values) -> tuple[float, float, float, float, float, float]:
    result = tuple(float(v) for v in values)
    if len(result) != 6:
        raise ValueError(
            "Trigger bounds must be 6 floats (min_x, min_y, min_z, max_x, max_y, max_z)"
        )
    return result  # type: ignore[return-value]


def _vec3(values, default=(0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    if values is None:
        return default
    result = tuple(float(v) for v in values)
    if len(result) != 3:
        raise ValueError("Trigger center must be 3 floats (x, y, z)")
    return result  # type: ignore[return-value]


@dataclass(slots=True)
class MapTrigger:
    """A volume that activates map actions/events when an anchor enters."""

    trigger_id: str
    bounds: tuple[float, float, float, float, float, float] = (
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    )
    load_chunks: tuple[str, ...] = ()
    unload_chunks: tuple[str, ...] = ()
    unload_on_exit: tuple[str, ...] = ()
    events: tuple[str, ...] = ()
    set_state: dict[str, Any] = field(default_factory=dict)
    condition: Optional[Callable[[], bool]] = None
    once: bool = False
    cooldown: float = 0.0
    shape: str = "box"  # "box" or "sphere"
    center: Optional[tuple[float, float, float]] = None
    radius: float = 0.0
    enabled: bool = True
    biome: Optional[str] = None
    on_enter: Optional[Callable[..., None]] = None
    on_exit: Optional[Callable[..., None]] = None
    on_stay: Optional[Callable[..., None]] = None

    def __post_init__(self) -> None:
        self.trigger_id = str(self.trigger_id)
        self.bounds = _bounds6(self.bounds or (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.load_chunks = tuple(str(c) for c in (self.load_chunks or ()))
        self.unload_chunks = tuple(str(c) for c in (self.unload_chunks or ()))
        self.unload_on_exit = tuple(str(c) for c in (self.unload_on_exit or ()))
        self.events = tuple(str(e) for e in (self.events or ()))
        self.set_state = dict(self.set_state or {})
        self.once = bool(self.once)
        self.cooldown = max(0.0, float(self.cooldown))
        self.shape = str(self.shape).lower()
        if self.shape not in ("box", "sphere"):
            raise ValueError("Trigger shape must be 'box' or 'sphere'")
        self.center = _vec3(self.center) if self.center is not None else None
        self.radius = max(0.0, float(self.radius))
        self.enabled = bool(self.enabled)
        self.biome = str(self.biome) if self.biome is not None else None
        if self.shape == "sphere":
            if self.center is None:
                b = self.bounds
                self.center = (
                    (b[0] + b[3]) * 0.5,
                    (b[1] + b[4]) * 0.5,
                    (b[2] + b[5]) * 0.5,
                )
            if self.radius <= 0.0:
                b = self.bounds
                self.radius = max(
                    (b[3] - b[0]) * 0.5,
                    (b[4] - b[1]) * 0.5,
                    (b[5] - b[2]) * 0.5,
                )

    def contains(self, position) -> bool:
        x, y, z = float(position[0]), float(position[1]), float(position[2])
        if self.shape == "sphere":
            c = self.center or (0.0, 0.0, 0.0)
            dx, dy, dz = x - c[0], y - c[1], z - c[2]
            return dx * dx + dy * dy + dz * dz <= self.radius * self.radius
        b = self.bounds
        return b[0] <= x <= b[3] and b[1] <= y <= b[4] and b[2] <= z <= b[5]

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"id": self.trigger_id, "shape": self.shape}
        if self.shape == "sphere":
            data["center"] = list(self.center or (0.0, 0.0, 0.0))
            data["radius"] = self.radius
        else:
            data["bounds"] = list(self.bounds)
        if self.load_chunks:
            data["load_chunks"] = list(self.load_chunks)
        if self.unload_chunks:
            data["unload_chunks"] = list(self.unload_chunks)
        if self.unload_on_exit:
            data["unload_on_exit"] = list(self.unload_on_exit)
        if self.events:
            data["events"] = list(self.events)
        if self.set_state:
            data["set_state"] = dict(self.set_state)
        if self.once:
            data["once"] = True
        if self.cooldown:
            data["cooldown"] = self.cooldown
        if not self.enabled:
            data["enabled"] = False
        if self.biome is not None:
            data["biome"] = self.biome
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MapTrigger":
        trigger_id = data.get("id", data.get("trigger_id", ""))
        shape = str(data.get("shape", "box")).lower()
        center = data.get("center", data.get("position"))
        return cls(
            trigger_id=str(trigger_id),
            bounds=_bounds6(data.get("bounds", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
            if data.get("bounds") is not None
            else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            load_chunks=tuple(data.get("load_chunks") or ()),
            unload_chunks=tuple(data.get("unload_chunks") or ()),
            unload_on_exit=tuple(data.get("unload_on_exit") or ()),
            events=tuple(data.get("events") or ()),
            set_state=dict(data.get("set_state") or {}),
            once=bool(data.get("once", False)),
            cooldown=float(data.get("cooldown", 0.0) or 0.0),
            shape=shape,
            center=_vec3(center) if center is not None else None,
            radius=float(data.get("radius", 0.0) or 0.0),
            enabled=bool(data.get("enabled", True)),
            biome=str(data["biome"]) if data.get("biome") is not None else None,
        )


__all__ = ["MapTrigger"]
