"""Map triggers and condition-gated chunk activation (Phase 3).

A MapTrigger is an axis-aligned volume evaluated against MapAnchors. Entering
the volume while its optional condition is satisfied triggers chunk loads
(and optional unloads); leaving can unload chunks. Triggers can be one-shot or
re-armable and can supply enter/exit callbacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional


def _bounds6(values) -> tuple[float, float, float, float, float, float]:
    result = tuple(float(v) for v in values)
    if len(result) != 6:
        raise ValueError(
            "Trigger bounds must be 6 floats (min_x, min_y, min_z, max_x, max_y, max_z)"
        )
    return result  # type: ignore[return-value]


@dataclass(slots=True)
class MapTrigger:
    """Box volume that activates/deactivates chunks when an anchor enters."""

    trigger_id: str
    bounds: tuple[float, float, float, float, float, float]
    load_chunks: tuple[str, ...] = ()
    unload_chunks: tuple[str, ...] = ()
    unload_on_exit: tuple[str, ...] = ()
    condition: Optional[Callable[[], bool]] = None
    once: bool = False
    on_enter: Optional[Callable[[Any, "MapTrigger"], None]] = None
    on_exit: Optional[Callable[[Any, "MapTrigger"], None]] = None

    def __post_init__(self) -> None:
        self.trigger_id = str(self.trigger_id)
        self.bounds = _bounds6(self.bounds)
        self.load_chunks = tuple(str(c) for c in (self.load_chunks or ()))
        self.unload_chunks = tuple(str(c) for c in (self.unload_chunks or ()))
        self.unload_on_exit = tuple(str(c) for c in (self.unload_on_exit or ()))
        self.once = bool(self.once)

    def contains(self, position) -> bool:
        x, y, z = float(position[0]), float(position[1]), float(position[2])
        b = self.bounds
        return b[0] <= x <= b[3] and b[1] <= y <= b[4] and b[2] <= z <= b[5]


__all__ = ["MapTrigger"]
