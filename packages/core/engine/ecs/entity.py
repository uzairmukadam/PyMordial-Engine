"""Generational entity handle for the ECS.

A stable external identity combining a sparse index and a generation counter.
Destroyed entities are reused with an incremented generation, so stale handles
cannot accidentally address a resurrected entity.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Entity:
    """Immutable, hashable entity identity.

    ``index`` is the sparse slot; ``generation`` is incremented on reuse.
    """

    index: int
    generation: int = 0

    def __str__(self) -> str:
        return f"Entity({self.index}@{self.generation})"

    def __repr__(self) -> str:
        return f"Entity(index={self.index}, generation={self.generation})"


__all__ = ["Entity"]
