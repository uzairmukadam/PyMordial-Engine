"""Chunk streaming policies for Phase 2 (manual, radius, linear).

A policy evaluates the map definition and current streamer state and returns
which chunks should be loaded (in priority order) and which should be unloaded.
MapStreamer applies the decision with concurrency and budget limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Iterable, Optional


class MapAnchor:
    """A world position source used by streaming policies."""

    def __init__(self, provider: Callable[[], Iterable[float]]) -> None:
        self._provider = provider

    def position(self) -> tuple[float, float, float]:
        value = self._provider()
        return (float(value[0]), float(value[1]), float(value[2]))

    @classmethod
    def static(cls, position: Iterable[float]) -> "MapAnchor":
        p = (float(position[0]), float(position[1]), float(position[2]))
        return cls(lambda: p)

    @classmethod
    def from_entity(
        cls,
        app,
        entity,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> "MapAnchor":
        ox, oy, oz = (float(offset[0]), float(offset[1]), float(offset[2]))

        def _pos():
            transform = app.ecs.get_transform(entity)
            if transform is None:
                return (ox, oy, oz)
            p = transform.position
            return (float(p[0]) + ox, float(p[1]) + oy, float(p[2]) + oz)

        return cls(_pos)


@dataclass(slots=True)
class StreamingDecision:
    """Chunks to load (priority order) and unload for this evaluation."""

    load: tuple[str, ...] = ()
    unload: tuple[str, ...] = ()


class StreamingPolicy:
    """Base protocol for chunk streaming policies."""

    def evaluate(self, streamer) -> StreamingDecision:
        raise NotImplementedError


class ManualPolicy(StreamingPolicy):
    """No automatic streaming; chunks are loaded/unloaded manually."""

    def evaluate(self, streamer) -> StreamingDecision:
        return StreamingDecision()


@dataclass(slots=True)
class RadiusPolicy(StreamingPolicy):
    """Hysteresis radius streaming around one or more anchors."""

    anchors: list[MapAnchor] = field(default_factory=list)
    load_radius: float = 32.0
    unload_radius: float = 48.0
    # Maximum active chunks (loaded + loading); 0 means unlimited.
    max_active: int = 0

    def __post_init__(self) -> None:
        if self.load_radius <= 0.0:
            raise ValueError("load_radius must be > 0")
        if self.unload_radius < self.load_radius:
            raise ValueError("unload_radius must be >= load_radius")
        self.anchors = list(self.anchors)

    @staticmethod
    def _center_distance(bounds, points) -> float:
        cx = (bounds[0] + bounds[3]) * 0.5
        cy = (bounds[1] + bounds[4]) * 0.5
        cz = (bounds[2] + bounds[5]) * 0.5
        return min(
            math.sqrt((cx - p[0]) ** 2 + (cy - p[1]) ** 2 + (cz - p[2]) ** 2)
            for p in points
        )

    def evaluate(self, streamer) -> StreamingDecision:
        if not self.anchors:
            return StreamingDecision()
        positions = [anchor.position() for anchor in self.anchors]
        definition = streamer.definition
        distances = {
            chunk_id: self._center_distance(chunk.bounds, positions)
            for chunk_id, chunk in definition.chunks.items()
        }
        loaded = set(streamer.active_chunks)
        loading = set(streamer.loading_chunks)
        unload: list[str] = []
        for chunk_id in loaded:
            if distances.get(chunk_id, math.inf) > self.unload_radius:
                unload.append(chunk_id)
        kept = [chunk_id for chunk_id in loaded if chunk_id not in unload]

        candidates = []
        for chunk_id, chunk in definition.chunks.items():
            if chunk_id in loaded or chunk_id in loading:
                continue
            distance = distances[chunk_id]
            if distance <= self.load_radius:
                candidates.append((distance, -chunk.priority, chunk_id))
        candidates.sort()

        capacity: Optional[int] = None
        if self.max_active > 0:
            capacity = max(0, self.max_active - len(kept) - len(loading))
        load: list[str] = []
        for _, _, chunk_id in candidates:
            if capacity is not None and len(load) >= capacity:
                break
            load.append(chunk_id)

        if self.max_active > 0 and len(kept) > self.max_active:
            ordered = sorted(kept, key=lambda cid: distances[cid], reverse=True)
            extra = len(kept) - self.max_active
            unload.extend(ordered[:extra])
        return StreamingDecision(tuple(load), tuple(unload))


@dataclass(slots=True)
class LinearPolicy(StreamingPolicy):
    """Ordered chunk progression: load current window, unload the rest.

    The current chunk can follow an anchor (the chunk whose XY/Z bounds contain
    the anchor position, or the nearest chunk center) or be set manually via
    ``set_current``.
    """

    order: tuple[str, ...] = ()
    anchor: Optional[MapAnchor] = None
    behind: int = 1
    ahead: int = 1
    current_index: int = 0

    def __post_init__(self) -> None:
        self.order = tuple(str(c) for c in self.order)
        self.behind = max(0, int(self.behind))
        self.ahead = max(0, int(self.ahead))

    def set_current(self, index_or_id: int | str) -> None:
        if isinstance(index_or_id, str):
            if index_or_id not in self.order:
                raise KeyError(f"Chunk '{index_or_id}' not in linear order")
            self.current_index = self.order.index(index_or_id)
        else:
            self.current_index = max(0, int(index_or_id))

    def _resolve_index(self, streamer) -> int:
        order = self.order or streamer.definition.chunk_ids()
        if not order:
            return 0
        if self.anchor is not None:
            position = self.anchor.position()
            best_index = self.current_index
            best_distance = math.inf
            for index, chunk_id in enumerate(order):
                bounds = streamer.definition.get_chunk(chunk_id).bounds
                cx = (bounds[0] + bounds[3]) * 0.5
                cy = (bounds[1] + bounds[4]) * 0.5
                cz = (bounds[2] + bounds[5]) * 0.5
                if (
                    bounds[0] <= position[0] <= bounds[3]
                    and bounds[2] <= position[2] <= bounds[5]
                ):
                    return index
                distance = (cx - position[0]) ** 2 + (cy - position[1]) ** 2 + (cz - position[2]) ** 2
                if distance < best_distance:
                    best_distance = distance
                    best_index = index
            return best_index
        return self.current_index

    def evaluate(self, streamer) -> StreamingDecision:
        order = self.order or streamer.definition.chunk_ids()
        if not order:
            return StreamingDecision()
        current = max(0, min(len(order) - 1, self._resolve_index(streamer)))
        start = max(0, current - self.behind)
        end = min(len(order), current + self.ahead + 1)
        desired = order[start:end]
        desired_set = set(desired)
        loaded = set(streamer.active_chunks)
        loading = set(streamer.loading_chunks)
        # Load the current chunk first, then forward, then behind.
        ordered_load = []
        for index in range(current, end):
            ordered_load.append(order[index])
        for index in range(current - 1, start - 1, -1):
            ordered_load.append(order[index])
        load = tuple(
            chunk_id
            for chunk_id in ordered_load
            if chunk_id not in loaded and chunk_id not in loading
        )
        unload = tuple(chunk_id for chunk_id in loaded if chunk_id not in desired_set)
        return StreamingDecision(load, unload)


__all__ = [
    "MapAnchor",
    "StreamingDecision",
    "StreamingPolicy",
    "ManualPolicy",
    "RadiusPolicy",
    "LinearPolicy",
]
