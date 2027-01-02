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
    """A world position source used by streaming policies.

    ``weight`` allows multiple sources (player, cinematic camera, companion)
    to influence priority ordering; higher weights prefer cells near them.
    """

    def __init__(
        self, provider: Callable[[], Iterable[float]], weight: float = 1.0
    ) -> None:
        self._provider = provider
        self.weight = max(0.001, float(weight))

    def position(self) -> tuple[float, float, float]:
        value = self._provider()
        return (float(value[0]), float(value[1]), float(value[2]))

    @classmethod
    def static(cls, position: Iterable[float], weight: float = 1.0) -> "MapAnchor":
        p = (float(position[0]), float(position[1]), float(position[2]))
        return cls(lambda: p, weight=weight)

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
class SpatialRadiusPolicy(StreamingPolicy):
    """Radius streaming accelerated by a spatial hash for irregular cells.

    Instead of scanning every chunk for distance every frame, candidate chunks
    are gathered from a spatial-hash query around each anchor. Works for
    arbitrary 3D bounds (irregular interiors, corridors, outer-space volumes).
    """

    anchors: list[MapAnchor] = field(default_factory=list)
    load_radius: float = 32.0
    unload_radius: float = 48.0
    max_active: int = 0
    bucket_size: float = 32.0
    _index: object = field(default=None, init=False, repr=False)
    _index_key: tuple = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        if self.load_radius <= 0.0:
            raise ValueError("load_radius must be > 0")
        if self.unload_radius < self.load_radius:
            raise ValueError("unload_radius must be >= load_radius")
        self.anchors = list(self.anchors)
        self.max_active = max(0, int(self.max_active))

    def _ensure_index(self, definition):
        key = (id(definition), float(self.bucket_size))
        if self._index is None or self._index_key != key:
            from pymordial_map.spatial import ChunkSpatialIndex

            self._index = ChunkSpatialIndex(definition, self.bucket_size)
            self._index_key = key
        return self._index

    def evaluate(self, streamer) -> StreamingDecision:
        if not self.anchors:
            return StreamingDecision()
        definition = streamer.definition
        index = self._ensure_index(definition)
        from pymordial_map.spatial import chunk_center_distance

        positions = [anchor.position() for anchor in self.anchors]
        loaded = set(streamer.active_chunks)
        loading = set(streamer.loading_chunks)

        unload: list[str] = []
        distances: dict[str, float] = {}
        for chunk_id in loaded:
            chunk = definition.chunks.get(chunk_id)
            if chunk is None:
                continue
            distance = min(
                chunk_center_distance(chunk, position) for position in positions
            )
            distances[chunk_id] = distance
            if distance > self.unload_radius:
                unload.append(chunk_id)
        kept = [chunk_id for chunk_id in loaded if chunk_id not in unload]

        candidates: set[str] = set()
        for position in positions:
            candidates.update(index.query_sphere(position, self.load_radius))
        scored: list[tuple[float, int, str]] = []
        for chunk_id in candidates:
            if chunk_id in loaded or chunk_id in loading:
                continue
            chunk = definition.chunks.get(chunk_id)
            if chunk is None:
                continue
            distance = min(
                chunk_center_distance(chunk, position) for position in positions
            )
            if distance <= self.load_radius:
                scored.append((distance, -chunk.priority, chunk_id))
        scored.sort()

        capacity: Optional[int] = None
        if self.max_active > 0:
            capacity = max(0, self.max_active - len(kept) - len(loading))
        load: list[str] = []
        for _, _, chunk_id in scored:
            if capacity is not None and len(load) >= capacity:
                break
            load.append(chunk_id)

        if self.max_active > 0 and len(kept) > self.max_active:
            ordered = sorted(
                kept,
                key=lambda cid: distances.get(cid, math.inf),
                reverse=True,
            )
            unload.extend(ordered[: len(kept) - self.max_active])
        return StreamingDecision(tuple(load), tuple(unload))


@dataclass(slots=True)
class GridNeighborhoodPolicy(StreamingPolicy):
    """Grid-native streaming policy with fixed cell rings around anchors.

    Instead of computing distances to every chunk each frame, the policy maps
    each anchor position to its ``MapGrid`` cell (O(1)) and enumerates a fixed
    ring of cell offsets around it. Load/unload decisions use precomputed
    integer offset lists and dictionary lookups only — no per-chunk distance
    math and no sqrt. Ring sets are cached until an anchor crosses a cell
    boundary.
    """

    anchors: list[MapAnchor] = field(default_factory=list)
    # Chebyshev radius in cells for loading (1 = 3x3 block, 2 = 5x5, ...).
    load_radius_cells: int = 1
    # Outer keep radius for hysteresis; must be >= load_radius_cells.
    unload_radius_cells: int = 2
    # Maximum active chunks (loaded + loading); 0 means unlimited.
    max_active: int = 0
    # "square" (Chebyshev), "diamond" (Manhattan) or "circle" (Euclidean
    # squared test on integer offsets).
    shape: str = "square"
    # "auto" uses 3D rings only when the MapGrid has a 3D cell size; "2d" or
    # "3d" force the ring dimensions (3D rings still require a 3D grid).
    dimensions: str = "auto"
    _offset_cache: dict = field(default_factory=dict, init=False, repr=False)
    _ring_cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.load_radius_cells = max(0, int(self.load_radius_cells))
        self.unload_radius_cells = max(
            self.load_radius_cells, int(self.unload_radius_cells)
        )
        self.max_active = max(0, int(self.max_active))
        self.anchors = list(self.anchors)
        self.shape = str(self.shape).lower()
        if self.shape not in ("square", "diamond", "circle"):
            raise ValueError("shape must be 'square', 'diamond' or 'circle'")
        self.dimensions = str(self.dimensions).lower()
        if self.dimensions not in ("auto", "2d", "3d"):
            raise ValueError("dimensions must be 'auto', '2d' or '3d'")

    def _offsets(self, radius: int, use_3d: bool) -> tuple[tuple[int, ...], ...]:
        key = (radius, use_3d)
        cached = self._offset_cache.get(key)
        if cached is not None:
            return cached
        result: list[tuple[int, ...]] = []
        r2 = radius * radius
        if use_3d:
            for dz in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if self.shape == "diamond":
                            if abs(dx) + abs(dy) + abs(dz) > radius:
                                continue
                        elif self.shape == "circle":
                            if dx * dx + dy * dy + dz * dz > r2:
                                continue
                        result.append((dx, dy, dz))
            result.sort(
                key=lambda o: (
                    o[0] * o[0] + o[1] * o[1] + o[2] * o[2],
                    o[2],
                    o[1],
                    o[0],
                )
            )
        else:
            for dz in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if self.shape == "diamond":
                        if abs(dx) + abs(dz) > radius:
                            continue
                    elif self.shape == "circle":
                        if dx * dx + dz * dz > r2:
                            continue
                    result.append((dx, dz))
            result.sort(key=lambda o: (o[0] * o[0] + o[1] * o[1], o[1], o[0]))
        cached = tuple(result)
        self._offset_cache[key] = cached
        return cached

    def _ring_ids(
        self,
        streamer,
        anchor_cells: tuple[tuple[int, ...], ...],
        radius: int,
        use_3d: bool,
    ) -> set[str]:
        cache_key = (anchor_cells, radius, use_3d)
        cached = self._ring_cache.get(cache_key)
        if cached is not None:
            return cached
        definition = streamer.definition
        grid = definition.grid
        chunks = definition.chunks
        offsets = self._offsets(radius, use_3d)
        ids: set[str] = set()
        grid_is_3d = grid.is_3d
        for anchor in anchor_cells:
            if grid_is_3d:
                ax, ay, az = anchor[0], anchor[1], anchor[2]
                if use_3d:
                    for dx, dy, dz in offsets:
                        cell_id = grid.cell_id((ax + dx, ay + dy, az + dz))
                        if cell_id in chunks:
                            ids.add(cell_id)
                else:
                    for dx, dz in offsets:
                        cell_id = grid.cell_id((ax + dx, ay, az + dz))
                        if cell_id in chunks:
                            ids.add(cell_id)
            else:
                ax, az = anchor[0], anchor[1]
                for dx, dz in offsets:
                    cell_id = grid.cell_id((ax + dx, az + dz))
                    if cell_id in chunks:
                        ids.add(cell_id)
        if len(self._ring_cache) > 8:
            self._ring_cache.clear()
        self._ring_cache[cache_key] = ids
        return ids

    def evaluate(self, streamer) -> StreamingDecision:
        definition = streamer.definition
        grid = definition.grid
        if grid is None or not self.anchors:
            return StreamingDecision()
        use_3d = grid.is_3d and self.dimensions != "2d"
        anchor_weights = [
            max(0.001, float(getattr(anchor, "weight", 1.0)))
            for anchor in self.anchors
        ]
        anchor_cells = tuple(
            grid.cell_coords(anchor.position()) for anchor in self.anchors
        )
        desired = self._ring_ids(
            streamer, anchor_cells, self.load_radius_cells, use_3d
        )
        keep = (
            desired
            if self.unload_radius_cells == self.load_radius_cells
            else self._ring_ids(
                streamer, anchor_cells, self.unload_radius_cells, use_3d
            )
        )
        loaded = set(streamer.active_chunks)
        loading = set(streamer.loading_chunks)

        unload = [
            chunk_id for chunk_id in loaded if chunk_id not in keep
        ]

        # Nearest anchors first; simple integer metric on grid offsets.
        def _score(chunk_id: str):
            chunk = definition.chunks[chunk_id]
            coords = chunk.coords
            if coords is None:
                return (10**9, -chunk.priority, chunk_id)
            best = 10**9
            for index, anchor_cell in enumerate(anchor_cells):
                d = sum(
                    (int(c) - int(a)) ** 2
                    for c, a in zip(coords, anchor_cell)
                ) / anchor_weights[index]
                if d < best:
                    best = d
            return (best, -chunk.priority, chunk_id)

        candidates = [
            chunk_id
            for chunk_id in desired
            if chunk_id not in loaded and chunk_id not in loading
        ]
        candidates.sort(key=_score)
        kept = [chunk_id for chunk_id in loaded if chunk_id not in unload]

        capacity: Optional[int] = None
        if self.max_active > 0:
            capacity = max(
                0, self.max_active - len(kept) - len(loading)
            )
            # If nearby cells are waiting to load but the budget is consumed
            # by hysteresis-kept cells behind the camera, release the farthest
            # kept cells early so the needed ring loads immediately.
            if len(candidates) > capacity:
                need = len(candidates) - capacity
                evictable = [cid for cid in kept if cid not in desired]
                evictable.sort(key=_score, reverse=True)
                for chunk_id in evictable[:need]:
                    if chunk_id in kept:
                        kept.remove(chunk_id)
                        unload.append(chunk_id)
                capacity = max(
                    0, self.max_active - len(kept) - len(loading)
                )
        load: list[str] = []
        for chunk_id in candidates:
            if capacity is not None and len(load) >= capacity:
                break
            load.append(chunk_id)

        if self.max_active > 0 and len(kept) > self.max_active:
            kept_sorted = sorted(kept, key=_score)
            extra = len(kept) - self.max_active
            unload.extend(kept_sorted[-extra:])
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
    "SpatialRadiusPolicy",
    "GridNeighborhoodPolicy",
    "LinearPolicy",
]
