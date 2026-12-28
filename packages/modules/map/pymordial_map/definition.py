"""Data-driven map definitions and JSON manifest loader (Phase 1).

A map is a collection of named chunks. Each chunk declares its bounds and
either inline scene nodes or a path to a scene file (Core Scene JSON format).
Chunk content is pure CPU data: streaming loads it on a worker thread and the
MapStreamer activates ECS entities on the main thread.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from engine import Scene, SceneNode, deserialize_scene

from pymordial_map.kit import MapKit, expand_scene_nodes


def _bounds_tuple(values: Any) -> tuple[float, float, float, float, float, float]:
    if values is None:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    result = tuple(float(v) for v in values)
    if len(result) != 6:
        raise ValueError("Chunk bounds must be 6 floats (min_x, min_y, min_z, max_x, max_y, max_z)")
    return result  # type: ignore[return-value]


@dataclass(slots=True)
class ChunkDefinition:
    """Describes one streamable chunk of a map."""

    chunk_id: str
    bounds: tuple[float, float, float, float, float, float] = (
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    )
    # Either inline SceneNode dicts or an external scene file (relative to the
    # map manifest directory when loaded from disk).
    nodes: tuple[dict[str, Any], ...] = ()
    source: Optional[str] = None
    depends_on: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    priority: int = 0

    def __post_init__(self) -> None:
        self.chunk_id = str(self.chunk_id)
        self.bounds = _bounds_tuple(self.bounds)
        self.nodes = tuple(dict(n) for n in (self.nodes or ()))
        self.depends_on = tuple(str(v) for v in (self.depends_on or ()))
        self.tags = tuple(str(v) for v in (self.tags or ()))
        if self.source is not None:
            self.source = str(self.source)
        self.priority = int(self.priority)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.chunk_id,
            "bounds": list(self.bounds),
        }
        if self.nodes:
            data["nodes"] = [dict(node) for node in self.nodes]
        if self.source:
            data["source"] = self.source
        if self.depends_on:
            data["depends_on"] = list(self.depends_on)
        if self.tags:
            data["tags"] = list(self.tags)
        if self.priority:
            data["priority"] = self.priority
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChunkDefinition":
        chunk_id = data.get("id", data.get("chunk_id", ""))
        return cls(
            chunk_id=str(chunk_id),
            bounds=_bounds_tuple(data.get("bounds")),
            nodes=tuple(data.get("nodes") or ()),
            source=data.get("source"),
            depends_on=tuple(data.get("depends_on") or ()),
            tags=tuple(data.get("tags") or ()),
            priority=int(data.get("priority", 0) or 0),
        )


@dataclass(slots=True)
class MapDefinition:
    """A data-driven map made of chunks."""

    map_id: str
    chunks: dict[str, ChunkDefinition] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    base_dir: Optional[str] = None
    kit: Optional[MapKit] = None

    def __post_init__(self) -> None:
        if not isinstance(self.chunks, dict):
            self.chunks = {c.chunk_id: c for c in self.chunks}
        only = set()
        for key, chunk in list(self.chunks.items()):
            if not isinstance(chunk, ChunkDefinition):
                chunk = ChunkDefinition.from_dict(chunk)
                self.chunks[key] = chunk
            only.add(chunk.chunk_id)
        if any(key != chunk.chunk_id for key, chunk in self.chunks.items()):
            self.chunks = {chunk.chunk_id: chunk for chunk in self.chunks.values()}

    def add_chunk(self, chunk: ChunkDefinition) -> ChunkDefinition:
        self.chunks[chunk.chunk_id] = chunk
        return chunk

    def has_chunk(self, chunk_id: str) -> bool:
        return str(chunk_id) in self.chunks

    def get_chunk(self, chunk_id: str) -> ChunkDefinition:
        key = str(chunk_id)
        if key not in self.chunks:
            raise KeyError(f"Unknown chunk '{key}' in map '{self.map_id}'")
        return self.chunks[key]

    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(self.chunks.keys())

    def load_chunk_scene(self, chunk_id: str) -> Scene:
        """Load (worker-safe) the CPU scene data for one chunk."""
        definition = self.get_chunk(chunk_id)
        if definition.nodes:
            expanded = expand_scene_nodes(definition.nodes, self.kit)
            nodes = [SceneNode.from_dict(dict(n)) for n in expanded]
            return Scene(
                name=f"{self.map_id}:{definition.chunk_id}",
                nodes=nodes,
                metadata={"map_id": self.map_id, "chunk_id": definition.chunk_id},
            )
        if definition.source:
            path = Path(definition.source)
            if not path.is_absolute() and self.base_dir:
                path = Path(self.base_dir) / path
            raw = path.read_bytes()
            scene = deserialize_scene(raw)
            scene.metadata.setdefault("map_id", self.map_id)
            scene.metadata.setdefault("chunk_id", definition.chunk_id)
            return scene
        return Scene(
            name=f"{self.map_id}:{definition.chunk_id}",
            metadata={"map_id": self.map_id, "chunk_id": definition.chunk_id},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_id": self.map_id,
            "metadata": dict(self.metadata),
            "chunks": [chunk.to_dict() for chunk in self.chunks.values()],
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        base_dir: Optional[str] = None,
        kit: Optional[MapKit] = None,
    ) -> "MapDefinition":
        chunks: dict[str, ChunkDefinition] = {}
        for raw_chunk in data.get("chunks") or ():
            chunk = ChunkDefinition.from_dict(raw_chunk)
            chunks[chunk.chunk_id] = chunk
        return cls(
            map_id=str(data.get("map_id", data.get("id", "map"))),
            chunks=chunks,
            metadata=dict(data.get("metadata") or {}),
            base_dir=base_dir,
            kit=kit,
        )


def serialize_map_definition(definition: MapDefinition) -> bytes:
    return json.dumps(definition.to_dict(), separators=(",", ":")).encode("utf-8")


def deserialize_map_definition(
    data: bytes | str,
    *,
    base_dir: Optional[str] = None,
    kit: Optional[MapKit] = None,
) -> MapDefinition:
    if isinstance(data, (bytes, bytearray)):
        text = bytes(data).decode("utf-8")
    else:
        text = str(data)
    return MapDefinition.from_dict(json.loads(text), base_dir=base_dir, kit=kit)


def load_map_definition(path: str | Path, *, kit: Optional[MapKit] = None) -> MapDefinition:
    manifest_path = Path(path)
    raw = manifest_path.read_bytes()
    return deserialize_map_definition(raw, base_dir=str(manifest_path.parent), kit=kit)


__all__ = [
    "ChunkDefinition",
    "MapDefinition",
    "serialize_map_definition",
    "deserialize_map_definition",
    "load_map_definition",
]
