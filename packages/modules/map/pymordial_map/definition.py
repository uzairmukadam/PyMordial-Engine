"""Data-driven map definitions (schema v2).

A map is made of cells. Cells can be irregular volumes (explicit bounds) or
generated grid cells (``coords`` derived from the map ``grid``), covering both
open-world partition maps and linear/level-based games.

Chunk content is pure CPU data: streaming loads it on a worker thread and the
MapStreamer activates ECS entities on the main thread.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional

from engine import Scene, SceneNode, deserialize_scene

from pymordial_map.biomes import BiomeDefinition
from pymordial_map.kit import MapKit, expand_scene_nodes, load_prefab_library
from pymordial_map.schema import (
    SCHEMA_VERSION,
    MapValidationError,
    validate_map_dict,
)
from pymordial_map.triggers import MapTrigger


def _bounds_tuple(values: Any) -> tuple[float, float, float, float, float, float]:
    if values is None:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    result = tuple(float(v) for v in values)
    if len(result) != 6:
        raise ValueError(
            "Cell bounds must be 6 floats (min_x, min_y, min_z, max_x, max_y, max_z)"
        )
    return result  # type: ignore[return-value]


@dataclass(slots=True)
class MapGrid:
    """World-partition grid describing cell coordinates and bounds.

    A 2-element ``cell_size`` defines a 2D grid (X/Z cells, Y unbounded in
    bounds — typical open-world/linear flat-land maps). A 3-element size
    defines a 3D grid (X/Y/Z cells — e.g. outer-space streaming).
    """

    cell_size: tuple[float, ...] = (32.0, 32.0)
    origin: tuple[float, ...] = (0.0, 0.0)

    def __post_init__(self) -> None:
        size = tuple(float(v) for v in self.cell_size)
        if len(size) not in (2, 3):
            raise ValueError("MapGrid.cell_size must have 2 or 3 elements")
        if any(v <= 0.0 for v in size):
            raise ValueError("MapGrid.cell_size must be positive")
        origin = tuple(float(v) for v in self.origin)
        if len(origin) == 2 and len(size) == 3:
            origin = (origin[0], 0.0, origin[1])
            # 2 values map to X/Y for a 3D grid is ambiguous; use X/Z for 2D.
        elif len(origin) != len(size):
            raise ValueError("MapGrid.origin must match cell_size dimensions")
        self.cell_size = size
        self.origin = origin

    @property
    def is_3d(self) -> bool:
        return len(self.cell_size) == 3

    def cell_coords(self, position) -> tuple[int, ...]:
        if self.is_3d:
            return (
                int(math.floor((float(position[0]) - self.origin[0]) / self.cell_size[0])),
                int(math.floor((float(position[1]) - self.origin[1]) / self.cell_size[1])),
                int(math.floor((float(position[2]) - self.origin[2]) / self.cell_size[2])),
            )
        return (
            int(math.floor((float(position[0]) - self.origin[0]) / self.cell_size[0])),
            int(math.floor((float(position[2]) - self.origin[1]) / self.cell_size[1])),
        )

    @staticmethod
    def cell_id(coords: tuple[int, ...]) -> str:
        return "_".join(str(int(v)) for v in coords)

    @staticmethod
    def parse_cell_id(cell_id: str) -> Optional[tuple[int, ...]]:
        parts = str(cell_id).split("_")
        if len(parts) not in (2, 3):
            return None
        try:
            return tuple(int(part) for part in parts)
        except ValueError:
            return None

    def cell_bounds(
        self, coords: tuple[int, ...]
    ) -> tuple[float, float, float, float, float, float]:
        if self.is_3d:
            cx, cy, cz = (int(coords[0]), int(coords[1]), int(coords[2]))
            min_x = self.origin[0] + cx * self.cell_size[0]
            min_y = self.origin[1] + cy * self.cell_size[1]
            min_z = self.origin[2] + cz * self.cell_size[2]
            return (
                min_x,
                min_y,
                min_z,
                min_x + self.cell_size[0],
                min_y + self.cell_size[1],
                min_z + self.cell_size[2],
            )
        cx, cz = int(coords[0]), int(coords[1])
        min_x = self.origin[0] + cx * self.cell_size[0]
        min_z = self.origin[1] + cz * self.cell_size[1]
        return (
            min_x,
            -1000.0,
            min_z,
            min_x + self.cell_size[0],
            1000.0,
            min_z + self.cell_size[1],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_size": [self.cell_size[i] for i in range(len(self.cell_size))],
            "origin": [self.origin[i] for i in range(len(self.origin))],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MapGrid":
        return cls(
            cell_size=tuple(data.get("cell_size", (32.0, 32.0))),
            origin=tuple(data.get("origin", (0.0, 0.0))),
        )


@dataclass(slots=True)
class ChunkDefinition:
    """Describes one streamable cell of a map."""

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
    layer: str = "gameplay"
    biome: Optional[str] = None
    coords: Optional[tuple[int, ...]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.chunk_id = str(self.chunk_id)
        self.bounds = _bounds_tuple(self.bounds)
        self.nodes = tuple(dict(n) for n in (self.nodes or ()))
        self.depends_on = tuple(str(v) for v in (self.depends_on or ()))
        self.tags = tuple(str(v) for v in (self.tags or ()))
        if self.source is not None:
            self.source = str(self.source)
        self.priority = int(self.priority)
        self.layer = str(self.layer)
        self.biome = str(self.biome) if self.biome is not None else None
        if self.coords is not None:
            self.coords = tuple(int(v) for v in self.coords)  # type: ignore[assignment]
        self.metadata = dict(self.metadata or {})

    @classmethod
    def grid_cell(
        cls,
        grid: MapGrid,
        coords: tuple[int, ...],
        *,
        chunk_id: Optional[str] = None,
        **kwargs: Any,
    ) -> "ChunkDefinition":
        coords = tuple(int(v) for v in coords)  # type: ignore[assignment]
        return cls(
            chunk_id=chunk_id or MapGrid.cell_id(coords),
            bounds=grid.cell_bounds(coords),
            coords=coords,  # type: ignore[arg-type]
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.chunk_id,
            "bounds": list(self.bounds),
        }
        if self.coords is not None:
            data["coords"] = [int(v) for v in self.coords]
        if self.layer and self.layer != "gameplay":
            data["layer"] = self.layer
        if self.biome is not None:
            data["biome"] = self.biome
        if self.depends_on:
            data["depends_on"] = list(self.depends_on)
        if self.tags:
            data["tags"] = list(self.tags)
        if self.priority:
            data["priority"] = self.priority
        if self.metadata:
            data["metadata"] = dict(self.metadata)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChunkDefinition":
        chunk_id = data.get("id", data.get("chunk_id", ""))
        coords = data.get("coords")
        parsed_coords = tuple(int(v) for v in coords) if coords else None
        return cls(
            chunk_id=str(chunk_id),
            bounds=_bounds_tuple(data.get("bounds")),
            nodes=tuple(data.get("nodes") or ()),
            source=data.get("source"),
            depends_on=tuple(data.get("depends_on") or ()),
            tags=tuple(data.get("tags") or ()),
            priority=int(data.get("priority", 0) or 0),
            layer=str(data.get("layer", "gameplay")),
            biome=(
                str(data["biome"]) if data.get("biome") is not None else None
            ),
            coords=parsed_coords,
            metadata=dict(data.get("metadata") or {}),
        )

    # Content is stored separately from metadata in to_dict; when a cell uses
    # an external scene `source` the nodes are loaded from that file.
    def serialize_content(self) -> dict[str, Any]:
        data = self.to_dict()
        if self.nodes:
            data["nodes"] = [dict(node) for node in self.nodes]
        if self.source:
            data["source"] = self.source
        return data


@dataclass(slots=True)
class MapDefinition:
    """A data-driven map made of streamable cells."""

    map_id: str
    chunks: dict[str, ChunkDefinition] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    base_dir: Optional[str] = None
    kit: Optional[MapKit] = None
    grid: Optional[MapGrid] = None
    layers: dict[str, dict[str, Any]] = field(default_factory=dict)
    biomes: dict[str, BiomeDefinition] = field(default_factory=dict)
    default_biome: Optional[str] = None
    triggers: tuple[MapTrigger, ...] = ()
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.triggers = tuple(
            trigger
            if isinstance(trigger, MapTrigger)
            else MapTrigger.from_dict(trigger)
            for trigger in (self.triggers or ())
        )
        normalized_biomes: dict[str, BiomeDefinition] = {}
        raw_biomes = self.biomes or {}
        if isinstance(raw_biomes, (list, tuple)):
            for entry in raw_biomes:
                biome = (
                    entry
                    if isinstance(entry, BiomeDefinition)
                    else BiomeDefinition.from_dict(entry)
                )
                normalized_biomes[biome.name] = biome
        else:
            for name, cfg in raw_biomes.items():
                if isinstance(cfg, BiomeDefinition):
                    normalized_biomes[str(name)] = cfg
                else:
                    normalized_biomes[str(name)] = BiomeDefinition.from_dict(
                        cfg, name=str(name)
                    )
        self.biomes = normalized_biomes
        if self.default_biome is not None:
            self.default_biome = str(self.default_biome)
        if not isinstance(self.chunks, dict):
            self.chunks = {c.chunk_id: c for c in self.chunks}
        for key, chunk in list(self.chunks.items()):
            if not isinstance(chunk, ChunkDefinition):
                chunk = ChunkDefinition.from_dict(chunk)
                self.chunks[key] = chunk
        if any(key != chunk.chunk_id for key, chunk in self.chunks.items()):
            self.chunks = {chunk.chunk_id: chunk for chunk in self.chunks.values()}
        if self.grid is not None and not isinstance(self.grid, MapGrid):
            self.grid = MapGrid.from_dict(self.grid)
        if self.grid is not None:
            for chunk in self.chunks.values():
                if chunk.coords is not None and chunk.bounds == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0):
                    chunk.bounds = self.grid.cell_bounds(chunk.coords)
        normalized_layers: dict[str, dict[str, Any]] = {}
        for name, cfg in (self.layers or {}).items():
            entry = dict(cfg or {})
            entry["mode"] = str(entry.get("mode", "streamed")).lower()
            normalized_layers[str(name)] = entry
        self.layers = normalized_layers

    @property
    def cells(self) -> dict[str, ChunkDefinition]:
        """Alias for ``chunks`` (cells are the schema v2 concept)."""
        return self.chunks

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

    # ------------------------------------------------------------------ grid helpers
    def cell_at(self, position) -> Optional[str]:
        """Return the cell id containing ``position`` (grid or bounds based)."""
        if self.grid is not None:
            cell_id = MapGrid.cell_id(self.grid.cell_coords(position))
            if cell_id in self.chunks:
                return cell_id
        x, y, z = float(position[0]), float(position[1]), float(position[2])
        for chunk_id, chunk in self.chunks.items():
            b = chunk.bounds
            if b[0] <= x <= b[3] and b[1] <= y <= b[4] and b[2] <= z <= b[5]:
                return chunk_id
        return None

    def grid_cell_id(self, coords: tuple[int, int]) -> str:
        return MapGrid.cell_id(coords)

    # ------------------------------------------------------------------ content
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
        data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "map_id": self.map_id,
            "metadata": dict(self.metadata),
            "cells": [
                chunk.serialize_content() for chunk in self.chunks.values()
            ],
        }
        if self.grid is not None:
            data["grid"] = self.grid.to_dict()
        if self.layers:
            data["layers"] = {k: dict(v) for k, v in self.layers.items()}
        if self.biomes:
            data["biomes"] = {
                name: biome.to_dict() for name, biome in self.biomes.items()
            }
        if self.default_biome is not None:
            data["default_biome"] = self.default_biome
        if self.triggers:
            data["triggers"] = [trigger.to_dict() for trigger in self.triggers]
        return data

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        base_dir: Optional[str] = None,
        kit: Optional[MapKit] = None,
        validate: bool = True,
    ) -> "MapDefinition":
        report = validate_map_dict(data)
        if validate:
            report.raise_if_invalid(source=str(data.get("map_id", "map")))
        grid_data = data.get("grid")
        grid = MapGrid.from_dict(grid_data) if grid_data else None
        raw_cells = data.get("cells", data.get("chunks")) or ()
        if isinstance(raw_cells, Mapping):
            raw_cells = list(raw_cells.values())
        chunks: dict[str, ChunkDefinition] = {}
        for raw_chunk in raw_cells:
            chunk = ChunkDefinition.from_dict(raw_chunk)
            if grid is not None and chunk.coords is not None:
                if chunk.bounds == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0):
                    chunk.bounds = grid.cell_bounds(chunk.coords)
            chunks[chunk.chunk_id] = chunk
        resolved_kit = kit
        if resolved_kit is None:
            prefabs = data.get("prefabs")
            if prefabs:
                prefab_path = Path(prefabs)
                if not prefab_path.is_absolute() and base_dir:
                    prefab_path = Path(base_dir) / prefab_path
                resolved_kit = load_prefab_library(prefab_path)
        return cls(
            map_id=str(data.get("map_id", data.get("id", "map"))),
            chunks=chunks,
            metadata=dict(data.get("metadata") or {}),
            base_dir=base_dir,
            kit=resolved_kit,
            grid=grid,
            layers=dict(data.get("layers") or {}),
            biomes=dict(data.get("biomes") or {}),
            default_biome=(
                str(data["default_biome"])
                if data.get("default_biome") is not None
                else None
            ),
            triggers=tuple(
                MapTrigger.from_dict(raw) for raw in (data.get("triggers") or ())
            ),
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
    "MapGrid",
    "ChunkDefinition",
    "MapDefinition",
    "serialize_map_definition",
    "deserialize_map_definition",
    "load_map_definition",
    "MapValidationError",
]
