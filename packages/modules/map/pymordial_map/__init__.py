"""Data-driven chunked map streaming module."""

from pymordial_map.biomes import BiomeDefinition
from pymordial_map.definition import (
    ChunkDefinition,
    MapDefinition,
    MapGrid,
    deserialize_map_definition,
    load_map_definition,
    serialize_map_definition,
)
from pymordial_map.kit import MapKit, expand_scene_nodes, load_prefab_library
from pymordial_map.map import (
    MapChunk,
    MapChunkSource,
    MapComponentRegistry,
    MapModule,
    MapStreamer,
)
from pymordial_map.policies import (
    GridNeighborhoodPolicy,
    LinearPolicy,
    ManualPolicy,
    MapAnchor,
    RadiusPolicy,
    SpatialRadiusPolicy,
    StreamingDecision,
    StreamingPolicy,
)
from pymordial_map.spatial import ChunkSpatialIndex
from pymordial_map.schema import (
    SCHEMA_VERSION,
    MapValidationError,
    ValidationReport,
    validate_map_dict,
)
from pymordial_map.triggers import MapTrigger

__all__ = [
    "BiomeDefinition",
    "SCHEMA_VERSION",
    "MapValidationError",
    "ValidationReport",
    "validate_map_dict",
    "MapGrid",
    "ChunkDefinition",
    "MapDefinition",
    "serialize_map_definition",
    "deserialize_map_definition",
    "load_map_definition",
    "MapChunk",
    "MapChunkSource",
    "MapComponentRegistry",
    "MapStreamer",
    "MapModule",
    "MapAnchor",
    "StreamingDecision",
    "StreamingPolicy",
    "ManualPolicy",
    "RadiusPolicy",
    "SpatialRadiusPolicy",
    "GridNeighborhoodPolicy",
    "LinearPolicy",
    "ChunkSpatialIndex",
    "MapTrigger",
    "MapKit",
    "load_prefab_library",
    "expand_scene_nodes",
]
