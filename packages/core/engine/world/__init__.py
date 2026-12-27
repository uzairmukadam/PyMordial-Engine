"""World Core.

World owns ECS state and coordinates its runtime lifecycle. Scene/prefab
definitions, spatial indexing and async world streaming live here.
"""

from engine.world.world import World
from engine.world.scene import (
    Prefab,
    Scene,
    SceneNode,
    SpawnPoint,
    deserialize_prefab,
    deserialize_scene,
    instantiate_scene,
    serialize_prefab,
    serialize_scene,
)
from engine.world.spatial_index import SpatialIndex
from engine.world.streaming import (
    ChunkSource,
    ChunkStatus,
    SingleWorldStreamer,
    StaticChunkSource,
    WorldStreamer,
)

__all__ = [
    "World",
    "SpawnPoint",
    "SceneNode",
    "Prefab",
    "Scene",
    "serialize_scene",
    "deserialize_scene",
    "serialize_prefab",
    "deserialize_prefab",
    "instantiate_scene",
    "SpatialIndex",
    "ChunkSource",
    "ChunkStatus",
    "StaticChunkSource",
    "WorldStreamer",
    "SingleWorldStreamer",
]
