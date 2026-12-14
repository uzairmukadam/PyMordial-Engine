"""Generic, data-oriented ECS foundation for the engine core.

ECS owns entity/component/transform data. Future Graphics owns render state;
future Physics owns body/collider state. ECS owns none of those.
"""

from engine.ecs.allocator import EntityAllocator
from engine.ecs.components import ComponentStorage
from engine.ecs.entity import Entity
from engine.ecs.transforms import (
    TransformStorage,
    TransformView,
    quat_identity,
    quat_multiply,
    quat_normalize,
    quat_to_mat3,
    trs_to_mat4,
)
from engine.ecs.world import World

__all__ = [
    "Entity",
    "EntityAllocator",
    "ComponentStorage",
    "World",
    "TransformStorage",
    "TransformView",
    "quat_identity",
    "quat_multiply",
    "quat_normalize",
    "quat_to_mat3",
    "trs_to_mat4",
]
