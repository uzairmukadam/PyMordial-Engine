"""Physics Core.

High-level Physics API plus a backend-neutral PhysicsDevice contract.
Concrete implementations live in the first-party providers package.

Physics owns the simulation world. Core Resources/ECS must not import Physics.
Application owns both and wires physics into the fixed-step lifecycle.
"""

from engine.physics.device import PhysicsDevice, PhysicsDeviceError
from engine.physics.ecs_sync import PhysicsBody, PhysicsSync
from engine.physics.handles import BodyHandle, ColliderHandle, JointHandle, NULL_HANDLE
from engine.physics.physics import Physics
from engine.physics.types import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    CollisionFilter,
    CollisionLayer,
    CollisionEvent,
    JointDescription,
    JointType,
    OverlapResult,
    QueryFilter,
    RayHit,
    SensorEvent,
    ShapeCastHit,
    PhysicsCapabilities,
)

__all__ = [
    # device
    "PhysicsDevice",
    "PhysicsDeviceError",
    # high-level
    "Physics",
    # handles
    "BodyHandle",
    "ColliderHandle",
    "JointHandle",
    "NULL_HANDLE",
    # types
    "BodyDescription",
    "BodyType",
    "ColliderDescription",
    "ColliderShape",
    "CollisionFilter",
    "CollisionLayer",
    "CollisionEvent",
    "JointDescription",
    "JointType",
    "OverlapResult",
    "QueryFilter",
    "ShapeCastHit",
    "SensorEvent",
    "PhysicsCapabilities",
    # ecs sync
    "PhysicsBody",
    "PhysicsSync",
]
