"""Physics Core (NC-4A).

High-level Physics API plus a backend-neutral PhysicsDevice contract. The
pure-Python reference backend lives in engine.physics.backend.pure; a Rapier
backend can be added later behind the same boundary.

Physics owns the simulation world. Core Resources/ECS must not import Physics.
Application owns both and wires physics into the fixed-step lifecycle.
"""

from engine.physics.device import PhysicsDevice, PhysicsDeviceError
from engine.physics.ecs_sync import PhysicsBody, PhysicsSync
from engine.physics.handles import BodyHandle, ColliderHandle, NULL_HANDLE
from engine.physics.physics import Physics
from engine.physics.types import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    CollisionFilter,
    CollisionLayer,
    CollisionEvent,
    OverlapResult,
    RayHit,
    SensorEvent,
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
    "NULL_HANDLE",
    # types
    "BodyDescription",
    "BodyType",
    "ColliderDescription",
    "ColliderShape",
    "CollisionFilter",
    "CollisionLayer",
    "CollisionEvent",
    "OverlapResult",
    "SensorEvent",
    "PhysicsCapabilities",
    # ecs sync
    "PhysicsBody",
    "PhysicsSync",
]
