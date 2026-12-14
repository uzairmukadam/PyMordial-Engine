"""Backend-neutral Physics concepts (NC-4A).

These enums/types express physics concepts, not renamed Rapier calls. The
Rapier backend translates them to backend-specific values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntFlag


class BodyType(Enum):
    """Rigid-body simulation type."""

    STATIC = "static"      # ECS/game transform is authoritative; never moves
    DYNAMIC = "dynamic"    # Physics is authoritative after simulation
    KINEMATIC = "kinematic"  # ECS/game drives target motion; physics resolves


class ColliderShape(Enum):
    """Supported 3D collider shapes."""

    BOX = "box"
    SPHERE = "sphere"
    CAPSULE = "capsule"
    CONVEX_HULL = "convex_hull"
    TRIANGLE_MESH = "triangle_mesh"


class CollisionLayer(IntFlag):
    """Generic collision layer/group. Core understands no game semantics."""

    DEFAULT = 1 << 0
    LAYER_1 = 1 << 1
    LAYER_2 = 1 << 2
    LAYER_3 = 1 << 3
    LAYER_4 = 1 << 4
    LAYER_5 = 1 << 5
    LAYER_6 = 1 << 6
    LAYER_7 = 1 << 7
    ALL = 0xFFFFFFFF


@dataclass(frozen=True, slots=True)
class CollisionFilter:
    """Generic collision filtering.

    ``layers``: layers this collider belongs to.
    ``mask``: layers this collider collides with.
    A collision occurs when (a.layers & b.mask) != 0 and (b.layers & a.mask) != 0.
    """

    layers: CollisionLayer = CollisionLayer.DEFAULT
    mask: CollisionLayer = CollisionLayer.ALL


@dataclass(frozen=True, slots=True)
class BodyDescription:
    """Configuration for creating a rigid body."""

    body_type: BodyType = BodyType.DYNAMIC
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # [x,y,z,w]
    linear_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gravity_scale: float = 1.0
    linear_damping: float = 0.0
    angular_damping: float = 0.0
    can_sleep: bool = True
    is_sensor: bool = False


@dataclass(frozen=True, slots=True)
class ColliderDescription:
    """Configuration for creating a collider attached to a body."""

    shape: ColliderShape = ColliderShape.BOX
    # Box: (half_x, half_y, half_z); Sphere: (radius,); Capsule: (half_height, radius)
    dimensions: tuple[float, ...] = (1.0, 1.0, 1.0)
    # Convex hull: flat [x,y,z,...] vertex list; Triangle mesh: (vertices, indices)
    vertices: tuple[float, ...] = ()
    indices: tuple[int, ...] = ()
    density: float = 1.0
    friction: float = 0.5
    restitution: float = 0.0
    is_sensor: bool = False
    filter: CollisionFilter = field(default_factory=CollisionFilter)
    # Local offset relative to the body (compound collider support).
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    offset_rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class RayHit:
    """Result of a raycast query."""

    collider: ColliderHandle
    body: BodyHandle
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    distance: float


@dataclass(frozen=True, slots=True)
class OverlapResult:
    """Result of an overlap/intersection query."""

    collider: ColliderHandle
    body: BodyHandle


@dataclass(frozen=True, slots=True)
class CollisionEvent:
    """A collision started or stopped between two colliders."""

    collider_a: ColliderHandle
    collider_b: ColliderHandle
    body_a: BodyHandle
    body_b: BodyHandle
    started: bool  # True = started, False = stopped


@dataclass(frozen=True, slots=True)
class SensorEvent:
    """A sensor intersection started or stopped."""

    sensor: ColliderHandle
    sensor_body: BodyHandle
    other: ColliderHandle
    other_body: BodyHandle
    started: bool


@dataclass(frozen=True, slots=True)
class PhysicsCapabilities:
    """Read-only physics backend capabilities."""

    backend: str
    ccd: bool
    continuous_detection: bool


__all__ = [
    "BodyType",
    "ColliderShape",
    "CollisionLayer",
    "CollisionFilter",
    "BodyDescription",
    "ColliderDescription",
    "RayHit",
    "OverlapResult",
    "CollisionEvent",
    "SensorEvent",
    "PhysicsCapabilities",
]
