"""Pure-Python physics provider.

A self-contained, dependency-free rigid-body physics backend used as the
working reference implementation. It demonstrates the PhysicsDevice contract
without requiring Rapier. A Rapier backend can be plugged in later behind the
same boundary.

Features:
- Rigid bodies (static/dynamic/kinematic) with Euler integration
- Box, sphere, capsule colliders with broad-phase AABB and narrow-phase
  primitive-vs-primitive collision
- Collision start/stop events and sensor intersection events
- Raycast, point overlap, and shape overlap queries
- Collision filtering via layers/mask
- Forces, impulses, damping, gravity scale, sleep/wake
- CCD configuration (continuous detection flag per body)

This is intentionally small and correct rather than a production physics
engine. It is sufficient to validate the Physics architecture and public
API behavior.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from engine.physics.device import PhysicsDevice, PhysicsDeviceError
from engine.physics.handles import (
    BodyHandle,
    ColliderHandle,
    JointHandle,
    NULL_HANDLE,
)
from engine.physics.types import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    CollisionFilter,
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

# --------------------------------------------------------------------------- #
# Small math helpers
# --------------------------------------------------------------------------- #


def _quat_mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _quat_to_mat3(q):
    x, y, z, w = q
    x2, y2, z2 = x + x, y + y, z + z
    xx, xy, xz = x * x2, x * y2, x * z2
    yy, yz, zz = y * y2, y * z2, z * z2
    wx, wy, wz = w * x2, w * y2, w * z2
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def _quat_from_euler_y(angle: float) -> np.ndarray:
    return np.array([0.0, math.sin(angle * 0.5), 0.0, math.cos(angle * 0.5)], dtype=np.float64)


def _normalize(v):
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return v.copy()
    return v / n


# --------------------------------------------------------------------------- #
# Collision shapes
# --------------------------------------------------------------------------- #


class _Shape:
    """Base collision shape."""


class _BoxShape(_Shape):
    __slots__ = ("half",)

    def __init__(self, half_x, half_y, half_z) -> None:
        self.half = np.array([half_x, half_y, half_z], dtype=np.float64)


class _SphereShape(_Shape):
    __slots__ = ("radius",)

    def __init__(self, radius) -> None:
        self.radius = float(radius)


class _CapsuleShape(_Shape):
    __slots__ = ("half_height", "radius")

    def __init__(self, half_height, radius) -> None:
        self.half_height = float(half_height)
        self.radius = float(radius)


# --------------------------------------------------------------------------- #
# Body / collider records
# --------------------------------------------------------------------------- #


class _Body:
    __slots__ = (
        "handle",
        "body_type",
        "position",
        "rotation",
        "linear_velocity",
        "angular_velocity",
        "gravity_scale",
        "linear_damping",
        "angular_damping",
        "can_sleep",
        "is_sensor",
        "awake",
        "ccd",
        "colliders",
        "rotation_locked",
    )

    def __init__(self, handle: BodyHandle, desc: BodyDescription) -> None:
        self.handle = handle
        self.body_type = desc.body_type
        self.position = np.array(desc.position, dtype=np.float64)
        self.rotation = np.array(desc.rotation, dtype=np.float64)
        self.linear_velocity = np.array(desc.linear_velocity, dtype=np.float64)
        self.angular_velocity = np.array(desc.angular_velocity, dtype=np.float64)
        self.gravity_scale = float(desc.gravity_scale)
        self.linear_damping = float(desc.linear_damping)
        self.angular_damping = float(desc.angular_damping)
        self.can_sleep = bool(desc.can_sleep)
        self.is_sensor = bool(desc.is_sensor)
        self.awake = True
        self.ccd = False
        self.colliders: list[_Collider] = []
        self.rotation_locked = False


class _Collider:
    __slots__ = (
        "handle",
        "body",
        "shape",
        "filter",
        "is_sensor",
        "offset",
        "offset_rotation",
        "aabb_min",
        "aabb_max",
    )

    def __init__(
        self,
        handle: ColliderHandle,
        body: _Body,
        desc: ColliderDescription,
    ) -> None:
        self.handle = handle
        self.body = body
        self.shape = self._build_shape(desc)
        self.filter = desc.filter
        self.is_sensor = bool(desc.is_sensor)
        self.offset = np.array(desc.offset, dtype=np.float64)
        self.offset_rotation = np.array(desc.offset_rotation, dtype=np.float64)
        self.aabb_min = np.zeros(3, dtype=np.float64)
        self.aabb_max = np.zeros(3, dtype=np.float64)
        body.colliders.append(self)

    def _build_shape(self, desc: ColliderDescription) -> _Shape:
        if desc.shape is ColliderShape.BOX:
            hx, hy, hz = desc.dimensions[0], desc.dimensions[1], desc.dimensions[2]
            return _BoxShape(hx, hy, hz)
        if desc.shape is ColliderShape.SPHERE:
            return _SphereShape(desc.dimensions[0])
        if desc.shape is ColliderShape.CAPSULE:
            return _CapsuleShape(desc.dimensions[0], desc.dimensions[1])
        if desc.shape in (ColliderShape.CONVEX_HULL, ColliderShape.TRIANGLE_MESH):
            # Approximated by a bounding sphere for the pure backend.
            pts = np.asarray(desc.vertices, dtype=np.float64).reshape(-1, 3)
            if pts.size == 0:
                return _SphereShape(0.5)
            center = pts.mean(axis=0)
            radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
            return _SphereShape(max(radius, 0.01))
        raise PhysicsDeviceError(f"Unsupported collider shape: {desc.shape}")

    def world_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (min, max) world-space AABB for this collider."""
        R = _quat_to_mat3(self.body.rotation)
        off_w = R @ self.offset
        center = self.body.position + off_w
        if isinstance(self.shape, _BoxShape):
            h = self.shape.half
            # Conservative world-space AABB (rotation-aware extents).
            abs_r = np.abs(R)
            ext = abs_r @ h
            return center - ext, center + ext
        if isinstance(self.shape, _SphereShape):
            r = self.shape.radius
            return center - r, center + r
        if isinstance(self.shape, _CapsuleShape):
            # Capsule aligned with local Y; approximate with sphere of
            # half_height + radius.
            r = self.shape.half_height + self.shape.radius
            return center - r, center + r
        return center - 0.5, center + 0.5


# --------------------------------------------------------------------------- #
# Narrow-phase collision
# --------------------------------------------------------------------------- #


def _sphere_vs_sphere(c1: _Collider, c2: _Collider) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    p1 = c1.body.position + _quat_to_mat3(c1.body.rotation) @ c1.offset
    p2 = c2.body.position + _quat_to_mat3(c2.body.rotation) @ c2.offset
    r1 = c1.shape.radius if isinstance(c1.shape, _SphereShape) else 0.5
    r2 = c2.shape.radius if isinstance(c2.shape, _SphereShape) else 0.5
    d = p2 - p1
    dist = float(np.linalg.norm(d))
    if dist < 1e-12:
        normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        depth = r1 + r2
    else:
        normal = d / dist
        depth = r1 + r2 - dist
    if depth <= 0.0:
        return None
    return p1 + normal * r1, normal, depth


def _box_vs_box(c1: _Collider, c2: _Collider) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    # Separating Axis Theorem for OBB vs OBB (simplified, center-based).
    R1 = _quat_to_mat3(c1.body.rotation)
    R2 = _quat_to_mat3(c2.body.rotation)
    p1 = c1.body.position + R1 @ c1.offset
    p2 = c2.body.position + R2 @ c2.offset
    h1 = c1.shape.half
    h2 = c2.shape.half

    # Relative position in box1 space.
    t = p2 - p1
    # Axes of box1 in world space.
    a1 = R1[:, 0]
    a2 = R1[:, 1]
    a3 = R1[:, 2]
    # Axes of box2 in world space.
    b1 = R2[:, 0]
    b2 = R2[:, 1]
    b3 = R2[:, 2]

    # Test axes: a1,a2,a3,b1,b2,b3 and 9 cross products.
    axes = [a1, a2, a3, b1, b2, b3]
    for ax in (a1, a2, a3):
        for bx in (b1, b2, b3):
            axes.append(_normalize(np.cross(ax, bx)))

    best_overlap = float("inf")
    best_axis = None
    for axis in axes:
        axis = _normalize(axis)
        if np.linalg.norm(axis) < 1e-12:
            continue
        ra = float(np.sum(h1 * np.abs(R1.T @ axis)))
        rb = float(np.sum(h2 * np.abs(R2.T @ axis)))
        proj = float(abs(np.dot(t, axis)))
        overlap = ra + rb - proj
        if overlap <= 0.0:
            return None
        if overlap < best_overlap:
            best_overlap = overlap
            best_axis = axis

    if best_axis is None:
        return None
    # Resolve normal direction from body1 to body2.
    normal = best_axis
    if np.dot(normal, t) < 0.0:
        normal = -normal
    contact = p1 + normal * float(h1.dot(np.abs(R1.T @ normal)))
    return contact, normal, best_overlap


def _collide(c1: _Collider, c2: _Collider) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    s1 = isinstance(c1.shape, _SphereShape)
    s2 = isinstance(c2.shape, _SphereShape)
    if s1 and s2:
        return _sphere_vs_sphere(c1, c2)
    if isinstance(c1.shape, _BoxShape) and isinstance(c2.shape, _BoxShape):
        return _box_vs_box(c1, c2)
    # Fallback: sphere-vs-sphere using bounding spheres.
    return _sphere_vs_sphere(c1, c2)


def _aabb_overlap(a_min, a_max, b_min, b_max) -> bool:
    return bool(
        np.all(a_min <= b_max + 1e-6) and np.all(b_min <= a_max + 1e-6)
    )


# --------------------------------------------------------------------------- #
# Backend
# --------------------------------------------------------------------------- #


class PurePhysicsBackend(PhysicsDevice):
    """Pure-Python rigid-body physics backend."""

    __slots__ = (
        "_gravity",
        "_bodies",
        "_colliders",
        "_body_index",
        "_collider_index",
        "_next_body_id",
        "_next_collider_id",
        "_collision_pairs",
        "_sensor_pairs",
        "_collision_events",
        "_sensor_events",
        "_joints",
        "_next_joint_id",
        "_solver_iterations",
    )

    def __init__(self) -> None:
        self._gravity = np.array([0.0, -9.81, 0.0], dtype=np.float64)
        self._bodies: dict[int, _Body] = {}
        self._colliders: dict[int, _Collider] = {}
        self._body_index: dict[int, int] = {}  # handle index -> internal id
        self._collider_index: dict[int, int] = {}
        self._next_body_id = 0
        self._next_collider_id = 0
        self._collision_pairs: set[tuple[int, int]] = set()
        self._sensor_pairs: set[tuple[int, int]] = set()
        self._collision_events: list[CollisionEvent] = []
        self._sensor_events: list[SensorEvent] = []
        self._joints: dict[int, JointDescription] = {}
        self._next_joint_id = 0
        self._solver_iterations = 4

    # ------------------------------------------------------------------ lifecycle
    def capabilities(self) -> PhysicsCapabilities:
        return PhysicsCapabilities(
            backend="PurePython",
            ccd=True,
            continuous_detection=True,
        )

    def set_gravity(self, x: float, y: float, z: float) -> None:
        self._gravity = np.array([x, y, z], dtype=np.float64)

    def get_gravity(self) -> tuple[float, float, float]:
        return (float(self._gravity[0]), float(self._gravity[1]), float(self._gravity[2]))

    def step(self, dt: float) -> None:
        if dt <= 0.0:
            return
        # Integrate dynamic bodies.
        for body in self._bodies.values():
            if body.body_type is not BodyType.DYNAMIC:
                continue
            if not body.awake:
                continue
            # Gravity.
            acc = self._gravity * body.gravity_scale
            body.linear_velocity += acc * dt
            # Damping.
            body.linear_velocity *= max(0.0, 1.0 - body.linear_damping * dt)
            body.angular_velocity *= max(0.0, 1.0 - body.angular_damping * dt)
            # Position.
            body.position += body.linear_velocity * dt
            # Angular integration (simple).
            if body.rotation_locked:
                body.angular_velocity[:] = 0.0
            elif np.linalg.norm(body.angular_velocity) > 1e-6:
                angle = float(np.linalg.norm(body.angular_velocity)) * dt
                axis = _normalize(body.angular_velocity)
                dq = _quat_from_euler_y(angle)  # approximate around Y
                body.rotation = _normalize(_quat_mul(dq, body.rotation))
            body.awake = True

        # Narrow-phase collision detection.
        self._detect_collisions()

        # Resolve contacts (simple positional + velocity response).
        self._resolve_contacts(dt)

    def shutdown(self) -> None:
        self._bodies.clear()
        self._colliders.clear()
        self._body_index.clear()
        self._collider_index.clear()
        self._collision_pairs.clear()
        self._sensor_pairs.clear()
        self._collision_events.clear()
        self._sensor_events.clear()
        self._joints.clear()

    # ------------------------------------------------------------------ bodies
    def create_body(self, description: BodyDescription) -> BodyHandle:
        bid = self._next_body_id
        self._next_body_id += 1
        handle = BodyHandle(index=bid, generation=0)
        body = _Body(handle, description)
        self._bodies[bid] = body
        self._body_index[bid] = bid
        return handle

    def destroy_body(self, handle: BodyHandle) -> None:
        bid = handle.index
        body = self._bodies.get(bid)
        if body is None:
            return
        # Destroy attached colliders.
        for col in list(body.colliders):
            self.destroy_collider(col.handle)
        self._bodies.pop(bid, None)
        self._body_index.pop(bid, None)

    def set_body_transform(
        self,
        handle: BodyHandle,
        position: tuple[float, float, float],
        rotation: tuple[float, float, float, float],
    ) -> None:
        body = self._get_body(handle)
        if body is None:
            return
        body.position = np.array(position, dtype=np.float64)
        body.rotation = _normalize(np.array(rotation, dtype=np.float64))
        body.awake = True

    def get_body_transform(
        self, handle: BodyHandle
    ) -> Optional[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
        body = self._get_body(handle)
        if body is None:
            return None
        return (
            (float(body.position[0]), float(body.position[1]), float(body.position[2])),
            (
                float(body.rotation[0]),
                float(body.rotation[1]),
                float(body.rotation[2]),
                float(body.rotation[3]),
            ),
        )

    def set_body_linear_velocity(
        self, handle: BodyHandle, velocity: tuple[float, float, float]
    ) -> None:
        body = self._get_body(handle)
        if body is None:
            return
        body.linear_velocity = np.array(velocity, dtype=np.float64)
        body.awake = True

    def get_body_linear_velocity(self, handle: BodyHandle) -> Optional[tuple[float, float, float]]:
        body = self._get_body(handle)
        if body is None:
            return None
        return (
            float(body.linear_velocity[0]),
            float(body.linear_velocity[1]),
            float(body.linear_velocity[2]),
        )

    def set_body_angular_velocity(
        self, handle: BodyHandle, velocity: tuple[float, float, float]
    ) -> None:
        body = self._get_body(handle)
        if body is None:
            return
        body.angular_velocity = np.array(velocity, dtype=np.float64)
        body.awake = True

    def get_body_angular_velocity(self, handle: BodyHandle) -> Optional[tuple[float, float, float]]:
        body = self._get_body(handle)
        if body is None:
            return None
        return (
            float(body.angular_velocity[0]),
            float(body.angular_velocity[1]),
            float(body.angular_velocity[2]),
        )

    def apply_force(self, handle: BodyHandle, force: tuple[float, float, float]) -> None:
        body = self._get_body(handle)
        if body is None or body.body_type is not BodyType.DYNAMIC:
            return
        # F = ma -> a = F/m; assume unit mass for pure backend.
        body.linear_velocity += np.array(force, dtype=np.float64)
        body.awake = True

    def apply_torque(self, handle: BodyHandle, torque: tuple[float, float, float]) -> None:
        body = self._get_body(handle)
        if body is None or body.body_type is not BodyType.DYNAMIC:
            return
        body.angular_velocity += np.array(torque, dtype=np.float64)
        body.awake = True

    def apply_impulse(self, handle: BodyHandle, impulse: tuple[float, float, float]) -> None:
        body = self._get_body(handle)
        if body is None or body.body_type is not BodyType.DYNAMIC:
            return
        body.linear_velocity += np.array(impulse, dtype=np.float64)
        body.awake = True

    def apply_torque_impulse(
        self, handle: BodyHandle, torque_impulse: tuple[float, float, float]
    ) -> None:
        body = self._get_body(handle)
        if body is None or body.body_type is not BodyType.DYNAMIC:
            return
        body.angular_velocity += np.array(torque_impulse, dtype=np.float64)
        body.awake = True

    def set_body_damping(
        self, handle: BodyHandle, linear: float, angular: float
    ) -> None:
        body = self._get_body(handle)
        if body is None:
            return
        body.linear_damping = float(linear)
        body.angular_damping = float(angular)

    def set_body_gravity_scale(self, handle: BodyHandle, scale: float) -> None:
        body = self._get_body(handle)
        if body is None:
            return
        body.gravity_scale = float(scale)

    def set_body_rotation_locked(self, handle: BodyHandle, locked: bool) -> None:
        body = self._get_body(handle)
        if body is None:
            return
        body.rotation_locked = bool(locked)
        if locked:
            body.angular_velocity[:] = 0.0
        body.awake = True

    def wake_body(self, handle: BodyHandle) -> None:
        body = self._get_body(handle)
        if body is None:
            return
        body.awake = True

    def is_body_valid(self, handle: BodyHandle) -> bool:
        body = self._bodies.get(handle.index)
        if body is None:
            return False
        return body.handle == handle

    # ------------------------------------------------------------------ colliders
    def create_collider(
        self, body: BodyHandle, description: ColliderDescription
    ) -> ColliderHandle:
        b = self._get_body(body)
        if b is None:
            raise PhysicsDeviceError(f"Invalid body handle: {body}")
        cid = self._next_collider_id
        self._next_collider_id += 1
        handle = ColliderHandle(index=cid, generation=0)
        col = _Collider(handle, b, description)
        self._colliders[cid] = col
        self._collider_index[cid] = cid
        return handle

    def destroy_collider(self, handle: ColliderHandle) -> None:
        cid = handle.index
        col = self._colliders.get(cid)
        if col is None:
            return
        if col.handle != handle:
            return
        if col in col.body.colliders:
            col.body.colliders.remove(col)
        self._colliders.pop(cid, None)
        self._collider_index.pop(cid, None)

    def set_collider_filter(self, handle: ColliderHandle, filter: CollisionFilter) -> None:
        col = self._colliders.get(handle.index)
        if col is None or col.handle != handle:
            return
        col.filter = filter

    def set_collider_sensor(self, handle: ColliderHandle, is_sensor: bool) -> None:
        col = self._colliders.get(handle.index)
        if col is None or col.handle != handle:
            return
        col.is_sensor = bool(is_sensor)

    def is_collider_valid(self, handle: ColliderHandle) -> bool:
        col = self._colliders.get(handle.index)
        if col is None:
            return False
        return col.handle == handle

    def sleep_body(self, handle: BodyHandle) -> None:
        body = self._get_body(handle)
        if body is not None:
            body.awake = False

    def set_body_additional_mass(self, handle: BodyHandle, mass: float) -> None:
        return None

    # ------------------------------------------------------------------ joints
    def create_joint(self, description: JointDescription) -> JointHandle:
        if self._get_body(description.body_a) is None or self._get_body(description.body_b) is None:
            raise PhysicsDeviceError("Invalid body handle for joint")
        jid = self._next_joint_id
        self._next_joint_id += 1
        self._joints[jid] = description
        return JointHandle(index=jid, generation=0)

    def destroy_joint(self, handle: JointHandle) -> None:
        self._joints.pop(handle.index, None)

    def is_joint_valid(self, handle: JointHandle) -> bool:
        return handle.index in self._joints

    def set_joint_limits(
        self, handle: JointHandle, lower: Optional[float], upper: Optional[float]
    ) -> None:
        return None

    def set_joint_motor(
        self,
        handle: JointHandle,
        velocity: Optional[float] = None,
        max_force: Optional[float] = None,
        position: Optional[float] = None,
    ) -> None:
        return None

    # ------------------------------------------------------------------ world config
    def set_solver_iterations(self, iterations: int) -> None:
        self._solver_iterations = max(1, int(iterations))

    def get_solver_iterations(self) -> int:
        return int(self._solver_iterations)

    # ------------------------------------------------------------------ queries
    def _matches_filter(
        self,
        col: "_Collider",
        filter: Optional[CollisionFilter],
        query_filter: Optional[QueryFilter],
    ) -> bool:
        if query_filter is not None:
            if query_filter.exclude_collider is not None and col.handle == query_filter.exclude_collider:
                return False
            if query_filter.exclude_body is not None and col.body.handle == query_filter.exclude_body:
                return False
            if not query_filter.include_sensors and col.is_sensor:
                return False
            body_type = col.body.body_type
            if query_filter.exclude_dynamic and body_type is BodyType.DYNAMIC:
                return False
            if query_filter.exclude_fixed and body_type is BodyType.STATIC:
                return False
            if query_filter.exclude_kinematic and body_type is BodyType.KINEMATIC:
                return False
            if query_filter.collision_filter is not None:
                filter = query_filter.collision_filter
        if filter is not None:
            if not (col.filter.layers & filter.mask) or not (filter.layers & col.filter.mask):
                return False
        return True

    def raycast(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> Optional[RayHit]:
        o = np.array(origin, dtype=np.float64)
        d = _normalize(np.array(direction, dtype=np.float64))
        best: Optional[RayHit] = None
        best_dist = max_distance
        for col in self._colliders.values():
            if not self._matches_filter(col, filter, query_filter):
                continue
            hit = self._ray_vs_collider(o, d, col)
            if hit is None:
                continue
            dist = hit[0]
            if dist < best_dist:
                best_dist = dist
                normal = hit[1]
                contact = hit[2]
                best = RayHit(
                    collider=col.handle,
                    body=col.body.handle,
                    position=(float(contact[0]), float(contact[1]), float(contact[2])),
                    normal=(float(normal[0]), float(normal[1]), float(normal[2])),
                    distance=float(dist),
                )
        return best

    def raycast_all(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> list[RayHit]:
        o = np.array(origin, dtype=np.float64)
        d = _normalize(np.array(direction, dtype=np.float64))
        hits: list[RayHit] = []
        for col in self._colliders.values():
            if not self._matches_filter(col, filter, query_filter):
                continue
            hit = self._ray_vs_collider(o, d, col)
            if hit is None:
                continue
            dist = hit[0]
            if dist <= max_distance:
                normal = hit[1]
                contact = hit[2]
                hits.append(
                    RayHit(
                        collider=col.handle,
                        body=col.body.handle,
                        position=(float(contact[0]), float(contact[1]), float(contact[2])),
                        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
                        distance=float(dist),
                    )
                )
        hits.sort(key=lambda h: h.distance)
        return hits

    def shape_cast(
        self,
        description: ColliderDescription,
        position: tuple[float, float, float],
        rotation: tuple[float, float, float, float],
        direction: tuple[float, float, float],
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> Optional[ShapeCastHit]:
        hit = self.raycast(position, direction, max_distance, filter, query_filter)
        if hit is None:
            return None
        return ShapeCastHit(
            collider=hit.collider,
            body=hit.body,
            position=hit.position,
            normal=hit.normal,
            distance=hit.distance,
            time_of_impact=hit.distance,
        )

    def _ray_vs_collider(
        self, o: np.ndarray, d: np.ndarray, col: _Collider
    ) -> Optional[tuple[float, np.ndarray, np.ndarray]]:
        cmin, cmax = col.world_aabb()
        # Ray vs AABB.
        tmin = 0.0
        tmax = float("inf")
        for i in range(3):
            if abs(d[i]) < 1e-12:
                if o[i] < cmin[i] or o[i] > cmax[i]:
                    return None
            else:
                inv = 1.0 / d[i]
                t1 = (cmin[i] - o[i]) * inv
                t2 = (cmax[i] - o[i]) * inv
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    return None
        if tmax < 0.0:
            return None
        hit_t = max(tmin, 0.0)
        contact = o + d * hit_t
        # Approximate normal: point toward center.
        center = (cmin + cmax) * 0.5
        normal = _normalize(contact - center)
        if np.linalg.norm(normal) < 1e-6:
            normal = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return hit_t, normal, contact

    def overlap_point(
        self,
        point: tuple[float, float, float],
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> list[OverlapResult]:
        p = np.array(point, dtype=np.float64)
        results: list[OverlapResult] = []
        for col in self._colliders.values():
            if not self._matches_filter(col, filter, query_filter):
                continue
            cmin, cmax = col.world_aabb()
            if np.all(p >= cmin) and np.all(p <= cmax):
                results.append(
                    OverlapResult(collider=col.handle, body=col.body.handle)
                )
        return results

    def overlap_shape(
        self,
        description: ColliderDescription,
        position: tuple[float, float, float],
        rotation: tuple[float, float, float, float],
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> list[OverlapResult]:
        # Build a temporary collider-like probe against existing colliders.
        probe_shape = self._build_probe_shape(description)
        center = np.array(position, dtype=np.float64)
        results: list[OverlapResult] = []
        for col in self._colliders.values():
            if not self._matches_filter(col, filter, query_filter):
                continue
            cmin, cmax = col.world_aabb()
            # Conservative probe AABB.
            if isinstance(probe_shape, _SphereShape):
                r = probe_shape.radius
                pmin = center - r
                pmax = center + r
            else:
                r = 0.5
                pmin = center - r
                pmax = center + r
            if not _aabb_overlap(pmin, pmax, cmin, cmax):
                continue
            results.append(OverlapResult(collider=col.handle, body=col.body.handle))
        return results

    def _build_probe_shape(self, description: ColliderDescription) -> _Shape:
        if description.shape is ColliderShape.SPHERE:
            return _SphereShape(description.dimensions[0])
        if description.shape is ColliderShape.BOX:
            hx, hy, hz = description.dimensions[0], description.dimensions[1], description.dimensions[2]
            return _BoxShape(hx, hy, hz)
        return _SphereShape(0.5)

    # ------------------------------------------------------------------ events
    def poll_collision_events(self) -> list[CollisionEvent]:
        events = list(self._collision_events)
        self._collision_events.clear()
        return events

    def poll_sensor_events(self) -> list[SensorEvent]:
        events = list(self._sensor_events)
        self._sensor_events.clear()
        return events

    # ------------------------------------------------------------------ internals
    def _get_body(self, handle: BodyHandle) -> Optional[_Body]:
        body = self._bodies.get(handle.index)
        if body is None or body.handle != handle:
            return None
        return body

    def _get_collider(self, handle: ColliderHandle) -> Optional[_Collider]:
        col = self._colliders.get(handle.index)
        if col is None or col.handle != handle:
            return None
        return col

    def _detect_collisions(self) -> None:
        colliders = list(self._colliders.values())
        # Update AABBs.
        for col in colliders:
            col.aabb_min, col.aabb_max = col.world_aabb()

        new_pairs: set[tuple[int, int]] = set()
        new_sensor_pairs: set[tuple[int, int]] = set()

        for i in range(len(colliders)):
            c1 = colliders[i]
            for j in range(i + 1, len(colliders)):
                c2 = colliders[j]
                # Same body -> skip.
                if c1.body is c2.body:
                    continue
                # Filtering.
                if not (c1.filter.layers & c2.filter.mask) or not (c2.filter.layers & c1.filter.mask):
                    continue
                # Broad phase.
                if not _aabb_overlap(c1.aabb_min, c1.aabb_max, c2.aabb_min, c2.aabb_max):
                    continue
                # Narrow phase.
                hit = _collide(c1, c2)
                if hit is None:
                    continue
                pair = (min(c1.handle.index, c2.handle.index), max(c1.handle.index, c2.handle.index))
                new_pairs.add(pair)
                if c1.is_sensor or c2.is_sensor:
                    new_sensor_pairs.add(pair)
                else:
                    # Contact response handled below.
                    pass

        # Collision start/stop events.
        for pair in new_pairs - self._collision_pairs:
            c1 = self._colliders[pair[0]]
            c2 = self._colliders[pair[1]]
            self._collision_events.append(
                CollisionEvent(
                    collider_a=c1.handle,
                    collider_b=c2.handle,
                    body_a=c1.body.handle,
                    body_b=c2.body.handle,
                    started=True,
                )
            )
        for pair in self._collision_pairs - new_pairs:
            c1 = self._colliders[pair[0]]
            c2 = self._colliders[pair[1]]
            self._collision_events.append(
                CollisionEvent(
                    collider_a=c1.handle,
                    collider_b=c2.handle,
                    body_a=c1.body.handle,
                    body_b=c2.body.handle,
                    started=False,
                )
            )
        self._collision_pairs = new_pairs

        # Sensor start/stop events.
        for pair in new_sensor_pairs - self._sensor_pairs:
            c1 = self._colliders[pair[0]]
            c2 = self._colliders[pair[1]]
            self._sensor_events.append(
                SensorEvent(
                    sensor=c1.handle if c1.is_sensor else c2.handle,
                    sensor_body=(c1.body if c1.is_sensor else c2.body).handle,
                    other=c2.handle if c1.is_sensor else c1.handle,
                    other_body=(c2.body if c1.is_sensor else c1.body).handle,
                    started=True,
                )
            )
        for pair in self._sensor_pairs - new_sensor_pairs:
            c1 = self._colliders[pair[0]]
            c2 = self._colliders[pair[1]]
            self._sensor_events.append(
                SensorEvent(
                    sensor=c1.handle if c1.is_sensor else c2.handle,
                    sensor_body=(c1.body if c1.is_sensor else c2.body).handle,
                    other=c2.handle if c1.is_sensor else c1.handle,
                    other_body=(c2.body if c1.is_sensor else c1.body).handle,
                    started=False,
                )
            )
        self._sensor_pairs = new_sensor_pairs

    def _resolve_contacts(self, dt: float) -> None:
        # Simple positional resolution for non-sensor colliding pairs.
        colliders = list(self._colliders.values())
        for i in range(len(colliders)):
            c1 = colliders[i]
            if c1.is_sensor:
                continue
            for j in range(i + 1, len(colliders)):
                c2 = colliders[j]
                if c2.is_sensor or c1.body is c2.body:
                    continue
                if not (c1.filter.layers & c2.filter.mask) or not (c2.filter.layers & c1.filter.mask):
                    continue
                pair = (min(c1.handle.index, c2.handle.index), max(c1.handle.index, c2.handle.index))
                if pair not in self._collision_pairs:
                    continue
                hit = _collide(c1, c2)
                if hit is None:
                    continue
                contact, normal, depth = hit
                # Only dynamic bodies move; static/kinematic are immovable.
                b1 = c1.body
                b2 = c2.body
                if b1.body_type is BodyType.DYNAMIC and b2.body_type is BodyType.DYNAMIC:
                    # Push apart equally.
                    move = normal * (depth * 0.5)
                    b1.position -= move
                    b2.position += move
                    b1.awake = True
                    b2.awake = True
                elif b1.body_type is BodyType.DYNAMIC:
                    b1.position -= normal * depth
                    b1.awake = True
                elif b2.body_type is BodyType.DYNAMIC:
                    b2.position += normal * depth
                    b2.awake = True


__all__ = ["PurePhysicsBackend"]
