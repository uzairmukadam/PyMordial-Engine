"""Rapier-backed PhysicsDevice.

Production physics backend built on rapier3d (Rapier 3D physics engine).
All Rapier objects remain private to this module. Higher layers hold opaque
PyMordial handles only.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import rapier3d as rp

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
# Mapping tables (PyMordial concept -> Rapier value)
# --------------------------------------------------------------------------- #

_BODY_TYPE_TO_RAPIER = {
    BodyType.STATIC: rp.RigidBodyType.FIXED,
    BodyType.DYNAMIC: rp.RigidBodyType.DYNAMIC,
    BodyType.KINEMATIC: rp.RigidBodyType.KINEMATIC_POSITION_BASED,
}

_RAY_HIT_NORMAL = np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _vec3(x: float, y: float, z: float) -> rp.Vec3:
    return rp.Vec3(x, y, z)


def _point3(x: float, y: float, z: float) -> rp.Point3:
    return rp.Point3(x, y, z)


def _quat_from_xyzw(x: float, y: float, z: float, w: float) -> rp.Rotation3:
    """Convert (x, y, z, w) quaternion to Rapier Rotation3 (axis-angle)."""
    return rp.Rotation3.from_quaternion(w, x, y, z)


def _quat_to_xyzw(q: rp.Rotation3) -> tuple[float, float, float, float]:
    """Convert Rapier Rotation3 to (x, y, z, w) quaternion tuple."""
    t = q.to_tuple()
    return (float(t[0]), float(t[1]), float(t[2]), float(t[3]))


def _rotation_axis_angle(rotation) -> tuple[float, float, float]:
    """Convert (x, y, z, w) quaternion to Rapier axis-angle (3 floats)."""
    q = rp.Rotation3.from_quaternion(rotation[3], rotation[0], rotation[1], rotation[2])
    axis = q.axis
    if axis is None:
        return (0.0, 0.0, 0.0)
    return (float(axis.x) * q.angle, float(axis.y) * q.angle, float(axis.z) * q.angle)


def _isometry(position, rotation) -> rp.Isometry3:
    return rp.Isometry3(_vec3(*position), _quat_from_xyzw(*rotation))


def _rapier_filter(filter: CollisionFilter) -> rp.InteractionGroups:
    """Convert a PyMordial CollisionFilter to Rapier InteractionGroups."""
    memberships = rp.Group.from_bits(int(filter.layers))
    mask = rp.Group.from_bits(int(filter.mask))
    return rp.InteractionGroups.all().with_memberships(memberships).with_filter(mask)


def _rapier_shape(desc: ColliderDescription):
    """Build a Rapier SharedShape from a ColliderDescription."""
    shape = desc.shape
    dims = desc.dimensions

    if shape is ColliderShape.BOX:
        hx, hy, hz = dims[0], dims[1], dims[2]
        return rp.Collider.cuboid(hx, hy, hz).build().shape
    if shape is ColliderShape.SPHERE:
        return rp.Collider.ball(dims[0]).build().shape
    if shape is ColliderShape.CAPSULE:
        return rp.Collider.capsule(dims[0], dims[1]).build().shape
    if shape is ColliderShape.CONVEX_HULL:
        points = np.asarray(desc.vertices, dtype=np.float64).reshape(-1, 3)
        if points.size == 0:
            raise PhysicsDeviceError("convex hull requires vertices")
        return rp.Collider.convex_hull(points.tolist()).build().shape
    if shape is ColliderShape.TRIANGLE_MESH:
        vertices = np.asarray(desc.vertices, dtype=np.float64).reshape(-1, 3)
        indices = np.asarray(desc.indices, dtype=np.uint32).reshape(-1, 3)
        if vertices.size == 0 or indices.size == 0:
            raise PhysicsDeviceError("triangle mesh requires vertices and indices")
        return rp.Collider.trimesh(
            [tuple(v) for v in vertices.tolist()],
            [tuple(i) for i in indices.tolist()],
        ).build().shape
    raise PhysicsDeviceError(f"Unsupported collider shape: {shape}")


# --------------------------------------------------------------------------- #
# Event collector
# --------------------------------------------------------------------------- #


class _EventCollector:
    """Drains Rapier collision and intersection (sensor) events each step."""

    def __init__(self) -> None:
        self.collector = rp.ChannelEventCollector()
        self.collision_events: list[CollisionEvent] = []
        self.sensor_events: list[SensorEvent] = []

    def attach(self, world: rp.PhysicsWorld) -> None:
        world.event_handler = self.collector

    def drain(self, collider_map: dict[int, "_ColliderRecord"], world=None) -> None:
        """Drain Rapier events into PyMordial event lists."""
        self.collision_events.clear()
        self.sensor_events.clear()

        for ev in self.collector.drain_collision_events():
            c1 = collider_map.get(ev.collider1.index)
            c2 = collider_map.get(ev.collider2.index)
            if c1 is None or c2 is None:
                continue
            if bool(ev.sensor):
                sensor = c1 if c1.is_sensor else c2
                other = c2 if c1.is_sensor else c1
                self.sensor_events.append(
                    SensorEvent(
                        sensor=sensor.handle,
                        sensor_body=sensor.body.handle,
                        other=other.handle,
                        other_body=other.body.handle,
                        started=bool(ev.started),
                    )
                )
            else:
                point = normal = distance = None
                if world is not None:
                    try:
                        pair = world.narrow_phase.contact_pair(
                            c1.rapier_handle, c2.rapier_handle
                        )
                        if pair is not None:
                            deepest = pair.find_deepest_contact()
                            if deepest is not None:
                                distance = float(deepest.dist)
                                lp = deepest.local_p1
                                collider = world.colliders.get(c1.rapier_handle)
                                if collider is not None:
                                    tr = collider.translation
                                    point = (
                                        float(tr.x + lp.x),
                                        float(tr.y + lp.y),
                                        float(tr.z + lp.z),
                                    )
                            manifolds = getattr(pair, "manifolds", None)
                            if manifolds:
                                n = getattr(manifolds[0].data, "normal", None)
                                if n is not None:
                                    normal = (float(n.x), float(n.y), float(n.z))
                    except Exception:
                        pass
                self.collision_events.append(
                    CollisionEvent(
                        collider_a=c1.handle,
                        collider_b=c2.handle,
                        body_a=c1.body.handle,
                        body_b=c2.body.handle,
                        started=bool(ev.started),
                        point=point,
                        normal=normal,
                        distance=distance,
                    )
                )


# --------------------------------------------------------------------------- #
# Backend
# --------------------------------------------------------------------------- #


class RapierPhysicsBackend(PhysicsDevice):
    """Rapier3D rigid-body physics backend."""

    __slots__ = (
        "_world",
        "_bodies",
        "_colliders",
        "_body_map",
        "_collider_map",
        "_rapier_body_to_record",
        "_rapier_collider_to_record",
        "_next_body_id",
        "_next_collider_id",
        "_joints",
        "_joint_types",
        "_next_joint_id",
        "_collector",
        "_query_dirty",
        "_capabilities",
    )

    def __init__(self) -> None:
        self._world = rp.PhysicsWorld(_vec3(0.0, -9.81, 0.0))
        self._bodies: dict[int, rp.RigidBodyHandle] = {}
        self._colliders: dict[int, rp.ColliderHandle] = {}
        self._body_map: dict[int, "_BodyRecord"] = {}
        self._collider_map: dict[int, "_ColliderRecord"] = {}
        self._rapier_body_to_record: dict[rp.RigidBodyHandle, "_BodyRecord"] = {}
        self._rapier_collider_to_record: dict[rp.ColliderHandle, "_ColliderRecord"] = {}
        self._next_body_id = 0
        self._next_collider_id = 0
        self._joints: dict[int, rp.ImpulseJointHandle] = {}
        self._joint_types: dict[int, JointType] = {}
        self._next_joint_id = 0
        self._collector = _EventCollector()
        self._collector.attach(self._world)
        self._query_dirty = True
        self._capabilities = PhysicsCapabilities(
            backend="Rapier",
            ccd=True,
            continuous_detection=True,
        )

    # ------------------------------------------------------------------ lifecycle
    def capabilities(self) -> PhysicsCapabilities:
        return self._capabilities

    def _ensure_query_pipeline(self) -> None:
        if self._query_dirty:
            self._world.update_query_pipeline()
            self._query_dirty = False

    def set_gravity(self, x: float, y: float, z: float) -> None:
        self._world.gravity = _vec3(x, y, z)

    def get_gravity(self) -> tuple[float, float, float]:
        g = self._world.gravity
        return (float(g.x), float(g.y), float(g.z))

    def step(self, dt: float) -> None:
        if dt <= 0.0:
            return
        # Set fixed timestep on the integration parameters.
        params = self._world.integration_parameters
        params.dt = dt
        self._ensure_query_pipeline()
        self._world.step()
        self._query_dirty = True
        self._collector.drain(self._collider_map, self._world)

    def shutdown(self) -> None:
        self._world.clear()
        self._bodies.clear()
        self._colliders.clear()
        self._body_map.clear()
        self._collider_map.clear()
        self._joints.clear()
        self._joint_types.clear()

    # ------------------------------------------------------------------ bodies
    def create_body(self, description: BodyDescription) -> BodyHandle:
        bid = self._next_body_id
        self._next_body_id += 1
        handle = BodyHandle(index=bid, generation=0)

        rapier_type = _BODY_TYPE_TO_RAPIER[description.body_type]
        builder = (
            rp.RigidBodyBuilder(body_type=rapier_type)
            .translation(description.position)
            .rotation(_rotation_axis_angle(description.rotation))
            .linvel(description.linear_velocity)
            .angvel(description.angular_velocity)
            .gravity_scale(description.gravity_scale)
            .linear_damping(description.linear_damping)
            .angular_damping(description.angular_damping)
            .can_sleep(description.can_sleep)
            .ccd_enabled(description.ccd_enabled)
        )
        if description.additional_mass is not None:
            builder = builder.additional_mass(description.additional_mass)

        rh = self._world.add_body(builder)

        record = _BodyRecord(handle, rh, description.body_type)
        self._bodies[bid] = rh
        self._body_map[bid] = record
        self._rapier_body_to_record[rh] = record
        self._query_dirty = True
        return handle

    def destroy_body(self, handle: BodyHandle) -> None:
        bid = handle.index
        rh = self._bodies.get(bid)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None:
            return
        # Destroy attached joints and colliders first.
        self._remove_joints_for_body(rh)
        for ch in list(body.colliders):
            self.destroy_collider(ch)
        self._world.remove_body(rh)
        self._bodies.pop(bid, None)
        self._body_map.pop(bid, None)
        self._query_dirty = True

    def set_body_transforms(self, bodies, positions, rotations) -> None:
        world_bodies = self._world.rigid_bodies
        bodies_map = self._bodies
        for i, handle in enumerate(bodies):
            rh = bodies_map.get(handle.index)
            if rh is None:
                continue
            body = world_bodies.get(rh)
            if body is None:
                continue
            pos = positions[i]
            rot = rotations[i]
            position = (float(pos[0]), float(pos[1]), float(pos[2]))
            rotation = (float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]))
            if body.body_type == rp.RigidBodyType.KINEMATIC_POSITION_BASED:
                body.set_next_kinematic_position(_isometry(position, rotation))
            else:
                body.position = _isometry(position, rotation)
                body.wake_up()
        self._query_dirty = True

    def get_body_transforms(self, bodies):
        world_bodies = self._world.rigid_bodies
        bodies_map = self._bodies
        positions = []
        rotations = []
        for handle in bodies:
            rh = bodies_map.get(handle.index)
            body = world_bodies.get(rh) if rh is not None else None
            if body is None:
                positions.append((0.0, 0.0, 0.0))
                rotations.append((0.0, 0.0, 0.0, 1.0))
                continue
            pos = body.position.translation
            rot = body.position.rotation
            t = rot.to_tuple()
            positions.append((float(pos.x), float(pos.y), float(pos.z)))
            rotations.append((float(t[0]), float(t[1]), float(t[2]), float(t[3])))
        return positions, rotations

    def set_body_transform(
        self,
        handle: BodyHandle,
        position: tuple[float, float, float],
        rotation: tuple[float, float, float, float],
    ) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None:
            return
        if body.body_type == rp.RigidBodyType.KINEMATIC_POSITION_BASED:
            # Kinematic position-based: set next position for the solver.
            body.set_next_kinematic_position(_isometry(position, rotation))
        else:
            body.position = _isometry(position, rotation)
            body.wake_up()
        self._query_dirty = True

    def get_body_transform(
        self, handle: BodyHandle
    ) -> Optional[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
        body = self._get_body(handle)
        if body is None:
            return None
        pos = body.position.translation
        rot = body.position.rotation
        t = rot.to_tuple()
        return (
            (float(pos.x), float(pos.y), float(pos.z)),
            (float(t[0]), float(t[1]), float(t[2]), float(t[3])),
        )

    def set_body_linear_velocity(
        self, handle: BodyHandle, velocity: tuple[float, float, float]
    ) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None:
            return
        body.linvel = _vec3(*velocity)

    def get_body_linear_velocity(self, handle: BodyHandle) -> Optional[tuple[float, float, float]]:
        body = self._get_body(handle)
        if body is None:
            return None
        v = body.linvel
        return (float(v.x), float(v.y), float(v.z))

    def set_body_angular_velocity(
        self, handle: BodyHandle, velocity: tuple[float, float, float]
    ) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None:
            return
        body.angvel = _vec3(*velocity)

    def get_body_angular_velocity(self, handle: BodyHandle) -> Optional[tuple[float, float, float]]:
        body = self._get_body(handle)
        if body is None:
            return None
        v = body.angvel
        return (float(v.x), float(v.y), float(v.z))

    def apply_force(self, handle: BodyHandle, force: tuple[float, float, float]) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None or body.body_type != rp.RigidBodyType.DYNAMIC:
            return
        body.wake_up()
        body.add_force(_vec3(*force))

    def apply_torque(self, handle: BodyHandle, torque: tuple[float, float, float]) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None or body.body_type != rp.RigidBodyType.DYNAMIC:
            return
        body.wake_up()
        body.add_torque(_vec3(*torque))

    def apply_impulse(self, handle: BodyHandle, impulse: tuple[float, float, float]) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None or body.body_type != rp.RigidBodyType.DYNAMIC:
            return
        body.wake_up()
        body.apply_impulse(_vec3(*impulse))

    def apply_torque_impulse(
        self, handle: BodyHandle, torque_impulse: tuple[float, float, float]
    ) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None or body.body_type != rp.RigidBodyType.DYNAMIC:
            return
        body.wake_up()
        body.apply_torque_impulse(_vec3(*torque_impulse))

    def set_body_damping(
        self, handle: BodyHandle, linear: float, angular: float
    ) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None:
            return
        body.linear_damping = float(linear)
        body.angular_damping = float(angular)

    def set_body_gravity_scale(self, handle: BodyHandle, scale: float) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None:
            return
        body.gravity_scale = float(scale)

    def set_body_rotation_locked(self, handle: BodyHandle, locked: bool) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None:
            return
        enabled = not bool(locked)
        body.enabled_rotations = (enabled, enabled, enabled)
        if locked:
            body.angvel = _vec3(0.0, 0.0, 0.0)

    def wake_body(self, handle: BodyHandle) -> None:
        rh = self._get_body_handle(handle)
        if rh is None:
            return
        body = self._world.rigid_bodies.get(rh)
        if body is None:
            return
        body.wake_up()

    def is_body_valid(self, handle: BodyHandle) -> bool:
        rh = self._bodies.get(handle.index)
        if rh is None:
            return False
        body = self._world.rigid_bodies.get(rh)
        return body is not None

    def sleep_body(self, handle: BodyHandle) -> None:
        body = self._get_body(handle)
        if body is not None:
            body.sleep()

    def set_body_additional_mass(self, handle: BodyHandle, mass: float) -> None:
        body = self._get_body(handle)
        if body is not None:
            body.set_additional_mass(float(mass), True)

    # ------------------------------------------------------------------ joints
    def create_joint(self, description: JointDescription) -> JointHandle:
        rh_a = self._bodies.get(description.body_a.index)
        rh_b = self._bodies.get(description.body_b.index)
        if rh_a is None or rh_b is None:
            raise PhysicsDeviceError("Invalid body handle for joint")
        jt = description.joint_type
        axis = rp.Vec3(
            float(description.axis[0]),
            float(description.axis[1]),
            float(description.axis[2]),
        )
        if jt is JointType.FIXED:
            builder = rp.FixedJointBuilder()
        elif jt is JointType.REVOLUTE:
            builder = rp.RevoluteJointBuilder(axis=axis)
        elif jt is JointType.PRISMATIC:
            builder = rp.PrismaticJointBuilder(axis=axis)
        elif jt is JointType.SPHERICAL:
            builder = rp.SphericalJointBuilder()
        elif jt is JointType.DISTANCE:
            builder = rp.RopeJointBuilder()
        else:
            raise PhysicsDeviceError(f"Unsupported joint type: {jt}")

        if hasattr(builder, "local_anchor1"):
            builder = builder.local_anchor1(
                rp.Vec3(*description.anchor_a)
            ).local_anchor2(rp.Vec3(*description.anchor_b))
        if hasattr(builder, "local_axis1"):
            builder = builder.local_axis1(axis).local_axis2(axis)
        if description.limits is not None and hasattr(builder, "limits"):
            builder = builder.limits(float(description.limits[0]), float(description.limits[1]))
        if jt is JointType.DISTANCE:
            builder = builder.max_distance(float(description.distance))
        if hasattr(builder, "motor") and (
            description.motor_position is not None
            or description.motor_velocity != 0.0
            or description.motor_max_force > 0.0
        ):
            target_pos = (
                float(description.motor_position)
                if description.motor_position is not None
                else 0.0
            )
            builder = builder.motor(
                target_pos,
                float(description.motor_velocity),
                float(description.motor_stiffness),
                float(description.motor_damping),
            )
            if description.motor_max_force > 0.0 and hasattr(builder, "motor_max_force"):
                builder = builder.motor_max_force(float(description.motor_max_force))
        if hasattr(builder, "contacts_enabled"):
            builder = builder.contacts_enabled(bool(description.contacts_enabled))

        rapier_joint = builder.build()
        joint_handle = self._world.impulse_joints.insert(rh_a, rh_b, rapier_joint, True)
        jid = self._next_joint_id
        self._next_joint_id += 1
        handle = JointHandle(index=jid, generation=0)
        self._joints[jid] = joint_handle
        self._joint_types[jid] = jt
        return handle

    def destroy_joint(self, handle: JointHandle) -> None:
        rapier_handle = self._joints.get(handle.index)
        if rapier_handle is None:
            return
        try:
            self._world.impulse_joints.remove(rapier_handle, True)
        except Exception:
            pass
        self._joints.pop(handle.index, None)
        self._joint_types.pop(handle.index, None)

    def is_joint_valid(self, handle: JointHandle) -> bool:
        rapier_handle = self._joints.get(handle.index)
        if rapier_handle is None:
            return False
        try:
            return self._world.impulse_joints.get(rapier_handle) is not None
        except Exception:
            return False

    @staticmethod
    def _joint_axis(joint_type: JointType):
        if joint_type is JointType.PRISMATIC or joint_type is JointType.DISTANCE:
            return rp.JointAxis.LIN_X
        return rp.JointAxis.ANG_X

    def _joint_data(self, handle: JointHandle):
        rapier_handle = self._joints.get(handle.index)
        if rapier_handle is None:
            return None
        try:
            joint = self._world.impulse_joints.get(rapier_handle)
        except Exception:
            return None
        return None if joint is None else getattr(joint, "data", None)

    def set_joint_limits(
        self, handle: JointHandle, lower: Optional[float], upper: Optional[float]
    ) -> None:
        data = self._joint_data(handle)
        if data is None:
            return
        axis = self._joint_axis(self._joint_types.get(handle.index, JointType.FIXED))
        lo = float(lower) if lower is not None else float("-inf")
        hi = float(upper) if upper is not None else float("inf")
        try:
            data.set_limits(axis, lo, hi)
        except Exception:
            pass

    def set_joint_motor(
        self,
        handle: JointHandle,
        velocity: Optional[float] = None,
        max_force: Optional[float] = None,
        position: Optional[float] = None,
    ) -> None:
        data = self._joint_data(handle)
        if data is None:
            return
        axis = self._joint_axis(self._joint_types.get(handle.index, JointType.FIXED))
        target_pos = float(position) if position is not None else 0.0
        target_vel = float(velocity) if velocity is not None else 0.0
        try:
            data.set_motor(axis, target_pos, target_vel, 0.0, 0.0)
            if max_force is not None and (float(max_force) > 0.0 or float(max_force) == float("inf")):
                data.set_motor_max_force(axis, float(max_force))
        except Exception:
            pass

    # ------------------------------------------------------------------ world config
    def set_solver_iterations(self, iterations: int) -> None:
        params = self._world.integration_parameters
        params.num_solver_iterations = max(1, int(iterations))

    def get_solver_iterations(self) -> int:
        return int(self._world.integration_parameters.num_solver_iterations)

    # ------------------------------------------------------------------ colliders
    def create_collider(
        self, body: BodyHandle, description: ColliderDescription
    ) -> ColliderHandle:
        rh = self._get_body_handle(body)
        if rh is None:
            raise PhysicsDeviceError(f"Invalid body handle: {body}")
        shape = _rapier_shape(description)

        builder = (
            rp.Collider.new(shape)
            .density(description.density)
            .friction(description.friction)
            .restitution(description.restitution)
            .sensor(description.is_sensor)
            .collision_groups(_rapier_filter(description.filter))
            .active_events(rp.ActiveEvents.COLLISION_EVENTS)
        )
        if description.offset != (0.0, 0.0, 0.0) or description.offset_rotation != (0.0, 0.0, 0.0, 1.0):
            builder = builder.position(_isometry(description.offset, description.offset_rotation))

        col = builder.build()
        ch = self._world.add_collider(col, rh)
        cid = self._next_collider_id
        self._next_collider_id += 1
        handle = ColliderHandle(index=cid, generation=0)

        body_record = self._body_map.get(body.index)
        if body_record is None:
            raise PhysicsDeviceError(f"Invalid body handle: {body}")
        record = _ColliderRecord(handle, ch, body_record, description.is_sensor)
        self._colliders[cid] = ch
        self._collider_map[cid] = record
        self._rapier_collider_to_record[ch] = record
        self._query_dirty = True
        return handle

    def destroy_collider(self, handle: ColliderHandle) -> None:
        cid = handle.index
        ch = self._colliders.get(cid)
        if ch is None:
            return
        collider = self._world.colliders.get(ch)
        if collider is None:
            return
        self._world.remove_collider(ch)
        self._colliders.pop(cid, None)
        self._collider_map.pop(cid, None)
        self._query_dirty = True

    def set_collider_filter(self, handle: ColliderHandle, filter: CollisionFilter) -> None:
        ch = self._colliders.get(handle.index)
        if ch is None:
            return
        collider = self._world.colliders.get(ch)
        if collider is None:
            return
        collider.collision_groups = _rapier_filter(filter)
        self._query_dirty = True

    def set_collider_sensor(self, handle: ColliderHandle, is_sensor: bool) -> None:
        ch = self._colliders.get(handle.index)
        if ch is None:
            return
        collider = self._world.colliders.get(ch)
        if collider is None:
            return
        collider.is_sensor = bool(is_sensor)
        self._query_dirty = True

    def is_collider_valid(self, handle: ColliderHandle) -> bool:
        ch = self._colliders.get(handle.index)
        if ch is None:
            return False
        collider = self._world.colliders.get(ch)
        return collider is not None

    # ------------------------------------------------------------------ queries
    @staticmethod
    def _normalize_direction(direction):
        dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
        length = (dx * dx + dy * dy + dz * dz) ** 0.5
        if length > 1e-12:
            inv = 1.0 / length
            return dx * inv, dy * inv, dz * inv
        return 0.0, 0.0, 0.0

    def raycast(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> Optional[RayHit]:
        o = _point3(*origin)
        ndx, ndy, ndz = self._normalize_direction(direction)
        d = _vec3(ndx, ndy, ndz)
        self._ensure_query_pipeline()
        rapier_filter = self._build_query_filter(filter, query_filter)
        result = self._world.query_pipeline.cast_ray_and_get_normal(
            rp.Ray(o, d), max_distance, True, rapier_filter
        )
        if result is None:
            return None
        ch, intersection = result
        collider = self._collider_map.get(ch.index)
        if collider is None:
            return None
        return RayHit(
            collider=collider.handle,
            body=collider.body.handle,
            position=(
                float(o.x + d.x * intersection.toi),
                float(o.y + d.y * intersection.toi),
                float(o.z + d.z * intersection.toi),
            ),
            normal=(
                float(intersection.normal.x),
                float(intersection.normal.y),
                float(intersection.normal.z),
            ),
            distance=float(intersection.toi),
        )

    def raycast_all(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> list[RayHit]:
        o = _point3(*origin)
        ndx, ndy, ndz = self._normalize_direction(direction)
        d = _vec3(ndx, ndy, ndz)
        self._ensure_query_pipeline()
        rapier_filter = self._build_query_filter(filter, query_filter)
        hits: list[RayHit] = []

        def callback(ch, intersection) -> bool:
            collider = self._collider_map.get(ch.index)
            if collider is not None:
                toi = float(getattr(intersection, "toi", 0.0))
                n = intersection.normal
                hits.append(
                    RayHit(
                        collider=collider.handle,
                        body=collider.body.handle,
                        position=(
                            float(o.x + d.x * toi),
                            float(o.y + d.y * toi),
                            float(o.z + d.z * toi),
                        ),
                        normal=(float(n.x), float(n.y), float(n.z)),
                        distance=toi,
                    )
                )
            return True

        self._world.query_pipeline.intersect_ray(
            rp.Ray(o, d), max_distance, True, callback, rapier_filter
        )
        hits.sort(key=lambda hit: hit.distance)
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
        shape = _rapier_shape(description)
        pose = _isometry(position, rotation)
        ndx, ndy, ndz = self._normalize_direction(direction)
        if ndx == 0.0 and ndy == 0.0 and ndz == 0.0:
            return None
        self._ensure_query_pipeline()
        rapier_filter = self._build_query_filter(filter, query_filter)
        options = rp.ShapeCastOptions(max_time_of_impact=float(max_distance))
        result = self._world.query_pipeline.cast_shape(
            pose, rp.Vec3(ndx, ndy, ndz), shape, options, rapier_filter
        )
        if result is None:
            return None
        ch, hit = result
        collider = self._collider_map.get(ch.index)
        if collider is None:
            return None
        toi = float(getattr(hit, "time_of_impact", 0.0))
        w = getattr(hit, "witness1", None)
        n = getattr(hit, "normal1", None)
        pos = (
            (float(w.x), float(w.y), float(w.z))
            if w is not None
            else (
                float(position[0] + ndx * toi),
                float(position[1] + ndy * toi),
                float(position[2] + ndz * toi),
            )
        )
        normal = (
            (float(n.x), float(n.y), float(n.z))
            if n is not None
            else (0.0, 0.0, 0.0)
        )
        return ShapeCastHit(
            collider=collider.handle,
            body=collider.body.handle,
            position=pos,
            normal=normal,
            distance=toi,
            time_of_impact=toi,
        )

    def overlap_point(
        self,
        point: tuple[float, float, float],
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> list[OverlapResult]:
        p = _point3(*point)
        self._ensure_query_pipeline()
        rapier_filter = self._build_query_filter(filter, query_filter)
        results: list[OverlapResult] = []

        def callback(ch: rp.ColliderHandle) -> bool:
            record = self._collider_map.get(ch.index)
            if record is not None:
                results.append(OverlapResult(collider=record.handle, body=record.body.handle))
            return True

        self._world.query_pipeline.intersect_point(p, callback, rapier_filter)
        return results

    def overlap_shape(
        self,
        description: ColliderDescription,
        position: tuple[float, float, float],
        rotation: tuple[float, float, float, float],
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> list[OverlapResult]:
        shape = _rapier_shape(description)
        pose = _isometry(position, rotation)
        self._ensure_query_pipeline()
        rapier_filter = self._build_query_filter(filter, query_filter)
        results: list[OverlapResult] = []

        def callback(ch: rp.ColliderHandle) -> bool:
            record = self._collider_map.get(ch.index)
            if record is not None:
                results.append(OverlapResult(collider=record.handle, body=record.body.handle))
            return True

        self._world.query_pipeline.intersect_shape(pose, shape, callback, rapier_filter)
        return results

    # ------------------------------------------------------------------ events
    def poll_collision_events(self) -> list[CollisionEvent]:
        events = list(self._collector.collision_events)
        self._collector.collision_events.clear()
        return events

    def poll_sensor_events(self) -> list[SensorEvent]:
        events = list(self._collector.sensor_events)
        self._collector.sensor_events.clear()
        return events

    # ------------------------------------------------------------------ internals
    def _remove_joints_for_body(self, rapier_body) -> None:
        for jid, rapier_handle in list(self._joints.items()):
            try:
                joint = self._world.impulse_joints.get(rapier_handle)
            except Exception:
                joint = None
            if joint is None:
                continue
            if getattr(joint, "body1", None) == rapier_body or getattr(joint, "body2", None) == rapier_body:
                try:
                    self._world.impulse_joints.remove(rapier_handle, True)
                except Exception:
                    pass
                self._joints.pop(jid, None)
                self._joint_types.pop(jid, None)

    def _build_query_filter(self, filter, query_filter):
        qf = rp.QueryFilter()
        collision = filter
        if query_filter is not None and query_filter.collision_filter is not None:
            collision = query_filter.collision_filter
        if collision is not None:
            qf = qf.groups(_rapier_filter(collision))
        if query_filter is not None:
            if query_filter.exclude_collider is not None:
                ch = self._colliders.get(query_filter.exclude_collider.index)
                if ch is not None:
                    qf = qf.exclude_collider(ch)
            if query_filter.exclude_body is not None:
                bh = self._bodies.get(query_filter.exclude_body.index)
                if bh is not None:
                    qf = qf.exclude_rigid_body(bh)
            if not query_filter.include_sensors:
                qf = qf.exclude_sensors()
            if query_filter.exclude_dynamic:
                qf = qf.exclude_dynamic()
            if query_filter.exclude_fixed:
                qf = qf.exclude_fixed()
            if query_filter.exclude_kinematic:
                qf = qf.exclude_kinematic()
        return qf

    def _get_body_handle(self, handle: BodyHandle):
        """Return the Rapier RigidBodyHandle, or None if invalid/stale."""
        rh = self._bodies.get(handle.index)
        if rh is None:
            return None
        body = self._world.rigid_bodies.get(rh)
        if body is None:
            return None
        return rh

    def _get_body(self, handle: BodyHandle):
        """Return the Rapier RigidBody object, or None if invalid/stale."""
        rh = self._get_body_handle(handle)
        if rh is None:
            return None
        return self._world.rigid_bodies.get(rh)


class _BodyRecord:
    __slots__ = ("handle", "rapier_handle", "body_type")

    def __init__(self, handle: BodyHandle, rapier_handle: rp.RigidBodyHandle, body_type: BodyType) -> None:
        self.handle = handle
        self.rapier_handle = rapier_handle
        self.body_type = body_type


class _ColliderRecord:
    __slots__ = ("handle", "rapier_handle", "body", "is_sensor")

    def __init__(
        self,
        handle: ColliderHandle,
        rapier_handle: rp.ColliderHandle,
        body: _BodyRecord,
        is_sensor: bool = False,
    ) -> None:
        self.handle = handle
        self.rapier_handle = rapier_handle
        self.body = body
        self.is_sensor = is_sensor


__all__ = ["RapierPhysicsBackend"]
