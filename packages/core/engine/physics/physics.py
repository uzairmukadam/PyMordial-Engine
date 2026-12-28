"""High-level Physics API.

Physics owns the physics simulation world and integrates with the fixed-step
Runtime and ECS. It wraps a PhysicsDevice supplied explicitly or by the standard
distribution composition. Providers own the concrete simulation implementation.

Resources/ECS must not import Physics. Application owns both and wires physics
into the fixed-step lifecycle. Concrete implementations are supplied by outer
composition or explicit PhysicsDevice injection.
"""

from __future__ import annotations

from typing import Optional

from engine.physics.device import PhysicsDevice
from engine.physics.handles import BodyHandle, ColliderHandle, JointHandle, NULL_HANDLE
from engine.physics.types import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    CollisionFilter,
    CollisionEvent,
    JointDescription,
    OverlapResult,
    QueryFilter,
    RayHit,
    SensorEvent,
    ShapeCastHit,
)
from engine.runtime.composition import create_default_device


class Physics:
    """High-level physics service.

    Owns a PhysicsDevice and provides the public physics API. Bodies and
    colliders are referenced through opaque handles. ECS association is
    maintained by the caller (or by a physics Module) via the body/collider
    handles stored on ECS entities.
    """

    def __init__(self, use_rapier: bool = True, device: Optional[PhysicsDevice] = None) -> None:
        if device is not None:
            if not isinstance(device, PhysicsDevice):
                raise TypeError("Physics device must implement PhysicsDevice")
            self._device: PhysicsDevice = device
        else:
            self._device = (
                create_default_device("physics")
                if use_rapier
                else create_default_device("physics", reference=True)
            )
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    @property
    def device(self) -> PhysicsDevice:
        return self._device

    @property
    def capabilities(self):
        return self._device.capabilities()

    def start(self) -> None:
        if self._started:
            return
        self._started = True

    def set_gravity(self, x: float, y: float, z: float) -> None:
        self._device.set_gravity(x, y, z)

    def get_gravity(self):
        return self._device.get_gravity()

    def step(self, dt: float) -> None:
        """Advance the physics simulation by one fixed timestep ``dt``."""
        self._device.step(dt)

    def shutdown(self) -> None:
        if not self._started:
            return
        self._device.shutdown()
        self._started = False

    # ------------------------------------------------------------------ bodies
    def create_body(self, description: BodyDescription) -> BodyHandle:
        return self._device.create_body(description)

    def destroy_body(self, handle: BodyHandle) -> None:
        self._device.destroy_body(handle)

    def set_body_transform(
        self,
        handle: BodyHandle,
        position,
        rotation,
    ) -> None:
        self._device.set_body_transform(handle, tuple(position), tuple(rotation))

    def get_body_transform(self, handle: BodyHandle):
        return self._device.get_body_transform(handle)

    def set_body_transforms(self, bodies, positions, rotations) -> None:
        self._device.set_body_transforms(bodies, positions, rotations)

    def get_body_transforms(self, bodies):
        return self._device.get_body_transforms(bodies)

    def set_body_linear_velocity(self, handle: BodyHandle, velocity) -> None:
        self._device.set_body_linear_velocity(handle, tuple(velocity))

    def get_body_linear_velocity(self, handle: BodyHandle):
        return self._device.get_body_linear_velocity(handle)

    def set_body_angular_velocity(self, handle: BodyHandle, velocity) -> None:
        self._device.set_body_angular_velocity(handle, tuple(velocity))

    def get_body_angular_velocity(self, handle: BodyHandle):
        return self._device.get_body_angular_velocity(handle)

    def apply_force(self, handle: BodyHandle, force) -> None:
        self._device.apply_force(handle, tuple(force))

    def apply_torque(self, handle: BodyHandle, torque) -> None:
        self._device.apply_torque(handle, tuple(torque))

    def apply_impulse(self, handle: BodyHandle, impulse) -> None:
        self._device.apply_impulse(handle, tuple(impulse))

    def apply_torque_impulse(self, handle: BodyHandle, torque_impulse) -> None:
        self._device.apply_torque_impulse(handle, tuple(torque_impulse))

    def set_body_damping(self, handle: BodyHandle, linear: float, angular: float) -> None:
        self._device.set_body_damping(handle, linear, angular)

    def set_body_gravity_scale(self, handle: BodyHandle, scale: float) -> None:
        self._device.set_body_gravity_scale(handle, scale)

    def set_body_rotation_locked(self, handle: BodyHandle, locked: bool) -> None:
        """Lock or unlock all rotational degrees of freedom of a body."""
        self._device.set_body_rotation_locked(handle, bool(locked))

    def wake_body(self, handle: BodyHandle) -> None:
        self._device.wake_body(handle)

    def is_body_valid(self, handle: BodyHandle) -> bool:
        return self._device.is_body_valid(handle)

    def sleep_body(self, handle: BodyHandle) -> None:
        self._device.sleep_body(handle)

    def set_body_additional_mass(self, handle: BodyHandle, mass: float) -> None:
        self._device.set_body_additional_mass(handle, mass)

    # ------------------------------------------------------------------ joints
    def create_joint(self, description: JointDescription) -> JointHandle:
        return self._device.create_joint(description)

    def destroy_joint(self, handle: JointHandle) -> None:
        self._device.destroy_joint(handle)

    def is_joint_valid(self, handle: JointHandle) -> bool:
        return self._device.is_joint_valid(handle)

    def set_joint_limits(self, handle: JointHandle, lower, upper) -> None:
        self._device.set_joint_limits(handle, lower, upper)

    def set_joint_motor(
        self,
        handle: JointHandle,
        velocity=None,
        max_force=None,
        position=None,
    ) -> None:
        self._device.set_joint_motor(
            handle, velocity=velocity, max_force=max_force, position=position
        )

    # ------------------------------------------------------------------ world config
    def set_solver_iterations(self, iterations: int) -> None:
        self._device.set_solver_iterations(iterations)

    def get_solver_iterations(self) -> int:
        return self._device.get_solver_iterations()

    @staticmethod
    def interpolation_alpha(accumulator: float, fixed_dt: float) -> float:
        """Return a render interpolation alpha in [0, 1]."""
        if fixed_dt <= 0.0:
            return 0.0
        return max(0.0, min(1.0, float(accumulator) / float(fixed_dt)))

    # ------------------------------------------------------------------ colliders
    def create_collider(self, body: BodyHandle, description: ColliderDescription) -> ColliderHandle:
        return self._device.create_collider(body, description)

    def destroy_collider(self, handle: ColliderHandle) -> None:
        self._device.destroy_collider(handle)

    def set_collider_filter(self, handle: ColliderHandle, filter: CollisionFilter) -> None:
        self._device.set_collider_filter(handle, filter)

    def set_collider_sensor(self, handle: ColliderHandle, is_sensor: bool) -> None:
        self._device.set_collider_sensor(handle, is_sensor)

    def is_collider_valid(self, handle: ColliderHandle) -> bool:
        return self._device.is_collider_valid(handle)

    # ------------------------------------------------------------------ queries
    def raycast(
        self,
        origin,
        direction,
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ):
        return self._device.raycast(
            tuple(origin), tuple(direction), max_distance, filter, query_filter
        )

    def raycast_all(
        self,
        origin,
        direction,
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ):
        return self._device.raycast_all(
            tuple(origin), tuple(direction), max_distance, filter, query_filter
        )

    def shape_cast(
        self,
        description: ColliderDescription,
        position,
        rotation,
        direction,
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ):
        return self._device.shape_cast(
            description,
            tuple(position),
            tuple(rotation),
            tuple(direction),
            max_distance,
            filter,
            query_filter,
        )

    def overlap_point(
        self,
        point,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ):
        return self._device.overlap_point(tuple(point), filter, query_filter)

    def overlap_shape(
        self,
        description: ColliderDescription,
        position,
        rotation,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ):
        return self._device.overlap_shape(
            description, tuple(position), tuple(rotation), filter, query_filter
        )

    # ------------------------------------------------------------------ events
    def poll_collision_events(self, predicate=None):
        events = self._device.poll_collision_events()
        if predicate is not None:
            events = [event for event in events if predicate(event)]
        return events

    def poll_sensor_events(self, predicate=None):
        events = self._device.poll_sensor_events()
        if predicate is not None:
            events = [event for event in events if predicate(event)]
        return events


__all__ = ["Physics"]
