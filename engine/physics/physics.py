"""High-level Physics API (NC-4A).

Physics owns the physics simulation world and integrates with the NC-1
fixed-step Runtime and the NC-2 ECS. It wraps a PhysicsDevice. The Rapier
backend is the default production backend; the pure-Python backend is retained
only as a reference/test implementation and is never selected silently when
Rapier is available.

Resources/ECS must not import Physics. Application owns both and wires physics
into the fixed-step lifecycle. Concrete implementations are supplied by outer
composition or explicit PhysicsDevice injection.
"""

from __future__ import annotations

from typing import Optional

from engine.physics.device import PhysicsDevice
from engine.physics.handles import BodyHandle, ColliderHandle, NULL_HANDLE
from engine.physics.types import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    CollisionFilter,
    CollisionEvent,
    OverlapResult,
    RayHit,
    SensorEvent,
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

    def wake_body(self, handle: BodyHandle) -> None:
        self._device.wake_body(handle)

    def is_body_valid(self, handle: BodyHandle) -> bool:
        return self._device.is_body_valid(handle)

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
    ):
        return self._device.raycast(tuple(origin), tuple(direction), max_distance, filter)

    def overlap_point(
        self,
        point,
        filter: Optional[CollisionFilter] = None,
    ):
        return self._device.overlap_point(tuple(point), filter)

    def overlap_shape(
        self,
        description: ColliderDescription,
        position,
        rotation,
        filter: Optional[CollisionFilter] = None,
    ):
        return self._device.overlap_shape(
            description, tuple(position), tuple(rotation), filter
        )

    # ------------------------------------------------------------------ events
    def poll_collision_events(self):
        return self._device.poll_collision_events()

    def poll_sensor_events(self):
        return self._device.poll_sensor_events()


__all__ = ["Physics"]
