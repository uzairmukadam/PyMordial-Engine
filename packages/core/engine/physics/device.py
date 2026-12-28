"""PhysicsDevice contract.

The PhysicsDevice is the internal surface between the high-level Physics API
and the backend. It expresses physics concepts, not renamed Rapier calls.
Backend objects remain private to the backend module.
"""

from __future__ import annotations

from typing import Optional

from engine.physics.handles import BodyHandle, ColliderHandle, JointHandle, NULL_HANDLE
from engine.physics.types import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    CollisionFilter,
    JointDescription,
    PhysicsCapabilities,
    QueryFilter,
    ShapeCastHit,
)


class PhysicsDeviceError(Exception):
    """Raised for PhysicsDevice/backend failures."""


class PhysicsDevice:
    """Physics device contract.

    A concrete backend implements these methods. Higher layers hold a
    PhysicsDevice and never touch backend objects directly.
    """

    # ------------------------------------------------------------------ lifecycle
    def capabilities(self) -> PhysicsCapabilities:
        """Return read-only backend capabilities."""
        raise NotImplementedError

    def set_gravity(self, x: float, y: float, z: float) -> None:
        """Set the world gravity vector."""
        raise NotImplementedError

    def get_gravity(self) -> tuple[float, float, float]:
        """Return the current world gravity vector."""
        raise NotImplementedError

    def step(self, dt: float) -> None:
        """Advance the physics simulation by one fixed timestep ``dt``."""
        raise NotImplementedError

    def shutdown(self) -> None:
        """Release all physics backend resources."""
        raise NotImplementedError

    # ------------------------------------------------------------------ bodies
    def create_body(self, description: BodyDescription) -> BodyHandle:
        """Create a rigid body and return its handle."""
        raise NotImplementedError

    def destroy_body(self, handle: BodyHandle) -> None:
        """Destroy a rigid body and its attached colliders."""
        raise NotImplementedError

    def set_body_transform(
        self,
        handle: BodyHandle,
        position: tuple[float, float, float],
        rotation: tuple[float, float, float, float],
    ) -> None:
        """Set a body's transform (authoritative for static/kinematic)."""
        raise NotImplementedError

    def get_body_transform(
        self, handle: BodyHandle
    ) -> Optional[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
        """Return ((x,y,z), (x,y,z,w)) or None if invalid/stale."""
        raise NotImplementedError

    def set_body_transforms(self, bodies, positions, rotations) -> None:
        """Set transforms for multiple bodies in one batch call."""
        for i, handle in enumerate(bodies):
            pos = positions[i]
            rot = rotations[i]
            self.set_body_transform(
                handle,
                (float(pos[0]), float(pos[1]), float(pos[2])),
                (float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])),
            )

    def get_body_transforms(self, bodies):
        """Read transforms for multiple bodies.

        Returns ``(positions, rotations)`` parallel sequences; missing/stale
        bodies get identity values.
        """
        positions = []
        rotations = []
        for handle in bodies:
            transform = self.get_body_transform(handle)
            if transform is None:
                positions.append((0.0, 0.0, 0.0))
                rotations.append((0.0, 0.0, 0.0, 1.0))
            else:
                positions.append(transform[0])
                rotations.append(transform[1])
        return positions, rotations

    def set_body_linear_velocity(
        self, handle: BodyHandle, velocity: tuple[float, float, float]
    ) -> None:
        raise NotImplementedError

    def get_body_linear_velocity(self, handle: BodyHandle) -> Optional[tuple[float, float, float]]:
        raise NotImplementedError

    def set_body_angular_velocity(
        self, handle: BodyHandle, velocity: tuple[float, float, float]
    ) -> None:
        raise NotImplementedError

    def get_body_angular_velocity(self, handle: BodyHandle) -> Optional[tuple[float, float, float]]:
        raise NotImplementedError

    def apply_force(self, handle: BodyHandle, force: tuple[float, float, float]) -> None:
        raise NotImplementedError

    def apply_torque(self, handle: BodyHandle, torque: tuple[float, float, float]) -> None:
        raise NotImplementedError

    def apply_impulse(self, handle: BodyHandle, impulse: tuple[float, float, float]) -> None:
        raise NotImplementedError

    def apply_torque_impulse(
        self, handle: BodyHandle, torque_impulse: tuple[float, float, float]
    ) -> None:
        raise NotImplementedError

    def set_body_damping(
        self, handle: BodyHandle, linear: float, angular: float
    ) -> None:
        raise NotImplementedError

    def set_body_gravity_scale(self, handle: BodyHandle, scale: float) -> None:
        raise NotImplementedError

    def set_body_rotation_locked(self, handle: BodyHandle, locked: bool) -> None:
        """Lock or unlock all rotational degrees of freedom of a body."""
        raise NotImplementedError

    def wake_body(self, handle: BodyHandle) -> None:
        raise NotImplementedError

    def is_body_valid(self, handle: BodyHandle) -> bool:
        raise NotImplementedError

    def sleep_body(self, handle: BodyHandle) -> None:
        """Put a body to sleep immediately."""
        raise NotImplementedError

    def set_body_additional_mass(self, handle: BodyHandle, mass: float) -> None:
        """Set an additional mass override for a body."""
        raise NotImplementedError

    # ------------------------------------------------------------------ colliders
    def create_collider(
        self, body: BodyHandle, description: ColliderDescription
    ) -> ColliderHandle:
        """Attach a collider to a body and return its handle."""
        raise NotImplementedError

    def destroy_collider(self, handle: ColliderHandle) -> None:
        """Destroy a collider."""
        raise NotImplementedError

    def set_collider_filter(self, handle: ColliderHandle, filter: CollisionFilter) -> None:
        raise NotImplementedError

    def set_collider_sensor(self, handle: ColliderHandle, is_sensor: bool) -> None:
        raise NotImplementedError

    def is_collider_valid(self, handle: ColliderHandle) -> bool:
        raise NotImplementedError

    # ------------------------------------------------------------------ joints
    def create_joint(self, description: JointDescription) -> JointHandle:
        """Create a joint between two bodies and return its handle."""
        raise NotImplementedError

    def destroy_joint(self, handle: JointHandle) -> None:
        raise NotImplementedError

    def is_joint_valid(self, handle: JointHandle) -> bool:
        raise NotImplementedError

    def set_joint_limits(
        self, handle: JointHandle, lower: Optional[float], upper: Optional[float]
    ) -> None:
        raise NotImplementedError

    def set_joint_motor(
        self,
        handle: JointHandle,
        velocity: Optional[float] = None,
        max_force: Optional[float] = None,
        position: Optional[float] = None,
    ) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------ world config
    def set_solver_iterations(self, iterations: int) -> None:
        raise NotImplementedError

    def get_solver_iterations(self) -> int:
        raise NotImplementedError

    # ------------------------------------------------------------------ queries
    def raycast(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> Optional[RayHit]:
        raise NotImplementedError

    def raycast_all(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_distance: float = 1000.0,
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> list[RayHit]:
        """Return all ray hits along the ray, sorted by distance."""
        raise NotImplementedError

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
        """Sweep a shape along ``direction`` and return the earliest hit."""
        raise NotImplementedError

    def overlap_point(
        self,
        point: tuple[float, float, float],
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> list[OverlapResult]:
        raise NotImplementedError

    def overlap_shape(
        self,
        description: ColliderDescription,
        position: tuple[float, float, float],
        rotation: tuple[float, float, float, float],
        filter: Optional[CollisionFilter] = None,
        query_filter: Optional[QueryFilter] = None,
    ) -> list[OverlapResult]:
        raise NotImplementedError

    # ------------------------------------------------------------------ events
    def poll_collision_events(self) -> list[CollisionEvent]:
        """Return pending collision start/stop events since last poll."""
        raise NotImplementedError

    def poll_sensor_events(self) -> list[SensorEvent]:
        """Return pending sensor start/stop events since last poll."""
        raise NotImplementedError


__all__ = [
    "PhysicsDevice",
    "PhysicsDeviceError",
]
