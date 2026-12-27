"""World Core.

World owns ECS state and coordinates its runtime lifecycle. It is the
minimum world abstraction: entity/transform ownership, physics body/collider
association, deterministic update participation, and safe cleanup.

World is NOT a level/map streaming system. It does not duplicate ECS
functionality; the ECS remains the entity universe. World adds lifecycle,
ownership, and cleanup semantics that modules and games build upon.

World instances are owned explicitly (by App or a Module). There is no global
active-world state.
"""

from __future__ import annotations

from typing import Optional

from engine.ecs.entity import Entity
from engine.ecs.world import World as EcsWorld
from engine.physics.handles import BodyHandle, ColliderHandle, NULL_HANDLE
from engine.physics.physics import Physics
from engine.physics.types import BodyDescription, BodyType, ColliderDescription, ColliderShape
from engine.physics.ecs_sync import PhysicsBody, PhysicsSync


class World:
    """A game/research world.

    Owns ECS state and the physics bodies/colliders associated with its
    entities. Provides lifecycle (activate/deactivate), deterministic update
    participation, and safe cleanup of world-owned runtime resources.
    """

    def __init__(self, name: str = "world", ecs: Optional[EcsWorld] = None) -> None:
        self.name = name
        self._ecs = ecs if ecs is not None else EcsWorld()
        self._owns_ecs = ecs is None
        self._physics: Optional[Physics] = None
        self._physics_sync: Optional[PhysicsSync] = None
        self._active = False
        # entity index -> (body handle, collider handle) owned by this world.
        self._physics_bindings: dict[int, tuple[BodyHandle, ColliderHandle]] = {}

    # ------------------------------------------------------------------ lifecycle
    @property
    def ecs(self) -> EcsWorld:
        """The ECS world owned or referenced by this world."""
        return self._ecs

    @property
    def is_active(self) -> bool:
        return self._active

    def activate(self) -> None:
        """Activate the world. Entities/systems may be created after activation."""
        self._active = True

    def deactivate(self) -> None:
        """Deactivate the world. No new entities/systems may be created."""
        self._active = False

    # ------------------------------------------------------------------ physics wiring
    def bind_physics(self, physics: Physics, physics_sync: Optional[PhysicsSync] = None) -> None:
        """Associate this world with a physics service for body/collider ownership."""
        self._physics = physics
        self._physics_sync = physics_sync

    # ------------------------------------------------------------------ entities
    def create_entity(self) -> Entity:
        """Create an entity in this world's ECS. Requires an active world."""
        if not self._active:
            raise RuntimeError(f"World '{self.name}' is not active")
        return self._ecs.create_entity()

    def destroy_entity(self, entity: Entity) -> bool:
        """Destroy an entity and its world-owned physics body/collider."""
        binding = self._physics_bindings.pop(entity.index, None)
        if self._physics_sync is not None:
            self._physics_sync.unregister(entity)
        if binding is not None:
            body, collider = binding
            if self._physics is not None:
                if not collider.is_null:
                    self._physics.destroy_collider(collider)
                if not body.is_null:
                    self._physics.destroy_body(body)
        return self._ecs.destroy_entity(entity)

    def is_alive(self, entity: Entity) -> bool:
        return self._ecs.is_alive(entity)

    @property
    def active_count(self) -> int:
        return self._ecs.active_count

    # ------------------------------------------------------------------ physics body helpers
    def create_body_for_entity(
        self,
        entity: Entity,
        description: BodyDescription,
        collider: Optional[ColliderDescription] = None,
    ) -> BodyHandle:
        """Create a physics body for an entity and record world ownership.

        The body/collider are destroyed automatically when the entity is
        destroyed or the world is shut down.
        """
        if not self._active:
            raise RuntimeError(f"World '{self.name}' is not active")
        if self._physics is None:
            raise RuntimeError(f"World '{self.name}' has no physics service bound")
        body = self._physics.create_body(description)
        collider_handle = NULL_HANDLE
        if collider is not None:
            collider_handle = self._physics.create_collider(body, collider)
        self._physics_bindings[entity.index] = (body, collider_handle)
        try:
            self._ecs.add_component(
                entity,
                PhysicsBody,
                PhysicsBody(
                    body=body,
                    body_type=description.body_type,
                    sync_enabled=True,
                ),
            )
        except ValueError:
            pass
        if self._physics_sync is not None:
            self._physics_sync.register(entity, body, description.body_type)
        return body

    def body_for_entity(self, entity: Entity) -> Optional[BodyHandle]:
        """Return the world-owned physics body for an entity, if any."""
        binding = self._physics_bindings.get(entity.index)
        return None if binding is None else binding[0]

    # ------------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        """Deterministic per-frame update. No-op when inactive."""
        if not self._active:
            return
        # World-owned per-frame logic goes here. Currently the ECS and physics
        # are driven by the runtime loop; World coordinates ownership only.
        return None

    # ------------------------------------------------------------------ shutdown
    def shutdown(self) -> None:
        """Destroy all world-owned runtime resources and deactivate."""
        self.deactivate()
        # Destroy all world-owned physics bodies/colliders.
        for body, collider in list(self._physics_bindings.values()):
            if self._physics is not None:
                if not collider.is_null:
                    self._physics.destroy_collider(collider)
                if not body.is_null:
                    self._physics.destroy_body(body)
        self._physics_bindings.clear()
        if self._physics_sync is not None:
            self._physics_sync.clear()
            self._physics_sync = None
        if self._owns_ecs:
            self._ecs.clear()
        self._physics = None


__all__ = ["World"]
