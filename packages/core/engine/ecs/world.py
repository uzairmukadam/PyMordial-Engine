"""ECS world: the main ECS service.

Owns the entity allocator, generic component storages, and transform storage.
Provides a friendly public API for entity/component lifecycle and queries.

Main-thread only: entity creation/destruction, component mutation, and query
iteration when mutation may occur.
"""

from __future__ import annotations

from typing import Generic, Iterator, TypeVar

from engine.ecs.allocator import EntityAllocator
from engine.ecs.components import ComponentStorage
from engine.ecs.entity import Entity
from engine.ecs.transforms import TransformStorage

T = TypeVar("T")


class World:
    """The ECS world service."""

    def __init__(self, initial_capacity: int = 4096) -> None:
        self._allocator = EntityAllocator(initial_capacity=initial_capacity)
        self._storages: dict[type, ComponentStorage] = {}
        self._transforms = TransformStorage()

    # ------------------------------------------------------------------ entities
    def create_entity(self) -> Entity:
        return self._allocator.allocate()

    def destroy_entity(self, entity: Entity) -> bool:
        if not self._allocator.is_alive(entity):
            return False
        # Remove all components for this entity.
        for storage in self._storages.values():
            storage.remove(entity)
        self._transforms.remove(entity)
        return self._allocator.free(entity)

    def is_alive(self, entity: Entity) -> bool:
        return self._allocator.is_alive(entity)

    @property
    def active_count(self) -> int:
        return self._allocator.active_count

    def active_entities(self) -> list[Entity]:
        return self._allocator.active_entities()

    def clear(self) -> None:
        for storage in self._storages.values():
            storage.clear()
        self._transforms.clear()
        self._allocator.clear()

    # ------------------------------------------------------------------ components
    def add_component(self, entity: Entity, component_type: type, value) -> None:
        if not self.is_alive(entity):
            raise ValueError(f"Cannot add component to non-alive entity: {entity}")
        storage = self._storages.get(component_type)
        if storage is None:
            storage = ComponentStorage(component_type)
            self._storages[component_type] = storage
        storage.add(entity, value)

    def get_component(self, entity: Entity, component_type: type):
        storage = self._storages.get(component_type)
        if storage is None:
            return None
        return storage.get(entity)

    def has_component(self, entity: Entity, component_type: type) -> bool:
        storage = self._storages.get(component_type)
        if storage is None:
            return False
        return storage.has(entity)

    def remove_component(self, entity: Entity, component_type: type) -> bool:
        storage = self._storages.get(component_type)
        if storage is None:
            return False
        return storage.remove(entity)

    def component_count(self, component_type: type) -> int:
        storage = self._storages.get(component_type)
        return len(storage) if storage is not None else 0

    # ------------------------------------------------------------------ transforms
    def add_transform(self, entity: Entity) -> None:
        if not self.is_alive(entity):
            raise ValueError(f"Cannot add transform to non-alive entity: {entity}")
        self._transforms.add(entity)

    def has_transform(self, entity: Entity) -> bool:
        return self._transforms.has(entity)

    def get_transform(self, entity: Entity):
        return self._transforms.get(entity)

    def set_position(self, entity: Entity, position) -> None:
        self._transforms.set_position(entity, position)

    def set_rotation(self, entity: Entity, rotation) -> None:
        self._transforms.set_rotation(entity, rotation)

    def set_scale(self, entity: Entity, scale) -> None:
        self._transforms.set_scale(entity, scale)

    def set_trs(self, entity: Entity, position, rotation, scale) -> None:
        self._transforms.set_trs(entity, position, rotation, scale)

    def refresh_transforms(self) -> int:
        return self._transforms.refresh_matrices()

    # ------------------------------------------------------------------ batch transform access
    def positions_view(self):
        return self._transforms.positions_view()

    def rotations_view(self):
        return self._transforms.rotations_view()

    def scales_view(self):
        return self._transforms.scales_view()

    def matrices_view(self):
        return self._transforms.matrices_view()

    # ------------------------------------------------------------------ queries
    def query(self, *component_types: type) -> Iterator[tuple[Entity, ...]]:
        """Yield tuples of entities that have all the given components.

        If no component types are given, yields all live entities.
        """
        if not component_types:
            for entity in self.active_entities():
                yield (entity,)
            return

        # Iterate the smallest component set for efficiency.
        storages = []
        for ct in component_types:
            storage = self._storages.get(ct)
            if storage is None:
                return
            storages.append(storage)
        base = min(storages, key=len)
        needed = [s for s in storages if s is not base]
        for entity, _value in base.items():
            if all(s.has(entity) for s in needed):
                yield (entity,)

    # ------------------------------------------------------------------ transform slot access (for physics sync)
    def active_transform_entities(self) -> list[Entity]:
        """Return entities with transforms in dense slot order.

        Slot i corresponds to row i of positions_view()/rotations_view().
        """
        return [
            Entity(index=index, generation=self._allocator.generation(index))
            for index in self._transforms.active_entity_slots()
        ]


__all__ = ["World"]
