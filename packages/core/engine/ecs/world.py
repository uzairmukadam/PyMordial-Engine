"""ECS world: the main ECS service.

Owns the entity allocator, generic component storages, and transform storage.
Provides a friendly public API for entity/component lifecycle and queries.

Main-thread only: entity creation/destruction, component mutation, and query
iteration when mutation may occur.
"""

from __future__ import annotations

from typing import Generic, Iterator, TypeVar

import numpy as np

from engine.ecs.allocator import EntityAllocator
from engine.ecs.components import ComponentStorage
from engine.ecs.entity import Entity
from engine.ecs.transforms import TransformStorage, trs_to_mat4

T = TypeVar("T")


class World:
    """The ECS world service."""

    def __init__(self, initial_capacity: int = 4096) -> None:
        self._allocator = EntityAllocator(initial_capacity=initial_capacity)
        self._storages: dict[type, ComponentStorage] = {}
        self._transforms = TransformStorage()
        self._parent: dict[int, Entity] = {}
        self._children: dict[int, list[Entity]] = {}
        self._entity_cache: dict[int, Entity] = {}

    def _cached_entity(self, index: int, generation: int) -> Entity:
        entity = self._entity_cache.get(index)
        if entity is not None and entity.generation == generation:
            return entity
        entity = Entity(index=index, generation=generation)
        self._entity_cache[index] = entity
        return entity

    # ------------------------------------------------------------------ entities
    def create_entity(self) -> Entity:
        return self._allocator.allocate()

    def destroy_entity(self, entity: Entity) -> bool:
        if not self._allocator.is_alive(entity):
            return False
        self._detach_hierarchy(entity)
        # Remove all components for this entity.
        for storage in self._storages.values():
            storage.remove(entity)
        self._transforms.remove(entity)
        return self._allocator.free(entity)

    def _detach_hierarchy(self, entity: Entity) -> None:
        index = entity.index
        parent = self._parent.pop(index, None)
        if parent is not None:
            siblings = self._children.get(parent.index)
            if siblings:
                self._children[parent.index] = [c for c in siblings if c.index != index]
                if not self._children[parent.index]:
                    self._children.pop(parent.index, None)
        for child in self._children.pop(index, []):
            self._parent.pop(child.index, None)

    def set_parent(self, child: Entity, parent: Entity | None) -> None:
        """Attach ``child`` under ``parent`` (or detach with ``None``)."""
        if not self.is_alive(child):
            raise ValueError(f"Non-alive child entity: {child}")
        if parent is not None:
            if not self.is_alive(parent):
                raise ValueError(f"Non-alive parent entity: {parent}")
            if parent.index == child.index:
                raise ValueError("An entity cannot be its own parent")
            cursor: Entity | None = parent
            while cursor is not None:
                if cursor.index == child.index:
                    raise ValueError("Reparenting would create a hierarchy cycle")
                cursor = self._parent.get(cursor.index)
        old_parent = self._parent.get(child.index)
        if old_parent is not None:
            siblings = [c for c in self._children.get(old_parent.index, []) if c.index != child.index]
            if siblings:
                self._children[old_parent.index] = siblings
            else:
                self._children.pop(old_parent.index, None)
        if parent is None:
            self._parent.pop(child.index, None)
        else:
            self._parent[child.index] = parent
            self._children.setdefault(parent.index, []).append(child)

    def get_parent(self, entity: Entity) -> Entity | None:
        return self._parent.get(entity.index)

    def children_of(self, entity: Entity) -> tuple[Entity, ...]:
        return tuple(self._children.get(entity.index, ()))

    def root_entities(self) -> list[Entity]:
        return [entity for entity in self.active_entities() if entity.index not in self._parent]

    def world_matrix(self, entity: Entity) -> np.ndarray:
        """Return the entity's world-space transform matrix (parent chain applied)."""
        local = self._transforms.get(entity)
        if local is None:
            matrix = np.eye(4, dtype=np.float32)
        else:
            matrix = np.asarray(
                trs_to_mat4(local.position, local.rotation, local.scale),
                dtype=np.float32,
            )
        parent = self._parent.get(entity.index)
        if parent is None:
            return matrix
        return np.matmul(self.world_matrix(parent), matrix)

    def world_position(self, entity: Entity) -> tuple[float, float, float]:
        matrix = self.world_matrix(entity)
        return (float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3]))

    def is_alive(self, entity: Entity) -> bool:
        return self._allocator.is_alive(entity)

    @property
    def active_count(self) -> int:
        return self._allocator.active_count

    def active_entities(self) -> list[Entity]:
        return [
            self._cached_entity(index, self._allocator.generation(index))
            for index in self._allocator.active_indices()
        ]

    def clear(self) -> None:
        for storage in self._storages.values():
            storage.clear()
        self._transforms.clear()
        self._parent.clear()
        self._children.clear()
        self._entity_cache.clear()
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

    def write_transform_matrix(self, entity: Entity, out) -> bool:
        """Write the entity's local transform matrix into ``out`` (no copies)."""
        return self._transforms.write_matrix(entity, out)

    def transform_slot(self, entity: Entity) -> int | None:
        """Return the dense transform-storage slot for an entity, or None."""
        return self._transforms.slot_of(entity)

    def mark_transform_slots_dirty(self, slots) -> None:
        """Mark dense transform slots dirty after direct array mutation."""
        self._transforms.mark_slots_dirty(slots)

    def has_dirty_transforms(self) -> bool:
        return self._transforms.has_dirty_transforms()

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
        for index, generation, _value in base.raw_items():
            entity = self._cached_entity(index, generation)
            if all(s.has(entity) for s in needed):
                yield (entity,)

    # ------------------------------------------------------------------ transform slot access (for physics sync)
    def active_transform_entity_indices(self) -> list[int]:
        """Return entity indices with transforms in dense slot order (no Entity allocs)."""
        return self._transforms.active_entity_slots()

    def active_transform_entities(self) -> list[Entity]:
        """Return entities with transforms in dense slot order.

        Slot i corresponds to row i of positions_view()/rotations_view().
        """
        return [
            self._cached_entity(index, self._allocator.generation(index))
            for index in self._transforms.active_entity_slots()
        ]


__all__ = ["World"]
