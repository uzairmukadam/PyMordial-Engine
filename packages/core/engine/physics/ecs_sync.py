"""ECS <-> Physics batch synchronization.

Defines the PhysicsBody component and a PhysicsSync service that performs
bulk transform synchronization between ECS TransformStorage and the
physics world during the fixed-step lifecycle.

Transform ownership:
    Static    -> ECS/game is authoritative (written to Physics before step)
    Kinematic -> ECS/game drives target motion (written to Physics before step)
    Dynamic   -> Physics is authoritative (written to ECS after step)

This avoids per-entity Python overhead by operating on contiguous ECS batch
views wherever practical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from engine.ecs.entity import Entity
from engine.physics.device import PhysicsDevice
from engine.physics.handles import BodyHandle, NULL_HANDLE
from engine.physics.types import BodyDescription, BodyType


@dataclass(slots=True)
class PhysicsBody:
    """ECS component associating an entity with a physics body.

    ``body`` is the opaque BodyHandle. ``body_type`` declares transform
    authority. ``sync_enabled`` toggles participation in batch sync.
    """

    body: BodyHandle = field(default_factory=lambda: NULL_HANDLE)
    body_type: BodyType = BodyType.DYNAMIC
    sync_enabled: bool = True


class PhysicsSync:
    """Batch-synchronizes ECS transforms and physics bodies.

    Call ``sync_to_physics`` before the fixed physics step (for static and
    kinematic bodies) and ``sync_to_ecs`` after the step (for dynamic bodies).
    """

    def __init__(self, device: PhysicsDevice) -> None:
        self._device = device
        # entity index -> (BodyHandle, BodyType) for quick lookup during sync.
        self._entity_bodies: dict[int, tuple[BodyHandle, BodyType]] = {}
        # Last ECS transform written for ECS-owned (static/kinematic) bodies.
        self._last_synced: dict[int, tuple] = {}

    # ------------------------------------------------------------------ registration
    def register(self, entity: Entity, body: BodyHandle, body_type: BodyType) -> None:
        self._entity_bodies[entity.index] = (body, body_type)
        self._last_synced.pop(entity.index, None)

    def unregister(self, entity: Entity) -> None:
        self._entity_bodies.pop(entity.index, None)
        self._last_synced.pop(entity.index, None)

    def has(self, entity: Entity) -> bool:
        return entity.index in self._entity_bodies

    def body_for(self, entity: Entity) -> Optional[BodyHandle]:
        entry = self._entity_bodies.get(entity.index)
        return None if entry is None else entry[0]

    def body_type_for(self, entity: Entity) -> Optional[BodyType]:
        entry = self._entity_bodies.get(entity.index)
        return None if entry is None else entry[1]

    # ------------------------------------------------------------------ fast batch sync
    def sync_to_physics_fast(
        self,
        positions: np.ndarray,
        rotations: np.ndarray,
        entity_indices: list[int],
    ) -> int:
        """Fast ECS->Physics sync.

        ``entity_indices`` is aligned with the row order of ``positions`` and
        ``rotations`` (dense transform slot order). Avoids building per-tick
        entity/mapping objects and trusts registered handles.
        """
        device = self._device
        bodies = self._entity_bodies
        last_synced = self._last_synced
        body_list = []
        rows: list[int] = []
        for slot, entity_index in enumerate(entity_indices):
            entry = bodies.get(entity_index)
            if entry is None:
                continue
            body, body_type = entry
            if body.is_null:
                continue
            if body_type is not BodyType.STATIC and body_type is not BodyType.KINEMATIC:
                continue
            pos = positions[slot]
            rot = rotations[slot]
            key = (
                float(pos[0]), float(pos[1]), float(pos[2]),
                float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]),
            )
            if last_synced.get(entity_index) == key:
                continue
            last_synced[entity_index] = key
            body_list.append(body)
            rows.append(slot)
        if not body_list:
            return 0
        row_arr = np.fromiter(rows, dtype=np.intp, count=len(rows))
        device.set_body_transforms(body_list, positions[row_arr], rotations[row_arr])
        return len(body_list)

    def sync_to_ecs_fast(
        self,
        positions: np.ndarray,
        rotations: np.ndarray,
        entity_indices: list[int],
        mark_dirty=None,
    ) -> int:
        """Fast Physics->ECS sync for dynamic bodies (scalar writes)."""
        device = self._device
        bodies = self._entity_bodies
        body_list = []
        rows: list[int] = []
        for slot, entity_index in enumerate(entity_indices):
            entry = bodies.get(entity_index)
            if entry is None:
                continue
            body, body_type = entry
            if body.is_null or body_type is not BodyType.DYNAMIC:
                continue
            body_list.append(body)
            rows.append(slot)
        if not body_list:
            return 0
        pos_list, rot_list = device.get_body_transforms(body_list)
        row_arr = np.fromiter(rows, dtype=np.intp, count=len(rows))
        positions[row_arr] = np.asarray(pos_list, dtype=np.float32)
        rotations[row_arr] = np.asarray(rot_list, dtype=np.float32)
        if mark_dirty is not None:
            mark_dirty(row_arr)
        return len(body_list)

    # ------------------------------------------------------------------ batch sync
    def sync_to_physics(
        self,
        positions: np.ndarray,
        rotations: np.ndarray,
        entity_slots: list[int],
        entity_to_slot: dict[int, int],
    ) -> int:
        """Write ECS-owned transforms (static/kinematic bodies) to Physics.

        Returns the number of bodies updated.
        """
        count = 0
        for entity_index in entity_slots:
            entry = self._entity_bodies.get(entity_index)
            if entry is None:
                continue
            body, body_type = entry
            if body.is_null:
                continue
            if body_type is not BodyType.STATIC and body_type is not BodyType.KINEMATIC:
                continue
            if not self._device.is_body_valid(body):
                continue
            slot = entity_to_slot.get(entity_index)
            if slot is None:
                continue
            pos = positions[slot]
            rot = rotations[slot]
            self._device.set_body_transform(
                body,
                (float(pos[0]), float(pos[1]), float(pos[2])),
                (float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])),
            )
            count += 1
        return count

    def sync_to_ecs(
        self,
        positions: np.ndarray,
        rotations: np.ndarray,
        entity_slots: list[int],
        entity_to_slot: dict[int, int],
        mark_dirty=None,
    ) -> int:
        """Write physics-owned dynamic body transforms to ECS.

        Returns the number of ECS transforms updated.
        """
        count = 0
        dirty_slots: list[int] = []
        for entity_index in entity_slots:
            entry = self._entity_bodies.get(entity_index)
            if entry is None:
                continue
            body, body_type = entry
            if body.is_null:
                continue
            if body_type is not BodyType.DYNAMIC:
                continue
            if not self._device.is_body_valid(body):
                continue
            transform = self._device.get_body_transform(body)
            if transform is None:
                continue
            pos, rot = transform
            slot = entity_to_slot.get(entity_index)
            if slot is None:
                continue
            positions[slot] = np.array(pos, dtype=np.float32)
            rotations[slot] = np.array(rot, dtype=np.float32)
            dirty_slots.append(slot)
            count += 1
        if mark_dirty is not None and dirty_slots:
            mark_dirty(dirty_slots)
        return count

    def clear(self) -> None:
        self._entity_bodies.clear()
        self._last_synced.clear()


__all__ = ["PhysicsBody", "PhysicsSync"]
