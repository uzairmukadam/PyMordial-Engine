"""Transform component: contiguous, data-oriented transform storage.

Coordinate convention (right-handed):
    +X right, +Y up, -Z forward.
Quaternions are [x, y, z, w].

Storage is column-major flat float32 matrices (16 floats per entity) suitable
for batch access and future GPU upload. Scalar per-entity access is also
provided.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from engine.ecs.entity import Entity


@dataclass(slots=True)
class TransformView:
    """Friendly per-entity transform access backed by contiguous storage."""

    position: np.ndarray  # (3,) float32
    rotation: np.ndarray  # (4,) float32 quaternion [x,y,z,w]
    scale: np.ndarray     # (3,) float32

    @property
    def matrix(self) -> np.ndarray:
        return trs_to_mat4(self.position, self.rotation, self.scale)


def quat_identity() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-8, 1.0, norm)
    return (q / norm).astype(np.float32)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float32,
    )


def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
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
        dtype=np.float32,
    )


def trs_to_mat4(
    translation: np.ndarray,
    rotation_quat: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Compose a 4x4 column-major float32 matrix from T, R, S."""
    t = np.asarray(translation, dtype=np.float32)
    r = quat_to_mat3(rotation_quat)
    s = np.asarray(scale, dtype=np.float32)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = r[0, 0] * s[0]
    m[1, 0] = r[1, 0] * s[0]
    m[2, 0] = r[2, 0] * s[0]
    m[0, 1] = r[0, 1] * s[1]
    m[1, 1] = r[1, 1] * s[1]
    m[2, 1] = r[2, 1] * s[1]
    m[0, 2] = r[0, 2] * s[2]
    m[1, 2] = r[1, 2] * s[2]
    m[2, 2] = r[2, 2] * s[2]
    m[0, 3] = t[0]
    m[1, 3] = t[1]
    m[2, 3] = t[2]
    m[3, 3] = 1.0
    return m


class TransformStorage:
    """Contiguous transform storage for all entities with transforms.

    Arrays are indexed by dense slot. Provides both friendly per-entity access
    and high-throughput batch views.
    """

    __slots__ = ("_index_to_slot", "_slots", "_positions", "_rotations", "_scales", "_matrices", "_dirty")

    def __init__(self) -> None:
        self._index_to_slot: dict[int, int] = {}
        self._slots: list[int] = []  # dense slot -> entity index
        self._positions = np.zeros((0, 3), dtype=np.float32)
        self._rotations = np.zeros((0, 4), dtype=np.float32)
        self._scales = np.ones((0, 3), dtype=np.float32)
        self._matrices = np.zeros((0, 16), dtype=np.float32)
        self._dirty = np.zeros(0, dtype=bool)

    def __len__(self) -> int:
        return len(self._slots)

    def _ensure(self, entity: Entity) -> int:
        index = entity.index
        if index in self._index_to_slot:
            return self._index_to_slot[index]
        slot = len(self._slots)
        self._index_to_slot[index] = slot
        self._slots.append(index)
        self._positions = np.vstack([self._positions, np.array([[0.0, 0.0, 0.0]], dtype=np.float32)])
        self._rotations = np.vstack([self._rotations, np.array(quat_identity(), dtype=np.float32).reshape(1, 4)])
        self._scales = np.vstack([self._scales, np.array([[1.0, 1.0, 1.0]], dtype=np.float32)])
        self._matrices = np.vstack([self._matrices, np.eye(4, dtype=np.float32).flatten().reshape(1, 16)])
        self._dirty = np.append(self._dirty, True)
        return slot

    def add(self, entity: Entity) -> None:
        """Ensure a transform exists for the entity (identity if absent)."""
        self._ensure(entity)

    def has(self, entity: Entity) -> bool:
        return entity.index in self._index_to_slot

    def get(self, entity: Entity) -> Optional[TransformView]:
        """Return a friendly view for a live entity with a transform."""
        slot = self._index_to_slot.get(entity.index)
        if slot is None:
            return None
        return TransformView(
            position=self._positions[slot].copy(),
            rotation=self._rotations[slot].copy(),
            scale=self._scales[slot].copy(),
        )

    def set_position(self, entity: Entity, position) -> None:
        slot = self._require(entity)
        self._positions[slot] = np.asarray(position, dtype=np.float32)
        self._dirty[slot] = True

    def set_rotation(self, entity: Entity, rotation) -> None:
        slot = self._require(entity)
        self._rotations[slot] = quat_normalize(np.asarray(rotation, dtype=np.float32))
        self._dirty[slot] = True

    def set_scale(self, entity: Entity, scale) -> None:
        slot = self._require(entity)
        self._scales[slot] = np.asarray(scale, dtype=np.float32)
        self._dirty[slot] = True

    def set_trs(self, entity: Entity, position, rotation, scale) -> None:
        slot = self._require(entity)
        self._positions[slot] = np.asarray(position, dtype=np.float32)
        self._rotations[slot] = quat_normalize(np.asarray(rotation, dtype=np.float32))
        self._scales[slot] = np.asarray(scale, dtype=np.float32)
        self._dirty[slot] = True

    def _require(self, entity: Entity) -> int:
        slot = self._index_to_slot.get(entity.index)
        if slot is None:
            slot = self._ensure(entity)
        return slot

    def remove(self, entity: Entity) -> bool:
        slot = self._index_to_slot.get(entity.index)
        if slot is None:
            return False
        last = len(self._slots) - 1
        if slot != last:
            last_index = self._slots[last]
            self._slots[slot] = last_index
            self._index_to_slot[last_index] = slot
            self._positions[slot] = self._positions[last]
            self._rotations[slot] = self._rotations[last]
            self._scales[slot] = self._scales[last]
            self._matrices[slot] = self._matrices[last]
            self._dirty[slot] = self._dirty[last]
        self._index_to_slot.pop(entity.index, None)
        self._slots.pop()
        self._positions = np.delete(self._positions, slot, axis=0)
        self._rotations = np.delete(self._rotations, slot, axis=0)
        self._scales = np.delete(self._scales, slot, axis=0)
        self._matrices = np.delete(self._matrices, slot, axis=0)
        self._dirty = np.delete(self._dirty, slot)
        return True

    def refresh_matrices(self) -> int:
        """Compose matrices for all dirty transforms. Returns count updated."""
        count = 0
        for slot in range(len(self._slots)):
            if self._dirty[slot]:
                self._matrices[slot] = trs_to_mat4(
                    self._positions[slot], self._rotations[slot], self._scales[slot]
                ).flatten()
                self._dirty[slot] = False
                count += 1
        return count

    # ------------------------------------------------------------------ batch views
    def positions_view(self) -> np.ndarray:
        """Return the contiguous (N, 3) float32 position array (slot order)."""
        return self._positions

    def rotations_view(self) -> np.ndarray:
        """Return the contiguous (N, 4) float32 quaternion array (slot order)."""
        return self._rotations

    def scales_view(self) -> np.ndarray:
        """Return the contiguous (N, 3) float32 scale array (slot order)."""
        return self._scales

    def matrices_view(self) -> np.ndarray:
        """Return the contiguous (N, 16) float32 column-major matrix array.

        Callers should call refresh_matrices() first if transforms may be dirty.
        """
        return self._matrices

    def active_entity_slots(self) -> list[int]:
        """Return entity indices in dense slot order."""
        return list(self._slots)

    def clear(self) -> None:
        self._index_to_slot.clear()
        self._slots.clear()
        self._positions = np.zeros((0, 3), dtype=np.float32)
        self._rotations = np.zeros((0, 4), dtype=np.float32)
        self._scales = np.ones((0, 3), dtype=np.float32)
        self._matrices = np.zeros((0, 16), dtype=np.float32)
        self._dirty = np.zeros(0, dtype=bool)


__all__ = [
    "TransformView",
    "quat_identity",
    "quat_normalize",
    "quat_multiply",
    "quat_to_mat3",
    "trs_to_mat4",
    "TransformStorage",
]
