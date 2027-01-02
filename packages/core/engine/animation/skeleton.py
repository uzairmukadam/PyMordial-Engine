"""Skeleton definition and local/global transforms for FK animation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

Quat = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]


def quat_normalize(q) -> Quat:
    arr = np.asarray(q, dtype=np.float64)
    length = float(np.linalg.norm(arr))
    if length < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    arr = arr / length
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def quat_slerp(a, b, t: float) -> Quat:
    qa = np.asarray(quat_normalize(a), dtype=np.float64)
    qb = np.asarray(quat_normalize(b), dtype=np.float64)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.9995:
        result = qa + (qb - qa) * float(t)
        return quat_normalize(result)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    w1 = np.sin((1.0 - t) * theta) / sin_theta
    w2 = np.sin(t * theta) / sin_theta
    return quat_normalize(qa * w1 + qb * w2)


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def matrix_to_quat(m) -> Quat:
    m = np.asarray(m, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return quat_normalize((x, y, z, w))


@dataclass(slots=True)
class Bone:
    """One bone in a skeleton hierarchy."""

    name: str
    parent: int = -1
    rest_translation: Vec3 = (0.0, 0.0, 0.0)
    rest_rotation: Quat = (0.0, 0.0, 0.0, 1.0)
    rest_scale: Vec3 = (1.0, 1.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "parent": self.parent,
            "translation": list(self.rest_translation),
            "rotation": list(self.rest_rotation),
            "scale": list(self.rest_scale),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Bone":
        return cls(
            name=str(data.get("name", "bone")),
            parent=int(data.get("parent", -1)),
            rest_translation=tuple(float(v) for v in data.get("translation", (0.0, 0.0, 0.0))),
            rest_rotation=tuple(float(v) for v in data.get("rotation", (0.0, 0.0, 0.0, 1.0))),
            rest_scale=tuple(float(v) for v in data.get("scale", (1.0, 1.0, 1.0))),
        )


@dataclass(slots=True)
class Skeleton:
    """Bone hierarchy with rest pose. Parent indices must precede children."""

    name: str = "skeleton"
    bones: list[Bone] = field(default_factory=list)
    inverse_bind_matrices: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.bones and any(
            bone.parent >= index for index, bone in enumerate(self.bones) if bone.parent >= 0
        ):
            self._sort_bones()

    def _sort_bones(self) -> None:
        old = list(self.bones)
        old_ibm = list(self.inverse_bind_matrices)
        ordered: list[Bone] = []
        ordered_ibm: list[np.ndarray] = []
        done: set[int] = set()
        remaining = list(range(len(old)))
        while remaining:
            progressed = False
            for index in list(remaining):
                parent = old[index].parent
                if parent < 0 or parent in done:
                    ordered.append(old[index])
                    if index < len(old_ibm):
                        ordered_ibm.append(old_ibm[index])
                    done.add(index)
                    remaining.remove(index)
                    progressed = True
                    break
            if not progressed:
                ordered.extend(old[index] for index in remaining)
                break
        remap = {}
        for new_index, bone in enumerate(ordered):
            # Find old index by identity
            for old_index, old_bone in enumerate(old):
                if old_bone is bone:
                    remap[old_index] = new_index
                    break
        for bone in ordered:
            if bone.parent >= 0:
                bone.parent = remap.get(bone.parent, -1)
        self.bones = ordered
        self.inverse_bind_matrices = ordered_ibm

    # ------------------------------------------------------------------ helpers
    def bone_index(self, name: str) -> int:
        for index, bone in enumerate(self.bones):
            if bone.name == name:
                return index
        raise KeyError(f"Unknown bone '{name}' in skeleton '{self.name}'")

    def has_bone(self, name: str) -> bool:
        return any(bone.name == name for bone in self.bones)

    def rest_local_pose(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return [
            (
                np.asarray(bone.rest_translation, dtype=np.float32),
                np.asarray(bone.rest_rotation, dtype=np.float32),
                np.asarray(bone.rest_scale, dtype=np.float32),
            )
            for bone in self.bones
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bones": [bone.to_dict() for bone in self.bones],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Skeleton":
        return cls(
            name=str(data.get("name", "skeleton")),
            bones=[
                Bone.from_dict(entry) for entry in (data.get("bones") or ())
            ],
        )


__all__ = [
    "Bone",
    "Skeleton",
    "Quat",
    "Vec3",
    "quat_normalize",
    "quat_slerp",
    "quat_to_matrix",
    "matrix_to_quat",
]
