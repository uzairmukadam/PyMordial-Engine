from __future__ import annotations

import copy
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True, slots=True)
class BoneTransform:
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True, slots=True)
class SkeletonBone:
    bone_id: str
    parent_id: str | None = None
    name: str = ""
    bind_transform: BoneTransform = BoneTransform()


class Skeleton:
    def __init__(self, bones: list[SkeletonBone] | tuple[SkeletonBone, ...]) -> None:
        self.bones = tuple(bones)
        self._index = {b.bone_id: i for i, b in enumerate(self.bones)}
        if len(self._index) != len(self.bones):
            raise ValueError("Skeleton bone IDs must be unique")
        for bone in self.bones:
            if bone.parent_id is not None:
                if bone.parent_id not in self._index:
                    raise ValueError(f"Unknown parent '{bone.parent_id}' for '{bone.bone_id}'")
                if self._index[bone.parent_id] >= self._index[bone.bone_id]:
                    raise ValueError("Skeleton bones must be listed before children")

    def index_of(self, bone_id: str) -> int:
        if bone_id not in self._index:
            raise KeyError(f"Unknown bone '{bone_id}'")
        return self._index[bone_id]

    def bone(self, bone_id: str) -> SkeletonBone:
        return self.bones[self.index_of(bone_id)]


class Pose:
    def __init__(self, skeleton: Skeleton, local: dict[str, BoneTransform] | None = None) -> None:
        self.skeleton = skeleton
        self.local = {b.bone_id: copy.copy(local[b.bone_id] if local and b.bone_id in local else b.bind_transform)
                      for b in skeleton.bones}
        self._global = {b.bone_id: b.bind_transform for b in skeleton.bones}

    def reset_to_bind(self) -> None:
        for bone in self.skeleton.bones:
            self.local[bone.bone_id] = copy.copy(bone.bind_transform)
        self.evaluate()

    def set_local(self, bone_id: str, transform: BoneTransform) -> None:
        if bone_id not in self.local:
            raise KeyError(f"Unknown bone '{bone_id}'")
        self.local[bone_id] = transform

    @staticmethod
    def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return np.array([
            aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz,
        ], dtype=np.float32)

    @staticmethod
    def _quat_normalize(q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float32)
        n = float(np.linalg.norm(q))
        return q / n if n > 1e-8 else np.array([0, 0, 0, 1], dtype=np.float32)

    @staticmethod
    def _matrix(t: BoneTransform) -> np.ndarray:
        x, y, z, w = t.rotation
        q = np.array([x, y, z, w], dtype=np.float32)
        q = Pose._quat_normalize(q)
        x, y, z, w = q
        xx, yy, zz = x*x, y*y, z*z
        xy, xz, yz = x*y, x*z, y*z
        wx, wy, wz = w*x, w*y, w*z
        r = np.array([
            [1-2*(yy+zz), 2*(xy-wz), 2*(xz+wy)],
            [2*(xy+wz), 1-2*(xx+zz), 2*(yz-wx)],
            [2*(xz-wy), 2*(yz+wx), 1-2*(xx+yy)],
        ], dtype=np.float32)
        s = np.asarray(t.scale, dtype=np.float32)
        r = r @ np.diag(s)
        m = np.eye(4, dtype=np.float32)
        m[:3, :3] = r
        m[:3, 3] = np.asarray(t.translation, dtype=np.float32)
        return m

    def evaluate(self) -> dict[str, BoneTransform]:
        # Global transforms are retained as BoneTransform values for a renderer-neutral API.
        local_matrices: dict[str, np.ndarray] = {}
        global_matrices: dict[str, np.ndarray] = {}
        for bone in self.skeleton.bones:
            local = self._matrix(self.local[bone.bone_id])
            if bone.parent_id is None:
                global_matrix = local
            else:
                global_matrix = global_matrices[bone.parent_id] @ local
            local_matrices[bone.bone_id] = local
            global_matrices[bone.bone_id] = global_matrix
            self._global[bone.bone_id] = BoneTransform(
                translation=tuple(float(v) for v in global_matrix[:3, 3]),
                rotation=(0.0, 0.0, 0.0, 1.0),
                scale=(1.0, 1.0, 1.0),
            )
        return dict(self._global)

    @property
    def global_pose(self) -> dict[str, BoneTransform]:
        return dict(self._global)
