"""Procedural skinned test humanoid for manual FK/skinning verification."""

from __future__ import annotations

import math

import numpy as np

from engine.animation import (
    AnimationClip,
    Bone,
    BoneChannel,
    Pose,
    Skeleton,
    compute_global_transforms,
)
from engine.resources.mesh_format import build_skinned_cpu_mesh


# (u_axis, v_axis) chosen so u x v == outward normal.
_FACE_AXES = (
    ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),    # +X
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),   # -X
    ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),    # +Y
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),   # -Y
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),    # +Z
    ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),   # -Z
)


class _MeshBuilder:
    def __init__(self) -> None:
        self.positions: list[np.ndarray] = []
        self.normals: list[np.ndarray] = []
        self.uvs: list[np.ndarray] = []
        self.indices: list[int] = []
        self.joints: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []

    def add_box(self, center, half, bone_index: int) -> None:
        c = np.asarray(center, dtype=np.float32)
        h = np.asarray(half, dtype=np.float32)
        base = len(self.positions)
        for u_axis, v_axis, normal in _FACE_AXES:
            u = np.asarray(u_axis, dtype=np.float32)
            v = np.asarray(v_axis, dtype=np.float32)
            n = np.asarray(normal, dtype=np.float32)
            u_scale = float(np.dot(np.abs(u), h))
            v_scale = float(np.dot(np.abs(v), h))
            n_scale = float(np.dot(np.abs(n), h))
            face_center = c + n * n_scale
            corners = (
                face_center - u * u_scale - v * v_scale,
                face_center + u * u_scale - v * v_scale,
                face_center + u * u_scale + v * v_scale,
                face_center - u * u_scale + v * v_scale,
            )
            for corner in corners:
                self.positions.append(corner)
                self.normals.append(n)
                self.uvs.append(np.array([0.0, 0.0], dtype=np.float32))
                j = np.zeros(4, dtype=np.float32)
                w = np.zeros(4, dtype=np.float32)
                j[0] = float(bone_index)
                w[0] = 1.0
                self.joints.append(j)
                self.weights.append(w)
            self.indices.extend(
                [base, base + 1, base + 2, base, base + 2, base + 3]
            )
            base += 4

    def build(self):
        return build_skinned_cpu_mesh(
            np.stack(self.positions),
            np.stack(self.normals),
            np.stack(self.uvs),
            np.asarray(self.indices, dtype=np.uint32),
            np.stack(self.joints),
            np.stack(self.weights),
        )


def _rot_x(angle: float) -> np.ndarray:
    half = angle * 0.5
    return np.array([math.sin(half), 0.0, 0.0, math.cos(half)], dtype=np.float32)


def build_procedural_character():
    """Return (skeleton, clips, skinned_cpu_mesh) for a blocky test humanoid."""
    builder = _MeshBuilder()
    builder.add_box((0.0, 1.05, 0.0), (0.30, 0.22, 0.20), 1)      # hips
    builder.add_box((0.0, 1.45, 0.0), (0.36, 0.28, 0.22), 2)      # torso
    builder.add_box((0.0, 1.86, 0.0), (0.22, 0.22, 0.22), 3)      # head
    builder.add_box((-0.55, 1.42, 0.0), (0.10, 0.34, 0.10), 4)    # left arm
    builder.add_box((0.55, 1.42, 0.0), (0.10, 0.34, 0.10), 5)     # right arm
    builder.add_box((-0.17, 0.45, 0.0), (0.13, 0.45, 0.13), 6)    # left leg
    builder.add_box((0.17, 0.45, 0.0), (0.13, 0.45, 0.13), 7)     # right leg
    mesh = builder.build()

    skeleton = Skeleton(
        "procedural_humanoid",
        [
            Bone("root", -1),
            Bone("hips", 0, rest_translation=(0.0, 0.9, 0.0)),
            Bone("torso", 1, rest_translation=(0.0, 0.45, 0.0)),
            Bone("head", 2, rest_translation=(0.0, 0.42, 0.0)),
            Bone("left_arm", 2, rest_translation=(-0.55, 0.34, 0.0)),
            Bone("right_arm", 2, rest_translation=(0.55, 0.34, 0.0)),
            Bone("left_leg", 1, rest_translation=(-0.17, -0.05, 0.0)),
            Bone("right_leg", 1, rest_translation=(0.17, -0.05, 0.0)),
        ],
    )
    # Bind pose: inverse of the rest global transform so rest palette is identity.
    rest_local = [
        (
            np.asarray(bone.rest_translation, dtype=np.float32),
            np.asarray(bone.rest_rotation, dtype=np.float32),
            np.asarray(bone.rest_scale, dtype=np.float32),
        )
        for bone in skeleton.bones
    ]
    rest_global = compute_global_transforms(skeleton, rest_local)
    skeleton.inverse_bind_matrices = [
        np.linalg.inv(np.asarray(m, dtype=np.float32)).astype(np.float32)
        for m in rest_global
    ]

    rest_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    # Idle: gentle arm sway.
    idle_times = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    idle_channels = {
        4: BoneChannel(
            times=idle_times,
            rotations=np.array(
                [rest_rot, _rot_x(0.12), rest_rot, _rot_x(-0.12), rest_rot],
                dtype=np.float32,
            ),
        ),
        5: BoneChannel(
            times=idle_times,
            rotations=np.array(
                [rest_rot, _rot_x(-0.12), rest_rot, _rot_x(0.12), rest_rot],
                dtype=np.float32,
            ),
        ),
    }
    idle = AnimationClip("idle", duration=4.0, channels=idle_channels)

    # Walk: opposite arm/leg swings plus torso bob.
    walk_times = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    swing = 0.5
    walk_channels = {
        4: BoneChannel(
            times=walk_times,
            rotations=np.array(
                [rest_rot, _rot_x(swing), rest_rot, _rot_x(-swing), rest_rot],
                dtype=np.float32,
            ),
        ),
        5: BoneChannel(
            times=walk_times,
            rotations=np.array(
                [rest_rot, _rot_x(-swing), rest_rot, _rot_x(swing), rest_rot],
                dtype=np.float32,
            ),
        ),
        6: BoneChannel(
            times=walk_times,
            rotations=np.array(
                [rest_rot, _rot_x(-swing * 0.8), rest_rot, _rot_x(swing * 0.8), rest_rot],
                dtype=np.float32,
            ),
        ),
        7: BoneChannel(
            times=walk_times,
            rotations=np.array(
                [rest_rot, _rot_x(swing * 0.8), rest_rot, _rot_x(-swing * 0.8), rest_rot],
                dtype=np.float32,
            ),
        ),
        1: BoneChannel(
            times=walk_times,
            translations=np.array(
                [
                    [0.0, 0.9, 0.0],
                    [0.0, 0.95, 0.0],
                    [0.0, 0.9, 0.0],
                    [0.0, 0.95, 0.0],
                    [0.0, 0.9, 0.0],
                ],
                dtype=np.float32,
            ),
        ),
    }
    walk = AnimationClip("walk", duration=1.0, channels=walk_channels)
    return skeleton, {"idle": idle, "walk": walk}, mesh


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float32,
    )


def build_basic_clips(skeleton: Skeleton) -> dict[str, AnimationClip]:
    """Generate simple idle/walk FK clips for any humanoid skeleton by bone name."""
    names = {bone.name for bone in skeleton.bones}
    required = "thigh_l" in names and "thigh_r" in names
    if not required:
        return {}
    bone_indices = {bone.name: i for i, bone in enumerate(skeleton.bones)}

    def rest_rotation(name: str) -> np.ndarray:
        return np.asarray(skeleton.bones[bone_indices[name]].rest_rotation, dtype=np.float32)

    def local_swing(name: str, angle: float, axis: str = "x") -> np.ndarray:
        half = angle * 0.5
        if axis == "x":
            delta = np.array([math.sin(half), 0.0, 0.0, math.cos(half)], dtype=np.float32)
        elif axis == "y":
            delta = np.array([0.0, math.sin(half), 0.0, math.cos(half)], dtype=np.float32)
        else:
            delta = np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float32)
        return _quat_mul(rest_rotation(name), delta)

    rest_q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    # Idle: subtle arm and spine sway.
    idle_times = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    idle_channels = {}
    for arm, sign in (("upperarm_l", 1.0), ("upperarm_r", -1.0)):
        if arm in bone_indices:
            idle_channels[bone_indices[arm]] = BoneChannel(
                times=idle_times,
                rotations=np.array(
                    [
                        rest_rotation(arm),
                        local_swing(arm, 0.10 * sign),
                        rest_rotation(arm),
                        local_swing(arm, -0.10 * sign),
                        rest_rotation(arm),
                    ],
                    dtype=np.float32,
                ),
            )
    if "spine_02" in bone_indices:
        idle_channels[bone_indices["spine_02"]] = BoneChannel(
            times=idle_times,
            rotations=np.array(
                [
                    rest_rotation("spine_02"),
                    local_swing("spine_02", 0.03, "y"),
                    rest_rotation("spine_02"),
                    local_swing("spine_02", -0.03, "y"),
                    rest_rotation("spine_02"),
                ],
                dtype=np.float32,
            ),
        )
    idle = AnimationClip("idle", duration=4.0, channels=idle_channels)

    # Walk: opposite arm/leg swings and a small pelvis bob.
    walk_times = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    swing = 0.45
    walk_channels = {}
    for name, sign in (
        ("thigh_l", 1.0),
        ("thigh_r", -1.0),
        ("upperarm_l", -1.0),
        ("upperarm_r", 1.0),
        ("calf_l", -0.35),
        ("calf_r", -0.35),
    ):
        if name not in bone_indices:
            continue
        amp = swing * (0.7 if name.startswith("calf") else 1.0) * sign
        if name.startswith("calf"):
            # Knees bend only one direction.
            rotations = [
                rest_rotation(name),
                local_swing(name, abs(amp if sign < 0 else 0.0)),
                rest_rotation(name),
                local_swing(name, abs(amp)),
                rest_rotation(name),
            ]
        else:
            rotations = [
                rest_rotation(name),
                local_swing(name, amp),
                rest_rotation(name),
                local_swing(name, -amp),
                rest_rotation(name),
            ]
        walk_channels[bone_indices[name]] = BoneChannel(
            times=walk_times,
            rotations=np.array(rotations, dtype=np.float32),
        )
    if "pelvis" in bone_indices:
        pelvis = skeleton.bones[bone_indices["pelvis"]]
        rest_t = np.asarray(pelvis.rest_translation, dtype=np.float32)
        bob = rest_t.copy()
        bob[1] += 0.03
        walk_channels[bone_indices["pelvis"]] = BoneChannel(
            times=walk_times,
            translations=np.array(
                [bob, rest_t, bob, rest_t, bob], dtype=np.float32
            ),
        )
    walk = AnimationClip("walk", duration=1.0, channels=walk_channels)
    return {"idle": idle, "walk": walk}


__all__ = ["build_procedural_character", "build_basic_clips"]
