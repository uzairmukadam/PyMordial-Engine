"""Import skeleton and animation clips from glTF/GLB files (e.g. Mesh2Motion).

This importer focuses on the animation data needed for FK playback: skeleton
hierarchy, rest transforms, inverse bind matrices and clip channels. Meshes can
be imported separately with ``engine.resources.gltf``.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from engine.resources.gltf import _buffer_bytes, _load_glb, _read_accessor

from .clip import AnimationClip, BoneChannel
from .skeleton import Bone, Skeleton, quat_normalize, quat_slerp


@dataclass(slots=True)
class GltfAnimationData:
    """Skeleton and clips decoded from a glTF/GLB file."""

    skeleton: Skeleton
    clips: dict[str, AnimationClip] = field(default_factory=dict)


def _load_gltf_json(data: bytes):
    if data[:4] == b"glTF":
        return _load_glb(data)
    return json.loads(data.decode("utf-8")), None


def _sample_track(times: np.ndarray, values: np.ndarray, interpolation: str, t: float) -> np.ndarray:
    n = len(times)
    if n == 0:
        return np.zeros(values.shape[1] if values.ndim > 1 else 1, dtype=np.float32)
    if n == 1 or t <= float(times[0]):
        return values[0]
    if t >= float(times[-1]):
        return values[-1]
    i1 = int(np.searchsorted(times, t, side="right"))
    i0 = max(0, i1 - 1)
    t0 = float(times[i0])
    t1 = float(times[i1])
    alpha = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
    if interpolation == "STEP":
        return values[i0]
    if values.shape[1] == 4 and interpolation != "STEP":
        return np.asarray(quat_slerp(values[i0], values[i1], alpha), dtype=np.float32)
    return values[i0] * (1.0 - alpha) + values[i1] * alpha


def parse_gltf_animation(gltf: dict[str, Any], bin_chunk: bytes | None) -> GltfAnimationData:
    nodes = gltf.get("nodes") or []
    parent_node: dict[int, int] = {}
    for index, node in enumerate(nodes):
        for child in node.get("children") or ():
            parent_node[int(child)] = index

    skins = gltf.get("skins") or []
    if skins:
        joint_nodes = [int(j) for j in (skins[0].get("joints") or ())]
    else:
        joint_nodes = [
            i for i, node in enumerate(nodes)
            if node.get("mesh") is None
        ]

    # Depth ordering so parents precede children.
    def depth(node_index: int) -> int:
        d = 0
        cur = node_index
        while cur in parent_node and d < 1000:
            cur = parent_node[cur]
            d += 1
        return d

    joint_nodes.sort(key=depth)
    node_to_bone = {node_index: index for index, node_index in enumerate(joint_nodes)}

    bones: list[Bone] = []
    for node_index in joint_nodes:
        node = nodes[node_index]
        parent = parent_node.get(node_index)
        bones.append(
            Bone(
                name=str(node.get("name", f"node_{node_index}")),
                parent=node_to_bone.get(parent, -1) if parent is not None else -1,
                rest_translation=tuple(float(v) for v in node.get("translation", (0.0, 0.0, 0.0))),
                rest_rotation=quat_normalize(node.get("rotation", (0.0, 0.0, 0.0, 1.0))),
                rest_scale=tuple(float(v) for v in node.get("scale", (1.0, 1.0, 1.0))),
            )
        )
    skeleton = Skeleton(name="gltf_skeleton", bones=bones)
    if skins:
        ibm_index = skins[0].get("inverseBindMatrices")
        if ibm_index is not None:
            raw = _read_accessor(gltf, int(ibm_index), bin_chunk)
            matrices = np.asarray(raw, dtype=np.float32).reshape(-1, 4, 4)
            # glTF matrix storage is column-major.
            skeleton.inverse_bind_matrices = [
                np.transpose(m).copy() for m in matrices
            ]

    clips: dict[str, AnimationClip] = {}
    for anim_index, animation in enumerate(gltf.get("animations") or ()):
        samplers = animation.get("samplers") or []
        channels = animation.get("channels") or []
        per_bone: dict[int, dict[str, tuple[np.ndarray, np.ndarray, str]]] = {}
        for channel in channels:
            target = channel.get("target") or {}
            node_index = target.get("node")
            path = str(target.get("path", ""))
            if node_index is None or int(node_index) not in node_to_bone:
                continue
            if path not in ("translation", "rotation", "scale"):
                continue
            bone_index = node_to_bone[int(node_index)]
            sampler = samplers[int(channel.get("sampler", 0))]
            times = np.asarray(
                _read_accessor(gltf, int(sampler["input"]), bin_chunk),
                dtype=np.float32,
            ).reshape(-1)
            values = np.asarray(
                _read_accessor(gltf, int(sampler["output"]), bin_chunk),
                dtype=np.float32,
            )
            components = 4 if path == "rotation" else 3
            values = values.reshape(-1, components)
            interpolation = str(sampler.get("interpolation", "LINEAR")).upper()
            per_bone.setdefault(bone_index, {})[path] = (times, values, interpolation)

        bone_channels: dict[int, BoneChannel] = {}
        duration = 0.0
        for bone_index, tracks in per_bone.items():
            all_times = sorted({float(t) for times, _, _ in tracks.values() for t in times})
            union = np.asarray(all_times, dtype=np.float32)
            if len(union):
                duration = max(duration, float(union[-1]))
            translations = rotations = scales = None
            if "translation" in tracks:
                times, values, interp = tracks["translation"]
                translations = np.stack(
                    [_sample_track(times, values, interp, float(t)) for t in union]
                ) if len(union) else None
            if "rotation" in tracks:
                times, values, interp = tracks["rotation"]
                rotations = np.stack(
                    [_sample_track(times, values, interp, float(t)) for t in union]
                ) if len(union) else None
            if "scale" in tracks:
                times, values, interp = tracks["scale"]
                scales = np.stack(
                    [_sample_track(times, values, interp, float(t)) for t in union]
                ) if len(union) else None
            bone_channels[bone_index] = BoneChannel(
                times=union,
                translations=translations,
                rotations=rotations,
                scales=scales,
            )
        clip_name = str(animation.get("name", f"animation_{anim_index}"))
        clips[clip_name] = AnimationClip(
            name=clip_name,
            duration=duration,
            channels=bone_channels,
        )

    return GltfAnimationData(skeleton=skeleton, clips=clips)


def load_gltf_animations(source: bytes | str | Path) -> GltfAnimationData:
    """Load skeleton + animation clips from GLB/glTF bytes or a file path."""
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    else:
        data = bytes(source)
    gltf, bin_chunk = _load_gltf_json(data)
    return parse_gltf_animation(gltf, bin_chunk)


__all__ = ["GltfAnimationData", "parse_gltf_animation", "load_gltf_animations"]
