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
    node_to_bone: dict[int, int] = field(default_factory=dict)
    raw_joint_nodes: list[int] = field(default_factory=list)


@dataclass(slots=True)
class GltfCharacter:
    """Imported skinned character: skeleton, clips and skinned CPU mesh."""

    skeleton: Skeleton
    clips: dict[str, AnimationClip] = field(default_factory=dict)
    mesh: object | None = None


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
        raw_joint_nodes = [int(j) for j in (skins[0].get("joints") or ())]
        joint_nodes = list(raw_joint_nodes)
    else:
        raw_joint_nodes = [
            i for i, node in enumerate(nodes)
            if node.get("mesh") is None
        ]
        joint_nodes = list(raw_joint_nodes)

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
            try:
                raw = _read_accessor(gltf, int(ibm_index), bin_chunk)
                matrices = np.asarray(raw, dtype=np.float32).reshape(-1, 4, 4)
                # glTF stores matrices column-major and in skin.joints order.
                # Our bones were depth-sorted, so remap by joint node -> bone.
                ordered = [np.eye(4, dtype=np.float32) for _ in skeleton.bones]
                for raw_index, node_index in enumerate(raw_joint_nodes):
                    if raw_index >= len(matrices):
                        break
                    bone_index = node_to_bone.get(node_index)
                    if bone_index is not None:
                        ordered[bone_index] = np.transpose(matrices[raw_index]).copy()
                skeleton.inverse_bind_matrices = ordered
            except Exception:
                # Animation-only GLBs may not embed skin data; keep rest matrices.
                skeleton.inverse_bind_matrices = []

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

    return GltfAnimationData(
        skeleton=skeleton,
        clips=clips,
        node_to_bone=node_to_bone,
        raw_joint_nodes=raw_joint_nodes,
    )


def load_gltf_animations(source: bytes | str | Path) -> GltfAnimationData:
    """Load skeleton + animation clips from GLB/glTF bytes or a file path."""
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    else:
        data = bytes(source)
    gltf, bin_chunk = _load_gltf_json(data)
    return parse_gltf_animation(gltf, bin_chunk)


def load_gltf_character(source: bytes | str | Path) -> GltfCharacter:
    """Load skeleton, clips and a skinned mesh from a GLB/glTF character."""
    from engine.resources.mesh_format import build_skinned_cpu_mesh

    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    else:
        data = bytes(source)
    gltf, bin_chunk = _load_gltf_json(data)
    animation = parse_gltf_animation(gltf, bin_chunk)
    raw_joints = animation.raw_joint_nodes
    node_to_bone = animation.node_to_bone

    positions: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    uvs: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    joints_all: list[np.ndarray] = []
    weights_all: list[np.ndarray] = []
    vertex_offset = 0
    for mesh in gltf.get("meshes") or ():
        for prim in mesh.get("primitives") or ():
            attributes = prim.get("attributes") or {}
            if "POSITION" not in attributes:
                continue
            pos = np.asarray(
                _read_accessor(gltf, attributes["POSITION"], bin_chunk), dtype=np.float32
            ).reshape(-1, 3)
            count = len(pos)
            if "NORMAL" in attributes:
                nor = np.asarray(
                    _read_accessor(gltf, attributes["NORMAL"], bin_chunk), dtype=np.float32
                ).reshape(-1, 3)
            else:
                nor = np.zeros((count, 3), dtype=np.float32)
            if "TEXCOORD_0" in attributes:
                uv = np.asarray(
                    _read_accessor(gltf, attributes["TEXCOORD_0"], bin_chunk), dtype=np.float32
                ).reshape(-1, 2)
            else:
                uv = np.zeros((count, 2), dtype=np.float32)
            if "JOINTS_0" in attributes:
                joint_raw = np.asarray(
                    _read_accessor(gltf, attributes["JOINTS_0"], bin_chunk), dtype=np.float32
                ).reshape(count, 4)
            else:
                joint_raw = np.zeros((count, 4), dtype=np.float32)
            if "WEIGHTS_0" in attributes:
                weight = np.asarray(
                    _read_accessor(gltf, attributes["WEIGHTS_0"], bin_chunk), dtype=np.float32
                ).reshape(count, 4)
            else:
                weight = np.zeros((count, 4), dtype=np.float32)
                weight[:, 0] = 1.0
            remapped = np.zeros_like(joint_raw)
            for slot in range(4):
                raw_idx = joint_raw[:, slot].astype(np.int64)
                node_indices = np.where(
                    (raw_idx >= 0) & (raw_idx < len(raw_joints)),
                    raw_idx,
                    0,
                )
                if raw_joints:
                    node_ids = np.asarray(raw_joints, dtype=np.int64)[node_indices]
                    for i in range(count):
                        remapped[i, slot] = float(node_to_bone.get(int(node_ids[i]), 0))
                else:
                    remapped[:, slot] = 0.0
            if "indices" in prim:
                idx = np.asarray(
                    _read_accessor(gltf, prim["indices"], bin_chunk), dtype=np.uint32
                ).reshape(-1)
            else:
                idx = np.arange(count, dtype=np.uint32)
            positions.append(pos)
            normals.append(nor[:count])
            uvs.append(uv[:count])
            indices.append(idx + vertex_offset)
            joints_all.append(remapped)
            weights_all.append(weight)
            vertex_offset += count

    mesh = None
    if positions:
        mesh = build_skinned_cpu_mesh(
            np.concatenate(positions, axis=0),
            np.concatenate(normals, axis=0),
            np.concatenate(uvs, axis=0),
            np.concatenate(indices, axis=0),
            np.concatenate(joints_all, axis=0),
            np.concatenate(weights_all, axis=0),
        )
    return GltfCharacter(skeleton=animation.skeleton, clips=animation.clips, mesh=mesh)


def retarget_clips_to_skeleton(
    source: GltfAnimationData, target_skeleton: Skeleton
) -> dict[str, AnimationClip]:
    """Remap clips from one skeleton onto another by bone name."""
    target_index = {bone.name: index for index, bone in enumerate(target_skeleton.bones)}
    mapping: dict[int, int] = {}
    for source_index, bone in enumerate(source.skeleton.bones):
        if bone.name in target_index:
            mapping[source_index] = target_index[bone.name]
    result: dict[str, AnimationClip] = {}
    for clip_name, clip in source.clips.items():
        channels = {
            mapping[bone_index]: channel
            for bone_index, channel in clip.channels.items()
            if bone_index in mapping
        }
        result[clip_name] = AnimationClip(
            name=clip.name,
            duration=clip.duration,
            loop=clip.loop,
            events=list(clip.events),
            channels=channels,
        )
    return result


def load_animation_library(
    skeleton: Skeleton, files: dict[str, str | Path]
) -> dict[str, AnimationClip]:
    """Load named clip files (e.g. Mesh2Motion separate animation GLBs)."""
    result: dict[str, AnimationClip] = {}
    for name, path in files.items():
        try:
            source = load_gltf_animations(path)
        except Exception:
            continue
        retargeted = retarget_clips_to_skeleton(source, skeleton)
        if not retargeted:
            continue
        # Prefer the single clip; keep the requested canonical name.
        clip = next(iter(retargeted.values()))
        clip.name = str(name)
        result[str(name)] = clip
    return result


def load_animation_packs(
    skeleton: Skeleton, paths
) -> dict[str, AnimationClip]:
    """Load all clips from one or more multi-clip GLB packs (e.g. Quaternius UAL)."""
    result: dict[str, AnimationClip] = {}
    for path in paths:
        try:
            source = load_gltf_animations(path)
        except Exception:
            continue
        retargeted = retarget_clips_to_skeleton(source, skeleton)
        for name, clip in retargeted.items():
            result.setdefault(str(name), clip)
    return result


__all__ = [
    "GltfAnimationData",
    "GltfCharacter",
    "parse_gltf_animation",
    "load_gltf_animations",
    "load_gltf_character",
    "retarget_clips_to_skeleton",
    "load_animation_library",
    "load_animation_packs",
]
