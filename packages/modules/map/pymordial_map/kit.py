"""Modular map kits: reusable prefabs and node expansion.

A MapKit is a named library of Core Prefab templates. Chunk nodes can place a
prefab instance using ``{"prefab": "name", "position": ..., ...}`` (optionally
with ``repeat``) instead of defining geometry again. Expansion happens on the
worker thread inside MapDefinition.load_chunk_scene before ECS activation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
from typing import Any, Iterable, Mapping, Optional

import numpy as np

from engine import Prefab, SceneNode


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _rotate(q, v):
    x, y, z, w = q
    u = np.array([x, y, z], dtype=np.float64)
    vv = np.array(v, dtype=np.float64)
    return 2.0 * float(np.dot(u, vv)) * u + (w * w - float(np.dot(u, u))) * vv + 2.0 * w * np.cross(u, vv)


def _transform_node(node: SceneNode, parent_pos, parent_rot, parent_scale) -> dict[str, Any]:
    local_pos = np.asarray(node.position, dtype=np.float64) * np.asarray(parent_scale, dtype=np.float64)
    pos = np.asarray(parent_pos, dtype=np.float64) + _rotate(parent_rot, local_pos)
    rotation = _quat_mul(tuple(parent_rot), tuple(node.rotation))
    scale = tuple(
        float(parent_scale[i]) * float(node.scale[i]) for i in range(3)
    )
    return {
        "name": node.name,
        "position": (float(pos[0]), float(pos[1]), float(pos[2])),
        "rotation": rotation,
        "scale": scale,
        "components": copy.deepcopy(node.components),
        "children": [
            _transform_node(child, pos, rotation, scale) for child in node.children
        ],
    }


def _as_scene_node(value) -> SceneNode:
    if isinstance(value, SceneNode):
        return value
    return SceneNode.from_dict(dict(value))


@dataclass(slots=True)
class MapKit:
    """Named reusable prefab library for map chunks."""

    name: str = "kit"
    prefabs: dict[str, Prefab] = field(default_factory=dict)

    def __post_init__(self) -> None:
        converted: dict[str, Prefab] = {}
        for key, value in self.prefabs.items():
            if isinstance(value, Prefab):
                converted[str(key)] = value
            else:
                converted[str(key)] = Prefab.from_dict(dict(value))
        self.prefabs = converted

    def add_prefab(
        self,
        name: str,
        nodes: Iterable[SceneNode | Mapping[str, Any]],
    ) -> Prefab:
        prefab = Prefab(
            name=str(name),
            nodes=[_as_scene_node(node) for node in nodes],
        )
        self.prefabs[str(name)] = prefab
        return prefab

    def prefab(self, name: str) -> Prefab:
        key = str(name)
        if key not in self.prefabs:
            raise KeyError(f"Unknown prefab '{key}' in kit '{self.name}'")
        return self.prefabs[key]

    def has_prefab(self, name: str) -> bool:
        return str(name) in self.prefabs

    def prefab_names(self) -> tuple[str, ...]:
        return tuple(self.prefabs.keys())

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "prefabs": {key: prefab.to_dict() for key, prefab in self.prefabs.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MapKit":
        return cls(
            name=str(data.get("name", "kit")),
            prefabs={
                str(key): value for key, value in (data.get("prefabs") or {}).items()
            },
        )


# --------------------------------------------------------------------------- #
# Chunk node expansion
# --------------------------------------------------------------------------- #


def _expand_raw_nodes(
    raw_nodes: Iterable[Mapping[str, Any]],
    kit: Optional[MapKit],
) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    for raw in raw_nodes:
        raw = dict(raw)
        if "prefab" in raw:
            expanded.extend(_expand_prefab_instance(raw, kit))
            continue
        children = _expand_raw_nodes(raw.get("children") or (), kit)
        node = {
            "name": str(raw.get("name", "node")),
            "position": tuple(float(v) for v in raw.get("position", (0.0, 0.0, 0.0))),
            "rotation": tuple(float(v) for v in raw.get("rotation", (0.0, 0.0, 0.0, 1.0))),
            "scale": tuple(float(v) for v in raw.get("scale", (1.0, 1.0, 1.0))),
            "components": copy.deepcopy(dict(raw.get("components") or {})),
            "children": children,
        }
        expanded.append(node)
    return expanded


def _expand_prefab_instance(
    raw: Mapping[str, Any],
    kit: Optional[MapKit],
) -> list[dict[str, Any]]:
    if kit is None:
        raise KeyError(
            f"Chunk references prefab '{raw.get('prefab')}' but no kit is attached"
        )
    prefab_name = str(raw["prefab"])
    prefab = kit.prefab(prefab_name)
    base_pos = np.asarray(raw.get("position", (0.0, 0.0, 0.0)), dtype=np.float64)
    base_rot = tuple(float(v) for v in raw.get("rotation", (0.0, 0.0, 0.0, 1.0)))
    base_scale = tuple(float(v) for v in raw.get("scale", (1.0, 1.0, 1.0)))
    name_prefix = str(raw.get("name") or prefab_name)

    repeat = raw.get("repeat")
    if repeat:
        count = int(repeat.get("count", 1))
        step = np.asarray(repeat.get("step", (0.0, 0.0, 0.0)), dtype=np.float64)
        instances = [
            (base_pos + step * index, base_rot, base_scale, f"{name_prefix}_{index}")
            for index in range(max(0, count))
        ]
    else:
        instances = [(base_pos, base_rot, base_scale, name_prefix)]

    expanded: list[dict[str, Any]] = []
    for inst_pos, inst_rot, inst_scale, prefix in instances:
        for template_node in prefab.nodes:
            node = _transform_node(template_node, inst_pos, inst_rot, inst_scale)
            node["name"] = f"{prefix}:{node['name']}"
            expanded.append(node)
    return expanded


def expand_scene_nodes(
    raw_nodes: Iterable[Mapping[str, Any]],
    kit: Optional[MapKit] = None,
) -> list[dict[str, Any]]:
    return _expand_raw_nodes(raw_nodes, kit)


__all__ = ["MapKit", "expand_scene_nodes"]
