"""Modular map kits: reusable prefabs and node expansion.

A MapKit is a named library of prefab templates. Chunk nodes can place a
prefab instance using ``{"prefab": "name", ...}`` instead of defining geometry
again. Prefabs support inheritance (``extends``), per-instance overrides
(``overrides``), nested prefab references and grid/repeat placement. Expansion
happens on the worker thread inside MapDefinition.load_chunk_scene before ECS
activation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import itertools
import json
from pathlib import Path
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
    return (
        2.0 * float(np.dot(u, vv)) * u
        + (w * w - float(np.dot(u, u))) * vv
        + 2.0 * w * np.cross(u, vv)
    )


def _as_scene_node(value) -> SceneNode:
    if isinstance(value, SceneNode):
        return value
    return SceneNode.from_dict(dict(value))


def _raw_node(value: Any) -> dict[str, Any]:
    """Normalize a raw node value (SceneNode, dict) to a plain dict."""
    if isinstance(value, SceneNode):
        return value.to_dict()
    if isinstance(value, Prefab):
        return value.to_dict()
    return copy.deepcopy(dict(value))


def _apply_node_overrides(
    nodes: list[dict[str, Any]], overrides: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Apply ``{node_name: {field: value}}`` overrides to a node tree."""
    result: list[dict[str, Any]] = []
    for node in nodes:
        node = copy.deepcopy(node)
        override = overrides.get(str(node.get("name", "")))
        if override:
            for field_name in ("position", "rotation", "scale"):
                if field_name in override:
                    node[field_name] = copy.deepcopy(override[field_name])
            if "components" in override:
                components = dict(node.get("components") or {})
                for comp_name, comp_value in dict(override["components"]).items():
                    if isinstance(comp_value, Mapping) and isinstance(
                        components.get(comp_name), Mapping
                    ):
                        merged = dict(components[comp_name])
                        merged.update(comp_value)
                        components[comp_name] = merged
                    else:
                        components[comp_name] = copy.deepcopy(comp_value)
                node["components"] = components
        if node.get("children"):
            node["children"] = _apply_node_overrides(
                list(node["children"]), overrides
            )
        result.append(node)
    return result


@dataclass(slots=True)
class MapKit:
    """Named reusable prefab library for map chunks."""

    name: str = "kit"
    prefabs: dict[str, Prefab] = field(default_factory=dict)
    templates: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        converted: dict[str, Prefab] = {}
        templates: dict[str, list[dict[str, Any]]] = {}
        for key, value in self.prefabs.items():
            key = str(key)
            if isinstance(value, Prefab):
                converted[key] = value
            else:
                converted[key] = Prefab.from_dict(dict(value))
        for key, value in (self.templates or {}).items():
            templates[str(key)] = [_raw_node(node) for node in value]
        # Derive missing raw templates from Prefab objects.
        for key, prefab in converted.items():
            if key not in templates:
                templates[key] = [node.to_dict() for node in prefab.nodes]
        self.prefabs = converted
        self.templates = templates

    def add_prefab(
        self,
        name: str,
        nodes: Iterable[SceneNode | Mapping[str, Any]] | Mapping[str, Any],
    ) -> Prefab:
        if isinstance(nodes, Mapping) and any(
            key in nodes for key in ("extends", "nodes", "overrides")
        ):
            entry = dict(nodes)
            base_nodes: list[dict[str, Any]] = []
            extends = entry.get("extends")
            if extends:
                base_nodes = self.template(str(extends))
                if entry.get("overrides"):
                    base_nodes = _apply_node_overrides(
                        base_nodes, entry["overrides"]
                    )
            raw_nodes = base_nodes + [
                _raw_node(node) for node in (entry.get("nodes") or ())
            ]
        else:
            raw_nodes = [_raw_node(node) for node in nodes]
        prefab = Prefab(
            name=str(name),
            nodes=[SceneNode.from_dict(dict(node)) for node in raw_nodes],
        )
        self.prefabs[str(name)] = prefab
        self.templates[str(name)] = raw_nodes
        return prefab

    def prefab(self, name: str) -> Prefab:
        key = str(name)
        if key not in self.prefabs:
            # Inherited/nested prefab templates may exist only as raw template.
            if key in self.templates:
                return Prefab(
                    name=key,
                    nodes=[
                        SceneNode.from_dict(dict(node))
                        for node in self.templates[key]
                    ],
                )
            raise KeyError(f"Unknown prefab '{key}' in kit '{self.name}'")
        return self.prefabs[key]

    def template(self, name: str) -> list[dict[str, Any]]:
        key = str(name)
        if key not in self.templates:
            raise KeyError(f"Unknown prefab '{key}' in kit '{self.name}'")
        return [copy.deepcopy(node) for node in self.templates[key]]

    def has_prefab(self, name: str) -> bool:
        return str(name) in self.templates

    def prefab_names(self) -> tuple[str, ...]:
        return tuple(self.templates.keys())

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "prefabs": {
                key: {
                    "nodes": copy.deepcopy(self.templates.get(key, [])),
                }
                for key in self.templates
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MapKit":
        raw_prefabs = dict(data.get("prefabs") or {})
        resolved: dict[str, list[dict[str, Any]]] = {}
        raw_entries: dict[str, dict[str, Any]] = {}
        for key, value in raw_prefabs.items():
            key = str(key)
            if isinstance(value, Prefab):
                raw_entries[key] = {"nodes": [node.to_dict() for node in value.nodes]}
            elif isinstance(value, (list, tuple)):
                raw_entries[key] = {"nodes": list(value)}
            else:
                entry = dict(value)
                raw_entries[key] = entry

        def resolve(name: str, stack: tuple[str, ...] = ()) -> list[dict[str, Any]]:
            if name in resolved:
                return resolved[name]
            if name in stack:
                raise ValueError(
                    f"Prefab '{name}' has a cyclic inheritance chain: {' -> '.join(stack)}"
                )
            entry = raw_entries.get(name)
            if entry is None:
                raise KeyError(f"Unknown prefab '{name}' in kit '{data.get('name', 'kit')}'")
            base_nodes: list[dict[str, Any]] = []
            extends = entry.get("extends")
            if extends:
                base_nodes = resolve(str(extends), stack + (name,))
                base_nodes = copy.deepcopy(base_nodes)
                if entry.get("overrides"):
                    base_nodes = _apply_node_overrides(
                        base_nodes, entry["overrides"]
                    )
            extra_nodes = [_raw_node(node) for node in (entry.get("nodes") or ())]
            resolved[name] = base_nodes + extra_nodes
            return resolved[name]

        for key in raw_entries:
            resolve(key)
        prefabs = {
            key: Prefab(
                name=key,
                nodes=[SceneNode.from_dict(dict(node)) for node in nodes],
            )
            for key, nodes in resolved.items()
        }
        return cls(
            name=str(data.get("name", "kit")),
            prefabs=prefabs,
            templates=resolved,
        )


def load_prefab_library(path: str | Path) -> MapKit:
    """Load a MapKit prefab library JSON file."""
    file_path = Path(path)
    data = json.loads(file_path.read_bytes().decode("utf-8"))
    return MapKit.from_dict(data)


# --------------------------------------------------------------------------- #
# Chunk node expansion
# --------------------------------------------------------------------------- #


def _plain_nodes(
    raw_nodes: Iterable[Mapping[str, Any]],
    kit: Optional[MapKit],
    stack: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Expand all prefab references into plain node dicts (local space)."""
    expanded: list[dict[str, Any]] = []
    for raw in raw_nodes:
        raw = dict(raw)
        if "prefab" in raw:
            expanded.extend(_plain_prefab_instances(raw, kit, stack))
            continue
        children = _plain_nodes(raw.get("children") or (), kit, stack)
        node = {
            "name": str(raw.get("name", "node")),
            "position": tuple(float(v) for v in raw.get("position", (0.0, 0.0, 0.0))),
            "rotation": tuple(
                float(v) for v in raw.get("rotation", (0.0, 0.0, 0.0, 1.0))
            ),
            "scale": tuple(float(v) for v in raw.get("scale", (1.0, 1.0, 1.0))),
            "components": copy.deepcopy(dict(raw.get("components") or {})),
            "children": children,
        }
        expanded.append(node)
    return expanded


def _placement_instances(
    raw: Mapping[str, Any],
    base_pos: np.ndarray,
    base_rot: tuple[float, float, float, float],
    base_scale: tuple[float, float, float],
    name_prefix: str,
) -> list[tuple[np.ndarray, tuple[float, float, float, float], tuple[float, float, float], str]]:
    repeat = raw.get("repeat")
    if repeat:
        count = int(repeat.get("count", 1))
        step = np.asarray(repeat.get("step", (0.0, 0.0, 0.0)), dtype=np.float64)
        return [
            (base_pos + step * index, base_rot, base_scale, f"{name_prefix}_{index}")
            for index in range(max(0, count))
        ]
    grid = raw.get("grid")
    if grid:
        counts = [max(0, int(v)) for v in grid.get("count", (1, 1, 1))]
        step = np.asarray(grid.get("step", (0.0, 0.0, 0.0)), dtype=np.float64)
        instances = []
        index = 0
        for ix in range(counts[0]):
            for iy in range(counts[1]):
                for iz in range(counts[2]):
                    offset = np.array([ix, iy, iz], dtype=np.float64) * step
                    instances.append(
                        (
                            base_pos + offset,
                            base_rot,
                            base_scale,
                            f"{name_prefix}_{index}",
                        )
                    )
                    index += 1
        return instances
    return [(base_pos, base_rot, base_scale, name_prefix)]


def _transform_plain(
    node: Mapping[str, Any],
    parent_pos,
    parent_rot,
    parent_scale,
) -> dict[str, Any]:
    local_pos = np.asarray(node.get("position", (0.0, 0.0, 0.0)), dtype=np.float64) * np.asarray(
        parent_scale, dtype=np.float64
    )
    pos = np.asarray(parent_pos, dtype=np.float64) + _rotate(parent_rot, local_pos)
    rotation = _quat_mul(tuple(parent_rot), tuple(node.get("rotation", (0.0, 0.0, 0.0, 1.0))))
    scale = tuple(
        float(parent_scale[i]) * float(node.get("scale", (1.0, 1.0, 1.0))[i])
        for i in range(3)
    )
    return {
        "name": str(node.get("name", "node")),
        "position": (float(pos[0]), float(pos[1]), float(pos[2])),
        "rotation": rotation,
        "scale": scale,
        "components": copy.deepcopy(dict(node.get("components") or {})),
        "children": [
            _transform_plain(child, pos, rotation, scale)
            for child in node.get("children") or ()
        ],
    }


def _plain_prefab_instances(
    raw: Mapping[str, Any],
    kit: Optional[MapKit],
    stack: tuple[str, ...],
) -> list[dict[str, Any]]:
    if kit is None:
        raise KeyError(
            f"Chunk references prefab '{raw.get('prefab')}' but no kit is attached"
        )
    prefab_name = str(raw["prefab"])
    if prefab_name in stack:
        raise ValueError(
            f"Cyclic prefab reference detected: {' -> '.join(stack + (prefab_name,))}"
        )
    template_nodes = kit.template(prefab_name)
    plain = _plain_nodes(template_nodes, kit, stack + (prefab_name,))
    overrides = raw.get("overrides")
    if overrides:
        plain = _apply_node_overrides(plain, overrides)
    base_pos = np.asarray(raw.get("position", (0.0, 0.0, 0.0)), dtype=np.float64)
    base_rot = tuple(float(v) for v in raw.get("rotation", (0.0, 0.0, 0.0, 1.0)))
    base_scale = tuple(float(v) for v in raw.get("scale", (1.0, 1.0, 1.0)))
    name_prefix = str(raw.get("name") or prefab_name)

    expanded: list[dict[str, Any]] = []
    for inst_pos, inst_rot, inst_scale, prefix in _placement_instances(
        raw, base_pos, base_rot, base_scale, name_prefix
    ):
        for node in plain:
            transformed = _transform_plain(node, inst_pos, inst_rot, inst_scale)
            transformed["name"] = f"{prefix}:{transformed['name']}"
            expanded.append(transformed)
    return expanded


def expand_scene_nodes(
    raw_nodes: Iterable[Mapping[str, Any]],
    kit: Optional[MapKit] = None,
) -> list[dict[str, Any]]:
    return _plain_nodes(raw_nodes, kit)


__all__ = ["MapKit", "expand_scene_nodes", "load_prefab_library"]
