"""Scene / prefab model + JSON serialization for Core world generation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(slots=True)
class SpawnPoint:
    """A named transform point in a scene."""

    name: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "position": list(self.position),
            "rotation": list(self.rotation),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpawnPoint":
        return cls(
            name=str(data.get("name", "spawn")),
            position=tuple(float(v) for v in data.get("position", (0.0, 0.0, 0.0))),
            rotation=tuple(
                float(v) for v in data.get("rotation", (0.0, 0.0, 0.0, 1.0))
            ),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class SceneNode:
    """A node in a scene/prefab hierarchy."""

    name: str = "node"
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    components: dict[str, Any] = field(default_factory=dict)
    children: list["SceneNode"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "position": list(self.position),
            "rotation": list(self.rotation),
            "scale": list(self.scale),
            "components": dict(self.components),
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneNode":
        return cls(
            name=str(data.get("name", "node")),
            position=tuple(float(v) for v in data.get("position", (0.0, 0.0, 0.0))),
            rotation=tuple(
                float(v) for v in data.get("rotation", (0.0, 0.0, 0.0, 1.0))
            ),
            scale=tuple(float(v) for v in data.get("scale", (1.0, 1.0, 1.0))),
            components=dict(data.get("components", {})),
            children=[cls.from_dict(c) for c in data.get("children", [])],
        )


@dataclass(slots=True)
class Prefab:
    """A reusable scene/prefab definition."""

    name: str = "prefab"
    nodes: list[SceneNode] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "nodes": [n.to_dict() for n in self.nodes],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Prefab":
        return cls(
            name=str(data.get("name", "prefab")),
            nodes=[SceneNode.from_dict(n) for n in data.get("nodes", [])],
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class Scene:
    """A scene definition with nodes and named spawn points."""

    name: str = "scene"
    nodes: list[SceneNode] = field(default_factory=list)
    spawn_points: dict[str, SpawnPoint] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "nodes": [n.to_dict() for n in self.nodes],
            "spawn_points": {k: v.to_dict() for k, v in self.spawn_points.items()},
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scene":
        spawn = {
            str(k): SpawnPoint.from_dict(v)
            for k, v in (data.get("spawn_points") or {}).items()
        }
        return cls(
            name=str(data.get("name", "scene")),
            nodes=[SceneNode.from_dict(n) for n in data.get("nodes", [])],
            spawn_points=spawn,
            metadata=dict(data.get("metadata", {})),
        )

    def find_spawn(self, name: str) -> Optional[SpawnPoint]:
        return self.spawn_points.get(name)


def serialize_scene(scene: Scene) -> bytes:
    return json.dumps(scene.to_dict(), separators=(",", ":")).encode("utf-8")


def deserialize_scene(data: bytes | str) -> Scene:
    if isinstance(data, (bytes, bytearray)):
        text = bytes(data).decode("utf-8")
    else:
        text = str(data)
    return Scene.from_dict(json.loads(text))


def serialize_prefab(prefab: Prefab) -> bytes:
    return json.dumps(prefab.to_dict(), separators=(",", ":")).encode("utf-8")


def deserialize_prefab(data: bytes | str) -> Prefab:
    if isinstance(data, (bytes, bytearray)):
        text = bytes(data).decode("utf-8")
    else:
        text = str(data)
    return Prefab.from_dict(json.loads(text))


def instantiate_scene(scene: Scene, ecs, *, root_parent=None):
    """Create ECS entities/transforms for a scene, preserving hierarchy.

    Returns the list of created root entities.
    """

    def _create(node: SceneNode, parent):
        entity = ecs.create_entity()
        ecs.add_transform(entity)
        ecs.set_trs(entity, node.position, node.rotation, node.scale)
        if parent is not None:
            ecs.set_parent(entity, parent)
        for child in node.children:
            _create(child, entity)
        return entity

    roots = []
    for node in scene.nodes:
        entity = _create(node, root_parent)
        roots.append(entity)
    return roots


__all__ = [
    "SpawnPoint",
    "SceneNode",
    "Prefab",
    "Scene",
    "serialize_scene",
    "deserialize_scene",
    "serialize_prefab",
    "deserialize_prefab",
    "instantiate_scene",
]
