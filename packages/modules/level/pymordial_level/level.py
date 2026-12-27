"""Level lifecycle, spawn points and primitive/trimesh helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from engine import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    Module,
    TaskState,
    build_manifest,
)


@dataclass(frozen=True, slots=True)
class SpawnPoint:
    name: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class LevelShape:
    """A primitive/shape created by a Level (for visual registration/testing)."""

    entity: object
    kind: str
    data: dict = field(default_factory=dict)


class LevelState:
    CREATED = "created"
    PREPARING = "preparing"
    ACTIVE = "active"
    DEACTIVATING = "deactivating"
    INACTIVE = "inactive"
    FAILED = "failed"


class Level:
    """A bounded playable content unit with explicit entity/resource ownership."""

    def __init__(self, level_id: str) -> None:
        self.level_id = level_id
        self.state = LevelState.CREATED
        self.spawn_points: dict[str, SpawnPoint] = {}
        self.active_spawn_name: Optional[str] = None
        self.shapes: list[LevelShape] = []
        self._owned_entities: dict[tuple[int, int], object] = {}
        self._resource_handles: list[object] = []
        self._prepare_error: Optional[BaseException] = None
        self._prepare_result: object = None

    # ------------------------------------------------------------------ spawns
    def add_spawn_point(self, spawn: SpawnPoint) -> None:
        self.spawn_points[spawn.name] = spawn
        if self.active_spawn_name is None:
            self.active_spawn_name = spawn.name

    def select_spawn(self, name: str) -> SpawnPoint:
        if name not in self.spawn_points:
            raise KeyError(f"Unknown spawn point '{name}'")
        self.active_spawn_name = name
        return self.spawn_points[name]

    @property
    def active_spawn(self) -> Optional[SpawnPoint]:
        if self.active_spawn_name is None:
            return None
        return self.spawn_points.get(self.active_spawn_name)

    # ------------------------------------------------------------------ ownership
    def create_entity(self, app) -> object:
        if self.state not in (LevelState.ACTIVE, LevelState.PREPARING):
            raise RuntimeError(f"Level '{self.level_id}' is not active or preparing")
        app.start_world()
        entity = app.world.create_entity()
        self._owned_entities[(entity.index, entity.generation)] = entity
        return entity

    def add_resource_handle(self, handle: object) -> None:
        self._resource_handles.append(handle)

    def activate(self, app) -> None:
        if self.state is LevelState.ACTIVE:
            return
        app.start_world()
        self.state = LevelState.ACTIVE

    def deactivate(self, app) -> None:
        if self.state is LevelState.INACTIVE:
            return
        self.state = LevelState.DEACTIVATING
        for entity in list(self._owned_entities.values()):
            try:
                app.world.destroy_entity(entity)
            except Exception:
                pass
        self._owned_entities.clear()
        for handle in self._resource_handles:
            try:
                key = getattr(handle, "key", None)
                if key is not None:
                    app.resources.release(key)
                else:
                    release = getattr(handle, "release", None)
                    if callable(release):
                        release()
            except Exception:
                pass
        self._resource_handles.clear()
        self.shapes.clear()
        self.state = LevelState.INACTIVE

    def shutdown(self, app) -> None:
        self.deactivate(app)

    # ------------------------------------------------------------------ async prepare
    def prepare_async(
        self,
        app,
        prepare: Optional[Callable[[], object]] = None,
        on_ready: Optional[Callable[[object], None]] = None,
    ) -> object:
        """Schedule background preparation; invoke ``on_ready`` on the main thread."""
        self.state = LevelState.PREPARING
        self._prepare_error = None
        if prepare is None:
            self._prepare_result = None
            self.state = LevelState.INACTIVE
            if on_ready is not None:
                on_ready(None)
            return None

        def _on_complete(task) -> None:
            if task.state is TaskState.COMPLETED:
                try:
                    result = task.result
                except BaseException as exc:  # noqa: BLE001
                    self._prepare_error = exc
                    self.state = LevelState.FAILED
                    return
                self._prepare_result = result
                if on_ready is not None:
                    on_ready(result)
            elif task.state is TaskState.CANCELLED:
                self.state = LevelState.INACTIVE
            else:
                self._prepare_error = task.exception or RuntimeError(
                    "Level preparation failed"
                )
                self.state = LevelState.FAILED

        return app.tasks.submit(prepare, on_complete=_on_complete, pool="io")

    def prepare_resource(self, app, resource_key) -> object:
        handle = app.resources.request(resource_key)
        self._resource_handles.append(handle)
        return handle

    @property
    def prepare_error(self) -> Optional[BaseException]:
        return self._prepare_error

    @property
    def prepare_result(self) -> object:
        return self._prepare_result

    # ------------------------------------------------------------------ primitive helpers
    def add_box(
        self,
        app,
        position,
        half_extents,
        *,
        rotation=(0.0, 0.0, 0.0, 1.0),
        body_type: BodyType = BodyType.STATIC,
        name: Optional[str] = None,
    ):
        """Create an entity with a box collider and visual transform scale."""
        half = (float(half_extents[0]), float(half_extents[1]), float(half_extents[2]))
        pos = (float(position[0]), float(position[1]), float(position[2]))
        rot = tuple(float(v) for v in rotation)
        entity = self.create_entity(app)
        app.ecs.add_transform(entity)
        app.ecs.set_trs(entity, pos, rot, half)
        body = app.world.create_body_for_entity(
            entity,
            BodyDescription(body_type=body_type, position=pos, rotation=rot),
            ColliderDescription(shape=ColliderShape.BOX, dimensions=half),
        )
        self.shapes.append(
            LevelShape(
                entity=entity,
                kind="box",
                data={"half_extents": half, "body": body, "name": name},
            )
        )
        return entity

    def add_sphere(
        self,
        app,
        position,
        radius: float,
        *,
        body_type: BodyType = BodyType.STATIC,
        name: Optional[str] = None,
    ):
        """Create an entity with a sphere collider (visual scale = radius)."""
        radius = float(radius)
        pos = (float(position[0]), float(position[1]), float(position[2]))
        entity = self.create_entity(app)
        app.ecs.add_transform(entity)
        app.ecs.set_trs(entity, pos, (0.0, 0.0, 0.0, 1.0), (radius, radius, radius))
        body = app.world.create_body_for_entity(
            entity,
            BodyDescription(body_type=body_type, position=pos),
            ColliderDescription(shape=ColliderShape.SPHERE, dimensions=(radius,)),
        )
        self.shapes.append(
            LevelShape(
                entity=entity,
                kind="sphere",
                data={"radius": radius, "body": body, "name": name},
            )
        )
        return entity

    def add_capsule(
        self,
        app,
        position,
        radius: float,
        half_height: float,
        *,
        rotation=(0.0, 0.0, 0.0, 1.0),
        body_type: BodyType = BodyType.STATIC,
        name: Optional[str] = None,
    ):
        """Create an entity with a capsule collider."""
        radius = float(radius)
        half_height = float(half_height)
        pos = (float(position[0]), float(position[1]), float(position[2]))
        rot = tuple(float(v) for v in rotation)
        entity = self.create_entity(app)
        app.ecs.add_transform(entity)
        app.ecs.set_trs(entity, pos, rot, (1.0, 1.0, 1.0))
        body = app.world.create_body_for_entity(
            entity,
            BodyDescription(body_type=body_type, position=pos, rotation=rot),
            ColliderDescription(
                shape=ColliderShape.CAPSULE,
                dimensions=(half_height, radius),
            ),
        )
        self.shapes.append(
            LevelShape(
                entity=entity,
                kind="capsule",
                data={
                    "radius": radius,
                    "half_height": half_height,
                    "body": body,
                    "name": name,
                },
            )
        )
        return entity

    def add_convex_hull(
        self,
        app,
        position,
        vertices,
        *,
        rotation=(0.0, 0.0, 0.0, 1.0),
        body_type: BodyType = BodyType.STATIC,
        name: Optional[str] = None,
    ):
        """Create an entity with a convex-hull collider."""
        verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
        pos = (float(position[0]), float(position[1]), float(position[2]))
        rot = tuple(float(v) for v in rotation)
        entity = self.create_entity(app)
        app.ecs.add_transform(entity)
        app.ecs.set_trs(entity, pos, rot, (1.0, 1.0, 1.0))
        body = app.world.create_body_for_entity(
            entity,
            BodyDescription(body_type=body_type, position=pos, rotation=rot),
            ColliderDescription(
                shape=ColliderShape.CONVEX_HULL,
                vertices=tuple(float(v) for v in verts.reshape(-1)),
            ),
        )
        self.shapes.append(
            LevelShape(
                entity=entity,
                kind="convex_hull",
                data={"vertices": verts, "body": body, "name": name},
            )
        )
        return entity

    def add_trimesh(
        self,
        app,
        vertices,
        indices,
        *,
        position=(0.0, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0, 1.0),
        body_type: BodyType = BodyType.STATIC,
        name: Optional[str] = None,
    ):
        """Create an entity with a triangle-mesh collider and mesh data."""
        verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
        idx = np.asarray(indices, dtype=np.int32).reshape(-1)
        pos = (float(position[0]), float(position[1]), float(position[2]))
        rot = tuple(float(v) for v in rotation)
        entity = self.create_entity(app)
        app.ecs.add_transform(entity)
        app.ecs.set_trs(entity, pos, rot, (1.0, 1.0, 1.0))
        body = app.world.create_body_for_entity(
            entity,
            BodyDescription(body_type=body_type, position=pos, rotation=rot),
            ColliderDescription(
                shape=ColliderShape.TRIANGLE_MESH,
                vertices=tuple(float(v) for v in verts.reshape(-1)),
                indices=tuple(int(i) for i in idx),
            ),
        )
        self.shapes.append(
            LevelShape(
                entity=entity,
                kind="trimesh",
                data={"vertices": verts, "indices": idx, "body": body, "name": name},
            )
        )
        return entity


class LevelManager(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.level",
        entry="pymordial_level.level:LevelManager",
        description="Bounded level lifecycle and staged transitions",
    )

    def __init__(self) -> None:
        self.levels: dict[str, Level] = {}
        self.current: Optional[Level] = None

    def register(self, level: Level) -> Level:
        if level.level_id in self.levels:
            raise ValueError(f"Level '{level.level_id}' is already registered")
        self.levels[level.level_id] = level
        return level

    def transition_to(
        self,
        app,
        level: Level | str,
        *,
        prepare: Optional[Callable[[], object]] = None,
        on_ready: Optional[Callable[[Level, object], None]] = None,
    ) -> Level:
        target = self.levels[level] if isinstance(level, str) else level
        if target.level_id not in self.levels:
            self.register(target)
        if self.current is not None and self.current is not target:
            self.current.deactivate(app)

        def activate(result: object) -> None:
            target.activate(app)
            self.current = target
            if on_ready is not None:
                on_ready(target, result)

        target.prepare_async(app, prepare, activate)
        return target

    def on_detach(self, app) -> None:
        for level in reversed(list(self.levels.values())):
            level.shutdown(app)
        self.current = None
