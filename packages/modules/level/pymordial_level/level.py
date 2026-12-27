from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from engine import Module, TaskState, build_manifest


@dataclass(frozen=True, slots=True)
class SpawnPoint:
    name: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    metadata: dict[str, object] = field(default_factory=dict)


class LevelState:
    CREATED = "created"
    PREPARING = "preparing"
    ACTIVE = "active"
    DEACTIVATING = "deactivating"
    INACTIVE = "inactive"
    FAILED = "failed"


class Level:
    """A bounded playable content unit with explicit ownership."""

    def __init__(self, level_id: str) -> None:
        self.level_id = level_id
        self.state = LevelState.CREATED
        self.spawn_points: dict[str, SpawnPoint] = {}
        self.active_spawn_name: str | None = None
        self._owned_entities: set[int] = set()
        self._owned_entities_by_generation: dict[tuple[int, int], object] = {}
        self._resource_handles: list[object] = []
        self._prepare_error: BaseException | None = None
        self._prepare_result: object = None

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
    def active_spawn(self) -> SpawnPoint | None:
        if self.active_spawn_name is None:
            return None
        return self.spawn_points.get(self.active_spawn_name)

    def create_entity(self, app) -> object:
        if self.state not in (LevelState.ACTIVE, LevelState.PREPARING):
            raise RuntimeError(f"Level '{self.level_id}' is not active or preparing")
        app.start_world()
        entity = app.world.create_entity()
        key = (entity.index, entity.generation)
        self._owned_entities_by_generation[key] = entity
        self._owned_entities.add(entity.index)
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
        for entity in list(self._owned_entities_by_generation.values()):
            app.world.destroy_entity(entity)
        self._owned_entities_by_generation.clear()
        self._owned_entities.clear()
        for handle in self._resource_handles:
            release = getattr(handle, "release", None)
            if callable(release):
                release()
        self._resource_handles.clear()
        self.state = LevelState.INACTIVE

    def prepare_async(
        self,
        app,
        prepare: Callable[[], object] | None = None,
        on_ready: Callable[[object], None] | None = None,
    ) -> object:
        """Schedule background preparation and resume activation on the main thread."""
        self.state = LevelState.PREPARING
        if prepare is None:
            self._prepare_result = None
            self.state = LevelState.INACTIVE
            if on_ready is not None:
                on_ready(None)
            return None

        task_handle = app.tasks.submit(prepare)

        def poll() -> None:
            state = task_handle.state
            if state is TaskState.COMPLETED:
                try:
                    result = task_handle.result
                except BaseException as exc:
                    self._prepare_error = exc
                    self.state = LevelState.FAILED
                    return
                self._prepare_result = result
                if on_ready is not None:
                    on_ready(result)
            elif state is TaskState.FAILED:
                self._prepare_error = task_handle.exception or RuntimeError("Level preparation failed")
                self.state = LevelState.FAILED
            elif state is TaskState.CANCELLED:
                self.state = LevelState.INACTIVE
            else:
                app.tasks.finalize_on_main(poll)

        app.tasks.finalize_on_main(poll)
        return task_handle

    def prepare_resource(self, app, resource_key) -> object:
        handle = app.resources.request(resource_key)
        self._resource_handles.append(handle)
        return handle

    @property
    def prepare_error(self) -> BaseException | None:
        return self._prepare_error

    @property
    def prepare_result(self) -> object:
        return self._prepare_result

    def shutdown(self, app) -> None:
        self.deactivate(app)


class LevelManager(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.level",
        entry="pymordial_level.level:LevelManager",
        description="Bounded level lifecycle and staged transitions",
    )

    def __init__(self) -> None:
        self.levels: dict[str, Level] = {}
        self.current: Level | None = None
        self.pending_resource_prepares: list[tuple[Level, object, Callable[[object], None] | None]] = []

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
        prepare: Callable[[], object] | None = None,
        on_ready: Callable[[Level, object], None] | None = None,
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

    def activate_resource(
        self,
        app,
        level: Level,
        resource_key,
        *,
        on_ready: Callable[[object], None] | None = None,
    ) -> object:
        handle = level.prepare_resource(app, resource_key)

        def ready(result: object) -> None:
            level.activate(app)
            self.current = level
            if on_ready is not None:
                on_ready(result)

        self.pending_resource_prepares.append((level, handle, ready))
        return handle

    def on_update(self, app, dt: float) -> None:
        remaining = []
        for level, handle, callback in self.pending_resource_prepares:
            if handle.is_ready:
                if callback is not None:
                    callback(handle.value)
            elif getattr(handle, "is_done", None) is not None and handle.is_done:
                level.state = LevelState.FAILED
                level._prepare_error = handle.error
            else:
                remaining.append((level, handle, callback))
        self.pending_resource_prepares = remaining

    def on_detach(self, app) -> None:
        for level in reversed(list(self.levels.values())):
            level.shutdown(app)
