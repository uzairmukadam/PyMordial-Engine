"""Runtime map streaming, chunk ownership and manual load/unload (Phase 1).

MapStreamer wraps Core's generic ``WorldStreamer``:

- chunk content (Core Scene data) is loaded/parsed on a worker thread,
- ECS entities are created on the main thread during task finalization,
- unloading destroys every entity owned by that chunk,
- manual ``request_chunk`` / ``load_chunk`` / ``unload_chunk`` APIs.

Streaming policies (radius/linear/triggers) arrive in later phases; this
module already exposes the lifecycle and hooks they will build on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from engine import (
    ChunkSource,
    ChunkStatus,
    Module,
    Scene,
    SceneNode,
    WorldStreamer,
    build_manifest,
)

from pymordial_map.definition import (
    ChunkDefinition,
    MapDefinition,
    load_map_definition,
)
from pymordial_map.policies import (
    ManualPolicy,
    StreamingPolicy,
)
from pymordial_map.triggers import MapTrigger


class MapChunkSource(ChunkSource):
    """Loads chunk scene data on a worker thread via the map definition."""

    def __init__(self, definition: MapDefinition) -> None:
        self.definition = definition

    def load_chunk(self, key: str) -> Scene:
        return self.definition.load_chunk_scene(key)

    def unload_chunk(self, key: str, data: Any) -> None:
        return None


@dataclass(slots=True)
class MapChunk:
    """Runtime state of one loaded map chunk."""

    chunk_id: str
    definition: ChunkDefinition
    scene: Scene | None = None
    entities: list[Any] = field(default_factory=list)
    node_map: dict[Any, SceneNode] = field(default_factory=dict)
    # Persisted delta state shared across unload/reload (doors, pickups, ...).
    state: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class _TriggerBinding:
    trigger: MapTrigger
    anchors: Optional[tuple[Any, ...]] = None
    inside: bool = False
    fired_this_entry: bool = False
    completed_once: bool = False
    cooldown_remaining: float = 0.0


class MapComponentRegistry:
    """Maps node ``components`` keys to main-thread binder callbacks.

    A binder receives ``(app, entity, value, node)``. An optional ``detach``
    callback receives the same arguments when the owning cell unloads, which
    lets modules release renderer/audio/physics resources for their entities.
    """

    def __init__(self) -> None:
        self._handlers: dict[
            str,
            tuple[
                Callable[[Any, Any, Any, SceneNode], None],
                Optional[Callable[[Any, Any, Any, SceneNode], None]],
            ],
        ] = {}

    def register(
        self,
        component_name: str,
        handler: Callable[[Any, Any, Any, SceneNode], None],
        *,
        detach: Optional[Callable[[Any, Any, Any, SceneNode], None]] = None,
    ) -> "MapComponentRegistry":
        self._handlers[str(component_name)] = (handler, detach)
        return self

    def unregister(self, component_name: str) -> None:
        self._handlers.pop(str(component_name), None)

    def __call__(self, app, entity, node: SceneNode) -> None:
        for name, value in (node.components or {}).items():
            entry = self._handlers.get(str(name))
            if entry is not None:
                entry[0](app, entity, value, node)

    def detach(self, app, entity, node: SceneNode) -> None:
        for name, value in (node.components or {}).items():
            entry = self._handlers.get(str(name))
            if entry is not None and entry[1] is not None:
                try:
                    entry[1](app, entity, value, node)
                except Exception:
                    continue


class MapStreamer:
    """Streams one map's chunks with async load and main-thread activation."""

    def __init__(
        self,
        app,
        definition: MapDefinition,
        *,
        policy: Optional[StreamingPolicy] = None,
        component_binder: Optional[Callable[[Any, Any, SceneNode], None]] = None,
        on_chunk_loaded: Optional[Callable[[MapChunk], None]] = None,
        on_chunk_unloaded: Optional[Callable[[str], None]] = None,
        max_concurrent_loads: int = 4,
    ) -> None:
        self.app = app
        self.definition = definition
        self.policy: StreamingPolicy = policy if policy is not None else ManualPolicy()
        self.component_binder = component_binder
        self._on_chunk_loaded = on_chunk_loaded
        self._on_chunk_unloaded = on_chunk_unloaded
        self.max_concurrent_loads = max(1, int(max_concurrent_loads))
        self.chunks: dict[str, MapChunk] = {}
        self._loading: set[str] = set()
        self._pending_handles: list[Any] = []
        self._triggers: dict[str, _TriggerBinding] = {}
        self._persistent_state: dict[str, dict[str, Any]] = {}
        self._waiting_on_deps: set[str] = set()
        self.state: dict[str, Any] = {}
        self._layer_enabled: dict[str, bool] = {
            name: cfg.get("mode", "streamed") != "disabled"
            for name, cfg in definition.layers.items()
        }
        # Stable world IDs and persistent per-entity deltas (doors, pickups...).
        self._entity_state: dict[str, dict[str, Any]] = {}
        self._trigger_once_state: dict[str, bool] = {}
        self._entity_ids: dict[Any, str] = {}
        self._entities_by_id: dict[str, Any] = {}
        self.active_biome: Optional[str] = definition.default_biome
        # Streaming runtime depth: pinned chunks, cancellable loads, budgets.
        self._pinned: set[str] = set()
        self._cancelled: set[str] = set()
        self.update_budget_ms: float = 0.0  # 0 = unlimited per-frame update
        self._diagnostics: dict[str, Any] = {
            "loads_started": 0,
            "loads_completed": 0,
            "loads_cancelled": 0,
            "loads_failed": 0,
            "updates": 0,
            "last_update_ms": 0.0,
            "peak_update_ms": 0.0,
        }
        self._event_listeners: dict[str, list[Callable[[str, MapTrigger, "MapStreamer"], None]]] = {}
        self.source = MapChunkSource(definition)
        if not getattr(app.world, "is_active", False):
            app.start_world()
        self._streamer = WorldStreamer(
            app.world,
            self.source,
            app.tasks,
            on_chunk_loaded=self._handle_chunk_loaded,
            on_chunk_unloaded=self._handle_chunk_unloaded,
        )
        for trigger in definition.triggers:
            self.add_trigger(trigger)

    # ------------------------------------------------------------------ queries
    def status_of(self, chunk_id: str) -> ChunkStatus:
        return self._streamer.status_of(str(chunk_id))

    @property
    def active_chunks(self) -> tuple[str, ...]:
        return tuple(self.chunks.keys())

    @property
    def loading_chunks(self) -> tuple[str, ...]:
        return tuple(self._loading)

    def is_loaded(self, chunk_id: str) -> bool:
        return str(chunk_id) in self.chunks

    def chunk(self, chunk_id: str) -> Optional[MapChunk]:
        return self.chunks.get(str(chunk_id))

    # ------------------------------------------------------------------ persisted chunk state
    def chunk_state(self, chunk_id: str) -> dict[str, Any]:
        """Return the persistent delta state dict for a chunk.

        The same dict is restored onto ``MapChunk.state`` when the chunk is
        loaded again after an unload.
        """
        key = str(chunk_id)
        loaded = self.chunks.get(key)
        if loaded is not None:
            return loaded.state
        return self._persistent_state.setdefault(key, {})

    def clear_state(self, chunk_id: Optional[str] = None) -> None:
        if chunk_id is None:
            self._persistent_state.clear()
            self._entity_state.clear()
            self._trigger_once_state.clear()
            return
        key = str(chunk_id)
        self._persistent_state.pop(key, None)
        for world_id in [
            wid for wid in self._entity_state if wid.startswith(f"{key}:")
        ]:
            self._entity_state.pop(world_id, None)
        loaded = self.chunks.get(key)
        if loaded is not None:
            loaded.state = {}

    # ------------------------------------------------------------------ stable identity / state
    def entity_id(self, entity) -> Optional[str]:
        """Stable world id for a streamed entity (survives unload/reload)."""
        return self._entity_ids.get(entity)

    def entity_for_id(self, world_id: str):
        return self._entities_by_id.get(str(world_id))

    def entity_state_for_id(self, world_id: str) -> dict[str, Any]:
        return self._entity_state.setdefault(str(world_id), {})

    def entity_state(self, entity) -> Optional[dict[str, Any]]:
        world_id = self._entity_ids.get(entity)
        if world_id is None:
            return None
        return self.entity_state_for_id(world_id)

    def set_entity_state(self, entity, key: str, value: Any) -> None:
        world_id = self._entity_ids.get(entity)
        if world_id is None:
            return
        self.entity_state_for_id(world_id)[str(key)] = value

    # ------------------------------------------------------------------ save / load
    def save_state(self) -> dict[str, Any]:
        """Serialize persistent world state (chunk, entity, triggers, layers)."""
        return {
            "map_id": self.definition.map_id,
            "state": dict(self.state),
            "chunk_state": {
                str(cid): dict(data) for cid, data in self._persistent_state.items()
            },
            "entity_state": {
                str(wid): dict(data) for wid, data in self._entity_state.items()
            },
            "trigger_once": dict(self._trigger_once_state),
            "layers": dict(self._layer_enabled),
        }

    def load_state(self, data: dict[str, Any]) -> None:
        """Restore a state snapshot produced by ``save_state``."""
        data = data or {}
        self.state = dict(data.get("state") or {})
        self._persistent_state = {
            str(cid): dict(value)
            for cid, value in (data.get("chunk_state") or {}).items()
        }
        self._entity_state = {
            str(wid): dict(value)
            for wid, value in (data.get("entity_state") or {}).items()
        }
        self._trigger_once_state = {
            str(tid): bool(value)
            for tid, value in (data.get("trigger_once") or {}).items()
        }
        layers = data.get("layers") or {}
        for name, enabled in layers.items():
            if name in self._layer_enabled:
                self._layer_enabled[name] = bool(enabled)
        for chunk_id, chunk in self.chunks.items():
            chunk.state = self._persistent_state.setdefault(chunk_id, {})
        for trigger_id, binding in self._triggers.items():
            if binding.trigger.once:
                binding.completed_once = self._trigger_once_state.get(
                    trigger_id, False
                )

    def preload(self, chunk_ids) -> list[Any]:
        """Request several chunks in order (manual/preload helper)."""
        handles = []
        for chunk_id in chunk_ids:
            if self.is_loaded(chunk_id) or str(chunk_id) in self._loading:
                continue
            try:
                handles.append(self.request_chunk(str(chunk_id)))
            except KeyError:
                continue
        return handles

    def debug_snapshot(self) -> dict[str, Any]:
        """Small read-only snapshot for debug UI / diagnostics."""
        chunk_info: dict[str, Any] = {}
        for chunk_id in self.definition.chunk_ids():
            loaded = self.chunks.get(chunk_id)
            chunk_info[chunk_id] = {
                "status": self.status_of(chunk_id).name,
                "entities": len(loaded.entities) if loaded is not None else 0,
                "bounds": tuple(loaded.definition.bounds) if loaded is not None
                else tuple(self.definition.get_chunk(chunk_id).bounds),
            }
        return {
            "map_id": self.definition.map_id,
            "active_chunks": list(self.active_chunks),
            "loading_chunks": list(self.loading_chunks),
            "layers": {
                name: {
                    "mode": self.layer_mode(name),
                    "enabled": self.layer_enabled(name),
                }
                for name in self.definition.layers
            },
            "pinned_chunks": list(self.pinned_chunks()),
            "active_biome": self.active_biome,
            "diagnostics": self.streaming_diagnostics(),
            "chunks": chunk_info,
            "triggers": {
                trigger_id: {
                    "inside": binding.inside,
                    "fired": binding.fired_this_entry,
                    "once": binding.trigger.once,
                }
                for trigger_id, binding in self._triggers.items()
            },
        }

    def set_policy(self, policy: Optional[StreamingPolicy]) -> None:
        self.policy = policy if policy is not None else ManualPolicy()

    # ------------------------------------------------------------------ biomes
    def biome_at(self, position) -> Optional[str]:
        """Biome for a world position (volume overrides, then cell biome)."""
        for binding in self._triggers.values():
            trigger = binding.trigger
            if (
                trigger.enabled
                and trigger.biome is not None
                and trigger.contains(position)
            ):
                return trigger.biome
        cell_id = self.definition.cell_at(position)
        if cell_id is not None:
            chunk = self.definition.chunks.get(cell_id)
            if chunk is not None and chunk.biome is not None:
                return chunk.biome
        return self.definition.default_biome

    def biome_parameters(self, name: Optional[str] = None) -> dict[str, Any]:
        biome_name = name if name is not None else self.active_biome
        if biome_name is None:
            return {}
        biome = self.definition.biomes.get(str(biome_name))
        return dict(biome.parameters) if biome is not None else {}

    def _update_biome(self) -> None:
        anchors = self._policy_anchors()
        if not anchors:
            return
        # Prefer the highest-weight anchor as the biome probe.
        probe = max(anchors, key=lambda a: float(getattr(a, "weight", 1.0)))
        try:
            position = probe.position()
        except Exception:
            return
        new_biome = self.biome_at(position)
        if new_biome != self.active_biome:
            self.active_biome = new_biome
            self._dispatch_event("biome_changed", None)

    # ------------------------------------------------------------------ pinning / cancel / diagnostics
    def pin_chunk(self, chunk_id: str) -> bool:
        """Pin a chunk so it stays loaded regardless of streaming policies."""
        key = str(chunk_id)
        if not self.definition.has_chunk(key):
            raise KeyError(f"Unknown chunk '{key}' in map '{self.definition.map_id}'")
        self._pinned.add(key)
        if not self.is_loaded(key) and key not in self._loading:
            self.request_chunk(key)
        return True

    def unpin_chunk(self, chunk_id: str) -> None:
        self._pinned.discard(str(chunk_id))

    def pinned_chunks(self) -> tuple[str, ...]:
        return tuple(sorted(self._pinned))

    def pin_chunks(self, chunk_ids) -> None:
        for chunk_id in chunk_ids:
            self.pin_chunk(chunk_id)

    def unpin_chunks(self, chunk_ids) -> None:
        for chunk_id in chunk_ids:
            self.unpin_chunk(chunk_id)

    def cancel_load(self, chunk_id: str) -> bool:
        """Cancel an in-flight chunk load (its activation is discarded)."""
        key = str(chunk_id)
        if key not in self._loading:
            return False
        self._cancelled.add(key)
        self._loading.discard(key)
        return True

    def streaming_diagnostics(self) -> dict[str, Any]:
        return dict(self._diagnostics)

    # ------------------------------------------------------------------ data layers
    def layer_mode(self, layer: str) -> str:
        cfg = self.definition.layers.get(str(layer), {})
        return str(cfg.get("mode", "streamed")).lower()

    def layer_enabled(self, layer: str) -> bool:
        return bool(self._layer_enabled.get(str(layer), True))

    def set_layer_enabled(self, layer: str, enabled: bool) -> None:
        """Enable/disable a data layer; disabling unloads its loaded cells."""
        key = str(layer)
        enabled = bool(enabled)
        self._layer_enabled[key] = enabled
        if not enabled:
            for chunk_id, chunk in list(self.chunks.items()):
                if chunk.definition.layer == key:
                    self.unload_chunk(chunk_id)
        elif self.layer_mode(key) == "always":
            self._load_always_layers()

    def _layer_allows_policy_load(self, chunk_id: str) -> bool:
        layer = self.definition.get_chunk(chunk_id).layer
        if not self.layer_enabled(layer):
            return False
        return self.layer_mode(layer) == "streamed"

    def _layer_locks_loaded(self, chunk_id: str) -> bool:
        layer = self.definition.get_chunk(chunk_id).layer
        return self.layer_mode(layer) == "always" and self.layer_enabled(layer)

    def _load_always_layers(self) -> None:
        for chunk_id, chunk in self.definition.chunks.items():
            if self.layer_mode(chunk.layer) != "always":
                continue
            if not self.layer_enabled(chunk.layer):
                continue
            if self.is_loaded(chunk_id) or chunk_id in self._loading:
                continue
            if self.status_of(chunk_id) is ChunkStatus.FAILED:
                continue
            if len(self._loading) >= self.max_concurrent_loads:
                return
            try:
                self.request_chunk(chunk_id)
            except KeyError:
                continue

    # ------------------------------------------------------------------ triggers
    def add_trigger(
        self,
        trigger: MapTrigger,
        anchors: Optional[Any] = None,
    ) -> MapTrigger:
        """Register a trigger. ``anchors`` may be a MapAnchor, iterable, or None.

        When anchors is None the trigger evaluates against anchors exposed by
        the current streaming policy (if any).
        """
        if anchors is None:
            anchor_tuple = None
        elif hasattr(anchors, "position"):
            anchor_tuple = (anchors,)
        else:
            anchor_tuple = tuple(anchors)
        binding = _TriggerBinding(trigger=trigger, anchors=anchor_tuple)
        if trigger.once:
            binding.completed_once = self._trigger_once_state.get(
                trigger.trigger_id, False
            )
        self._triggers[trigger.trigger_id] = binding
        return trigger

    def remove_trigger(self, trigger_id: str) -> None:
        self._triggers.pop(str(trigger_id), None)

    def trigger(self, trigger_id: str) -> Optional[MapTrigger]:
        binding = self._triggers.get(str(trigger_id))
        return binding.trigger if binding is not None else None

    def trigger_inside(self, trigger_id: str) -> bool:
        binding = self._triggers.get(str(trigger_id))
        return bool(binding is not None and binding.inside)

    def add_event_listener(
        self,
        event: str,
        callback: Callable[[str, MapTrigger, "MapStreamer"], None],
    ) -> None:
        """Subscribe to named trigger events (cutscenes, dialogs, gates...)."""
        self._event_listeners.setdefault(str(event), []).append(callback)

    def remove_event_listener(
        self,
        event: str,
        callback: Callable[[str, MapTrigger, "MapStreamer"], None],
    ) -> None:
        listeners = self._event_listeners.get(str(event))
        if not listeners:
            return
        try:
            listeners.remove(callback)
        except ValueError:
            pass

    def _dispatch_event(self, event: str, trigger: MapTrigger) -> None:
        for callback in list(self._event_listeners.get(str(event), ())):
            try:
                callback(str(event), trigger, self)
            except Exception:
                continue

    def set_state(self, key: str, value: Any = True) -> None:
        self.state[str(key)] = value

    def get_state(self, key: str, default: Any = None) -> Any:
        return self.state.get(str(key), default)

    def _policy_anchors(self) -> list[Any]:
        anchors = getattr(self.policy, "anchors", None)
        if anchors:
            return list(anchors)
        anchor = getattr(self.policy, "anchor", None)
        return [anchor] if anchor is not None else []

    @staticmethod
    def _condition_ok(trigger: MapTrigger) -> bool:
        if trigger.condition is None:
            return True
        try:
            return bool(trigger.condition())
        except Exception:
            return False

    def _trigger_load(self, chunk_ids) -> None:
        for chunk_id in chunk_ids:
            if not self.definition.has_chunk(chunk_id):
                continue
            if self.is_loaded(chunk_id) or chunk_id in self._loading:
                continue
            if self.status_of(chunk_id) is ChunkStatus.FAILED:
                continue
            try:
                self.request_chunk(chunk_id)
            except KeyError:
                continue

    def _trigger_unload(self, chunk_ids) -> None:
        for chunk_id in chunk_ids:
            if self.is_loaded(chunk_id):
                self.unload_chunk(chunk_id)

    def _fire_trigger(self, binding: _TriggerBinding) -> None:
        trigger = binding.trigger
        binding.fired_this_entry = True
        if trigger.once:
            binding.completed_once = True
            self._trigger_once_state[trigger.trigger_id] = True
        if trigger.cooldown > 0.0:
            binding.cooldown_remaining = trigger.cooldown
        self._trigger_load(trigger.load_chunks)
        self._trigger_unload(trigger.unload_chunks)
        for key, value in trigger.set_state.items():
            self.state[str(key)] = value
        for event in trigger.events:
            self._dispatch_event(event, trigger)
        if trigger.on_enter is not None:
            trigger.on_enter(self, trigger)

    def _evaluate_triggers(self, dt: float = 0.0) -> None:
        if not self._triggers:
            return
        for binding in self._triggers.values():
            trigger = binding.trigger
            if binding.cooldown_remaining > 0.0:
                binding.cooldown_remaining = max(
                    0.0, binding.cooldown_remaining - max(0.0, float(dt))
                )
            if not trigger.enabled:
                if binding.inside:
                    binding.inside = False
                    binding.fired_this_entry = False
                continue
            anchors = binding.anchors
            if anchors is None:
                anchors = tuple(self._policy_anchors())
            inside = any(trigger.contains(anchor.position()) for anchor in anchors)
            if inside and not binding.inside:
                binding.inside = True
                binding.fired_this_entry = False
            if binding.inside:
                if (
                    not binding.fired_this_entry
                    and binding.cooldown_remaining <= 0.0
                ):
                    if not (trigger.once and binding.completed_once) and self._condition_ok(trigger):
                        self._fire_trigger(binding)
                if trigger.on_stay is not None:
                    try:
                        trigger.on_stay(self, trigger, dt)
                    except Exception:
                        pass
            if not inside and binding.inside:
                binding.inside = False
                if binding.fired_this_entry:
                    self._trigger_unload(trigger.unload_on_exit)
                    if trigger.on_exit is not None:
                        trigger.on_exit(self, trigger)
                binding.fired_this_entry = False

    # ------------------------------------------------------------------ loading
    def request_chunk(self, chunk_id: str):
        """Start an asynchronous load. Returns the Core task handle.

        Chunk ``depends_on`` entries are loaded first; if a dependency is
        still loading, the dependent is queued and requested once dependencies
        are loaded.
        """
        key = str(chunk_id)
        if not self.definition.has_chunk(key):
            raise KeyError(
                f"Unknown chunk '{key}' in map '{self.definition.map_id}'"
            )
        definition = self.definition.get_chunk(key)
        if self.is_loaded(key) or key in self._loading:
            return self._streamer.request_chunk(key)
        for dep in definition.depends_on:
            if self.status_of(dep) is ChunkStatus.FAILED:
                return None
            if not self.is_loaded(dep) and dep not in self._loading:
                if not self.definition.has_chunk(dep):
                    return None
                self.request_chunk(dep)
        if any(
            not self.is_loaded(dep) and dep in self._loading
            for dep in definition.depends_on
        ):
            self._waiting_on_deps.add(key)
            return None
        handle = self._streamer.request_chunk(key)
        if self.status_of(key) is ChunkStatus.LOADING:
            self._loading.add(key)
            self._pending_handles.append(handle)
            self._diagnostics["loads_started"] += 1
        return handle

    def _retry_dependents(self) -> None:
        if not self._waiting_on_deps:
            return
        ready: list[str] = []
        for chunk_id in list(self._waiting_on_deps):
            if not self.definition.has_chunk(chunk_id):
                self._waiting_on_deps.discard(chunk_id)
                continue
            deps = self.definition.get_chunk(chunk_id).depends_on
            if any(self.status_of(dep) is ChunkStatus.FAILED for dep in deps):
                self._waiting_on_deps.discard(chunk_id)
                continue
            if all(self.is_loaded(dep) for dep in deps):
                self._waiting_on_deps.discard(chunk_id)
                ready.append(chunk_id)
        for chunk_id in ready:
            try:
                self.request_chunk(chunk_id)
            except KeyError:
                continue

    def load_chunk(self, chunk_id: str, *, timeout: Optional[float] = None) -> Optional[MapChunk]:
        """Load one chunk and activate it synchronously (manual/debug use).

        Prefer ``request_chunk`` for streaming; this helper waits for the
        background task (including dependencies) and finalizes activations.
        """
        import time as _time

        key = str(chunk_id)
        deadline = None if timeout is None else _time.perf_counter() + float(timeout)
        self.request_chunk(key)
        while True:
            remaining = None
            if deadline is not None:
                remaining = max(0.0, deadline - _time.perf_counter())
            self.wait_for_pending(remaining)
            if self.is_loaded(key) or self.status_of(key) is ChunkStatus.FAILED:
                break
            if (
                not self._loading
                and not self._waiting_on_deps
                and not self._pending_handles
            ):
                break
            if deadline is not None and _time.perf_counter() >= deadline:
                break
            _time.sleep(0.001)
        return self.chunks.get(key)

    def unload_chunk(self, chunk_id: str) -> None:
        key = str(chunk_id)
        self._loading.discard(key)
        self._waiting_on_deps.discard(key)
        # Unload chunks that depend on this one first to avoid dangling refs.
        dependents = [
            cid
            for cid in self.chunks
            if key in self.definition.get_chunk(cid).depends_on
        ]
        for dependent in dependents:
            if dependent != key:
                self.unload_chunk(dependent)
        chunk = self.chunks.get(key)
        if chunk is not None:
            self._destroy_entities(chunk)
            self.chunks.pop(key, None)
        self._streamer.unload_chunk(key)

    def unload_all(self) -> None:
        for key in list(self.chunks):
            self.unload_chunk(key)

    def wait_for_pending(self, timeout: Optional[float] = None) -> None:
        """Wait for pending chunk tasks, then finalize activations."""
        handles = [h for h in self._pending_handles if h is not None and not h.is_done]
        for handle in handles:
            handle.wait(timeout)
        self._pending_handles.clear()
        self.app.tasks.finalize_main_thread()

    def update(self, dt: float) -> None:
        """Evaluate the streaming policy and apply load/unload decisions."""
        import time as _time

        start_time = _time.perf_counter()
        budget = max(0.0, float(self.update_budget_ms)) / 1000.0

        def _over_budget() -> bool:
            return budget > 0.0 and (_time.perf_counter() - start_time) >= budget

        if self._loading:
            self._loading = {
                cid
                for cid in self._loading
                if self.status_of(cid) is ChunkStatus.LOADING
            }
        decision = self.policy.evaluate(self)
        for chunk_id in decision.unload:
            if not self.is_loaded(chunk_id):
                continue
            if chunk_id in self._pinned or self._layer_locks_loaded(chunk_id):
                continue
            self.unload_chunk(chunk_id)
        for chunk_id in decision.load:
            if _over_budget():
                break
            if len(self._loading) >= self.max_concurrent_loads:
                break
            if self.is_loaded(chunk_id) or chunk_id in self._loading:
                continue
            if not self._layer_allows_policy_load(chunk_id):
                continue
            if self.status_of(chunk_id) is ChunkStatus.FAILED:
                continue
            try:
                self.request_chunk(chunk_id)
            except KeyError:
                continue
        if not _over_budget():
            self._load_always_layers()
            self._load_pinned()
        self._evaluate_triggers(dt)
        self._update_biome()
        elapsed_ms = (_time.perf_counter() - start_time) * 1000.0
        diag = self._diagnostics
        diag["updates"] += 1
        diag["last_update_ms"] = elapsed_ms
        if elapsed_ms > diag["peak_update_ms"]:
            diag["peak_update_ms"] = elapsed_ms

    # ------------------------------------------------------------------ callbacks (main thread)
    def _load_pinned(self) -> None:
        for chunk_id in self._pinned:
            if self.is_loaded(chunk_id) or chunk_id in self._loading:
                continue
            if self.status_of(chunk_id) is ChunkStatus.FAILED:
                continue
            if len(self._loading) >= self.max_concurrent_loads:
                return
            try:
                self.request_chunk(chunk_id)
            except KeyError:
                continue

    def _handle_chunk_loaded(self, key: str, scene: Scene) -> None:
        self._loading.discard(key)
        if key in self._cancelled:
            self._cancelled.discard(key)
            self._diagnostics["loads_cancelled"] += 1
            try:
                self._streamer.unload_chunk(key)
            except Exception:
                pass
            return
        self._diagnostics["loads_completed"] += 1
        definition = self.definition.get_chunk(key)
        entities, node_map = self._instantiate_scene(scene, key)
        chunk = MapChunk(
            chunk_id=key,
            definition=definition,
            scene=scene,
            entities=entities,
            node_map=node_map,
            state=self._persistent_state.setdefault(key, {}),
        )
        self.chunks[key] = chunk
        if self._on_chunk_loaded is not None:
            self._on_chunk_loaded(chunk)
        self._retry_dependents()

    def _handle_chunk_unloaded(self, key: str) -> None:
        self._loading.discard(key)
        chunk = self.chunks.pop(key, None)
        if chunk is not None:
            self._destroy_entities(chunk)
        if self._on_chunk_unloaded is not None:
            self._on_chunk_unloaded(key)

    # ------------------------------------------------------------------ ECS ownership
    def _instantiate_scene(
        self, scene: Scene, chunk_id: str
    ) -> tuple[list[Any], dict[Any, SceneNode]]:
        ecs = self.app.ecs
        created: list[Any] = []
        node_map: dict[Any, SceneNode] = {}

        def visit(node: SceneNode, parent, parent_path: str) -> None:
            entity = self.app.world.create_entity()
            ecs.add_transform(entity)
            ecs.set_trs(entity, node.position, node.rotation, node.scale)
            if parent is not None:
                ecs.set_parent(entity, parent)
            created.append(entity)
            node_map[entity] = node
            node_path = f"{parent_path}/{node.name}" if parent_path else node.name
            world_id = f"{chunk_id}:{node_path}"
            self._entity_ids[entity] = world_id
            self._entities_by_id[world_id] = entity
            if self.component_binder is not None:
                self.component_binder(self.app, entity, node)
            for child in node.children:
                visit(child, entity, node_path)

        try:
            for node in scene.nodes:
                visit(node, None, "")
        except Exception:
            for entity in created:
                self._entity_ids.pop(entity, None)
                try:
                    if ecs.is_alive(entity):
                        self.app.world.destroy_entity(entity)
                except Exception:
                    pass
            raise
        return created, node_map

    def _destroy_entities(self, chunk: MapChunk) -> None:
        ecs = self.app.ecs
        detach = getattr(self.component_binder, "detach", None)
        if callable(detach):
            for entity in chunk.entities:
                node = chunk.node_map.get(entity)
                if node is not None:
                    try:
                        detach(self.app, entity, node)
                    except Exception:
                        pass
        for entity in chunk.entities:
            world_id = self._entity_ids.pop(entity, None)
            if world_id is not None:
                self._entities_by_id.pop(world_id, None)
            try:
                if ecs.is_alive(entity):
                    self.app.world.destroy_entity(entity)
            except Exception:
                pass
        chunk.entities.clear()
        chunk.node_map.clear()

    # ------------------------------------------------------------------ lifecycle
    def shutdown(self) -> None:
        for key in list(self.chunks):
            chunk = self.chunks.pop(key)
            self._destroy_entities(chunk)
        self._loading.clear()
        self._pending_handles.clear()
        self._streamer.shutdown()


class MapModule(Module):
    """Core module exposing manual async map chunk streaming (Phase 1)."""

    MODULE_MANIFEST = build_manifest(
        "pymordial.map",
        entry="pymordial_map.map:MapModule",
        description="Data-driven async chunked map streaming",
    )

    def __init__(self) -> None:
        self.streamers: dict[str, MapStreamer] = {}
        self.component_registry = MapComponentRegistry()
        self._app = None
        self._component_modules: set[int] = set()

    # ------------------------------------------------------------------ component binders
    def register_component(
        self,
        component_name: str,
        handler: Callable[[Any, Any, Any, SceneNode], None],
        *,
        detach: Optional[Callable[[Any, Any, Any, SceneNode], None]] = None,
    ) -> "MapModule":
        """Register a binder (and optional detach) for a map node component.

        Modules define their own components (e.g. ``"water:surface"``) and
        register their handler here; any map node or prefab that carries that
        component key will invoke the handler on the main thread when the
        owning cell activates, and ``detach`` when it unloads.
        """
        self.component_registry.register(component_name, handler, detach=detach)
        return self

    def unregister_component(self, component_name: str) -> None:
        self.component_registry.unregister(component_name)

    def discover_component_modules(self, app) -> None:
        """Ask attached modules to contribute map component binders."""
        modules = getattr(app, "modules", None)
        attached = getattr(modules, "attached", ()) if modules is not None else ()
        for record in attached:
            instance = getattr(record, "instance", None)
            if instance is None:
                continue
            method = getattr(instance, "register_map_components", None)
            if not callable(method):
                continue
            marker = id(instance)
            if marker in self._component_modules:
                continue
            try:
                method(self.component_registry)
                self._component_modules.add(marker)
            except Exception:
                continue

    @staticmethod
    def load_definition(path: str) -> MapDefinition:
        """Load a map manifest JSON file from disk."""
        return load_map_definition(path)

    def create_streamer(
        self,
        app,
        definition: MapDefinition,
        *,
        policy: Optional[StreamingPolicy] = None,
        component_binder: Optional[Callable[[Any, Any, SceneNode], None]] = None,
        on_chunk_loaded: Optional[Callable[[MapChunk], None]] = None,
        on_chunk_unloaded: Optional[Callable[[str], None]] = None,
        max_concurrent_loads: int = 4,
    ) -> MapStreamer:
        existing = self.streamers.get(definition.map_id)
        if existing is not None:
            existing.shutdown()
        if self._app is not None:
            self.discover_component_modules(self._app)
        binder = component_binder if component_binder is not None else self.component_registry
        streamer = MapStreamer(
            app,
            definition,
            policy=policy,
            component_binder=binder,
            on_chunk_loaded=on_chunk_loaded,
            on_chunk_unloaded=on_chunk_unloaded,
            max_concurrent_loads=max_concurrent_loads,
        )
        self.streamers[definition.map_id] = streamer
        return streamer

    def get_streamer(self, map_id: str) -> Optional[MapStreamer]:
        return self.streamers.get(str(map_id))

    def shutdown_all(self) -> None:
        """Shut down every active streamer and unload all streamed entities."""
        for streamer in list(self.streamers.values()):
            try:
                streamer.shutdown()
            except Exception:
                pass
        self.streamers.clear()

    def load_chunk(
        self,
        map_id: str,
        chunk_id: str,
        *,
        timeout: Optional[float] = None,
    ) -> Optional[MapChunk]:
        streamer = self.get_streamer(map_id)
        if streamer is None:
            raise KeyError(f"Unknown map '{map_id}'")
        return streamer.load_chunk(chunk_id, timeout=timeout)

    def unload_chunk(self, map_id: str, chunk_id: str) -> None:
        streamer = self.get_streamer(map_id)
        if streamer is None:
            raise KeyError(f"Unknown map '{map_id}'")
        streamer.unload_chunk(chunk_id)

    def debug_snapshot(self) -> dict[str, Any]:
        return {
            map_id: streamer.debug_snapshot()
            for map_id, streamer in self.streamers.items()
        }

    def save_state(self) -> dict[str, Any]:
        """Serialize persistent state for every active map streamer."""
        return {
            "maps": {
                map_id: streamer.save_state()
                for map_id, streamer in self.streamers.items()
            }
        }

    def load_state(self, data: dict[str, Any]) -> None:
        """Restore state saved by ``save_state`` for matching streamers."""
        for map_id, state in (data or {}).get("maps", {}).items():
            streamer = self.streamers.get(str(map_id))
            if streamer is not None:
                streamer.load_state(state)

    def register_debug_options(self, options) -> None:
        """Contribute Map status rows to the Core F3 debug menu."""
        def _maps_text() -> str:
            if not self.streamers:
                return "NONE"
            return ", ".join(sorted(self.streamers))

        def _loaded_text() -> str:
            parts = []
            for map_id, streamer in self.streamers.items():
                snap = streamer.debug_snapshot()
                parts.append(
                    f"{map_id}:{len(snap['active_chunks'])}"
                )
            return " ".join(parts) if parts else "NONE"

        def _loading_text() -> str:
            return str(sum(len(s.loading_chunks) for s in self.streamers.values()))

        def _chunk_detail() -> str:
            for map_id, streamer in self.streamers.items():
                loaded = ",".join(sorted(streamer.active_chunks))
                return f"{map_id}: {loaded}" if loaded else f"{map_id}: NONE"
            return "NO MAPS"

        options.add_info("MAP", "ACTIVE MAPS", _maps_text)
        options.add_info("MAP", "LOADED CHUNKS", _loaded_text)
        options.add_info("MAP", "LOADING CHUNKS", _loading_text)
        options.add_info("MAP", "CHUNK LIST", _chunk_detail)

    def on_attach(self, app) -> None:
        self._app = app
        self.discover_component_modules(app)

    def on_update(self, app, dt: float) -> None:
        for streamer in self.streamers.values():
            streamer.update(dt)

    def on_detach(self, app) -> None:
        self.shutdown_all()


__all__ = [
    "MapChunk",
    "MapChunkSource",
    "MapComponentRegistry",
    "MapStreamer",
    "MapModule",
]
