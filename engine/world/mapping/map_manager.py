"""Map Manager Subsystem Host Interface.

Integrates the mapping system, script runner, trigger system, and streaming
director into PyMordial's ProjectApp runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from engine.world.mapping.prefab_manager import PrefabManager
from engine.world.mapping.entity_identity import (
    AmbiguousEntityAddressError,
    EntityAddress,
)
from engine.world.mapping.schema import (
    MapDef,
    MappingSchemaError,
    SectorDef,
    load_map_file,
)
from engine.world.mapping.script_runner import ScriptRunner
from engine.world.mapping.sector import SectorInstance
from engine.world.mapping.streaming_director import StreamingDirector
from engine.world.mapping.trigger_system import TriggerZoneSystem

if TYPE_CHECKING:
    from engine.app.project_app import ProjectApp
    from engine.world.mapping.entity_node import MapEntityNode


class MapManager:
    """Central mapping coordinator mounted on ProjectApp."""

    __slots__ = (
        "app",
        "script_runner",
        "trigger_system",
        "streaming_director",
        "prefab_manager",
        "active_sectors",
        "active_map",
        "_observer_position",
        "_notify_map_start_pending",
    )

    def __init__(self, app: ProjectApp) -> None:
        self.app = app
        self.script_runner = ScriptRunner()
        self.trigger_system = TriggerZoneSystem(app)
        self.streaming_director = StreamingDirector(self)
        self.prefab_manager = PrefabManager()
        self.active_sectors: dict[str, SectorInstance] = {}
        self.active_map: MapDef | None = None
        self._observer_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._notify_map_start_pending = False

    def set_observer_position(self, pos: tuple[float, float, float]) -> None:
        """Updates the primary observer position (player/camera) for trigger and streaming checks."""
        self._observer_position = (float(pos[0]), float(pos[1]), float(pos[2]))

    def register_sector(self, sector: SectorInstance) -> None:
        """Registers a sector instance and hooks it into streaming and triggers."""
        if sector.is_unloaded:
            sector.load(self.app)

        sector_id = sector.sector_id
        if not sector_id or not sector_id.strip():
            raise MappingSchemaError("Sector identity must be a non-empty name.")
        existing = self.active_sectors.get(sector_id)
        if existing is not None and existing is not sector:
            raise MappingSchemaError(
                f"Cannot register two Sectors with the same identity '{sector_id}'."
            )

        self.active_sectors[sector_id] = sector
        self.streaming_director.register_sector(sector)

        # If already active, register its triggers and scripts
        if sector.is_active:
            for node in sector.root_nodes:
                self._register_node_components(node)

    def _register_node_components(self, node: MapEntityNode) -> None:
        if node.entity_def.trigger is not None:
            self.trigger_system.register_trigger(node, node.entity_def.trigger)
        for script in node.scripts:
            self.script_runner.attach_script(script)
        for child in node.children:
            self._register_node_components(child)

    def load_map(self, map_source: str | Path | MapDef) -> MapDef:
        """Loads and activates a MapDef (monolithic, linear triggers, or multi-sector)."""
        self.teardown()
        self._notify_map_start_pending = True

        if isinstance(map_source, MapDef):
            self.active_map = map_source
        else:
            self.active_map = load_map_file(map_source)

        # Instantiate declared sectors
        for sector_entry in self.active_map.sectors:
            if isinstance(sector_entry, SectorDef):
                sector_inst = SectorInstance(sector_def=sector_entry, prefab_manager=self.prefab_manager)
            else:
                sector_inst = SectorInstance(file_path=sector_entry, prefab_manager=self.prefab_manager)
            self.register_sector(sector_inst)

        # Activate initial sector (or all sectors if monolithic)
        if self.active_map.streaming_mode == "monolithic":
            for sector in self.active_sectors.values():
                sector.activate(self.app)
                for node in sector.root_nodes:
                    self._register_node_components(node)
        else:
            init_target = self.active_map.initial_sector or (
                list(self.active_sectors.keys())[0] if self.active_sectors else None
            )
            if init_target:
                self.streaming_director.request_stream(init_target, mode="ACTIVATE")

        self._notify_map_start()
        return self.active_map

    def _notify_map_start(self) -> None:
        """Notify modules that the Map is authoritative (once per load)."""
        if not getattr(self, "_notify_map_start_pending", False):
            return
        self._notify_map_start_pending = False
        notify = getattr(self.app, "notify_map_start", None)
        if callable(notify):
            notify()

    def find_entity(
        self,
        target: EntityAddress | str,
    ) -> MapEntityNode | None:
        """Resolves a qualified address or a legacy unqualified local entity ID."""
        if isinstance(target, EntityAddress):
            sector = self.active_sectors.get(target.sector_id)
            if sector is None or not sector.is_active:
                return None
            return sector.find_entity(target.entity_id)

        if not isinstance(target, str):
            raise TypeError("find_entity expects EntityAddress or a local string entity ID.")

        matches: list[tuple[str, MapEntityNode]] = []
        for sector_id, sector in self.active_sectors.items():
            if not sector.is_active:
                continue
            found = sector.find_entity(target)
            if found is not None:
                matches.append((sector_id, found))

        if not matches:
            return None
        if len(matches) == 1:
            return matches[0][1]

        raise AmbiguousEntityAddressError(
            target,
            tuple(sorted(sector_id for sector_id, _node in matches)),
        )

    def signal_entity(
        self,
        target: EntityAddress | str,
        signal: str,
        payload: Any = None,
    ) -> int:
        """Delivers a named signal to scripts attached to a qualified or unique target."""
        return self.script_runner.signal_entity(target, signal, payload)

    def on_fixed_update(self, dt: float) -> None:
        """Fixed simulation step: updates kinematic scripts, triggers, and streaming."""
        # 1. Update attached kinematic and behavioral scripts
        self.script_runner.on_fixed_update(dt)

        # 2. Evaluate trigger zones against observer position
        self.trigger_system.on_fixed_update(self._observer_position)

        # 3. Process queued staged sector activations
        self.streaming_director.on_fixed_update(dt)

    def teardown(self) -> None:
        """Cleans up all active sectors, scripts, triggers, and streaming state."""
        # Let modules release Map-bounded runtime state before Sectors vanish.
        notify = getattr(self.app, "notify_map_end", None)
        if callable(notify):
            notify()
        self.streaming_director.clear()
        for sector in self.active_sectors.values():
            sector.unload(self.app)
        self.active_sectors.clear()
        self.script_runner.clear()
        self.trigger_system.clear()
        self.active_map = None
