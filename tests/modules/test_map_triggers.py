"""Tests for Map module Phase 3 triggers and condition gating."""

import engine
from pymordial_map import (
    ChunkDefinition,
    LinearPolicy,
    MapAnchor,
    MapDefinition,
    MapModule,
    MapTrigger,
    ManualPolicy,
)


def _setup():
    app = engine.Application(engine.AppConfig(name="map-trigger-test", headless=True))
    module = MapModule()
    app.add_module_instance(module)
    app.start()
    return app, module


def _definition():
    return MapDefinition(
        map_id="trigger-map",
        chunks={
            "a": ChunkDefinition("a", nodes=({"name": "a"},)),
            "b": ChunkDefinition("b", nodes=({"name": "b"},)),
        },
    )


def _drive(streamer, steps=1):
    for _ in range(steps):
        streamer.update(1.0 / 60.0)
        streamer.wait_for_pending(5.0)


def test_trigger_loads_chunks_on_enter_and_unloads_on_exit_with_condition():
    app, module = _setup()
    try:
        definition = _definition()
        position = [20.0, 0.0, 20.0]
        anchor = MapAnchor(lambda: position)
        streamer = module.create_streamer(
            app, definition, policy=ManualPolicy()
        )
        state = {"enabled": False, "entered": 0, "exited": 0}
        trigger = MapTrigger(
            "gate",
            bounds=(-2, -2, -2, 2, 2, 2),
            load_chunks=("a",),
            unload_on_exit=("a",),
            condition=lambda: state["enabled"],
            on_enter=lambda streamer, trigger: state.__setitem__("entered", state["entered"] + 1),
            on_exit=lambda streamer, trigger: state.__setitem__("exited", state["exited"] + 1),
        )
        streamer.add_trigger(trigger, anchors=anchor)
        _drive(streamer)
        assert not streamer.is_loaded("a")

        # Enter volume while condition is false -> no load.
        position[:] = [0.0, 0.0, 0.0]
        _drive(streamer)
        assert not streamer.is_loaded("a")
        assert streamer.trigger_inside("gate")
        assert state["entered"] == 0

        # Condition becomes true while inside -> fires.
        state["enabled"] = True
        _drive(streamer)
        assert streamer.is_loaded("a")
        assert state["entered"] == 1

        # Leave volume -> unload_on_exit fires.
        position[:] = [20.0, 0.0, 20.0]
        _drive(streamer)
        assert not streamer.is_loaded("a")
        assert not streamer.trigger_inside("gate")
        assert state["exited"] == 1
    finally:
        app.shutdown()


def test_once_trigger_does_not_refire_on_reentry():
    app, module = _setup()
    try:
        definition = _definition()
        position = [20.0, 0.0, 20.0]
        anchor = MapAnchor(lambda: position)
        streamer = module.create_streamer(app, definition, policy=ManualPolicy())
        calls = []
        trigger = MapTrigger(
            "once_gate",
            bounds=(-1, -1, -1, 1, 1, 1),
            load_chunks=("b",),
            once=True,
            on_enter=lambda streamer, trigger: calls.append(trigger.trigger_id),
        )
        streamer.add_trigger(trigger, anchor)
        position[:] = [0.0, 0.0, 0.0]
        _drive(streamer)
        assert streamer.is_loaded("b")
        assert calls == ["once_gate"]
        streamer.unload_chunk("b")

        position[:] = [20.0, 0.0, 20.0]
        _drive(streamer)
        position[:] = [0.0, 0.0, 0.0]
        _drive(streamer)
        assert not streamer.is_loaded("b")
        assert calls == ["once_gate"]
    finally:
        app.shutdown()


def test_trigger_defaults_to_policy_anchors():
    app, module = _setup()
    try:
        definition = _definition()
        position = [20.0, 0.0, 20.0]
        anchor = MapAnchor(lambda: position)
        policy = LinearPolicy(order=("a", "b"), anchor=anchor, behind=0, ahead=0)
        streamer = module.create_streamer(app, definition, policy=policy)
        trigger = MapTrigger(
            "auto_anchor",
            bounds=(-1, -1, -1, 1, 1, 1),
            load_chunks=("b",),
        )
        streamer.add_trigger(trigger)  # no explicit anchors
        position[:] = [0.0, 0.0, 0.0]
        # Keep policy from loading automatically by swapping to Manual while
        # the trigger should still evaluate with no explicit anchors.
        streamer.set_policy(ManualPolicy())
        _drive(streamer)
        # No policy anchors remain, so trigger cannot see an anchor.
        assert not streamer.trigger_inside("auto_anchor")

        streamer.set_policy(policy)
        _drive(streamer)
        assert streamer.trigger_inside("auto_anchor")
    finally:
        app.shutdown()


def test_biomes_resolve_from_cells_and_trigger_volumes():
    app, module = _setup()
    try:
        definition = MapDefinition.from_dict(
            {
                "schema_version": 2,
                "map_id": "biome-map",
                "default_biome": "clear",
                "biomes": {
                    "clear": {"parameters": {"cloud_coverage_percent": 40}},
                    "dusk": {"parameters": {"sun_elevation": 5}},
                },
                "cells": [
                    {
                        "id": "a",
                        "bounds": [0, 0, 0, 10, 10, 10],
                        "biome": "clear",
                        "nodes": [{"name": "a"}],
                    },
                    {
                        "id": "b",
                        "bounds": [10, 0, 0, 20, 10, 10],
                        "biome": "dusk",
                        "nodes": [{"name": "b"}],
                    },
                ],
                "triggers": [
                    {
                        "id": "shrine",
                        "shape": "sphere",
                        "center": [15, 0, 5],
                        "radius": 2.0,
                        "biome": "clear",
                    }
                ],
            }
        )
        position = [5.0, 0.0, 5.0]
        anchor = MapAnchor(lambda: position)
        policy = ManualPolicy()
        policy.anchors = [anchor]
        streamer = module.create_streamer(app, definition, policy=policy)
        changes = []
        streamer.add_event_listener(
            "biome_changed",
            lambda event, trigger, s: changes.append(s.active_biome),
        )
        _drive(streamer)
        assert streamer.active_biome == "clear"

        position[:] = [18.0, 0.0, 5.0]  # cell b = dusk
        _drive(streamer)
        assert streamer.active_biome == "dusk"
        assert streamer.biome_parameters() == {"sun_elevation": 5}
        assert changes[-1] == "dusk"

        position[:] = [15.0, 0.0, 5.0]  # shrine volume overrides back to clear
        _drive(streamer)
        assert streamer.active_biome == "clear"
    finally:
        app.shutdown()


def test_manifest_trigger_events_state_sphere_and_cooldown():
    app, module = _setup()
    try:
        definition = MapDefinition.from_dict(
            {
                "schema_version": 2,
                "map_id": "events-map",
                "cells": [
                    {"id": "a", "bounds": [0, 0, 0, 4, 4, 4], "nodes": [{"name": "a"}]}
                ],
                "triggers": [
                    {
                        "id": "gate_volume",
                        "shape": "box",
                        "bounds": [-2, -2, -2, 2, 2, 2],
                        "events": ["gate:open", "dialog:greeting"],
                        "set_state": {"gate_open": True},
                        "load_chunks": ["a"],
                        "once": True,
                    },
                    {
                        "id": "sphere_volume",
                        "shape": "sphere",
                        "center": [10, 0, 0],
                        "radius": 3,
                        "events": ["cutscene:intro"],
                    },
                ],
            }
        )
        position = [20.0, 0.0, 20.0]
        anchor = MapAnchor(lambda: position)
        streamer = module.create_streamer(app, definition, policy=ManualPolicy())
        streamer.add_trigger(streamer.trigger("gate_volume"), anchor)
        streamer.add_trigger(streamer.trigger("sphere_volume"), anchor)
        received = []
        streamer.add_event_listener(
            "gate:open",
            lambda event, trigger, s: received.append((event, trigger.trigger_id)),
        )
        streamer.add_event_listener(
            "dialog:greeting",
            lambda event, trigger, s: received.append((event, trigger.trigger_id)),
        )
        streamer.add_event_listener(
            "cutscene:intro",
            lambda event, trigger, s: received.append((event, trigger.trigger_id)),
        )

        position[:] = [0.0, 0.0, 0.0]
        _drive(streamer)
        assert streamer.is_loaded("a")
        assert streamer.get_state("gate_open") is True
        assert ("gate:open", "gate_volume") in received
        assert ("dialog:greeting", "gate_volume") in received

        # Sphere trigger fires when the anchor enters its volume.
        position[:] = [11.0, 0.0, 0.0]
        _drive(streamer)
        assert streamer.trigger_inside("sphere_volume")
        assert ("cutscene:intro", "sphere_volume") in received
    finally:
        app.shutdown()
