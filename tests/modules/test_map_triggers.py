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
