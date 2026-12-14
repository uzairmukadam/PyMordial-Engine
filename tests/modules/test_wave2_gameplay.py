from pymordial_gameplay import (
    Interactable, InteractionContext, TriggerVolume,
    Timer, Cooldown, SimpleStateMachine,
)


def test_interactable_availability_activation():
    called = []
    interactable = Interactable(
        "door",
        prompt="Open",
        available=lambda ctx: ctx.actor == "player",
        on_interact=lambda ctx: called.append(ctx.target),
    )
    context = InteractionContext("player", "door")
    assert interactable.can_interact(context)
    interactable.interact(context)
    assert called == ["door"]
    interactable.set_enabled(False)
    assert not interactable.can_interact(context)


def test_trigger_enter_exit_stay_and_filter():
    trigger = TriggerVolume("zone", filter=lambda entity: getattr(entity, "tag", "") == "actor")

    class Entity:
        def __init__(self, index, tag):
            self.index = index
            self.tag = tag

    actor = Entity(7, "actor")
    assert trigger.enter(actor)
    assert not trigger.enter(actor)
    assert trigger.stay() == (7,)
    assert trigger.exit(actor)
    assert not trigger.exit(actor)


def test_timer_completion_repeat_and_cooldown():
    timer = Timer(1.0)
    timer.start()
    assert not timer.update(0.25)
    assert timer.update(0.75)
    assert timer.remaining == 0.0

    repeating = Timer(0.5, repeat=True)
    repeating.start()
    assert repeating.update(1.25)
    assert 0.0 <= repeating.remaining <= 0.5

    cooldown = Cooldown(2.0)
    assert cooldown.trigger()
    assert not cooldown.trigger()
    cooldown.update(1.0)
    assert 0.0 < cooldown.progress < 1.0
    cooldown.update(1.0)
    assert cooldown.ready


def test_simple_state_machine_callbacks():
    states = []
    machine = SimpleStateMachine("idle")
    machine.add_transition("idle", "move", "walk")
    machine.add_transition("walk", "stop", "idle")
    machine.set_exit("idle", lambda: states.append("exit_idle"))
    machine.set_enter("walk", lambda: states.append("enter_walk"))
    assert machine.transition("move") == "idle"
    assert machine.current == "walk"
    assert states == ["exit_idle", "enter_walk"]
