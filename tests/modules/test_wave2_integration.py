from pymordial_gameplay import (
    CharacterState,
    Interactable,
    InteractionContext,
)
from pymordial_animation import (
    Skeleton,
    SkeletonBone,
    BoneTransform,
    Pose,
    AnimationStateMachine,
    AnimationTransition,
)
from pymordial_ui import Container, Button, UIFocus
from pymordial_developer import DeveloperModule
from engine import Application, AppConfig


def test_character_state_to_animation_parameters():
    character = CharacterState(
        grounded=True,
        velocity=(3.0, 0.0, 0.0),
    )
    machine = AnimationStateMachine("idle")
    machine.add_transition(
        "idle",
        AnimationTransition(
            "locomotion",
            condition=lambda parameters: parameters["planar_speed"] > 1.0,
        ),
    )
    planar_speed = sum(v*v for v in character.velocity[:2]) ** 0.5
    assert machine.update({"planar_speed": planar_speed}) == "locomotion"


def test_input_actions_style_navigation_to_ui():
    root = Container("root")
    root.add(Button("first", "First"))
    root.add(Button("second", "Second"))
    focus = UIFocus(root)
    assert focus.accept() is None
    assert focus.next().element_id == "second"


def test_interaction_context_and_debug_snapshot():
    called = []
    interactable = Interactable(
        "checkpoint",
        on_interact=lambda context: called.append(context.actor),
    )
    interactable.interact(InteractionContext("player", "checkpoint"))
    app = Application(AppConfig(name="wave2"))
    developer = DeveloperModule(app)
    developer.register("character", lambda: {"speed": 3.0})
    developer.register("animation", lambda: {"state": "locomotion"})
    snapshot = developer.snapshot()
    assert called == ["player"]
    assert snapshot.character["speed"] == 3.0
    assert snapshot.custom["animation"]["state"] == "locomotion"
