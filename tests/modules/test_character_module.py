"""Tests for the first-party Character module."""

import engine
from pymordial_character import CharacterController, CharacterModule, CharacterSettings


class _FakeActions:
    def __init__(self, move=(0.0, 0.0), jump=False, sprint=False):
        self.move = move
        self.jump = jump
        self.sprint = sprint

    def axis2d(self, name):
        return self.move if name == "move" else (0.0, 0.0)

    def pressed(self, name):
        return bool(self.jump) if name == "jump" else False

    def held(self, name):
        if name == "sprint":
            return bool(self.sprint)
        return False


def _make_app_with_ground():
    app = engine.Application(engine.AppConfig(name="character-test", headless=True))
    app.start_physics()
    app.start_world()
    ground = app.world.create_entity()
    app.ecs.add_transform(ground)
    app.world.create_body_for_entity(
        ground,
        engine.BodyDescription(
            body_type=engine.BodyType.STATIC, position=(0.0, -0.5, 0.0)
        ),
        engine.ColliderDescription(
            shape=engine.ColliderShape.BOX, dimensions=(20.0, 0.5, 20.0)
        ),
    )
    return app


def _simulate(app, character, steps):
    for _ in range(steps):
        character.update(app, 1.0 / 60.0)
        app.physics.step(1.0 / 60.0)


def test_character_spawns_capsule_and_grounds():
    app = _make_app_with_ground()
    try:
        character = CharacterController(CharacterSettings())
        entity = character.spawn(app, position=(0.0, 1.0, 0.0))
        assert app.ecs.is_alive(entity)
        assert app.ecs.has_component(entity, engine.PhysicsBody)
        _simulate(app, character, 10)
        assert character.grounded is True
        assert abs(character.position(app)[1] - 0.9) < 0.15
    finally:
        app.shutdown()


def test_character_moves_relative_to_camera_yaw():
    app = _make_app_with_ground()
    try:
        character = CharacterController(CharacterSettings())
        character.spawn(app, position=(0.0, 1.0, 0.0))
        _simulate(app, character, 5)  # settle & become grounded
        start = character.position(app)
        character.set_actions(_FakeActions(move=(0.0, 1.0)))  # forward
        _simulate(app, character, 30)
        end = character.position(app)
        # Yaw 0 forward is -Z.
        assert end[2] < start[2] - 0.5
        assert abs(end[0] - start[0]) < 0.1

        # Rotate camera yaw 90 degrees: forward becomes +X.
        character.set_camera_yaw_resolver(lambda: 1.5707963)
        before = character.position(app)
        _simulate(app, character, 30)
        after = character.position(app)
        assert after[0] > before[0] + 0.3
    finally:
        app.shutdown()


def test_character_jump_sets_upward_velocity():
    app = _make_app_with_ground()
    try:
        character = CharacterController(CharacterSettings(jump_speed=7.0))
        character.spawn(app, position=(0.0, 1.0, 0.0))
        _simulate(app, character, 5)
        assert character.grounded is True
        character.set_actions(_FakeActions(jump=True))
        character.update(app, 1.0 / 60.0)
        velocity = app.physics.get_body_linear_velocity(character.body)
        assert velocity is not None
        assert velocity[1] > 3.0
        assert character.grounded is False
    finally:
        app.shutdown()


def test_character_does_not_sink_when_pressed_against_wall():
    app = _make_app_with_ground()
    try:
        wall = app.world.create_entity()
        app.ecs.add_transform(wall)
        app.world.create_body_for_entity(
            wall,
            engine.BodyDescription(
                body_type=engine.BodyType.STATIC, position=(0.0, 1.0, -2.0)
            ),
            engine.ColliderDescription(
                shape=engine.ColliderShape.BOX, dimensions=(4.0, 1.0, 0.5)
            ),
        )
        character = CharacterController(CharacterSettings())
        character.spawn(app, position=(0.0, 1.0, 0.0))
        _simulate(app, character, 5)
        character.set_actions(_FakeActions(move=(0.0, 1.0)))
        _simulate(app, character, 600)
        y = character.position(app)[1]
        assert y > 0.8, f"capsule sank into the floor (y={y:.3f})"
        assert y < 1.15
    finally:
        app.shutdown()


def test_character_module_attaches_to_input_actions():
    app = _make_app_with_ground()
    try:
        app.start_input()
        from pymordial_input_actions import InputActionsModule

        actions_module = InputActionsModule()
        character_module = CharacterModule()
        character = CharacterController(CharacterSettings())
        character.spawn(app, position=(0.0, 1.0, 0.0))
        character_module.add_character(character)
        app.add_module_instance(actions_module)
        app.add_module_instance(character_module)
        app.start()
        try:
            assert character.actions is actions_module.actions
            app.step(frame_time=1.0 / 60.0)
        finally:
            pass
    finally:
        app.shutdown()
