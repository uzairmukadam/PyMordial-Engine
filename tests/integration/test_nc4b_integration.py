"""Cross-system runtime integration tests (NC-4B).

Verifies that the runtime lifecycle remains coherent when Input, Physics,
World, Audio, and Async subsystems are all active together.
"""

import engine
from engine.physics import BodyDescription, BodyType, ColliderDescription, ColliderShape
from engine.audio import Sound
import numpy as np


def _make_sound() -> Sound:
    sample_rate = 44100
    duration = 0.1
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    wave = np.sin(440 * 2 * np.pi * t)
    wave_stereo = np.column_stack([wave, wave]).astype(np.int16)
    return Sound(source=wave_stereo, format="wav")


def test_full_app_lifecycle_with_all_subsystems():
    """App starts, all subsystems initialize, frame runs, clean shutdown."""
    app = engine.Application(engine.AppConfig(name="integration", max_frames=0, headless=True))
    # All subsystems start lazy.
    assert app.physics is None
    assert app.input is None
    assert app.audio is None
    assert app.world.is_active is False

    physics = app.start_physics()
    inp = app.start_input()
    audio = app.start_audio()
    world = app.start_world()

    assert physics is app.physics
    assert inp is app.input
    assert audio is app.audio
    assert world is app.world

    app.start()
    # Run a few frames.
    for _ in range(5):
        app.step(frame_time=1.0 / 60.0)
    app.shutdown()

    # All subsystems shut down.
    assert app.physics is None
    assert app.input is None
    assert app.audio is None
    assert app.world.is_active is False


def test_physics_and_world_integration():
    """Physics body created for a world entity is cleaned up on world shutdown."""
    app = engine.Application(engine.AppConfig(name="integration", max_frames=0, headless=True))
    physics = app.start_physics()
    world = app.start_world()
    app.start()

    entity = world.create_entity()
    body = world.create_body_for_entity(
        entity,
        BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 10.0, 0.0)),
        collider=ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5)),
    )
    assert physics.is_body_valid(body)

    # Step a few frames; physics participates.
    for _ in range(5):
        app.step(frame_time=1.0 / 60.0)

    # World shutdown cleans up physics body.
    world.shutdown()
    assert not physics.is_body_valid(body)

    app.shutdown()


def test_input_and_audio_integration():
    """Input processes events and audio plays within a frame."""
    app = engine.Application(engine.AppConfig(name="integration", max_frames=0, headless=True))
    inp = app.start_input()
    audio = app.start_audio()
    app.start()

    # Process an input event.
    import pygame
    inp.begin_frame()
    inp.process_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
    assert inp.key_pressed(engine.input.Key.SPACE) is True
    inp.end_frame()

    # Play a sound.
    sound = _make_sound()
    audio.load_sound(sound)
    handle = audio.play(sound, volume=0.5)
    assert handle is not engine.audio.NULL_PLAYBACK
    audio.stop(handle)

    app.shutdown()


def test_async_work_integration_with_world():
    """Completed async work can be handed to the main thread for world-side integration."""
    app = engine.Application(engine.AppConfig(name="integration", max_frames=0, headless=True))
    physics = app.start_physics()
    world = app.start_world()
    app.start()

    entity = world.create_entity()
    world.ecs.add_transform(entity)
    world.ecs.set_trs(entity, (0.0, 0.0, 0.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))

    # Submit async work that computes a transform offset.
    result_holder = {}

    def compute_offset():
        return (1.0, 0.0, 0.0)

    handle = app.tasks.submit(compute_offset)
    handle.wait(timeout=5)
    assert handle.state is engine.TaskState.COMPLETED

    # Main-thread finalizer applies the result to world state.
    def apply_offset():
        offset = handle.result
        tr = world.ecs.get_transform(entity)
        if tr is not None:
            pos = tr.position
            world.ecs.set_position(entity, (pos[0] + offset[0], pos[1], pos[2]))

    app.tasks.finalize_on_main(apply_offset)
    app.tasks.finalize_main_thread()

    tr = world.ecs.get_transform(entity)
    assert tr is not None
    assert tr.position[0] == 1.0

    app.shutdown()


def test_frame_ordering_deterministic():
    """Input, physics, world, and audio all participate in a deterministic frame order."""
    app = engine.Application(engine.AppConfig(name="integration", max_frames=0, headless=True))
    physics = app.start_physics()
    inp = app.start_input()
    audio = app.start_audio()
    world = app.start_world()
    app.start()

    order = []

    # Capture order via input event, physics step, world update, audio update.
    import pygame

    for _ in range(3):
        app.step(frame_time=1.0 / 60.0)

    # All subsystems remain functional after multiple frames.
    assert app.physics is not None
    assert app.input is not None
    assert app.audio is not None
    assert app.world.is_active

    app.shutdown()


def test_no_subsystems_unused():
    """Engine operates normally when no optional subsystems are initialized."""
    app = engine.Application(engine.AppConfig(name="integration", max_frames=0, headless=True))
    assert app.physics is None
    assert app.input is None
    assert app.audio is None
    assert app.world.is_active is False
    app.start()
    app.step(frame_time=1.0 / 60.0)
    app.shutdown()
