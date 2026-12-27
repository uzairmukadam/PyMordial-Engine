import pytest
import subprocess
import sys

import engine
from engine.audio.device import AudioDevice
from engine.graphics.device import GraphicsDevice
from engine.graphics.types import GraphicsCapabilities
from engine.input.device import InputDevice
from pymordial_physics_reference import PurePhysicsBackend


def test_application_world_share_authoritative_ecs():
    app = engine.Application(engine.AppConfig(name="cbm1"))
    app.start_world()

    assert app.world.ecs is app.ecs

    entity = app.world.create_entity()
    app.ecs.add_transform(entity)
    app.ecs.set_position(entity, (1.0, 2.0, 3.0))

    assert app.ecs.is_alive(entity)
    assert app.world.is_alive(entity)
    assert tuple(app.ecs.get_transform(entity).position) == (1.0, 2.0, 3.0)

    app.shutdown()
    assert app.ecs.active_count == 0


def test_world_physics_sync_uses_application_ecs():
    app = engine.Application(engine.AppConfig(name="cbm1"))
    app.start_world()
    app.start()
    physics = app.start_physics(device=PurePhysicsBackend())

    entity = app.world.create_entity()
    app.ecs.add_transform(entity)
    app.ecs.set_trs(entity, (0.0, 5.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    body = app.world.create_body_for_entity(
        entity,
        engine.BodyDescription(body_type=engine.BodyType.DYNAMIC, position=(0.0, 5.0, 0.0)),
    )

    assert app.physics_sync is not None
    assert app.physics_sync.has(entity)
    app.step(frame_time=1.0 / 60.0)
    assert physics.is_body_valid(body)
    assert app.ecs.is_alive(entity)

    app.shutdown()
    assert not physics.is_body_valid(body)


def test_application_ecs_has_no_state_leak_between_instances():
    first = engine.Application(engine.AppConfig(name="first"))
    first.start_world()
    first_entity = first.world.create_entity()
    first.shutdown()

    second = engine.Application(engine.AppConfig(name="second"))
    second.start_world()

    assert second.world.ecs is second.ecs
    assert not second.ecs.is_alive(first_entity)
    assert second.ecs.active_count == 0
    second.shutdown()


class _InjectedInput(InputDevice):
    def __init__(self):
        self.started = 0
        self.shutdown_count = 0
        self.events = []

    def start(self):
        self.started += 1

    def shutdown(self):
        self.shutdown_count += 1

    def begin_frame(self):
        return None

    def end_frame(self):
        return None

    def poll_events(self):
        return tuple(self.events)


def test_injected_input_is_used_without_engine_loop_polling():
    device = _InjectedInput()
    app = engine.Application(engine.AppConfig(name="cbm1"))
    inp = app.start_input(device=device)

    assert inp.device is device
    inp.begin_frame()
    assert inp.poll_events() == ()
    inp.end_frame()

    app.shutdown()
    assert device.shutdown_count == 1


class _InjectedAudio(AudioDevice):
    def __init__(self):
        self.started = 0
        self.shutdown_count = 0

    def start(self):
        self.started += 1

    def shutdown(self):
        self.shutdown_count += 1

    def is_started(self):
        return self.started > 0


def test_injected_audio_is_used():
    device = _InjectedAudio()
    app = engine.Application(engine.AppConfig(name="cbm1"))
    audio = app.start_audio(device=device)

    assert audio.device is device
    app.shutdown()
    assert device.shutdown_count == 1


class _InjectedGraphics(GraphicsDevice):
    def __init__(self):
        self.shutdown_count = 0

    def capabilities(self):
        return GraphicsCapabilities(
            backend="injected",
            compute=False,
            instancing=True,
            indirect_draw=False,
            max_texture_size=1,
            headless=True,
        )

    def shutdown(self):
        self.shutdown_count += 1


def test_injected_graphics_is_used():
    device = _InjectedGraphics()
    app = engine.Application(engine.AppConfig(name="cbm1"))
    graphics = app.start_graphics(device=device)

    assert graphics.device is device
    app.shutdown()
    assert device.shutdown_count == 1


def test_invalid_injected_devices_fail_explicitly():
    with pytest.raises(TypeError):
        engine.Physics(device=object())
    with pytest.raises(TypeError):
        engine.Input(device=object())
    with pytest.raises(TypeError):
        engine.Audio(device=object())
    with pytest.raises(TypeError):
        engine.Graphics(device=object())


def test_importing_core_does_not_load_provider_packages():
    code = (
        "import sys\n"
        "import engine\n"
        "import engine.physics\n"
        "import engine.input\n"
        "import engine.audio\n"
        "import engine.graphics\n"
        "assert not any(name.startswith('pymordial_provider') for name in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_unconfigured_core_subsystems_fail_explicitly():
    from engine.runtime.composition import clear_default_device_factories

    clear_default_device_factories()
    try:
        app = engine.Application(engine.AppConfig(name="cbm3"))
        # Graphics and Input are now Core built-ins: they resolve without a
        # provider factory.
        gfx = app.start_graphics(headless=True)
        assert isinstance(gfx.device, GraphicsDevice)
        app.start_input()
        with pytest.raises(RuntimeError, match="No default provider"):
            app.start_audio()
        with pytest.raises(RuntimeError, match="No default provider"):
            app.start_physics()
        app.shutdown()
    finally:
        import pymordial

        pymordial.install_standard_providers()
