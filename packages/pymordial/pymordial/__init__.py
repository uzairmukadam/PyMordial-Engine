"""Standard PyMordial distribution bootstrap."""

from engine.runtime.composition import set_default_device_factory


def _create_physics_device(*, reference=False):
    if reference:
        from pymordial_physics_reference import PurePhysicsBackend

        return PurePhysicsBackend()

    from pymordial_physics_rapier import RapierPhysicsBackend

    return RapierPhysicsBackend()


def _create_input_device():
    from pymordial_input_pygame import PygameInputDevice

    return PygameInputDevice()


def _create_audio_device():
    from pymordial_audio_pygame import PygameAudioDevice

    return PygameAudioDevice()


def _create_graphics_device(*, width=1280, height=720, headless=False, presenter=None):
    from pymordial_graphics_opengl import OpenGLBackend

    return OpenGLBackend(width=width, height=height, headless=headless, presenter=presenter)


def install_standard_providers() -> None:
    set_default_device_factory("physics", _create_physics_device)
    set_default_device_factory("input", _create_input_device)
    set_default_device_factory("audio", _create_audio_device)
    set_default_device_factory("graphics", _create_graphics_device)


install_standard_providers()

from engine import *  # noqa: F403
