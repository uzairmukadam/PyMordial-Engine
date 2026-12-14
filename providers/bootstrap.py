"""Standard-distribution provider composition."""

from engine.runtime.composition import set_default_device_factory


def create_physics_device(*, reference: bool = False):
    if reference:
        from providers.physics.reference.device import PurePhysicsBackend

        return PurePhysicsBackend()

    from providers.physics.rapier.device import RapierPhysicsBackend

    return RapierPhysicsBackend()


def create_input_device():
    from providers.input.pygame.device import PygameInputDevice

    return PygameInputDevice()


def create_audio_device():
    from providers.audio.pygame.device import PygameAudioDevice

    return PygameAudioDevice()


def create_graphics_device(*, width=1280, height=720, headless=False):
    from providers.graphics.opengl.device import OpenGLBackend

    return OpenGLBackend(width=width, height=height, headless=headless)


def install_standard_providers() -> None:
    set_default_device_factory("physics", create_physics_device)
    set_default_device_factory("input", create_input_device)
    set_default_device_factory("audio", create_audio_device)
    set_default_device_factory("graphics", create_graphics_device)
