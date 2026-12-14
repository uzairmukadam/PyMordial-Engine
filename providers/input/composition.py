"""Explicit default composition for the bundled Input provider."""


def create_default_input_device():
    from providers.input.pygame.device import PygameInputDevice

    return PygameInputDevice()
