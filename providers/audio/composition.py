"""Explicit default composition for the bundled Audio provider."""


def create_default_audio_device():
    from providers.audio.pygame.device import PygameAudioDevice

    return PygameAudioDevice()
