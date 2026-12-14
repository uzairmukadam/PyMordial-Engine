"""Explicit default composition for the bundled Graphics provider."""


def create_default_graphics_device(width=1280, height=720, headless=False):
    from providers.graphics.opengl.device import OpenGLBackend

    return OpenGLBackend(width=width, height=height, headless=headless)
