"""Audio backends (NC-4B).

The pygame mixer backend is the default production audio backend.
"""

from engine.audio.backend.pygame import PygameAudioDevice

__all__ = ["PygameAudioDevice"]
