"""Audio Core (NC-4B).

High-level Audio API plus a backend-neutral AudioDevice contract. The pygame
mixer backend lives in engine.audio.backend.pygame and is private to the
backend boundary.

Audio owns audio playback resources. Application owns Audio and wires it into
the frame loop. Audio is optional and lazy: app.start_audio() initializes it
only when needed.
"""

from engine.audio.backend.pygame import PygameAudioDevice
from engine.audio.device import AudioDevice, AudioDeviceError
from engine.audio.audio import Audio
from engine.audio.types import (
    ListenerState,
    NULL_PLAYBACK,
    NULL_SOUND,
    PlaybackHandle,
    Sound,
)

__all__ = [
    # device
    "AudioDevice",
    "AudioDeviceError",
    # high-level
    "Audio",
    # backend
    "PygameAudioDevice",
    # types
    "ListenerState",
    "NULL_PLAYBACK",
    "NULL_SOUND",
    "PlaybackHandle",
    "Sound",
]
