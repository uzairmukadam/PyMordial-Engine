"""Pygame audio backend (NC-4B).

Translates PyMordial audio concepts into pygame.mixer operations. All pygame
mixer objects remain private to this module; higher layers hold an
AudioDevice and opaque PyMordial handles only.
"""

from __future__ import annotations

import io
from typing import Optional

import pygame

from engine.audio.device import AudioDevice, AudioDeviceError
from engine.audio.types import (
    ListenerState,
    NULL_PLAYBACK,
    PlaybackHandle,
    Sound,
)


class PygameAudioDevice(AudioDevice):
    """Pygame.mixer-based audio device."""

    __slots__ = (
        "_started",
        "_sounds",
        "_channels",
        "_next_channel_id",
        "_listener",
        "_channels_used",
    )

    def __init__(self) -> None:
        self._started = False
        # sound id -> pygame.mixer.Sound
        self._sounds: dict[int, pygame.mixer.Sound] = {}
        # channel id -> (pygame.mixer.Channel, sound id, generation)
        self._channels: dict[int, tuple[pygame.mixer.Channel, int, int]] = {}
        self._next_channel_id = 0
        self._listener = ListenerState()
        self._channels_used = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._started:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            self._started = True
        except Exception as exc:
            raise AudioDeviceError(f"Failed to initialize audio backend: {exc}") from exc

    def shutdown(self) -> None:
        if not self._started:
            return
        self.stop_all()
        self._sounds.clear()
        self._channels.clear()
        self._next_channel_id = 0
        self._channels_used = 0
        self._started = False

    def is_started(self) -> bool:
        return self._started

    # ------------------------------------------------------------------ sounds
    def load_sound(self, sound: Sound) -> None:
        if not self._started:
            raise AudioDeviceError("Audio device is not started")
        try:
            source = sound.source
            if isinstance(source, bytes):
                data = io.BytesIO(source)
                snd = pygame.mixer.Sound(data)
            else:
                # Assume a numpy array of int16 samples.
                import numpy as np

                arr = np.asarray(source, dtype=np.int16)
                if arr.ndim == 1:
                    arr = np.column_stack([arr, arr])
                snd = pygame.mixer.Sound(arr)
        except Exception as exc:
            raise AudioDeviceError(f"Failed to load sound: {exc}") from exc
        sid = id(sound)
        self._sounds[sid] = snd

    def unload_sound(self, sound: Sound) -> None:
        sid = id(sound)
        snd = self._sounds.pop(sid, None)
        if snd is None:
            return
        # Stop any channels using this sound.
        for ch_id in list(self._channels.keys()):
            ch, snd_id, _gen = self._channels[ch_id]
            if snd_id == sid:
                self.stop(PlaybackHandle(id=ch_id, generation=0))

    # ------------------------------------------------------------------ playback
    def play(
        self,
        sound: Sound,
        *,
        volume: float = 1.0,
        looping: bool = False,
        position: Optional[tuple[float, float, float]] = None,
    ) -> PlaybackHandle:
        if not self._started:
            return NULL_PLAYBACK
        sid = id(sound)
        snd = self._sounds.get(sid)
        if snd is None:
            return NULL_PLAYBACK
        try:
            ch = snd.play(loops=-1 if looping else 0)
        except Exception:
            return NULL_PLAYBACK
        if ch is None:
            return NULL_PLAYBACK
        ch.set_volume(max(0.0, min(1.0, volume)))
        cid = self._next_channel_id
        self._next_channel_id += 1
        self._channels[cid] = (ch, sid, 0)
        self._channels_used += 1
        return PlaybackHandle(id=cid, generation=0)

    def stop(self, handle: PlaybackHandle) -> None:
        if not self._started or handle.is_null:
            return
        entry = self._channels.get(handle.id)
        if entry is None:
            return
        ch, _sid, _gen = entry
        ch.stop()
        self._channels.pop(handle.id, None)

    def pause(self, handle: PlaybackHandle) -> None:
        if not self._started or handle.is_null:
            return
        entry = self._channels.get(handle.id)
        if entry is None:
            return
        ch, _sid, _gen = entry
        ch.pause()

    def resume(self, handle: PlaybackHandle) -> None:
        if not self._started or handle.is_null:
            return
        entry = self._channels.get(handle.id)
        if entry is None:
            return
        ch, _sid, _gen = entry
        ch.unpause()

    def is_playing(self, handle: PlaybackHandle) -> bool:
        if not self._started or handle.is_null:
            return False
        entry = self._channels.get(handle.id)
        if entry is None:
            return False
        ch, _sid, _gen = entry
        return ch.get_busy()

    # ------------------------------------------------------------------ properties
    def set_volume(self, handle: PlaybackHandle, volume: float) -> None:
        if not self._started or handle.is_null:
            return
        entry = self._channels.get(handle.id)
        if entry is None:
            return
        ch, _sid, _gen = entry
        ch.set_volume(max(0.0, min(1.0, volume)))

    def get_volume(self, handle: PlaybackHandle) -> float:
        if not self._started or handle.is_null:
            return 0.0
        entry = self._channels.get(handle.id)
        if entry is None:
            return 0.0
        ch, _sid, _gen = entry
        return ch.get_volume()

    def set_looping(self, handle: PlaybackHandle, looping: bool) -> None:
        if not self._started or handle.is_null:
            return
        entry = self._channels.get(handle.id)
        if entry is None:
            return
        ch, _sid, _gen = entry
        # pygame does not support toggling looping on a playing channel.
        # Replay the sound with the new looping setting.
        sid = entry[1]
        snd = self._sounds.get(sid)
        if snd is None:
            return
        ch.stop()
        ch.play(snd, loops=-1 if looping else 0)
        ch.set_volume(ch.get_volume())

    # ------------------------------------------------------------------ listener
    def set_listener(self, state: ListenerState) -> None:
        self._listener = state

    def get_listener(self) -> ListenerState:
        return self._listener

    # ------------------------------------------------------------------ frame
    def update(self, dt: float) -> None:
        if not self._started:
            return
        # Recycle finished channels.
        finished = [cid for cid, (ch, _sid, _gen) in self._channels.items() if not ch.get_busy()]
        for cid in finished:
            self._channels.pop(cid, None)

    def stop_all(self) -> None:
        if not self._started:
            return
        for ch, _sid, _gen in list(self._channels.values()):
            try:
                ch.stop()
            except Exception:
                pass
        self._channels.clear()
        self._channels_used = 0


__all__ = ["PygameAudioDevice"]
