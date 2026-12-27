"""Pygame mixer audio backend.

Translates PyMordial audio concepts into pygame.mixer operations. All pygame
mixer objects remain private to this module; higher layers hold an AudioDevice
and opaque PyMordial handles only.

Spatial audio here is stereo spatialization: Core computes distance attenuation
and pan from the listener/source positions, and the backend applies it to the
channel gains. A future native backend can provide true 3D mixing behind the
same AudioDevice contract.
"""

from __future__ import annotations

import io
from typing import Optional

import pygame

from engine.audio.device import AudioDevice, AudioDeviceError
from engine.audio.spatial import compute_left_right_gains, compute_spatial_gain_pan
from engine.audio.types import (
    AudioCapabilities,
    ListenerState,
    NULL_PLAYBACK,
    PlaybackHandle,
    Sound,
    SpatialSettings,
)


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else value


class _Voice:
    __slots__ = (
        "handle",
        "channel",
        "sound_id",
        "base_volume",
        "looping",
        "bus",
        "spatial",
        "position",
        "velocity",
        "is_music",
    )

    def __init__(
        self,
        handle: PlaybackHandle,
        *,
        channel=None,
        sound_id: int = -1,
        base_volume: float = 1.0,
        looping: bool = False,
        bus: str = "sfx",
        spatial: Optional[SpatialSettings] = None,
        position: Optional[tuple[float, float, float]] = None,
        velocity: Optional[tuple[float, float, float]] = None,
        is_music: bool = False,
    ) -> None:
        self.handle = handle
        self.channel = channel
        self.sound_id = sound_id
        self.base_volume = _clamp01(float(base_volume))
        self.looping = bool(looping)
        self.bus = str(bus or "sfx")
        self.spatial = spatial
        self.position = position
        self.velocity = velocity
        self.is_music = bool(is_music)


class PygameAudioDevice(AudioDevice):
    """Pygame.mixer-based audio device."""

    __slots__ = (
        "_started",
        "_sounds",
        "_voices",
        "_next_voice_id",
        "_listener",
        "_buses",
        "_muted_buses",
        "_music_voice_id",
    )

    def __init__(self) -> None:
        self._started = False
        # sound id -> pygame.mixer.Sound
        self._sounds: dict[int, pygame.mixer.Sound] = {}
        self._voices: dict[int, _Voice] = {}
        self._next_voice_id = 0
        self._listener = ListenerState()
        self._buses: dict[str, float] = {"master": 1.0, "sfx": 1.0, "music": 1.0}
        self._muted_buses: dict[str, bool] = {}
        self._music_voice_id: Optional[int] = None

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
        self._voices.clear()
        self._next_voice_id = 0
        self._music_voice_id = None
        self._started = False

    def is_started(self) -> bool:
        return self._started

    def capabilities(self) -> AudioCapabilities:
        try:
            max_voices = int(pygame.mixer.get_num_channels())
        except Exception:
            max_voices = 8
        return AudioCapabilities(
            backend="pygame.mixer",
            spatial_mode="stereo",
            hrtf=False,
            reverb=False,
            streaming=True,
            max_voices=max_voices,
        )

    def available_devices(self) -> tuple[str, ...]:
        try:
            from pygame._sdl2 import audio as _sdl_audio

            return tuple(str(name) for name in _sdl_audio.get_audio_device_names(False))
        except Exception:
            return ()

    # ------------------------------------------------------------------ buses
    def set_bus_volume(self, bus: str, volume: float) -> None:
        self._buses[str(bus)] = _clamp01(float(volume))
        self._refresh_volumes()

    def get_bus_volume(self, bus: str) -> float:
        return float(self._buses.get(str(bus), 1.0))

    def set_bus_muted(self, bus: str, muted: bool) -> None:
        self._muted_buses[str(bus)] = bool(muted)
        self._refresh_volumes()

    def is_bus_muted(self, bus: str) -> bool:
        return bool(self._muted_buses.get(str(bus), False))

    def _effective_gain(self, voice: _Voice, spatial_gain: float = 1.0) -> float:
        if self._muted_buses.get(voice.bus, False):
            return 0.0
        if self._muted_buses.get("master", False):
            return 0.0
        bus_gain = self._buses.get(voice.bus, 1.0)
        master_gain = self._buses.get("master", 1.0)
        return _clamp01(voice.base_volume * spatial_gain * bus_gain * master_gain)

    def _voice_spatial(self, voice: _Voice) -> tuple[float, float]:
        if voice.position is None:
            return 1.0, 0.0
        return compute_spatial_gain_pan(self._listener, voice.position, voice.spatial)

    def _apply_voice_volume(self, voice: _Voice) -> None:
        spatial_gain, pan = self._voice_spatial(voice)
        gain = self._effective_gain(voice, spatial_gain)
        if voice.is_music:
            try:
                pygame.mixer.music.set_volume(_clamp01(gain))
            except Exception:
                pass
            return
        if voice.channel is None:
            return
        left, right = compute_left_right_gains(gain, pan)
        try:
            voice.channel.set_volume(left, right)
        except Exception:
            try:
                voice.channel.set_volume(left)
            except Exception:
                pass

    def _refresh_volumes(self) -> None:
        for voice in self._voices.values():
            self._apply_voice_volume(voice)

    # ------------------------------------------------------------------ sounds
    def load_sound(self, sound: Sound) -> None:
        if not self._started:
            raise AudioDeviceError("Audio device is not started")
        try:
            source = sound.source
            if isinstance(source, (bytes, bytearray)):
                data = io.BytesIO(bytes(source))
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
        self._sounds[id(sound)] = snd

    def unload_sound(self, sound: Sound) -> None:
        sid = id(sound)
        snd = self._sounds.pop(sid, None)
        if snd is None:
            return
        for vid in list(self._voices.keys()):
            voice = self._voices[vid]
            if voice.sound_id == sid:
                self.stop(voice.handle)

    # ------------------------------------------------------------------ playback
    def play(
        self,
        sound: Sound,
        *,
        volume: float = 1.0,
        looping: bool = False,
        position: Optional[tuple[float, float, float]] = None,
        bus: str = "sfx",
        spatial: Optional[SpatialSettings] = None,
        velocity: Optional[tuple[float, float, float]] = None,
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
        vid = self._next_voice_id
        self._next_voice_id += 1
        handle = PlaybackHandle(id=vid, generation=0)
        voice = _Voice(
            handle,
            channel=ch,
            sound_id=sid,
            base_volume=volume,
            looping=looping,
            bus=bus,
            spatial=spatial,
            position=position,
            velocity=velocity,
            is_music=False,
        )
        self._voices[vid] = voice
        self._apply_voice_volume(voice)
        return handle

    def play_music(
        self,
        sound: Sound,
        *,
        volume: float = 1.0,
        looping: bool = True,
        bus: str = "music",
    ) -> PlaybackHandle:
        if not self._started:
            return NULL_PLAYBACK
        try:
            source = sound.source
            if isinstance(source, (bytes, bytearray)):
                stream = io.BytesIO(bytes(source))
                pygame.mixer.music.load(stream)
            elif isinstance(source, str):
                pygame.mixer.music.load(source)
            else:
                return NULL_PLAYBACK
            pygame.mixer.music.play(-1 if looping else 0)
        except Exception:
            return NULL_PLAYBACK
        if self._music_voice_id is not None:
            self._voices.pop(self._music_voice_id, None)
        vid = self._next_voice_id
        self._next_voice_id += 1
        handle = PlaybackHandle(id=vid, generation=0)
        voice = _Voice(
            handle,
            channel=None,
            base_volume=volume,
            looping=looping,
            bus=bus,
            is_music=True,
        )
        self._voices[vid] = voice
        self._music_voice_id = vid
        self._apply_voice_volume(voice)
        return handle

    def _voice_for(self, handle: PlaybackHandle) -> Optional[_Voice]:
        if handle.is_null:
            return None
        voice = self._voices.get(handle.id)
        if voice is None or voice.handle.generation != handle.generation:
            return None
        return voice

    def stop(self, handle: PlaybackHandle) -> None:
        if not self._started:
            return
        voice = self._voice_for(handle)
        if voice is None:
            return
        if voice.is_music:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
            if self._music_voice_id == handle.id:
                self._music_voice_id = None
        elif voice.channel is not None:
            try:
                voice.channel.stop()
            except Exception:
                pass
        self._voices.pop(handle.id, None)

    def pause(self, handle: PlaybackHandle) -> None:
        if not self._started:
            return
        voice = self._voice_for(handle)
        if voice is None:
            return
        if voice.is_music:
            try:
                pygame.mixer.music.pause()
            except Exception:
                pass
        elif voice.channel is not None:
            voice.channel.pause()

    def resume(self, handle: PlaybackHandle) -> None:
        if not self._started:
            return
        voice = self._voice_for(handle)
        if voice is None:
            return
        if voice.is_music:
            try:
                pygame.mixer.music.unpause()
            except Exception:
                pass
        elif voice.channel is not None:
            voice.channel.unpause()

    def is_playing(self, handle: PlaybackHandle) -> bool:
        if not self._started:
            return False
        voice = self._voice_for(handle)
        if voice is None:
            return False
        if voice.is_music:
            try:
                return bool(pygame.mixer.music.get_busy())
            except Exception:
                return False
        if voice.channel is None:
            return False
        return bool(voice.channel.get_busy())

    # ------------------------------------------------------------------ properties
    def set_volume(self, handle: PlaybackHandle, volume: float) -> None:
        if not self._started:
            return
        voice = self._voice_for(handle)
        if voice is None:
            return
        voice.base_volume = _clamp01(float(volume))
        self._apply_voice_volume(voice)

    def get_volume(self, handle: PlaybackHandle) -> float:
        if not self._started:
            return 0.0
        voice = self._voice_for(handle)
        return 0.0 if voice is None else float(voice.base_volume)

    def set_looping(self, handle: PlaybackHandle, looping: bool) -> None:
        if not self._started:
            return
        voice = self._voice_for(handle)
        if voice is None:
            return
        voice.looping = bool(looping)
        if voice.is_music:
            return
        # pygame does not support toggling looping on a playing channel:
        # replay the sound with the new looping setting.
        snd = self._sounds.get(voice.sound_id)
        if snd is None or voice.channel is None:
            return
        try:
            voice.channel.stop()
            voice.channel.play(snd, loops=-1 if looping else 0)
        except Exception:
            pass
        self._apply_voice_volume(voice)

    # ------------------------------------------------------------------ spatial sources
    def _voice_for_source(self, handle: PlaybackHandle) -> Optional[_Voice]:
        return self._voice_for(handle)

    def set_source_position(
        self, handle: PlaybackHandle, position: tuple[float, float, float]
    ) -> None:
        voice = self._voice_for(handle)
        if voice is None:
            return
        voice.position = (
            float(position[0]),
            float(position[1]),
            float(position[2]),
        )
        self._apply_voice_volume(voice)

    def set_source_velocity(
        self, handle: PlaybackHandle, velocity: tuple[float, float, float]
    ) -> None:
        voice = self._voice_for(handle)
        if voice is None:
            return
        voice.velocity = (
            float(velocity[0]),
            float(velocity[1]),
            float(velocity[2]),
        )

    def set_source_attenuation(
        self, handle: PlaybackHandle, spatial: SpatialSettings
    ) -> None:
        voice = self._voice_for(handle)
        if voice is None:
            return
        voice.spatial = spatial
        self._apply_voice_volume(voice)

    # ------------------------------------------------------------------ listener
    def set_listener(self, state: ListenerState) -> None:
        self._listener = state
        if self._started:
            self._refresh_volumes()

    def get_listener(self) -> ListenerState:
        return self._listener

    # ------------------------------------------------------------------ frame
    def update(self, dt: float) -> None:
        if not self._started:
            return
        finished: list[int] = []
        for vid, voice in self._voices.items():
            if voice.is_music:
                if not self.is_playing(voice.handle):
                    finished.append(vid)
                    continue
            elif voice.channel is None or not voice.channel.get_busy():
                finished.append(vid)
                continue
            if voice.position is not None:
                self._apply_voice_volume(voice)
        for vid in finished:
            self._voices.pop(vid, None)
            if self._music_voice_id == vid:
                self._music_voice_id = None

    def stop_all(self) -> None:
        if not self._started:
            return
        for voice in list(self._voices.values()):
            try:
                if voice.is_music:
                    pygame.mixer.music.stop()
                elif voice.channel is not None:
                    voice.channel.stop()
            except Exception:
                pass
        self._voices.clear()
        self._music_voice_id = None


__all__ = ["PygameAudioDevice"]
