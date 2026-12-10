"""Master Audio Engine for PyMordial Engine.

Provides cue loading/registration, playback with per-voice handles, a
hierarchical mixer bus graph, 3D spatialization, and safe shutdown/restart.

All loaded sounds are fully decoded and resident in memory; there is no
streaming path in this phase. World/Sector-owned emitter lifetime is deferred
to Audio Phase 2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pygame

from engine.audio.bus import AudioMixer
from engine.audio.sound import ProceduralSoundSynthesizer, SoundCue
from engine.audio.spatial import AudioListener
from engine.audio.voice_pool import (
    ActiveVoice,
    PlaybackHandle,
    PlaybackState,
    VoicePool,
)
from engine.config.registry import get_cvar_registry
from engine.events import PlaySoundCueEvent, subscribe_event, unsubscribe_event
from engine.logging import LogChannel, log_info, log_warn


class AudioEngine:
    """Universal 3D Audio Engine with hierarchical buses and procedural synthesis."""

    __slots__ = (
        "is_initialized",
        "is_headless",
        "_owns_mixer",
        "mixer",
        "listener",
        "voice_pool",
        "_cues",
        "spatial_enabled",
        "_cvar_wirings",
    )

    def __init__(self, headless: bool = False, max_channels: int = 32) -> None:
        self.is_initialized: bool = False
        self.is_headless = headless
        # True only when this engine instance called pygame.mixer.init().
        # pygame.mixer.quit() is called only when this flag is True.
        self._owns_mixer: bool = False
        self.mixer = AudioMixer()
        self.listener = AudioListener()
        self._cues: dict[str, SoundCue] = {}
        self.voice_pool: VoicePool | None = None
        self.spatial_enabled: bool = True
        # (cvar, callback) pairs registered by this engine, for ownership-specific removal.
        self._cvar_wirings: list[tuple[Any, Callable[[float, float], None]]] = []

        self._init_hardware(max_channels=max_channels)

        # Wire Audio CVars to mixer buses after the mixer exists.
        self._wire_cvars()

        # Auto-subscribe to engine audio events
        subscribe_event(PlaySoundCueEvent, self._on_play_sound_event)

    # ------------------------------------------------------------------ #
    # Hardware initialization
    # ------------------------------------------------------------------ #

    def _init_hardware(self, max_channels: int = 32) -> None:
        """Initializes SDL2 Audio mixer hardware.

        Tracks whether this engine instance performed the backend
        initialization so that shutdown only calls ``pygame.mixer.quit()``
        when this engine owns the mixer.
        """
        try:
            already_initialized = pygame.mixer.get_init()
            if not already_initialized:
                # 44.1 kHz, 16-bit signed, 2 channels (stereo), 512 buffer size
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
                self._owns_mixer = True
            self.voice_pool = VoicePool(self.mixer, max_channels=max_channels)
            self.is_initialized = True
            log_info(LogChannel.AUDIO, f"Audio hardware initialized: 44.1kHz stereo, {max_channels} channels")
            self._register_default_cues()
        except Exception as e:
            self.is_initialized = False
            self.voice_pool = None
            self._owns_mixer = False
            log_warn(LogChannel.AUDIO, f"Audio device unavailable (running silent): {e}")

    # ------------------------------------------------------------------ #
    # CVar wiring
    # ------------------------------------------------------------------ #

    def _wire_cvars(self) -> None:
        """Connect existing Audio CVars to runtime mixer behavior.

        Startup applies current CVar values; runtime CVar changes propagate
        through CVar change callbacks to the corresponding bus.
        """
        registry = get_cvar_registry()

        bus_map: dict[str, str] = {
            "snd_master_volume": "master",
            "snd_sfx_volume": "sfx",
            "snd_music_volume": "music",
            "snd_voice_volume": "voice",
            "snd_ui_volume": "ui",
            "snd_ambient_volume": "ambient",
        }

        def make_callback(bus_name: str) -> Callable[[float, float], None]:
            def callback(_old: float, new: float) -> None:
                bus = self.mixer.get_bus(bus_name)
                if bus is not None:
                    bus.set_volume(new)
            return callback

        for cvar_name, bus_name in bus_map.items():
            cvar = registry.get(cvar_name)
            if cvar is None:
                # Optional CVar missing: do not crash; bus keeps its default.
                continue
            # Apply current value at startup.
            bus = self.mixer.get_bus(bus_name)
            if bus is not None:
                bus.set_volume(cvar.value)
            # Register runtime change callback.
            cb = make_callback(bus_name)
            cvar.add_callback(cb)
            self._cvar_wirings.append((cvar, cb))

        # Spatial toggle.
        spatial_cvar = registry.get("snd_spatial_enabled")
        if spatial_cvar is not None:
            self.spatial_enabled = bool(spatial_cvar.value)

            def spatial_callback(_old: float, new: float) -> None:
                self.spatial_enabled = bool(new)

            spatial_cvar.add_callback(spatial_callback)
            self._cvar_wirings.append((spatial_cvar, spatial_callback))

    # ------------------------------------------------------------------ #
    # Default cues
    # ------------------------------------------------------------------ #

    def _register_default_cues(self) -> None:
        """Synthesizes and registers standard built-in sound effects."""
        try:
            footstep_snd = ProceduralSoundSynthesizer.create_footstep()
            self.register_cue(
                SoundCue("footstep", footstep_snd, bus_name="SFX", is_3d=True, min_distance=1.0, max_distance=30.0)
            )

            jump_snd = ProceduralSoundSynthesizer.create_jump()
            self.register_cue(
                SoundCue("jump", jump_snd, bus_name="SFX", is_3d=True, min_distance=2.0, max_distance=40.0)
            )

            click_snd = ProceduralSoundSynthesizer.create_ui_click()
            self.register_cue(SoundCue("click", click_snd, bus_name="UI", is_3d=False))

            wind_snd = ProceduralSoundSynthesizer.create_ambient_wind()
            self.register_cue(SoundCue("ambient_wind", wind_snd, bus_name="Ambient", is_3d=False))

            wood_break_snd = ProceduralSoundSynthesizer.create_wood_break()
            self.register_cue(
                SoundCue("wood_break", wood_break_snd, bus_name="SFX", is_3d=True, min_distance=2.0, max_distance=50.0)
            )

            throw_snd = ProceduralSoundSynthesizer.create_throw_whoosh()
            self.register_cue(
                SoundCue("throw", throw_snd, bus_name="SFX", is_3d=True, min_distance=1.0, max_distance=30.0)
            )

            impact_snd = ProceduralSoundSynthesizer.create_impact()
            self.register_cue(
                SoundCue("impact", impact_snd, bus_name="SFX", is_3d=True, min_distance=1.5, max_distance=40.0)
            )
        except Exception as e:
            log_warn(LogChannel.AUDIO, f"Failed to register procedural cues: {e}")

    # ------------------------------------------------------------------ #
    # Cue registration / lookup
    # ------------------------------------------------------------------ #

    def register_cue(self, cue: SoundCue, *, replace: bool = False) -> bool:
        """Registers a named sound cue.

        Cue names are normalized case-insensitively. An accidental duplicate
        registration is rejected (returns False) unless ``replace=True`` is
        passed explicitly. Replacing a cue does not stop voices already
        playing it; those voices retain their ``SoundCue`` reference.
        """
        key = cue.name.lower()
        existing = self._cues.get(key)
        if existing is not None and not replace:
            log_warn(
                LogChannel.AUDIO,
                f"Cue '{cue.name}' already registered; use replace=True to overwrite",
            )
            return False
        self._cues[key] = cue
        return True

    def get_cue(self, name: str) -> SoundCue | None:
        """Retrieves a registered cue by name (case-insensitive)."""
        return self._cues.get(name.lower(), None)

    def load_sound(
        self,
        name: str,
        filepath: str | Path,
        bus_name: str = "SFX",
        is_3d: bool = True,
    ) -> SoundCue | None:
        """Loads a WAV/OGG audio file into a registered SoundCue.

        Follows the duplicate registration policy of :meth:`register_cue`.
        Missing files and decode failures log a warning and return None.
        """
        if not self.is_initialized:
            return None
        path = Path(filepath)
        if not path.exists():
            log_warn(LogChannel.AUDIO, f"Sound file not found: {path}")
            return None

        try:
            snd = pygame.mixer.Sound(str(path))
            cue = SoundCue(name=name, sound=snd, bus_name=bus_name, is_3d=is_3d)
            if not self.register_cue(cue):
                return None
            log_info(LogChannel.AUDIO, f"Loaded sound '{name}' from {path}")
            return cue
        except Exception as e:
            log_warn(LogChannel.AUDIO, f"Failed to load sound {path}: {e}")
            return None

    def unload_cue(self, name: str, *, stop_active: bool = True) -> bool:
        """Unloads a registered cue.

        Unknown cues return False. Known cues are removed from the registry.
        By default, any voices actively playing the cue are stopped first so
        no voice retains a reference to an unregistered cue.

        Args:
            name: Cue name (case-insensitive).
            stop_active: If True, stop voices playing this cue before unload.

        Returns:
            True if the cue was found and unloaded, False otherwise.
        """
        if self.voice_pool is None:
            return False

        key = name.lower()
        cue = self._cues.get(key)
        if cue is None:
            return False

        if stop_active:
            self.voice_pool.stop_voices_using_cue(cue)

        del self._cues[key]
        log_info(LogChannel.AUDIO, f"Unloaded cue '{name}'")
        return True

    # ------------------------------------------------------------------ #
    # Playback
    # ------------------------------------------------------------------ #

    def play_sound(
        self,
        cue_or_name: str | SoundCue,
        position: tuple[float, float, float] | np.ndarray | None = None,
        volume: float = 1.0,
        bus: str | None = None,
        loop: bool = False,
        priority: int = 0,
    ) -> PlaybackHandle | None:
        """Plays a one-shot or looping sound with 3D spatialization.

        Returns an immutable :class:`PlaybackHandle` that can be used with
        :meth:`stop_voice`, :meth:`pause_voice`, and :meth:`resume_voice`.
        Returns None if the engine is not initialized, the cue is missing, or
        no voice could be allocated.
        """
        if not self.is_initialized or self.voice_pool is None:
            return None

        cue = self.get_cue(cue_or_name) if isinstance(cue_or_name, str) else cue_or_name
        if cue is None or cue.sound is None:
            return None

        voice = self.voice_pool.allocate_voice(priority=max(priority, cue.priority))
        if voice is None:
            return None

        bus_target = self.mixer.get_bus(bus if bus is not None else cue.bus_name)
        voice.cue = cue
        voice.bus = bus_target
        voice.base_volume = max(0.0, min(1.0, volume * cue.base_volume))
        voice.priority = priority
        voice.is_looping = loop

        if position is not None and cue.is_3d:
            voice.position = np.array(position, dtype=np.float32)
            voice.is_3d = True
        else:
            voice.position = None
            voice.is_3d = False

        loops = -1 if loop else 0
        voice.channel.play(cue.sound, loops=loops)

        # Apply initial volume/spatialization immediately.
        self.voice_pool.update_spatial_voices(self.listener, spatial_enabled=self.spatial_enabled)

        return PlaybackHandle(channel_id=voice.channel_id, generation=voice.generation)

    def _on_play_sound_event(self, event: PlaySoundCueEvent) -> None:
        """Dispatches sound cue requests arriving through the EventBus."""
        self.play_sound(
            cue_or_name=event.cue_name,
            position=event.position,
            volume=event.volume,
            bus=event.bus,
        )

    # ------------------------------------------------------------------ #
    # Per-voice control
    # ------------------------------------------------------------------ #

    def stop_voice(self, handle: PlaybackHandle) -> bool:
        """Stops the voice referenced by ``handle`` if it is still valid.

        Idempotent; returns False for unknown, foreign, or idle handles.
        A stale handle cannot stop a later playback on a reused channel.
        """
        if self.voice_pool is None:
            return False
        return self.voice_pool.stop_voice(handle)

    def pause_voice(self, handle: PlaybackHandle) -> bool:
        """Pauses the voice referenced by ``handle`` if it is playing."""
        if self.voice_pool is None:
            return False
        return self.voice_pool.pause_voice(handle)

    def resume_voice(self, handle: PlaybackHandle) -> bool:
        """Resumes the voice referenced by ``handle`` if it is paused."""
        if self.voice_pool is None:
            return False
        return self.voice_pool.resume_voice(handle)

    # ------------------------------------------------------------------ #
    # Per-frame update
    # ------------------------------------------------------------------ #

    def update(
        self,
        dt: float,
        camera_position: tuple[float, float, float] | np.ndarray | None = None,
        camera_forward: tuple[float, float, float] | np.ndarray | None = None,
    ) -> None:
        """Per-frame update refreshing spatial listener and active voices.

        Listener policy:
          - If an active camera supplies position and forward, synchronize the
            listener with them.
          - If there is temporarily no active camera, retain the last valid
            listener state; do not overwrite it with invalid or zero vectors.
          - Non-spatial / 2D playback continues normally regardless.
        """
        if not self.is_initialized or self.voice_pool is None:
            return

        # Recycle naturally-finished voices before spatial mixing.
        self.voice_pool.update_completed_voices()

        if camera_position is not None and camera_forward is not None:
            self.listener.sync_with_camera(camera_position, camera_forward)

        self.voice_pool.update_spatial_voices(
            self.listener, spatial_enabled=self.spatial_enabled
        )

    # ------------------------------------------------------------------ #
    # Shutdown
    # ------------------------------------------------------------------ #

    def stop_all(self) -> None:
        """Silences all active channels."""
        if self.voice_pool is not None:
            self.voice_pool.stop_all()

    def shutdown(self) -> None:
        """Stops all voices, clears cues and event subscriptions, and quits
        the mixer backend if this engine initialized it.

        Idempotent and safe in silent/headless/uninitialized mode. After
        shutdown, the module-level singleton is cleared so that
        :func:`get_audio_engine` can create a fresh engine on the next call.
        """
        global _GLOBAL_AUDIO_ENGINE

        # Unsubscribe event handler first to prevent post-shutdown dispatch.
        unsubscribe_event(PlaySoundCueEvent, self._on_play_sound_event)

        # Detach only the CVar callbacks this engine registered, leaving
        # unrelated callbacks (e.g. from other subsystems) intact.
        for cvar, cb in self._cvar_wirings:
            try:
                cvar.remove_callback(cb)
            except Exception:
                pass
        self._cvar_wirings.clear()

        self.stop_all()
        self._cues.clear()

        if self.voice_pool is not None:
            self.voice_pool.stop_all()
            self.voice_pool = None

        # Quit the mixer backend only when this engine initialized it.
        if self._owns_mixer and pygame.mixer.get_init():
            try:
                pygame.mixer.quit()
            except Exception:
                pass

        self.is_initialized = False
        self._owns_mixer = False

        # Clear the singleton so a fresh engine can be created on next request.
        if _GLOBAL_AUDIO_ENGINE is self:
            _GLOBAL_AUDIO_ENGINE = None


# Global default audio engine instance (lazily initialized)
_GLOBAL_AUDIO_ENGINE: AudioEngine | None = None


def get_audio_engine() -> AudioEngine:
    """Returns the global audio engine, creating it on first request.

    After a prior engine has been shut down, this creates a fresh engine
    (singleton restart contract: Option A).
    """
    global _GLOBAL_AUDIO_ENGINE
    if _GLOBAL_AUDIO_ENGINE is None:
        _GLOBAL_AUDIO_ENGINE = AudioEngine()
    return _GLOBAL_AUDIO_ENGINE
