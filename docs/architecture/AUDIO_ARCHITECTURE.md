# Audio Core Architecture (NC-4B)

NC-4B adds a minimal engine-level audio facility to the PyMordial Core.

## Responsibility split

Audio owns audio playback resources (sounds, playback handles, listener state)
and integrates with the NC-1 fixed-step Runtime. It knows nothing about music
management, dialogue systems, or physically based audio — those belong to
future Modules.

## Directory structure (NC-4B)

```
engine/
    audio/
        __init__.py          # Public surface
        audio.py             # Audio: high-level service
        device.py            # AudioDevice contract (internal surface)
        types.py             # Backend-neutral audio concepts
        backend/
            __init__.py
            pygame.py        # Pygame mixer backend (private objects)
tests/
    audio/
```

## Layer boundaries

```
Audio (high-level API)
    ->
AudioDevice contract (internal surface)
    ->
PygameAudioDevice (pygame.mixer objects, private)
    ->
pygame.mixer / SDL_mixer
```

Only the backend may know that pygame.mixer exists. No normal Core Audio file
exposes backend-specific sound/channel objects.

## Backend selection

`Audio()` defaults to the pygame.mixer backend. pygame-ce is a production
dependency because it provides a proven, cross-platform audio facility that is
unreasonable to reproduce safely in the core.

## Handle contract

- `Sound` — a playable audio resource (source data + format hint).
- `PlaybackHandle` — an opaque handle to an in-progress playback.

Both are backend-neutral. No backend sound/channel objects are exposed.

## AudioDevice contract

The internal surface between high-level Audio and the backend expresses audio
concepts, not renamed backend calls:

- **Lifecycle**: start, shutdown, is_started
- **Sounds**: load_sound, unload_sound
- **Playback**: play, stop, pause, resume, is_playing
- **Properties**: set_volume, get_volume, set_looping
- **Listener**: set_listener, get_listener
- **Frame**: update(dt)

## Supported capabilities

- Playback: play, pause, resume, stop, volume, looping
- Multiple simultaneous sounds (bounded by backend channel count)
- Listener state for basic spatial audio (position, forward, up)
- Per-frame update to recycle finished voices

## What NC-4B Audio does not implement

Physically based audio, ray-traced audio, material acoustics, occlusion
simulation, advanced mixers, music management, dialogue systems, audio
streaming frameworks, game-specific categories/buses, audio editor tooling.

## Backend object isolation

No pygame.mixer Sound/Channel objects leak through the public API. All backend
objects are translated to PyMordial concepts at the backend boundary.

## Optional initialization

Audio is optional and lazy: `app.start_audio()` initializes it only when
needed. When unused, no audio backend work is performed.
