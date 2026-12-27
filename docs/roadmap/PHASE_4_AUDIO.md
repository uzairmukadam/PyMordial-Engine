# Phase 4 — Complete Audio

**Status:** 🟢 Complete
**Depends on:** Phase 1
**Decisions:** Core owns the audio engine + built-in backend; higher-level
systems (music management, dialogue, occlusion) stay modules.

## Goal

Core provides a complete, usable audio engine: playback, buses/volume groups,
music streaming, spatial basics, voice recycling.

## Tasks

### Consolidation
- [x] Move `packages/providers/audio-pygame/pymordial_audio_pygame/device.py`
      → `engine/audio/mixer/` (provider is now a shim)
- [x] Keep `engine/audio/device.py` contract as internal seam
- [x] Auto-register built-in audio backend
- [x] Move `pygame-ce` dependency into `packages/core/pyproject.toml` (already owned)

### Feature set
- [x] Channel groups / buses + master volume (`set_bus_volume`/`set_bus_muted`)
- [x] Music streaming for long assets (`play_music`)
- [x] Spatial basics (pan/attenuation) on top of `ListenerState`
      (`engine/audio/spatial.py`, source position/velocity/attenuation)
- [x] Voice recycling on `update(dt)`
- [x] Device enumeration (`available_devices`)
- [x] Clear volume/loop semantics (base volume × bus × master, distance gain/pan)
- [x] Kept public API minimal; 3D DSP stays in the device capability seam
- [x] `AudioCapabilities` reports `spatial_mode="stereo"`, `hrtf=False`, `reverb=False`

## Testing

- [x] Playback (play/pause/resume/stop/loop/volume)
- [x] Bus volume behavior
- [x] Music stream path
- [x] Spatial pan verification (`tests/audio/test_audio_spatial.py`)
- [x] Full suite green

## Exit criteria

- [x] Core-only game can play sounds and stream music
- [x] Buses/volume and spatial basics verified by tests
