# Phase 4 — Complete Audio

**Status:** ⬜ Planned
**Depends on:** Phase 1
**Decisions:** Core owns the audio engine + built-in backend; higher-level
systems (music management, dialogue, occlusion) stay modules.

## Goal

Core provides a complete, usable audio engine: playback, buses/volume groups,
music streaming, spatial basics, voice recycling.

## Tasks

### Consolidation
- [ ] Move `packages/providers/audio-pygame/pymordial_audio_pygame/device.py`
      → `engine/audio/mixer/`
- [ ] Keep `engine/audio/device.py` contract as internal seam
- [ ] Auto-register built-in audio backend
- [ ] Move `pygame-ce` dependency into `packages/core/pyproject.toml`

### Feature set
- [ ] Channel groups / buses + master volume
- [ ] Music streaming for long assets
- [ ] Spatial basics (pan/attenuation) on top of `ListenerState`
- [ ] Sound pooling + voice recycling on `update(dt)`
- [ ] Device enumeration
- [ ] Clear volume/loop semantics
- [ ] Keep minimal public API

## Testing

- [ ] Playback (play/pause/resume/stop/loop/volume)
- [ ] Bus volume behavior
- [ ] Music stream path
- [ ] Spatial pan verification
- [ ] Full suite green

## Exit criteria

- [x] Core-only game can play sounds and stream music
- [x] Buses/volume and spatial basics verified by tests
