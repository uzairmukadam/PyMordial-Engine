# Phase 5 — Remaining Subsystems

**Status:** 🟢 Complete
**Depends on:** Phases 2, 3, 4 (as noted)
**Decisions:** async loading screen keeps rendering; minimal world interface
with modules owning linear/open-world policy; native modules = basis only;
input stays minimal.

## 5a. Async + loading screen

- [x] `TaskSystem` completion callbacks + progress + priority (`on_complete`, `progress`, `priority`)
- [x] Remove `ResourceManager` per-frame `_poll` re-enqueue (uses completion callbacks)
- [x] Frame-budgeted main-thread finalization (`max_time_s`, `max_callbacks`)
- [x] Core `LoadingState` / scene transition (deactivate→prepare→activate)
- [x] Loop keeps rendering/presenting during load (`EngineLoop.on_render`)
- [x] IO vs CPU worker separation (`cpu`/`io` pools)
- [x] Prune task handles; cheap task ids (sequential ids)

## 5b. File loading + asset parsing

- [x] VFS async reads / large-file streaming (`read_chunks`, `read_range`, `file_size`)
- [x] Real importers: glTF/GLB meshes, PNG/KTX textures, WAV/OGG audio
- [x] Cook/PAK+Zstandard pipeline (`PakWriter`, `cook_directory`)
- [x] Scene/prefab serialization
- [x] Loader registration for new asset types
- [x] Retire `PMCM`/`PMCT` fixture formats from the game path (kept for legacy tests)

## 5c. World generation base

- [x] Transform hierarchy (parent/child) in ECS
- [x] Scene/prefab model + serialization
- [x] Streaming contract (`WorldStreamer`/`ChunkSource`, async, ownership)
- [x] Default single-world implementation (`SingleWorldStreamer`)
- [x] Spatial index
- [x] Spawn points
- [x] Linear vs open-world policy remains module-side

## 5d. Input (minimal)

- [x] Keep minimal `InputDevice` contract
- [x] Move window/presenter ownership to Core (done in Phase 2)
- [x] Gamepad + mouse capture in Core
- [x] Action mapping/rebinding stay modules

## 5e. Runtime/Module + native basis

- [x] Cache module hook callables in the loop (remove per-tick `getattr`)
- [x] Module unregister support
- [x] Native-module basis only: manifest `entry` → loader seam
- [x] Stable-ABI contract placeholder + dispatch bridge
- [x] Document native compatibility (no runtime yet)

## Testing

- [x] Loading-screen-while-loading integration test
- [x] Asset importer round-trip tests
- [x] Streaming contract tests
- [x] Full suite green

## Follow-ups

- glTF importer is a minimal POSITION/NORMAL/TEXCOORD_0/indices reader.
- KTX reader is uncompressed 8-bit only; OGG decoding is delegated to the mixer.
- PMCM/PMCT fixture formats remain for legacy core tests only.

## Exit criteria

- [x] Core-only loading flow renders a loading screen while loading assets
- [x] Real scene/asset files load
- [x] World streaming contract exists
- [x] Native seam + module docs in place
