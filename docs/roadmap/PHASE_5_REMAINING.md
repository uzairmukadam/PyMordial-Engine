# Phase 5 — Remaining Subsystems

**Status:** ⬜ Planned
**Depends on:** Phases 2, 3, 4 (as noted)
**Decisions:** async loading screen keeps rendering; minimal world interface
with modules owning linear/open-world policy; native modules = basis only;
input stays minimal.

## 5a. Async + loading screen

- [ ] `TaskSystem` completion callbacks + progress + priority
- [ ] Remove `ResourceManager` per-frame `_poll` re-enqueue
- [ ] Frame-budgeted main-thread finalization + GPU upload time-slicing
- [ ] Core `LoadingState` / scene transition (deactivate→prepare→activate)
- [ ] Loop keeps rendering/presenting during load
- [ ] IO vs CPU worker separation
- [ ] Prune task handles; cheap task ids

## 5b. File loading + asset parsing

- [ ] VFS async reads / large-file streaming
- [ ] Real importers: glTF meshes, PNG/KTX textures, WAV/OGG audio
- [ ] Cook/PAK+Zstandard pipeline
- [ ] Scene/prefab serialization
- [ ] Loader registration for new asset types
- [ ] Retire `PMCM`/`PMCT` fixture formats from the game path

## 5c. World generation base

- [ ] Transform hierarchy (parent/child) in ECS
- [ ] Scene/prefab model + serialization
- [ ] Streaming contract (`WorldStreamer`/`ChunkSource`, async, ownership)
- [ ] Default single-world implementation
- [ ] Spatial index
- [ ] Spawn points
- [ ] Linear vs open-world policy remains module-side

## 5d. Input (minimal)

- [ ] Keep minimal `InputDevice` contract
- [ ] Move window/presenter ownership to Core (done in Phase 2)
- [ ] Gamepad + mouse capture in Core
- [ ] Action mapping/rebinding stay modules

## 5e. Runtime/Module + native basis

- [ ] Cache module hook callables in the loop (remove per-tick `getattr`)
- [ ] Module unregister support
- [ ] Native-module basis only: manifest `entry` → loader seam
- [ ] Stable-ABI contract placeholder + dispatch bridge
- [ ] Document native compatibility (no runtime yet)

## Testing

- [ ] Loading-screen-while-loading integration test
- [ ] Asset importer round-trip tests
- [ ] Streaming contract tests
- [ ] Full suite green

## Exit criteria

- [x] Core-only loading flow renders a loading screen while loading assets
- [x] Real scene/asset files load
- [x] World streaming contract exists
- [x] Native seam + module docs in place
