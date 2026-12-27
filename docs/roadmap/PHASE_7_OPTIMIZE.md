# Phase 7 — Optimize

**Status:** ⬜ Planned
**Depends on:** Phase 6
**Goal:** apply measured optimizations after capability is complete.

## Tasks

### ECS
- [ ] Fix `TransformStorage.remove` desync (swap vs `np.delete` mismatch)
- [ ] Replace O(N²) `vstack` growth in `TransformStorage._ensure` with capacity doubling
- [ ] Vectorize `TransformStorage.refresh_matrices`

### Physics sync / Rapier
- [ ] Cache physics slot/registration map (avoid per-tick dict rebuilds)
- [ ] Remove per-body `is_body_valid` in batch sync
- [ ] Scalar writes instead of per-body numpy arrays
- [ ] Refresh Rapier query pipeline once per step (not per query)
- [ ] Cache `capabilities()`

### OpenGL
- [ ] Cache VAOs (full + subset)
- [ ] Cache uniform locations / pre-transpose uniforms
- [ ] Reduce per-pass state-dict allocations

### Renderers
- [ ] Preallocate instance buffers / arrays
- [ ] Avoid per-frame `vstack` / `concatenate`
- [ ] Persistent buckets

### Tasks / Resources
- [ ] Replace `uuid4` + `inspect.signature` per submit
- [ ] Prune completed task handles
- [ ] Cache `ResourceKey` normalization on hot query paths

### Loop / Modules
- [ ] Cache module hook callables (no per-tick tuple alloc)
- [ ] Fix World/Audio `dt` (use `game_dt`)
- [ ] Reduce EventBus lock traffic per publish

### Benchmarks
- [ ] Expand `tests/benchmarks/` beyond the single benchmark test
- [ ] Add per-subsystem perf gates
- [ ] Record before/after numbers

## Exit criteria

- [x] Benchmark suite demonstrates improvements
- [x] No regressions
- [x] `TransformStorage.remove` fixed and covered by tests
