# Phase 6 — Clean the Residues

**Status:** ⬜ Planned
**Depends on:** Phases 2, 3, 4, 5
**Goal:** remove dead/duplicate code and make docs truthful after promotion.

## Tasks

- [ ] Delete `ForwardRenderer3D` (dead prototype)
- [ ] Retire `ForwardRenderer2D` if folded into overlay
- [ ] Fold/remove `packages/providers/*` (or convert to thin shims)
- [ ] Simplify `packages/pymordial` bootstrap + `runtime/composition.py`
- [ ] Remove unused `Graphics.resources` throwaway `ResourceManager`
- [ ] Remove dead `_quat_to_xyzw` and obsolete helpers
- [ ] Slim or retire `packages/modules/renderer` after promotion
- [ ] Update workspace manifests + `uv.lock`
- [ ] Archive/remove ad-hoc root reports
      (`PCSS_RECONSTRUCTION_REPORT.md`, `SHADOW_*_REPORT.md`, `SSRT0_REPAIR_REPORT.md`)
- [ ] Finalize architecture docs to match actual layout
- [ ] Update tests that assumed provider separation
- [ ] Resolve inherited flaky tests from Phase 1 baseline

## Testing

- [ ] Full suite green after removals
- [ ] Import/test check for the final package layout

## Exit criteria

- [x] No dead prototypes or duplicate pipelines
- [x] Workspace manifests correct
- [x] Docs truthful
- [x] Full suite green
