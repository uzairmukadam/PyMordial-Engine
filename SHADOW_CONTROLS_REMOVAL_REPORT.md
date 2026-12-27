# PyMordial S2 — Remove Developer-Only Shadow Controls: Final Report

## FILES MODIFIED

1. **`projects/playability-testbed/playability_testbed/game.py`**
   - Removed `from .shadow_controls import ShadowValidationControls` import.
   - Removed all 10 shadow-control key bindings from `make_actions()` (F1, F2, F3, F4, F9, F10, F11, F12, P, J).
   - Removed `self.shadow_controls = None` from `__init__`.
   - Removed shadow_controls initialization and the `"[Shadows] ready (press J for controls):"` startup message from `start()`.
   - Removed shadow-control update hooks from `_process_diagnostics()`.
   - Removed the `handle_shadow_control()` method.

2. **`tests/playability_testbed/test_shadow_validation.py`**
   - Removed `from playability_testbed.shadow_controls import ShadowValidationControls` import.
   - Removed `tb.shadow_controls = ShadowValidationControls(renderer)` from `_setup()`.
   - Removed `test_shadow_control_actions_are_bound_alongside_existing_actions()` — exclusively tested removed key bindings.
   - Removed `test_runtime_shadow_controls_apply_validate_display_and_rebuild_resources()` — exclusively tested removed `shadow_controls.apply_action()` / `handle_shadow_control()`.
   - Removed unused `replace` and `DebugView` imports.
   - Preserved `test_validation_scene_collision_matches_solid_objects_and_skips_decorative_markers()` (validation scene collision/colliders).

## FILES REMOVED

1. **`projects/playability-testbed/playability_testbed/shadow_controls.py`** — no remaining production consumers after removal from `game.py` and the test file.
2. **`projects/playability-testbed/playability_testbed/__pycache__/shadow_controls.cpython-312.pyc`** — bytecode cache for the removed file.

## KEY BINDINGS REMOVED

| Key | Action |
|-----|--------|
| F1 | shadow_filter_cycle |
| F2 | shadow_kernel_cycle |
| F3 | shadow_pcss_samples_cycle |
| F4 | shadow_light_size_cycle |
| F9 | shadow_blend_cycle |
| F10 | shadow_max_distance_cycle |
| F11 | shadow_splits_cycle |
| F12 | shadow_resolution_cycle |
| P | shadow_debug_cycle |
| J | shadow_status |

**Key conflict check:** None of the removed keys conflict with existing gameplay bindings (reset=R, checkpoint=C, reload=F5, transition=F6, async=F7, lock_keyboard=K, lock_gamepad=G, auto=F8, camera_snap=H, quit=ESCAPE). All removed keys were exclusively used by shadow controls.

## PRODUCTION FEATURES PRESERVED

- ShadowManager
- Four configurable directional cascades
- Project-level `ShadowSettings` configuration
- Hard, PCF, and PCSS filtering
- Cascade transition blending
- Shadow caster and receiver behavior
- `FirstPartyRenderer.apply_shadow_settings()`
- Reusable shadow debug views
- Shadow algorithm and runtime resource tests
- Extended shadow validation scene and its colliders
- Existing keyboard, mouse, and gamepad controls

## TESTS REMOVED

1. `test_shadow_control_actions_are_bound_alongside_existing_actions` — exclusively verified the removed shadow-control action names were bound.
2. `test_runtime_shadow_controls_apply_validate_display_and_rebuild_resources` — exclusively exercised `ShadowValidationControls.apply_action()` and `PlayabilityTestbed.handle_shadow_control()`.

## TESTS PRESERVED

- `tests/playability_testbed/test_shadow_validation.py::test_validation_scene_collision_matches_solid_objects_and_skips_decorative_markers` — validation scene collision and colliders.
- `tests/renderer/test_shadows.py` — caster/receiver correctness, off-screen caster coverage, shadow depth pass, silhouette coherence.
- `tests/renderer/test_shadow_cascades.py` — cascade selection, stability, splits, resolutions, debug modes.
- `tests/renderer/test_pcss_shadow.py` — PCSS correctness, quality, contact hardening, cascade transitions.
- `tests/renderer/test_shadow_runtime_settings.py` — runtime settings, resource rebuild/cleanup, invalid config handling, filtering modes.

## TEST RESULTS

- Playability shadow validation test: **1 passed**
- Full renderer suite (`tests/renderer/`): **110 passed**
- Combined shadow + renderer suite: **111 passed**
- Playability smoke (`test_project_smoke.py`): **3 passed, 1 failed**

The single smoke failure is **pre-existing and unrelated**:
`test_project_does_not_import_provider_implementations` — the word `"pygame"` appears in a playability-testbed docstring (`diagnostics/gpa2_framebuffer_probe.py`). It fails identically on the unmodified baseline (noted in the S2 checkpoint) and is not touched by this removal.

`git diff --check`: clean (no whitespace errors).

## REMAINING REFERENCES

**None.** A repository-wide search for `shadow_controls`, `ShadowValidationControls`, and all 10 shadow-control action names (`shadow_filter_cycle`, `shadow_kernel_cycle`, `shadow_pcss_samples_cycle`, `shadow_light_size_cycle`, `shadow_blend_cycle`, `shadow_max_distance_cycle`, `shadow_splits_cycle`, `shadow_resolution_cycle`, `shadow_debug_cycle`, `shadow_status`, `handle_shadow_control`) returned zero matches. No orphaned imports or references remain.

## BEHAVIOR CHANGES

- The playability testbed no longer binds F1–F4, F9–F12, P, or J to shadow controls. Those keys now do nothing in the testbed.
- The `"[Shadows] ready (press J for controls):"` startup message is no longer printed.
- No shadow shader, ShadowManager, cascade, or `apply_shadow_settings()` behavior was changed. Project-configured shadow defaults still apply exactly as before.
