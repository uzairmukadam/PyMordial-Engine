"""Stage 11 runtime stress validation: repeated SSRT toggling.

Exercises every consumer combination, repeated toggles, temporal changes,
ray-count changes, SSRT resolution changes and resize, watching for crashes,
stale resources, garbage frames and allocation churn.
"""

from __future__ import annotations

import itertools

import numpy as np

from engine.core.ecs import EntityManager
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline
from engine.gfx.quality_presets import RenderConfig
from engine.gfx.ssrt_plan import SSRTResourceState


def _scene() -> EntityManager:
    ecs = EntityManager(max_entities=16)
    ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(12.0, 0.2, 12.0), color=(0.6, 0.6, 0.6))
    ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.9, 0.2, 0.2))
    ecs.create_entity(position=(2.0, 0.5, -1.0), scale=(0.8, 0.8, 0.8), color=(0.2, 0.8, 0.3))
    return ecs


def _cfg(gi: bool, ao: bool, reflections: bool) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = gi
    cfg.ssrt_ao_enabled = ao
    cfg.ssrt_reflections_enabled = reflections
    cfg.ssrt_gi_ray_count = 4
    cfg.ssrt_gi_denoise_iterations = 2
    return cfg


COMBOS = [
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (True, True, False),
    (True, False, True),
    (False, True, True),
    (True, True, True),
]


def _read_finite(tex) -> bool:
    if tex is None:
        return True
    data = tex.read()
    arr = np.frombuffer(data, dtype=np.float16)
    return bool(np.all(np.isfinite(arr)))


def main() -> int:
    ctx = RenderContext.create_headless(width=320, height=240)
    pipeline = RenderPipeline(ctx, config=_cfg(False, False, False))
    ecs = _scene()
    failures: list[str] = []

    try:
        # 1. Every combination renders without crashing and stays finite.
        for gi, ao, reflections in COMBOS:
            pipeline.config.ssrt_gi_enabled = gi
            pipeline.config.ssrt_ao_enabled = ao
            pipeline.config.ssrt_reflections_enabled = reflections
            pipeline.apply_config(pipeline.config)
            for frame in range(6):
                pipeline.render_frame(
                    ecs=ecs,
                    camera_pos=(0.0, 3.0, 6.0),
                    time_elapsed=0.016 * (frame + 1),
                )
            plan = pipeline._active_ssrt_plan
            label = f"GI={gi} AO={ao} Reflections={reflections}"
            if not _read_finite(pipeline.ssrt_gi_pass.resolved_tex):
                failures.append(f"{label}: non-finite SSRT-GI")
            if not _read_finite(pipeline.ssrt_reflections_pass.raw_reflections_tex):
                failures.append(f"{label}: non-finite SSRT-Reflections")
            print(
                f"  {label:28s} diffuse={plan.diffuse_active!s:5s} "
                f"specular={plan.specular_active!s:5s} shared={plan.shares_diffuse!s:5s} "
                f"trace={pipeline.ssrt_gi_pass.trace_state.value:6s} "
                f"gi={pipeline.ssrt_gi_pass.gi_state.value:6s} "
                f"spec={pipeline.ssrt_reflections_pass.resource_state.value}"
            )

        # 2. Repeated toggling must not churn allocations.
        pipeline.config.ssrt_gi_enabled = True
        pipeline.config.ssrt_ao_enabled = True
        pipeline.config.ssrt_reflections_enabled = True
        pipeline.apply_config(pipeline.config)
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=1.0)
        baseline = {
            id(pipeline.ssrt_gi_pass.raw_radiance_tex),
            id(pipeline.ssrt_gi_pass.resolved_tex),
            id(pipeline.ssrt_gi_pass.history_tex),
            id(pipeline.ssrt_reflections_pass.raw_reflections_tex),
            id(pipeline.ssrt_reflections_pass.hist_a),
            id(pipeline.ssrt_reflections_pass.hist_b),
        }
        for i in range(40):
            gi, ao, reflections = COMBOS[i % len(COMBOS)]
            pipeline.config.ssrt_gi_enabled = gi
            pipeline.config.ssrt_ao_enabled = ao
            pipeline.config.ssrt_reflections_enabled = reflections
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(
                ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=1.0 + 0.016 * i
            )
        pipeline.config.ssrt_gi_enabled = True
        pipeline.config.ssrt_ao_enabled = True
        pipeline.config.ssrt_reflections_enabled = True
        pipeline.apply_config(pipeline.config)
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=2.0)
        # resolved/history ping-pong by design, so compare the whole set.
        after = {
            id(pipeline.ssrt_gi_pass.raw_radiance_tex),
            id(pipeline.ssrt_gi_pass.resolved_tex),
            id(pipeline.ssrt_gi_pass.history_tex),
            id(pipeline.ssrt_reflections_pass.raw_reflections_tex),
            id(pipeline.ssrt_reflections_pass.hist_a),
            id(pipeline.ssrt_reflections_pass.hist_b),
        }
        if baseline != after:
            failures.append("40 toggle cycles reallocated SSRT textures (churn)")
        else:
            print("  40 toggle cycles: no reallocation (dormant reuse OK)")

        # 3. Temporal / ray-count / resolution changes while enabled.
        for temporal in (True, False, True):
            pipeline.config.ssrt_gi_temporal_enabled = temporal
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=3.0)
        for rays in (1, 2, 4, 8, 16, 32):
            pipeline.config.ssrt_gi_ray_count = rays
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=4.0)
        for scale in (0.25, 0.5, 1.0, 0.5):
            pipeline.config.ssrt_gi_resolution_scale = scale
            pipeline.config.ssrt_reflections_resolution_scale = scale
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=5.0)
        print("  temporal / ray-count / resolution changes: OK")

        # 4. Resize interleaved with toggles.
        for i, (gi, ao, reflections) in enumerate(COMBOS):
            pipeline.config.ssrt_gi_enabled = gi
            pipeline.config.ssrt_ao_enabled = ao
            pipeline.config.ssrt_reflections_enabled = reflections
            pipeline.apply_config(pipeline.config)
            pipeline.resize(320 + 32 * (i % 3), 240 + 24 * (i % 3))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=6.0)
        print("  resize interleaved with toggles: OK")

        # 5. Moving camera.
        for i in range(20):
            pipeline.render_frame(
                ecs=ecs,
                camera_pos=(float(i) * 0.15, 3.0, 6.0),
                camera_target=(0.0, 0.0, 0.0),
                time_elapsed=7.0 + 0.016 * i,
            )
        print("  moving camera: OK")

        # 6. All-off must leave no active SSRT work.
        pipeline.config.ssrt_gi_enabled = False
        pipeline.config.ssrt_ao_enabled = False
        pipeline.config.ssrt_reflections_enabled = False
        pipeline.apply_config(pipeline.config)
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=9.0)
        if not pipeline._active_ssrt_plan.is_empty:
            failures.append("all-off plan is not empty")
        if pipeline.ssrt_reflections_pass.active_backend != "OFF":
            failures.append("SSRT-Reflections still active when disabled")
        print("  all-off: no SSRT dispatch")

    finally:
        pipeline.destroy()

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nStage 11 runtime stress validation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
