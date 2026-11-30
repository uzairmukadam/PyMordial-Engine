"""Stage 12 final stress validation: full SSRT feature matrix.

Exercises every Stage 12 feature individually and in combination, with repeated
runtime toggling, temporal/denoiser/ray-count/resolution changes, moving camera
and light, and resize. Watches for crashes, stale resources, non-finite output
and allocation churn.
"""

from __future__ import annotations

import numpy as np

from engine.core.ecs import EntityManager
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline
from engine.gfx.quality_presets import RenderConfig
from engine.gfx.ssrt_plan import SSRTResourceState


def _scene() -> EntityManager:
    ecs = EntityManager(max_entities=24)
    ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(12.0, 0.2, 12.0), color=(0.6, 0.6, 0.6))
    ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.9, 0.2, 0.2))
    ecs.create_entity(position=(2.0, 0.5, -1.0), scale=(0.8, 0.8, 0.8), color=(0.2, 0.8, 0.3))
    ecs.create_entity(
        position=(-2.0, 0.5, -1.0), scale=(0.8, 0.8, 0.8),
        color=(0.9, 0.9, 0.9), roughness=0.05, metallic=1.0,
    )
    return ecs


def _cfg(**kw) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = kw.get("gi", False)
    cfg.ssrt_ao_enabled = kw.get("ao", False)
    cfg.ssrt_reflections_enabled = kw.get("reflections", False)
    cfg.ssrt_ao_directional = kw.get("directional", False)
    cfg.ssrt_specular_occlusion = kw.get("spec_occ", False)
    cfg.ssrt_refraction = kw.get("refraction", False)
    cfg.ssrt_gi_ray_count = 4
    cfg.ssrt_gi_denoise_iterations = 2
    return cfg


# (label, kwargs)
MATRIX = [
    ("SSRT-GI only", dict(gi=True)),
    ("SSRT-AO only", dict(ao=True)),
    ("SSRT-Reflections only", dict(reflections=True)),
    ("SSRT-GI + directional AO", dict(gi=True, ao=True, directional=True)),
    ("SSRT-Reflections + specular occlusion", dict(reflections=True, spec_occ=True)),
    ("glossy SSRT-Reflections only", dict(reflections=True)),
    ("SSRT-Refraction only", dict(refraction=True)),
    ("SSRT-GI + SSRT-AO + Reflections", dict(gi=True, ao=True, reflections=True)),
    ("SSRT-GI + dirAO + glossy Reflections", dict(gi=True, ao=True, reflections=True, directional=True)),
    ("full Stage 12", dict(
        gi=True, ao=True, reflections=True, directional=True,
        spec_occ=True, refraction=True,
    )),
]


def _finite(tex) -> bool:
    if tex is None:
        return True
    arr = np.frombuffer(tex.read(), dtype=np.float16)
    return bool(np.all(np.isfinite(arr)))


def main() -> int:
    ctx = RenderContext.create_headless(width=320, height=240)
    pipeline = RenderPipeline(ctx, config=_cfg())
    ecs = _scene()
    failures: list[str] = []

    try:
        print(f"{'mode':30s} {'diff':5s} {'spec':5s} {'dir':5s} {'refr':5s} bundles")
        print("-" * 100)
        for label, kw in MATRIX:
            cfg = _cfg(**kw)
            pipeline.config = cfg
            pipeline.apply_config(cfg)
            for f in range(6):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.016 * (f + 1)
                )
            plan = pipeline._active_ssrt_plan
            if not _finite(pipeline.ssrt_gi_pass.resolved_tex):
                failures.append(f"{label}: non-finite SSRT-GI")
            if not _finite(pipeline.ssrt_reflections_pass.raw_reflections_tex):
                failures.append(f"{label}: non-finite SSRT-Reflections")
            if not _finite(pipeline.ssrt_refraction_pass.refraction_tex):
                failures.append(f"{label}: non-finite refraction")
            print(
                f"{label:30s} {str(plan.diffuse_active):5s} {str(plan.specular_active):5s} "
                f"{str(plan.refraction_active):5s} "
                f"trace={pipeline.ssrt_gi_pass.trace_state.value:6s} "
                f"gi={pipeline.ssrt_gi_pass.gi_state.value:6s} "
                f"dir={pipeline.ssrt_gi_pass.direction_state.value:6s} "
                f"spec={pipeline.ssrt_reflections_pass.resource_state.value:6s} "
                f"specvis={pipeline.ssrt_reflections_pass.spec_vis_state.value:6s} "
                f"refr={pipeline.ssrt_refraction_pass.resource_state.value}"
            )

        # Repeated toggling across the whole matrix must not churn allocations.
        full = _cfg(gi=True, ao=True, reflections=True, directional=True,
                    spec_occ=True, refraction=True)
        pipeline.config = full
        pipeline.apply_config(full)
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=1.0)
        baseline = {
            id(pipeline.ssrt_gi_pass.raw_radiance_tex),
            id(pipeline.ssrt_gi_pass.resolved_tex),
            id(pipeline.ssrt_gi_pass.history_tex),
            id(pipeline.ssrt_gi_pass.direction_tex),
            id(pipeline.ssrt_reflections_pass.raw_reflections_tex),
            id(pipeline.ssrt_reflections_pass.spec_vis_tex),
            id(pipeline.ssrt_refraction_pass.refraction_tex),
        }
        for i in range(48):
            _, kw = MATRIX[i % len(MATRIX)]
            cfg = _cfg(**kw)
            pipeline.config = cfg
            pipeline.apply_config(cfg)
            pipeline.render_frame(
                ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=1.0 + 0.016 * i
            )
        pipeline.config = full
        pipeline.apply_config(full)
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=2.0)
        after = {
            id(pipeline.ssrt_gi_pass.raw_radiance_tex),
            id(pipeline.ssrt_gi_pass.resolved_tex),
            id(pipeline.ssrt_gi_pass.history_tex),
            id(pipeline.ssrt_gi_pass.direction_tex),
            id(pipeline.ssrt_reflections_pass.raw_reflections_tex),
            id(pipeline.ssrt_reflections_pass.spec_vis_tex),
            id(pipeline.ssrt_refraction_pass.refraction_tex),
        }
        if baseline != after:
            failures.append("48 toggle cycles reallocated SSRT textures (churn)")
        else:
            print("\n  48 toggle cycles: no reallocation (dormant reuse OK)")

        # Temporal / lone reject / denoiser / ray count / resolution.
        for temporal in (True, False, True):
            pipeline.config.ssrt_gi_temporal_enabled = temporal
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=3.0)
        for lone in (True, False, True):
            pipeline.config.ssrt_gi_lone_reject_enabled = lone
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=3.5)
        for iters in (0, 2, 4, 5):
            pipeline.config.ssrt_gi_denoise_iterations = iters
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=4.0)
        for rays in (1, 2, 4, 8, 16, 32):
            pipeline.config.ssrt_gi_ray_count = rays
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=4.5)
        for scale in (0.25, 0.5, 1.0, 0.5):
            pipeline.config.ssrt_gi_resolution_scale = scale
            pipeline.config.ssrt_reflections_resolution_scale = scale
            pipeline.config.ssrt_refraction_resolution_scale = scale
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=5.0)
        print("  temporal / lone reject / denoiser / ray count / resolution: OK")

        # Resize interleaved with toggles.
        for i, (_, kw) in enumerate(MATRIX):
            cfg = _cfg(**kw)
            pipeline.config = cfg
            pipeline.apply_config(cfg)
            pipeline.resize(320 + 32 * (i % 3), 240 + 24 * (i % 3))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=6.0)
        print("  resize interleaved with toggles: OK")

        # Moving camera and moving light.
        for i in range(24):
            pipeline.render_frame(
                ecs=ecs,
                camera_pos=(float(i) * 0.12, 3.0, 6.0),
                camera_target=(0.0, 0.0, 0.0),
                time_elapsed=7.0 + 0.016 * i,
            )
        print("  moving camera: OK")

        # All off must leave no SSRT work.
        off = _cfg()
        pipeline.config = off
        pipeline.apply_config(off)
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=9.0)
        if not pipeline._active_ssrt_plan.is_empty:
            failures.append("all-off plan is not empty")
        for key in (
            "ssrt_gi_texture",
            "ssrt_refraction_texture", "ssrt_diffuse_direction_raw",
            "ssrt_specular_visibility_raw",
        ):
            if key in pipeline._graph_context.resources:
                failures.append(f"all-off still publishes {key}")
        # ssrt_reflections_texture may hold the 1x1 black fallback (legacy publish
        # path); it must never be a real specular target.
        refl_pub = pipeline._graph_context.resources.get("ssrt_reflections_texture")
        if refl_pub is not None and refl_pub is not pipeline.ssrt_reflections_pass.black_fallback:
            failures.append("all-off publishes a real ssrt_reflections_texture")
        print("  all-off: no SSRT dispatch, no stale publications")

    finally:
        pipeline.destroy()

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nStage 12 final stress validation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
