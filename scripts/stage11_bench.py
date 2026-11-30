"""Stage 11 mode benchmarks: verify demand-driven SSRT behaviour.

Measures per-mode GPU cost and reports the active plan/resource state so the
demand-driven behaviour is observable, not just asserted.
"""

from __future__ import annotations

import statistics
import time

from engine.core.ecs import EntityManager
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline
from engine.gfx.quality_presets import RenderConfig

WARMUP = 60
MEASURED = 120

MODES = [
    ("all off", False, False, False),
    ("SSRT-GI only", True, False, False),
    ("SSRT-AO only", False, True, False),
    ("SSRT-Reflections only", False, False, True),
    ("SSRT-GI + SSRT-AO", True, True, False),
    ("SSRT-GI + SSRT-AO + Reflections", True, True, True),
]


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
    cfg.ssrt_gi_resolution_scale = 0.5
    cfg.ssrt_reflections_resolution_scale = 1.0
    return cfg


def main() -> int:
    print(f"{'mode':16s} {'median ms':>10s} {'p95 ms':>8s}  plan")
    print("-" * 78)
    for label, gi, ao, reflections in MODES:
        ctx = RenderContext.create_headless(width=1280, height=720)
        pipeline = RenderPipeline(ctx, config=_cfg(gi, ao, reflections))
        ecs = _scene()
        try:
            for i in range(WARMUP):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.016 * i
                )
            ctx.ctx.finish()
            samples: list[float] = []
            for i in range(MEASURED):
                t0 = time.perf_counter()
                pipeline.render_frame(
                    ecs=ecs,
                    camera_pos=(0.0, 3.0, 6.0),
                    time_elapsed=0.016 * (WARMUP + i),
                )
                ctx.ctx.finish()
                samples.append((time.perf_counter() - t0) * 1000.0)
            median = statistics.median(samples)
            p95 = statistics.quantiles(samples, n=20)[-1]
            plan = pipeline._active_ssrt_plan
            print(
                f"{label:16s} {median:10.3f} {p95:8.3f}  "
                f"diffuse={plan.diffuse_active!s:5s} specular={plan.specular_active!s:5s} "
                f"shared={plan.shares_diffuse!s:5s} "
                f"trace={pipeline.ssrt_gi_pass.trace_state.value:6s} "
                f"gi={pipeline.ssrt_gi_pass.gi_state.value:6s} "
                f"spec={pipeline.ssrt_reflections_pass.resource_state.value}"
            )
        finally:
            pipeline.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
