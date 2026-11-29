"""Stage 12 per-feature benchmarks.

Measures baseline vs feature-enabled vs feature-disabled-again for each Stage 12
feature, verifying that disabling returns to baseline behaviour and that no
unrelated transport output is forced.
"""

from __future__ import annotations

import statistics
import time

from engine.core.ecs import EntityManager
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline
from engine.gfx.quality_presets import RenderConfig

WARMUP = 45
MEASURED = 90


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
    cfg.gi_mode = kw.get("gi", "OFF")
    cfg.ao_mode = kw.get("ao", "OFF")
    cfg.ssr_enabled = kw.get("ssr", False)
    cfg.ssrt_ao_directional = kw.get("directional", False)
    cfg.ssrt_specular_occlusion = kw.get("spec_occ", False)
    cfg.ssrt_contact_shadows = kw.get("contact", False)
    cfg.ssrt_refraction = kw.get("refraction", False)
    cfg.amrgi_ray_count = 4
    cfg.amrgi_denoise_iterations = 2
    cfg.amrgi_resolution_scale = 0.5
    return cfg


def _measure(pipeline, ctx, ecs) -> tuple[float, float]:
    for i in range(WARMUP):
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.016 * i)
    ctx.ctx.finish()
    samples: list[float] = []
    for i in range(MEASURED):
        t0 = time.perf_counter()
        pipeline.render_frame(
            ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.016 * (WARMUP + i)
        )
        ctx.ctx.finish()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples), statistics.quantiles(samples, n=20)[-1]


def main() -> int:
    print(f"{'scenario':34s} {'median ms':>10s} {'p95 ms':>8s}  active families")
    print("-" * 104)

    # Each row: (label, base kwargs, feature kwargs)
    rows = [
        ("baseline (all off)", dict(), dict()),
        ("GI only", dict(), dict(gi="AMRGI")),
        ("GI + bent direction (dirAO)", dict(gi="AMRGI"), dict(gi="AMRGI", ao="SSRT", directional=True)),
        ("SSR only", dict(), dict(ssr=True)),
        ("SSR + specular occlusion", dict(ssr=True), dict(ssr=True, spec_occ=True)),
        ("contact shadows only", dict(), dict(contact=True)),
        ("refraction only", dict(), dict(refraction=True)),
        ("GI + AO + SSR", dict(), dict(gi="AMRGI", ao="SSRT", ssr=True)),
        ("full Stage 12", dict(), dict(
            gi="AMRGI", ao="SSRT", ssr=True, directional=True,
            spec_occ=True, contact=True, refraction=True,
        )),
    ]

    for label, _, kw in rows:
        ctx = RenderContext.create_headless(width=1280, height=720)
        pipeline = RenderPipeline(ctx, config=_cfg(**kw))
        ecs = _scene()
        try:
            median, p95 = _measure(pipeline, ctx, ecs)
            plan = pipeline._active_ssrt_plan
            fams = ",".join(
                name for name, on in plan.family_states().items() if on
            ) or "none"
            print(f"{label:34s} {median:10.3f} {p95:8.3f}  {fams}")
        finally:
            pipeline.destroy()

    # Disable-again check: enabling then disabling must return to baseline.
    print("\nDisable-again verification (feature ON -> OFF):")
    for label, kw in (
        ("bent direction", dict(gi="AMRGI", ao="SSRT", directional=True)),
        ("specular occlusion", dict(ssr=True, spec_occ=True)),
        ("contact shadows", dict(contact=True)),
        ("refraction", dict(refraction=True)),
    ):
        ctx = RenderContext.create_headless(width=1280, height=720)
        pipeline = RenderPipeline(ctx, config=_cfg(**kw))
        ecs = _scene()
        try:
            on_median, _ = _measure(pipeline, ctx, ecs)
            off = _cfg()
            pipeline.config = off
            pipeline.apply_config(off)
            off_median, _ = _measure(pipeline, ctx, ecs)
            plan = pipeline._active_ssrt_plan
            print(
                f"  {label:22s} on={on_median:7.3f} ms  off={off_median:7.3f} ms  "
                f"plan_empty={plan.is_empty}"
            )
        finally:
            pipeline.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
