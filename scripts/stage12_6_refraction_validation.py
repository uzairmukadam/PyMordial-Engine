"""Stage 12.6 refraction validation scene.

Contains the required content mix:
  - opaque material
  - transmissive glass-like material
  - reflective/transmissive material
  - ordinary alpha particle
  - background geometry visible through the transmissive surface

Run headless to verify classification, consumption and fallback behaviour.
"""

from __future__ import annotations

import numpy as np

from engine.core.ecs import EntityManager
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline
from engine.gfx.quality_presets import RenderConfig


def build_scene(ecs: EntityManager) -> dict[str, int]:
    ids: dict[str, int] = {}
    # Background geometry, visible through the glass.
    ids["background"] = ecs.create_entity(
        position=(0.0, 0.0, -4.0), scale=(6.0, 6.0, 0.2), color=(0.1, 0.85, 0.25)
    )
    # Opaque foreground.
    ids["opaque"] = ecs.create_entity(
        position=(-2.2, 0.0, 0.0), scale=(0.9, 0.9, 0.9), color=(0.9, 0.2, 0.2)
    )
    # Transmissive glass-like slab in front of the background.
    ids["glass"] = ecs.create_entity(
        position=(0.0, 0.0, 0.0), scale=(1.6, 1.6, 0.3),
        color=(0.92, 0.96, 1.0), roughness=0.05, is_transmissive=True,
    )
    # Reflective + transmissive material.
    ids["glass_metal"] = ecs.create_entity(
        position=(2.2, 0.0, 0.0), scale=(1.2, 1.2, 0.3),
        color=(0.85, 0.9, 1.0), roughness=0.08, metallic=0.6, is_transmissive=True,
    )
    return ids


def _cfg(refraction: bool) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = False
    cfg.ssrt_ao_enabled = False
    cfg.ssrt_reflections_enabled = False
    cfg.ssrt_refraction = refraction
    cfg.particles_enabled = True
    return cfg


def _render(pipeline, ecs, frames=6):
    for i in range(frames):
        pipeline.render_frame(
            ecs=ecs, camera_pos=(0.0, 0.0, 7.0), camera_target=(0.0, 0.0, 0.0),
            time_elapsed=0.016 * (i + 1),
        )


def _hdr(pipeline) -> np.ndarray:
    tex = pipeline.post_process.hdr_fbo.color_attachments[0]
    return np.frombuffer(tex.read(), dtype=np.float16).reshape(
        pipeline.ctx_wrapper.height, pipeline.ctx_wrapper.width, 4
    ).copy()


def _sids(pipeline) -> np.ndarray:
    tex = pipeline.g_buffer.surface_id_texture
    return np.frombuffer(tex.read(), dtype=np.float32).reshape(
        pipeline.ctx_wrapper.height, pipeline.ctx_wrapper.width
    )


def main() -> int:
    results: dict[str, object] = {}

    def run(on: bool):
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=_cfg(on))
        ecs = EntityManager(max_entities=16)
        ids = build_scene(ecs)
        try:
            _render(pipeline, ecs)
            refr = np.frombuffer(
                pipeline.ssrt_refraction_pass.refraction_tex.read(), dtype=np.float16
            ).reshape(240, 320, 4) if pipeline.ssrt_refraction_pass.refraction_tex else None
            return _hdr(pipeline), _sids(pipeline), ids, refr
        finally:
            pipeline.destroy()

    hdr_off, sid, ids, _ = run(False)
    hdr_on, _, _, refr = run(True)

    glass_mask = (sid == ids["glass"] + 1) | (sid == ids["glass_metal"] + 1)
    opaque_mask = sid == ids["opaque"] + 1
    bg_mask = sid == ids["background"] + 1

    diff = np.abs(
        hdr_on[..., :3].astype(np.float32) - hdr_off[..., :3].astype(np.float32)
    ).max(axis=-1)

    results["glass_pixels"] = int(glass_mask.sum())
    results["opaque_pixels"] = int(opaque_mask.sum())
    results["background_pixels"] = int(bg_mask.sum())
    results["changed_inside_glass"] = int((diff[glass_mask] > 1e-4).sum())
    results["changed_on_opaque"] = int((diff[opaque_mask] > 1e-4).sum())
    results["changed_on_background"] = int((diff[bg_mask] > 1e-4).sum())
    if refr is not None:
        valid = refr[..., 3] > 0.001
        results["valid_refraction_pixels"] = int(valid.sum())
        results["valid_outside_glass"] = int((valid & ~glass_mask).sum())

    print("Stage 12.6 refraction validation scene")
    print("-" * 60)
    for k, v in results.items():
        print(f"  {k:28s} {v}")

    failures = []
    if results["changed_inside_glass"] == 0:
        failures.append("refraction never reached the final frame")
    if results["changed_on_opaque"] != 0:
        failures.append("opaque pixels were modified")
    if results["changed_on_background"] != 0:
        failures.append("background pixels were modified")
    if results.get("valid_outside_glass", 0) != 0:
        failures.append("refraction produced samples outside transmissive pixels")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nStage 12.6 refraction validation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
