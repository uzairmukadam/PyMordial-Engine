"""Tests for the debug-menu plumbing of the SSRT feature toggles.

Pins the properties that make the F2 panel usable:

* the SSRT feature toggles survive a to_dict/from_dict round trip,
* every SSRT combination renders finite output.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.core.ecs import EntityManager
from engine.debug.engine_tweaks import EngineTweaks
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline


class TestSSRTFeatureToggles:
    def test_toggles_round_trip(self):
        et = EngineTweaks()
        et.ssrt_gi_enabled = False
        et.ssrt_ao_enabled = True
        et.ssrt_reflections_enabled = False
        data = et.to_dict()
        assert data["ssrt_gi_enabled"] is False
        assert data["ssrt_ao_enabled"] is True
        assert data["ssrt_reflections_enabled"] is False

        et2 = EngineTweaks()
        et2.from_dict(data)
        assert et2.ssrt_gi_enabled is False
        assert et2.ssrt_ao_enabled is True
        assert et2.ssrt_reflections_enabled is False


class TestSSRTFeatureRendering:
    @pytest.fixture
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def _scene(self, ecs: EntityManager) -> None:
        ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.7, 0.7, 0.7))
        ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.9, 0.2, 0.2))

    def test_all_ssrt_combinations_render_finite_output(self, render_ctx: RenderContext):
        pipeline = RenderPipeline(render_ctx)
        try:
            et = EngineTweaks()
            et.apply_to_pipeline(pipeline, force=True)

            ecs = EntityManager(max_entities=10)
            self._scene(ecs)

            for gi, ao, refl in (
                (False, False, False),
                (True, False, False),
                (False, True, False),
                (False, False, True),
                (True, True, False),
                (True, False, True),
                (False, True, True),
                (True, True, True),
            ):
                et.ssrt_gi_enabled = gi
                et.ssrt_ao_enabled = ao
                et.ssrt_reflections_enabled = refl
                et.apply_to_pipeline(pipeline, force=True)
                for i in range(3):
                    pipeline.render_frame(
                        ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016 * (i + 1)
                    )
                img = np.frombuffer(
                    pipeline.post_process.final_fbo.read(components=3, dtype="f1"), dtype=np.uint8
                )
                assert np.all(np.isfinite(img))
                assert img.mean() > 0.0
        finally:
            pipeline.destroy()
