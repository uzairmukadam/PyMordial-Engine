"""Headless regression test: transmissive glass must produce visible output."""

import numpy as np

import engine
from engine.graphics.renderer import (
    FirstPartyRenderer,
    RendererMaterial,
    RendererSettings,
    RenderLight,
)


def test_transmissive_glass_produces_refraction_output():
    app = engine.Application(engine.AppConfig(name="refraction-test", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=160, height=90)
        ecs = engine.World()

        def add_box(pos, scale):
            entity = ecs.create_entity()
            ecs.add_transform(entity)
            ecs.set_trs(entity, pos, (0.0, 0.0, 0.0, 1.0), scale)
            return entity

        background = add_box((0.0, 0.0, -3.0), (4.0, 3.0, 0.2))
        glass = add_box((0.0, 0.0, 0.0), (0.9, 0.9, 0.9))

        settings = RendererSettings()
        renderer = FirstPartyRenderer(gfx, ecs, settings)
        box_mesh = renderer.create_box_mesh()
        renderer.register_entity(
            background,
            box_mesh,
            RendererMaterial("bg", base_color=(0.2, 0.6, 0.9, 1.0), roughness=0.5),
        )
        renderer.register_entity(
            glass,
            box_mesh,
            RendererMaterial(
                "glass",
                base_color=(0.55, 0.82, 1.0, 1.0),
                roughness=0.03,
                transmission=1.0,
                ior=1.5,
                thickness=0.9,
                absorption_color=(0.35, 0.75, 1.0),
                absorption_distance=0.8,
            ),
        )
        renderer.register_scene_light(
            RenderLight(
                kind="directional",
                direction=(0.0, -1.0, -0.5),
                color=(1.0, 1.0, 1.0),
                intensity=3.0,
            )
        )
        renderer.initialize()
        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 0.0, 5.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)
        renderer.render_frame(view)

        gpu = renderer.ssrt_gpu
        assert gpu is not None
        assert gpu.diagnostics.get("transmissive_count", 0) >= 1
        target = gpu.resources().refraction_radiance
        assert target is not None
        pixels = gfx.readback(target)
        data = np.frombuffer(pixels, dtype=np.uint8).reshape(90, 160, 4)
        visible = data[data[:, :, 3] > 0]
        assert visible.size > 0, "refraction pass produced no glass pixels"
        assert visible[:, :3].max() > 0, "glass refraction output is black"
        renderer.shutdown()
    finally:
        app.shutdown()


def test_occluded_glass_does_not_draw_over_opaque_geometry():
    app = engine.Application(engine.AppConfig(name="refraction-depth", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=160, height=90)
        ecs = engine.World()

        def add_box(pos, scale, mat):
            entity = ecs.create_entity()
            ecs.add_transform(entity)
            ecs.set_trs(entity, pos, (0.0, 0.0, 0.0, 1.0), scale)
            return entity, mat

        renderer = FirstPartyRenderer(gfx, ecs, RendererSettings())
        box_mesh = renderer.create_box_mesh()
        blocker = add_box(
            (0.0, 0.0, 1.0), (1.5, 1.5, 0.2),
            RendererMaterial("blocker", base_color=(0.5, 0.4, 0.3, 1.0)),
        )
        glass = add_box(
            (0.0, 0.0, -1.0), (1.0, 1.0, 1.0),
            RendererMaterial(
                "glass",
                base_color=(0.8, 0.9, 1.0, 1.0),
                transmission=1.0,
                ior=1.5,
                thickness=0.5,
            ),
        )
        renderer.register_entity(blocker[0], box_mesh, blocker[1])
        renderer.register_entity(glass[0], box_mesh, glass[1])
        renderer.initialize()
        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 0.0, 5.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)
        renderer.render_frame(view)

        gpu = renderer.ssrt_gpu
        refraction = np.frombuffer(
            gfx.readback(gpu.resources().refraction_radiance), dtype=np.uint8
        ).reshape(90, 160, 4)
        # The glass is fully behind the opaque blocker, so the refraction pass
        # must reject it (alpha mask 0) and the composition must not draw it.
        assert int(refraction[:, :, 3].max()) == 0
        renderer.shutdown()
    finally:
        app.shutdown()


def test_refraction_bends_background_stripes():
    app = engine.Application(engine.AppConfig(name="refraction-bend", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=200, height=120)
        ecs = engine.World()

        def add_box(pos, scale):
            entity = ecs.create_entity()
            ecs.add_transform(entity)
            ecs.set_trs(entity, pos, (0.0, 0.0, 0.0, 1.0), scale)
            return entity

        colors = [
            (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (1.0, 1.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0),
        ]
        settings = RendererSettings()
        renderer = FirstPartyRenderer(gfx, ecs, settings)
        box_mesh = renderer.create_box_mesh()
        for index, color in enumerate(colors):
            entity = add_box((-2.5 + index, 0.0, -3.0), (0.5, 2.0, 0.1))
            renderer.register_entity(
                entity,
                box_mesh,
                RendererMaterial(
                    f"bg{index}",
                    shading_model=engine.graphics.renderer.ShadingModel.UNLIT,
                    base_color=(color[0], color[1], color[2], 1.0),
                ),
            )
        glass = add_box((0.0, 0.0, 0.0), (0.9, 0.9, 0.3))
        renderer.register_entity(
            glass,
            box_mesh,
            RendererMaterial(
                "glass",
                base_color=(0.9, 0.95, 1.0, 1.0),
                roughness=0.03,
                transmission=1.0,
                ior=1.5,
                thickness=0.9,
                absorption_color=(0.95, 0.97, 1.0),
                absorption_distance=5.0,
            ),
        )
        renderer.initialize()
        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([1.8, 0.6, 4.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            near=0.1,
            far=100.0,
        )
        view = renderer.create_view(camera)
        renderer.render_frame(view)

        gpu = renderer.ssrt_gpu
        refraction = np.frombuffer(
            gfx.readback(gpu.resources().refraction_radiance), dtype=np.uint8
        ).reshape(120, 200, 4)
        background = np.frombuffer(
            gfx.readback(renderer._direct_radiance_snapshot_target), dtype=np.uint8
        ).reshape(120, 200, 4)
        mask = refraction[:, :, 3] > 0
        assert int(mask.sum()) > 0
        diff = np.abs(
            refraction[:, :, :3].astype(np.int32) - background[:, :, :3].astype(np.int32)
        ).mean(axis=2)
        # A real refracted sample moves across stripe boundaries, producing a
        # large difference from the unrefracted background at many pixels.
        assert int((diff[mask] > 40).sum()) > 50
        renderer.shutdown()
    finally:
        app.shutdown()
