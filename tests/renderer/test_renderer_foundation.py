import numpy as np

import engine
from pymordial_renderer import (
    FirstPartyRenderer,
    RendererSettings,
    RendererMaterial,
    ShadingModel,
    AlphaMode,
    RenderLight,
    ShaderVariantCache,
    ShaderVariantKey,
    ShadowSystem,
    SurfaceData,
)
from pymordial_animation import Skeleton, SkeletonBone, BoneTransform, Pose
from pymordial_renderer.animation import pose_to_skin_palette


def test_surface_and_variant_contracts():
    surface = SurfaceData()
    assert surface.base_color == (1.0, 1.0, 1.0, 1.0)
    cache = ShaderVariantCache()
    key = ShaderVariantKey(ShadingModel.STANDARD_PBR)
    program = cache.get_or_create(key, lambda k: "pbr")
    assert program == "pbr"
    assert cache.get_or_create(key, lambda k: "other") == "pbr"
    assert len(cache) == 1


def test_render_scene_static_extraction():
    ecs = engine.World()
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    app = engine.Application(engine.AppConfig(name="renderer", headless=True))
    gfx = app.start_graphics(headless=True)
    renderer = FirstPartyRenderer(gfx, ecs, RendererSettings())
    mesh = renderer.create_box_mesh()
    material = RendererMaterial("pbr", base_color=(0.8, 0.2, 0.1, 1.0), roughness=0.4)
    renderer.register_entity(entity, mesh, material)
    scene = renderer.extract_scene()
    assert len(scene.instances) == 1
    assert scene.instances[0].mesh == mesh
    view = scene.create_view(engine.PerspectiveCamera(), (64, 64))
    assert len(view.visible_instances) == 1
    renderer.shutdown()
    app.shutdown()


def test_registered_lights_survive_extraction():
    """Independently registered scene lights must survive ECS instance extraction.

    Regression test: extract_from_ecs() previously cleared self.lights, dropping
    all registered lights so the renderer received zero lights and direct
    lighting fell back to zero intensity.
    """
    ecs = engine.World()
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    app = engine.Application(engine.AppConfig(name="renderer-lights", headless=True))
    gfx = app.start_graphics(headless=True)
    renderer = FirstPartyRenderer(gfx, ecs, RendererSettings())
    mesh = renderer.create_box_mesh()
    material = RendererMaterial("pbr", base_color=(0.8, 0.2, 0.1, 1.0))
    renderer.register_entity(entity, mesh, material)

    # Register two lights independently of ECS.
    renderer.register_scene_light(RenderLight(
        kind="directional", direction=(0.0, -1.0, 0.0),
        color=(1.0, 1.0, 1.0), intensity=3.0,
    ))
    renderer.register_scene_light(RenderLight(
        kind="point", position=(5.0, 5.0, 5.0),
        color=(1.0, 0.0, 0.0), intensity=2.0, radius=10.0,
    ))

    # First extraction: both lights survive.
    scene = renderer.extract_scene()
    assert len(scene.lights) == 2, f"expected 2 lights, got {len(scene.lights)}"
    view = scene.create_view(engine.PerspectiveCamera(), (64, 64))
    assert len(view.lights) == 2, f"expected 2 view lights, got {len(view.lights)}"

    # Second extraction: no duplicate lights.
    scene = renderer.extract_scene()
    assert len(scene.lights) == 2, f"expected 2 lights after re-extract, got {len(scene.lights)}"
    view = scene.create_view(engine.PerspectiveCamera(), (64, 64))
    assert len(view.lights) == 2, f"expected 2 view lights after re-extract, got {len(view.lights)}"

    # Explicit clearing still works.
    renderer.clear_scene_lights()
    scene = renderer.extract_scene()
    assert len(scene.lights) == 0, f"expected 0 lights after clear, got {len(scene.lights)}"

    renderer.shutdown()
    app.shutdown()


def test_skin_palette_from_animation_pose():
    skeleton = Skeleton((
        SkeletonBone("root"),
        SkeletonBone("child", "root"),
    ))
    pose = Pose(skeleton)
    pose.set_local("child", BoneTransform(translation=(1.0, 2.0, 0.0)))
    palette = pose_to_skin_palette(pose)
    assert palette.shape == (64, 16)
    assert np.any(palette[1, :] != np.eye(4, dtype=np.float32).reshape(-1))


def test_shadow_system_cache_and_diagnostics():
    shadows = ShadowSystem(512)
    assert shadows.allocate_directional(("light", 1))
    assert shadows.allocate_directional(("light", 1))
    assert shadows.diagnostics.cached == 1
    shadows.mark_rendered(2)
    snapshot = shadows.snapshot()
    assert snapshot["rendered"] == 2
    assert snapshot["directional_allocations"] == 1


def test_renderer_headless_readback_is_not_clear_only():
    app = engine.Application(engine.AppConfig(name="renderer-readback", headless=True))
    gfx = app.start_graphics(headless=True)
    ecs = engine.World()
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (2.0, 2.0, 2.0))
    renderer = FirstPartyRenderer(gfx, ecs, RendererSettings(exposure=1.0, fxaa_enabled=True))
    mesh = renderer.create_box_mesh()
    renderer.register_entity(
        entity,
        mesh,
        RendererMaterial("test-pbr", base_color=(0.8, 0.2, 0.1, 1.0), metallic=0.2, roughness=0.5),
    )
    renderer.register_scene_light(RenderLight(
        kind="directional",
        direction=(0.0, -1.0, 0.0),
        color=(1.0, 1.0, 1.0),
        intensity=3.0,
        cast_shadow=True,
    ))
    renderer.initialize()
    renderer.extract_scene()
    camera = engine.PerspectiveCamera(position=np.array([0.0, 3.0, 8.0], dtype=np.float32),
                                      target=np.array([0.0, 0.0, 0.0], dtype=np.float32))
    view = renderer.create_view(camera)
    diagnostics = renderer.render_frame(view)
    data = gfx.readback(renderer._hdr_target)
    pixels = np.frombuffer(data, dtype=np.uint8)
    assert pixels.size == 1280 * 720 * 4
    assert diagnostics.visible_instances == 1
    assert diagnostics.batches == 1
    assert diagnostics.draw_submissions >= 2
    assert renderer._hdr_target.color_texture is not None
    renderer.shutdown()
    app.shutdown()
