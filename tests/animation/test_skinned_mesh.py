"""Tests for skinned mesh upload and FK-driven rendering."""

import numpy as np

import engine
from engine.animation import Pose, Skeleton, Bone
from engine.graphics.renderer import Renderer, RendererSettings, RendererMaterial
from engine.resources.mesh_format import build_skinned_cpu_mesh


def _skinned_box_mesh():
    # Two triangles, all vertices bound to bone 0.
    positions = np.array(
        [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    normals = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    joints = np.zeros((3, 4), dtype=np.float32)
    weights = np.zeros((3, 4), dtype=np.float32)
    weights[:, 0] = 1.0
    return build_skinned_cpu_mesh(positions, normals, uvs, indices, joints, weights)


def test_skinned_mesh_uploads_and_renders_with_fk_palette():
    app = engine.Application(engine.AppConfig(name="skinned-test", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=128, height=72)
        renderer = Renderer(gfx, app.ecs, RendererSettings())
        renderer.initialize()

        mesh = gfx.create_mesh_from_cpu(_skinned_box_mesh())
        material = RendererMaterial("skin", base_color=(0.3, 0.6, 0.9, 1.0))

        skeleton = Skeleton(
            "char",
            [
                Bone("root"),
                Bone("bone", 0, rest_translation=(0.0, 1.0, 0.0)),
            ],
        )
        pose = Pose(skeleton)
        palette = pose.skin_palette()

        app.start_world()
        entity = app.world.create_entity()
        app.ecs.add_transform(entity)
        app.ecs.set_trs(entity, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        renderer.register_entity(
            entity, mesh, material, skinned=True, skin_palette=palette
        )

        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 1.0, 3.0], dtype=np.float32),
            target=np.array([0.0, 0.5, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)
        renderer.render_frame(view)
        renderer.shutdown()
        gfx.destroy_mesh(mesh)
    finally:
        app.shutdown()
