"""Light demo project using Core + Input Actions + Camera + Level.

Run interactively:
    python -m core_demo.main

Headless smoke:
    python -m core_demo.main --headless --frames 3
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import engine
from engine.graphics.renderer import (
    FirstPartyRenderer,
    RendererMaterial,
    RendererSettings,
    RenderLight,
    ShadingModel,
)
from engine.resources.mesh_format import build_cpu_mesh

from pymordial_input_actions import (
    ActionBinding,
    ActionMap,
    ActionSet,
    ActionValueType,
    InputActionsModule,
)
from pymordial_camera import CameraMode, CameraRig, CameraRigModule
from pymordial_character import CharacterController, CharacterModule, CharacterSettings
from pymordial_level import Level, LevelManager


def build_actions() -> ActionSet:
    gameplay = ActionMap("gameplay")
    gameplay.bind(
        "move",
        ActionValueType.AXIS_2D,
        ActionBinding.key_composite(engine.Key.W, engine.Key.S, axis="y"),
        ActionBinding.key_composite(engine.Key.D, engine.Key.A, axis="x"),
        ActionBinding.gamepad_axis(engine.GamepadAxis.LEFT_X),
        ActionBinding.gamepad_axis(engine.GamepadAxis.LEFT_Y),
    )
    gameplay.bind(
        "camera",
        ActionValueType.AXIS_2D,
        ActionBinding.mouse_delta("delta"),
        ActionBinding.gamepad_axis(engine.GamepadAxis.RIGHT_X),
        ActionBinding.gamepad_axis(engine.GamepadAxis.RIGHT_Y),
    )
    gameplay.bind(
        "jump",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.SPACE),
        ActionBinding.gamepad_button(engine.GamepadButton.SOUTH),
    )
    gameplay.bind(
        "sprint",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.LSHIFT),
        ActionBinding.gamepad_button(engine.GamepadButton.LEFT_BUMPER),
    )
    gameplay.bind(
        "descend",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.LCTRL),
        ActionBinding.gamepad_button(engine.GamepadButton.RIGHT_BUMPER),
    )
    return ActionSet([gameplay])


def _pyramid_geometry():
    """Build an outward-facing, flat-shaded pyramid (per-face vertices)."""
    a = (-1.0, 0.0, -1.0)
    b = (1.0, 0.0, -1.0)
    c = (1.0, 0.0, 1.0)
    d = (-1.0, 0.0, 1.0)
    apex = (0.0, 1.6, 0.0)
    # CCW winding when viewed from outside (outward normals).
    triangles = [
        (a, apex, b),  # -Z
        (b, apex, c),  # +X
        (c, apex, d),  # +Z
        (d, apex, a),  # -X
        (a, b, c),     # base
        (a, c, d),     # base
    ]
    vertices = []
    indices = []
    for tri in triangles:
        base = len(vertices)
        vertices.extend(tri)
        indices.extend((base, base + 1, base + 2))
    return np.asarray(vertices, dtype=np.float32), np.asarray(indices, dtype=np.uint32)


def _trimesh_cpu_mesh(vertices, indices, normals=None):
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    idx = np.asarray(indices, dtype=np.uint32).reshape(-1)
    if normals is None:
        normals = np.zeros_like(verts)
        for i0, i1, i2 in idx.reshape(-1, 3):
            n = np.cross(verts[i1] - verts[i0], verts[i2] - verts[i0])
            normals[i0] += n
            normals[i1] += n
            normals[i2] += n
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        lengths[lengths < 1e-8] = 1.0
        normals = (normals / lengths).astype(np.float32)
    else:
        normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    uvs = np.zeros((len(verts), 2), dtype=np.float32)
    return build_cpu_mesh(verts, normals, uvs, idx)


def _flat_cpu_mesh(triangles, center=(0.0, 0.0, 0.0)):
    """Build an outward-facing flat-shaded mesh from triangle point triples."""
    c = np.asarray(center, dtype=np.float32)
    verts = []
    indices = []
    for p0, p1, p2 in triangles:
        p0 = np.asarray(p0, dtype=np.float32)
        p1 = np.asarray(p1, dtype=np.float32)
        p2 = np.asarray(p2, dtype=np.float32)
        n = np.cross(p1 - p0, p2 - p0)
        face_center = (p0 + p1 + p2) / 3.0
        if float(np.dot(n, face_center - c)) < 0.0:
            p1, p2 = p2, p1
        base = len(verts)
        verts.extend((p0, p1, p2))
        indices.extend((base, base + 1, base + 2))
    verts = np.asarray(verts, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.uint32)
    return _trimesh_cpu_mesh(verts, idx)


def _sphere_cpu_mesh(radius=1.0, segments=24, rings=16):
    verts = []
    normals = []
    indices = []
    for i in range(rings + 1):
        theta = math.pi * i / rings
        y = math.cos(theta)
        r = math.sin(theta)
        for j in range(segments + 1):
            phi = 2.0 * math.pi * j / segments
            x = r * math.cos(phi)
            z = r * math.sin(phi)
            verts.append((x * radius, y * radius, z * radius))
            normals.append((x, y, z))
    for i in range(rings):
        for j in range(segments):
            a = i * (segments + 1) + j
            b = a + 1
            c = a + (segments + 1)
            d = c + 1
            indices.extend((a, b, c, b, d, c))
    return _trimesh_cpu_mesh(verts, indices, normals)


def _capsule_cpu_mesh(radius, half_height, segments=24, rings=8):
    profile = []  # (y, r, normal_center_y or None)
    for i in range(rings + 1):
        ang = (math.pi / 2.0) * i / rings
        profile.append(
            (half_height + radius * math.cos(ang), radius * math.sin(ang), half_height)
        )
    cyl_rings = 4
    for i in range(1, cyl_rings + 1):
        y = half_height - (2.0 * half_height) * i / cyl_rings
        profile.append((y, radius, None))
    for i in range(1, rings + 1):
        ang = math.pi / 2.0 + (math.pi / 2.0) * i / rings
        profile.append(
            (-half_height + radius * math.cos(ang), radius * math.sin(ang), -half_height)
        )

    verts = []
    normals = []
    indices = []
    for y, r, center_y in profile:
        for j in range(segments + 1):
            phi = 2.0 * math.pi * j / segments
            x = r * math.cos(phi)
            z = r * math.sin(phi)
            verts.append((x, y, z))
            if center_y is None:
                nx, ny, nz = x, 0.0, z
            else:
                nx, ny, nz = x, y - center_y, z
            length = math.sqrt(nx * nx + ny * ny + nz * nz)
            if length < 1e-8:
                nx, ny, nz = 0.0, (1.0 if y >= 0.0 else -1.0), 0.0
                length = 1.0
            normals.append((nx / length, ny / length, nz / length))
    rows = len(profile)
    for i in range(rows - 1):
        for j in range(segments):
            a = i * (segments + 1) + j
            b = a + 1
            c = a + (segments + 1)
            d = c + 1
            indices.extend((a, b, c, b, d, c))
    return _trimesh_cpu_mesh(verts, indices, normals)


def _octahedron_vertices(s=0.7):
    return np.array(
        [
            [s, 0.0, 0.0],
            [-s, 0.0, 0.0],
            [0.0, s, 0.0],
            [0.0, -s, 0.0],
            [0.0, 0.0, s],
            [0.0, 0.0, -s],
        ],
        dtype=np.float32,
    )


def _octahedron_triangles(s=0.7):
    xp, xn, yp, yn, zp, zn = _octahedron_vertices(s)
    return [
        (xp, yp, zp), (zp, yp, xn), (xn, yp, zn), (zn, yp, xp),
        (xp, zn, yn), (zn, xn, yn), (xn, zp, yn), (zp, xp, yn),
    ]


def _ramp_geometry():
    """Return outward-facing flat triangles for a simple wedge ramp."""
    p0 = (-0.8, 0.0, -0.8)
    p1 = (0.8, 0.0, -0.8)
    p2 = (0.8, 0.0, 0.8)
    p3 = (-0.8, 0.0, 0.8)
    p4 = (-0.8, 0.8, -0.8)
    p5 = (0.8, 0.8, -0.8)
    tris = [
        (p0, p1, p5), (p0, p5, p4),   # back
        (p0, p3, p2), (p0, p2, p1),   # bottom
        (p0, p4, p3),                 # left
        (p1, p2, p5),                 # right
        (p4, p5, p2), (p4, p2, p3),   # slope
    ]
    c = np.mean(np.array([p0, p1, p2, p3, p4, p5], dtype=np.float32), axis=0)
    verts = []
    indices = []
    for a, b, d in tris:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        d = np.asarray(d, dtype=np.float32)
        n = np.cross(b - a, d - a)
        if float(np.dot(n, (a + b + d) / 3.0 - c)) < 0.0:
            b, d = d, b
        base = len(verts)
        verts.extend((a, b, d))
        indices.extend((base, base + 1, base + 2))
    return np.asarray(verts, dtype=np.float32), np.asarray(indices, dtype=np.uint32)


def build_demo(*, headless: bool = False, width: int = 960, height: int = 540):
    app = engine.Application(engine.AppConfig(name="core-demo", headless=headless))

    actions = build_actions()
    app.start_input()
    gfx = app.start_graphics(width=width, height=height, headless=headless)
    if not headless:
        app.input.set_mouse_captured(True)
    app.start_physics()
    app.start_world()

    actions_module = InputActionsModule(actions)
    character_module = CharacterModule()
    camera_module = CameraRigModule()
    level_manager = LevelManager()
    app.add_module_instance(actions_module)
    app.add_module_instance(character_module)
    app.add_module_instance(camera_module)
    app.add_module_instance(level_manager)

    level = Level("arena")
    level.add_spawn_point(engine.SpawnPoint("start", position=(0.0, 1.05, 6.0)))
    level_manager.register(level)
    level.activate(app)

    # Player capsule character.
    character = CharacterController(CharacterSettings())
    player = character.spawn(app, position=level.active_spawn.position)
    character_module.add_character(character)

    shape_materials: dict[str, str] = {}

    def add_box(position, half_extents, material_name, name, **kwargs):
        entity = level.add_box(app, position, half_extents, name=name, **kwargs)
        shape_materials[name] = material_name
        return entity

    def add_sphere(position, radius, material_name, name, **kwargs):
        entity = level.add_sphere(app, position, radius, name=name, **kwargs)
        shape_materials[name] = material_name
        return entity

    def add_capsule(position, radius, half_height, material_name, name, **kwargs):
        entity = level.add_capsule(
            app, position, radius, half_height, name=name, **kwargs
        )
        shape_materials[name] = material_name
        return entity

    def add_trimesh(vertices, indices, position, material_name, name, **kwargs):
        entity = level.add_trimesh(
            app, vertices, indices, position=position, name=name, **kwargs
        )
        shape_materials[name] = material_name
        return entity

    # --- Arena geometry -----------------------------------------------------
    # Polished reflective floor.
    add_box((0.0, -0.5, 0.0), (14.0, 0.5, 14.0), "ground", "ground")
    # Perimeter walls.
    add_box((0.0, 1.5, 14.25), (14.5, 1.5, 0.25), "wall", "wall_n")
    add_box((0.0, 1.5, -14.25), (14.5, 1.5, 0.25), "wall", "wall_s")
    add_box((14.25, 1.5, 0.0), (0.25, 1.5, 14.0), "wall", "wall_e")
    add_box((-14.25, 1.5, 0.0), (0.25, 1.5, 14.0), "wall", "wall_w")
    # Emissive wall trims.
    add_box((0.0, 2.85, 13.9), (13.8, 0.06, 0.06), "emissive_cyan", "trim_n")
    add_box((0.0, 2.85, -13.9), (13.8, 0.06, 0.06), "emissive_cyan", "trim_s")
    add_box((13.9, 2.85, 0.0), (0.06, 0.06, 13.8), "emissive_orange", "trim_e")
    add_box((-13.9, 2.85, 0.0), (0.06, 0.06, 13.8), "emissive_orange", "trim_w")

    # Central raised platform with steps and an emissive core.
    add_box((0.0, 0.4, 0.0), (3.0, 0.4, 3.0), "platform", "platform")
    add_box((0.0, 0.15, 4.2), (1.2, 0.15, 0.3), "platform", "step_1")
    add_box((0.0, 0.35, 3.7), (1.2, 0.35, 0.3), "platform", "step_2")
    add_box((0.0, 0.6, 3.2), (1.2, 0.6, 0.3), "platform", "step_3")
    add_box((0.0, 1.55, 0.0), (0.6, 0.35, 0.6), "emissive_cyan", "core")

    # Corner pillars with emissive caps.
    pillar_positions = ((8.5, 8.5), (-8.5, 8.5), (8.5, -8.5), (-8.5, -8.5))
    for index, (px, pz) in enumerate(pillar_positions):
        add_box((px, 1.6, pz), (0.6, 1.6, 0.6), "wall", f"pillar_{index}")
        cap_material = "emissive_cyan" if index % 2 == 0 else "emissive_orange"
        add_box((px, 3.4, pz), (0.55, 0.12, 0.55), cap_material, f"pillar_cap_{index}")

    # Reflective chrome spheres.
    add_sphere((-5.5, 1.0, -5.5), 1.0, "metal", "chrome_a")
    add_sphere((5.5, 1.0, -5.5), 1.0, "metal", "chrome_b")
    add_sphere((0.0, 1.0, -9.0), 1.0, "metal", "chrome_c")

    # Refractive glass objects.
    add_sphere((5.8, 1.0, 5.8), 1.0, "glass", "glass_ball")
    add_box((-5.8, 0.8, 5.8), (0.8, 0.8, 0.8), "glass", "glass_cube")
    add_capsule((-3.8, 1.1, 5.0), 0.4, 0.7, "glass", "glass_pillar")

    # Extra shapes / interactive target.
    add_box(
        (0.0, 4.5, 0.0),
        (0.4, 0.4, 0.4),
        "emissive_orange",
        "target",
        body_type=engine.BodyType.DYNAMIC,
    )
    pyramid_vertices, pyramid_indices = _pyramid_geometry()
    add_trimesh(pyramid_vertices, pyramid_indices, (8.0, 0.0, 0.0), "trim", "pyramid")
    ramp_vertices, ramp_indices = _ramp_geometry()
    add_trimesh(ramp_vertices, ramp_indices, (-8.0, 0.0, 0.0), "platform", "ramp")
    level.add_convex_hull(
        app, (0.0, 0.7, -5.5), _octahedron_vertices(0.7), name="convex"
    )
    shape_materials["convex"] = "metal"
    spin_box = add_box(
        (2.5, 0.6, 8.5), (0.6, 0.6, 0.6), "metal", "spin_box"
    )

    # --- Renderer and materials --------------------------------------------
    renderer = FirstPartyRenderer(gfx, app.ecs, RendererSettings())
    renderer.initialize()
    box_mesh = renderer.create_box_mesh()
    materials = {
        "ground": RendererMaterial(
            "ground", base_color=(0.09, 0.11, 0.14, 1.0), metallic=0.85, roughness=0.12
        ),
        "wall": RendererMaterial(
            "wall", base_color=(0.16, 0.18, 0.22, 1.0), metallic=0.35, roughness=0.5
        ),
        "platform": RendererMaterial(
            "platform", base_color=(0.18, 0.21, 0.26, 1.0), metallic=0.7, roughness=0.25
        ),
        "trim": RendererMaterial(
            "trim", base_color=(0.08, 0.09, 0.11, 1.0), metallic=0.95, roughness=0.06
        ),
        "metal": RendererMaterial(
            "metal", base_color=(0.82, 0.85, 0.90, 1.0), metallic=1.0, roughness=0.04
        ),
        "emissive_cyan": RendererMaterial(
            "emissive_cyan",
            shading_model=ShadingModel.UNLIT,
            base_color=(0.02, 0.05, 0.07, 1.0),
            emissive=(0.0, 1.1, 1.8),
        ),
        "emissive_orange": RendererMaterial(
            "emissive_orange",
            shading_model=ShadingModel.UNLIT,
            base_color=(0.07, 0.03, 0.02, 1.0),
            emissive=(1.8, 0.65, 0.12),
        ),
        "glass": RendererMaterial(
            "glass",
            base_color=(0.55, 0.82, 1.0, 1.0),
            roughness=0.03,
            transmission=1.0,
            ior=1.5,
            thickness=0.9,
            absorption_color=(0.10, 0.25, 0.35),
            absorption_distance=2.0,
        ),
    }
    player_material = RendererMaterial(
        "player", base_color=(0.95, 0.55, 0.12, 1.0), metallic=0.1, roughness=0.35
    )

    for shape in level.shapes:
        name = str(shape.data.get("name") or "")
        mat = materials.get(shape_materials.get(name, "platform"), materials["platform"])
        if shape.kind == "box":
            renderer.register_entity(shape.entity, box_mesh, mat)
        elif shape.kind == "trimesh":
            cpu = _trimesh_cpu_mesh(shape.data["vertices"], shape.data["indices"])
            mesh = gfx.create_mesh_from_cpu(cpu)
            renderer.register_entity(shape.entity, mesh, mat)
        elif shape.kind == "sphere":
            cpu = _sphere_cpu_mesh(1.0)
            mesh = gfx.create_mesh_from_cpu(cpu)
            renderer.register_entity(shape.entity, mesh, mat)
        elif shape.kind == "capsule":
            cpu = _capsule_cpu_mesh(shape.data["radius"], shape.data["half_height"])
            mesh = gfx.create_mesh_from_cpu(cpu)
            renderer.register_entity(shape.entity, mesh, mat)
        elif shape.kind == "convex_hull":
            s = float(np.max(np.abs(shape.data["vertices"])))
            cpu = _flat_cpu_mesh(_octahedron_triangles(s))
            mesh = gfx.create_mesh_from_cpu(cpu)
            renderer.register_entity(shape.entity, mesh, mat)

    player_mesh = gfx.create_mesh_from_cpu(
        _capsule_cpu_mesh(character.settings.radius, character.settings.half_height)
    )
    renderer.register_entity(player, player_mesh, player_material)

    renderer.register_scene_light(
        RenderLight(
            kind="directional",
            direction=(-0.45, -1.0, -0.35),
            color=(1.0, 1.0, 1.0),
            intensity=3.0,
        )
    )
    renderer.register_scene_light(
        RenderLight(
            kind="point",
            position=(0.0, 1.8, 0.0),
            color=(0.2, 0.8, 1.0),
            intensity=4.0,
            radius=12.0,
            cast_shadow=True,
        )
    )

    # --- Third-person camera following the player --------------------------
    camera = engine.PerspectiveCamera(
        position=np.array([0.0, 4.0, 12.0], dtype=np.float32),
        target=np.array([0.0, 1.0, 6.0], dtype=np.float32),
        aspect=float(max(gfx.framebuffer_width, 1))
        / float(max(gfx.framebuffer_height, 1)),
        near=0.1,
        far=300.0,
    )
    rig = CameraRig(
        camera=camera,
        ecs=app.ecs,
        target_entity=player,
        focus_offset=(0.0, 0.7, 0.0),
        distance=6.0,
        pitch=-0.35,
    )
    rig.set_actions(actions)
    camera_module.add_rig(rig)
    rig.snap_to_target()

    # Opt-in custom debug options (F3 menu) contributed by the demo project.
    demo_debug = {"spin": False, "angle": 0.0}
    spin_position = (2.5, 0.6, 8.5)
    spin_scale = (0.6, 0.6, 0.6)

    class _DemoDebugOptions:
        def register_debug_options(self, options) -> None:
            options.add_toggle(
                "DEMO",
                "SPIN BOX",
                lambda: demo_debug["spin"],
                lambda value: demo_debug.__setitem__("spin", bool(value)),
            )
            options.add_action(
                "DEMO",
                "RESET SPIN",
                lambda: demo_debug.update(spin=False, angle=0.0),
            )
            options.add_info(
                "DEMO",
                "SPIN ANGLE",
                lambda: f"{math.degrees(demo_debug['angle']):.0f} DEG",
            )
            options.add_choice(
                "CAMERA",
                "MODE",
                tuple(CameraMode),
                lambda: rig.mode,
                rig.set_mode,
            )
            options.add_info(
                "PLAYER",
                "GROUNDED",
                lambda: "YES" if character.grounded else "NO",
            )
            options.add_info(
                "PLAYER",
                "POSITION",
                lambda: "{:.1f},{:.1f},{:.1f}".format(*character.position(app)),
            )

    app.register_debug_options(_DemoDebugOptions())

    def _draw(dt: float) -> None:
        if demo_debug["spin"]:
            demo_debug["angle"] = (demo_debug["angle"] + dt * 1.5) % math.tau
            half = demo_debug["angle"] * 0.5
            app.ecs.set_trs(
                spin_box,
                spin_position,
                (0.0, math.sin(half), 0.0, math.cos(half)),
                spin_scale,
            )
        renderer.extract_scene()
        view = renderer.create_view(camera)
        renderer.render_frame(view)

    app.loop.on_render = _draw

    app.start()
    return app, {
        "gfx": gfx,
        "renderer": renderer,
        "level": level,
        "actions": actions,
        "player": player,
        "character": character,
    }


def run(*, headless: bool = False, frames: int | None = None, width: int = 960, height: int = 540):
    app, context = build_demo(headless=headless, width=width, height=height)
    try:
        if frames is None:
            app.run()
        else:
            for _ in range(int(frames)):
                app.step(frame_time=1.0 / 60.0)
    finally:
        app.shutdown()
    return context


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="PyMordial Core demo")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    args = parser.parse_args(argv)
    run(headless=args.headless, frames=args.frames, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
