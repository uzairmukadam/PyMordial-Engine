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
    ShadowSettings,
)
from engine.resources.mesh_format import build_cpu_mesh

from pymordial_input_actions import (
    ActionBinding,
    ActionMap,
    ActionSet,
    ActionValueType,
    InputActionsModule,
)
from pymordial_atmosphere import AtmosphereModule, AtmosphereSettings
from pymordial_camera import CameraMode, CameraRig, CameraRigModule
from pymordial_character import CharacterController, CharacterModule, CharacterSettings
from pymordial_level import Level, LevelManager
from pymordial_map import (
    ChunkDefinition,
    MapAnchor,
    MapComponentRegistry,
    MapDefinition,
    MapModule,
    RadiusPolicy,
)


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


def _wedge_geometry(width: float = 1.6, depth: float = 1.6, height: float = 0.8):
    """Outward-facing wedge; the high edge is at local -Z."""
    hw = float(width) * 0.5
    hd = float(depth) * 0.5
    h = float(height)
    p0 = (-hw, 0.0, hd)
    p1 = (hw, 0.0, hd)
    p2 = (hw, 0.0, -hd)
    p3 = (-hw, 0.0, -hd)
    p4 = (-hw, h, -hd)
    p5 = (hw, h, -hd)
    tris = [
        (p0, p1, p5), (p0, p5, p4),   # slope
        (p2, p3, p4), (p2, p4, p5),   # back (high)
        (p0, p3, p2), (p0, p2, p1),   # bottom
        (p0, p4, p3),                 # left
        (p1, p2, p5),                 # right
    ]
    c = np.mean(
        np.array([p0, p1, p2, p3, p4, p5], dtype=np.float32), axis=0
    )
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
    atmosphere = AtmosphereModule(
        AtmosphereSettings(
            sun_elevation=38.0,
            sun_azimuth=35.0,
            sun_light_intensity=3.0,
        )
    )
    map_module = MapModule()
    level_manager = LevelManager()
    app.add_module_instance(actions_module)
    app.add_module_instance(character_module)
    app.add_module_instance(camera_module)
    app.add_module_instance(atmosphere)
    app.add_module_instance(map_module)
    app.add_module_instance(level_manager)

    level = Level("arena")
    level.add_spawn_point(engine.SpawnPoint("start", position=(0.0, 1.05, 22.0)))
    level_manager.register(level)
    level.activate(app)

    # Player capsule character.
    character = CharacterController(CharacterSettings())
    player = character.spawn(app, position=level.active_spawn.position)
    character_module.add_character(character)

    shape_specs: list[dict] = []

    def _record(kind, name, position, material_name, **extra):
        spec = {
            "kind": kind,
            "name": name,
            "position": tuple(float(v) for v in position),
            "material": material_name,
        }
        spec.update(extra)
        shape_specs.append(spec)
        return name

    def add_box(position, half_extents, material_name, name, **kwargs):
        return _record(
            "box",
            name,
            position,
            material_name,
            half_extents=tuple(float(v) for v in half_extents),
            rotation=tuple(float(v) for v in kwargs.get("rotation", (0.0, 0.0, 0.0, 1.0))),
            body_type=kwargs.get("body_type", engine.BodyType.STATIC),
        )

    def add_sphere(position, radius, material_name, name, **kwargs):
        return _record("sphere", name, position, material_name, radius=float(radius))

    def add_capsule(position, radius, half_height, material_name, name, **kwargs):
        return _record(
            "capsule",
            name,
            position,
            material_name,
            radius=float(radius),
            half_height=float(half_height),
        )

    def add_trimesh(vertices, indices, position, material_name, name, **kwargs):
        return _record(
            "trimesh",
            name,
            position,
            material_name,
            vertices=np.asarray(vertices, dtype=np.float32),
            indices=np.asarray(indices, dtype=np.uint32),
            body_type=kwargs.get("body_type", engine.BodyType.STATIC),
        )

    def add_convex_hull(position, vertices, material_name, name, **kwargs):
        return _record(
            "convex_hull",
            name,
            position,
            material_name,
            vertices=np.asarray(vertices, dtype=np.float32),
        )

    # --- Prince of Persia inspired palace courtyard (64 x 64) --------------
    # Ground is split around a flush central glass pool so both share top y=0.
    add_box((-18.0, -0.5, 0.0), (14.0, 0.5, 32.0), "sand", "ground_w")
    add_box((18.0, -0.5, 0.0), (14.0, 0.5, 32.0), "sand", "ground_e")
    add_box((0.0, -0.5, 22.0), (4.0, 0.5, 10.0), "sand", "ground_s")
    add_box((0.0, -0.5, -20.0), (4.0, 0.5, 12.0), "sand", "ground_n")
    add_box((-3.2, -0.5, 4.0), (0.8, 0.5, 12.0), "sand", "ground_cw")
    add_box((3.2, -0.5, 4.0), (0.8, 0.5, 12.0), "sand", "ground_ce")
    # Flush central glass pool surface (walkable true refraction).
    add_box((0.0, -0.25, 4.0), (2.4, 0.25, 12.0), "glass", "glass_pool")
    add_box((-2.7, 0.12, 4.0), (0.25, 0.12, 12.0), "sand_dark", "pool_rim_w")
    add_box((2.7, 0.12, 4.0), (0.25, 0.12, 12.0), "sand_dark", "pool_rim_e")

    # Outer defensive walls.
    add_box((0.0, 2.0, 32.25), (32.0, 2.0, 0.25), "sand_dark", "wall_s")
    add_box((32.25, 2.0, 0.0), (0.25, 2.0, 32.0), "sand_dark", "wall_e")
    add_box((-32.25, 2.0, 0.0), (0.25, 2.0, 32.0), "sand_dark", "wall_w")
    add_box((0.0, 2.0, -32.25), (32.0, 2.0, 0.25), "sand_dark", "wall_n")

    # Corner towers with golden domes.
    for index, (tx, tz) in enumerate(
        ((29.0, 29.0), (-29.0, 29.0), (29.0, -29.0), (-29.0, -29.0))
    ):
        add_box((tx, 4.5, tz), (2.2, 4.5, 2.2), "sand", f"tower_{index}")
        add_box((tx, 9.2, tz), (2.5, 0.4, 2.5), "gold", f"tower_cap_{index}")
        add_sphere((tx, 10.2, tz), 1.7, "gold", f"tower_dome_{index}")

    # Palace facade at the north end with a central gateway.
    add_box((-8.5, 5.0, -24.0), (5.5, 5.0, 1.2), "sand", "palace_l")
    add_box((8.5, 5.0, -24.0), (5.5, 5.0, 1.2), "sand", "palace_r")
    add_box((0.0, 8.0, -24.0), (3.0, 2.0, 1.2), "sand", "palace_top")
    add_box((-3.4, 3.0, -23.0), (0.45, 3.0, 0.45), "gold", "gate_pillar_l")
    add_box((3.4, 3.0, -23.0), (0.45, 3.0, 0.45), "gold", "gate_pillar_r")
    add_box((0.0, 6.2, -22.8), (3.1, 0.35, 0.35), "gold", "gate_lintel")
    for index in range(9):
        add_box(
            (-12.0 + index * 3.0, 10.4, -24.0),
            (0.75, 0.4, 0.6),
            "sand_dark",
            f"merlon_{index}",
        )
    add_sphere((0.0, 11.5, -27.0), 3.4, "gold", "palace_dome")
    add_box((0.0, 0.45, -28.5), (5.0, 0.45, 2.5), "sand_light", "dais")
    add_box((0.0, 1.15, -29.8), (1.3, 1.15, 0.45), "gold", "throne")

    # Flanking colonnades along the central courtyard.
    for side, sx in (("l", -9.5), ("r", 9.5)):
        for index in range(9):
            z = -18.0 + index * 4.5
            add_box((sx, 2.4, z), (0.5, 2.4, 0.5), "sand_light", f"col_{side}_{index}")
            add_box((sx, 5.0, z), (0.72, 0.22, 0.72), "gold", f"col_cap_{side}_{index}")
        add_box((sx, 5.3, 0.0), (0.45, 0.25, 18.0), "sand_dark", f"col_beam_{side}")

    # Raised side terraces accessed by ramps.
    for side, sx in (("w", -22.0), ("e", 22.0)):
        add_box((sx, 1.5, 0.0), (5.0, 1.5, 13.0), "sand_light", f"terrace_{side}")
        add_box((sx, 3.1, -13.0), (5.2, 0.12, 0.25), "gold", f"terrace_rail_{side}")
        add_box((sx, 3.5, 8.0), (0.5, 0.5, 0.5), "emissive_orange", f"terrace_lamp_{side}")
        ramp_verts, ramp_idx = _wedge_geometry(width=4.5, depth=8.0, height=3.0)
        add_trimesh(ramp_verts, ramp_idx, (sx, 0.0, 17.0), "sand_dark", f"ramp_{side}")

    # Braziers around the pool.
    for index, (bx, bz) in enumerate(
        ((-5.5, -4.0), (5.5, -4.0), (-5.5, 12.0), (5.5, 12.0))
    ):
        add_box((bx, 0.55, bz), (0.35, 0.55, 0.35), "sand_dark", f"brazier_{index}")
        add_box((bx, 1.25, bz), (0.4, 0.2, 0.4), "emissive_orange", f"brazier_flame_{index}")

    # Golden urns at the pool ends.
    for index, (ux, uz) in enumerate(
        ((-4.0, 17.0), (4.0, 17.0), (-4.0, -9.0), (4.0, -9.0))
    ):
        add_capsule((ux, 0.7, uz), 0.35, 0.45, "gold", f"urn_{index}")

    # Glass crystal pedestals flanking the courtyard.
    add_box((-6.5, 0.5, 5.0), (0.7, 0.5, 0.7), "sand_dark", "crystal_base_w")
    add_sphere((-6.5, 1.4, 5.0), 0.65, "glass", "crystal_w")
    add_box((6.5, 0.5, 5.0), (0.7, 0.5, 0.7), "sand_dark", "crystal_base_e")
    add_sphere((6.5, 1.4, 5.0), 0.65, "glass", "crystal_e")

    # Extra shapes / interactive target.
    add_box(
        (0.0, 3.0, -18.0),
        (0.4, 0.4, 0.4),
        "emissive_orange",
        "target",
        body_type=engine.BodyType.DYNAMIC,
    )
    pyramid_vertices, pyramid_indices = _pyramid_geometry()
    add_trimesh(pyramid_vertices, pyramid_indices, (-22.0, 3.0, -8.0), "gold", "pyramid")
    add_convex_hull((22.0, 3.7, 8.0), _octahedron_vertices(0.7), "emissive_cyan", "convex")
    add_box((6.0, 0.8, 17.0), (0.6, 0.6, 0.6), "gold", "spin_box")

    # --- Renderer and materials --------------------------------------------
    renderer = FirstPartyRenderer(
        gfx,
        app.ecs,
        RendererSettings(
            shadow=ShadowSettings(
                enabled=True,
                cascade_count=4,
                cascade_splits=(16.0, 32.0, 64.0),
                cascade_resolutions=(2048, 2048, 1024, 1024),
                max_distance=256.0,
                filter_mode="pcf",
                cascade_filter_modes=("pcss", "pcf", "pcf", "hard"),
                pcf_kernel=5,
                max_shadowed_spot_lights=4,
                max_shadowed_point_lights=1,
                spot_shadow_resolution=512,
                point_shadow_resolution=256,
                static_shadow_chunk_size=32.0,
                local_shadow_updates_per_frame=0,
            )
        ),
    )
    renderer.initialize()
    box_mesh = renderer.create_box_mesh()
    materials = {
        "sand": RendererMaterial(
            "sand", base_color=(0.62, 0.50, 0.34, 1.0), metallic=0.0, roughness=0.85
        ),
        "sand_light": RendererMaterial(
            "sand_light", base_color=(0.74, 0.62, 0.43, 1.0), metallic=0.0, roughness=0.8
        ),
        "sand_dark": RendererMaterial(
            "sand_dark", base_color=(0.35, 0.28, 0.20, 1.0), metallic=0.05, roughness=0.75
        ),
        "gold": RendererMaterial(
            "gold", base_color=(0.85, 0.65, 0.25, 1.0), metallic=0.9, roughness=0.18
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

    # --- Chunked data-driven map + component binder -------------------------
    entities_by_name: dict[str, object] = {}
    mesh_cache: dict[tuple, object] = {}

    def _mesh_for_spec(spec: dict):
        kind = spec["kind"]
        if kind == "box":
            return box_mesh
        if kind == "sphere":
            key = ("sphere",)
            mesh = mesh_cache.get(key)
            if mesh is None:
                mesh = gfx.create_mesh_from_cpu(_sphere_cpu_mesh(1.0))
                mesh_cache[key] = mesh
            return mesh
        if kind == "capsule":
            key = ("capsule", float(spec["radius"]), float(spec["half_height"]))
            mesh = mesh_cache.get(key)
            if mesh is None:
                mesh = gfx.create_mesh_from_cpu(
                    _capsule_cpu_mesh(spec["radius"], spec["half_height"])
                )
                mesh_cache[key] = mesh
            return mesh
        if kind == "trimesh":
            key = ("trimesh", id(spec["vertices"]), id(spec["indices"]))
            mesh = mesh_cache.get(key)
            if mesh is None:
                mesh = gfx.create_mesh_from_cpu(
                    _trimesh_cpu_mesh(spec["vertices"], spec["indices"])
                )
                mesh_cache[key] = mesh
            return mesh
        if kind == "convex_hull":
            s = float(np.max(np.abs(spec["vertices"])))
            key = ("convex", round(s, 4))
            mesh = mesh_cache.get(key)
            if mesh is None:
                mesh = gfx.create_mesh_from_cpu(
                    _flat_cpu_mesh(_octahedron_triangles(s))
                )
                mesh_cache[key] = mesh
            return mesh
        return box_mesh

    def _bind_shape(app_, entity, value, node):
        kind = value["kind"]
        pos = tuple(float(v) for v in value["position"])
        rot = tuple(float(v) for v in value.get("rotation", (0.0, 0.0, 0.0, 1.0)))
        body_type = value.get("body_type", engine.BodyType.STATIC)
        if kind == "box":
            half = tuple(float(v) for v in value["half_extents"])
            app_.ecs.set_trs(entity, pos, rot, half)
            collider = engine.ColliderDescription(
                shape=engine.ColliderShape.BOX, dimensions=half
            )
        elif kind == "sphere":
            radius = float(value["radius"])
            app_.ecs.set_trs(entity, pos, rot, (radius, radius, radius))
            collider = engine.ColliderDescription(
                shape=engine.ColliderShape.SPHERE, dimensions=(radius,)
            )
        elif kind == "capsule":
            radius = float(value["radius"])
            half_height = float(value["half_height"])
            app_.ecs.set_trs(entity, pos, rot, (1.0, 1.0, 1.0))
            collider = engine.ColliderDescription(
                shape=engine.ColliderShape.CAPSULE,
                dimensions=(half_height, radius),
            )
        elif kind == "trimesh":
            app_.ecs.set_trs(entity, pos, rot, (1.0, 1.0, 1.0))
            collider = engine.ColliderDescription(
                shape=engine.ColliderShape.TRIANGLE_MESH,
                vertices=tuple(float(v) for v in value["vertices"].reshape(-1)),
                indices=tuple(int(i) for i in value["indices"].reshape(-1)),
            )
        elif kind == "convex_hull":
            app_.ecs.set_trs(entity, pos, rot, (1.0, 1.0, 1.0))
            collider = engine.ColliderDescription(
                shape=engine.ColliderShape.CONVEX_HULL,
                vertices=tuple(float(v) for v in value["vertices"].reshape(-1)),
            )
        else:
            return
        app_.world.create_body_for_entity(
            entity,
            engine.BodyDescription(
                body_type=body_type, position=pos, rotation=rot
            ),
            collider,
        )
        mesh = _mesh_for_spec(value)
        material = materials.get(value["material"], materials["sand"])
        renderer.register_entity(entity, mesh, material)
        entities_by_name[value["name"]] = entity

    binder = MapComponentRegistry()
    binder.register("shape", _bind_shape)

    # Partition the palace geometry into streamed 16x16 map chunks.
    cell_size = 16.0
    chunk_nodes: dict[str, list[dict]] = {}
    chunk_bounds: dict[str, tuple[float, float, float, float, float, float]] = {}
    for spec in shape_specs:
        x, _y, z = spec["position"]
        ix = int(math.floor((x + 32.0) / cell_size))
        iz = int(math.floor((z + 32.0) / cell_size))
        chunk_id = f"chunk_{ix}_{iz}"
        chunk_nodes.setdefault(chunk_id, []).append(
            {
                "name": spec["name"],
                "position": list(spec["position"]),
                "components": {"shape": spec},
            }
        )
        chunk_bounds[chunk_id] = (
            -32.0 + ix * cell_size,
            -1.0,
            -32.0 + iz * cell_size,
            -32.0 + (ix + 1) * cell_size,
            12.0,
            -32.0 + (iz + 1) * cell_size,
        )
    map_definition = MapDefinition(
        map_id="arena",
        chunks={
            chunk_id: ChunkDefinition(
                chunk_id,
                bounds=chunk_bounds[chunk_id],
                nodes=tuple(nodes),
            )
            for chunk_id, nodes in sorted(chunk_nodes.items())
        },
    )
    streamer = map_module.create_streamer(
        app,
        map_definition,
        policy=RadiusPolicy(
            anchors=[MapAnchor.from_entity(app, player)],
            load_radius=28.0,
            unload_radius=44.0,
            max_active=8,
        ),
        component_binder=binder,
        max_concurrent_loads=2,
    )

    player_mesh = gfx.create_mesh_from_cpu(
        _capsule_cpu_mesh(character.settings.radius, character.settings.half_height)
    )
    renderer.register_entity(player, player_mesh, player_material)

    # Atmosphere drives the procedural sky, clouds and the directional sun.
    atmosphere.sky.zenith_color = (0.06, 0.16, 0.42)
    atmosphere.sky.horizon_color = (0.55, 0.70, 0.92)
    atmosphere.sky.ground_color = (0.025, 0.03, 0.05)
    atmosphere.sky.cloud_coverage = 0.45
    atmosphere.sky.cloud_color = (0.95, 0.97, 1.0)
    atmosphere.sky.cloud_shadow_color = (0.38, 0.46, 0.60)
    atmosphere.sky.cloud_scale = 1.7
    atmosphere.sky.sun_color = (1.0, 0.93, 0.80)
    atmosphere.sky.sun_disc_intensity = 4.0
    atmosphere.bind_renderer(renderer)

    renderer.register_scene_light(
        RenderLight(
            kind="point",
            position=(0.0, 4.6, -21.5),
            color=(1.0, 0.6, 0.28),
            intensity=5.0,
            radius=18.0,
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
    spin_position = (6.0, 0.8, 17.0)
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
            spin_entity = entities_by_name.get("spin_box")
            if spin_entity is not None and app.ecs.is_alive(spin_entity):
                demo_debug["angle"] = (demo_debug["angle"] + dt * 1.5) % math.tau
                half = demo_debug["angle"] * 0.5
                app.ecs.set_trs(
                    spin_entity,
                    spin_position,
                    (0.0, math.sin(half), 0.0, math.cos(half)),
                    spin_scale,
                )
        renderer.extract_scene()
        view = renderer.create_view(camera)
        renderer.render_frame(view)

    app.loop.on_render = _draw

    app.start()
    # Load the initial streaming window synchronously so the player spawns on
    # solid ground (later chunks stream asynchronously during play).
    streamer.update(0.0)
    streamer.wait_for_pending(5.0)
    return app, {
        "gfx": gfx,
        "renderer": renderer,
        "level": level,
        "actions": actions,
        "player": player,
        "character": character,
        "map_streamer": streamer,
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
