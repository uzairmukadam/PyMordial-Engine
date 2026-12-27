from __future__ import annotations

import os
import time

import numpy as np

import pymordial

from engine.graphics.device import DisplayConfig

from pymordial_gameplay import (
    ActionBinding,
    ActionMap,
    ActionSet,
    ActionValueType,
    CameraRig,
    CameraRigModule,
    CharacterConfig,
    CharacterMotor,
    ControlScheme,
    InputActionsModule,
    PlayerControllerModule,
)
from pymordial_level import LevelManager
from pymordial_renderer import (
    FirstPartyRenderer,
    RendererMaterial,
    RendererSettings,
    ShadowSettings,
    ShadingModel,
    AlphaMode,
    RenderLight,
    HiZPyramid,
    Visibility,
    GEAAConfig,
    GEAAQuality,
    DebugView,
    LocalBoxSource,
    HeightFogSource,
    ParticleEmitter,
    UIRect,
    UIText,
)

from .levels import LevelLayout, build_level_a, build_level_b
from .test_state import TestState

from pymordial_developer import DeveloperModule

# Dev tools are env/build-gated and default to disabled so release builds
# exclude dev controls entirely.
DEV_TOOLS_ENABLED = os.environ.get("PYMORDIAL_DEV_TOOLS", "0").lower() in (
    "1",
    "true",
    "yes",
    "on",
)


VERTEX_SHADER = """
#version 330
in vec3 position;
uniform mat4 model;
uniform mat4 view_projection;
void main() {
    gl_Position = view_projection * model * vec4(position, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330
uniform vec4 tint;
out vec4 frag_color;
void main() {
    frag_color = tint;
}
"""


def build_box_mesh(gfx):
    positions = []
    normals = []
    uvs = []
    indices = []

    faces = (
        ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1), (0, 0, 1)),
        ((1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1), (0, 0, -1)),
        ((-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1), (0, 1, 0)),
        ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1), (0, -1, 0)),
        ((1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1), (1, 0, 0)),
        ((-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, 0, 0)),
    )
    for face in faces:
        base = len(positions)
        normal = face[4]
        for corner in face[:4]:
            positions.append(corner)
            normals.append(normal)
            uvs.append((0.0, 0.0))
        indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    from pymordial import CpuMesh, ResourceKey
    from engine.resources.mesh_format import build_cpu_mesh

    cpu_mesh = build_cpu_mesh(
        positions=np.asarray(positions, dtype=np.float32),
        normals=np.asarray(normals, dtype=np.float32),
        uvs=np.asarray(uvs, dtype=np.float32),
        indices=np.asarray(indices, dtype=np.uint32),
    )
    return gfx.create_mesh_from_cpu(cpu_mesh)


def build_sphere_mesh(gfx, radius: float = 1.0, rings: int = 16, segments: int = 24):
    """Build a UV sphere mesh (unit-radius by default unless scaled)."""
    import math

    import numpy as np

    from engine.resources.mesh_format import build_cpu_mesh

    positions = []
    normals = []
    uvs = []
    indices = []
    for r in range(rings + 1):
        v = r / rings
        theta = v * math.pi
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        for s in range(segments + 1):
            u = s / segments
            phi = u * 2.0 * math.pi
            x = sin_t * math.cos(phi)
            y = cos_t
            z = sin_t * math.sin(phi)
            positions.append((x * radius, y * radius, z * radius))
            normals.append((x, y, z))
            uvs.append((u, v))
    stride = segments + 1
    for r in range(rings):
        for s in range(segments):
            a = r * stride + s
            c = a + stride
            # CCW outward winding.
            indices.extend((a, a + 1, c, a + 1, c + 1, c))
    cpu_mesh = build_cpu_mesh(
        positions=np.asarray(positions, dtype=np.float32),
        normals=np.asarray(normals, dtype=np.float32),
        uvs=np.asarray(uvs, dtype=np.float32),
        indices=np.asarray(indices, dtype=np.uint32),
    )
    return gfx.create_mesh_from_cpu(cpu_mesh)


def resize_display_config(
    current: DisplayConfig,
    width: int,
    height: int,
) -> DisplayConfig:
    """Build a resize DisplayConfig preserving current display settings.

    Draining a VIDEORESIZE must not reset render_scale, vsync, color_space,
    window_mode, fps_limit, display_index or max_refresh_hz back to defaults.
    """
    return current.with_updates(
        window_width=width,
        window_height=height,
    )


def make_actions() -> ActionSet:
    gameplay = ActionMap("Gameplay")
    gameplay.bind(
        "move",
        ActionValueType.AXIS_2D,
        ActionBinding.key_composite(pymordial.Key.D, pymordial.Key.A, axis="x"),
        ActionBinding.key_composite(pymordial.Key.W, pymordial.Key.S, axis="y"),
        ActionBinding.gamepad_axis(pymordial.GamepadAxis.LEFT_X, deadzone=0.12),
        ActionBinding.gamepad_axis(pymordial.GamepadAxis.LEFT_Y, scale=-1.0, deadzone=0.12),
    )
    gameplay.bind(
        "jump",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(pymordial.Key.SPACE),
        ActionBinding.gamepad_button(pymordial.GamepadButton.SOUTH),
    )
    gameplay.bind(
        "camera",
        ActionValueType.AXIS_2D,
        ActionBinding.mouse_delta("delta", 1.0),
        ActionBinding.gamepad_axis(pymordial.GamepadAxis.RIGHT_X, deadzone=0.0),
        ActionBinding.gamepad_axis(pymordial.GamepadAxis.RIGHT_Y, deadzone=0.0),
    )
    for name, key in (
        ("reset", pymordial.Key.R),
        ("checkpoint", pymordial.Key.C),
        ("reload", pymordial.Key.F5),
        ("transition", pymordial.Key.F6),
        ("async", pymordial.Key.F7),
        ("lock_keyboard", pymordial.Key.K),
        ("lock_gamepad", pymordial.Key.G),
        ("auto", pymordial.Key.F8),
        ("camera_snap", pymordial.Key.H),
        ("quit", pymordial.Key.ESCAPE),
    ):
        gameplay.bind(name, ActionValueType.DIGITAL, ActionBinding.key_binding(key))

    # Dev-tool hotkeys are only wired when dev tools are explicitly enabled.
    if DEV_TOOLS_ENABLED:
        for name, key in (
            ("overlay", pymordial.Key.F1),
            ("graphics_panel", pymordial.Key.F2),
            ("module_panel", pymordial.Key.F3),
        ):
            gameplay.bind(name, ActionValueType.DIGITAL, ActionBinding.key_binding(key))

    # SSRT debug view number keys (0-9), page toggle (TAB), Hi-Z mip cycling ([ / ]).
    # These are always available (not dev-tool gated) for SSRT debugging.
    for name, key in (
        ("debug_view_0", pymordial.Key.KEY_0),
        ("debug_view_1", pymordial.Key.KEY_1),
        ("debug_view_2", pymordial.Key.KEY_2),
        ("debug_view_3", pymordial.Key.KEY_3),
        ("debug_view_4", pymordial.Key.KEY_4),
        ("debug_view_5", pymordial.Key.KEY_5),
        ("debug_view_6", pymordial.Key.KEY_6),
        ("debug_view_7", pymordial.Key.KEY_7),
        ("debug_view_8", pymordial.Key.KEY_8),
        ("debug_view_9", pymordial.Key.KEY_9),
        ("debug_page_toggle", pymordial.Key.TAB),
        ("debug_hiz_mip_prev", pymordial.Key.LEFTBRACKET),
        ("debug_hiz_mip_next", pymordial.Key.RIGHTBRACKET),
        ("noise_mode", pymordial.Key.N),
    ):
        gameplay.bind(name, ActionValueType.DIGITAL, ActionBinding.key_binding(key))

    return ActionSet([gameplay])


class PlayabilityTestbed:
    def __init__(self) -> None:
        self.app = pymordial.Application(
            pymordial.AppConfig(name="PyMordial Playability Testbed", fixed_hz=60)
        )
        self.gfx = None
        self.renderer_mesh = None
        self.program = None
        self.state = TestState()
        self.layout_a = build_level_a()
        self.layout_b = build_level_b()
        self.level_manager = LevelManager()
        self.level_manager.register(self.layout_a.level)
        self.level_manager.register(self.layout_b.level)
        self.actions = make_actions()
        self.action_module = InputActionsModule(self.actions)
        self.player_module = PlayerControllerModule()
        self.camera = pymordial.PerspectiveCamera(
            fov_y=60.0,
            near=0.1,
            far=1000.0,
            aspect=16.0 / 9.0,
        )
        self.camera_rig = CameraRig(
            camera=self.camera,
            ecs=self.app.ecs,
            distance=7.0,
            pitch=-0.35,
            pitch_min=-1.20,
            pitch_max=0.60,
            responsiveness=10.0,
            sensitivity=0.003,
            gamepad_deadzone=0.12,
            gamepad_response_exponent=1.5,
            gamepad_yaw_speed=240.0,
            gamepad_pitch_speed=180.0,
        )
        self.camera_module = CameraRigModule()
        self.camera_module.add_rig(self.camera_rig)
        self.motor = None
        self.level_entities = []
        self.last_scheme = "KeyboardMouse"
        self.renderer = None
        self.renderer_box_mesh = None
        self.sphere_mesh = None
        self.hiz = None
        self.visibility = None
        self._validation_entities = []
        self._validation_bodies = []
        self.dev_module = None
        # SSRT debug view state: page 1 or 2, active view index (0-9) per page.
        self._ssrt_debug_page = 1
        self._ssrt_debug_view_index = 0

    def start(self) -> None:
        self.app.start_input()
        self.app.start_physics()
        self.app.start_world()
        drawable_w, drawable_h = self.app.input.device.drawable_size
        self.gfx = self.app.start_graphics(
            width=drawable_w,
            height=drawable_h,
            headless=False,
            presenter=self.app.input.device.presenter,
        )
        self.app.input.set_mouse_captured(True)
        self.app.start_audio()

        self.app.add_module_instance(self.action_module)
        self.app.add_module_instance(self.player_module)
        self.app.add_module_instance(self.camera_module)
        self.app.add_module_instance(self.level_manager)
        self.dev_module = DeveloperModule(dev_enabled=DEV_TOOLS_ENABLED)
        self.app.add_module_instance(self.dev_module)
        self.app.start()

        self.camera.aspect = self.gfx.width / self.gfx.height
        self.renderer = FirstPartyRenderer(
            self.gfx,
            self.app.world.ecs,
            RendererSettings(
                shadow_resolution=1024,
                # S2 project override: four cascades, PCF 3x3, 512-unit range.
                shadow=ShadowSettings(
                    cascade_count=4,
                    cascade_splits=(16.0, 32.0, 64.0),
                    cascade_resolutions=(2048, 2048, 1024, 2048),
                    max_distance=512.0,
                    filter_mode="pcf",
                    pcf_kernel=3,
                    cascade_blend=0.1,
                ),
                exposure=1.2,
                fxaa_enabled=True,
            ),
            overlay_provider=self.dev_module if DEV_TOOLS_ENABLED else None,
            overlay_context_provider=self._overlay_context,
        )
        self.renderer_box_mesh = self.renderer.create_box_mesh()
        self.sphere_mesh = build_sphere_mesh(self.gfx)
        self.renderer.register_scene_light(RenderLight(
            kind="directional",
            direction=(0.35, -1.0, 0.25),
            color=(1.0, 0.94, 0.82),
            intensity=3.0,
            cast_shadow=True,
        ))
        self.renderer.register_scene_light(RenderLight(
            kind="point",
            position=(8.0, 4.0, -4.0),
            color=(0.45, 0.65, 1.0),
            intensity=2.0,
            radius=12.0,
        ))
        self.renderer.initialize()
        self.hiz = HiZPyramid(self.gfx.width, self.gfx.height)
        self.visibility = Visibility()
        self.layout_a.level.activate(self.app)
        self.level_manager.current = self.layout_a.level
        self._install_layout(self.layout_a)
        self._create_player(self.layout_a.level.active_spawn)
        self._install_zone_extras()
        self.state.level_status = "active"
        self._update_window_title()
        gpu = self.gfx.device.gpu_info()
        if gpu:
            print(
                "[Testbed] GPU: "
                f"{gpu.get('device', 'unknown')} | vendor: {gpu.get('vendor', 'unknown')}"
                f" | version: {gpu.get('version', 'unknown')}"
            )
        if DEV_TOOLS_ENABLED:
            print("[Testbed] Dev tools enabled (F1=Overlay, F2=Graphics, F3=Modules)")
        else:
            print("[Testbed] Dev tools disabled (set PYMORDIAL_DEV_TOOLS=1 to enable F1/F2/F3)")

    def _create_shader_resources(self) -> None:
        self.renderer_mesh = build_box_mesh(self.gfx)
        vs = self.gfx.device.create_shader(pymordial.ShaderStage.VERTEX, VERTEX_SHADER)
        fs = self.gfx.device.create_shader(pymordial.ShaderStage.FRAGMENT, FRAGMENT_SHADER)
        self.program = self.gfx.device.create_program(
            {
                pymordial.ShaderStage.VERTEX: vs,
                pymordial.ShaderStage.FRAGMENT: fs,
            },
            name="playability_testbed_unlit",
        )

    def _install_layout(self, layout: LevelLayout) -> None:
        self.level_entities = []
        for block in layout.blocks:
            entity = layout.level.create_entity(self.app)
            self.app.world.ecs.add_transform(entity)
            self.app.world.ecs.set_trs(
                entity,
                block.position,
                block.rotation,
                block.half_size,
            )
            is_sphere = getattr(block, "shape", "box") == "sphere"
            if block.collide:
                body_type = (
                    pymordial.BodyType.DYNAMIC
                    if getattr(block, "dynamic", False)
                    else pymordial.BodyType.STATIC
                )
                if is_sphere:
                    collider_shape = pymordial.ColliderShape.SPHERE
                    collider_dims = (min(block.half_size),)
                else:
                    collider_shape = pymordial.ColliderShape.BOX
                    collider_dims = block.half_size
                self.app.world.create_body_for_entity(
                    entity,
                    pymordial.BodyDescription(
                        body_type=body_type,
                        position=block.position,
                        rotation=block.rotation,
                    ),
                    pymordial.ColliderDescription(
                        shape=collider_shape,
                        dimensions=collider_dims,
                        density=1.0,
                        friction=0.8,
                        restitution=0.0,
                    ),
                )
            self.level_entities.append((entity, block.tint, block.half_size))
            material = RendererMaterial(
                name=f"level_{block.name}",
                shading_model=ShadingModel(block.shading_model),
                alpha_mode=AlphaMode.OPAQUE,
                base_color=block.tint,
                metallic=block.metallic,
                roughness=block.roughness,
                emissive=block.emissive,
                transmission=block.transmission,
                ior=block.ior,
                thickness=block.thickness,
                displacement_mode=block.displacement_mode,
                height_scale=block.height_scale,
            )
            mesh = self.renderer_box_mesh
            if is_sphere and self.sphere_mesh is not None:
                mesh = self.sphere_mesh
            self.renderer.register_entity(
                entity,
                mesh,
                material,
                cast_shadow=block.cast_shadow,
                receive_shadow=block.receive_shadow,
                bounds=(
                    block.position[0], block.position[1], block.position[2],
                    block.half_size[0], block.half_size[1], block.half_size[2],
                ) if is_sphere else None,
            )

    def _install_shadow_validation_scene(self) -> None:
        """S2 extended validation scene (additive; existing layout preserved).

        Adds explicit ground receivers, casters at measured +Z distances
        (8, 16, 32, 64, 128, 256, 512 world units), elevated casters, and
        visible posts marking each distance. Entities are registered without
        explicit bounds so the renderer's mesh-bounds derivation is exercised.
        """
        if self.renderer is None or self.renderer_box_mesh is None:
            return
        ecs = self.app.world.ecs

        def add(name, half, position, color, cast, collide=True):
            entity = ecs.create_entity()
            ecs.add_transform(entity)
            ecs.set_trs(entity, position, (0.0, 0.0, 0.0, 1.0), half)
            material = RendererMaterial(
                name=f"shadow_validation_{name}",
                shading_model=ShadingModel.STANDARD_PBR,
                alpha_mode=AlphaMode.OPAQUE,
                base_color=color,
                metallic=0.05,
                roughness=0.72,
            )
            self.renderer.register_entity(
                entity,
                self.renderer_box_mesh,
                material,
                cast_shadow=cast,
                receive_shadow=True,
            )
            if collide:
                # Same world-owned static body/collider mechanism as layout
                # scenery, with box dimensions matching the rendered half-size.
                body = self.app.world.create_body_for_entity(
                    entity,
                    pymordial.BodyDescription(
                        body_type=pymordial.BodyType.STATIC,
                        position=position,
                        rotation=(0.0, 0.0, 0.0, 1.0),
                    ),
                    pymordial.ColliderDescription(
                        shape=pymordial.ColliderShape.BOX,
                        dimensions=half,
                        density=1.0,
                        friction=0.8,
                        restitution=0.0,
                    ),
                )
                self._validation_bodies.append((name, entity, body))
            self._validation_entities.append(entity)

        add(
            "ground_receiver",
            (80.0, 0.1, 300.0),
            (0.0, -0.15, 250.0),
            (0.45, 0.47, 0.5, 1.0),
            False,
            True,
        )
        palette = (
            (0.90, 0.25, 0.20, 1.0),
            (0.95, 0.60, 0.15, 1.0),
            (0.95, 0.90, 0.20, 1.0),
            (0.25, 0.85, 0.35, 1.0),
            (0.20, 0.70, 0.95, 1.0),
            (0.55, 0.35, 0.95, 1.0),
            (0.95, 0.35, 0.75, 1.0),
        )
        for index, distance in enumerate((8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0)):
            color = palette[index % len(palette)]
            add(
                f"caster_{int(distance)}",
                (1.5, 1.5, 1.5),
                (0.0, 3.0, distance),
                color,
                True,
                True,
            )
            marker_half_height = max(0.5, distance * 0.02)
            # Near marker posts are solid static pillars; far markers beyond
            # the playable validation band stay decorative-only scale posts.
            add(
                f"marker_{int(distance)}",
                (0.15, marker_half_height, 0.15),
                (2.0, marker_half_height, distance),
                color,
                False,
                distance <= 64.0,
            )
        for distance, height in ((12.0, 6.0), (24.0, 8.0), (48.0, 10.0), (96.0, 12.0)):
            add(
                f"elevated_{int(distance)}",
                (1.2, 1.2, 1.2),
                (-4.0, height, distance),
                (0.85, 0.85, 0.9, 1.0),
                True,
                True,
            )

    def _install_ssrt_validation_scene(self) -> None:
        """SSRT visual test objects (refraction + SSRT-based lighting).

        Placed in front of the Level A start spawn and registered without
        colliders (so gameplay movement tests are unaffected):

        - A transmissive glass panel with coloured geometry behind it to
          observe SSRT screen-space refraction (Page 1 view 7 of the SSRT
          debug views shows the refraction radiance).
        - Emissive "light source" blocks whose light is spread by SSRT GI
          (the SSRT-based lighting path that replaces forward+).
        - Neutral bounce receivers to see the indirect colour bleeding.
        """
        if self.renderer is None or self.renderer_box_mesh is None:
            return
        ecs = self.app.world.ecs

        def add(
            name,
            half,
            position,
            color,
            *,
            emissive=(0.0, 0.0, 0.0),
            transmission=0.0,
            ior=1.5,
            thickness=0.0,
            metallic=0.05,
            roughness=0.72,
        ):
            entity = ecs.create_entity()
            ecs.add_transform(entity)
            ecs.set_trs(entity, position, (0.0, 0.0, 0.0, 1.0), half)
            material = RendererMaterial(
                name=f"ssrt_validation_{name}",
                shading_model=ShadingModel.STANDARD_PBR,
                alpha_mode=AlphaMode.OPAQUE,
                base_color=color,
                metallic=metallic,
                roughness=roughness,
                emissive=emissive,
                transmission=transmission,
                ior=ior,
                thickness=thickness,
            )
            self.renderer.register_entity(
                entity,
                self.renderer_box_mesh,
                material,
                cast_shadow=True,
                receive_shadow=True,
            )
            self._validation_entities.append(entity)

        # Transmissive glass panel + coloured geometry behind it (refraction).
        add(
            "glass_panel",
            (1.6, 1.4, 0.08),
            (0.0, 1.5, 6.2),
            (0.85, 0.95, 1.0, 1.0),
            transmission=0.9,
            ior=1.5,
            thickness=0.25,
            roughness=0.05,
            metallic=0.0,
        )
        add(
            "behind_glass",
            (0.8, 0.8, 0.2),
            (0.0, 1.0, 4.4),
            (0.95, 0.55, 0.15, 1.0),
        )
        add(
            "behind_glass_stripe",
            (0.5, 0.5, 0.2),
            (1.0, 1.4, 4.4),
            (0.2, 0.8, 0.95, 1.0),
        )

        # Emissive blocks: SSRT GI light sources (forward+ replacement).
        add(
            "emitter_warm",
            (0.35, 0.5, 0.35),
            (-3.0, 1.3, 4.0),
            (1.0, 0.95, 0.9, 1.0),
            emissive=(4.0, 2.4, 1.2),
            roughness=0.9,
        )
        add(
            "emitter_cool",
            (0.35, 0.5, 0.35),
            (3.0, 1.3, 4.0),
            (0.9, 0.95, 1.0, 1.0),
            emissive=(1.2, 2.4, 4.0),
            roughness=0.9,
        )

        # Neutral bounce receivers to see indirect colour bleeding.
        add(
            "bounce_receiver_left",
            (1.0, 0.8, 0.2),
            (-3.0, 1.0, 1.2),
            (0.85, 0.85, 0.85, 1.0),
        )
        add(
            "bounce_receiver_right",
            (1.0, 0.8, 0.2),
            (3.0, 1.0, 1.2),
            (0.85, 0.85, 0.85, 1.0),
        )

    def _install_zone_extras(self) -> None:
        """Register volumetric + particle effects for the hub zones."""
        if self.renderer is None:
            return
        vsys = getattr(self.renderer, "volumetric_system", None)
        if vsys is not None:
            try:
                transform = np.array(
                    [
                        [1.0, 0.0, 0.0, 24.0],
                        [0.0, 1.0, 0.0, 2.5],
                        [0.0, 0.0, 1.0, -26.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
                vsys.register_source(
                    LocalBoxSource(
                        source_id="hub_fog_box",
                        size=(14.0, 5.0, 14.0),
                        density=0.02,
                        edge_falloff=1.0,
                        transform=transform,
                    )
                )
                vsys.register_source(
                    HeightFogSource(
                        source_id="hub_height_fog",
                        reference_height=1.0,
                        falloff=0.5,
                        base_density=0.0002,
                    )
                )
            except Exception as exc:  # pragma: no cover - diagnostics only
                print(f"[Testbed] Volumetric sources unavailable: {exc}")

        psys = getattr(self.renderer, "particle_system", None)
        if psys is not None:
            try:
                psys.register_emitter(
                    ParticleEmitter(
                        emitter_id="hub_dust",
                        position=(-24.0, 1.2, -26.0),
                        direction=(0.0, 1.0, 0.0),
                        spawn_rate=25.0,
                        lifetime=2.0,
                        speed=1.2,
                        size=0.14,
                        color=(1.0, 0.75, 0.35, 1.0),
                    )
                )
            except Exception as exc:  # pragma: no cover - diagnostics only
                print(f"[Testbed] Particle emitter unavailable: {exc}")

    def _create_player(self, spawn) -> None:
        if spawn is None:
            return
        current_level = self.level_manager.current
        entity = current_level.create_entity(self.app) if current_level is not None else self.layout_a.level.create_entity(self.app)
        self.app.world.ecs.add_transform(entity)
        self.app.world.ecs.set_trs(
            entity,
            spawn.position,
            (0.0, 0.0, 0.0, 1.0),
            (0.35, 0.75, 0.25),
        )
        body = self.app.world.create_body_for_entity(
            entity,
            pymordial.BodyDescription(
                body_type=pymordial.BodyType.DYNAMIC,
                position=spawn.position,
                gravity_scale=1.0,
                linear_damping=0.0,
                angular_damping=1.0,
                can_sleep=False,
            ),
            pymordial.ColliderDescription(
                shape=pymordial.ColliderShape.CAPSULE,
                dimensions=(0.45, 0.30),
                friction=0.0,
            ),
        )
        self.motor = CharacterMotor(
            entity,
            self.app.world.ecs,
            self.app.physics,
            body,
            world=self.app.world,
            config=CharacterConfig(
                acceleration=18.0,
                deceleration=24.0,
                max_speed=5.5,
                jump_impulse=6.5,
                ground_probe_distance=0.22,
            ),
        )
        self.player_module.bind_motor(self.motor)
        self.camera_rig.set_target_entity(entity)
        self.camera_rig.snap_to_target()
        player_material = RendererMaterial(
            name="player_pbr",
            shading_model=ShadingModel.STANDARD_PBR,
            alpha_mode=AlphaMode.OPAQUE,
            base_color=(0.95, 0.25, 0.20, 1.0),
            metallic=0.15,
            roughness=0.38,
        )
        self.renderer.register_entity(entity, self.renderer_box_mesh, player_material, cast_shadow=True)

    def respawn(self) -> None:
        if self.motor is None:
            return
        level = self.level_manager.current
        if level is None:
            return
        spawn = level.active_spawn
        if spawn is None:
            spawn = level.spawn_points.get("start")
        if spawn is None:
            return
        self.app.physics.set_body_linear_velocity(self.motor.body, (0.0, 0.0, 0.0))
        self.app.physics.set_body_transform(
            self.motor.body,
            spawn.position,
            (0.0, 0.0, 0.0, 1.0),
        )
        self.app.world.ecs.set_trs(
            self.motor.entity,
            spawn.position,
            (0.0, 0.0, 0.0, 1.0),
            (0.35, 0.75, 0.25),
        )
        self.state.checkpoint_name = spawn.name
        self.camera_rig.snap_to_target()

    def reload_level_a(self) -> None:
        level = self.layout_a.level
        level.deactivate(self.app)
        self.motor = None
        self.player_module.bind_motor(None)
        level.state = "inactive"

        def prepare() -> dict:
            time.sleep(0.02)
            return {"level": "a", "prepared": True}

        def on_ready(result) -> None:
            level.activate(self.app)
            level.select_spawn("start")
            self.level_manager.current = level
            self.state.active_level_name = "a"
            self.state.level_status = "reloaded"
            self._install_layout(self.layout_a)
            self._create_player(level.active_spawn)
            self._update_window_title()

        level.prepare_async(self.app, prepare, on_ready)

    def transition(self) -> None:
        current = self.level_manager.current
        target_layout = self.layout_b if current is self.layout_a.level else self.layout_a

        def prepare() -> dict:
            time.sleep(0.04)
            return {"level": target_layout.level.level_id}

        def on_ready(level, result) -> None:
            if self.motor is not None:
                self.motor = None
            self.player_module.bind_motor(None)
            target_layout.level.select_spawn("start")
            self.state.active_level_name = target_layout.level.level_id
            self.state.level_status = "transitioned"
            self._install_layout(target_layout)
            self._create_player(target_layout.level.active_spawn)
            self._update_window_title()

        self.level_manager.transition_to(
            self.app,
            target_layout.level,
            prepare=prepare,
            on_ready=on_ready,
        )

    def start_async_preparation(self) -> None:
        level = self.level_manager.current
        if level is None:
            return
        self.state.async_status = "preparing"

        def prepare() -> int:
            time.sleep(0.08)
            total = 0
            for i in range(2000):
                total += i
            return total

        def on_ready(result) -> None:
            self.state.async_status = f"complete:{result}"
            print("[Testbed] Async preparation complete")

        level.prepare_async(self.app, prepare, on_ready)

    def _update_window_title(self) -> None:
        scheme = self.actions.active_control_scheme.value
        title = (
            f"PyMordial Playability Testbed | Level {self.state.active_level_name.upper()} "
            f"| Scheme {scheme} | Checkpoint {self.state.checkpoint_name}"
        )
        if self.renderer is not None:
            dv = self.renderer.settings.presentation.debug_view
            if dv != DebugView.NONE:
                title += f" | SSRT Debug: p{self._ssrt_debug_page} v{self._ssrt_debug_view_index} ({dv.value})"
        self.app.input.set_window_title(title)

    def _overlay_context(self) -> dict[str, object]:
        """Live game/module status for the dev-only F3 panel."""
        return {
            "game": {
                "level": self.state.active_level_name,
                "level_status": self.state.level_status,
                "scheme": self.actions.active_control_scheme.value,
                "checkpoint": self.state.checkpoint_name,
                "async": self.state.async_status,
            },
            "ssrt_debug": {
                "page": self._ssrt_debug_page,
                "view_index": self._ssrt_debug_view_index,
                "view": self._ssrt_debug_view_name(),
                "noise_mode": (
                    self.renderer.settings.ssrt.noise_mode
                    if self.renderer is not None else "static"
                ),
            },
        }

    def _ssrt_debug_view_name(self) -> str:
        """Human-readable name for the currently selected SSRT debug view."""
        page = self._ssrt_debug_page
        idx = self._ssrt_debug_view_index
        if page == 1:
            names = [
                "final scene", "AO visibility", "AO occlusion", "GI indirect radiance",
                "GI hit confidence", "SSR reflection radiance", "SSR hit confidence",
                "refraction radiance", "opaque HDR", "net SSRT contribution",
            ]
        else:
            names = [
                "final scene", "direct radiance snapshot", "SSRT occluder depth",
                "Hi-Z mip 0", "Hi-Z mip active", "world normals", "material",
                "depth delta", "combined confidence", "traversal diagnostics",
            ]
        return names[idx] if 0 <= idx < len(names) else "unknown"

    def _ssrt_debug_view_for_index(self, page: int, idx: int) -> DebugView:
        """Map page + key index to a DebugView enum value."""
        if page == 1:
            mapping = [
                DebugView.NONE,
                DebugView.AO_VISIBILITY,
                DebugView.AO_OCCLUSION,
                DebugView.GI_INDIRECT_RADIANCE,
                DebugView.GI_HIT_CONFIDENCE,
                DebugView.SSR_REFLECTION_RADIANCE,
                DebugView.SSR_HIT_CONFIDENCE,
                DebugView.REFRACTION_RADIANCE,
                DebugView.OPAQUE_HDR,
                DebugView.NET_SSRT_CONTRIBUTION,
            ]
        else:
            mapping = [
                DebugView.NONE,
                DebugView.DIRECT_RADIANCE_SNAPSHOT,
                DebugView.SSRT_OCCLUDER_DEPTH,
                DebugView.HI_Z_MIP_0,
                DebugView.HI_Z_MIP_ACTIVE,
                DebugView.WORLD_NORMALS,
                DebugView.MATERIAL,
                DebugView.DEPTH_DELTA,
                DebugView.COMBINED_CONFIDENCE,
                DebugView.TRAVERSAL_DIAGNOSTICS,
            ]
        return mapping[idx] if 0 <= idx < len(mapping) else DebugView.NONE

    def _process_diagnostics(self) -> None:
        if self.actions.pressed("reset"):
            self.respawn()
            print("[Testbed] Reset player")
        if self.actions.pressed("checkpoint"):
            level = self.level_manager.current
            if level is not None and "checkpoint_01" in level.spawn_points:
                level.select_spawn("checkpoint_01")
                self.state.checkpoint_name = "checkpoint_01"
                self.respawn()
            else:
                level.select_spawn("start")
                self.state.checkpoint_name = "start"
                self.respawn()
        if self.actions.pressed("reload"):
            print("[Testbed] Reloading Level A")
            self.reload_level_a()
        if self.actions.pressed("transition"):
            print("[Testbed] Transitioning level")
            self.transition()
        if self.actions.pressed("async"):
            print("[Testbed] Starting async preparation")
            self.start_async_preparation()
        if self.actions.pressed("lock_keyboard"):
            self.actions.lock_scheme(ControlScheme.KEYBOARD_MOUSE)
            print("[Testbed] Scheme manually locked: KeyboardMouse")
        if self.actions.pressed("lock_gamepad"):
            self.actions.lock_scheme(ControlScheme.GAMEPAD)
            print("[Testbed] Scheme manually locked: Gamepad")
        if self.actions.pressed("auto"):
            self.actions.unlock_auto()
            print("[Testbed] Scheme mode restored: AUTO")
        if self.actions.pressed("camera_snap"):
            self.camera_rig.snap_to_target()
            print("[Testbed] Camera snapped")
        if self.actions.pressed("quit"):
            self.app.loop.stop()

        # Dev-tool hotkeys are strictly gated behind DEV_TOOLS_ENABLED.
        # When disabled, F1/F2/F3 must not mutate overlay mode or panel flags.
        # Direct key_pressed fallback keeps F1/F2/F3 responsive even if input
        # scheme is manually locked to Gamepad.
        if DEV_TOOLS_ENABLED and self.dev_module is not None:
            inp = self.app.input
            if self.actions.pressed("overlay") or (
                inp is not None and inp.key_pressed(pymordial.Key.F1)
            ):
                mode = self.dev_module.cycle_overlay()
                print(f"[Testbed] Dev overlay [F1]: {mode}")
            if self.actions.pressed("graphics_panel") or (
                inp is not None and inp.key_pressed(pymordial.Key.F2)
            ):
                opened = self.dev_module.toggle_graphics_panel()
                print(f"[Testbed] Graphics panel [F2]: {'open' if opened else 'closed'}")
            if self.actions.pressed("module_panel") or (
                inp is not None and inp.key_pressed(pymordial.Key.F3)
            ):
                opened = self.dev_module.toggle_module_panel()
                print(f"[Testbed] Module panel [F3]: {'open' if opened else 'closed'}")

        # SSRT debug view number keys (0-9) select a view on the active page.
        # TAB toggles between page 1 and page 2. [ and ] cycle the active Hi-Z mip.
        if self.renderer is not None:
            for i in range(10):
                if self.actions.pressed(f"debug_view_{i}"):
                    self._ssrt_debug_view_index = i
                    view = self._ssrt_debug_view_for_index(self._ssrt_debug_page, i)
                    self.renderer.settings.presentation.debug_view = view
                    print(
                        f"[Testbed] SSRT debug page {self._ssrt_debug_page} view {i}: "
                        f"{self._ssrt_debug_view_name()} ({view.value})"
                    )
                    break
            if self.actions.pressed("debug_page_toggle"):
                self._ssrt_debug_page = 2 if self._ssrt_debug_page == 1 else 1
                self._ssrt_debug_view_index = 0
                view = self._ssrt_debug_view_for_index(self._ssrt_debug_page, 0)
                self.renderer.settings.presentation.debug_view = view
                print(
                    f"[Testbed] SSRT debug page {self._ssrt_debug_page} view 0: "
                    f"{self._ssrt_debug_view_name()} ({view.value})"
                )
            if self.actions.pressed("debug_hiz_mip_prev"):
                mip = self.renderer.debug_hiz_mip_cycle(-1)
                print(f"[Testbed] Hi-Z mip: {mip} / {self.renderer.debug_hiz_mip_count() - 1}")
            if self.actions.pressed("debug_hiz_mip_next"):
                mip = self.renderer.debug_hiz_mip_cycle(+1)
                print(f"[Testbed] Hi-Z mip: {mip} / {self.renderer.debug_hiz_mip_count() - 1}")
            if self.actions.pressed("noise_mode"):
                current = self.renderer.settings.ssrt.noise_mode
                new_mode = "random" if current != "random" else "static"
                self.renderer.settings.ssrt.noise_mode = new_mode
                print(f"[Testbed] SSRT noise mode: {new_mode}")

        scheme = self.actions.active_control_scheme.value
        if scheme != self.last_scheme:
            print(f"[Testbed] Active control scheme: {scheme}")
            self.last_scheme = scheme
        self._update_window_title()

    def _draw(self) -> None:
        if self.renderer is None:
            return
        self._queue_ui_test()
        self.renderer.extract_scene()
        view = self.renderer.create_view(self.camera)
        self.renderer.render_frame(view)

    def _queue_ui_test(self) -> None:
        """Queue a small screen-space UI element (exercises UIRenderer)."""
        ui = getattr(self.renderer, "ui_renderer", None)
        if ui is None:
            return
        ui.add_rect(UIRect(x=12.0, y=12.0, width=210.0, height=30.0,
                           color=(0.05, 0.05, 0.08, 0.65)))
        ui.add_text(UIText(x=18.0, y=18.0, text="UI test: PyMordial Test Hub",
                           font_size=15.0, color=(1.0, 0.95, 0.75, 1.0)))

    def _drain_pending_resize(self) -> None:
        """Synchronize metrics and GPU targets on a passive OS window resize.

        Uses ``sync_drawable_size`` instead of calling ``set_mode`` back at the
        window backend, which avoids SDL resize jitter and preserves active
        display settings (render scale, vsync, fps limit, window mode).
        """
        if self.gfx is None:
            return
        device = self.app.input.device
        display_changed = False
        if hasattr(device, "drain_pending_display_change"):
            display_changed = bool(device.drain_pending_display_change())
        pending = device.drain_pending_resize()
        if pending is None and not display_changed:
            return
        if pending is None:
            w, h = device.drawable_size
        else:
            w, h = pending
        if w <= 0 or h <= 0:
            return
        refresh_hz = getattr(device, "refresh_hz", None) if display_changed else None
        dpi_scale = getattr(device, "dpi_scale", None) if display_changed else None
        if hasattr(self.gfx, "sync_drawable_size"):
            metrics = self.gfx.sync_drawable_size(
                w,
                h,
                refresh_hz=refresh_hz,
                dpi_scale=dpi_scale,
            )
        else:
            current = self.gfx.display_config
            resized = resize_display_config(current, w, h)
            try:
                metrics = self.gfx.apply_display_config(resized)
            except Exception:
                self.gfx.resize(w, h)
                metrics = self.gfx.display_metrics
        self.camera.aspect = self.gfx.framebuffer_width / max(self.gfx.framebuffer_height, 1)
        if self.renderer is not None and hasattr(self.renderer, "resize_targets"):
            self.renderer.resize_targets(
                self.gfx.framebuffer_width,
                self.gfx.framebuffer_height,
                render_scale=self.gfx.display_config.effective_scale,
                generation=metrics.generation,
            )

    def run(self) -> None:
        self.start()
        try:
            while not self.app.loop.is_running:
                break
            self.app.loop.is_running = True
            self.app.loop._last_frame_time = time.perf_counter()
            while self.app.loop.is_running and not self.app._stopping:
                self.app.step(frame_time=None)
                self._process_diagnostics()
                self._drain_pending_resize()
                if not getattr(self.app.input.device, "window_minimized", False):
                    self._draw()
                else:
                    time.sleep(0.016)
                if self.app.input.quit_requested:
                    self.app.stop()
        finally:
            self.app.shutdown()
