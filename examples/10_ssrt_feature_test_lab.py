"""SSRT Feature Test Lab — a controlled, deterministic scene for SSRT validation.

A permanent manual-testing environment for the shared Screen-Space Ray Tracing
(SSRT) subsystem. It builds only primitive geometry, neutral materials and a
small number of controlled lights through the existing public APIs, so the
current behaviour of every SSRT consumer can be inspected by eye and compared
across runtime toggles.

The lab is divided into five spatially distinct areas:

    NORTH
    +---------------------------+---------------------------+
    |  BENT NORMAL              |  SPECULAR OCCLUSION       |
    |  (walls, alcove, pillar)  |  (roughness rows)         |
    +---------------------------+---------------------------+
    |                    STRESS / FAILURE                   |
    |  (thin geometry, recesses, grazing angles, borders)   |
    +---------------------------+---------------------------+
    |  REFRACTION               |  SPECULAR VISIBILITY/SSR  |
    |  (contrast panel + glass) |  (mirror floor + content) |
    +---------------------------+---------------------------+
    SOUTH

Each area is built by its own ``build_*_area`` helper and is reachable by free
flight. Camera presets jump to a useful view of each area.

This scene does not modify or tune any renderer algorithm. Rendering options
(GI mode, AO mode, SSR, specular occlusion, refraction, debug views) are
provided by the engine's existing debug/settings system (F1/F2/F3) and are not
duplicated here.

Run::

    python examples/10_ssrt_feature_test_lab.py
    python examples/10_ssrt_feature_test_lab.py --headless --frames 30

Controls:
    1-9   camera presets (see CAMERA_PRESETS)
    H     toggle the help overlay
    Home  reset the camera to the starting pose
    WASD/QE + mouse   free flight (see examples/_common.py)

Debug views of interest (F2 -> G-Buffer Debug):
    SSRT_DIRECTION (33)            bent/open diffuse direction
    SSRT_SPECULAR_VISIBILITY (34)  short-range specular visibility
    SSRT_REFRACTION (36)           screen-space refraction transport
    SSRT_VISIBILITY_RAW (30)       shared local-diffuse visibility
    SSRT_AO (31)                   final SSRT ambient occlusion
    SSRTGI / SSRTGI_RAW / ...        GI diagnostics
"""

from __future__ import annotations

import math

import pygame
from _common import FlyCameraControls, create_app, create_parser

from engine.app.module import ProjectModule
from engine.camera import FreeFlyCamera
from engine.ui import UILabel, UIPanel, UIScreen

# ---------------------------------------------------------------------------
# Materials (simple parameter sets; no textures)
# ---------------------------------------------------------------------------

MATERIALS: dict[str, dict] = {
    # Neutral matte — the default diffuse receiver used across every area.
    "neutral": {"color": (0.62, 0.62, 0.64), "roughness": 0.85, "metallic": 0.0},
    # Bright neutral matte — high-albedo receiver for bounce/contrast tests.
    "neutral_bright": {"color": (0.88, 0.88, 0.90), "roughness": 0.80, "metallic": 0.0},
    # Dark matte — low-albedo receiver for contrast and AO visibility.
    "dark": {"color": (0.06, 0.06, 0.07), "roughness": 0.90, "metallic": 0.0},
    # Saturated matte surfaces — drive visible color bleeding and reflection content.
    "red": {"color": (0.85, 0.12, 0.10), "roughness": 0.92, "metallic": 0.0},
    "green": {"color": (0.10, 0.78, 0.18), "roughness": 0.92, "metallic": 0.0},
    "blue": {"color": (0.10, 0.22, 0.88), "roughness": 0.92, "metallic": 0.0},
    "white": {"color": (0.97, 0.97, 0.97), "roughness": 0.90, "metallic": 0.0},
    # Smooth metal — mirror-like SSR surface.
    "metal_smooth": {"color": (0.92, 0.92, 0.95), "roughness": 0.05, "metallic": 1.0},
    # Medium-rough metal — SSR with visible roughness response.
    "metal_medium": {"color": (0.85, 0.80, 0.70), "roughness": 0.30, "metallic": 1.0},
    # Rough metal — near the SSR roughness cutoff.
    "metal_rough": {"color": (0.70, 0.70, 0.72), "roughness": 0.60, "metallic": 1.0},
    # Emissive — feeds SSRTGI emissive bounce where supported.
    "emissive": {"color": (1.0, 0.85, 0.55), "roughness": 0.90, "metallic": 0.0, "emissive_intensity": 4.0},
}

# Glass-like transmissive materials. ``is_transmissive`` marks the surface so the
# SSRT refraction pass classifies it per pixel; the base colour tints what passes
# through (see ssrt_refraction_composite.frag).
GLASS_CLEAR = {"color": (0.92, 0.96, 1.0), "roughness": 0.05, "metallic": 0.0, "is_transmissive": True}
GLASS_TINTED = {"color": (0.55, 0.85, 0.95), "roughness": 0.08, "metallic": 0.0, "is_transmissive": True}


def create_materials() -> dict[str, dict]:
    """Returns the shared material parameter table used by every area."""
    return MATERIALS


# ---------------------------------------------------------------------------
# Primitive helpers
# ---------------------------------------------------------------------------


def _prim(app, shape: str, position, dimensions, mat: dict, rotation=None) -> int:
    """Creates one static primitive from a material parameter set."""
    kwargs = dict(
        shape=shape,
        position=position,
        dimensions=dimensions,
        color=mat["color"],
        roughness=mat["roughness"],
        metallic=mat["metallic"],
        is_static=True,
    )
    if "emissive_intensity" in mat:
        kwargs["emissive_intensity"] = mat["emissive_intensity"]
    if "is_transmissive" in mat:
        kwargs["is_transmissive"] = mat["is_transmissive"]
    if rotation is not None:
        kwargs["rotation"] = rotation
    return app.ecs.create_entity(**kwargs)


def _box(app, position, dimensions, mat: dict, rotation=None) -> int:
    return _prim(app, "cube", position, dimensions, mat, rotation)


# ---------------------------------------------------------------------------
# Hall shell
# ---------------------------------------------------------------------------

HALL_HALF = 34.0
WALL_H = 7.0
WALL_T = 0.4


def _build_hall(app) -> None:
    """Floor, perimeter walls and partial dividers that separate the areas."""
    _box(app, (0.0, -0.15, 0.0), (HALL_HALF * 2.0, 0.3, HALL_HALF * 2.0), MATERIALS["neutral"])
    _box(app, (0.0, WALL_H * 0.5, -HALL_HALF), (HALL_HALF * 2.0, WALL_H, WALL_T), MATERIALS["neutral"])
    _box(app, (0.0, WALL_H * 0.5, HALL_HALF), (HALL_HALF * 2.0, WALL_H, WALL_T), MATERIALS["neutral"])
    _box(app, (-HALL_HALF, WALL_H * 0.5, 0.0), (WALL_T, WALL_H, HALL_HALF * 2.0), MATERIALS["neutral"])
    _box(app, (HALL_HALF, WALL_H * 0.5, 0.0), (WALL_T, WALL_H, HALL_HALF * 2.0), MATERIALS["neutral"])

    # Column dividers between the left/right columns (leave gaps to fly through).
    for x in (-10.0, 10.0):
        _box(app, (x, WALL_H * 0.5, -18.0), (WALL_T, WALL_H, 16.0), MATERIALS["neutral"])
        _box(app, (x, WALL_H * 0.5, 18.0), (WALL_T, WALL_H, 16.0), MATERIALS["neutral"])
    # Row dividers between the north/south rows (partial, with a central gap).
    for x in (-24.0, 24.0):
        _box(app, (x, WALL_H * 0.5, -1.0), (20.0, WALL_H, WALL_T), MATERIALS["neutral"])


# ---------------------------------------------------------------------------
# Area 1 — Bent normals
# ---------------------------------------------------------------------------


def build_bent_normal_area(app) -> None:
    """Predictable occlusion configurations for bent-normal inspection.

    Validates: open floor (bent normal ~= geometric normal), near-wall (bent
    normal tilts away from the wall), concave corner/alcove (bent normal points
    toward the open region), pillar-against-wall and an object inside an alcove.
    """
    cx, cz = -18.0, -18.0
    _box(app, (cx, 0.02, cz), (16.0, 0.04, 16.0), MATERIALS["neutral"])

    # Vertical wall (west) creating a wall/floor 90-degree intersection.
    _box(app, (cx - 7.0, 2.5, cz), (0.3, 5.0, 16.0), MATERIALS["neutral_bright"])

    # Concave corner: a second wall meeting the first at 90 degrees (north-west).
    _box(app, (cx, 2.5, cz - 7.0), (16.0, 5.0, 0.3), MATERIALS["neutral_bright"])

    # Alcove: two short walls forming a recess in the north-east of the area.
    _box(app, (cx + 5.0, 2.0, cz - 5.0), (0.3, 4.0, 4.0), MATERIALS["neutral"])
    _box(app, (cx + 3.0, 2.0, cz - 7.0), (4.0, 4.0, 0.3), MATERIALS["neutral"])

    # Small object inside the alcove (bent normal should point out of the recess).
    _prim(app, "sphere", (cx + 4.0, 0.6, cz - 5.6), (1.0, 1.0, 1.0), MATERIALS["neutral_bright"])

    # Pillar close to the west wall (bent normal between pillar and wall).
    _prim(app, "cylinder", (cx - 5.6, 1.5, cz + 2.0), (0.7, 3.0, 0.7), MATERIALS["neutral_bright"])

    # Open floor control object (no nearby occluder).
    _prim(app, "sphere", (cx + 1.0, 0.7, cz + 3.0), (1.4, 1.4, 1.4), MATERIALS["neutral_bright"])


# ---------------------------------------------------------------------------
# Area 2 — Specular occlusion
# ---------------------------------------------------------------------------


def build_specular_occlusion_area(app) -> None:
    """Two roughness rows: one open, one against an occluding wall/corner.

    Validates: open objects receive little unnecessary suppression; objects near
    occluding geometry show stronger specular suppression; the effect is not a
    generic AO multiply. Compare Specular Occlusion OFF vs ON here.
    """
    cx, cz = 18.0, -18.0
    _box(app, (cx, 0.02, cz), (16.0, 0.04, 16.0), MATERIALS["neutral"])

    roughness_values = (0.0, 0.15, 0.35, 0.6, 0.9)

    # Row A — open surroundings (control). Spheres spaced along X.
    for i, rough in enumerate(roughness_values):
        mat = {"color": (0.90, 0.90, 0.92), "roughness": rough, "metallic": 1.0}
        _prim(app, "sphere", (cx - 6.0 + i * 3.0, 0.8, cz + 3.0), (1.6, 1.6, 1.6), mat)

    # Row B — near an occluding wall/corner. Same roughness progression.
    # A tall wall behind the row plus a side wall forms a corner.
    _box(app, (cx, 2.5, cz - 6.5), (16.0, 5.0, 0.3), MATERIALS["neutral"])
    _box(app, (cx - 7.0, 2.5, cz - 2.0), (0.3, 5.0, 9.0), MATERIALS["neutral"])
    for i, rough in enumerate(roughness_values):
        mat = {"color": (0.90, 0.90, 0.92), "roughness": rough, "metallic": 1.0}
        _prim(app, "sphere", (cx - 6.0 + i * 3.0, 0.8, cz - 4.5), (1.6, 1.6, 1.6), mat)


# ---------------------------------------------------------------------------
# Area 3 — Refraction
# ---------------------------------------------------------------------------


def build_refraction_area(app) -> None:
    """High-contrast background panel with transmissive objects in front.

    Validates: flat/thin baseline, thick/curved directional displacement, spatial
    coherence under camera motion, and screen-space failure visibility. Uses the
    engine's existing transmissive material flag (no second transparency path).
    """
    cx, cz = -18.0, 18.0
    _box(app, (cx, 0.02, cz), (16.0, 0.04, 16.0), MATERIALS["neutral"])

    # High-contrast background panel: vertical colour stripes on the north wall.
    # Black / white / red / green / blue, plus a fine alternating strip.
    stripe_colors = (
        MATERIALS["dark"], MATERIALS["white"], MATERIALS["red"],
        MATERIALS["green"], MATERIALS["blue"],
    )
    panel_z = cz - 7.0
    stripe_w = 2.4
    total_w = stripe_w * len(stripe_colors)
    x0 = cx - total_w * 0.5 + stripe_w * 0.5
    for i, mat in enumerate(stripe_colors):
        _box(app, (x0 + i * stripe_w, 2.2, panel_z), (stripe_w, 4.4, 0.2), mat)
    # Fine alternating black/white strip along the bottom for high-frequency detail.
    for i in range(10):
        mat = MATERIALS["white"] if i % 2 == 0 else MATERIALS["dark"]
        _box(app, (cx - 6.0 + i * 1.2, 0.5, panel_z + 0.15), (1.2, 1.0, 0.1), mat)

    # Transmissive test objects at increasing distance from the panel.
    # Flat pane (thin, simple baseline).
    _box(app, (cx - 4.0, 1.6, cz - 4.0), (2.4, 3.0, 0.08), GLASS_CLEAR)
    # Thin box.
    _box(app, (cx - 1.0, 1.4, cz - 3.0), (1.6, 2.4, 0.4), GLASS_TINTED)
    # Thick box (stronger directional displacement).
    _box(app, (cx + 2.0, 1.4, cz - 2.0), (1.8, 2.4, 1.4), GLASS_CLEAR)
    # Sphere (curved, lens-like displacement).
    _prim(app, "sphere", (cx + 5.0, 1.2, cz - 3.0), (2.0, 2.0, 2.0), GLASS_TINTED)


# ---------------------------------------------------------------------------
# Area 4 — Specular visibility / SSR
# ---------------------------------------------------------------------------


def build_specular_visibility_area(app) -> None:
    """Reflective floor with content arranged for screen-space availability tests.

    Validates: fully-available reflections, partially occluded content, content
    near the screen edge, content easily lost when moving, and content hidden
    behind another object. Inspect with the SSRT_SPECULAR_VISIBILITY debug view.
    """
    cx, cz = 18.0, 18.0
    # Large smooth reflective floor section.
    _box(app, (cx, 0.03, cz), (16.0, 0.06, 16.0), MATERIALS["metal_smooth"])

    # Tall pillar (reflected content that is easy to trace).
    _prim(app, "cylinder", (cx - 4.0, 2.0, cz - 3.0), (0.8, 4.0, 0.8), MATERIALS["neutral_bright"])
    # Cube.
    _box(app, (cx, 0.8, cz - 3.0), (1.6, 1.6, 1.6), MATERIALS["metal_medium"])
    # Sphere.
    _prim(app, "sphere", (cx + 4.0, 0.9, cz - 3.0), (1.8, 1.8, 1.8), MATERIALS["metal_rough"])

    # Wall/occluder that hides content behind it from some views.
    _box(app, (cx + 6.5, 2.0, cz + 1.0), (0.3, 4.0, 6.0), MATERIALS["neutral"])

    # Brightly coloured objects for the reflective floor to reflect.
    _prim(app, "sphere", (cx - 3.0, 0.6, cz + 3.0), (1.2, 1.2, 1.2), MATERIALS["red"])
    _prim(app, "sphere", (cx + 1.0, 0.6, cz + 3.0), (1.2, 1.2, 1.2), MATERIALS["green"])
    _box(app, (cx + 4.0, 0.6, cz + 4.0), (1.2, 1.2, 1.2), MATERIALS["blue"])

    # Emissive object to reflect.
    _prim(app, "cube", (cx - 6.0, 1.2, cz + 1.0), (1.0, 1.6, 1.0), MATERIALS["emissive"])


# ---------------------------------------------------------------------------
# Area 5 — Screen-space stress / failure
# ---------------------------------------------------------------------------


def build_stress_area(app) -> None:
    """A deliberately hostile area for SSRT.

    Validates: missing screen-space information, edge-of-screen failures,
    visibility loss, disocclusion, thickness/depth tracing problems and grazing
    angles. The goal is to expose limitations, not to look good.
    """
    cx, cz = 0.0, 0.0
    _box(app, (cx, 0.02, cz), (18.0, 0.04, 18.0), MATERIALS["neutral"])

    # Thin walls of increasing thickness (very thin -> medium -> thick reference).
    for i, thickness in enumerate((0.02, 0.10, 0.40)):
        _box(app, (cx - 6.0 + i * 2.5, 1.5, cz - 5.0), (thickness, 3.0, 5.0), MATERIALS["neutral_bright"])

    # Deep recess: a boxed-in cavity that hides its interior from screen space.
    _box(app, (cx + 5.0, 2.0, cz - 6.0), (4.0, 4.0, 0.3), MATERIALS["neutral"])
    _box(app, (cx + 3.2, 2.0, cz - 4.0), (0.3, 4.0, 4.0), MATERIALS["neutral"])
    _box(app, (cx + 6.8, 2.0, cz - 4.0), (0.3, 4.0, 4.0), MATERIALS["neutral"])
    _box(app, (cx + 5.0, 0.4, cz - 4.5), (1.0, 0.8, 1.0), MATERIALS["red"])

    # Overlapping objects (occlusion / disocclusion).
    _box(app, (cx - 2.0, 0.8, cz + 2.0), (1.6, 1.6, 1.6), MATERIALS["neutral_bright"])
    _box(app, (cx - 1.2, 0.8, cz + 2.6), (1.6, 1.6, 1.6), MATERIALS["green"])

    # Grazing-angle surface (a long low ramp).
    q_graze = (0.0, 0.0, math.sin(math.radians(8.0)), math.cos(math.radians(8.0)))
    _box(app, (cx + 1.0, 0.5, cz + 5.0), (8.0, 0.1, 3.0), MATERIALS["metal_smooth"], rotation=q_graze)

    # Geometry near the screen border when viewed from the area centre.
    _box(app, (cx - 8.0, 1.5, cz + 7.0), (0.4, 3.0, 0.4), MATERIALS["neutral_bright"])
    _box(app, (cx + 8.0, 1.5, cz + 7.0), (0.4, 3.0, 0.4), MATERIALS["neutral_bright"])

    # Foreground object that hides a distant wall (depth discontinuity).
    _box(app, (cx, 0.5, cz + 6.5), (0.8, 1.0, 0.8), MATERIALS["red"])
    _box(app, (cx, 2.5, cz + 8.4), (12.0, 5.0, 0.3), MATERIALS["neutral"])


# ---------------------------------------------------------------------------
# Lighting
# ---------------------------------------------------------------------------


def create_lights(app) -> None:
    """Controlled lighting: sun (from config) plus a few local lights.

    The directional sun comes from the atmosphere/config; here we add a small
    number of local lights so each area has useful direct and indirect content.
    """
    app.pipeline.lights_pass.clear()

    # Bent-normal area: soft neutral fill so wall/alcove gradients read clearly.
    app.pipeline.add_point_light((-18.0, 4.0, -18.0), radius=12.0, color=(0.9, 0.92, 1.0), intensity=4.0)

    # Specular occlusion area: a spot to give the metal spheres visible content.
    app.pipeline.add_spot_light(
        position=(18.0, 6.0, -10.0), direction=(0.0, -1.0, -0.3), radius=16.0,
        inner_cone_angle=math.radians(22.0), outer_cone_angle=math.radians(36.0),
        color=(1.0, 0.95, 0.9), intensity=9.0, cast_shadow=True,
    )

    # Refraction area: bright neutral light so the contrast panel is well lit.
    app.pipeline.add_point_light((-18.0, 4.0, 12.0), radius=12.0, color=(1.0, 0.98, 0.95), intensity=6.0)

    # Specular visibility area: a spot to give the reflective floor content.
    app.pipeline.add_spot_light(
        position=(18.0, 6.0, 12.0), direction=(0.0, -1.0, -0.3), radius=16.0,
        inner_cone_angle=math.radians(22.0), outer_cone_angle=math.radians(36.0),
        color=(1.0, 0.95, 0.9), intensity=9.0, cast_shadow=True,
    )

    # Stress area: a colored local light for GI/reflection content.
    app.pipeline.add_point_light((0.0, 4.0, 0.0), radius=10.0, color=(0.4, 0.7, 1.0), intensity=5.0)


# ---------------------------------------------------------------------------
# Camera presets
# ---------------------------------------------------------------------------

# (name, position, target, fov)
CAMERA_PRESETS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], float], ...] = (
    ("OVERVIEW", (0.0, 30.0, 40.0), (0.0, 0.0, 0.0), 60.0),
    ("BENT_NORMAL", (-18.0, 3.0, -8.0), (-18.0, 1.2, -22.0), 62.0),
    ("BENT_NORMAL_CLOSE", (-14.0, 1.6, -14.0), (-24.0, 1.2, -22.0), 65.0),
    ("SPECULAR_OCCLUSION", (18.0, 3.0, -8.0), (18.0, 0.8, -22.0), 62.0),
    ("REFRACTION", (-18.0, 2.2, 26.0), (-18.0, 1.4, 10.0), 62.0),
    ("SPECULAR_VISIBILITY", (18.0, 2.4, 26.0), (18.0, 0.8, 10.0), 62.0),
    ("SSR_EDGE", (24.0, 1.6, 12.0), (12.0, 1.0, 22.0), 65.0),
    ("STRESS", (0.0, 2.6, 12.0), (0.0, 1.2, -4.0), 62.0),
    ("STRESS_CLOSE", (0.0, 1.6, 6.0), (4.0, 1.0, -4.0), 65.0),
)


def create_camera_presets() -> tuple:
    """Returns the deterministic camera preset table."""
    return CAMERA_PRESETS


# ---------------------------------------------------------------------------
# Overlay (camera presets + help)
# ---------------------------------------------------------------------------


class SSRTFeatureLabOverlay(ProjectModule):
    """Camera-preset switching and a small help/status HUD.

    Rendering options are intentionally left to the engine debug system.
    """

    name = "SSRTFeatureLabOverlay"

    def __init__(self, camera: FreeFlyCamera) -> None:
        self.camera = camera
        self.preset_index = 0
        self.show_help = True
        self.status_label: UILabel | None = None
        self.help_label: UILabel | None = None

    def on_attach(self, app) -> None:
        app.input_manager.bind_action("ssrt_lab_help", keys=[pygame.K_h])

        screen = UIScreen(name="SSRTFeatureLabHUD", is_modal=False)
        panel = screen.add_child(UIPanel(x=16.0, y=16.0, w=640.0, h=170.0))
        panel.add_child(UILabel("PYMORDIAL | SSRT FEATURE TEST LAB", x=14.0, y=10.0, w=610.0, h=26.0, font_size=17))
        self.status_label = panel.add_child(UILabel("", x=14.0, y=40.0, w=610.0, h=24.0, font_size=14))
        self.help_label = panel.add_child(UILabel(
            "1-9 camera presets | H help | Home reset | WASD/QE fly\n"
            "Areas: BENT NORMAL | SPECULAR OCCLUSION | REFRACTION | SPECULAR VISIBILITY | STRESS\n"
            "GI / AO / SSR / specular occlusion / refraction / debug views: engine debug (F1/F2/F3)",
            x=14.0, y=70.0, w=610.0, h=80.0, font_size=13,
        ))
        app.ui.set_screen(screen)

        self._apply_preset(app, 0)

    def on_update(self, app, dt: float) -> None:
        if self.status_label is not None:
            name = CAMERA_PRESETS[self.preset_index][0]
            cfg = app.pipeline.config
            self.status_label.text = (
                f"Preset: {name} | GI: {'SSRT-GI' if cfg.ssrt_gi_enabled else 'OFF'} | "
                f"AO: {'SSRT-AO' if cfg.ssrt_ao_enabled else 'OFF'} | "
                f"SSRT-Reflections: {'ON' if cfg.ssrt_reflections_enabled else 'OFF'} | "
                f"SpecOcc: {'ON' if getattr(cfg, 'ssrt_specular_occlusion', False) else 'OFF'} | "
                f"Refr: {'ON' if getattr(cfg, 'ssrt_refraction', False) else 'OFF'}"
            )
        if self.help_label is not None:
            self.help_label.visible = self.show_help

    def on_event(self, app, event: pygame.event.Event) -> bool:
        if event.type != pygame.KEYDOWN:
            return False
        if pygame.K_1 <= event.key <= pygame.K_9:
            self._apply_preset(app, event.key - pygame.K_1)
            return True
        if event.key == pygame.K_h:
            self.show_help = not self.show_help
            return True
        return False

    def _apply_preset(self, app, index: int) -> None:
        if not (0 <= index < len(CAMERA_PRESETS)):
            return
        self.preset_index = index
        _, pos, target, fov = CAMERA_PRESETS[index]
        cam = self.camera
        cam.position[:] = pos
        cam.target[:] = target
        cam.fov = fov
        cam.mark_dirty()
        # Camera cut: drop stale SSRT temporal history so the new view converges.
        for pass_name in ("ssrt_gi_pass", "ssrt_ao_pass", "ssrt_reflections_pass"):
            gi_pass = getattr(app.pipeline, pass_name, None)
            if gi_pass is not None and hasattr(gi_pass, "invalidate_history"):
                gi_pass.invalidate_history()


# ---------------------------------------------------------------------------
# Scene assembly
# ---------------------------------------------------------------------------


def build_scene(app) -> dict:
    """Builds the full feature-test lab and returns metadata for tooling."""
    _build_hall(app)
    build_bent_normal_area(app)
    build_specular_occlusion_area(app)
    build_refraction_area(app)
    build_specular_visibility_area(app)
    build_stress_area(app)
    create_lights(app)

    camera = FreeFlyCamera(position=CAMERA_PRESETS[0][1], yaw_deg=0.0, pitch_deg=0.0, move_speed=8.0)
    app.camera_manager.register_camera("ssrt_feature_lab_flycam", camera, make_active=True)
    app.add_module(FlyCameraControls(camera))

    overlay = SSRTFeatureLabOverlay(camera)
    app.add_module(overlay)

    return {
        "camera": camera,
        "overlay": overlay,
        "zones": ("BENT_NORMAL", "SPECULAR_OCCLUSION", "REFRACTION", "SPECULAR_VISIBILITY", "STRESS"),
        "presets": tuple(p[0] for p in CAMERA_PRESETS),
    }


def main(argv: list[str] | None = None) -> None:
    args = create_parser(__doc__ or "SSRT Feature Test Lab").parse_args(argv)
    app = create_app(args, "PyMordial | SSRT Feature Test Lab")
    build_scene(app)
    app.run()


if __name__ == "__main__":
    main()
