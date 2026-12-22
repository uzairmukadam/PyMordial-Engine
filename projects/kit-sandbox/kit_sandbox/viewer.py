"""Optional lightweight OpenGL box viewer for the kit-sandbox layout.

Strictly opt-in: only entered when ``--view`` is passed on the CLI.  All
``pygame`` / ``moderngl`` imports are lazy (inside functions) so that headless
CLI checks (``--json``, ``--strict``) and pytest never touch a GPU context and
never hang on display-less machines.

The viewer renders every ``KitPiece`` AABB as a unit cube scaled to
``2 * half_size`` and translated to ``position``, tinted by ``MaterialRole``.
A ``Flycam`` provides WASD + mouse-look navigation.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .flycam import Flycam, FlycamPreset
from .kit import KitLayout, KitPiece, MaterialRole
from .layout import build_kit_layout

__all__ = [
    "cube_positions",
    "cube_triangle_indices",
    "wireframe_corners",
    "wireframe_edge_indices",
    "role_tint",
    "quat_to_mat3",
    "model_matrix",
    "Viewer",
    "run_viewer",
]

# --------------------------------------------------------------------------- geometry

# Unit cube spanning [-1, 1]^3.  Four vertices per face, wound counter-clockwise
# when viewed from the outside (matches the playability-testbed box builder).
_CUBE_POSITIONS = np.array([
    # front face (z = +1)
    (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
    # back face (z = -1)
    (1.0, -1.0, -1.0), (-1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (1.0, 1.0, -1.0),
    # top face (y = +1)
    (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
    # bottom face (y = -1)
    (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0), (1.0, -1.0, 1.0), (-1.0, -1.0, 1.0),
    # right face (x = +1)
    (1.0, -1.0, 1.0), (1.0, -1.0, -1.0), (1.0, 1.0, -1.0), (1.0, 1.0, 1.0),
    # left face (x = -1)
    (-1.0, -1.0, -1.0), (-1.0, -1.0, 1.0), (-1.0, 1.0, 1.0), (-1.0, 1.0, -1.0),
], dtype=np.float32)

_CUBE_TRIANGLE_INDICES = np.array([
    0, 1, 2, 0, 2, 3,    # front
    4, 5, 6, 4, 6, 7,    # back
    8, 9, 10, 8, 10, 11, # top
    12, 13, 14, 12, 14, 15,  # bottom
    16, 17, 18, 16, 18, 19,  # right
    20, 21, 22, 20, 22, 23,  # left
], dtype=np.uint32)

# 8 unique cube corners (back face z=-1, then front face z=+1) for wireframe.
_WIREFRAME_CORNERS = np.array([
    (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0), (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
], dtype=np.float32)

_WIREFRAME_EDGE_INDICES = np.array([
    0, 1, 1, 2, 2, 3, 3, 0,    # back square
    4, 5, 5, 6, 6, 7, 7, 4,    # front square
    0, 4, 1, 5, 2, 6, 3, 7,    # connecting edges
], dtype=np.uint32)


def cube_positions() -> np.ndarray:
    """Unit-cube vertex positions spanning [-1, 1]^3 (24 vertices, 4 per face)."""
    return _CUBE_POSITIONS


def cube_triangle_indices() -> np.ndarray:
    """Triangle indices (36) rendering the unit cube as 12 triangles."""
    return _CUBE_TRIANGLE_INDICES


def wireframe_corners() -> np.ndarray:
    """8 unique cube corners for wireframe edge rendering."""
    return _WIREFRAME_CORNERS


def wireframe_edge_indices() -> np.ndarray:
    """Edge indices (24) rendering the 12 cube edges as lines."""
    return _WIREFRAME_EDGE_INDICES


# --------------------------------------------------------------------------- colors

_ROLE_TINTS: dict[MaterialRole, tuple[float, float, float, float]] = {
    MaterialRole.AIRLOCK_DOOR: (0.90, 0.20, 0.20, 1.0),      # red
    MaterialRole.PASSAGE_WALL: (0.60, 0.60, 0.70, 1.0),      # slate
    MaterialRole.PASSAGE_FLOOR: (0.30, 0.30, 0.35, 1.0),     # dark slate
    MaterialRole.EMISSIVE_MARKER: (1.00, 1.00, 0.20, 1.0),   # yellow
    MaterialRole.REFERENCE_ARCH: (0.20, 0.80, 0.40, 1.0),    # green
    MaterialRole.REFERENCE_COLONNADE: (0.20, 0.60, 1.00, 1.0),  # cyan
    MaterialRole.REFERENCE_BASIN: (0.80, 0.40, 1.00, 1.0),   # magenta
    MaterialRole.VOID_OCCLUDER: (0.18, 0.18, 0.18, 1.0),     # near-black
}

DEFAULT_TINT = (0.50, 0.50, 0.50, 1.0)


def role_tint(role: MaterialRole) -> tuple[float, float, float, float]:
    """RGBA tint for a material role (distinct per role)."""
    return _ROLE_TINTS.get(role, DEFAULT_TINT)


# --------------------------------------------------------------------------- transforms

def quat_to_mat3(q: tuple[float, float, float, float]) -> np.ndarray:
    """Convert a ``(x, y, z, w)`` quaternion to a 3x3 rotation matrix."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-6:
        return np.eye(3, dtype=np.float32)
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, xw = x * y, x * z, x * w
    yz, yw, zw = y * z, y * w, z * w
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw)],
        [2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw)],
        [2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float32)


def model_matrix(piece: KitPiece) -> np.ndarray:
    """4x4 model matrix: ``translate(position) @ rotate(quat) @ scale(2*half_size)``."""
    half = np.asarray(piece.half_size, dtype=np.float32)
    scale = 2.0 * half
    rot = quat_to_mat3(piece.rotation)
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = rot @ np.diag(scale)
    m[:3, 3] = np.asarray(piece.position, dtype=np.float32)
    return m


# --------------------------------------------------------------------------- camera presets

_PRESETS: dict[str, FlycamPreset] = {
    "overview": FlycamPreset("overview", (10.0, 6.0, -10.0), yaw=0.5, pitch=-0.6),
    "airlock_entry": FlycamPreset("airlock_entry", (0.0, 1.6, -4.0), yaw=0.0, pitch=-0.35),
    "passage_view": FlycamPreset("passage_view", (0.0, 2.0, -15.0), yaw=0.0, pitch=-0.35),
}

_PRESET_ORDER = ("overview", "airlock_entry", "passage_view")


# --------------------------------------------------------------------------- context (lazy, headless-safe)

def _try_create_windowed_context(width: int, height: int):
    """Lazy-import pygame/moderngl and open a windowed GL context.

    Returns ``(ctx, width, height)`` on success or ``None`` when no
    display/GL context can be created (headless machine, missing drivers).
    """
    import pygame
    import moderngl

    pygame.init()
    try:
        pygame.display.set_mode((int(width), int(height)), pygame.OPENGL | pygame.DOUBLEBUF)
    except Exception:
        return None
    try:
        ctx = moderngl.create_context(require=450)
    except Exception:
        try:
            ctx = moderngl.create_context()
        except Exception:
            return None
    return ctx, int(width), int(height)


def _try_create_headless_context():
    """Create a standalone offscreen ModernGL context (no window)."""
    import moderngl

    try:
        ctx = moderngl.create_context(standalone=True)
    except Exception:
        return None
    return ctx


# --------------------------------------------------------------------------- viewer

class Viewer:
    """Self-contained box viewer for a :class:`KitLayout`."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = int(width)
        self.height = int(height)
        self.ctx = None
        self.program = None
        self.vao_solid = None
        self.vao_wire = None
        self._headless = False
        self._has_window = False

    # -- context / resources -------------------------------------------------

    def _create_resources(self) -> None:
        import moderngl

        self.program = self.ctx.program(
            vertex_shader=(
                "#version 330\n"
                "in vec3 position;\n"
                "uniform mat4 model;\n"
                "uniform mat4 view_projection;\n"
                "void main() {\n"
                "    gl_Position = view_projection * model * vec4(position, 1.0);\n"
                "}\n"
            ),
            fragment_shader=(
                "#version 330\n"
                "uniform vec4 tint;\n"
                "uniform int u_wireframe;\n"
                "out vec4 frag_color;\n"
                "void main() {\n"
                "    if (u_wireframe == 1) {\n"
                "        frag_color = vec4(tint.rgb, tint.a);\n"
                "    } else {\n"
                "        frag_color = tint;\n"
                "    }\n"
                "}\n"
            ),
        )
        pos_vbo = self.ctx.buffer(cube_positions().tobytes())
        tris_ibo = self.ctx.buffer(cube_triangle_indices().tobytes())
        self.vao_solid = self.ctx.vertex_array(
            self.program, [(pos_vbo, "3f", "position")], tris_ibo
        )
        corner_vbo = self.ctx.buffer(wireframe_corners().tobytes())
        edge_ibo = self.ctx.buffer(wireframe_edge_indices().tobytes())
        self.vao_wire = self.ctx.vertex_array(
            self.program, [(corner_vbo, "3f", "position")], edge_ibo
        )
        self.ctx.enable(self.ctx.DEPTH_TEST)
        self.ctx.depth_func = "<"

    def _create_context(self) -> bool:
        """Open a windowed GL context, falling back to offscreen headless.

        Returns ``True`` when a context is available (windowed or headless
        offscreen), ``False`` when no GL context can be created at all.
        """
        result = _try_create_windowed_context(self.width, self.height)
        if result is not None:
            self.ctx, self.width, self.height = result
            self._headless = False
            self._has_window = True
            self._create_resources()
            return True
        self.ctx = _try_create_headless_context()
        if self.ctx is not None:
            self._headless = True
            self._has_window = False
            self._create_resources()
            return True
        return False

    # -- drawing ------------------------------------------------------------

    def _draw_frame(self, layout: KitLayout, preset: Optional[str], wireframe: bool) -> None:
        from engine.graphics.cameras import PerspectiveCamera

        camera = PerspectiveCamera(
            fov_y=60.0, near=0.1, far=1000.0, aspect=self.width / max(self.height, 1)
        )
        start = _PRESETS.get(preset, _PRESETS["overview"])
        flycam = Flycam(
            position=start.position,
            yaw=start.yaw,
            pitch=start.pitch,
        )
        flycam.goto_preset(start.name)
        flycam.apply_to_camera(camera)

        import moderngl

        self.ctx.clear(0.06, 0.08, 0.10, 1.0)
        self.ctx.enable(self.ctx.DEPTH_TEST)
        view = camera.view_matrix()
        proj = camera.projection_matrix()
        self.program["view_projection"] = proj.T.flatten().astype(np.float32)
        self.program["u_wireframe"] = 1 if wireframe else 0
        vao = self.vao_wire if wireframe else self.vao_solid
        primitive = moderngl.LINES if wireframe else moderngl.TRIANGLES

        for piece in layout.pieces.values():
            self.program["model"] = model_matrix(piece).T.flatten().astype(np.float32)
            self.program["tint"] = role_tint(piece.role)
            vao.render(primitive)

    # -- public entry -------------------------------------------------------

    def run(
        self,
        layout: KitLayout,
        preset: Optional[str] = None,
        wireframe: bool = False,
    ) -> int:
        """Run the viewer.  Returns 0 on success/graceful headless fallback."""
        if not self._create_context():
            print(
                "kit-sandbox --view: could not create a window or headless "
                "OpenGL context; skipping viewport (display-less environment)."
            )
            return 0

        if self._headless:
            # Offscreen verification: draw one frame, nothing to present.
            self._draw_frame(layout, preset, wireframe)
            print(
                "kit-sandbox --view: offscreen render complete "
                "(no display available to present)."
            )
            return 0

        # Windowed interactive loop.
        import pygame
        import moderngl

        pygame.display.set_caption("kit-sandbox --view")
        clock = pygame.time.Clock()
        preset_names = list(_PRESET_ORDER)
        preset_index = preset_names.index(preset) if preset in preset_names else 0

        # Instantiate the flycam once, initialized with the requested preset.
        start = _PRESETS.get(preset, _PRESETS["overview"])
        flycam = Flycam(position=start.position, yaw=start.yaw, pitch=start.pitch)
        flycam.goto_preset(start.name)

        from engine.graphics.cameras import PerspectiveCamera

        camera = PerspectiveCamera(
            fov_y=60.0, near=0.1, far=1000.0, aspect=self.width / max(self.height, 1)
        )
        flycam.apply_to_camera(camera)

        mouse_grabbed = True
        pygame.mouse.set_visible(False)
        pygame.mouse.set_relative_mode(True)

        running = True
        while running:
            dt = min(clock.tick(60) / 1000.0, 0.1)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_TAB:
                        mouse_grabbed = not mouse_grabbed
                        pygame.mouse.set_relative_mode(mouse_grabbed)
                        pygame.mouse.set_visible(not mouse_grabbed)
                    elif event.key in (pygame.K_1, pygame.K_KP1):
                        flycam.goto_preset("overview")
                    elif event.key in (pygame.K_2, pygame.K_KP2):
                        flycam.goto_preset("airlock_entry")
                    elif event.key in (pygame.K_3, pygame.K_KP3):
                        flycam.goto_preset("passage_view")

            keys = pygame.key.get_pressed()
            rel_x, rel_y = pygame.mouse.get_rel()
            move_x = float(bool(keys[pygame.K_d]) - bool(keys[pygame.K_a]))
            move_y = float(bool(keys[pygame.K_w]) - bool(keys[pygame.K_s]))
            boost = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])

            # Actions double consumed by Flycam.update (move/look/boost).
            class _PygameActions:
                def __init__(self, move, look, held):
                    self._move = move
                    self._look = look
                    self._held = dict(held)

                def axis2d(self, name: str):
                    if name == "move":
                        return self._move
                    if name == "look":
                        return self._look
                    return (0.0, 0.0)

                def held(self, name: str) -> bool:
                    return bool(self._held.get(name, False))

            flycam.update(
                dt,
                _PygameActions(move=(move_x, move_y), look=(rel_x, rel_y), held={"boost": boost}),
            )

            # Vertical movement (Q/E or Space/Ctrl) -- Flycam is level-flight only.
            up = bool(keys[pygame.K_e] or keys[pygame.K_SPACE])
            down = bool(keys[pygame.K_q] or keys[pygame.K_LCTRL] or keys[pygame.K_RCTRL])
            vertical = float(up) - float(down)
            if vertical != 0.0:
                speed = flycam.move_speed * (flycam.boost_multiplier if boost else 1.0)
                flycam.position[1] += vertical * speed * dt

            flycam.apply_to_camera(camera)

            self.ctx.clear(0.06, 0.08, 0.10, 1.0)
            self.ctx.enable(self.ctx.DEPTH_TEST)
            view = camera.view_matrix()
            proj = camera.projection_matrix()
            self.program["view_projection"] = proj.T.flatten().astype(np.float32)
            self.program["u_wireframe"] = 1 if wireframe else 0
            vao = self.vao_wire if wireframe else self.vao_solid
            primitive = moderngl.LINES if wireframe else moderngl.TRIANGLES

            for piece in layout.pieces.values():
                self.program["model"] = model_matrix(piece).T.flatten().astype(np.float32)
                self.program["tint"] = role_tint(piece.role)
                vao.render(primitive)

            if self._has_window:
                pygame.display.flip()

        pygame.mouse.set_relative_mode(False)
        pygame.mouse.set_visible(True)
        pygame.quit()
        return 0


def run_viewer(
    layout: Optional[KitLayout] = None,
    preset: Optional[str] = None,
    wireframe: bool = False,
    width: int = 1280,
    height: int = 720,
) -> int:
    """Convenience entry point used by ``__main__`` when ``--view`` is given."""
    if layout is None:
        layout = build_kit_layout()
    viewer = Viewer(width=width, height=height)
    return viewer.run(layout, preset=preset, wireframe=wireframe)
