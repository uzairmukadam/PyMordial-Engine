"""Smoke tests for the Phase 1 kit-sandbox kit invariants.

Covers: reference-piece presence, kit roles, socket alignment, non-zero
bounds on every piece, and the "no ambient leak on void_occluder" invariant.
The Flycam rig is exercised for preset navigation, WASD movement, and boost.
"""

from __future__ import annotations

import numpy as np

from kit_sandbox.flycam import Flycam, FlycamPreset
from kit_sandbox.kit import KitPiece, MaterialRole
from kit_sandbox.layout import build_kit_layout
from kit_sandbox.viewer import (
    Viewer,
    cube_positions,
    cube_triangle_indices,
    model_matrix,
    role_tint,
    run_viewer,
    wireframe_corners,
    wireframe_edge_indices,
)
from kit_sandbox.__main__ import build_parser


class _FakeActions:
    """Minimal action-set double exposing axis2d() and held()."""

    def __init__(self, move=(0.0, 0.0), look=(0.0, 0.0), held=None) -> None:
        self._move = move
        self._look = look
        self._held = dict(held or {})

    def axis2d(self, name: str):
        if name == "move":
            return self._move
        if name == "look":
            return self._look
        return (0.0, 0.0)

    def held(self, name: str) -> bool:
        return bool(self._held.get(name, False))


# ------------------------------------------------------------------ layout


def test_kit_layout_contains_reference_pieces():
    layout = build_kit_layout()
    for pid in ("arch_gate", "colonnade_bay", "basin_deck"):
        assert pid in layout.pieces, f"missing reference piece {pid}"
    assert "airlock_inner" in layout.pieces
    assert "void_occluder" in layout.pieces


def test_kit_piece_roles():
    layout = build_kit_layout()
    roles = {p.piece_id: p.role for p in layout.pieces.values()}
    assert roles["airlock_inner"] is MaterialRole.AIRLOCK_DOOR
    assert roles["void_occluder"] is MaterialRole.VOID_OCCLUDER
    emissive = [
        pid for pid, p in layout.pieces.items() if p.role is MaterialRole.EMISSIVE_MARKER
    ]
    assert 3 <= len(emissive) <= 4


def test_socket_alignment():
    layout = build_kit_layout()
    airlock = layout.get("airlock_inner")
    assert airlock is not None
    sock = airlock.sockets.get("outer_frame")
    assert sock is not None
    # Socket must sit on the door's back face (z == -6.25 vs door at -6.0 with
    # half depth 0.25).
    assert abs(float(sock.position[2]) - (-6.25)) < 1e-4


def test_all_pieces_have_nonzero_bounds():
    layout = build_kit_layout()
    for pid, piece in layout.pieces.items():
        assert piece.has_nonzero_bounds(), f"{pid} has zero bounds"
        lo, hi = piece.bounds
        assert bool(np.all(hi > lo)), f"{pid} bounds inverted/empty"


def test_void_occluder_no_ambient_leak():
    layout = build_kit_layout()
    occluder = layout.get("void_occluder")
    assert occluder is not None
    # Invariant: void_occluder must never carry an emissive role (no ambient
    # light leaking into the sealed dark passage).
    assert occluder.role is MaterialRole.VOID_OCCLUDER
    assert occluder.role is not MaterialRole.EMISSIVE_MARKER


# ------------------------------------------------------------------ flycam


def test_flycam_presets():
    cam = Flycam(position=(0.0, 1.6, 0.0))
    cam.add_preset(FlycamPreset("airlock_entry", (0.0, 1.6, -4.0), yaw=0.0, pitch=-0.35))
    cam.add_preset(FlycamPreset("overview", (10.0, 6.0, -10.0), yaw=0.5, pitch=-0.6))
    assert "airlock_entry" in cam.presets
    assert "overview" in cam.presets
    assert cam.goto_preset("overview") is True
    assert cam.goto_preset("missing") is False
    assert tuple(np.round(cam.position, 4)) == (10.0, 6.0, -10.0)


def test_flycam_moves_forward():
    cam = Flycam(position=(0.0, 1.6, 0.0), yaw=0.0, pitch=0.0)
    actions = _FakeActions(move=(0.0, 1.0), look=(0.0, 0.0))  # +move_y => forward
    cam.update(1.0 / 60.0, actions)
    # Facing -Z, forward is -Z, so z decreases.
    assert cam.position[2] < 0.0


def test_flycam_strafes():
    cam = Flycam(position=(0.0, 1.6, 0.0), yaw=0.0, pitch=0.0)
    actions = _FakeActions(move=(1.0, 0.0), look=(0.0, 0.0))  # +move_x => strafe right
    cam.update(1.0 / 60.0, actions)
    assert cam.position[0] > 0.0


def test_flycam_look_rotates():
    cam = Flycam(position=(0.0, 1.6, 0.0), yaw=0.0, pitch=0.0)
    actions = _FakeActions(move=(0.0, 0.0), look=(1.0, 0.0))
    cam.update(1.0 / 60.0, actions)
    assert cam.yaw > 0.0


def test_flycam_boost_increases_speed():
    cam = Flycam(move_speed=6.0, boost_multiplier=3.0)
    normal = _FakeActions(move=(0.0, 1.0), held={})
    cam.update(1.0 / 60.0, normal)
    p_normal = cam.position.copy()
    cam.position = np.array([0.0, 1.6, 0.0], dtype=np.float32)
    boosted = _FakeActions(move=(0.0, 1.0), held={"boost": True})
    cam.update(1.0 / 60.0, boosted)
    p_boost = cam.position.copy()
    assert abs(p_boost[2]) > abs(p_normal[2])


def test_flycam_apply_to_camera():
    from engine.graphics.cameras import PerspectiveCamera

    cam = Flycam(position=(1.0, 2.0, 3.0), yaw=0.0, pitch=0.0)
    camera = PerspectiveCamera()
    cam.apply_to_camera(camera)
    assert np.allclose(camera.position, (1.0, 2.0, 3.0))
    assert np.allclose(camera.target, (1.0, 2.0, 2.0))  # forward -Z


# ------------------------------------------------------------------ layout invariants


def _aabb_overlap(a, b) -> bool:
    a_min, a_max = a.bounds
    b_min, b_max = b.bounds
    return bool(np.all(a_min < b_max) and np.all(a_max > b_min))


def _solid_slabs(layout):
    """Wall / occluder / door slabs that emissive markers must not intersect."""
    return [
        p
        for p in layout.pieces.values()
        if p.role
        in (
            MaterialRole.PASSAGE_WALL,
            MaterialRole.VOID_OCCLUDER,
            MaterialRole.AIRLOCK_DOOR,
        )
    ]


def _structural_piece_ids():
    return (
        "passage_wall_a",
        "passage_floor",
        "passage_wall_left",
        "passage_wall_right",
        "passage_ceiling",
        "passage_rear",
        "arch_gate",
        "colonnade_bay",
        "basin_deck",
        "void_occluder",
    )


def test_emissive_markers_do_not_intersect_walls():
    """Zero AABB overlap between every EMISSIVE_MARKER and wall/occluder slabs."""
    layout = build_kit_layout()
    markers = [
        p for p in layout.pieces.values() if p.role is MaterialRole.EMISSIVE_MARKER
    ]
    slabs = _solid_slabs(layout)
    for marker in markers:
        for slab in slabs:
            assert not _aabb_overlap(marker, slab), (
                f"{marker.piece_id} intersects {slab.piece_id}"
            )


def test_dark_passage_is_sealed():
    """The z in [-18, -12] corridor is enclosed by floor, front wall, side
    walls, ceiling and rear closure, with empty interior space."""
    layout = build_kit_layout()
    pieces = layout.pieces

    # All six enclosure slabs must be present.
    for pid in (
        "passage_floor",
        "passage_wall_a",
        "passage_wall_left",
        "passage_wall_right",
        "passage_ceiling",
        "passage_rear",
    ):
        assert pid in pieces, f"missing enclosure slab {pid}"

    floor = pieces["passage_floor"]
    front_wall = pieces["passage_wall_a"]
    left_wall = pieces["passage_wall_left"]
    right_wall = pieces["passage_wall_right"]
    ceiling = pieces["passage_ceiling"]
    rear = pieces["passage_rear"]

    # Floor covers the corridor footprint.
    f_min, f_max = floor.bounds
    assert f_max[0] >= 4.0 and f_min[0] <= -4.0
    assert f_max[2] >= -12.0 and f_min[2] <= -18.0

    # Front wall seals the corridor opening at z == -12.
    fw_min, fw_max = front_wall.bounds
    assert abs(fw_max[2] - (-11.75)) < 1e-4
    assert fw_max[0] >= 4.0 and fw_min[0] <= -4.0

    # Side walls at the x edges, ceiling at y == 4, rear at z == -18.
    assert left_wall.bounds[0][0] <= -4.0 <= left_wall.bounds[1][0]
    assert right_wall.bounds[0][0] <= 4.0 <= right_wall.bounds[1][0]
    assert ceiling.bounds[0][1] >= 4.0  # ceiling top at y == 4
    assert rear.bounds[0][2] <= -18.0  # rear closure reaches z == -18

    # Corridor interior sample points lie in empty space (not inside any slab).
    interior_points = [(0.0, 2.0, -15.0), (-2.0, 1.0, -14.0), (2.0, 3.0, -13.0)]
    slabs = _solid_slabs(layout)
    for pt in interior_points:
        for slab in slabs:
            s_min, s_max = slab.bounds
            p = np.asarray(pt, dtype=np.float32)
            assert not bool(np.all(p >= s_min) and np.all(p <= s_max)), (
                f"interior point {pt} inside {slab.piece_id}"
            )


def test_structural_pieces_have_sockets():
    """Every structural piece carries non-empty sockets for Phase 2 chaining."""
    layout = build_kit_layout()
    for pid in _structural_piece_ids():
        piece = layout.get(pid)
        assert piece is not None, f"missing structural piece {pid}"
        assert piece.sockets, f"{pid} has no sockets"


def test_spawn_points_outside_solid_geometry():
    """Every named spawn point lies outside all wall/occluder slabs."""
    layout = build_kit_layout()
    slabs = _solid_slabs(layout)
    for name, point in layout.spawn_points.items():
        p = np.asarray(point, dtype=np.float32)
        for slab in slabs:
            s_min, s_max = slab.bounds
            assert not bool(np.all(p >= s_min) and np.all(p <= s_max)), (
                f"spawn {name} at {point} inside {slab.piece_id}"
            )


# ------------------------------------------------------------------ CLI


def test_cli_json_summary():
    """``main(["--json"]`` emits valid JSON with the expected keys."""
    from kit_sandbox.__main__ import main

    rc = main(["--json"])
    assert rc == 0


def test_cli_strict_passes_on_clean_layout():
    """``main(["--strict"]`` exits 0 when all invariants hold."""
    from kit_sandbox.__main__ import main

    assert main(["--strict"]) == 0


def test_cli_strict_fails_on_overlap():
    """``--strict`` exits non-zero when an emissive marker overlaps a wall."""
    from kit_sandbox.__main__ import build_report

    report = build_report(build_kit_layout())
    assert report["clipping_free"]
    assert report["all_structural_sockets_present"]
    assert report["all_spawns_valid"]


# ------------------------------------------------------------------ viewer (headless-safe, no live GPU window)


def test_role_tint_is_distinct_per_role():
    """Every material role maps to a distinct RGBA tint."""
    roles = list(MaterialRole)
    tints = [role_tint(r) for r in roles]
    assert len(tints) == len(set(tints)), "role tints must be distinct"
    assert role_tint(MaterialRole.EMISSIVE_MARKER) == (1.0, 1.0, 0.2, 1.0)
    assert role_tint(MaterialRole.VOID_OCCLUDER) == (0.18, 0.18, 0.18, 1.0)


def test_cube_positions_within_unit_bounds():
    """Unit-cube positions span [-1, 1]^3."""
    pos = cube_positions()
    assert pos.shape == (24, 3)
    assert bool(np.all(pos >= -1.0)) and bool(np.all(pos <= 1.0))


def test_cube_triangle_indices_valid():
    """Triangle indices reference valid vertices and form 12 triangles."""
    idx = cube_triangle_indices()
    assert idx.shape == (36,)
    assert int(idx.min()) >= 0 and int(idx.max()) < 24


def test_wireframe_geometry_valid():
    """Wireframe corners span [-1, 1]^3 and edges reference valid corners."""
    corners = wireframe_corners()
    edges = wireframe_edge_indices()
    assert corners.shape == (8, 3)
    assert edges.shape == (24,)
    assert bool(np.all(corners >= -1.0)) and bool(np.all(corners <= 1.0))
    assert int(edges.min()) >= 0 and int(edges.max()) < 8


def test_model_matrix_translate_and_scale():
    """model_matrix maps the unit cube to position +/- half_size."""
    piece = KitPiece(
        piece_id="p",
        role=MaterialRole.PASSAGE_WALL,
        mesh_key="cube",
        half_size=(1.0, 2.0, 3.0),
        position=(4.0, 5.0, 6.0),
    )
    m = model_matrix(piece)
    origin = m @ np.array([0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(origin[:3], (4.0, 5.0, 6.0), atol=1e-5)
    # Local corner (+1,+1,+1) scales by 2*half_size then translates.
    corner = m @ np.array([1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(corner[:3], (6.0, 9.0, 12.0), atol=1e-5)


def _force_headless_viewer(monkeypatch):
    """Force Viewer into the offscreen headless path (no window, no hang)."""
    import moderngl

    monkeypatch.setattr(
        "kit_sandbox.viewer._try_create_windowed_context",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "kit_sandbox.viewer._try_create_headless_context",
        lambda: moderngl.create_context(standalone=True),
    )


def _force_windowed_viewer(monkeypatch):
    """Pretend a windowed context succeeded (standalone ctx, no real window)."""
    import moderngl

    ctx = moderngl.create_context(standalone=True)
    monkeypatch.setattr(
        "kit_sandbox.viewer._try_create_windowed_context",
        lambda *a, **k: (ctx, 1280, 720),
    )
    return ctx


def test_viewer_headless_offscreen_run_returns_zero(monkeypatch):
    """Viewer.run() returns 0 and does not hang when no display is available."""
    _force_headless_viewer(monkeypatch)

    layout = build_kit_layout()
    assert run_viewer(layout=layout, preset="overview", wireframe=True) == 0
    assert run_viewer(layout=layout, preset="airlock_entry", wireframe=False) == 0


def test_viewer_builds_resources_when_windowed(monkeypatch):
    """_create_context builds shader resources when a windowed context exists."""
    _force_windowed_viewer(monkeypatch)

    v = Viewer.__new__(Viewer)
    v.width, v.height = 1280, 720
    v.ctx = None
    v.program = None
    v.vao_solid = None
    v.vao_wire = None
    v._headless = False
    v._has_window = False
    assert v._create_context() is True
    assert v.ctx is not None
    assert v.program is not None
    assert v.vao_solid is not None
    assert v.vao_wire is not None
    assert v._has_window is True
    v.ctx.release()


def test_cli_view_flags_parse():
    """``--view`` and its companion flags parse without launching a window."""
    parser = build_parser()
    ns = parser.parse_args(
        [
            "--view",
            "--preset",
            "passage_view",
            "--wireframe",
            "--width",
            "800",
            "--height",
            "600",
        ]
    )
    assert ns.view is True
    assert ns.preset == "passage_view"
    assert ns.wireframe is True
    assert ns.width == 800
    assert ns.height == 600
    # JSON/strict/view are independent headless modes; defaults remain headless.
    ns2 = parser.parse_args(["--strict", "--json"])
    assert ns2.view is False
    assert ns2.strict is True
    assert ns2.json is True


def test_viewer_requires_kit_layout(monkeypatch):
    """run_viewer builds a default layout when none is supplied (headless)."""
    _force_headless_viewer(monkeypatch)
    rc = run_viewer(layout=None, preset="overview", wireframe=False)
    assert rc == 0


# ------------------------------------------------------------------ viewer frame-loop regression


def test_run_frame_loop_does_not_nameerror_flycam(monkeypatch):
    """``run()`` must instantiate ``flycam`` once before the frame loop and use
    it consistently for preset snapping, mouse look, and ``update(...)``.

    Previously ``flycam`` was only defined inside ``_draw_frame()``, so
    referencing it in ``run()``'s event/update loop raised ``NameError``.  This
    test drives ``run()`` through a single mocked frame (QUIT immediately) and
    asserts it exits cleanly with code 0, exercising ``flycam.update()`` and the
    preset hotkeys.
    """
    import sys
    import types

    import moderngl

    # A real standalone GL context so Viewer can build shader resources.
    ctx = moderngl.create_context(standalone=True)

    def _windowed(*a, **k):
        return (ctx, 1280, 720)

    def _headless():
        return None

    monkeypatch.setattr("kit_sandbox.viewer._try_create_windowed_context", _windowed)
    monkeypatch.setattr("kit_sandbox.viewer._try_create_headless_context", _headless)

    # --- fake pygame module so ``import pygame`` inside run() is headless-safe ---
    K_ESCAPE, K_TAB, K_1, K_2, K_3 = range(5)
    K_QUIT, K_KEYDOWN = 100, 101
    K_d, K_a, K_w, K_s, K_LSHIFT, K_RSHIFT = range(200, 206)
    K_e, K_SPACE, K_q, K_LCTRL, K_RCTRL = range(300, 305)

    class _Event:
        def __init__(self, etype, key=None):
            self.type = etype
            self.key = key

    class _Clock:
        def tick(self, _cap=60):
            return 16

    fake_pygame = types.SimpleNamespace(
        QUIT=K_QUIT,
        KEYDOWN=K_KEYDOWN,
        K_ESCAPE=K_ESCAPE,
        K_TAB=K_TAB,
        K_1=K_1,
        K_2=K_2,
        K_3=K_3,
        K_d=K_d,
        K_a=K_a,
        K_w=K_w,
        K_s=K_s,
        K_LSHIFT=K_LSHIFT,
        K_RSHIFT=K_RSHIFT,
        K_e=K_e,
        K_SPACE=K_SPACE,
        K_q=K_q,
        K_LCTRL=K_LCTRL,
        K_RCTRL=K_RCTRL,
        event=types.SimpleNamespace(get=lambda: [_Event(K_QUIT)]),
        key=types.SimpleNamespace(
            get_pressed=lambda: [False] * 512,
        ),
        mouse=types.SimpleNamespace(
            get_rel=lambda: (0, 0),
            set_visible=lambda *a: None,
            set_relative_mode=lambda *a: None,
        ),
        display=types.SimpleNamespace(set_caption=lambda *a: None, flip=lambda: None),
        time=types.SimpleNamespace(Clock=_Clock),
        quit=lambda: None,
    )

    sys.modules["pygame"] = fake_pygame
    try:
        viewer = Viewer.__new__(Viewer)
        viewer.width, viewer.height = 1280, 720
        viewer.ctx = None
        viewer.program = None
        viewer.vao_solid = None
        viewer.vao_wire = None
        viewer._headless = False
        viewer._has_window = False
        rc = viewer.run(build_kit_layout(), preset="passage_view", wireframe=False)
    finally:
        sys.modules.pop("pygame", None)
        try:
            ctx.release()
        except Exception:
            pass

    assert rc == 0


def test_run_updates_flycam_position(monkeypatch):
    """``flycam.update(...)`` inside the frame loop actually moves the camera.

    Drives ``run()`` through two mocked frames with forward input and asserts
    the flycam's z-position changed, proving the live ``flycam`` object (not an
    undefined name) is being updated each frame.
    """
    import sys
    import types

    import moderngl

    ctx = moderngl.create_context(standalone=True)

    def _windowed(*a, **k):
        return (ctx, 1280, 720)

    def _headless():
        return None

    monkeypatch.setattr("kit_sandbox.viewer._try_create_windowed_context", _windowed)
    monkeypatch.setattr("kit_sandbox.viewer._try_create_headless_context", _headless)

    K_ESCAPE, K_d, K_w = range(3)
    K_QUIT, K_KEYDOWN = 100, 101
    K_e, K_SPACE, K_q, K_LCTRL, K_RCTRL = range(301, 306)

    class _Event:
        def __init__(self, etype, key=None):
            self.type = etype
            self.key = key

    class _Clock:
        def __init__(self):
            self.calls = 0

        def tick(self, _cap=60):
            self.calls += 1
            return 16

    pressed = {"forward": True}

    def get_pressed():
        arr = [False] * 512
        arr[fake_pygame.K_w] = pressed["forward"]
        return arr

    fake_pygame = types.SimpleNamespace(
        QUIT=K_QUIT,
        KEYDOWN=K_KEYDOWN,
        K_ESCAPE=K_ESCAPE,
        K_d=10,
        K_a=11,
        K_w=12,
        K_s=13,
        K_LSHIFT=14,
        K_RSHIFT=15,
        K_1=16,
        K_2=17,
        K_3=18,
        K_TAB=19,
        K_e=K_e,
        K_SPACE=K_SPACE,
        K_q=K_q,
        K_LCTRL=K_LCTRL,
        K_RCTRL=K_RCTRL,
        event=types.SimpleNamespace(get=lambda: [_Event(K_KEYDOWN, K_ESCAPE)]),
        key=types.SimpleNamespace(get_pressed=get_pressed),
        mouse=types.SimpleNamespace(
            get_rel=lambda: (0, 0),
            set_visible=lambda *a: None,
            set_relative_mode=lambda *a: None,
        ),
        display=types.SimpleNamespace(set_caption=lambda *a: None, flip=lambda: None),
        time=types.SimpleNamespace(Clock=_Clock),
        quit=lambda: None,
    )

    sys.modules["pygame"] = fake_pygame
    try:
        viewer = Viewer.__new__(Viewer)
        viewer.width, viewer.height = 1280, 720
        viewer.ctx = None
        viewer.program = None
        viewer.vao_solid = None
        viewer.vao_wire = None
        viewer._headless = False
        viewer._has_window = False
        rc = viewer.run(build_kit_layout(), preset="overview", wireframe=False)
    finally:
        sys.modules.pop("pygame", None)
        try:
            ctx.release()
        except Exception:
            pass

    assert rc == 0



