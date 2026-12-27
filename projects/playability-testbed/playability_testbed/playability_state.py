from __future__ import annotations

from pymordial_animation import Skeleton, SkeletonBone, BoneTransform, Pose, AnimationClip, ClipTrack, ClipPlayer
from pymordial_ui import Container, Label, Button, HUD, Page, Menu
from pymordial_developer import DiagnosticRegistry, DeveloperConsole


def build_playability_state():
    skeleton = Skeleton((
        SkeletonBone("root", name="Root"),
        SkeletonBone("hips", "root", name="Hips"),
    ))
    idle_track = ClipTrack(
        "hips",
        [0.0, 1.0],
        [(0.0, 0.0, 0.0), (0.0, 0.05, 0.0)],
        [(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
        [(1.0, 1.0, 1.0), (1.0, 1.0, 1.0)],
    )
    clip = AnimationClip("idle", 1.0, {"hips": idle_track}, loop=True)
    player = ClipPlayer(skeleton, clip)
    player.play()

    menu_page = Page("test_menu")
    menu_page.default_focus = "continue"
    continue_button = menu_page.add(Button("continue", "Continue"))
    hud = HUD()
    hud.set_binding("level", lambda: "a")
    menu = Menu()
    menu.add_page(menu_page)

    diagnostics = DiagnosticRegistry()
    diagnostics.register("character", lambda: {"grounded": True, "speed": 0.0})
    diagnostics.register("animation", lambda: {"clip": clip.name, "time": player.normalized_time})
    console = DeveloperConsole()
    console.register("status", lambda args: "playability-testbed-ready")

    return {
        "pose": Pose(skeleton),
        "player": player,
        "clip": clip,
        "menu": menu,
        "button": continue_button,
        "hud": hud,
        "diagnostics": diagnostics,
        "console": console,
    }
