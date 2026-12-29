"""Main menu and single-Application game shell for Masala Odyssey.

One ``engine.Application`` lives for the whole program. Menu and village are
states inside it; entering/leaving the village creates or tears down a
``VillageSession`` instead of re-creating windows and engine services.
"""

from __future__ import annotations

import argparse

import numpy as np

import engine
from engine.graphics.renderer import FirstPartyRenderer
from pymordial_atmosphere import AtmosphereModule, AtmosphereSettings
from pymordial_camera import CameraRigModule
from pymordial_character import CharacterModule
from pymordial_input_actions import InputActionsModule
from pymordial_map import MapModule
from pymordial_menu import Menu, MenuItem, MenuModule

from masala_odyssey.chapters import CHAPTERS
from masala_odyssey.game import (
    VillageObjectiveModule,
    VillageSession,
    _renderer_settings,
    build_actions,
    configure_village_atmosphere,
)
from masala_odyssey.ui import masala_menu_theme
from masala_odyssey.ui_art import UIAssets


def _build_controls_menu(back) -> Menu:
    return Menu(
        "CONTROLS",
        [
            MenuItem("move", "Move", description="WASD or left stick"),
            MenuItem("camera", "Look", description="Mouse or right stick"),
            MenuItem("jump", "Jump", description="Space or gamepad South"),
            MenuItem("sprint", "Sprint", description="Left Shift or left bumper"),
            MenuItem("interact", "Interact", description="E or gamepad West"),
            MenuItem("pause", "Pause", description="Escape"),
            MenuItem("back", "Back", description="Return to settings", action=back),
        ],
        footer_text="ESC BACK",
    )


def _build_main_menu(menu_module: MenuModule, choose) -> Menu:
    controls_menu = _build_controls_menu(menu_module.back)
    settings_menu = Menu(
        "SETTINGS",
        [
            MenuItem(
                "controls",
                "Controls",
                description="View keyboard and gamepad bindings",
                submenu=controls_menu,
            ),
            MenuItem(
                "back",
                "Back",
                description="Return to the main menu",
                action=menu_module.back,
            ),
        ],
        footer_text="UP/DOWN MOVE   ENTER SELECT   ESC BACK",
    )

    chapter_items = []
    for chapter in CHAPTERS:
        label = chapter.title
        if chapter.available:
            chapter_items.append(
                MenuItem(
                    chapter.chapter_id,
                    label,
                    description=f"{chapter.tagline} - {chapter.objective}",
                    action=lambda cid=chapter.chapter_id: choose(cid),
                )
            )
        else:
            chapter_items.append(
                MenuItem(
                    chapter.chapter_id,
                    label,
                    description=f"{chapter.tagline} (coming in a later phase)",
                    enabled=False,
                )
            )
    chapters_menu = Menu(
        "CHAPTERS",
        chapter_items,
        footer_text="UP/DOWN MOVE   ENTER SELECT   ESC BACK",
    )

    return Menu(
        "MASALA ODYSSEY",
        [
            MenuItem(
                "start",
                "Start Journey",
                description="Begin in Saanjh Village, home of the dreamer",
                action=lambda: choose("village"),
            ),
            MenuItem(
                "chapters",
                "Chapters",
                description="Jump to an unlocked chapter",
                submenu=chapters_menu,
            ),
            MenuItem(
                "settings",
                "Settings",
                description="Controls and options",
                submenu=settings_menu,
            ),
            MenuItem(
                "exit",
                "Exit",
                description="Close the demo",
                action=lambda: choose("exit"),
            ),
        ],
        footer_text="UP/DOWN MOVE   ENTER SELECT",
    )


class MasalaOdyssey:
    """Single-Application shell hosting the menu and village states."""

    def __init__(self, *, headless: bool = False, width: int = 960, height: int = 540):
        self.headless = bool(headless)
        self.app = engine.Application(
            engine.AppConfig(name="masala-odyssey", headless=self.headless)
        )
        self.actions = build_actions()

        self.app.start_input()
        self.gfx = self.app.start_graphics(
            width=width, height=height, headless=self.headless
        )
        if not self.headless:
            self.app.input.set_mouse_captured(False)
        self.app.start_physics()
        self.app.start_world()

        self.actions_module = InputActionsModule(self.actions)
        self.character_module = CharacterModule()
        self.camera_module = CameraRigModule()
        self.atmosphere = AtmosphereModule(
            AtmosphereSettings(
                sun_elevation=20.0,
                sun_azimuth=38.0,
                sun_light_color=(1.0, 0.72, 0.45),
                sun_light_intensity=3.4,
                sun_light_cast_shadow=True,
            )
        )
        self.map_module = MapModule()
        self.menu_module = MenuModule(masala_menu_theme(max_visible_items=6))
        self.objective_module = VillageObjectiveModule()
        for module in (
            self.actions_module,
            self.character_module,
            self.camera_module,
            self.atmosphere,
            self.map_module,
            self.menu_module,
            self.objective_module,
        ):
            self.app.add_module_instance(module)

        self.renderer = FirstPartyRenderer(
            self.gfx, self.app.ecs, _renderer_settings()
        )
        self.renderer.initialize()
        configure_village_atmosphere(self.atmosphere, self.renderer)
        self.ui_assets = UIAssets(self.gfx)

        self.session: VillageSession | None = None
        self.menu_camera = engine.PerspectiveCamera(
            position=np.array([0.0, 2.0, 6.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            aspect=float(max(self.gfx.framebuffer_width, 1))
            / float(max(self.gfx.framebuffer_height, 1)),
            near=0.1,
            far=100.0,
        )

        self.app.loop.on_render = self._draw
        self._open_main_menu()

    # ------------------------------------------------------------------ states
    def _open_main_menu(self) -> None:
        self.session = None
        self.menu_module.set_toggle_menu(None)
        self.menu_module.open(_build_main_menu(self.menu_module, self._choose))
        if not self.headless:
            self.app.input.set_mouse_captured(False)

    def _choose(self, name: str) -> None:
        if name == "exit":
            self.menu_module.close()
            self.app.stop()
            return
        if name == "village":
            self.menu_module.close()
            self.start_village()

    def start_village(self) -> None:
        """Enter the village state (creates a fresh VillageSession)."""
        if self.session is not None:
            return
        self.session = VillageSession(
            self.app,
            gfx=self.gfx,
            renderer=self.renderer,
            actions=self.actions,
            character_module=self.character_module,
            camera_module=self.camera_module,
            map_module=self.map_module,
            atmosphere=self.atmosphere,
            pause_module=self.menu_module,
            objective_module=self.objective_module,
            ui_assets=self.ui_assets,
            on_back_to_menu=self.return_to_menu,
        )
        self.session.load_initial_chunks()
        if not self.headless:
            self.app.input.set_mouse_captured(True)

    def return_to_menu(self) -> None:
        """Tear down the village state and reopen the main menu."""
        if self.session is not None:
            self.session.shutdown()
            self.session = None
        self._open_main_menu()

    # ------------------------------------------------------------------ rendering
    def _draw(self, _dt: float) -> None:
        if self.session is not None:
            self.session.draw()
            return
        self.menu_module.render(
            self.renderer.ui_renderer,
            self.gfx.framebuffer_width,
            self.gfx.framebuffer_height,
        )
        self.renderer.extract_scene()
        view = self.renderer.create_view(self.menu_camera)
        self.renderer.render_frame(view)

    # ------------------------------------------------------------------ loop
    def run(self, frames: int | None = None) -> None:
        if frames is not None:
            self.app.start()
            try:
                for _ in range(int(frames)):
                    self.app.step(frame_time=1.0 / 60.0)
            finally:
                self.app.shutdown()
            return
        self.app.run()


def run(
    *,
    headless: bool = False,
    frames: int | None = None,
    width: int = 960,
    height: int = 540,
) -> None:
    """Run the whole game from one Application."""
    MasalaOdyssey(headless=headless, width=width, height=height).run(frames=frames)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Masala Odyssey tech demo launcher")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument(
        "--start",
        choices=("village",),
        default=None,
        help="Skip the menu and launch a chapter directly",
    )
    args = parser.parse_args(argv)
    if args.start == "village":
        from masala_odyssey.game import run as village_run

        village_run(
            headless=args.headless,
            frames=args.frames,
            width=args.width,
            height=args.height,
        )
        return
    run(
        headless=args.headless,
        frames=args.frames,
        width=args.width,
        height=args.height,
    )


if __name__ == "__main__":
    main()
