"""Main menu state."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pymordial_menu import Menu, MenuItem

from game_template.states.base import GameState
from game_template.states.gameplay import GameplayState

if TYPE_CHECKING:
    from game_template.shell import GameShell


class MainMenuState(GameState):
    """Menu state shown when the game starts and after leaving gameplay."""

    def enter(self, shell: "GameShell") -> None:
        controls_menu = Menu(
            "CONTROLS",
            [
                MenuItem("move", "Move", description="WASD / left stick"),
                MenuItem("camera", "Look", description="Mouse / right stick"),
                MenuItem("back", "Back", description="Return to menu", action=shell.menu_module.back),
            ],
        )
        settings_menu = Menu(
            "SETTINGS",
            [
                MenuItem(
                    "controls",
                    "Controls",
                    description="View the controls",
                    submenu=controls_menu,
                ),
                MenuItem(
                    "back",
                    "Back",
                    description="Return to main menu",
                    action=shell.menu_module.back,
                ),
            ],
        )
        main_menu = Menu(
            "GAME TEMPLATE",
            [
                MenuItem(
                    "play",
                    "Play",
                    description="Enter the gameplay state",
                    action=lambda: shell.switch_state(GameplayState()),
                ),
                MenuItem(
                    "settings",
                    "Settings",
                    description="Controls and options",
                    submenu=settings_menu,
                ),
                MenuItem(
                    "quit",
                    "Quit",
                    description="Close the game",
                    action=shell.app.stop,
                ),
            ],
            footer_text="UP/DOWN MOVE   ENTER SELECT",
        )
        shell.menu_module.set_toggle_menu(None)
        shell.menu_module.open(main_menu)

    def exit(self, shell: "GameShell") -> None:
        shell.menu_module.close()

    def render(self, shell: "GameShell", dt: float) -> None:
        shell.menu_module.render(
            shell.renderer.ui_renderer,
            shell.gfx.framebuffer_width,
            shell.gfx.framebuffer_height,
        )


__all__ = ["MainMenuState"]
