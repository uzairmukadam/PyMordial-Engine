"""Placeholder gameplay state."""

from __future__ import annotations

from typing import TYPE_CHECKING

from engine.graphics.renderer.ui import UIAnchor, UIText
from pymordial_menu import Menu, MenuItem

from game_template.states.base import GameState

if TYPE_CHECKING:
    from game_template.shell import GameShell


class GameplayState(GameState):
    """Minimal gameplay state with a pause menu.

    This is where the actual game world will be created later. For now it
    proves state switching, pause input and menu return flow.
    """

    def enter(self, shell: "GameShell") -> None:
        def _back_to_menu() -> None:
            shell.menu_module.close()
            from game_template.states.main_menu import MainMenuState

            shell.switch_state(MainMenuState())

        pause_menu = Menu(
            "PAUSED",
            [
                MenuItem(
                    "resume",
                    "Resume",
                    description="Return to gameplay",
                    action=shell.menu_module.close,
                ),
                MenuItem(
                    "menu",
                    "Back to Main Menu",
                    description="Leave the gameplay state",
                    action=_back_to_menu,
                ),
            ],
            footer_text="UP/DOWN MOVE   ENTER SELECT   ESC RESUME",
        )
        shell.menu_module.set_toggle_menu(pause_menu)

    def exit(self, shell: "GameShell") -> None:
        shell.menu_module.set_toggle_menu(None)
        shell.menu_module.close()

    def render(self, shell: "GameShell", dt: float) -> None:
        width = shell.gfx.framebuffer_width
        height = shell.gfx.framebuffer_height
        shell.menu_module.render(shell.renderer.ui_renderer, width, height)
        if not shell.menu_module.is_open:
            shell.renderer.ui_renderer.add_text(
                UIText(
                    width * 0.5,
                    height * 0.5 - 12.0,
                    "GAMEPLAY STATE",
                    font_size=32.0,
                    color=(0.96, 0.92, 0.84, 0.9),
                    anchor=UIAnchor.CENTER,
                    layer=1,
                )
            )
            shell.renderer.ui_renderer.add_text(
                UIText(
                    width * 0.5,
                    height * 0.5 + 28.0,
                    "Press ESC to open the pause menu",
                    font_size=16.0,
                    color=(0.8, 0.76, 0.7, 0.8),
                    anchor=UIAnchor.CENTER,
                    layer=1,
                )
            )


__all__ = ["GameplayState"]
