"""Placeholder gameplay state."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
        shell.menu_module.render(
            shell.renderer.ui_renderer,
            shell.gfx.framebuffer_width,
            shell.gfx.framebuffer_height,
        )


__all__ = ["GameplayState"]
