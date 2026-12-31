"""Main menu state."""

from __future__ import annotations

from typing import TYPE_CHECKING

from engine.graphics.device import WindowMode
from pymordial_menu import ChoiceItem, Menu, MenuItem, SliderItem, ToggleItem

from game_template.states.base import GameState
from game_template.states.gameplay import GameplayState

if TYPE_CHECKING:
    from game_template.shell import GameShell


class MainMenuState(GameState):
    """Menu state shown when the game starts and after leaving gameplay."""

    def enter(self, shell: "GameShell") -> None:
        gfx = shell.gfx

        def _scale_from_gfx() -> float:
            scaling = gfx.display_config.scaling
            if scaling is None or str(scaling.kind).lower() == "none":
                return 1.0
            return float(scaling.scale)

        pending = {
            "fullscreen": bool(gfx.display_config.window_mode.fullscreen),
            "resolution": (
                int(gfx.display_config.window_width),
                int(gfx.display_config.window_height),
            ),
            "render_scale": _scale_from_gfx(),
        }

        def _read_from_gfx() -> None:
            pending["fullscreen"] = bool(gfx.display_config.window_mode.fullscreen)
            pending["resolution"] = (
                int(gfx.display_config.window_width),
                int(gfx.display_config.window_height),
            )
            pending["render_scale"] = _scale_from_gfx()

        def _apply_pending() -> None:
            width, height = pending["resolution"]
            gfx.set_resolution(int(width), int(height))
            gfx.set_window_mode(
                WindowMode(
                    fullscreen=bool(pending["fullscreen"]),
                    exclusive=bool(pending["fullscreen"]),
                )
            )
            gfx.set_render_scale(float(pending["render_scale"]))

        def _cancel_and_back() -> None:
            _read_from_gfx()
            shell.menu_module.back()

        resolutions = tuple(gfx.supported_resolutions())
        if pending["resolution"] not in resolutions:
            resolutions = tuple(sorted(set(resolutions) | {pending["resolution"]}))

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
                ChoiceItem(
                    "resolution",
                    "Resolution",
                    options=resolutions,
                    get=lambda: pending["resolution"],
                    set=lambda value: pending.__setitem__(
                        "resolution", (int(value[0]), int(value[1]))
                    ),
                    description="Change the window resolution",
                    formatter=lambda value: f"{value[0]}x{value[1]}",
                ),
                ToggleItem(
                    "fullscreen",
                    "Fullscreen",
                    get=lambda: pending["fullscreen"],
                    set=lambda value: pending.__setitem__("fullscreen", bool(value)),
                    description="Toggle exclusive fullscreen",
                    on_text="On",
                    off_text="Off",
                ),
                SliderItem(
                    "render_scale",
                    "Render Scale",
                    minimum=0.5,
                    maximum=1.0,
                    step=0.1,
                    get=lambda: pending["render_scale"],
                    set=lambda value: pending.__setitem__("render_scale", float(value)),
                    description="Internal render resolution scale",
                    formatter=lambda value: f"{int(round(float(value) * 100))}%",
                ),
                MenuItem(
                    "controls",
                    "Controls",
                    description="View the controls",
                    submenu=controls_menu,
                ),
            ],
            secondary_items=[
                MenuItem(
                    "apply",
                    "Apply",
                    description="Apply the changed graphics settings",
                    action=_apply_pending,
                ),
                MenuItem(
                    "back",
                    "Back",
                    description="Discard changes and return to main menu",
                    action=_cancel_and_back,
                ),
            ],
            footer_text="UP/DOWN MOVE   LEFT/RIGHT CHANGE   ENTER SELECT",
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
