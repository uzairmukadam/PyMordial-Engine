"""Main menu state."""

from __future__ import annotations

from typing import TYPE_CHECKING

from engine.graphics.device import WindowMode
from pymordial_menu import ChoiceItem, Menu, MenuItem, RebindingItem, SliderItem

from game_template.controls import (
    REBIND_TARGETS,
    apply_rebind,
    capture_keyboard_binding,
    save_bindings,
    target_label,
)
from game_template.states.base import GameState
from game_template.states.gameplay import GameplayState

if TYPE_CHECKING:
    from game_template.shell import GameShell


class MainMenuState(GameState):
    """Main menu shown when the game starts and after leaving gameplay."""

    def enter(self, shell: "GameShell") -> None:
        if getattr(shell, "atmosphere", None) is not None:
            shell.atmosphere.set_sky_enabled(False)
        if getattr(shell, "map_module", None) is not None:
            # The menu shows no world: unload every active map streamer.
            shell.map_module.shutdown_all()
        if getattr(shell, "input_actions", None) is not None:
            shell.input_actions.set_context_stack(["menu"])
        gfx = shell.gfx

        def _scale_from_gfx() -> float:
            scaling = gfx.display_config.scaling
            if scaling is None or str(scaling.kind).lower() == "none":
                return 1.0
            return float(scaling.scale)

        def _window_type_from_gfx() -> str:
            mode = gfx.display_config.window_mode
            if mode.fullscreen and mode.exclusive:
                return "Fullscreen"
            if mode.fullscreen or mode.borderless:
                return "Borderless"
            return "Windowed"

        pending = {
            "resolution": (
                int(gfx.display_config.window_width),
                int(gfx.display_config.window_height),
            ),
            "render_scale": _scale_from_gfx(),
            "window_type": _window_type_from_gfx(),
        }

        def _read_from_gfx() -> None:
            pending["resolution"] = (
                int(gfx.display_config.window_width),
                int(gfx.display_config.window_height),
            )
            pending["render_scale"] = _scale_from_gfx()
            pending["window_type"] = _window_type_from_gfx()

        def _apply_pending() -> None:
            width, height = pending["resolution"]
            gfx.set_resolution(int(width), int(height))
            window_type = pending["window_type"]
            if window_type == "Fullscreen":
                mode = WindowMode(fullscreen=True, exclusive=True)
            elif window_type == "Borderless":
                mode = WindowMode(fullscreen=True, exclusive=False)
            else:
                mode = WindowMode(fullscreen=False, borderless=False, exclusive=False)
            gfx.set_window_mode(mode)
            gfx.set_render_scale(float(pending["render_scale"]))

        def _cancel_and_back() -> None:
            _read_from_gfx()
            shell.menu_module.back()

        resolutions = tuple(gfx.supported_resolutions())
        if pending["resolution"] not in resolutions:
            resolutions = tuple(sorted(set(resolutions) | {pending["resolution"]}))

        def _make_rebind_item(target):
            def _start() -> None:
                return None

            def _poll() -> bool:
                input_service = shell.app.input
                if input_service is None:
                    return True
                binding = capture_keyboard_binding(
                    input_service, shell.input_actions
                )
                if binding is not None and binding.key is not None:
                    apply_rebind(shell.input_actions, target, binding.key)
                    save_bindings(shell.input_actions)
                    return True
                return False

            return RebindingItem(
                id=f"rebind_{target.action}_{target.binding_index}_{target.field}",
                label=target.label,
                display=lambda: target_label(shell.input_actions, target),
                start=_start,
                poll=_poll,
            )

        controls_menu = Menu(
            "CONTROLS",
            [_make_rebind_item(target) for target in REBIND_TARGETS],
            footer_text="ENTER REBIND   ESC BACK",
        )

        options_menu = Menu(
            "OPTIONS",
            [
                ChoiceItem(
                    "resolution",
                    "Resolution",
                    options=resolutions,
                    get=lambda: pending["resolution"],
                    set=lambda value: pending.__setitem__(
                        "resolution", (int(value[0]), int(value[1]))
                    ),
                    formatter=lambda value: f"{value[0]}x{value[1]}",
                ),
                SliderItem(
                    "render_scale",
                    "Scaling",
                    minimum=0.5,
                    maximum=1.0,
                    step=0.1,
                    get=lambda: pending["render_scale"],
                    set=lambda value: pending.__setitem__("render_scale", float(value)),
                    formatter=lambda value: f"{int(round(float(value) * 100))}%",
                ),
                ChoiceItem(
                    "window_type",
                    "Window Type",
                    options=("Windowed", "Borderless", "Fullscreen"),
                    get=lambda: pending["window_type"],
                    set=lambda value: pending.__setitem__("window_type", str(value)),
                ),
                MenuItem(
                    "controls",
                    "Controls",
                    submenu=controls_menu,
                ),
            ],
            secondary_items=[
                MenuItem(
                    "apply",
                    "Apply",
                    action=_apply_pending,
                ),
                MenuItem(
                    "back",
                    "Back",
                    action=_cancel_and_back,
                ),
            ],
            footer_text="UP/DOWN MOVE   LEFT/RIGHT CHANGE   ENTER SELECT",
        )

        main_menu = Menu(
            "GAME TEMPLATE",
            [
                MenuItem(
                    "new_game",
                    "New Game",
                    action=lambda: shell.switch_state(GameplayState()),
                ),
                MenuItem(
                    "continue",
                    "Continue",
                    action=lambda: shell.switch_state(GameplayState()),
                ),
                MenuItem(
                    "options",
                    "Options",
                    submenu=options_menu,
                ),
                MenuItem(
                    "exit",
                    "Exit",
                    action=shell.app.stop,
                ),
            ],
            footer_text="UP/DOWN MOVE   ENTER SELECT",
            dismissible=False,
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
