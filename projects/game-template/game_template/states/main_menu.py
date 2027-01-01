"""Main menu state."""

from __future__ import annotations

from typing import TYPE_CHECKING

from engine.graphics.device import WindowMode
from pymordial_menu import ChoiceItem, Menu, MenuItem, SliderItem

from game_template.states.base import GameState
from game_template.states.gameplay import GameplayState

if TYPE_CHECKING:
    from game_template.shell import GameShell


class MainMenuState(GameState):
    """Main menu shown when the game starts and after leaving gameplay."""

    def enter(self, shell: "GameShell") -> None:
        if getattr(shell, "atmosphere", None) is not None:
            shell.atmosphere.set_sky_enabled(False)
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
            "cloud_pattern": shell.atmosphere.cloud_pattern,
            "cloud_coverage": shell.atmosphere.cloud_coverage_percent,
            "cloud_thickness": shell.atmosphere.cloud_thickness_percent,
            "cloud_speed": shell.atmosphere.cloud_wind_speed,
            "cloud_direction": shell.atmosphere.cloud_wind_direction,
            "time_of_day": (
                shell.atmosphere.time_of_day_hours
                if shell.atmosphere.time_of_day_hours is not None
                else 12.0
            ),
            "day_cycle_speed": shell.atmosphere.settings.day_cycle_speed,
        }

        def _read_from_gfx() -> None:
            pending["resolution"] = (
                int(gfx.display_config.window_width),
                int(gfx.display_config.window_height),
            )
            pending["render_scale"] = _scale_from_gfx()
            pending["window_type"] = _window_type_from_gfx()
            pending["cloud_pattern"] = shell.atmosphere.cloud_pattern
            pending["cloud_coverage"] = shell.atmosphere.cloud_coverage_percent
            pending["cloud_thickness"] = shell.atmosphere.cloud_thickness_percent
            pending["cloud_speed"] = shell.atmosphere.cloud_wind_speed
            pending["cloud_direction"] = shell.atmosphere.cloud_wind_direction
            pending["time_of_day"] = (
                shell.atmosphere.time_of_day_hours
                if shell.atmosphere.time_of_day_hours is not None
                else 12.0
            )
            pending["day_cycle_speed"] = shell.atmosphere.settings.day_cycle_speed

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
            shell.atmosphere.set_cloud_settings(
                pattern=str(pending["cloud_pattern"]),
                coverage_percent=float(pending["cloud_coverage"]),
                thickness_percent=float(pending["cloud_thickness"]),
                wind_speed=float(pending["cloud_speed"]),
                wind_direction=float(pending["cloud_direction"]),
            )
            shell.atmosphere.settings.day_cycle_speed = float(
                pending["day_cycle_speed"]
            )
            shell.atmosphere.set_time_of_day(float(pending["time_of_day"]))

        def _cancel_and_back() -> None:
            _read_from_gfx()
            shell.menu_module.back()

        resolutions = tuple(gfx.supported_resolutions())
        if pending["resolution"] not in resolutions:
            resolutions = tuple(sorted(set(resolutions) | {pending["resolution"]}))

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
                ChoiceItem(
                    "cloud_pattern",
                    "Cloud Pattern",
                    options=("cumulus", "stratus", "cirrus", "storm"),
                    get=lambda: pending["cloud_pattern"],
                    set=lambda value: pending.__setitem__(
                        "cloud_pattern", str(value)
                    ),
                    formatter=lambda value: str(value).title(),
                ),
                SliderItem(
                    "cloud_coverage",
                    "Cloud Coverage",
                    minimum=0.0,
                    maximum=100.0,
                    step=5.0,
                    get=lambda: pending["cloud_coverage"],
                    set=lambda value: pending.__setitem__(
                        "cloud_coverage", float(value)
                    ),
                    formatter=lambda value: f"{int(round(float(value)))}%",
                ),
                SliderItem(
                    "cloud_thickness",
                    "Cloud Thickness",
                    minimum=0.0,
                    maximum=100.0,
                    step=5.0,
                    get=lambda: pending["cloud_thickness"],
                    set=lambda value: pending.__setitem__(
                        "cloud_thickness", float(value)
                    ),
                    formatter=lambda value: f"{int(round(float(value)))}%",
                ),
                SliderItem(
                    "time_of_day",
                    "Time of Day",
                    minimum=0.0,
                    maximum=24.0,
                    step=0.5,
                    get=lambda: pending["time_of_day"],
                    set=lambda value: pending.__setitem__(
                        "time_of_day", float(value)
                    ),
                    formatter=lambda value: (
                        f"{int(float(value)) % 24:02d}:"
                        f"{int(round((float(value) % 1.0) * 60)):02d}"
                    ),
                ),
                SliderItem(
                    "day_cycle_speed",
                    "Day Cycle Speed",
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    get=lambda: pending["day_cycle_speed"],
                    set=lambda value: pending.__setitem__(
                        "day_cycle_speed", float(value)
                    ),
                    formatter=lambda value: (
                        "Off" if float(value) <= 0.0 else f"{float(value):.2f} h/s"
                    ),
                ),
                SliderItem(
                    "cloud_speed",
                    "Cloud Speed",
                    minimum=0.0,
                    maximum=10.0,
                    step=0.1,
                    get=lambda: pending["cloud_speed"],
                    set=lambda value: pending.__setitem__(
                        "cloud_speed", float(value)
                    ),
                    formatter=lambda value: f"{float(value):.1f}",
                ),
                SliderItem(
                    "cloud_direction",
                    "Cloud Direction",
                    minimum=0.0,
                    maximum=355.0,
                    step=5.0,
                    get=lambda: pending["cloud_direction"],
                    set=lambda value: pending.__setitem__(
                        "cloud_direction", float(value)
                    ),
                    formatter=lambda value: f"{int(round(float(value)))}°",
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
