"""Main menu and demo launcher for the PyMordial core demo."""

from __future__ import annotations

import argparse
import numpy as np

import engine
from engine.graphics.renderer import Renderer, RendererSettings, ShadowSettings
from pymordial_menu import ListMenuStyle, ListPanelStyle, Menu, MenuItem, MenuModule


def _run_main_menu(*, headless: bool = False, width: int = 960, height: int = 540) -> str | None:
    app = engine.Application(engine.AppConfig(name="core-demo-menu", headless=headless))
    app.start_input()
    gfx = app.start_graphics(width=width, height=height, headless=headless)
    if not headless:
        app.input.set_mouse_captured(False)
    renderer = Renderer(
        gfx,
        app.ecs,
        RendererSettings(shadow=ShadowSettings(enabled=False)),
    )
    renderer.initialize()
    menu_module = MenuModule(
        ListMenuStyle(max_visible_items=5, panel=ListPanelStyle(width=420.0))
    )
    app.add_module_instance(menu_module)

    result = {"choice": None}

    def choose(name: str) -> None:
        result["choice"] = name
        app.loop.stop()

    main_menu = Menu(
        "PYMORDIAL",
        [
            MenuItem(
                "city",
                "City",
                description="Explore the streamed medieval quarter",
                action=lambda: choose("city"),
            ),
            MenuItem(
                "town",
                "Town",
                description="Explore the compact medieval town",
                action=lambda: choose("town"),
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
    menu_module.open(main_menu)

    camera = engine.PerspectiveCamera(
        position=np.array([0.0, 2.0, 6.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        near=0.1,
        far=100.0,
    )

    def _draw(_dt: float) -> None:
        menu_module.render(
            renderer.ui_renderer,
            gfx.framebuffer_width,
            gfx.framebuffer_height,
        )
        renderer.extract_scene()
        view = renderer.create_view(camera)
        renderer.render_frame(view)

    app.loop.on_render = _draw
    app.start()
    try:
        app.run()
    finally:
        app.shutdown()
    return result["choice"]


def run(*, headless: bool = False, width: int = 960, height: int = 540) -> None:
    """Run the menu, then launch the selected demo until it returns to menu."""
    while True:
        choice = _run_main_menu(headless=headless, width=width, height=height)
        if choice in (None, "exit"):
            return
        if choice == "city":
            from core_demo.city_demo import run as city_run

            context = city_run(headless=headless, width=width, height=height)
        elif choice == "town":
            from core_demo.town_demo import run as town_run

            context = town_run(headless=headless, width=width, height=height)
        else:
            return
        state = context.get("menu_state", {}) if isinstance(context, dict) else {}
        if not state.get("back_to_menu", False):
            return


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="PyMordial core demo launcher")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    args = parser.parse_args(argv)
    run(headless=args.headless, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
