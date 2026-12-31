"""Shared in-game menu helpers for the core demo."""

from __future__ import annotations

from pymordial_menu import ListMenuStyle, ListPanelStyle, Menu, MenuItem, MenuModule


def attach_pause_menu(app, *, title: str = "PAUSED", on_back=None) -> MenuModule:
    """Attach a Rez/AC-style pause list to an Application.

    Escape opens the menu. Resume closes it; Back invokes ``on_back`` after
    closing the menu.
    """
    module = MenuModule(
        ListMenuStyle(max_visible_items=4, panel=ListPanelStyle(width=360.0))
    )

    def _back() -> None:
        module.close()
        if on_back is not None:
            on_back()

    pause_menu = Menu(
        title,
        [
            MenuItem(
                "resume",
                "Resume",
                description="Return to the game",
                action=module.close,
            ),
            MenuItem(
                "back",
                "Back",
                description="Return to the main menu",
                action=_back,
            ),
        ],
        footer_text="UP/DOWN MOVE   ENTER SELECT   ESC RESUME",
    )
    module.set_toggle_menu(pause_menu)
    app.add_module_instance(module)
    return module
