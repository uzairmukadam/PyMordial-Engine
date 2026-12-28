"""Tests for the selection-driven menu UI module."""

from types import SimpleNamespace

from engine.graphics.renderer.ui import UIRenderer
from engine.input.types import Key, MouseButton
from pymordial_menu import Menu, MenuItem, MenuModule, MenuTheme


class _FakeInput:
    def __init__(self) -> None:
        self.pressed = set()
        self.mouse_pos = (-1000.0, -1000.0)
        self.mouse_scroll_value = (0.0, 0.0)

    def key_pressed(self, key) -> bool:
        return key in self.pressed

    def mouse_position(self):
        return self.mouse_pos

    def mouse_button_pressed(self, _button) -> bool:
        return False

    def mouse_scroll(self):
        return self.mouse_scroll_value


class _FakeApp:
    def __init__(self) -> None:
        self.input = _FakeInput()
        self.blockers = []

    def register_input_blocker(self, blocker) -> None:
        self.blockers.append(blocker)


def test_menu_module_navigation_actions_and_submenus():
    module = MenuModule()
    app = _FakeApp()
    module.on_attach(app)
    fired = {"start": 0}
    submenu = Menu("SUB", [MenuItem("sub_ok", "Sub Item")])
    root = Menu(
        "MAIN",
        [
            MenuItem("start", "Start", action=lambda: fired.__setitem__("start", fired["start"] + 1)),
            MenuItem("sub", "Submenu", submenu=submenu),
            MenuItem("locked", "Locked", enabled=False),
        ],
    )
    module.open(root)
    assert module.is_open is True
    assert module.blocks_game_input is True
    assert app.blockers and app.blockers[0]() is True

    # Move down to Submenu and activate it.
    app.input.pressed = {Key.DOWN}
    module.on_update(app, 1.0 / 60.0)
    assert root.selected == 1
    app.input.pressed = {Key.RETURN}
    module.on_update(app, 1.0 / 60.0)
    assert module.active is submenu

    # Escape pops back to root.
    app.input.pressed = {Key.ESCAPE}
    module.on_update(app, 1.0 / 60.0)
    assert module.active is root

    # Activate Start action.
    app.input.pressed = {Key.UP}
    module.on_update(app, 1.0 / 60.0)
    app.input.pressed = {Key.RETURN}
    module.on_update(app, 1.0 / 60.0)
    assert fired["start"] == 1

    module.close()
    assert module.is_open is False
    assert app.blockers[0]() is False


def test_menu_renders_through_core_ui_renderer():
    ui = UIRenderer(SimpleNamespace())
    menu = Menu(
        "PAUSE",
        [
            MenuItem("resume", "Resume", description="Continue the game"),
            MenuItem("options", "Options", description="Configure the game"),
            MenuItem("quit", "Quit"),
        ],
        footer_text="ESC BACK",
    )
    menu.selected = 1
    menu.render(ui, 1280, 720, MenuTheme())
    rects = ui.get_rects()
    texts = ui.get_texts()
    assert rects
    assert any(text.text == "PAUSE" for text in texts)
    assert any("> Options" in text.text for text in texts)
    assert any("Configure the game" == text.text for text in texts)
    rx, ry, _rw, _rh, _idx = menu._row_rects[0]
    assert menu.hit_test(rx + 4.0, ry + 2.0) == 0


def test_ui_renderer_supports_multiline_text_borders_and_anchors():
    ui = UIRenderer(SimpleNamespace())
    from engine.graphics.renderer.ui import UIAnchor, UIRect, UIText

    ui.add_rect(
        UIRect(
            x=100.0,
            y=50.0,
            width=200.0,
            height=80.0,
            color=(0.0, 0.0, 0.0, 0.8),
            border_color=(1.0, 0.0, 0.0, 1.0),
            border_width=2.0,
        )
    )
    ui.add_text(
        UIText(
            x=500.0,
            y=20.0,
            text="LINE ONE\nLINE TWO",
            font_size=16.0,
            anchor=UIAnchor.TOP_RIGHT,
        )
    )
    rects = ui.get_rects()
    texts = ui.get_texts()
    assert rects[0].border_width == 2.0
    assert "\n" in texts[0].text
