"""Tests for the selection-driven menu UI module."""

from types import SimpleNamespace

from engine.graphics.renderer.ui import UIRenderer
from engine.input.types import Key, MouseButton
from pymordial_menu import (
    ChoiceItem,
    InfoItem,
    ListDescriptionStyle,
    ListMenuStyle,
    ListPanelStyle,
    ListRowStyle,
    ListSecondaryStyle,
    ListTitleStyle,
    Menu,
    MenuItem,
    MenuModule,
    MenuTheme,
    SliderItem,
    ToggleItem,
)


class _FakeInput:
    def __init__(self) -> None:
        self.pressed = set()
        self.mouse_pos = (-1000.0, -1000.0)
        self.mouse_scroll_value = (0.0, 0.0)
        self.mouse_delta_value = (0.0, 0.0)
        self.mouse_click = False
        self.mouse_captured = False

    def key_pressed(self, key) -> bool:
        return key in self.pressed

    def mouse_position(self):
        return self.mouse_pos

    def mouse_delta(self):
        return self.mouse_delta_value

    def mouse_button_pressed(self, _button) -> bool:
        return self.mouse_click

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


def test_non_dismissible_menu_ignores_escape():
    module = MenuModule()
    app = _FakeApp()
    module.on_attach(app)
    root = Menu("MAIN", [MenuItem("start", "Start")], dismissible=False)
    module.open(root)
    app.input.pressed = {Key.ESCAPE}
    module.on_update(app, 1.0 / 60.0)
    assert module.is_open is True
    assert module.active is root


def test_software_cursor_tracks_mouse_when_captured():
    module = MenuModule()
    app = _FakeApp()
    app.graphics = SimpleNamespace(framebuffer_width=800, framebuffer_height=600)
    module.on_attach(app)
    fired = {"count": 0}
    menu = Menu(
        "CAPTURED",
        [MenuItem("go", "Go", action=lambda: fired.__setitem__("count", fired["count"] + 1))],
    )
    module.open(menu)
    app.input.mouse_captured = True
    app.input.mouse_delta_value = (0.0, 0.0)
    module.on_update(app, 1.0 / 60.0)
    assert module._cursor_active is True
    assert (module._cursor_x, module._cursor_y) == (400.0, 300.0)
    app.input.mouse_delta_value = (10.0, -5.0)
    module.on_update(app, 1.0 / 60.0)
    assert (module._cursor_x, module._cursor_y) == (410.0, 295.0)

    ui = UIRenderer(SimpleNamespace())
    module.render(ui, 800, 600)
    rx, ry, rw, rh, _idx, _zone = menu._row_rects[0]
    module._cursor_x = rx + rw * 0.5
    module._cursor_y = ry + rh * 0.5
    app.input.mouse_delta_value = (0.0, 0.0)
    app.input.mouse_click = True
    module.on_update(app, 1.0 / 60.0)
    assert fired["count"] == 1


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
    assert any(text.text == "Options" for text in texts)
    assert not any("Configure the game" in text.text for text in texts)
    rx, ry, _rw, _rh, _idx, _zone = menu._row_rects[0]
    assert menu.hit_test(rx + 4.0, ry + 2.0) == 0


def test_control_items_adjust_values_and_display_values():
    state = {"flag": False, "choice": "a", "scale": 0.5}
    menu = Menu(
        "SETTINGS",
        [
            ToggleItem(
                "flag",
                "Flag",
                get=lambda: state["flag"],
                set=lambda value: state.__setitem__("flag", bool(value)),
            ),
            ChoiceItem(
                "choice",
                "Choice",
                options=("a", "b", "c"),
                get=lambda: state["choice"],
                set=lambda value: state.__setitem__("choice", value),
            ),
            SliderItem(
                "scale",
                "Scale",
                minimum=0.5,
                maximum=1.0,
                step=0.25,
                get=lambda: state["scale"],
                set=lambda value: state.__setitem__("scale", float(value)),
            ),
            InfoItem("info", "Info", get=lambda: state["choice"]),
        ],
    )
    module = MenuModule()
    app = _FakeApp()
    module.on_attach(app)
    module.open(menu)

    app.input.pressed = {Key.RETURN}
    module.on_update(app, 1.0 / 60.0)
    assert state["flag"] is True

    app.input.pressed = {Key.DOWN}
    module.on_update(app, 1.0 / 60.0)
    app.input.pressed = {Key.RIGHT}
    module.on_update(app, 1.0 / 60.0)
    assert state["choice"] == "b"

    app.input.pressed = {Key.LEFT}
    module.on_update(app, 1.0 / 60.0)
    assert state["choice"] == "a"

    app.input.pressed = {Key.DOWN}
    module.on_update(app, 1.0 / 60.0)
    for _ in range(4):
        app.input.pressed = {Key.RIGHT}
        module.on_update(app, 1.0 / 60.0)
    assert state["scale"] == 1.0


def test_control_values_render_in_default_skin():
    state = {"flag": True}
    menu = Menu(
        "SETTINGS",
        [
            ToggleItem(
                "flag",
                "Flag",
                get=lambda: state["flag"],
                set=lambda value: state.__setitem__("flag", bool(value)),
            )
        ],
    )
    ui = UIRenderer(SimpleNamespace())
    menu.render(ui, 1280, 720, ListMenuStyle())
    texts = ui.get_texts()
    assert any(text.text == "On" for text in texts)


def test_secondary_horizontal_list_actions_and_focus():
    fired = {"apply": 0, "back": 0}
    menu = Menu(
        "SETTINGS",
        [MenuItem("option", "Option")],
        secondary_items=[
            MenuItem("apply", "Apply", action=lambda: fired.__setitem__("apply", fired["apply"] + 1)),
            MenuItem("back", "Back", action=lambda: fired.__setitem__("back", fired["back"] + 1)),
        ],
    )
    module = MenuModule()
    app = _FakeApp()
    module.on_attach(app)
    module.open(menu)

    # Down from the last main item moves focus to the secondary bar.
    app.input.pressed = {Key.DOWN}
    module.on_update(app, 1.0 / 60.0)
    assert menu.focus == "secondary"

    # Right moves the secondary selection, Enter activates it.
    app.input.pressed = {Key.RIGHT}
    module.on_update(app, 1.0 / 60.0)
    assert menu.secondary_selected == 1
    app.input.pressed = {Key.RETURN}
    module.on_update(app, 1.0 / 60.0)
    assert fired["back"] == 1

    # Up returns focus to the main list.
    app.input.pressed = {Key.UP}
    module.on_update(app, 1.0 / 60.0)
    assert menu.focus == "main"


def test_default_skin_renders_secondary_list_and_returns_regions():
    menu = Menu(
        "SETTINGS",
        [MenuItem("option", "Option")],
        secondary_items=[
            MenuItem("apply", "Apply"),
            MenuItem("back", "Back"),
        ],
    )
    ui = UIRenderer(SimpleNamespace())
    menu.render(ui, 1280, 720, ListMenuStyle())
    texts = [text.text for text in ui.get_texts()]
    assert "Apply" in texts
    assert "Back" in texts
    assert menu.hit_test_target(0.0, 0.0) is None
    assert menu._secondary_row_rects


def test_custom_skin_receives_render_and_returns_hit_regions():
    class _Skin:
        def __init__(self):
            self.calls = []

        def render(self, ui, menu, width, height):
            self.calls.append((menu.title, width, height))
            return [
                (10.0, 20.0, 100.0, 30.0, 0, "main"),
                (10.0, 50.0, 100.0, 30.0, 1, "main"),
            ]

    skin = _Skin()
    menu = Menu("CUSTOM", [MenuItem("a", "A"), MenuItem("b", "B")])
    module = MenuModule(skin=skin)
    app = _FakeApp()
    module.on_attach(app)
    module.open(menu)
    ui = UIRenderer(SimpleNamespace())
    module.render(ui, 800, 600)
    assert skin.calls == [("CUSTOM", 800, 600)]
    assert menu.hit_test(20.0, 60.0) == 1


def test_style_sections_and_overrides():
    base = ListMenuStyle()
    style = base.with_overrides(
        panel=ListPanelStyle(width=500.0, align_h="left"),
        rows=ListRowStyle(height=30.0, accent_side="right"),
    )
    assert style.panel.width == 500.0
    assert style.panel.align_h == "left"
    assert style.rows.accent_side == "right"
    # Original style is unchanged (frozen-like override semantics).
    assert base.panel.width == 420.0


def test_panel_title_alignment_and_optional_description():
    style = ListMenuStyle(
        scale_to_reference=False,
        panel=ListPanelStyle(
            width=240.0,
            align_h="left",
            align_v="top",
            offset_x=10.0,
            offset_y=20.0,
        ),
        title=ListTitleStyle(align="center", uppercase=True),
        description=ListDescriptionStyle(enabled=True),
    )
    menu = Menu(
        "settings",
        [MenuItem("a", "A", description="Helpful text")],
    )
    ui = UIRenderer(SimpleNamespace())
    menu.render(ui, 1000, 600, style)
    panel = ui.get_rects()[0]
    assert abs(panel.x - (48.0 + 10.0)) < 1e-4
    assert abs(panel.y - (48.0 + 20.0)) < 1e-4
    texts = ui.get_texts()
    assert any(text.text == "SETTINGS" for text in texts)
    assert any("Helpful text" in text.text for text in texts)


def test_per_menu_style_override_used_by_module():
    menu = Menu(
        "CUSTOM STYLE",
        [MenuItem("a", "A")],
        style=ListMenuStyle(
            scale_to_reference=False,
            panel=ListPanelStyle(width=300.0),
        ),
    )
    module = MenuModule()
    app = _FakeApp()
    module.on_attach(app)
    module.open(menu)
    ui = UIRenderer(SimpleNamespace())
    module.render(ui, 800, 600)
    panel = ui.get_rects()[0]
    assert abs(panel.width - 300.0) < 1e-4


def test_secondary_fixed_button_width_and_alignment():
    menu = Menu(
        "SETTINGS",
        [MenuItem("a", "A")],
        secondary_items=[MenuItem("apply", "Apply"), MenuItem("back", "Back")],
    )
    style = ListMenuStyle(
        scale_to_reference=False,
        secondary=ListSecondaryStyle(
            align="left",
            width_mode="fixed",
            fixed_button_width=120.0,
        ),
    )
    ui = UIRenderer(SimpleNamespace())
    menu.render(ui, 1280, 720, style)
    assert len(menu._secondary_row_rects) == 2
    assert abs(menu._secondary_row_rects[0][2] - 120.0) < 1e-4
    assert abs(menu._secondary_row_rects[1][2] - 120.0) < 1e-4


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
