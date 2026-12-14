from pymordial_ui import (
    Container, Panel, Label, Button, Slider, Toggle,
    UIStyle, UIFocus, UILayout, LayoutDirection, Page, Menu, HUD,
)


def test_tree_layout_and_presentation():
    root = Panel("root", style=UIStyle(position=(10.0, 20.0), size=(300.0, 200.0)))
    label = root.add(Label("title", "Wave 2", style=UIStyle(size=(100.0, 20.0))))
    layout = UILayout(LayoutDirection.VERTICAL)
    layout.resolve(root, (1280.0, 720.0))
    assert root.parent is None
    assert label.parent is root
    assert root.bounds.width == 300.0
    items = root.presentation()
    assert any(item.element_id == "title" and item.text == "Wave 2" for item in items)


def test_focus_navigation_disabled_skipping_and_activation():
    root = Container("root")
    first = root.add(Button("first", "First"))
    disabled = root.add(Button("disabled", "Disabled"))
    disabled.set_enabled(False)
    third = root.add(Button("third", "Third"))
    focus = UIFocus(root)
    assert focus.current is first
    assert focus.next() is third
    assert focus.previous() is first


def test_button_slider_toggle():
    result = []
    button = Button("go", "Go", on_activate=lambda: result.append("go"))
    assert button.activate() is None
    assert result == ["go"]
    slider = Slider("volume", value=0.5)
    assert slider.set_value(2.0) == 1.0
    toggle = Toggle("sound", False)
    assert toggle.toggle()


def test_menu_page_default_focus_and_back():
    page = Page("main")
    page.default_focus = "start"
    page.add(Button("start", "Start"))
    menu = Menu()
    menu.add_page(page)
    focus = menu.default_focus()
    assert focus.current.element_id == "start"
    settings = menu.add_page(Page("settings"))
    menu.show("settings")
    assert menu.back() is page


def test_hud_bindings():
    hud = HUD()
    hud.set_binding("speed", lambda: 4.5)
    assert hud.snapshot()["speed"] == 4.5
