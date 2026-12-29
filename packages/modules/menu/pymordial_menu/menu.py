"""Selection-driven list menu UI built on Core screen-space UI primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from engine import Module, build_manifest
from engine.graphics.renderer.overlay import font_line_height, text_pixel_width
from engine.graphics.renderer.ui import UIAnchor, UIRect, UIText
from engine.input.types import Key, MouseButton


def _truncate_text(text: str, max_width: float, font_size: float) -> str:
    if text_pixel_width(text, font_size) <= max_width:
        return text
    suffix = "..."
    trimmed = text
    while trimmed and text_pixel_width(trimmed + suffix, font_size) > max_width:
        trimmed = trimmed[:-1]
    return (trimmed.rstrip() + suffix) if trimmed else ""


def _wrap_text(text: str, max_width: float, font_size: float, max_lines: int = 2) -> str:
    if max_lines <= 1:
        return _truncate_text(text, max_width, font_size)
    words = str(text).split()
    if not words:
        return ""
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if text_pixel_width(candidate, font_size) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
        if len(lines) >= max_lines:
            break
    if len(lines) < max_lines and current:
        lines.append(current)
    if not lines:
        return ""
    # If there is remaining text, ellipsize the last visible line.
    if len(" ".join(lines).split()) < len(words):
        lines[-1] = _truncate_text(lines[-1] + " ...", max_width, font_size)
    return "\n".join(lines[:max_lines])


@dataclass(slots=True)
class MenuItem:
    """One selectable list entry."""

    id: str
    label: str
    description: str = ""
    enabled: bool = True
    action: Callable[[], None] | None = None
    submenu: "Menu | None" = None


@dataclass(slots=True)
class MenuTheme:
    """Reference-resolution layout and visual theme for menu lists."""

    reference_width: int = 1280
    reference_height: int = 720
    scale_to_reference: bool = True
    panel_width: float = 420.0
    margin: float = 48.0
    padding: float = 18.0
    title_height: float = 42.0
    item_height: float = 32.0
    description_height: float = 54.0
    max_visible_items: int = 7
    panel_color: tuple[float, float, float, float] = (0.035, 0.045, 0.06, 0.86)
    panel_border_color: tuple[float, float, float, float] = (0.62, 0.52, 0.32, 0.95)
    border_width: float = 2.0
    title_color: tuple[float, float, float, float] = (0.96, 0.84, 0.55, 1.0)
    item_color: tuple[float, float, float, float] = (0.86, 0.89, 0.93, 1.0)
    selected_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    selected_background: tuple[float, float, float, float] = (0.36, 0.28, 0.15, 0.74)
    disabled_color: tuple[float, float, float, float] = (0.42, 0.44, 0.48, 1.0)
    description_color: tuple[float, float, float, float] = (0.72, 0.76, 0.82, 1.0)
    footer_color: tuple[float, float, float, float] = (0.56, 0.60, 0.66, 1.0)


@dataclass(slots=True)
class Menu:
    """A list of selectable items with scrolling and submenu support."""

    title: str
    items: list[MenuItem] = field(default_factory=list)
    selected: int = 0
    scroll_offset: int = 0
    footer_text: str = "ESC BACK   ENTER SELECT"
    _row_rects: list[tuple[float, float, float, float, int]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._clamp()

    def _clamp(self) -> None:
        if not self.items:
            self.selected = 0
            self.scroll_offset = 0
            return
        self.selected = max(0, min(self.selected, len(self.items) - 1))
        self.scroll_offset = max(0, min(self.scroll_offset, max(0, len(self.items) - 1)))

    @property
    def current_item(self) -> MenuItem | None:
        if not self.items:
            return None
        return self.items[self.selected]

    def move(self, delta: int) -> None:
        if not self.items or delta == 0:
            return
        count = len(self.items)
        self.selected = (self.selected + int(delta)) % count
        self._clamp()

    def activate(self) -> tuple[str, MenuItem] | None:
        item = self.current_item
        if item is None or not item.enabled:
            return None
        if item.submenu is not None:
            return ("submenu", item)
        if item.action is not None:
            item.action()
            return ("action", item)
        return None

    def hit_test(self, x: float, y: float) -> int | None:
        for rx, ry, rw, rh, index in self._row_rects:
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return index
        return None

    def _ensure_visible(self, visible_count: int) -> None:
        if visible_count <= 0 or not self.items:
            return
        if self.selected < self.scroll_offset:
            self.scroll_offset = self.selected
        elif self.selected >= self.scroll_offset + visible_count:
            self.scroll_offset = self.selected - visible_count + 1
        self.scroll_offset = max(
            0, min(self.scroll_offset, max(0, len(self.items) - visible_count))
        )

    @staticmethod
    def _theme_scale(theme: MenuTheme, width: int, height: int) -> float:
        if not theme.scale_to_reference:
            return 1.0
        rw = max(1, int(theme.reference_width))
        rh = max(1, int(theme.reference_height))
        return min(max(1, int(width)) / rw, max(1, int(height)) / rh)

    def render(self, ui, width: int, height: int, theme: MenuTheme | None = None) -> None:
        """Submit this menu's draw primitives to a Core UIRenderer."""
        theme = theme or MenuTheme()
        self._clamp()
        scale = self._theme_scale(theme, width, height)
        visible_count = min(len(self.items), max(1, int(theme.max_visible_items)))
        self._ensure_visible(visible_count)

        panel_w = theme.panel_width * scale
        margin = theme.margin * scale
        padding = theme.padding * scale
        title_h = theme.title_height * scale
        item_h = theme.item_height * scale
        desc_h = theme.description_height * scale
        visible = max(1, visible_count) if self.items else 0
        panel_h = padding * 2.0 + title_h + visible * item_h + desc_h
        panel_x = max(margin, min(width - panel_w - margin, (width - panel_w) * 0.5))
        panel_y = max(margin, (height - panel_h) * 0.5)

        ui.add_rect(
            UIRect(
                panel_x,
                panel_y,
                panel_w,
                panel_h,
                color=theme.panel_color,
                border_color=theme.panel_border_color,
                border_width=theme.border_width * scale,
                layer=10,
                anchor=UIAnchor.TOP_LEFT,
            )
        )
        content_w = max(1.0, panel_w - padding * 2.0)
        title_size = 18.0 * scale
        item_size = 16.0 * scale
        desc_size = 14.0 * scale
        footer_size = 12.0 * scale
        title_text = _truncate_text(self.title, content_w, title_size)
        ui.add_text(
            UIText(
                panel_x + padding,
                panel_y + padding,
                title_text,
                font_size=title_size,
                color=theme.title_color,
                layer=11,
                anchor=UIAnchor.TOP_LEFT,
            )
        )

        rows: list[tuple[float, float, float, float, int]] = []
        row_y = panel_y + padding + title_h
        row_x = panel_x + padding
        row_w = panel_w - padding * 2.0
        for offset in range(visible):
            index = self.scroll_offset + offset
            if index >= len(self.items):
                break
            item = self.items[index]
            selected = index == self.selected
            if selected:
                ui.add_rect(
                    UIRect(
                        row_x,
                        row_y,
                        row_w,
                        item_h,
                        color=theme.selected_background,
                        layer=11,
                        anchor=UIAnchor.TOP_LEFT,
                    )
                )
                ui.add_rect(
                    UIRect(
                        row_x,
                        row_y,
                        4.0 * scale,
                        item_h,
                        color=theme.title_color,
                        layer=12,
                        anchor=UIAnchor.TOP_LEFT,
                    )
                )
            label = item.label
            if not item.enabled:
                label = f"{label}  (Locked)"
            color = (
                theme.disabled_color
                if not item.enabled
                else (theme.selected_color if selected else theme.item_color)
            )
            label = _truncate_text(label, max(1.0, row_w - 16.0 * scale), item_size)
            ui.add_text(
                UIText(
                    row_x + 12.0 * scale,
                    row_y + (item_h - item_size) * 0.5 - 1.0 * scale,
                    label,
                    font_size=item_size,
                    color=color,
                    layer=12,
                    anchor=UIAnchor.TOP_LEFT,
                )
            )
            rows.append((row_x, row_y, row_w, item_h, index))
            row_y += item_h
        self._row_rects = rows

        desc_y = panel_y + padding + title_h + visible * item_h
        current = self.current_item
        desc_text = current.description if current is not None else ""
        if len(desc_text) > 0:
            desc_line_h = font_line_height(desc_size)
            max_desc_lines = max(1, int(desc_h // max(desc_line_h, 1)))
            wrapped = _wrap_text(desc_text, content_w, desc_size, max_desc_lines)
            ui.add_text(
                UIText(
                    panel_x + padding,
                    desc_y + 4.0 * scale,
                    wrapped,
                    font_size=desc_size,
                    color=theme.description_color,
                    layer=12,
                    anchor=UIAnchor.TOP_LEFT,
                )
            )
        footer = _truncate_text(self.footer_text, content_w, footer_size)
        ui.add_text(
            UIText(
                panel_x + padding,
                panel_y + panel_h - padding - 14.0 * scale,
                footer,
                font_size=footer_size,
                color=theme.footer_color,
                layer=12,
                anchor=UIAnchor.TOP_LEFT,
            )
        )


class MenuModule(Module):
    """Module hosting a stack of selection-driven menu lists."""

    MODULE_MANIFEST = build_manifest(
        "pymordial.menu",
        entry="pymordial_menu.menu:MenuModule",
        description="Selection-driven list menus built on Core UI primitives",
    )

    def __init__(self, theme: MenuTheme | None = None) -> None:
        self.theme = theme or MenuTheme()
        self._stack: list[Menu] = []
        self._input = None
        self._app = None
        self._toggle_menu: Menu | None = None
        self._toggle_key = Key.ESCAPE

    def set_toggle_menu(self, menu: Menu | None, key=Key.ESCAPE) -> None:
        """Set a menu that opens when its toggle key is pressed."""
        self._toggle_menu = menu
        self._toggle_key = key

    @property
    def is_open(self) -> bool:
        return bool(self._stack)

    @property
    def blocks_game_input(self) -> bool:
        return self.is_open

    @property
    def active(self) -> Menu | None:
        return self._stack[-1] if self._stack else None

    def open(self, menu: Menu) -> None:
        self._stack = [menu]

    def push(self, menu: Menu) -> None:
        self._stack.append(menu)

    def close(self) -> None:
        self._stack.clear()

    def back(self) -> None:
        if len(self._stack) > 1:
            self._stack.pop()
        else:
            self.close()

    def on_attach(self, app) -> None:
        self._app = app
        self._input = getattr(app, "input", None)
        register = getattr(app, "register_input_blocker", None)
        if callable(register):
            register(lambda: self.blocks_game_input)

    def on_detach(self, app) -> None:
        self.close()
        self._input = None
        self._app = None

    def _activate_current(self) -> None:
        menu = self.active
        if menu is None:
            return
        result = menu.activate()
        if result is None:
            return
        kind, item = result
        if kind == "submenu" and item.submenu is not None:
            self.push(item.submenu)

    def _handle_mouse(self, menu: Menu) -> None:
        if self._input is None:
            return
        try:
            mx, my = self._input.mouse_position()
        except Exception:
            return
        hit = menu.hit_test(float(mx), float(my))
        if hit is not None:
            menu.selected = hit
            menu._clamp()
            try:
                if self._input.mouse_button_pressed(MouseButton.LEFT):
                    self._activate_current()
                    return
            except Exception:
                pass
        try:
            _scroll_x, scroll_y = self._input.mouse_scroll()
        except Exception:
            scroll_y = 0.0
        if scroll_y:
            menu.move(-1 if scroll_y > 0 else 1)

    def on_update(self, app, dt: float) -> None:
        debug = getattr(app, "debug_menu", None)
        if debug is not None and bool(getattr(debug, "blocks_game_input", False)):
            return
        inp = self._input or getattr(app, "input", None)
        menu = self.active
        if menu is None:
            if (
                self._toggle_menu is not None
                and inp is not None
                and inp.key_pressed(self._toggle_key)
            ):
                self.open(self._toggle_menu)
            return
        if inp is not None:
            try:
                if inp.key_pressed(Key.UP) or inp.key_pressed(Key.W):
                    menu.move(-1)
                if inp.key_pressed(Key.DOWN) or inp.key_pressed(Key.S):
                    menu.move(1)
                if inp.key_pressed(Key.RETURN) or inp.key_pressed(Key.SPACE):
                    self._activate_current()
                if inp.key_pressed(Key.ESCAPE) or inp.key_pressed(Key.BACKSPACE):
                    self.back()
            except Exception:
                pass
        self._handle_mouse(menu)

    def render(self, ui, width: int, height: int) -> None:
        menu = self.active
        if menu is None or ui is None:
            return
        menu.render(ui, width, height, self.theme)


__all__ = ["MenuItem", "MenuTheme", "Menu", "MenuModule"]
