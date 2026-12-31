"""Selection-driven list menu module built on Core screen-space UI primitives.

The module owns list navigation, submenu stacking, input blocking and generic
menu controls. Games own the menu contents and visual style/skin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from engine import Module, build_manifest
from engine.graphics.renderer.overlay import font_line_height, text_pixel_width
from engine.graphics.renderer.ui import UIAnchor, UIRect, UIText
from engine.input.types import Key, MouseButton


MenuHitRegion = tuple[float, float, float, float, int, str]


def _truncate_text(text: str, max_width: float, font_size: float) -> str:
    if text_pixel_width(text, font_size) <= max_width + 1e-4:
        return text
    suffix = "..."
    trimmed = text
    while trimmed and text_pixel_width(trimmed + suffix, font_size) > max_width + 1e-4:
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
    if len(" ".join(lines).split()) < len(words):
        lines[-1] = _truncate_text(lines[-1] + " ...", max_width, font_size)
    return "\n".join(lines[:max_lines])


# --------------------------------------------------------------------------- #
# Menu item model
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class MenuItem:
    """A selectable action or submenu entry."""

    id: str
    label: str
    description: str = ""
    enabled: bool = True
    action: Callable[[], None] | None = None
    submenu: "Menu | None" = None


@dataclass(slots=True)
class ToggleItem:
    """Boolean game-owned setting toggled by Enter or Left/Right."""

    id: str
    label: str
    get: Callable[[], bool]
    set: Callable[[bool], None]
    description: str = ""
    enabled: bool = True
    on_text: str = "On"
    off_text: str = "Off"

    def display_value(self) -> str:
        try:
            return self.on_text if bool(self.get()) else self.off_text
        except Exception:
            return "?"

    def adjust(self, direction: int) -> bool:
        if not self.enabled:
            return False
        try:
            value = bool(self.get())
            self.set(not value)
            return True
        except Exception:
            return False


@dataclass(slots=True)
class ChoiceItem:
    """One value from a fixed list of game-owned options."""

    id: str
    label: str
    options: tuple[object, ...] | list[object]
    get: Callable[[], object]
    set: Callable[[object], None]
    description: str = ""
    enabled: bool = True
    formatter: Callable[[object], str] | None = None

    def __post_init__(self) -> None:
        self.options = tuple(self.options)

    def _format(self, value: object) -> str:
        try:
            return str(self.formatter(value)) if self.formatter is not None else str(value)
        except Exception:
            return "?"

    def display_value(self) -> str:
        try:
            return self._format(self.get())
        except Exception:
            return "?"

    def adjust(self, direction: int) -> bool:
        if not self.enabled or not self.options or direction == 0:
            return False
        try:
            current = self.get()
            try:
                index = list(self.options).index(current)
            except ValueError:
                index = -1
            next_index = (index + (1 if direction > 0 else -1)) % len(self.options)
            self.set(self.options[next_index])
            return True
        except Exception:
            return False


@dataclass(slots=True)
class SliderItem:
    """Numeric game-owned setting adjusted by Left/Right."""

    id: str
    label: str
    minimum: float
    maximum: float
    step: float
    get: Callable[[], float]
    set: Callable[[float], None]
    description: str = ""
    enabled: bool = True
    formatter: Callable[[float], str] | None = None

    def _format(self, value: float) -> str:
        try:
            return str(self.formatter(value)) if self.formatter is not None else f"{value:.2f}"
        except Exception:
            return "?"

    def display_value(self) -> str:
        try:
            return self._format(float(self.get()))
        except Exception:
            return "?"

    def adjust(self, direction: int) -> bool:
        if not self.enabled or direction == 0 or self.step <= 0.0:
            return False
        try:
            current = float(self.get())
            value = current + (self.step if direction > 0 else -self.step)
            if self.minimum <= self.maximum:
                value = max(self.minimum, min(self.maximum, value))
            else:
                value = max(self.maximum, min(self.minimum, value))
            self.set(value)
            return True
        except Exception:
            return False


@dataclass(slots=True)
class InfoItem:
    """Read-only value entry owned by the game."""

    id: str
    label: str
    get: Callable[[], object] | None = None
    description: str = ""
    enabled: bool = True

    def display_value(self) -> str:
        if self.get is None:
            return ""
        try:
            return str(self.get())
        except Exception:
            return "?"


# --------------------------------------------------------------------------- #
# Menu model
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class Menu:
    """A list of selectable items with scrolling and submenu support."""

    title: str
    items: list[object] = field(default_factory=list)
    selected: int = 0
    scroll_offset: int = 0
    footer_text: str = "ESC BACK   ENTER SELECT"
    skin: object | None = None
    secondary_items: list[object] = field(default_factory=list)
    focus: str = "main"
    secondary_selected: int = 0
    _row_rects: list[MenuHitRegion] = field(default_factory=list, init=False, repr=False)
    _secondary_row_rects: list[MenuHitRegion] = field(
        default_factory=list, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._clamp()

    def _clamp(self) -> None:
        if not self.items:
            self.selected = 0
            self.scroll_offset = 0
        else:
            self.selected = max(0, min(self.selected, len(self.items) - 1))
            self.scroll_offset = max(0, min(self.scroll_offset, max(0, len(self.items) - 1)))
        if self.secondary_items:
            self.secondary_selected = max(
                0, min(self.secondary_selected, len(self.secondary_items) - 1)
            )
        else:
            self.secondary_selected = 0
            if self.focus == "secondary":
                self.focus = "main"

    @property
    def current_item(self):
        if not self.items:
            return None
        return self.items[self.selected]

    @property
    def current_secondary_item(self):
        if not self.secondary_items:
            return None
        return self.secondary_items[self.secondary_selected]

    def move(self, delta: int) -> None:
        if not self.items or delta == 0:
            return
        count = len(self.items)
        self.selected = (self.selected + int(delta)) % count
        self._clamp()

    def adjust(self, direction: int) -> bool:
        item = self.current_item
        if item is None or not getattr(item, "enabled", True):
            return False
        adjust = getattr(item, "adjust", None)
        if callable(adjust):
            try:
                return bool(adjust(int(direction)))
            except Exception:
                return False
        return False

    def move_secondary(self, delta: int) -> None:
        if not self.secondary_items or delta == 0:
            return
        count = len(self.secondary_items)
        self.secondary_selected = (self.secondary_selected + int(delta)) % count
        self._clamp()

    def _activate_item(self, item) -> tuple[str, object] | None:
        if item is None or not getattr(item, "enabled", True):
            return None
        submenu = getattr(item, "submenu", None)
        if submenu is not None:
            return ("submenu", item)
        action = getattr(item, "action", None)
        if callable(action):
            action()
            return ("action", item)
        adjust = getattr(item, "adjust", None)
        if callable(adjust):
            try:
                adjust(1)
            except Exception:
                pass
            return ("adjust", item)
        return None

    def activate(self) -> tuple[str, object] | None:
        return self._activate_item(self.current_item)

    def activate_secondary(self) -> tuple[str, object] | None:
        return self._activate_item(self.current_secondary_item)

    def hit_test(self, x: float, y: float) -> int | None:
        """Return the main-list index at screen coordinates, if any."""
        for rx, ry, rw, rh, index, _zone in self._row_rects:
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return index
        return None

    def hit_test_target(self, x: float, y: float) -> tuple[str, int] | None:
        for rx, ry, rw, rh, index, zone in self._row_rects:
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return ("main", index)
        for rx, ry, rw, rh, index, zone in self._secondary_row_rects:
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return ("secondary", index)
        return None

    def set_hit_regions(self, regions) -> None:
        main: list[MenuHitRegion] = []
        secondary: list[MenuHitRegion] = []
        for region in regions or ():
            if len(region) == 5:
                rx, ry, rw, rh, index = region
                zone = "main"
            elif len(region) >= 6:
                rx, ry, rw, rh, index, zone = region[:6]
            else:
                continue
            entry = (rx, ry, rw, rh, index, str(zone))
            if zone == "secondary":
                secondary.append(entry)
            else:
                main.append(entry)
        self._row_rects = main
        self._secondary_row_rects = secondary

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

    def render(self, ui, width: int, height: int, style: "ListMenuStyle | None" = None) -> None:
        """Draw via the default list skin (compatibility helper)."""
        skin = ListMenuSkin(style or ListMenuStyle())
        regions = skin.render(ui, self, width, height)
        self.set_hit_regions(regions)


# --------------------------------------------------------------------------- #
# List menu style and skin
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class ListMenuStyle:
    """Full parameterization for the default list-style menu skin."""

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
    title_font_size: float = 18.0
    item_font_size: float = 16.0
    description_font_size: float = 14.0
    footer_font_size: float = 12.0
    row_text_inset: float = 12.0
    accent_bar_width: float = 4.0
    value_gap: float = 16.0
    locked_text: str = "(Locked)"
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
    value_color: tuple[float, float, float, float] = (0.86, 0.89, 0.93, 1.0)
    accent_color: tuple[float, float, float, float] | None = None
    footer_height: float = 18.0
    secondary_height: float = 38.0
    secondary_gap: float = 14.0
    secondary_button_gap: float = 10.0
    secondary_padding_x: float = 18.0
    secondary_font_size: float = 14.0
    secondary_align: str = "right"
    secondary_background: tuple[float, float, float, float] = (0.12, 0.14, 0.18, 0.7)
    secondary_selected_background: tuple[float, float, float, float] = (0.36, 0.28, 0.15, 0.85)
    secondary_border_color: tuple[float, float, float, float] = (0.62, 0.52, 0.32, 0.7)
    secondary_border_width: float = 1.0
    secondary_text_color: tuple[float, float, float, float] = (0.86, 0.89, 0.93, 1.0)
    secondary_selected_text_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    secondary_disabled_color: tuple[float, float, float, float] = (0.42, 0.44, 0.48, 1.0)
    panel_layer: int = 10
    row_layer: int = 11
    accent_layer: int = 12
    text_layer: int = 12


# Backwards-compatible name for existing projects.
MenuTheme = ListMenuStyle


class MenuSkin(Protocol):
    """Rendering contract for a menu skin."""

    def render(
        self, ui, menu: Menu, width: int, height: int
    ) -> list[MenuHitRegion]:
        ...


class ListMenuSkin:
    """Default list-style menu renderer driven by ``ListMenuStyle``."""

    def __init__(self, style: ListMenuStyle | None = None) -> None:
        self.style = style if style is not None else ListMenuStyle()

    @staticmethod
    def _theme_scale(style: ListMenuStyle, width: int, height: int) -> float:
        if not style.scale_to_reference:
            return 1.0
        rw = max(1, int(style.reference_width))
        rh = max(1, int(style.reference_height))
        return min(max(1, int(width)) / rw, max(1, int(height)) / rh)

    def render(
        self, ui, menu: Menu, width: int, height: int
    ) -> list[MenuHitRegion]:
        style = self.style
        menu._clamp()
        scale = self._theme_scale(style, width, height)
        visible_count = min(len(menu.items), max(1, int(style.max_visible_items)))
        menu._ensure_visible(visible_count)

        panel_w = style.panel_width * scale
        margin = style.margin * scale
        padding = style.padding * scale
        title_h = style.title_height * scale
        item_h = style.item_height * scale
        footer_h = style.footer_height * scale
        visible = max(1, visible_count) if menu.items else 0
        has_secondary = bool(menu.secondary_items)
        secondary_h = style.secondary_height * scale if has_secondary else 0.0
        secondary_gap = style.secondary_gap * scale if has_secondary else 0.0
        panel_h = (
            padding * 2.0
            + title_h
            + visible * item_h
            + footer_h
            + (secondary_gap + secondary_h if has_secondary else 0.0)
        )
        panel_x = max(margin, min(width - panel_w - margin, (width - panel_w) * 0.5))
        panel_y = max(margin, (height - panel_h) * 0.5)

        ui.add_rect(
            UIRect(
                panel_x,
                panel_y,
                panel_w,
                panel_h,
                color=style.panel_color,
                border_color=style.panel_border_color,
                border_width=style.border_width * scale,
                layer=style.panel_layer,
                anchor=UIAnchor.TOP_LEFT,
            )
        )
        content_w = max(1.0, panel_w - padding * 2.0)
        title_size = style.title_font_size * scale
        item_size = style.item_font_size * scale
        footer_size = style.footer_font_size * scale
        title_text = _truncate_text(menu.title, content_w, title_size)
        ui.add_text(
            UIText(
                panel_x + padding,
                panel_y + padding,
                title_text,
                font_size=title_size,
                color=style.title_color,
                layer=style.text_layer,
                anchor=UIAnchor.TOP_LEFT,
            )
        )

        rows: list[MenuHitRegion] = []
        row_y = panel_y + padding + title_h
        row_x = panel_x + padding
        row_w = panel_w - padding * 2.0
        accent_color = style.accent_color or style.title_color
        for offset in range(visible):
            index = menu.scroll_offset + offset
            if index >= len(menu.items):
                break
            item = menu.items[index]
            selected = index == menu.selected
            enabled = bool(getattr(item, "enabled", True))
            if selected:
                ui.add_rect(
                    UIRect(
                        row_x,
                        row_y,
                        row_w,
                        item_h,
                        color=style.selected_background,
                        layer=style.row_layer,
                        anchor=UIAnchor.TOP_LEFT,
                    )
                )
                ui.add_rect(
                    UIRect(
                        row_x,
                        row_y,
                        style.accent_bar_width * scale,
                        item_h,
                        color=accent_color,
                        layer=style.accent_layer,
                        anchor=UIAnchor.TOP_LEFT,
                    )
                )

            label = str(getattr(item, "label", ""))
            if not enabled:
                label = f"{label}  {style.locked_text}"
            display = getattr(item, "display_value", None)
            value_text = ""
            if callable(display):
                try:
                    value_text = str(display() or "")
                except Exception:
                    value_text = "?"
            value_w = text_pixel_width(value_text, item_size) if value_text else 0.0
            label_width = row_w - style.row_text_inset * 2.0 * scale
            if value_text:
                label_width -= value_w + style.value_gap * scale
            label = _truncate_text(label, max(1.0, label_width), item_size)
            color = (
                style.disabled_color
                if not enabled
                else (style.selected_color if selected else style.item_color)
            )
            text_y = row_y + (item_h - item_size) * 0.5 - 1.0 * scale
            ui.add_text(
                UIText(
                    row_x + style.row_text_inset * scale,
                    text_y,
                    label,
                    font_size=item_size,
                    color=color,
                    layer=style.text_layer,
                    anchor=UIAnchor.TOP_LEFT,
                )
            )
            if value_text:
                value_color = (
                    style.disabled_color
                    if not enabled
                    else (style.selected_color if selected else style.value_color)
                )
                ui.add_text(
                    UIText(
                        row_x + row_w - style.row_text_inset * scale,
                        text_y,
                        value_text,
                        font_size=item_size,
                        color=value_color,
                        layer=style.text_layer,
                        anchor=UIAnchor.TOP_RIGHT,
                    )
                )
            rows.append((row_x, row_y, row_w, item_h, index, "main"))
            row_y += item_h

        if has_secondary:
            secondary_font = style.secondary_font_size * scale
            gap = style.secondary_button_gap * scale
            buttons: list[list[object]] = []
            for index, item in enumerate(menu.secondary_items):
                label = str(getattr(item, "label", ""))
                text_w = text_pixel_width(label, secondary_font)
                button_w = text_w + style.secondary_padding_x * 2.0 * scale
                buttons.append([index, item, label, button_w])
            total_w = sum(float(btn[3]) for btn in buttons) + gap * max(0, len(buttons) - 1)
            if total_w > content_w and total_w > 0.0:
                factor = content_w / total_w
                gap *= factor
                for btn in buttons:
                    btn[3] = float(btn[3]) * factor
                total_w = sum(float(btn[3]) for btn in buttons) + gap * max(
                    0, len(buttons) - 1
                )
            align = str(style.secondary_align).lower()
            if align == "left":
                button_x = panel_x + padding
            elif align == "center":
                button_x = panel_x + padding + (content_w - total_w) * 0.5
            else:
                button_x = panel_x + padding + content_w - total_w
            button_y = (
                panel_y
                + padding
                + title_h
                + visible * item_h
                + secondary_gap
            )
            for index, item, label, button_w in buttons:
                enabled = bool(getattr(item, "enabled", True))
                focused = menu.focus == "secondary" and index == menu.secondary_selected
                background = (
                    style.secondary_selected_background
                    if focused
                    else style.secondary_background
                )
                ui.add_rect(
                    UIRect(
                        button_x,
                        button_y,
                        float(button_w),
                        secondary_h,
                        color=background,
                        border_color=style.secondary_border_color,
                        border_width=style.secondary_border_width * scale,
                        layer=style.row_layer,
                        anchor=UIAnchor.TOP_LEFT,
                    )
                )
                button_label = _truncate_text(
                    label,
                    max(1.0, float(button_w) - style.secondary_padding_x * 2.0 * scale),
                    secondary_font,
                )
                color = (
                    style.secondary_disabled_color
                    if not enabled
                    else (
                        style.secondary_selected_text_color
                        if focused
                        else style.secondary_text_color
                    )
                )
                ui.add_text(
                    UIText(
                        button_x + float(button_w) * 0.5,
                        button_y + (secondary_h - secondary_font) * 0.5 - 1.0 * scale,
                        button_label,
                        font_size=secondary_font,
                        color=color,
                        layer=style.text_layer,
                        anchor=UIAnchor.TOP_CENTER,
                    )
                )
                rows.append(
                    (button_x, button_y, float(button_w), secondary_h, int(index), "secondary")
                )
                button_x += float(button_w) + gap

        footer = _truncate_text(menu.footer_text, content_w, footer_size)
        ui.add_text(
            UIText(
                panel_x + padding,
                panel_y + panel_h - padding - footer_h + 2.0 * scale,
                footer,
                font_size=footer_size,
                color=style.footer_color,
                layer=style.text_layer,
                anchor=UIAnchor.TOP_LEFT,
            )
        )
        return rows


# --------------------------------------------------------------------------- #
# Module
# --------------------------------------------------------------------------- #


class MenuModule(Module):
    """Module hosting a stack of selection-driven menu lists."""

    MODULE_MANIFEST = build_manifest(
        "pymordial.menu",
        entry="pymordial_menu.menu:MenuModule",
        description="Selection-driven list menus built on Core UI primitives",
    )

    def __init__(
        self,
        theme: ListMenuStyle | None = None,
        *,
        skin: MenuSkin | None = None,
    ) -> None:
        self.style = theme if theme is not None else ListMenuStyle()
        self.theme = self.style
        self.skin: MenuSkin = skin if skin is not None else ListMenuSkin(self.style)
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
        if menu.focus == "secondary":
            result = menu.activate_secondary()
        else:
            result = menu.activate()
        if result is None:
            return
        kind, item = result
        if kind == "submenu":
            submenu = getattr(item, "submenu", None)
            if submenu is not None:
                self.push(submenu)

    def _handle_mouse(self, menu: Menu) -> None:
        if self._input is None:
            return
        try:
            mx, my = self._input.mouse_position()
        except Exception:
            return
        hit = menu.hit_test_target(float(mx), float(my))
        if hit is not None:
            zone, index = hit
            if zone == "secondary":
                menu.focus = "secondary"
                menu.secondary_selected = index
            else:
                menu.focus = "main"
                menu.selected = index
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
                up = inp.key_pressed(Key.UP) or inp.key_pressed(Key.W)
                down = inp.key_pressed(Key.DOWN) or inp.key_pressed(Key.S)
                left = inp.key_pressed(Key.LEFT) or inp.key_pressed(Key.A)
                right = inp.key_pressed(Key.RIGHT) or inp.key_pressed(Key.D)
                if menu.focus == "secondary" and menu.secondary_items:
                    if left:
                        menu.move_secondary(-1)
                    elif right:
                        menu.move_secondary(1)
                    if up:
                        menu.focus = "main"
                else:
                    if up:
                        menu.move(-1)
                    if down:
                        if (
                            menu.secondary_items
                            and menu.selected >= len(menu.items) - 1
                        ):
                            menu.focus = "secondary"
                        else:
                            menu.move(1)
                    if left:
                        menu.adjust(-1)
                    elif right:
                        menu.adjust(1)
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
        skin = menu.skin or self.skin
        regions = skin.render(ui, menu, width, height)
        menu.set_hit_regions(regions)


__all__ = [
    "Menu",
    "MenuItem",
    "ToggleItem",
    "ChoiceItem",
    "SliderItem",
    "InfoItem",
    "ListMenuStyle",
    "ListMenuSkin",
    "MenuSkin",
    "MenuTheme",
    "MenuModule",
]
