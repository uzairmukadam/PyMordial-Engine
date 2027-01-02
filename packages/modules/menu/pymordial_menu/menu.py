"""Selection-driven list menu module built on Core screen-space UI primitives.

The module owns list navigation, submenu stacking, input blocking and generic
menu controls. Games own the menu contents and visual style/skin.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Protocol

from engine import Module, build_manifest
from engine.graphics.renderer.overlay import font_line_height, text_pixel_width
from engine.graphics.renderer.ui import UIAnchor, UIRect, UIText
from engine.input.types import Key, MouseButton


MenuHitRegion = tuple[float, float, float, float, int, str]


def _truncate_text(
    text: str, max_width: float, font_size: float, font=None
) -> str:
    if text_pixel_width(text, font_size, font=font) <= max_width + 1e-4:
        return text
    suffix = "..."
    trimmed = text
    while (
        trimmed
        and text_pixel_width(trimmed + suffix, font_size, font=font) > max_width + 1e-4
    ):
        trimmed = trimmed[:-1]
    return (trimmed.rstrip() + suffix) if trimmed else ""


def _wrap_text(
    text: str, max_width: float, font_size: float, max_lines: int = 2, font=None
) -> str:
    if max_lines <= 1:
        return _truncate_text(text, max_width, font_size, font)
    words = str(text).split()
    if not words:
        return ""
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if text_pixel_width(candidate, font_size, font=font) <= max_width:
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
        lines[-1] = _truncate_text(lines[-1] + " ...", max_width, font_size, font)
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
                index = self.options.index(current)
            except ValueError:
                index = -1
            next_index = (index + (1 if direction > 0 else -1)) % len(self.options)
            self.set(self.options[next_index])
            return True
        except Exception:
            return False


@dataclass(slots=True)
class RebindingItem:
    """Generic key-capture row for rebinding UIs.

    ``start`` begins a capture (typically on the game's input action system)
    and ``poll`` is called each frame while capturing; returning ``True`` ends
    capture. ``display`` provides the current binding text.
    """

    id: str
    label: str
    display: Callable[[], str]
    start: Callable[[], None]
    poll: Callable[[], bool]
    description: str = ""
    enabled: bool = True
    capturing: bool = False
    capture_text: str = "PRESS A KEY..."

    def display_value(self) -> str:
        if self.capturing:
            return self.capture_text
        try:
            return str(self.display())
        except Exception:
            return "?"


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
    style: object | None = None
    dismissible: bool = True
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
        skin = ListMenuSkin(style or self.style or ListMenuStyle())
        regions = skin.render(ui, self, width, height)
        self.set_hit_regions(regions)


# --------------------------------------------------------------------------- #
# Section styles
# --------------------------------------------------------------------------- #


class _StyleOverrides:
    def with_overrides(self, **overrides):
        return replace(self, **overrides)


@dataclass(slots=True)
class ListPanelStyle(_StyleOverrides):
    width: float = 420.0
    margin: float = 48.0
    padding: float = 18.0
    align_h: str = "center"
    align_v: str = "center"
    offset_x: float = 0.0
    offset_y: float = 0.0
    color: tuple[float, float, float, float] = (0.035, 0.045, 0.06, 0.86)
    border_color: tuple[float, float, float, float] = (0.62, 0.52, 0.32, 0.95)
    border_width: float = 2.0
    layer: int = 10


@dataclass(slots=True)
class ListTitleStyle(_StyleOverrides):
    height: float = 42.0
    font_size: float = 18.0
    font: object | None = None
    color: tuple[float, float, float, float] = (0.96, 0.84, 0.55, 1.0)
    align: str = "left"
    uppercase: bool = False
    offset_y: float = 0.0
    layer: int = 12


@dataclass(slots=True)
class ListRowStyle(_StyleOverrides):
    height: float = 32.0
    text_inset: float = 12.0
    font_size: float = 16.0
    font: object | None = None
    color: tuple[float, float, float, float] = (0.86, 0.89, 0.93, 1.0)
    selected_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    selected_background: tuple[float, float, float, float] = (0.36, 0.28, 0.15, 0.74)
    disabled_color: tuple[float, float, float, float] = (0.42, 0.44, 0.48, 1.0)
    locked_text: str = "(Locked)"
    accent_side: str = "left"
    accent_width: float = 4.0
    accent_color: tuple[float, float, float, float] | None = None
    layer: int = 11
    accent_layer: int = 12
    text_layer: int = 12


@dataclass(slots=True)
class ListValueStyle(_StyleOverrides):
    font_size: float | None = None
    font: object | None = None
    color: tuple[float, float, float, float] = (0.86, 0.89, 0.93, 1.0)
    selected_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    disabled_color: tuple[float, float, float, float] = (0.42, 0.44, 0.48, 1.0)
    gap: float = 16.0


@dataclass(slots=True)
class ListFooterStyle(_StyleOverrides):
    height: float = 18.0
    font_size: float = 12.0
    font: object | None = None
    color: tuple[float, float, float, float] = (0.56, 0.60, 0.66, 1.0)
    align: str = "left"
    offset_y: float = 0.0
    layer: int = 12


@dataclass(slots=True)
class ListDescriptionStyle(_StyleOverrides):
    enabled: bool = False
    height: float = 54.0
    font_size: float = 14.0
    font: object | None = None
    color: tuple[float, float, float, float] = (0.72, 0.76, 0.82, 1.0)
    align: str = "left"


@dataclass(slots=True)
class ListSecondaryStyle(_StyleOverrides):
    height: float = 38.0
    gap: float = 14.0
    button_gap: float = 10.0
    padding_x: float = 18.0
    font_size: float = 14.0
    font: object | None = None
    align: str = "right"
    width_mode: str = "auto"  # "auto" or "fixed"
    fixed_button_width: float = 140.0
    background: tuple[float, float, float, float] = (0.12, 0.14, 0.18, 0.7)
    selected_background: tuple[float, float, float, float] = (0.36, 0.28, 0.15, 0.85)
    border_color: tuple[float, float, float, float] = (0.62, 0.52, 0.32, 0.7)
    border_width: float = 1.0
    text_color: tuple[float, float, float, float] = (0.86, 0.89, 0.93, 1.0)
    selected_text_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    disabled_color: tuple[float, float, float, float] = (0.42, 0.44, 0.48, 1.0)
    layer: int = 11
    text_layer: int = 12


@dataclass(slots=True)
class ListMenuStyle(_StyleOverrides):
    """Complete configurable style for the default list menu skin."""

    reference_width: int = 1280
    reference_height: int = 720
    scale_to_reference: bool = True
    max_visible_items: int = 7
    panel: ListPanelStyle = field(default_factory=ListPanelStyle)
    title: ListTitleStyle = field(default_factory=ListTitleStyle)
    rows: ListRowStyle = field(default_factory=ListRowStyle)
    values: ListValueStyle = field(default_factory=ListValueStyle)
    description: ListDescriptionStyle = field(default_factory=ListDescriptionStyle)
    footer: ListFooterStyle = field(default_factory=ListFooterStyle)
    secondary: ListSecondaryStyle = field(default_factory=ListSecondaryStyle)


# Backwards-compatible name for existing projects.
MenuTheme = ListMenuStyle


def _aligned_text_x(
    left: float, width: float, padding: float, align: str
) -> tuple[float, UIAnchor]:
    value = str(align).lower()
    if value == "center":
        return left + width * 0.5, UIAnchor.TOP_CENTER
    if value == "right":
        return left + width - padding, UIAnchor.TOP_RIGHT
    return left + padding, UIAnchor.TOP_LEFT


def _aligned_position(total: float, size: float, margin: float, align: str) -> float:
    value = str(align).lower()
    if value == "left" or value == "top":
        return margin
    if value == "right" or value == "bottom":
        return total - size - margin
    return max(margin, min(total - size - margin, (total - size) * 0.5))


# --------------------------------------------------------------------------- #
# Default list skin
# --------------------------------------------------------------------------- #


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
        panel_style = style.panel
        title_style = style.title
        row_style = style.rows
        value_style = style.values
        footer_style = style.footer
        desc_style = style.description
        secondary_style = style.secondary

        menu._clamp()
        scale = self._theme_scale(style, width, height)
        visible_count = min(len(menu.items), max(1, int(style.max_visible_items)))
        menu._ensure_visible(visible_count)

        panel_w = panel_style.width * scale
        margin = panel_style.margin * scale
        padding = panel_style.padding * scale
        title_h = title_style.height * scale
        item_h = row_style.height * scale
        footer_h = footer_style.height * scale
        visible = max(1, visible_count) if menu.items else 0
        has_secondary = bool(menu.secondary_items)
        secondary_h = secondary_style.height * scale if has_secondary else 0.0
        secondary_gap = secondary_style.gap * scale if has_secondary else 0.0
        desc_h = desc_style.height * scale if desc_style.enabled else 0.0
        panel_h = (
            padding * 2.0
            + title_h
            + visible * item_h
            + desc_h
            + footer_h
            + (secondary_gap + secondary_h if has_secondary else 0.0)
        )
        panel_x = _aligned_position(width, panel_w, margin, panel_style.align_h)
        panel_y = _aligned_position(height, panel_h, margin, panel_style.align_v)
        panel_x += panel_style.offset_x * scale
        panel_y += panel_style.offset_y * scale

        ui.add_rect(
            UIRect(
                panel_x,
                panel_y,
                panel_w,
                panel_h,
                color=panel_style.color,
                border_color=panel_style.border_color,
                border_width=panel_style.border_width * scale,
                layer=panel_style.layer,
                anchor=UIAnchor.TOP_LEFT,
            )
        )
        content_w = max(1.0, panel_w - padding * 2.0)

        # Title
        title_size = title_style.font_size * scale
        title_font = title_style.font
        title_text = menu.title.upper() if title_style.uppercase else menu.title
        title_text = _truncate_text(title_text, content_w, title_size, title_font)
        title_x, title_anchor = _aligned_text_x(
            panel_x, panel_w, padding, title_style.align
        )
        ui.add_text(
            UIText(
                title_x,
                panel_y + padding + title_style.offset_y * scale,
                title_text,
                font_size=title_size,
                color=title_style.color,
                layer=title_style.layer,
                anchor=title_anchor,
                font=title_font,
            )
        )

        # Main rows
        rows: list[MenuHitRegion] = []
        row_y = panel_y + padding + title_h
        row_x = panel_x + padding
        row_w = panel_w - padding * 2.0
        item_size = row_style.font_size * scale
        row_font = row_style.font
        value_font = value_style.font or row_font
        value_size = (
            (value_style.font_size if value_style.font_size is not None else row_style.font_size)
            * scale
        )
        accent_color = row_style.accent_color or title_style.color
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
                        color=row_style.selected_background,
                        layer=row_style.layer,
                        anchor=UIAnchor.TOP_LEFT,
                    )
                )
                accent_side = str(row_style.accent_side).lower()
                accent_w = row_style.accent_width * scale
                if accent_side != "none" and accent_w > 0.0:
                    accent_x = row_x + (row_w - accent_w if accent_side == "right" else 0.0)
                    ui.add_rect(
                        UIRect(
                            accent_x,
                            row_y,
                            accent_w,
                            item_h,
                            color=accent_color,
                            layer=row_style.accent_layer,
                            anchor=UIAnchor.TOP_LEFT,
                        )
                    )

            label = str(getattr(item, "label", ""))
            if not enabled:
                label = f"{label}  {row_style.locked_text}"
            display = getattr(item, "display_value", None)
            value_text = ""
            if callable(display):
                try:
                    value_text = str(display() or "")
                except Exception:
                    value_text = "?"
            value_w = (
                text_pixel_width(value_text, value_size, font=value_font)
                if value_text
                else 0.0
            )
            label_width = row_w - row_style.text_inset * 2.0 * scale
            if value_text:
                label_width -= value_w + value_style.gap * scale
            label = _truncate_text(
                label, max(1.0, label_width), item_size, row_font
            )
            color = (
                row_style.disabled_color
                if not enabled
                else (row_style.selected_color if selected else row_style.color)
            )
            text_y = row_y + (item_h - item_size) * 0.5 - 1.0 * scale
            ui.add_text(
                UIText(
                    row_x + row_style.text_inset * scale,
                    text_y,
                    label,
                    font_size=item_size,
                    color=color,
                    layer=row_style.text_layer,
                    anchor=UIAnchor.TOP_LEFT,
                    font=row_font,
                )
            )
            if value_text:
                value_color = (
                    value_style.disabled_color
                    if not enabled
                    else (value_style.selected_color if selected else value_style.color)
                )
                ui.add_text(
                    UIText(
                        row_x + row_w - row_style.text_inset * scale,
                        text_y,
                        value_text,
                        font_size=value_size,
                        color=value_color,
                        layer=row_style.text_layer,
                        anchor=UIAnchor.TOP_RIGHT,
                        font=value_font,
                    )
                )
            rows.append((row_x, row_y, row_w, item_h, index, "main"))
            row_y += item_h

        # Optional selected-item description
        if desc_style.enabled:
            current = menu.current_item
            desc_text = str(getattr(current, "description", "") or "")
            if desc_text:
                desc_size = desc_style.font_size * scale
                desc_font = desc_style.font or row_font
                desc_line_h = font_line_height(desc_size, desc_font)
                max_desc_lines = max(1, int(desc_h // max(desc_line_h, 1.0)))
                wrapped = _wrap_text(
                    desc_text, content_w, desc_size, max_desc_lines, desc_font
                )
                desc_x, desc_anchor = _aligned_text_x(
                    panel_x, panel_w, padding, desc_style.align
                )
                ui.add_text(
                    UIText(
                        desc_x,
                        panel_y + padding + title_h + visible * item_h + 4.0 * scale,
                        wrapped,
                        font_size=desc_size,
                        color=desc_style.color,
                        layer=row_style.text_layer,
                        anchor=desc_anchor,
                        font=desc_font,
                    )
                )

        # Secondary horizontal list
        if has_secondary:
            secondary_font = secondary_style.font_size * scale
            secondary_font_obj = secondary_style.font
            gap = secondary_style.button_gap * scale
            buttons: list[list[object]] = []
            for index, item in enumerate(menu.secondary_items):
                label = str(getattr(item, "label", ""))
                if str(secondary_style.width_mode).lower() == "fixed":
                    button_w = secondary_style.fixed_button_width * scale
                else:
                    text_w = text_pixel_width(
                        label, secondary_font, font=secondary_font_obj
                    )
                    button_w = text_w + secondary_style.padding_x * 2.0 * scale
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
            align = str(secondary_style.align).lower()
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
                + desc_h
                + secondary_gap
            )
            for index, item, label, button_w in buttons:
                enabled = bool(getattr(item, "enabled", True))
                focused = menu.focus == "secondary" and index == menu.secondary_selected
                background = (
                    secondary_style.selected_background
                    if focused
                    else secondary_style.background
                )
                ui.add_rect(
                    UIRect(
                        button_x,
                        button_y,
                        float(button_w),
                        secondary_h,
                        color=background,
                        border_color=secondary_style.border_color,
                        border_width=secondary_style.border_width * scale,
                        layer=secondary_style.layer,
                        anchor=UIAnchor.TOP_LEFT,
                    )
                )
                button_label = _truncate_text(
                    label,
                    max(1.0, float(button_w) - secondary_style.padding_x * 2.0 * scale),
                    secondary_font,
                    secondary_font_obj,
                )
                color = (
                    secondary_style.disabled_color
                    if not enabled
                    else (
                        secondary_style.selected_text_color
                        if focused
                        else secondary_style.text_color
                    )
                )
                ui.add_text(
                    UIText(
                        button_x + float(button_w) * 0.5,
                        button_y + (secondary_h - secondary_font) * 0.5 - 1.0 * scale,
                        button_label,
                        font_size=secondary_font,
                        color=color,
                        layer=secondary_style.text_layer,
                        anchor=UIAnchor.TOP_CENTER,
                        font=secondary_font_obj,
                    )
                )
                rows.append(
                    (button_x, button_y, float(button_w), secondary_h, int(index), "secondary")
                )
                button_x += float(button_w) + gap

        # Footer
        footer_size = footer_style.font_size * scale
        footer_font = footer_style.font
        footer = _truncate_text(menu.footer_text, content_w, footer_size, footer_font)
        footer_x, footer_anchor = _aligned_text_x(
            panel_x, panel_w, padding, footer_style.align
        )
        ui.add_text(
            UIText(
                footer_x,
                panel_y
                + panel_h
                - padding
                - footer_h
                + 2.0 * scale
                + footer_style.offset_y * scale,
                footer,
                font_size=footer_size,
                color=footer_style.color,
                layer=footer_style.layer,
                anchor=footer_anchor,
                font=footer_font,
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
        self._style_skins: dict[int, tuple[object, ListMenuSkin]] = {}
        self._stack: list[Menu] = []
        self._input = None
        self._app = None
        self._toggle_menu: Menu | None = None
        self._toggle_key = Key.ESCAPE
        self._actions = None
        self._actions_context = "menu"
        self.cursor_visible = True
        self._cursor_drawer: Callable[[object, float, float, float], None] | None = None
        self._cursor_x: float | None = None
        self._cursor_y: float | None = None
        self._cursor_active = False
        self._was_captured = False

    def set_cursor_visible(self, visible: bool) -> None:
        """Show/hide the software cursor used while the mouse is captured."""
        self.cursor_visible = bool(visible)

    def set_cursor_drawer(
        self, drawer: Callable[[object, float, float, float], None] | None
    ) -> None:
        """Set a game-owned software cursor drawer ``(ui, x, y, scale)``."""
        self._cursor_drawer = drawer

    def _sync_cursor(self, app, input_service) -> None:
        captured = bool(getattr(input_service, "mouse_captured", False))
        self._cursor_active = captured
        if not captured:
            self._was_captured = False
            return
        graphics = getattr(app, "graphics", None)
        width = float(getattr(graphics, "framebuffer_width", 0) or 1)
        height = float(getattr(graphics, "framebuffer_height", 0) or 1)
        if not self._was_captured or self._cursor_x is None:
            if width > 1.0 and height > 1.0:
                self._cursor_x = width * 0.5
                self._cursor_y = height * 0.5
            else:
                try:
                    self._cursor_x, self._cursor_y = input_service.mouse_position()
                except Exception:
                    self._cursor_x, self._cursor_y = 0.0, 0.0
        try:
            dx, dy = input_service.mouse_delta()
        except Exception:
            dx, dy = 0.0, 0.0
        self._cursor_x = max(0.0, min(width, float(self._cursor_x) + float(dx)))
        self._cursor_y = max(0.0, min(height, float(self._cursor_y) + float(dy)))
        self._was_captured = True

    def set_toggle_menu(self, menu: Menu | None, key=Key.ESCAPE) -> None:
        """Set a menu that opens when its toggle key is pressed."""
        self._toggle_menu = menu
        self._toggle_key = key

    def bind_input_actions(self, action_set, context: str = "menu") -> None:
        """Use semantic input actions for menu navigation when available.

        The active menu context's ``ui_up``, ``ui_down``, ``ui_left``,
        ``ui_right``, ``ui_accept`` and ``ui_cancel`` actions replace raw key
        polling; raw keys remain the fallback when not bound.
        """
        self._actions = action_set
        self._actions_context = str(context)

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
            current = self.active
            if current is None or bool(getattr(current, "dismissible", True)):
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
        target = (
            menu.secondary_items[menu.secondary_selected]
            if menu.focus == "secondary" and menu.secondary_items
            else menu.items[menu.selected] if menu.items else None
        )
        if isinstance(target, RebindingItem):
            target.capturing = True
            try:
                target.start()
            except Exception:
                target.capturing = False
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
        if self._cursor_active and self._cursor_x is not None and self._cursor_y is not None:
            mx, my = self._cursor_x, self._cursor_y
        else:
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
        if inp is not None:
            self._sync_cursor(app, inp)
        menu = self.active
        if menu is None:
            if (
                self._toggle_menu is not None
                and inp is not None
                and inp.key_pressed(self._toggle_key)
            ):
                self.open(self._toggle_menu)
            return
        # Active key-capture rows consume input until capture completes.
        for item in list(menu.items) + list(menu.secondary_items):
            if isinstance(item, RebindingItem) and item.capturing:
                try:
                    done = bool(item.poll())
                except Exception:
                    done = True
                if done:
                    item.capturing = False
                return
        if inp is not None:
            try:
                actions = self._actions
                use_actions = (
                    actions is not None
                    and hasattr(actions, "has_context")
                    and actions.has_context(self._actions_context)
                )
                if use_actions:
                    up = actions.pressed("ui_up")
                    down = actions.pressed("ui_down")
                    left = actions.pressed("ui_left")
                    right = actions.pressed("ui_right")
                    accept = actions.pressed("ui_accept")
                    cancel = actions.pressed("ui_cancel")
                else:
                    key_pressed = inp.key_pressed
                    up = key_pressed(Key.UP) or key_pressed(Key.W)
                    down = key_pressed(Key.DOWN) or key_pressed(Key.S)
                    left = key_pressed(Key.LEFT) or key_pressed(Key.A)
                    right = key_pressed(Key.RIGHT) or key_pressed(Key.D)
                    accept = key_pressed(Key.RETURN) or key_pressed(Key.SPACE)
                    cancel = key_pressed(Key.ESCAPE) or key_pressed(Key.BACKSPACE)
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
                if accept:
                    self._activate_current()
                if cancel:
                    self.back()
            except Exception:
                pass
        self._handle_mouse(menu)

    def render(self, ui, width: int, height: int) -> None:
        menu = self.active
        if menu is None or ui is None:
            return
        if menu.skin is not None:
            skin = menu.skin
        elif menu.style is not None:
            key = id(menu.style)
            cached = self._style_skins.get(key)
            if cached is None or cached[0] is not menu.style:
                cached = (menu.style, ListMenuSkin(menu.style))
                self._style_skins[key] = cached
            skin = cached[1]
        else:
            skin = self.skin
        regions = skin.render(ui, menu, width, height)
        menu.set_hit_regions(regions)
        if (
            self._cursor_active
            and self.cursor_visible
            and self._cursor_x is not None
            and self._cursor_y is not None
        ):
            scale = max(0.5, min(float(width) / 1280.0, float(height) / 720.0))
            if self._cursor_drawer is not None:
                try:
                    self._cursor_drawer(ui, self._cursor_x, self._cursor_y, scale)
                except Exception:
                    pass
            else:
                size = 12.0 * scale
                ui.add_rect(
                    UIRect(
                        self._cursor_x - size * 0.5,
                        self._cursor_y - size * 0.5,
                        size,
                        size,
                        color=(1.0, 1.0, 1.0, 0.95),
                        border_color=(0.05, 0.05, 0.05, 0.95),
                        border_width=1.5,
                        layer=999,
                        anchor=UIAnchor.TOP_LEFT,
                    )
                )


__all__ = [
    "Menu",
    "MenuItem",
    "ToggleItem",
    "ChoiceItem",
    "RebindingItem",
    "SliderItem",
    "InfoItem",
    "ListMenuStyle",
    "ListPanelStyle",
    "ListTitleStyle",
    "ListRowStyle",
    "ListValueStyle",
    "ListFooterStyle",
    "ListDescriptionStyle",
    "ListSecondaryStyle",
    "ListMenuSkin",
    "MenuSkin",
    "MenuTheme",
    "MenuModule",
]
