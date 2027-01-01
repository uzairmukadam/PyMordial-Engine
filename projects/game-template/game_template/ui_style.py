"""Template-owned modern UI style, custom font and software cursor."""

from __future__ import annotations

from pathlib import Path

from engine.graphics.renderer.ui import UIRect
from engine.graphics.renderer.ui_font import UIFont
from pymordial_menu import (
    ListFooterStyle,
    ListMenuStyle,
    ListPanelStyle,
    ListRowStyle,
    ListSecondaryStyle,
    ListTitleStyle,
    ListValueStyle,
)

_FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
_DISPLAY_FONT: UIFont | None = None


def display_font() -> UIFont:
    """Load the template's local display font asset."""
    global _DISPLAY_FONT
    if _DISPLAY_FONT is None:
        _DISPLAY_FONT = UIFont.from_files(
            "template-display",
            _FONT_DIR / "display.png",
            _FONT_DIR / "display.json",
        )
    return _DISPLAY_FONT


def build_menu_style() -> ListMenuStyle:
    """Modern dark-blue style owned by the template project."""
    font = display_font()
    return ListMenuStyle(
        max_visible_items=5,
        panel=ListPanelStyle(
            width=340.0,
            margin=28.0,
            padding=20.0,
            align_h="left",
            align_v="bottom",
            color=(0.035, 0.05, 0.08, 0.88),
            border_color=(0.35, 0.72, 1.0, 0.45),
            border_width=1.25,
        ),
        title=ListTitleStyle(
            height=46.0,
            font_size=30.0,
            font=font,
            color=(0.9, 0.96, 1.0, 1.0),
            uppercase=True,
        ),
        rows=ListRowStyle(
            height=36.0,
            text_inset=12.0,
            font_size=16.0,
            color=(0.78, 0.85, 0.92, 1.0),
            selected_color=(1.0, 1.0, 1.0, 1.0),
            selected_background=(0.2, 0.42, 0.62, 0.28),
            disabled_color=(0.38, 0.43, 0.5, 1.0),
            accent_side="left",
            accent_width=3.0,
            accent_color=(0.35, 0.8, 1.0, 1.0),
        ),
        values=ListValueStyle(
            color=(0.75, 0.83, 0.92, 1.0),
            selected_color=(0.95, 0.99, 1.0, 1.0),
        ),
        footer=ListFooterStyle(
            height=18.0,
            font_size=11.0,
            color=(0.5, 0.6, 0.7, 1.0),
        ),
        secondary=ListSecondaryStyle(
            height=34.0,
            gap=12.0,
            padding_x=16.0,
            font_size=13.0,
            align="right",
            background=(0.08, 0.12, 0.18, 0.86),
            selected_background=(0.25, 0.55, 0.78, 0.45),
            border_color=(0.35, 0.72, 1.0, 0.4),
            text_color=(0.8, 0.88, 0.96, 1.0),
            selected_text_color=(1.0, 1.0, 1.0, 1.0),
        ),
    )


def draw_cursor(ui, x: float, y: float, scale: float) -> None:
    """Draw the template's modern crosshair software cursor."""
    accent = (0.45, 0.85, 1.0, 0.95)
    dark = (0.02, 0.03, 0.05, 0.9)
    white = (0.95, 1.0, 1.0, 1.0)
    arm = 9.0 * scale
    thick = 2.0 * scale
    outline = 1.0 * scale
    ui.add_rect(
        UIRect(
            x - arm - outline,
            y - thick * 0.5 - outline,
            arm * 2.0 + outline * 2.0,
            thick + outline * 2.0,
            color=dark,
            layer=999,
        )
    )
    ui.add_rect(
        UIRect(
            x - thick * 0.5 - outline,
            y - arm - outline,
            thick + outline * 2.0,
            arm * 2.0 + outline * 2.0,
            color=dark,
            layer=999,
        )
    )
    ui.add_rect(
        UIRect(
            x - arm,
            y - thick * 0.5,
            arm * 2.0,
            thick,
            color=accent,
            layer=1000,
        )
    )
    ui.add_rect(
        UIRect(
            x - thick * 0.5,
            y - arm,
            thick,
            arm * 2.0,
            color=accent,
            layer=1000,
        )
    )
    dot = 4.0 * scale
    ui.add_rect(
        UIRect(
            x - dot * 0.5,
            y - dot * 0.5,
            dot,
            dot,
            color=white,
            layer=1001,
        )
    )


__all__ = ["build_menu_style", "display_font", "draw_cursor"]
