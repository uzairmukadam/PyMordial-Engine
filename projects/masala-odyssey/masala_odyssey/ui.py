"""Modern HUD, cinematic title card, completion card and shared menu theme."""

from __future__ import annotations

from engine.graphics.renderer.overlay import text_pixel_width
from engine.graphics.renderer.ui import UIAnchor, UIRect, UIText
from pymordial_menu import (
    ListFooterStyle,
    ListMenuStyle,
    ListPanelStyle,
    ListRowStyle,
    ListTitleStyle,
    ListValueStyle,
)

from masala_odyssey.chapters import Chapter
from masala_odyssey.state import WorldState
from masala_odyssey.ui_art import UIAssets


# Shared Bollywood palette.
GOLD = (0.98, 0.74, 0.24, 1.0)
MARIGOLD = (1.0, 0.82, 0.32, 1.0)
CREAM = (0.96, 0.92, 0.84, 1.0)
MAGENTA = (0.72, 0.12, 0.42, 1.0)
DEEP_NIGHT = (0.05, 0.02, 0.05, 1.0)


def masala_menu_theme(**overrides) -> ListMenuStyle:
    """Modern glassy menu theme with gold accents."""
    style = ListMenuStyle(
        max_visible_items=6,
        panel=ListPanelStyle(
            width=470.0,
            margin=48.0,
            padding=22.0,
            color=(0.035, 0.018, 0.05, 0.86),
            border_color=(0.98, 0.74, 0.24, 0.45),
            border_width=1.25,
        ),
        title=ListTitleStyle(
            height=48.0,
            color=(1.0, 0.84, 0.42, 1.0),
        ),
        rows=ListRowStyle(
            height=38.0,
            color=(0.9, 0.88, 0.84, 1.0),
            selected_color=(1.0, 0.98, 0.92, 1.0),
            selected_background=(1.0, 0.78, 0.32, 0.1),
            disabled_color=(0.5, 0.46, 0.46, 1.0),
        ),
        values=ListValueStyle(
            color=(0.9, 0.88, 0.84, 1.0),
            selected_color=(1.0, 0.98, 0.92, 1.0),
            disabled_color=(0.5, 0.46, 0.46, 1.0),
        ),
        footer=ListFooterStyle(color=(0.58, 0.53, 0.5, 1.0)),
    )
    if "panel_width" in overrides:
        style.panel.width = float(overrides.pop("panel_width"))
    for key, value in overrides.items():
        setattr(style, key, value)
    return style


class HudRenderer:
    """Draws the objective card, reel counter, prompt and cinematic cards."""

    def __init__(
        self,
        chapter: Chapter,
        *,
        assets: UIAssets,
        total_reels: int = 1,
    ) -> None:
        self.chapter = chapter
        self.assets = assets
        self.total_reels = max(1, int(total_reels))

    @staticmethod
    def _scale(width: int, height: int) -> float:
        return max(
            0.5,
            min(max(1, int(width)) / 1280.0, max(1, int(height)) / 720.0),
        )

    # ------------------------------------------------------------------ primitives
    def _panel(
        self,
        ui,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        radius: float,
        fill_color,
        border_color=None,
        border_width: float = 1.5,
        layer: float = 1.0,
        anchor=UIAnchor.TOP_LEFT,
    ) -> None:
        if border_color is not None and border_width > 0.0:
            bw = float(border_width)
            ui.add_rect(
                UIRect(
                    x,
                    y,
                    w + bw * 2.0,
                    h + bw * 2.0,
                    color=border_color,
                    texture=self.assets.rounded(
                        w + bw * 2.0, h + bw * 2.0, radius + bw
                    ),
                    layer=layer,
                    anchor=anchor,
                )
            )
            # Inner fill is inset by the border thickness. For TOP_LEFT panels
            # we offset x/y directly; anchored panels are centered/edge-aligned
            # by using an inner texture of the original size at the same anchor
            # position with a half-border adjustment.
            if anchor == UIAnchor.TOP_LEFT:
                fx, fy, fa = x + bw, y + bw, UIAnchor.TOP_LEFT
            elif anchor == UIAnchor.TOP_CENTER:
                fx, fy, fa = x, y + bw, UIAnchor.TOP_CENTER
            elif anchor == UIAnchor.TOP_RIGHT:
                fx, fy, fa = x, y + bw, UIAnchor.TOP_RIGHT
            elif anchor == UIAnchor.CENTER:
                fx, fy, fa = x, y, UIAnchor.CENTER
            else:
                fx, fy, fa = x, y, anchor
            ui.add_rect(
                UIRect(
                    fx,
                    fy,
                    w,
                    h,
                    color=fill_color,
                    texture=self.assets.rounded(w, h, radius),
                    layer=layer + 0.1,
                    anchor=fa,
                )
            )
        else:
            ui.add_rect(
                UIRect(
                    x,
                    y,
                    w,
                    h,
                    color=fill_color,
                    texture=self.assets.rounded(w, h, radius),
                    layer=layer,
                    anchor=anchor,
                )
            )

    def _solid(self, ui, x, y, w, h, color, *, layer: float = 1.0, anchor=UIAnchor.TOP_LEFT):
        ui.add_rect(
            UIRect(
                x,
                y,
                w,
                h,
                color=color,
                texture=self.assets.solid(),
                layer=layer,
                anchor=anchor,
            )
        )

    def _icon(self, ui, name, x, y, size, color, *, layer: float = 3.0, anchor=UIAnchor.TOP_LEFT):
        ui.add_rect(
            UIRect(
                x,
                y,
                size,
                size,
                color=color,
                texture=self.assets.icon(name),
                layer=layer,
                anchor=anchor,
            )
        )

    # ------------------------------------------------------------------ HUD
    def render(
        self,
        ui,
        width: int,
        height: int,
        *,
        state: WorldState,
        prompt: str = "",
        title_alpha: float = 0.0,
        show_controls_hint: bool = True,
    ) -> None:
        if ui is None:
            return
        s = self._scale(width, height)
        complete = state.is_chapter_complete(self.chapter.chapter_id)

        # --- Top-left objective card --------------------------------------
        card_x = 24.0 * s
        card_y = 24.0 * s
        card_w = 610.0 * s
        card_h = 118.0 * s
        self._panel(
            ui,
            card_x,
            card_y,
            card_w,
            card_h,
            radius=18.0 * s,
            fill_color=(0.032, 0.016, 0.045, 0.78),
            border_color=(0.98, 0.74, 0.24, 0.4),
            border_width=1.5 * s,
            layer=1.0,
        )
        self._solid(
            ui,
            card_x + 16.0 * s,
            card_y + 18.0 * s,
            3.5 * s,
            card_h - 36.0 * s,
            GOLD,
            layer=2.0,
        )
        ui.add_text(
            UIText(
                card_x + 32.0 * s,
                card_y + 14.0 * s,
                f"CHAPTER {self.chapter.number:02d}",
                font_size=11.0 * s,
                color=(0.98, 0.74, 0.24, 0.88),
                layer=4.0,
                anchor=UIAnchor.TOP_LEFT,
            )
        )
        ui.add_text(
            UIText(
                card_x + 32.0 * s,
                card_y + 31.0 * s,
                self.chapter.title,
                font_size=26.0 * s,
                color=CREAM,
                layer=4.0,
                anchor=UIAnchor.TOP_LEFT,
            )
        )
        self._icon(
            ui,
            "diamond",
            card_x + 32.0 * s,
            card_y + 78.0 * s,
            16.0 * s,
            MARIGOLD,
            layer=3.0,
        )
        objective = (
            "Reel secured - chapter complete!"
            if complete
            else self.chapter.objective
        )
        ui.add_text(
            UIText(
                card_x + 58.0 * s,
                card_y + 74.0 * s,
                objective,
                font_size=15.0 * s,
                color=(0.88, 0.85, 0.8, 1.0),
                layer=4.0,
                anchor=UIAnchor.TOP_LEFT,
            )
        )

        # --- Top-right reel counter ---------------------------------------
        counter_w = 208.0 * s
        counter_h = 82.0 * s
        counter_x = width - 24.0 * s - counter_w
        counter_y = 24.0 * s
        self._panel(
            ui,
            counter_x,
            counter_y,
            counter_w,
            counter_h,
            radius=18.0 * s,
            fill_color=(0.032, 0.016, 0.045, 0.78),
            border_color=(0.98, 0.74, 0.24, 0.4),
            border_width=1.5 * s,
            layer=1.0,
        )
        self._icon(
            ui,
            "reel",
            counter_x + 18.0 * s,
            counter_y + 18.0 * s,
            46.0 * s,
            MARIGOLD,
            layer=3.0,
        )
        ui.add_text(
            UIText(
                counter_x + 80.0 * s,
                counter_y + 14.0 * s,
                f"{state.reel_count} / {self.total_reels}",
                font_size=27.0 * s,
                color=CREAM,
                layer=4.0,
                anchor=UIAnchor.TOP_LEFT,
            )
        )
        ui.add_text(
            UIText(
                counter_x + 82.0 * s,
                counter_y + 52.0 * s,
                "FILM REELS",
                font_size=10.0 * s,
                color=(0.98, 0.74, 0.24, 0.88),
                layer=4.0,
                anchor=UIAnchor.TOP_LEFT,
            )
        )

        # --- Bottom-left control hint -------------------------------------
        if show_controls_hint:
            ui.add_text(
                UIText(
                    28.0 * s,
                    height - 16.0 * s,
                    "WASD Move    Space Jump    Shift Sprint    E Interact    Esc Pause",
                    font_size=11.0 * s,
                    color=(0.86, 0.82, 0.74, 0.55),
                    layer=4.0,
                    anchor=UIAnchor.BOTTOM_LEFT,
                )
            )

        # --- Interaction prompt pill --------------------------------------
        if prompt and not complete:
            prompt_size = 16.0 * s
            prompt_w = text_pixel_width(prompt, prompt_size)
            pill_h = 50.0 * s
            pill_w = 72.0 * s + prompt_w + 24.0 * s
            pill_x = width * 0.5 - pill_w * 0.5
            pill_y = height - 74.0 * s - pill_h
            self._panel(
                ui,
                pill_x,
                pill_y,
                pill_w,
                pill_h,
                radius=pill_h * 0.5,
                fill_color=(0.032, 0.016, 0.045, 0.86),
                border_color=(0.98, 0.74, 0.24, 0.7),
                border_width=1.5 * s,
                layer=5.0,
            )
            key_size = 32.0 * s
            key_x = pill_x + 14.0 * s
            key_y = pill_y + (pill_h - key_size) * 0.5
            self._panel(
                ui,
                key_x,
                key_y,
                key_size,
                key_size,
                radius=8.0 * s,
                fill_color=(1.0, 0.8, 0.36, 1.0),
                layer=6.0,
            )
            ui.add_text(
                UIText(
                    key_x + key_size * 0.5,
                    key_y + key_size * 0.5,
                    "E",
                    font_size=18.0 * s,
                    color=(0.12, 0.06, 0.02, 1.0),
                    layer=7.0,
                    anchor=UIAnchor.CENTER,
                )
            )
            ui.add_text(
                UIText(
                    key_x + key_size + 12.0 * s,
                    pill_y + (pill_h - prompt_size) * 0.5 - 1.0 * s,
                    prompt,
                    font_size=prompt_size,
                    color=CREAM,
                    layer=7.0,
                    anchor=UIAnchor.TOP_LEFT,
                )
            )

        # --- Cinematic chapter title card ---------------------------------
        alpha = max(0.0, min(1.0, float(title_alpha)))
        if alpha > 0.01 and not complete:
            band_h = 176.0 * s
            band_y = height * 0.42
            self._solid(
                ui,
                0.0,
                band_y,
                float(width),
                band_h,
                (0.015, 0.008, 0.025, 0.62 * alpha),
                layer=10.0,
            )
            self._solid(
                ui,
                0.0,
                band_y,
                float(width),
                1.5 * s,
                (0.98, 0.74, 0.24, 0.62 * alpha),
                layer=10.1,
            )
            self._solid(
                ui,
                0.0,
                band_y + band_h - 1.5 * s,
                float(width),
                1.5 * s,
                (0.98, 0.74, 0.24, 0.62 * alpha),
                layer=10.1,
            )
            self._icon(
                ui,
                "sparkle",
                width * 0.5,
                band_y + 20.0 * s,
                30.0 * s,
                (1.0, 0.84, 0.4, alpha),
                layer=11.0,
                anchor=UIAnchor.TOP_CENTER,
            )
            ui.add_text(
                UIText(
                    width * 0.5,
                    band_y + 58.0 * s,
                    f"CHAPTER {self.chapter.number:02d}   |   NOW ENTERING",
                    font_size=12.0 * s,
                    color=(0.98, 0.74, 0.24, alpha),
                    layer=12.0,
                    anchor=UIAnchor.TOP_CENTER,
                )
            )
            ui.add_text(
                UIText(
                    width * 0.5,
                    band_y + 78.0 * s,
                    self.chapter.title,
                    font_size=40.0 * s,
                    color=(1.0, 0.95, 0.84, alpha),
                    layer=12.0,
                    anchor=UIAnchor.TOP_CENTER,
                )
            )
            ui.add_text(
                UIText(
                    width * 0.5,
                    band_y + 132.0 * s,
                    self.chapter.tagline,
                    font_size=15.0 * s,
                    color=(0.92, 0.88, 0.82, 0.9 * alpha),
                    layer=12.0,
                    anchor=UIAnchor.TOP_CENTER,
                )
            )

        # --- Chapter complete card ----------------------------------------
        if complete:
            self._solid(
                ui,
                width * 0.5,
                height * 0.5,
                float(width),
                float(height),
                (0.008, 0.004, 0.018, 0.52),
                layer=20.0,
                anchor=UIAnchor.CENTER,
            )
            card_w = 760.0 * s
            card_h = 300.0 * s
            cx = width * 0.5
            cy = height * 0.5
            x = cx - card_w * 0.5
            y = cy - card_h * 0.5
            self._panel(
                ui,
                x,
                y,
                card_w,
                card_h,
                radius=24.0 * s,
                fill_color=(0.032, 0.016, 0.045, 0.94),
                border_color=(0.98, 0.74, 0.24, 0.7),
                border_width=2.0 * s,
                layer=21.0,
            )
            self._icon(
                ui,
                "reel",
                cx,
                y + 22.0 * s,
                72.0 * s,
                GOLD,
                layer=23.0,
                anchor=UIAnchor.TOP_CENTER,
            )
            ui.add_text(
                UIText(
                    cx,
                    y + 102.0 * s,
                    "CHAPTER COMPLETE",
                    font_size=30.0 * s,
                    color=MARIGOLD,
                    layer=24.0,
                    anchor=UIAnchor.TOP_CENTER,
                )
            )
            ui.add_text(
                UIText(
                    cx,
                    y + 142.0 * s,
                    self.chapter.title,
                    font_size=20.0 * s,
                    color=CREAM,
                    layer=24.0,
                    anchor=UIAnchor.TOP_CENTER,
                )
            )
            ui.add_text(
                UIText(
                    cx,
                    y + 180.0 * s,
                    f"Golden film reel secured  |  {state.reel_count} / {self.total_reels}",
                    font_size=15.0 * s,
                    color=(0.86, 0.82, 0.76, 1.0),
                    layer=24.0,
                    anchor=UIAnchor.TOP_CENTER,
                )
            )
            ui.add_text(
                UIText(
                    cx,
                    y + 216.0 * s,
                    "Next stop: Rang Bazaar (coming in a later phase)",
                    font_size=13.0 * s,
                    color=(0.68, 0.64, 0.6, 1.0),
                    layer=24.0,
                    anchor=UIAnchor.TOP_CENTER,
                )
            )
            ui.add_text(
                UIText(
                    cx,
                    y + 252.0 * s,
                    "Press ESC to open the pause menu",
                    font_size=12.0 * s,
                    color=(0.9, 0.8, 0.58, 0.8),
                    layer=24.0,
                    anchor=UIAnchor.TOP_CENTER,
                )
            )


__all__ = [
    "HudRenderer",
    "masala_menu_theme",
    "GOLD",
    "MARIGOLD",
    "CREAM",
    "MAGENTA",
    "DEEP_NIGHT",
]
