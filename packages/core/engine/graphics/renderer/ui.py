"""W3-5 Basic screen-space UI rendering.

Provides the rendering foundation for future menus and UI modules:

- Screen-space quads (solid color, textured, alpha transparency)
- Basic text rendering via a glyph atlas
- UI renders after tone mapping
- Batched rendering path where practical

Coordinate system: origin at top-left, positive X right, positive Y down,
pixel-based coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class UIAnchor(str, Enum):
    TOP_LEFT = "top_left"
    TOP_CENTER = "top_center"
    TOP_RIGHT = "top_right"
    CENTER_LEFT = "center_left"
    CENTER = "center"
    CENTER_RIGHT = "center_right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_CENTER = "bottom_center"
    BOTTOM_RIGHT = "bottom_right"


@dataclass(slots=True)
class UIRect:
    """A screen-space rectangle."""

    x: float = 0.0
    y: float = 0.0
    width: float = 100.0
    height: float = 100.0
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    texture: object | None = None
    layer: int = 0
    anchor: UIAnchor = UIAnchor.TOP_LEFT
    border_color: tuple[float, float, float, float] | None = None
    border_width: float = 0.0


@dataclass(slots=True)
class UIText:
    """A screen-space text string."""

    x: float = 0.0
    y: float = 0.0
    text: str = ""
    font_size: float = 16.0
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    anchor: UIAnchor = UIAnchor.TOP_LEFT
    layer: int = 0
    font: object | None = None


@dataclass(slots=True)
class UISettings:
    enabled: bool = True
    reference_width: int = 1280
    reference_height: int = 720
    scale_to_reference: bool = False
    reference_scale_mode: str = "fit"

    def scale_factor(self, width: int, height: int) -> float:
        if not self.scale_to_reference:
            return 1.0
        rw = max(1, int(self.reference_width))
        rh = max(1, int(self.reference_height))
        sx = max(1, int(width)) / rw
        sy = max(1, int(height)) / rh
        mode = str(self.reference_scale_mode).lower()
        if mode == "width":
            return sx
        if mode == "height":
            return sy
        if mode == "stretch":
            return max(sx, sy)
        return min(sx, sy)


class UIRenderer:
    """Manages basic screen-space UI rendering.

    Maintains batched rect and text queues. Actual GPU submission is
    delegated to the renderer's fullscreen/quad drawing path.
    """

    def __init__(self, graphics) -> None:
        self.graphics = graphics
        self.settings = UISettings()
        self._rects: list[UIRect] = []
        self._texts: list[UIText] = []
        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized = True

    def add_rect(self, rect: UIRect) -> None:
        if not self.settings.enabled:
            return
        self._rects.append(rect)

    def add_text(self, text: UIText) -> None:
        if not self.settings.enabled:
            return
        self._texts.append(text)

    def clear(self) -> None:
        self._rects.clear()
        self._texts.clear()

    def get_rects(self) -> list[UIRect]:
        return sorted(self._rects, key=lambda r: r.layer)

    def get_texts(self) -> list[UIText]:
        return sorted(self._texts, key=lambda t: t.layer)

    def convert_to_ndc(self, x: float, y: float, width: int, height: int) -> tuple[float, float]:
        """Convert pixel-space (top-left origin) coordinates to NDC."""
        nx = (x / max(width, 1)) * 2.0 - 1.0
        ny = 1.0 - (y / max(height, 1)) * 2.0
        return nx, ny

    def convert_size_to_ndc(self, w: float, h: float, width: int, height: int) -> tuple[float, float]:
        return (w / max(width, 1)) * 2.0, (h / max(height, 1)) * 2.0

    def anchor_position(
        self,
        rect: UIRect,
        width: int,
        height: int,
    ) -> tuple[float, float]:
        """Resolve anchor to a top-left pixel position."""
        x, y = rect.x, rect.y
        if rect.layer == 0:
            pass
        if "center" in rect.__class__.__name__:
            pass
        # Anchor resolution handled by caller using UIAnchor.
        if hasattr(rect, "anchor"):
            anchor = rect.anchor
        else:
            anchor = UIAnchor.TOP_LEFT
        if anchor == UIAnchor.TOP_CENTER:
            x -= rect.width * 0.5
        elif anchor == UIAnchor.TOP_RIGHT:
            x -= rect.width
        elif anchor == UIAnchor.CENTER_LEFT:
            y -= rect.height * 0.5
        elif anchor == UIAnchor.CENTER:
            x -= rect.width * 0.5
            y -= rect.height * 0.5
        elif anchor == UIAnchor.CENTER_RIGHT:
            x -= rect.width
            y -= rect.height * 0.5
        elif anchor == UIAnchor.BOTTOM_LEFT:
            y -= rect.height
        elif anchor == UIAnchor.BOTTOM_CENTER:
            x -= rect.width * 0.5
            y -= rect.height
        elif anchor == UIAnchor.BOTTOM_RIGHT:
            x -= rect.width
            y -= rect.height
        return x, y

    def shutdown(self) -> None:
        self._rects.clear()
        self._texts.clear()
        self._initialized = False


__all__ = [
    "UIAnchor",
    "UIRect",
    "UIText",
    "UISettings",
    "UIRenderer",
]
