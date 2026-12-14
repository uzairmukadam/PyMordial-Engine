from __future__ import annotations

from enum import Enum

from .model import Rect, UINode


class LayoutDirection(str, Enum):
    FREE = "free"
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class UILayout:
    def __init__(self, direction: LayoutDirection = LayoutDirection.FREE) -> None:
        self.direction = direction

    def resolve(self, node: UINode, viewport: tuple[float, float]) -> Rect:
        width, height = viewport
        style = node.style
        ax, ay = style.anchor
        mx, my = style.alignment
        left, top, right, bottom = style.margin
        preferred_w, preferred_h = style.size or (0.0, 0.0)
        if style.position is not None:
            px, py = style.position
        else:
            px = ax*width - preferred_w*mx
            py = ay*height - preferred_h*my
        rect = Rect(
            px + left,
            py + top,
            max(0.0, preferred_w - left - right),
            max(0.0, preferred_h - top - bottom),
        )
        node.bounds = rect
        if self.direction is not LayoutDirection.FREE:
            cursor_x = rect.x
            cursor_y = rect.y
            for child in node.children:
                self.resolve(child, (rect.width, rect.height))
                if self.direction is LayoutDirection.HORIZONTAL:
                    cursor_x += child.bounds.width
                    child.bounds = Rect(cursor_x-child.bounds.width, cursor_y, child.bounds.width, child.bounds.height)
                else:
                    cursor_y += child.bounds.height
                    child.bounds = Rect(cursor_x, cursor_y-child.bounds.height, child.bounds.width, child.bounds.height)
        else:
            for child in node.children:
                self.resolve(child, (rect.width, rect.height))
        return rect
