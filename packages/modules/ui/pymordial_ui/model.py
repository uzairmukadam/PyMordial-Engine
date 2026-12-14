from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True, slots=True)
class Rect:
    x: float
    y: float
    width: float
    height: float


@dataclass(slots=True)
class UIStyle:
    position: tuple[float, float] | None = None
    size: tuple[float, float] | None = None
    anchor: tuple[float, float] = (0.0, 0.0)
    alignment: tuple[float, float] = (0.0, 0.0)
    margin: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    padding: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    layer: int = 0
    clip: bool = False


@dataclass(slots=True)
class PresentationItem:
    element_id: str
    bounds: Rect
    style: UIStyle
    kind: str
    text: str = ""
    resource: str | None = None
    interaction_state: str = "normal"


class UINode:
    def __init__(
        self,
        element_id: str,
        *,
        style: UIStyle | None = None,
        visible: bool = True,
        enabled: bool = True,
        focusable: bool = False,
    ) -> None:
        self.element_id = element_id
        self.style = style if style is not None else UIStyle()
        self.visible = visible
        self.enabled = enabled
        self.focusable = focusable and enabled
        self.parent: UINode | None = None
        self.children: list[UINode] = []
        self.bounds = Rect(0.0, 0.0, 0.0, 0.0)
        self.interaction_state = "normal"

    def add(self, child: "UINode") -> "UINode":
        child.parent = self
        self.children.append(child)
        return child

    def remove(self, child: "UINode") -> bool:
        if child not in self.children:
            return False
        self.children.remove(child)
        child.parent = None
        return True

    def set_visible(self, visible: bool) -> None:
        self.visible = visible

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.focusable = self.focusable and enabled

    def presentation(self) -> list[PresentationItem]:
        if not self.visible:
            return []
        item = PresentationItem(
            element_id=self.element_id,
            bounds=self.bounds,
            style=self.style,
            kind=type(self).__name__,
            interaction_state=self.interaction_state if self.enabled else "disabled",
        )
        items = [item]
        for child in self.children:
            items.extend(child.presentation())
        return sorted(items, key=lambda i: i.style.layer)


class Container(UINode):
    pass


class Panel(Container):
    pass


class Label(UINode):
    def __init__(self, element_id: str, text: str = "", **kwargs) -> None:
        super().__init__(element_id, **kwargs)
        self.text = text

    def presentation(self) -> list[PresentationItem]:
        if not self.visible:
            return []
        items = PresentationItem(
            element_id=self.element_id,
            bounds=self.bounds,
            style=self.style,
            kind="label",
            text=self.text,
            interaction_state=self.interaction_state if self.enabled else "disabled",
        )
        return [items]


class ImageElement(UINode):
    def __init__(self, element_id: str, resource: str = "", **kwargs) -> None:
        super().__init__(element_id, **kwargs)
        self.resource = resource

    def presentation(self) -> list[PresentationItem]:
        if not self.visible:
            return []
        return [PresentationItem(
            element_id=self.element_id,
            bounds=self.bounds,
            style=self.style,
            kind="image",
            resource=self.resource,
            interaction_state=self.interaction_state if self.enabled else "disabled",
        )]


class Button(UINode):
    def __init__(self, element_id: str, text: str = "", on_activate: Callable[[], object] | None = None, **kwargs) -> None:
        super().__init__(element_id, focusable=True, **kwargs)
        self.text = text
        self.on_activate = on_activate

    def activate(self) -> object:
        if not self.enabled or not self.visible:
            return None
        self.interaction_state = "activated"
        return self.on_activate() if self.on_activate is not None else None


class Slider(UINode):
    def __init__(self, element_id: str, value: float = 0.0, minimum: float = 0.0, maximum: float = 1.0, **kwargs) -> None:
        super().__init__(element_id, focusable=True, **kwargs)
        self.minimum = minimum
        self.maximum = maximum
        self.value = max(minimum, min(maximum, value))

    def set_value(self, value: float) -> float:
        self.value = max(self.minimum, min(self.maximum, value))
        return self.value


class Toggle(UINode):
    def __init__(self, element_id: str, value: bool = False, on_change: Callable[[bool], object] | None = None, **kwargs) -> None:
        super().__init__(element_id, focusable=True, **kwargs)
        self.value = value
        self.on_change = on_change

    def toggle(self) -> bool:
        if not self.enabled or not self.visible:
            return self.value
        self.value = not self.value
        if self.on_change is not None:
            self.on_change(self.value)
        return self.value
