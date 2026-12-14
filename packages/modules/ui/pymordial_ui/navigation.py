from __future__ import annotations

from .model import UINode


class UIFocus:
    def __init__(self, root: UINode) -> None:
        self.root = root
        self.current: UINode | None = None
        self._refresh()

    def _refresh(self) -> None:
        if self.current is not None:
            return
        candidates = self.focusables()
        self.current = candidates[0] if candidates else None

    def focusables(self) -> list[UINode]:
        def walk(node: UINode) -> list[UINode]:
            result = []
            if node.visible and node.enabled and node.focusable:
                result.append(node)
            for child in node.children:
                result.extend(walk(child))
            return result
        return walk(self.root)

    def set_focus(self, element_id: str) -> bool:
        for node in self.focusables():
            if node.element_id == element_id:
                self.current = node
                return True
        return False

    def next(self) -> UINode | None:
        nodes = self.focusables()
        if not nodes:
            self.current = None
            return None
        if self.current not in nodes:
            self.current = nodes[0]
        else:
            self.current = nodes[(nodes.index(self.current)+1)%len(nodes)]
        return self.current

    def previous(self) -> UINode | None:
        nodes = self.focusables()
        if not nodes:
            self.current = None
            return None
        if self.current not in nodes:
            self.current = nodes[-1]
        else:
            self.current = nodes[(nodes.index(self.current)-1)%len(nodes)]
        return self.current

    def directional(self, x: int, y: int) -> UINode | None:
        if y > 0:
            return self.next()
        if y < 0:
            return self.previous()
        if x > 0:
            return self.next()
        if x < 0:
            return self.previous()
        return self.current

    def accept(self) -> object:
        activate = getattr(self.current, "activate", None)
        return activate() if callable(activate) else None

    def cancel(self) -> bool:
        return False
