from __future__ import annotations

from typing import Callable

from .model import Container
from .navigation import UIFocus


class Page(Container):
    def __init__(self, element_id: str, **kwargs) -> None:
        super().__init__(element_id, **kwargs)
        self.default_focus: str | None = None


class Menu:
    def __init__(self) -> None:
        self.pages: dict[str, Page] = {}
        self.current: Page | None = None
        self.history: list[str] = []
        self.on_cancel: Callable[[], object] | None = None

    def add_page(self, page: Page) -> Page:
        self.pages[page.element_id] = page
        if self.current is None:
            self.current = page
        return page

    def show(self, page_id: str) -> Page:
        if page_id not in self.pages:
            raise KeyError(f"Unknown page '{page_id}'")
        if self.current is not None:
            self.history.append(self.current.element_id)
        self.current = self.pages[page_id]
        self.current.visible = True
        return self.current

    def hide(self) -> None:
        if self.current is not None:
            self.current.visible = False

    def back(self) -> Page | None:
        if self.history:
            page_id = self.history.pop()
            self.current = self.pages[page_id]
            return self.current
        if self.on_cancel is not None:
            self.on_cancel()
        return self.current

    def default_focus(self) -> UIFocus:
        if self.current is None:
            raise RuntimeError("Menu has no active page")
        focus = UIFocus(self.current)
        if self.current.default_focus:
            focus.set_focus(self.current.default_focus)
        return focus
