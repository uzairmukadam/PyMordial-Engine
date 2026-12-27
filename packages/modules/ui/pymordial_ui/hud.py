from __future__ import annotations

from typing import Callable

from .model import Container


class HUD:
    def __init__(self) -> None:
        self.root = Container("hud")
        self.bindings: dict[str, Callable[[], object]] = {}

    def set_binding(self, name: str, resolver: Callable[[], object]) -> None:
        self.bindings[name] = resolver

    def remove_binding(self, name: str) -> bool:
        return self.bindings.pop(name, None) is not None

    def snapshot(self) -> dict[str, object]:
        return {name: resolver() for name, resolver in tuple(self.bindings.items())}
