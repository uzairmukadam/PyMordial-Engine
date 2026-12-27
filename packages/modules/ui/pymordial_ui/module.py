from __future__ import annotations

from engine import Module, build_manifest


class UIModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.ui",
        entry="pymordial_ui.module:UIModule",
        description="Renderer-neutral UI tree, layout, menu and HUD",
    )

    def __init__(self, action_set=None) -> None:
        self.roots: dict[str, object] = {}
        self.action_set = action_set
        self._focuses: dict[str, object] = {}

    def register(self, name: str, root: object) -> None:
        self.roots[name] = root

    def unregister(self, name: str) -> bool:
        return self.roots.pop(name, None) is not None

    def bind_focus(self, name: str, focus: object) -> None:
        self._focuses[name] = focus

    def on_update(self, app, dt: float) -> None:
        if self.action_set is None:
            return
        navigate_x, navigate_y = self.action_set.axis2d("navigate")
        for focus in tuple(self._focuses.values()):
            if navigate_y > 0.5:
                focus.next()
            elif navigate_y < -0.5:
                focus.previous()
            elif navigate_x > 0.5:
                focus.next()
            elif navigate_x < -0.5:
                focus.previous()
        if self.action_set.pressed("accept"):
            for focus in tuple(self._focuses.values()):
                focus.accept()
        if self.action_set.pressed("cancel"):
            for focus in tuple(self._focuses.values()):
                focus.cancel()

    def on_detach(self, app) -> None:
        self.roots.clear()
