from __future__ import annotations

from engine import Module, build_manifest


class AnimationModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.animation",
        entry="pymordial_animation.module:AnimationModule",
        description="Renderer-neutral animation clips, poses and playback",
    )

    def __init__(self) -> None:
        self.players: dict[str, object] = {}

    def register_player(self, name: str, player: object) -> None:
        self.players[name] = player

    def unregister_player(self, name: str) -> bool:
        return self.players.pop(name, None) is not None

    def on_fixed_update(self, app, dt: float) -> None:
        for player in tuple(self.players.values()):
            update = getattr(player, "update", None)
            if callable(update):
                update(dt)

    def on_detach(self, app) -> None:
        self.players.clear()
