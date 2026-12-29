"""Proximity interaction prompts and dispatch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from masala_odyssey.triggers import AreaTrigger


@dataclass(slots=True)
class Interaction:
    """One interactable area with a prompt and an activation callback."""

    interaction_id: str
    trigger: AreaTrigger
    prompt: str
    on_interact: Callable[[], None]
    enabled: bool = True


class InteractionManager:
    """Finds the nearest active interaction and activates it on request."""

    def __init__(self) -> None:
        self._interactions: list[Interaction] = []

    def add(self, interaction: Interaction) -> Interaction:
        self._interactions.append(interaction)
        return interaction

    def get(self, interaction_id: str) -> Interaction | None:
        for interaction in self._interactions:
            if interaction.interaction_id == interaction_id:
                return interaction
        return None

    def nearest(self, position) -> Interaction | None:
        best: Interaction | None = None
        best_distance = 0.0
        for interaction in self._interactions:
            if not interaction.enabled:
                continue
            if not interaction.trigger.contains(position):
                continue
            distance = interaction.trigger.distance_sq(position)
            if best is None or distance < best_distance:
                best = interaction
                best_distance = distance
        return best

    def update(self, position, actions) -> Interaction | None:
        """Return the current prompt owner; activate it if interact is pressed."""
        interaction = self.nearest(position)
        if interaction is None:
            return None
        pressed = False
        try:
            pressed = bool(actions.pressed("interact"))
        except Exception:
            pressed = False
        if pressed:
            interaction.on_interact()
        return interaction


__all__ = ["Interaction", "InteractionManager"]
