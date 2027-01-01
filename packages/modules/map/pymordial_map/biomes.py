"""Biome definitions for map cells and volume overrides.

Biomes are named parameter bags (for example atmosphere settings) that cells
can reference and that trigger volumes can override while an anchor is inside.
The map module stays UI/engine-agnostic: games apply the parameters to
whatever systems they own (e.g. the Atmosphere module's ``set_parameters``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(slots=True)
class BiomeDefinition:
    """Named set of parameters for an environmental region."""

    name: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.parameters = dict(self.parameters or {})

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "parameters": dict(self.parameters)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, name: str | None = None) -> "BiomeDefinition":
        biome_name = name if name is not None else data.get("name", "")
        raw = data.get("parameters", data.get("params"))
        if raw is None:
            raw = {
                key: value
                for key, value in data.items()
                if key not in ("name",)
            }
        return cls(name=str(biome_name), parameters=dict(raw or {}))


__all__ = ["BiomeDefinition"]
