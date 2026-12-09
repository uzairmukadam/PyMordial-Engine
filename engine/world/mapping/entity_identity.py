"""Structured logical entity identity for mapping worlds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EntityAddress:
    """Logical identity consisting of a Sector and one Sector-local entity ID."""

    sector_id: str
    entity_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.sector_id, str) or not self.sector_id.strip():
            raise ValueError("EntityAddress sector_id must be a non-empty string.")
        if not isinstance(self.entity_id, str) or not self.entity_id.strip():
            raise ValueError("EntityAddress entity_id must be a non-empty string.")


class AmbiguousEntityAddressError(LookupError):
    """Raised when an unqualified entity lookup matches multiple active Sectors."""

    def __init__(self, entity_id: str, sector_ids: tuple[str, ...] | list[str]) -> None:
        self.entity_id = entity_id
        self.sector_ids = tuple(sector_ids)
        matches = ", ".join(self.sector_ids)
        super().__init__(
            f"Entity ID '{entity_id}' is ambiguous across active Sectors: {matches}"
        )
