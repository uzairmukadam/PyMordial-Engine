"""Map schema versioning and validation helpers.

The map module reads a versioned JSON manifest. Validation is pure Python and
runs both during loading and in tools/tests, surfacing every problem at once
instead of failing on the first bad field.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

SCHEMA_VERSION = 2


class MapValidationError(ValueError):
    """Raised when a map manifest fails schema validation."""

    def __init__(self, errors: list[str], *, source: str = "map") -> None:
        self.errors = tuple(errors)
        self.source = source
        details = "\n".join(f"  - {error}" for error in self.errors)
        super().__init__(f"Invalid map manifest ({source}):\n{details}")


@dataclass(slots=True)
class ValidationReport:
    """Result of validating a map manifest dictionary."""

    errors: list[str]
    warnings: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_invalid(self, *, source: str = "map") -> None:
        if self.errors:
            raise MapValidationError(self.errors, source=source)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_bounds(
    value: Any, path: str, errors: list[str]
) -> tuple[float, float, float, float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        errors.append(f"{path} must be 6 numbers (min_x..max_z)")
        return None
    if not all(_is_number(v) for v in value):
        errors.append(f"{path} must contain numbers only")
        return None
    minx, miny, minz, maxx, maxy, maxz = (float(v) for v in value)
    if minx > maxx or miny > maxy or minz > maxz:
        errors.append(f"{path} min values must be <= max values")
        return None
    return (minx, miny, minz, maxx, maxy, maxz)


def validate_map_dict(data: Mapping[str, Any]) -> ValidationReport:
    """Validate a raw map manifest dictionary against schema v2."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(data, Mapping):
        return ValidationReport(["manifest must be a JSON object"], warnings)

    version = data.get("schema_version", SCHEMA_VERSION)
    if int(version) != SCHEMA_VERSION:
        errors.append(
            f"schema_version {version!r} is not supported (expected {SCHEMA_VERSION})"
        )

    map_id = data.get("map_id", data.get("id"))
    if not isinstance(map_id, str) or not map_id.strip():
        errors.append("map_id must be a non-empty string")

    grid = data.get("grid")
    if grid is not None:
        if not isinstance(grid, Mapping):
            errors.append("grid must be an object")
        else:
            cell_size = grid.get("cell_size", (32.0, 32.0))
            if (
                not isinstance(cell_size, (list, tuple))
                or len(cell_size) not in (2, 3)
                or not all(_is_number(v) and float(v) > 0 for v in cell_size)
            ):
                errors.append(
                    "grid.cell_size must be two [x, z] or three [x, y, z] positive numbers"
                )
            origin = grid.get("origin", (0.0, 0.0))
            if (
                not isinstance(origin, (list, tuple))
                or len(origin) not in (2, 3)
                or not all(_is_number(v) for v in origin)
            ):
                errors.append("grid.origin must be two or three numbers")

    layers = data.get("layers")
    layer_names: set[str] = set()
    if layers is not None:
        if not isinstance(layers, Mapping):
            errors.append("layers must be an object")
        else:
            layer_names = {str(name) for name in layers.keys()}
            for layer_name, layer_cfg in layers.items():
                if not isinstance(layer_cfg, Mapping):
                    errors.append(f"layers[{layer_name}] must be an object")
                    continue
                mode = str(layer_cfg.get("mode", "streamed")).lower()
                if mode not in ("streamed", "always", "trigger_only", "disabled"):
                    errors.append(
                        f"layers[{layer_name}].mode must be streamed/always/"
                        "trigger_only/disabled"
                    )

    biome_names: set[str] = set()
    biomes = data.get("biomes")
    if biomes is not None:
        if isinstance(biomes, Mapping):
            biome_names = {str(name) for name in biomes.keys()}
            for name, cfg in biomes.items():
                if not isinstance(cfg, Mapping):
                    errors.append(f"biomes[{name}] must be an object")
        elif isinstance(biomes, (list, tuple)):
            for index, cfg in enumerate(biomes):
                if not isinstance(cfg, Mapping) or not cfg.get("name"):
                    errors.append(f"biomes[{index}] must be an object with a name")
                else:
                    biome_names.add(str(cfg["name"]))
        else:
            errors.append("biomes must be an object or list")
    default_biome = data.get("default_biome")
    if default_biome is not None and biome_names and str(default_biome) not in biome_names:
        errors.append(f"default_biome references unknown biome '{default_biome}'")

    raw_cells = data.get("cells", data.get("chunks"))
    if raw_cells is None:
        raw_cells = []
    if isinstance(raw_cells, Mapping):
        cell_items = list(raw_cells.items())
    elif isinstance(raw_cells, (list, tuple)):
        cell_items = [
            (str(cell.get("id", cell.get("chunk_id", ""))) if isinstance(cell, Mapping) else "", cell)
            for cell in raw_cells
        ]
    else:
        errors.append("cells must be a list or object")
        cell_items = []

    seen_ids: set[str] = set()
    for index, (key, raw_cell) in enumerate(cell_items):
        if not isinstance(raw_cell, Mapping):
            errors.append(f"cells[{index}] must be an object")
            continue
        cell_id = str(raw_cell.get("id", raw_cell.get("chunk_id", key)))
        path = f"cells[{cell_id or index}]"
        if not cell_id:
            errors.append(f"{path} is missing an id")
        elif cell_id in seen_ids:
            errors.append(f"{path} duplicates an existing cell id")
        seen_ids.add(cell_id)

        has_bounds = "bounds" in raw_cell
        has_coords = "coords" in raw_cell
        if not has_bounds and not has_coords:
            errors.append(f"{path} needs bounds or grid coords")
        if has_bounds:
            _check_bounds(raw_cell.get("bounds"), f"{path}.bounds", errors)
        if has_coords:
            coords = raw_cell.get("coords")
            if (
                not isinstance(coords, (list, tuple))
                or len(coords) not in (2, 3)
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in coords)
            ):
                errors.append(f"{path}.coords must be two or three integers")
            elif grid is None:
                errors.append(f"{path} uses grid coords but the map has no grid")
        layer = raw_cell.get("layer")
        if layer is not None and layer_names and str(layer) not in layer_names:
            errors.append(f"{path}.layer references unknown layer '{layer}'")
        biome = raw_cell.get("biome")
        if biome is not None and biome_names and str(biome) not in biome_names:
            errors.append(f"{path}.biome references unknown biome '{biome}'")

        nodes = raw_cell.get("nodes")
        if nodes is not None and not isinstance(nodes, (list, tuple)):
            errors.append(f"{path}.nodes must be a list")
        depends_on = raw_cell.get("depends_on")
        if depends_on is not None and not isinstance(depends_on, (list, tuple)):
            errors.append(f"{path}.depends_on must be a list")

    for index, trigger in enumerate(data.get("triggers") or ()):
        path = f"triggers[{index}]"
        if not isinstance(trigger, Mapping):
            errors.append(f"{path} must be an object")
            continue
        if not trigger.get("id") and not trigger.get("trigger_id"):
            errors.append(f"{path} is missing an id")
        trigger_biome = trigger.get("biome")
        if trigger_biome is not None and biome_names and str(trigger_biome) not in biome_names:
            errors.append(f"{path}.biome references unknown biome '{trigger_biome}'")
        shape = str(trigger.get("shape", "box")).lower()
        if shape == "sphere":
            center = trigger.get("center", trigger.get("position"))
            if (
                not isinstance(center, (list, tuple))
                or len(center) != 3
                or not all(_is_number(v) for v in center)
            ):
                errors.append(f"{path}.center must be three numbers")
            if not _is_number(trigger.get("radius", 0.0)) or float(
                trigger.get("radius", 0.0)
            ) <= 0.0:
                errors.append(f"{path}.radius must be a positive number")
        elif shape == "box":
            _check_bounds(trigger.get("bounds"), f"{path}.bounds", errors)
        else:
            errors.append(f"{path}.shape must be 'box' or 'sphere'")

    return ValidationReport(errors, warnings)


__all__ = [
    "SCHEMA_VERSION",
    "MapValidationError",
    "ValidationReport",
    "validate_map_dict",
]
