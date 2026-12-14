# UI

The UI package provides a renderer-neutral hierarchy, layout, presentation,
focus/navigation and menu/HUD model.

## Public API

`UINode`, `Container`, `Panel`, `Label`, `ImageElement`, `Button`, `Slider`,
`Toggle`, `UILayout`, `UIFocus`, `Page`, `Menu`, `HUD`, `UIModule`.

## Integration

Navigation uses semantic Input Action values `navigate`, `accept` and `cancel`
through `UIModule`; the package does not read keys or devices.

## Output

`presentation()` emits ordered `PresentationItem` data with bounds, style,
visibility/interaction state, text or image resource. Wave 3 may consume this
data. No temporary renderer is included.
