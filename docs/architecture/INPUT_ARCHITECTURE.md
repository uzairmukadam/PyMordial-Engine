# Input Core Architecture (NC-4B)

NC-4B adds a minimal engine-level input system to the PyMordial Core.

## Responsibility split

Input owns per-frame input state and integrates with the NC-1 fixed-step
Runtime. It knows nothing about gameplay action mapping, rebinding, or
character controllers — those belong to Modules/Projects.

## Directory structure (NC-4B)

```
engine/
    input/
        __init__.py          # Public surface
        input.py             # Input: high-level service
        device.py            # InputDevice contract (internal surface)
        types.py             # Backend-neutral input concepts
        backend/
            __init__.py
            pygame.py        # Pygame input backend (private objects)
tests/
    input/
```

## Layer boundaries

```
Input (high-level API)
    ->
InputDevice contract (internal surface)
    ->
PygameInputDevice (pygame objects, private)
    ->
pygame / SDL
```

Only the backend may know that pygame exists. No normal Core Input file
exposes pygame event objects or key codes.

## Handle contract

Input uses backend-neutral identifiers:

- `Key` — keyboard key identifiers (A-Z, 0-9, modifiers, navigation, etc.)
- `MouseButton` — mouse button identifiers (LEFT, RIGHT, MIDDLE, X1, X2)

These are immutable, hashable enums. Application code never touches backend
key codes directly.

## InputDevice contract

The internal surface between high-level Input and the backend expresses input
concepts, not renamed pygame calls:

- **Lifecycle**: start, shutdown
- **Frame**: begin_frame (reset transient state), end_frame
- **Events**: process_event (one backend event)
- **Queries**: key_down/pressed/released, mouse_button_down/pressed/released,
  mouse_position, mouse_delta, mouse_scroll
- **Snapshot**: snapshot() -> InputState

## Per-frame semantics

Input is processed once per engine frame, between the poll phase and the
fixed updates:

```
begin_frame()          # reset transient state (pressed/released/scroll/delta)
process_event(...)     # for each pending backend event
... fixed updates ...
end_frame()            # finalize frame
```

Transient state (pressed/released/scroll/delta) resets every frame. Held/down
state persists until the corresponding release event.

## Key / button states

For each key/button, three boolean states are tracked per frame:

- `down` — held this frame (true from press until release)
- `pressed` — transitioned to down this frame (true for exactly one frame)
- `released` — transitioned to up this frame (true for exactly one frame)

## Supported devices

- Keyboard: `Key` identifiers
- Mouse: `MouseButton` identifiers, position, delta, scroll wheel

Gamepad/controller support is not implemented in NC-4B; it can be added later
when a backend exposes it reliably.

## What NC-4B Input does not implement

Gameplay action mapping, rebinding UI, input configuration screens, combo
systems, character controllers, gameplay-specific dead-zone policies,
recording/replay, macros, networking.

## Backend object isolation

No pygame event objects or key codes leak through the public API. All backend
events are translated to PyMordial concepts at the backend boundary.
