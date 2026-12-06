"""Programmatic semantic action definitions for the Camera Modules.

This is the I2 (programmatic) configuration path. It builds a single semantic
``ActionContext`` that both camera Modules consume, so the cameras never
interpret physical devices themselves. Data-driven / serialized configuration
belongs to a later phase (I3).

Semantic actions produced:

    move          AXIS_2D   WASD + gamepad left stick
    look          AXIS_2D   mouse delta (per-frame angular delta)
    look_rate     AXIS_2D   gamepad right stick (angular velocity, rad/s)
    move_up       AXIS_1D   Space (+1) / Left Ctrl (-1)
    boost         BUTTON    Left Shift
    release_mouse BUTTON    Escape
    recapture_mouse BUTTON  Left mouse button

Mouse and gamepad look are kept as two actions because they carry different
units: a mouse delta is a per-frame displacement, while a stick deflection is an
angular velocity that must be scaled by ``dt``. Merging them into one action
would make mouse look frame-rate dependent. Both actions are device-agnostic
from the camera's point of view (it reads semantic values, not devices).

Mouse-Y policy: the mouse binding inverts the raw screen-space Y so that
"mouse up" yields a positive ``look`` Y ("look up"). Passing
``invert_mouse_y=True`` flips that back for players who prefer inverted look.
Gamepad Y is configured independently via ``invert_gamepad_y``.
"""

from __future__ import annotations

from engine.input import (
    ActionContext,
    ActionMap,
    Axis1DBinding,
    Axis2DBinding,
    DevicePolicy,
    Sensitivity,
)

CAMERA_CONTEXT_NAME = "camera"


def build_camera_actions(
    *,
    mouse_sensitivity: float = 0.002,
    gamepad_sensitivity: float = 2.5,
    deadzone: float = 0.15,
    invert_mouse_y: bool = False,
    invert_gamepad_y: bool = False,
    policy: DevicePolicy | None = None,
) -> ActionContext:
    """Build the camera semantic action context.

    ``mouse_sensitivity`` and ``gamepad_sensitivity`` live on the bindings (not
    the camera) so input feel is configured in the input layer. ``invert_*_y``
    are independent per device class.
    """
    amap = ActionMap(policy)

    # -- move: WASD + left stick (normalized so diagonals are not faster) --
    amap.define_axis_2d("move", normalize=True)
    amap.bind("move", Axis2DBinding.digital("keyboard.d", "keyboard.a", "keyboard.w", "keyboard.s"))
    amap.bind("move", Axis2DBinding.left_stick(invert_y=True, deadzone=deadzone))

    # -- look: mouse delta (per-frame angular delta) --
    amap.define_axis_2d("look")
    mouse_look = Axis2DBinding.mouse_delta(invert_y=not invert_mouse_y)
    mouse_look.add_processor(Sensitivity(mouse_sensitivity))
    amap.bind("look", mouse_look)

    # -- look_rate: gamepad right stick (angular velocity, scaled by dt) --
    amap.define_axis_2d("look_rate")
    stick_look = Axis2DBinding.right_stick(invert_y=not invert_gamepad_y, deadzone=deadzone)
    stick_look.add_processor(Sensitivity(gamepad_sensitivity))
    amap.bind("look_rate", stick_look)

    # -- vertical movement: Space up / Left Ctrl down --
    amap.define_axis_1d("move_up")
    amap.bind("move_up", Axis1DBinding.digital("keyboard.space", "keyboard.left_ctrl"))

    # -- boost --
    amap.define_button("boost")
    amap.bind_button("boost", "keyboard.left_shift")

    # -- mouse capture policy (window/cursor layer, expressed semantically) --
    amap.define_button("release_mouse")
    amap.bind_button("release_mouse", "keyboard.escape")
    amap.define_button("recapture_mouse")
    amap.bind_button("recapture_mouse", "mouse.left")

    return ActionContext(CAMERA_CONTEXT_NAME, priority=0, action_map=amap)


__all__ = ["CAMERA_CONTEXT_NAME", "build_camera_actions"]
