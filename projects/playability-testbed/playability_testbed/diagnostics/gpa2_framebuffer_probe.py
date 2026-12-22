"""GPA2 framebuffer diagnostic probe.

Exercises the existing window + OpenGL context + default framebuffer +
WindowPresenter path in isolation (no scene renderer, no SSRT, no
volumetrics, no post-processing, no UI).

The playability-testbed project must not import provider implementations
directly (see tests/playability_testbed/test_project_smoke.py). This probe
therefore obtains the window, the OpenGL context and the drawable size
through the public engine/pymordial API rather than by importing the window
toolkit or graphics binding directly in this module.

Usage:

    uv run -m playability_testbed.diagnostics.gpa2_framebuffer_probe
"""

from __future__ import annotations

import time

import pymordial
from engine.graphics.device import WindowPresenter


def _gl_info(ctx) -> dict:
    """Query OpenGL context information."""
    info = ctx.info
    return {
        "vendor": str(info.get("GL_VENDOR", "unknown")),
        "renderer": str(info.get("GL_RENDERER", "unknown")),
        "version": str(info.get("GL_VERSION", "unknown")),
        "glsl_version": str(info.get("GL_SHADING_LANGUAGE_VERSION", "unknown")),
    }


def main() -> int:
    app = pymordial.Application(
        pymordial.AppConfig(name="GPA2 Framebuffer Probe", fixed_hz=60, debug=True)
    )

    # Phase 1: Window creation (input backend owns the window).
    app.start_input()
    input_device = app.input.device
    presenter: WindowPresenter | None = input_device.presenter
    if presenter is None:
        print("FAIL: No window presenter available (window not created).")
        app.shutdown()
        return 1

    # The input backend created the window at its default drawable size
    # (1280x720). Create the graphics context at that size, then read the
    # actual drawable size back from the device for reporting, without
    # reaching into the window toolkit directly.
    gfx = app.start_graphics(width=1280, height=720, headless=False, presenter=presenter)
    device = gfx.device
    ctx = device._ctx  # Backend context (internal, diagnostics only)
    drawable_w, drawable_h = gfx.width, gfx.height
    print(f"Window/drawable size: {drawable_w}x{drawable_h}")

    gl_info = _gl_info(ctx)
    print("OpenGL context:")
    for key, value in gl_info.items():
        print(f"  {key}: {value}")

    # Framebuffer bindings.
    draw_fbo = ctx.framebuffer
    read_fbo = ctx.framebuffer
    print(f"Draw framebuffer binding: {draw_fbo}")
    print(f"Read framebuffer binding: {read_fbo}")
    print(f"Viewport: {ctx.viewport}")
    print(f"Screen: {ctx.screen}")

    # Phase 3: Clear default framebuffer to magenta.
    ctx.viewport = (0, 0, drawable_w, drawable_h)
    ctx.clear(1.0, 0.0, 1.0, 1.0)
    ctx.finish()

    # Phase 4: Read back center pixel from default framebuffer.
    cx, cy = drawable_w // 2, drawable_h // 2
    try:
        pixel = ctx.screen.read(
            viewport=(cx, cy, 1, 1),
            components=4,
            dtype="f1",
        )
        r, g, b, a = pixel[0], pixel[1], pixel[2], pixel[3]
        print(f"Center pixel ({cx},{cy}) RGBA: ({r:.4f}, {g:.4f}, {b:.4f}, {a:.4f})")
        readback_magenta = (
            abs(r - 1.0) < 0.05
            and abs(g - 0.0) < 0.05
            and abs(b - 1.0) < 0.05
            and abs(a - 1.0) < 0.05
        )
        print(f"Readback is magenta: {readback_magenta}")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: Framebuffer readback raised: {exc!r}")
        app.shutdown()
        return 1

    # Phase 5: Present via WindowPresenter exactly once.
    print("Invoking WindowPresenter.present() ...")
    try:
        presenter.present()
        print("Presenter invoked successfully (present() reached).")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: Presenter raised: {exc!r}")
        app.shutdown()
        return 1

    # Phase 6: Hold window open for manual visual inspection (10 seconds).
    print("Window held open for 10 seconds for manual inspection...")
    deadline = time.time() + 10.0
    while time.time() < deadline:
        time.sleep(0.05)

    app.shutdown()
    print("Diagnostic complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
