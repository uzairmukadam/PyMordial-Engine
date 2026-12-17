"""GPA2 HDR framebuffer attachment, clear, and readback diagnostic.

Determines whether the HDR framebuffer is genuinely black or whether
GPA2-FIX-3 produced incorrect readback results.

Usage:
    uv run -m playability_testbed.diagnostics.gpa2_hdr_probe
"""

from __future__ import annotations

import numpy as np

import pymordial
from playability_testbed.game import PlayabilityTestbed


def _read_attachment(device, target, width, height, label):
    """Read back an attachment using the backend readback method."""
    try:
        data = device.readback(target, width=width, height=height)
        if data is None or len(data) == 0:
            return {"label": label, "error": "readback returned no data"}
        expected = width * height * 4
        if len(data) < expected:
            return {
                "label": label,
                "error": f"data too short: {len(data)} < {expected} bytes",
                "byte_count": len(data),
                "expected_byte_count": expected,
            }
        pixels = np.frombuffer(data[:expected], dtype=np.uint8).reshape(height, width, 4)
        cx, cy = width // 2, height // 2
        samples = {
            "center": [int(v) for v in pixels[cy, cx]],
            "top_left": [int(v) for v in pixels[0, 0]],
            "top_right": [int(v) for v in pixels[0, width - 1]],
            "bottom_left": [int(v) for v in pixels[height - 1, 0]],
            "bottom_right": [int(v) for v in pixels[height - 1, width - 1]],
        }
        all_vals = pixels.reshape(-1, 4).astype(int)
        return {
            "label": label,
            "samples": samples,
            "min": [int(v) for v in all_vals.min(axis=0)],
            "max": [int(v) for v in all_vals.max(axis=0)],
            "has_non_black": bool((all_vals > 0).any()),
            "byte_count": len(data),
            "expected_byte_count": expected,
        }
    except Exception as exc:  # noqa: BLE001
        return {"label": label, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    testbed = PlayabilityTestbed()
    testbed.start()

    gfx = testbed.gfx
    renderer = testbed.renderer
    device = gfx.device
    ctx = device._ctx

    # --- HDR attachment configuration (VERIFIED) ----------------------
    hdr_target = renderer._hdr_target
    hdr_entry = device._render_targets.get(hdr_target.index, hdr_target.generation)
    hdr_fbo, hdr_color, hdr_depth = hdr_entry
    hdr_width, hdr_height = hdr_color.size

    print("=== HDR Attachment Configuration ===")
    print(f"HDR framebuffer: {hdr_fbo}")
    print(f"HDR color texture: {hdr_color}")
    print(f"HDR depth texture: {hdr_depth}")
    print(f"HDR dimensions: {hdr_width}x{hdr_height}")
    print(f"HDR color components: {hdr_color.components}")
    print(f"HDR color dtype: {hdr_color.dtype}")
    print(f"Viewport: {ctx.viewport}")
    print(f"Screen: {gfx.width}x{gfx.height}")

    results = []

    # --- Known-color clear test (Checkpoint: known-color clear) -------
    print("\n=== Known-Color Clear Test ===")
    expected = [64, 128, 192, 255]  # 0.25, 0.50, 0.75, 1.00 as 8-bit normalized

    # Method 1: Direct framebuffer clear + read (bypasses context binding).
    try:
        hdr_fbo.clear(0.25, 0.50, 0.75, 1.0)
        hdr_fbo.finish()
        direct_data = hdr_fbo.read(components=4, dtype="f1")
        direct_pixels = np.frombuffer(direct_data, dtype=np.uint8).reshape(
            hdr_height, hdr_width, 4)
        cx, cy = hdr_width // 2, hdr_height // 2
        direct_center = [int(v) for v in direct_pixels[cy, cx]]
        direct_all = direct_pixels.reshape(-1, 4).astype(int)
        direct_result = {
            "label": "direct fbo.clear + fbo.read after known-color clear",
            "center": direct_center,
            "samples": {
                "center": direct_center,
                "top_left": [int(v) for v in direct_pixels[0, 0]],
                "top_right": [int(v) for v in direct_pixels[0, hdr_width - 1]],
                "bottom_left": [int(v) for v in direct_pixels[hdr_height - 1, 0]],
                "bottom_right": [int(v) for v in direct_pixels[hdr_height - 1, hdr_width - 1]],
            },
            "min": [int(v) for v in direct_all.min(axis=0)],
            "max": [int(v) for v in direct_all.max(axis=0)],
            "has_non_black": bool((direct_all > 0).any()),
            "byte_count": len(direct_data),
            "expected_byte_count": hdr_width * hdr_height * 4,
        }
        print(f"Direct fbo clear/read: {direct_result}")
    except Exception as exc:  # noqa: BLE001
        direct_result = {
            "label": "direct fbo.clear + fbo.read",
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(f"Direct fbo clear/read error: {direct_result}")

    # Method 2: Backend readback path (binds fbo via _use_framebuffer).
    backend_result = _read_attachment(device, hdr_target, hdr_width, hdr_height,
                                      "backend readback after known-color clear")
    print(f"Backend readback: {backend_result}")

    # Evaluate: use direct method as primary since it bypasses context binding.
    primary = direct_result if "error" not in direct_result else backend_result
    primary_center = primary.get("center", [0, 0, 0, 0]) if isinstance(primary, dict) else [0, 0, 0, 0]
    clear_matches = all(abs(primary_center[i] - expected[i]) < 8 for i in range(4))
    print(f"\nExpected clear color (8-bit): {expected}")
    print(f"Actual center: {primary_center}")
    print(f"Known-color clear matches expected: {clear_matches}")
    results.append(direct_result)
    results.append(backend_result)

    # --- Normal scene-pass comparison ---------------------------------
    print("\n=== Normal Scene-Pass Comparison ===")
    # Execute one normal frame but capture HDR state at key points.
    original_begin_pass = device.begin_pass
    original_end_pass = device.end_pass

    scene_pass_captured = {"after_clear": None, "after_draw": None}

    def hooked_begin_pass(target, clear=True):
        return original_begin_pass(target, clear=clear)

    def hooked_end_pass():
        # Capture HDR after the scene geometry pass ends.
        if scene_pass_captured["after_draw"] is None:
            scene_pass_captured["after_draw"] = _read_attachment(
                device, hdr_target, hdr_width, hdr_height,
                "HDR after scene geometry pass")
        return original_end_pass()

    device.begin_pass = hooked_begin_pass
    device.end_pass = hooked_end_pass

    try:
        # Capture HDR immediately after its normal clear by hooking into
        # the render_frame flow. We run one frame and read HDR after the
        # scene pass completes (end_pass hook).
        testbed.app.step(frame_time=1.0 / 60.0)
        testbed._process_diagnostics()
        testbed._draw()
    finally:
        device.begin_pass = original_begin_pass
        device.end_pass = original_end_pass

    after_draw = scene_pass_captured["after_draw"]
    print(f"HDR after scene geometry pass: {after_draw}")

    # Also capture HDR after normal clear by reading at the start of the
    # next frame's scene pass. For simplicity, read HDR now (it reflects
    # the last operation that wrote to it).
    print(f"\nDraw submissions: {renderer.diagnostics.draw_submissions}")
    print(f"Visible instances: {renderer.diagnostics.visible_instances}")

    testbed.app.shutdown()

    # --- Report -------------------------------------------------------
    print("\n=== GPA2 HDR Diagnostic Summary ===")
    print(f"Known-color clear matches expected: {clear_matches}")
    print(f"Backend readback result: {backend_result}")
    print(f"Direct readback result: {direct_result if 'direct_result' in locals() else 'N/A'}")
    print(f"HDR after scene geometry pass: {after_draw}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
