"""GPA2 OpenGL framebuffer binding diagnostic.

Determines whether _use_framebuffer() cache state prevents the normal
scene pass from writing into the HDR target.

Usage:
    uv run -m playability_testbed.diagnostics.gpa2_binding_probe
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

    hdr_target = renderer._hdr_target
    hdr_entry = device._render_targets.get(hdr_target.index, hdr_target.generation)
    hdr_fbo, hdr_color, hdr_depth = hdr_entry
    hdr_width, hdr_height = hdr_color.size

    print("=== HDR Framebuffer Binding Diagnostic ===")
    print(f"HDR fbo object: {hdr_fbo}")
    print(f"HDR color texture: {hdr_color}")
    print(f"HDR dimensions: {hdr_width}x{hdr_height}")
    print(f"Screen fbo: {ctx.screen}")
    print(f"Viewport: {ctx.viewport}")

    results = []

    # --- Experiment 1: Instrument normal scene pass -------------------
    print("\n=== Experiment 1: Normal scene pass binding state ===")

    binding_states = []
    clear_executed = {"count": 0}
    draw_executed = {"count": 0}

    original_begin_pass = device.begin_pass
    original_clear = device.clear
    original_draw_indexed = device.draw_indexed
    original_end_pass = device.end_pass

    def hooked_begin_pass(target, clear=True):
        cached_before = device._current_framebuffer
        # Query actual OpenGL draw framebuffer binding
        actual_draw = ctx.framebuffer
        actual_read = ctx.framebuffer

        # Create state entry before calling original (clear hook needs it)
        entry = {
            "target": str(target),
            "clear": clear,
            "cached_before": str(cached_before),
            "cached_after": None,
            "actual_draw_before": str(actual_draw),
            "actual_draw_after": None,
            "actual_read_before": str(actual_read),
            "actual_read_after": None,
            "expected_hdr_fbo": str(hdr_fbo) if target is hdr_target else "N/A",
            "viewport": str(ctx.viewport),
        }
        binding_states.append(entry)

        result = original_begin_pass(target, clear=clear)

        cached_after = device._current_framebuffer
        actual_draw_after = ctx.framebuffer
        actual_read_after = ctx.framebuffer

        entry["cached_after"] = str(cached_after)
        entry["actual_draw_after"] = str(actual_draw_after)
        entry["actual_read_after"] = str(actual_read_after)
        return result

    def hooked_clear(color=(0.0, 0.0, 0.0, 1.0), depth=1.0):
        clear_executed["count"] += 1
        if binding_states:
            binding_states[-1]["clear_color"] = str(color)
        return original_clear(color, depth)

    def hooked_draw_indexed(mesh, program, index_count, instance_count=1, **kwargs):
        draw_executed["count"] += 1
        if binding_states:
            binding_states[-1]["draw_at_pass"] = True
            binding_states[-1]["cached_during_draw"] = str(device._current_framebuffer)
            binding_states[-1]["actual_draw_during_draw"] = str(ctx.framebuffer)
        return original_draw_indexed(mesh, program, index_count, instance_count, **kwargs)

    def hooked_end_pass():
        binding_states[-1]["end_pass_cached"] = str(device._current_framebuffer)
        binding_states[-1]["end_pass_actual_draw"] = str(ctx.framebuffer)
        return original_end_pass()

    device.begin_pass = hooked_begin_pass
    device.clear = hooked_clear
    device.draw_indexed = hooked_draw_indexed
    device.end_pass = hooked_end_pass

    try:
        testbed.app.step(frame_time=1.0 / 60.0)
        testbed._process_diagnostics()
        testbed._draw()
    finally:
        device.begin_pass = original_begin_pass
        device.clear = original_clear
        device.draw_indexed = original_draw_indexed
        device.end_pass = original_end_pass

    # Find the HDR scene pass (target is hdr_target)
    hdr_pass_states = [s for s in binding_states if "render_targetHandle(index=2" in s.get("target", "")]
    print(f"HDR scene pass entries: {len(hdr_pass_states)}")
    for i, state in enumerate(hdr_pass_states[:3]):
        print(f"\nHDR pass entry {i}:")
        for key, value in state.items():
            print(f"  {key}: {value}")
        results.append(state)

    # Check if clear executed during HDR pass
    hdr_pass_clears = [s for s in hdr_pass_states if s.get("clear") is True]
    print(f"\nHDR pass entries with clear=True: {len(hdr_pass_clears)}")
    print(f"Clear call count: {clear_executed['count']}")
    print(f"Draw call count: {draw_executed['count']}")

    # Read back HDR after the normal scene pass
    hdr_after_scene = _read_attachment(
        device, hdr_target, hdr_width, hdr_height, "HDR after normal scene pass"
    )
    print(f"\nHDR after normal scene pass: {hdr_after_scene}")
    results.append(hdr_after_scene)

    # --- Experiment 2: Explicit binding test --------------------------
    print("\n=== Experiment 2: Explicit HDR framebuffer binding ===")

    # Explicitly bind HDR fbo, clear to scene clear color, read back.
    previous_fbo = ctx.framebuffer
    ctx.framebuffer = hdr_fbo
    ctx.viewport = (0, 0, hdr_width, hdr_height)
    ctx.clear(0.04, 0.06, 0.10, 1.0)
    ctx.finish()

    explicit_clear_result = _read_attachment(
        device, hdr_target, hdr_width, hdr_height,
        "explicit bind + clear to scene color"
    )
    print(f"Explicit bind + clear: {explicit_clear_result}")
    results.append(explicit_clear_result)

    # Restore screen binding
    ctx.framebuffer = previous_fbo

    # Evaluate explicit binding
    expected_scene_clear = [10, 15, 26, 255]  # 0.04, 0.06, 0.10, 1.0 as 8-bit
    explicit_center = explicit_clear_result.get("samples", {}).get("center", [0, 0, 0, 0])
    explicit_matches = all(abs(explicit_center[i] - expected_scene_clear[i]) < 8 for i in range(4))
    print(f"\nExpected scene clear (8-bit): {expected_scene_clear}")
    print(f"Explicit bind center: {explicit_center}")
    print(f"Explicit binding restores clear: {explicit_matches}")

    testbed.app.shutdown()

    # --- Report -------------------------------------------------------
    print("\n=== GPA2 Framebuffer Binding Diagnostic Summary ===")
    print(f"HDR pass entries: {len(hdr_pass_states)}")
    print(f"HDR pass entries with clear=True: {len(hdr_pass_clears)}")
    print(f"Clear call count: {clear_executed['count']}")
    print(f"Draw call count: {draw_executed['count']}")
    print(f"Explicit binding restores clear: {explicit_matches}")
    print(f"HDR after normal scene pass: {hdr_after_scene.get('samples', {}).get('center', 'N/A')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
