"""Verify HDR clear color and geometry output after fix."""
from __future__ import annotations

import numpy as np

import pymordial
from playability_testbed.game import PlayabilityTestbed


def main() -> int:
    testbed = PlayabilityTestbed()
    testbed.start()

    gfx = testbed.gfx
    renderer = testbed.renderer
    device = gfx.device

    hdr_target = renderer._hdr_target
    hdr_entry = device._render_targets.get(hdr_target.index, hdr_target.generation)
    hdr_fbo, hdr_color, hdr_depth = hdr_entry
    hdr_width, hdr_height = hdr_color.size

    original_begin_pass = device.begin_pass
    original_end_pass = device.end_pass
    hdr_states = []

    def hooked_begin_pass(target, clear=True):
        result = original_begin_pass(target, clear=clear)
        if target is hdr_target:
            data = device.readback(hdr_target, width=hdr_width, height=hdr_height)
            pixels = np.frombuffer(data, dtype=np.uint8).reshape(hdr_height, hdr_width, 4)
            all_vals = pixels.reshape(-1, 4).astype(int)
            hdr_states.append({
                "phase": "enter",
                "clear": clear,
                "center": [int(v) for v in pixels[hdr_height // 2, hdr_width // 2]],
                "has_non_black": bool((all_vals > 0).any()),
            })
        return result

    def hooked_end_pass():
        # Capture HDR state BEFORE end_pass rebinds to screen
        if device._current_framebuffer is hdr_fbo:
            data = device.readback(hdr_target, width=hdr_width, height=hdr_height)
            pixels = np.frombuffer(data, dtype=np.uint8).reshape(hdr_height, hdr_width, 4)
            all_vals = pixels.reshape(-1, 4).astype(int)
            hdr_states.append({
                "phase": "exit",
                "center": [int(v) for v in pixels[hdr_height // 2, hdr_width // 2]],
                "has_non_black": bool((all_vals > 0).any()),
            })
        result = original_end_pass()
        return result

    device.begin_pass = hooked_begin_pass
    device.end_pass = hooked_end_pass

    testbed.app.step(frame_time=1.0 / 60.0)
    testbed._process_diagnostics()
    testbed._draw()

    device.begin_pass = original_begin_pass
    device.end_pass = original_end_pass

    print("HDR target state transitions:")
    for i, state in enumerate(hdr_states):
        print(f"  {i}: phase={state['phase']}, clear={state.get('clear', 'N/A')}, "
              f"center={state['center']}, has_non_black={state['has_non_black']}")

    testbed.app.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
