"""GPA2 pipeline diagnostic probe.

Traces the normal playability testbed frame pipeline, capturing
checkpoints at each stage to identify where image data is lost.

Usage:
    uv run -m playability_testbed.diagnostics.gpa2_pipeline_probe
"""

from __future__ import annotations

import numpy as np

import pymordial
from playability_testbed.game import PlayabilityTestbed


def _sample_framebuffer(device, gfx, target, width, height, label):
    """Read back a framebuffer and return pixel samples."""
    try:
        data = device.readback(target, width=width, height=height)
        if data is None or len(data) == 0:
            return {"label": label, "error": "readback returned no data"}
        if target is None:
            rw, rh = gfx.width, gfx.height
        else:
            rw, rh = width, height
        expected = rw * rh * 4
        if len(data) < expected:
            return {"label": label, "error": f"data too short: {len(data)} < {expected}"}
        pixels = np.frombuffer(data[:expected], dtype=np.uint8).reshape(rh, rw, 4)
        cx, cy = rw // 2, rh // 2
        samples = {
            "center": [int(v) for v in pixels[cy, cx]],
            "top_left": [int(v) for v in pixels[0, 0]],
            "top_right": [int(v) for v in pixels[0, rw - 1]],
            "bottom_left": [int(v) for v in pixels[rh - 1, 0]],
            "bottom_right": [int(v) for v in pixels[rh - 1, rw - 1]],
        }
        all_vals = pixels.reshape(-1, 4).astype(int)
        return {
            "label": label,
            "samples": samples,
            "min": [int(v) for v in all_vals.min(axis=0)],
            "max": [int(v) for v in all_vals.max(axis=0)],
            "has_non_black": bool((all_vals > 0).any()),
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

    # HDR target info.
    hdr_target = renderer._hdr_target
    hdr_entry = device._render_targets.get(hdr_target.index, hdr_target.generation)
    hdr_fbo, hdr_color, hdr_depth = hdr_entry
    hdr_width, hdr_height = hdr_color.size

    print(f"HDR target: {hdr_width}x{hdr_height}")
    print(f"Screen: {gfx.width}x{gfx.height}")
    print(f"OpenGL: {ctx.info.get('GL_VERSION', 'unknown')}")
    print(f"Viewport: {ctx.viewport}")

    checkpoints = []
    frame_counter = [0]
    current_fbo = [None]

    # --- Hooks ---------------------------------------------------------
    original_begin_pass = device.begin_pass
    original_end_pass = device.end_pass
    original_present = renderer.presentation.present
    original_end_frame = device.end_frame

    def hooked_begin_pass(target, clear=True):
        if target is not None:
            entry = device._render_targets.get(target.index, target.generation)
            if entry:
                current_fbo[0] = entry[0]
        else:
            current_fbo[0] = ctx.screen
        checkpoints.append({
            "frame": frame_counter[0],
            "stage": "begin_pass",
            "target": str(target),
            "clear": clear,
            "viewport": str(ctx.viewport),
        })
        return original_begin_pass(target, clear=clear)

    def hooked_end_pass():
        # Checkpoint B: read back HDR when leaving the HDR scene pass.
        if current_fbo[0] is hdr_fbo:
            sample = _sample_framebuffer(
                device, gfx, hdr_target, hdr_width, hdr_height, "post-scene HDR"
            )
            checkpoints.append(
                {"frame": frame_counter[0], "stage": "checkpoint_B_post_scene_hdr", **sample}
            )
        return original_end_pass()

    def hooked_present(mode, hdr_texture, exposure, tone_mapping_enabled,
                       gamma_correction, constant_color, output_target=None):
        # Checkpoint D: presentation configuration.
        checkpoints.append({
            "frame": frame_counter[0],
            "stage": "checkpoint_D_presentation_config",
            "mode": str(mode),
            "output_target": str(output_target),
            "exposure": exposure,
            "tone_mapping_enabled": tone_mapping_enabled,
            "gamma_correction": gamma_correction,
        })
        # Checkpoint C: read back HDR immediately before presentation.
        sample = _sample_framebuffer(
            device, gfx, hdr_target, hdr_width, hdr_height, "pre-presentation HDR"
        )
        checkpoints.append(
            {"frame": frame_counter[0], "stage": "checkpoint_C_pre_presentation_hdr", **sample}
        )
        result = original_present(
            mode, hdr_texture, exposure, tone_mapping_enabled,
            gamma_correction, constant_color, output_target,
        )
        # Checkpoint E: read back screen immediately after presentation.
        sample = _sample_framebuffer(
            device, gfx, None, gfx.width, gfx.height, "post-presentation screen"
        )
        checkpoints.append(
            {"frame": frame_counter[0], "stage": "checkpoint_E_post_presentation_screen", **sample}
        )
        return result

    def hooked_end_frame():
        # Checkpoint F: read back screen immediately before swap.
        sample = _sample_framebuffer(
            device, gfx, None, gfx.width, gfx.height, "pre-swap screen"
        )
        checkpoints.append(
            {"frame": frame_counter[0], "stage": "checkpoint_F_pre_swap_screen", **sample}
        )
        return original_end_frame()

    device.begin_pass = hooked_begin_pass
    device.end_pass = hooked_end_pass
    renderer.presentation.present = hooked_present
    device.end_frame = hooked_end_frame

    try:
        for frame in range(2):
            frame_counter[0] = frame
            testbed.app.step(frame_time=1.0 / 60.0)
            testbed._process_diagnostics()
            testbed._draw()

            # Checkpoint A: scene submission counters.
            checkpoints.append({
                "frame": frame,
                "stage": "checkpoint_A_scene_submission",
                "draw_submissions": renderer.diagnostics.draw_submissions,
                "visible_instances": renderer.diagnostics.visible_instances,
                "submitted_instances": renderer.diagnostics.submitted_instances,
                "batches": renderer.diagnostics.batches,
                "viewport": str(ctx.viewport),
            })
    finally:
        # Restore hooks.
        device.begin_pass = original_begin_pass
        device.end_pass = original_end_pass
        renderer.presentation.present = original_present
        device.end_frame = original_end_frame

        testbed.app.shutdown()

    # --- Report --------------------------------------------------------
    print("\n=== GPA2 Pipeline Diagnostic Report ===")
    for cp in checkpoints:
        print(f"\nFrame {cp.get('frame')} - {cp.get('stage')}:")
        for key, value in cp.items():
            if key not in ("frame", "stage"):
                print(f"  {key}: {value}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
