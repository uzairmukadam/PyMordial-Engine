"""Command line entry point for the kit-sandbox verification layout.

Supports ``python -m kit_sandbox`` and the ``kit-sandbox`` console script.

Examples
--------
    python -m kit_sandbox
    python -m kit_sandbox --json
    python -m kit_sandbox --strict
    python -m kit_sandbox --view
    python -m kit_sandbox --view --preset passage_view --wireframe --width 800 --height 600
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional

import numpy as np

from .flycam import Flycam, FlycamPreset
from .kit import KitLayout, KitPiece, MaterialRole
from .layout import build_kit_layout

# Roles treated as solid wall / occluder slabs for clipping & spawn checks.
_SLAB_ROLES = (
    MaterialRole.PASSAGE_WALL,
    MaterialRole.VOID_OCCLUDER,
    MaterialRole.AIRLOCK_DOOR,
)
# Pieces expected to carry structural sockets for Phase 2 chaining.
_STRUCTURAL_PIECE_IDS = (
    "passage_wall_a",
    "passage_floor",
    "passage_wall_left",
    "passage_wall_right",
    "passage_ceiling",
    "passage_rear",
    "arch_gate",
    "colonnade_bay",
    "basin_deck",
    "void_occluder",
)


def _overlaps(a: KitPiece, b: KitPiece) -> bool:
    """True when two pieces' AABBs strictly overlap (touching edges don't count)."""
    a_min, a_max = a.bounds
    b_min, b_max = b.bounds
    return bool(np.all(a_min < b_max) and np.all(a_max > b_min))


def _point_inside_aabb(point, a_min, a_max) -> bool:
    p = np.asarray(point, dtype=np.float32)
    return bool(np.all(p >= a_min) and np.all(p <= a_max))


def build_report(layout: KitLayout) -> dict[str, Any]:
    """Produce a machine-readable summary of the kit layout."""
    pieces = layout.pieces
    emissive = [p for p in pieces.values() if p.role is MaterialRole.EMISSIVE_MARKER]
    slabs = [p for p in pieces.values() if p.role in _SLAB_ROLES]

    # Emissive marker -> wall/occluder slab clipping report.
    clipping: list[dict[str, Any]] = []
    for marker in emissive:
        for slab in slabs:
            if _overlaps(marker, slab):
                clipping.append(
                    {
                        "emissive": marker.piece_id,
                        "slab": slab.piece_id,
                        "marker_bounds": [marker.bounds[0].tolist(), marker.bounds[1].tolist()],
                        "slab_bounds": [slab.bounds[0].tolist(), slab.bounds[1].tolist()],
                    }
                )

    # Structural socket parity.
    missing_sockets: list[dict[str, Any]] = []
    socket_summary: dict[str, list[str]] = {}
    for pid in _STRUCTURAL_PIECE_IDS:
        piece = pieces.get(pid)
        keys = sorted(piece.sockets.keys()) if piece is not None else []
        socket_summary[pid] = keys
        if piece is None or not piece.sockets:
            missing_sockets.append({"piece": pid, "reason": "missing or empty sockets"})

    # Spawn points outside solid geometry.
    spawn_violations: list[dict[str, Any]] = []
    for name, point in layout.spawn_points.items():
        for slab in slabs:
            s_min, s_max = slab.bounds
            if _point_inside_aabb(point, s_min, s_max):
                spawn_violations.append(
                    {"spawn": name, "point": list(point), "inside": slab.piece_id}
                )
                break

    pieces_summary: list[dict[str, Any]] = []
    for pid in sorted(pieces):
        piece = pieces[pid]
        lo, hi = piece.bounds
        pieces_summary.append(
            {
                "piece_id": pid,
                "role": piece.role.value,
                "mesh_key": piece.mesh_key,
                "position": list(piece.position),
                "half_size": list(piece.half_size),
                "bounds_min": lo.tolist(),
                "bounds_max": hi.tolist(),
                "sockets": sorted(piece.sockets.keys()),
            }
        )

    return {
        "piece_count": len(pieces),
        "pieces": pieces_summary,
        "spawn_points": {k: list(v) for k, v in layout.spawn_points.items()},
        "emissive_marker_count": len(emissive),
        "clipping_report": clipping,
        "clipping_free": len(clipping) == 0,
        "socket_summary": socket_summary,
        "missing_structural_sockets": missing_sockets,
        "all_structural_sockets_present": len(missing_sockets) == 0,
        "spawn_violations": spawn_violations,
        "all_spawns_valid": len(spawn_violations) == 0,
        "flycam_presets": [
            {"name": "overview", "position": [10.0, 6.0, -10.0], "yaw": 0.5, "pitch": -0.6},
            {
                "name": "airlock_entry",
                "position": [0.0, 1.6, -4.0],
                "yaw": 0.0,
                "pitch": -0.35,
            },
            {
                "name": "passage_view",
                "position": [0.0, 2.0, -15.0],
                "yaw": 0.0,
                "pitch": -0.35,
            },
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser (headless-safe: no GPU/window imports)."""
    parser = argparse.ArgumentParser(
        prog="kit-sandbox",
        description="Phase 1 kit-sandbox verification layout report.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a machine-readable JSON summary to stdout.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on emissive-to-wall overlaps, missing structural "
        "sockets, or invalid spawn bounds.",
    )
    parser.add_argument(
        "--view",
        action="store_true",
        help="Open an interactive OpenGL viewport of the kit layout (opt-in; "
        "requires a display and working OpenGL context).",
    )
    parser.add_argument(
        "--preset",
        default="overview",
        help="Initial Flycam preset for --view (overview, airlock_entry, "
        "passage_view).",
    )
    parser.add_argument(
        "--wireframe",
        action="store_true",
        help="Render pieces as wireframe edges instead of solid boxes in --view.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Viewport width in pixels for --view.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Viewport height in pixels for --view.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Returns 0 on success, non-zero when ``--strict`` detects an invariant
    violation.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # --view is strictly opt-in and graphical; it never runs in the headless
    # report path used by CI/pytest.
    if args.view:
        from .viewer import run_viewer

        return run_viewer(
            preset=args.preset,
            wireframe=args.wireframe,
            width=args.width,
            height=args.height,
        )

    layout = build_kit_layout()
    report = build_report(layout)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"kit-sandbox: {report['piece_count']} pieces")
        print(f"  emissive markers: {report['emissive_marker_count']}")
        print(f"  clipping-free: {report['clipping_free']}")
        print(f"  structural sockets complete: {report['all_structural_sockets_present']}")
        print(f"  spawn points valid: {report['all_spawns_valid']}")
        if report["clipping_report"]:
            print("  clipping violations:")
            for c in report["clipping_report"]:
                print(f"    {c['emissive']} overlaps {c['slab']}")
        if report["missing_structural_sockets"]:
            print("  missing structural sockets:")
            for m in report["missing_structural_sockets"]:
                print(f"    {m['piece']}: {m['reason']}")
        if report["spawn_violations"]:
            print("  spawn violations:")
            for v in report["spawn_violations"]:
                print(f"    {v['spawn']} at {v['point']} inside {v['inside']}")
        print("  flycam presets: overview, airlock_entry, passage_view")

    if args.strict:
        ok = (
            report["clipping_free"]
            and report["all_structural_sockets_present"]
            and report["all_spawns_valid"]
        )
        if not ok:
            print("strict: FAIL", file=sys.stderr)
            return 1
        print("strict: OK")
    return 0


if __name__ == "__main__":
    # Allow ``python -m kit_sandbox`` without triggering eager imports of
    # window / presenter / SSRT subsystems.
    sys.exit(main())
