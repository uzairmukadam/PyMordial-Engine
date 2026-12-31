"""Command-line interface for the game template."""

from __future__ import annotations

import argparse

from game_template.app import run
from game_template.config import GameConfig


def build_parser() -> argparse.ArgumentParser:
    defaults = GameConfig()
    parser = argparse.ArgumentParser(
        description="PyMordial game template"
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--width", type=int, default=defaults.width)
    parser.add_argument("--height", type=int, default=defaults.height)
    return parser


def parse_config(argv=None) -> GameConfig:
    args = build_parser().parse_args(argv)
    return GameConfig(
        width=args.width,
        height=args.height,
        headless=args.headless,
        frames=args.frames,
    )


def main(argv=None) -> None:
    run(parse_config(argv))


__all__ = ["build_parser", "parse_config", "main"]
