"""Command-line entry point: ``aircanvas`` or ``python -m aircanvas``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import __version__
from .app import AirCanvasApp
from .config import Config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aircanvas", description="Draw in the air with your webcam."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="capture height (default: 720)")
    parser.add_argument("--mute", action="store_true", help="disable sound effects")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="folder for exported PNGs (default: ./outputs)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    config = Config(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        sound_enabled=not args.mute,
        output_dir=args.output_dir.expanduser().resolve(),
    )
    app = AirCanvasApp(config)
    if not app.open():
        logging.getLogger("aircanvas").error("Could not open a camera. Try --camera <index>.")
        return 1
    try:
        app.run()
    except KeyboardInterrupt:
        logging.getLogger("aircanvas").info("Interrupted")
    return 0
