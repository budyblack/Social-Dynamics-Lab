"""Run the platform locally: ``python -m social_dynamics_platform [--port 8050] [--debug] [--quiet]``."""

from __future__ import annotations

import argparse
import logging

import flask.cli

from .app import create_app


def _silence() -> None:
    """Hide Flask's startup banner and the line per request; Dash's URL line and errors are still shown."""
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    flask.cli.show_server_banner = lambda *args: None  # printed by Flask, not logged


def main() -> None:
    parser = argparse.ArgumentParser(description="Social Dynamics Lab: interactive simulation platform.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true", help="Enable hot reload and the Dash debug UI.")
    parser.add_argument("--quiet", action="store_true", help="Print only the URL of the app and errors.")
    args = parser.parse_args()
    if args.quiet:
        _silence()
    create_app().run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
