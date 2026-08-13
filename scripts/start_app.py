#!/usr/bin/env python3
"""Start the PyMentor agent server with its single-page UI.

The minimal chat UI (``frontend/index.html``) is served by the backend itself at
``/``, so no separate frontend server or npm/Node setup is needed. This script
simply launches the MLflow ``AgentServer`` via ``start-server``.

Usage:
    uv run start-app [OPTIONS]

Options are passed through to ``start-server`` (e.g. ``--port 8001``,
``--workers 4``, ``--reload``). See ``uv run start-server --help``.
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Start the PyMentor agent server with its single-page UI",
        usage="%(prog)s [OPTIONS]\n\nAll options are passed through to start-server. "
        "Use 'uv run start-server --help' for available options.",
    )
    args, backend_args = parser.parse_known_args()

    from agent_server.start_server import main as start_server_main

    # Re-enter with the original argv so start-server sees --port/--workers/--reload.
    sys.argv = ["start-server", *backend_args]
    start_server_main()


if __name__ == "__main__":
    main()
