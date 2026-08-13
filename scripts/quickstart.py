#!/usr/bin/env python3
"""Minimal quickstart for PyMentor local development.

Sets up only what's needed to develop/run the agent locally:

  1. Check prerequisites — uv, Node.js, npm, Databricks CLI.
  2. Create `./.env` from `.env.example` (if not present).
  3. Set up Databricks auth — use ``--profile`` / ``--host`` or interact via the CLI.

Resources (the MLflow experiment for tracing, `system.ai.python_exec` permission) are
owned by the bundle: `databricks bundle deploy` creates/grants them, so there is no
experiment or Lakebase setup here.

Usage:
    uv run quickstart [--profile NAME | --host URL]
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ENV_LOCAL = Path(".env")
ENV_EXAMPLE = Path(".env.example")


def print_step(text: str) -> None:
    print(f"\n{text}")


def print_success(text: str) -> None:
    print(f"✓ {text}")


def print_error(text: str) -> None:
    print(f"✗ {text}", file=sys.stderr)


def command_exists(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def check_prerequisites() -> list[str]:
    """Return the names of missing prerequisite CLI tools."""
    missing = []
    for name, cmd in [("uv", "uv"), ("Node.js", "node"), ("npm", "npm"), ("Databricks CLI", "databricks")]:
        if not command_exists(cmd):
            missing.append(name)
    return missing


def setup_env_file() -> None:
    """Create ./.env from .env.example if it doesn't already exist."""
    if ENV_LOCAL.exists():
        print("  .env already exists, skipping copy.")
    elif ENV_EXAMPLE.exists():
        shutil.copy(ENV_EXAMPLE, ENV_LOCAL)
        print_success("Copied .env.example to .env (edit it with your profile).")
    else:
        ENV_LOCAL.write_text(
            "# Databricks configuration\n"
            "DATABRICKS_CONFIG_PROFILE=DEFAULT\n"
            'MLFLOW_TRACKING_URI="databricks"\n'
            'MLFLOW_REGISTRY_URI="databricks-uc"\n'
        )
        print_success("Created .env")


def setup_databricks_auth(profile_arg: str | None, host_arg: str | None) -> str:
    """Ensure a Databricks auth profile is usable, returning the profile name."""
    if profile_arg:
        # Just record the requested profile; auth itself is handled by the CLI on use.
        print_success(f"Using Databricks profile '{profile_arg}' from --profile.")
        return profile_arg

    if host_arg:
        print_step("Authenticating with Databricks (device flow)...")
        r = subprocess.run(["databricks", "auth", "login", "--host", host_arg], check=False)
        if r.returncode != 0:
            print_error("Databricks auth login failed. See 'databricks auth login --help'.")
            sys.exit(1)
        print_success("Databricks authentication complete.")
        return "DEFAULT"

    print_step("Databricks auth")
    print("To use this bundle against your workspace, ensure a CLI profile exists, e.g.:")
    print("  databricks auth login --host <workspace-url>")
    print("Then set DATABRICKS_CONFIG_PROFILE in .env, or pass --profile below.")
    return "DEFAULT"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal local setup for PyMentor (prereqs + .env + Databricks auth).",
    )
    parser.add_argument("--profile", help="Databricks profile to use (non-interactive).", metavar="NAME")
    parser.add_argument("--host", help="Databricks workspace URL for initial auth.", metavar="URL")
    args = parser.parse_args()

    print("PyMentor quickstart setup")

    missing = check_prerequisites()
    if missing:
        print_step("Missing prerequisites:")
        for item in missing:
            print(f"  • {item}")
        print("\nInstall them and re-run. Note: the agent itself needs the Databricks CLI to deploy.")
        sys.exit(1)

    setup_env_file()
    setup_databricks_auth(args.profile, args.host)

    print_step("Next steps")
    print("  Run the agent locally:     uv run start-app")
    print("  Run tests:                 uv run pytest")
    print("  Deploy (creates experiment + grants python_exec): databricks bundle deploy && databricks bundle run agent_openai_agents_sdk")


if __name__ == "__main__":
    main()
