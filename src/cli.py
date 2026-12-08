#!/usr/bin/env python
"""Command‑line interface for the Local LLM DAG Lab.

This module implements the *Quick‑Win 1.1* from the roadmap:

*   Load the environment variables that point to an Ollama instance.
*   Create a :class:`ChatOllama` instance.
*   Send the user‑supplied prompt to the model.
*   Print the raw response.

The script is intentionally tiny – it is just a prototype that can be
extended into a richer CLI in later phases.

Usage
-----
::

    python -m src.cli run "Your task description"

If you prefer to expose a console‑script, add the following entry to
``pyproject.toml``:

.. code-block:: toml

    [project.scripts]
    dagpipe-run = "src.cli:main"
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def load_env() -> None:
    """Load configuration from .env files.

    The project ships a ``.env.example`` that contains the defaults.  The
    ``python‑dotenv`` package will automatically load ``.env`` if it exists.
    We load both to make the script robust when the user is just starting.
    """
    # Load the user‑supplied .env if present
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=True)
    # Always load the example as a fallback
    example_path = Path.cwd() / ".env.example"
    load_dotenv(dotenv_path=example_path, override=False)


def create_llm() -> ChatOllama:
    """Instantiate a :class:`ChatOllama` from environment variables.

    Environment variables used:

    ``OLLAMA_HOST`` – Base URL of the Ollama API.
    ``OLLAMA_MODEL`` – Model name to load.
    ``OLLAMA_TEMPERATURE`` – Optional temperature for generation.
    """
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "gpt-oss-32k:latest")
    temp = float(os.getenv("OLLAMA_TEMPERATURE", "0.7"))
    return ChatOllama(model=model, base_url=host, temperature=temp)

# ---------------------------------------------------------------------------
# CLI implementation
# ---------------------------------------------------------------------------

def run_task(task: str) -> None:
    """Send *task* to the LLM and print the response.

    The function is separated so that it can be unit‑tested without invoking
    the argument parser.
    """
    llm = create_llm()
    response = llm.invoke(task)
    # ``invoke`` returns the raw string on the default model.  If the
    # model returns a structured object, this function can be adapted.
    print(response)


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``python -m src.cli``.

    The command line accepts a ``run`` subcommand.  In the future more
    subcommands can be added without breaking compatibility.
    """
    parser = argparse.ArgumentParser(
        prog="dagpipe-cli",
        description="Minimal CLI for the Local LLM DAG Lab"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a prompt against the local LLM")
    run_parser.add_argument("task", help="Prompt or task description")

    args = parser.parse_args(argv)
    if args.command == "run":
        load_env()
        run_task(args.task)
    else:  # pragma: no cover – defensive, argparse already checks
        parser.print_help()


if __name__ == "__main__":  # pragma: no cover
    main()
