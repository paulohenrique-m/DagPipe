"""Configuration handling for dagpipe.

This module loads configuration values from a .env file and/or the
environment using :mod:`python-dotenv` and :mod:`os`.  It provides a simple
``Config`` dataclass with the configuration values used by the rest of the
project.

The configuration is intentionally lightweight – it only defines two
variables required to connect to an Ollama instance:

``OLLAMA_HOST``
    The HTTP base URL of the Ollama server.  Defaults to
    ``"http://localhost:11434"``.

``OLLAMA_MODEL``
    The model name to use when making calls to Ollama.  Defaults to
    ``"gpt-oss-32k:latest"``.

The module exposes a :func:`get_config` function which returns a
``Config`` instance.  It validates that the required values are present
and are non‑empty strings, raising :class:`ValueError` with a clear
message if validation fails.

The module also exposes a ``config`` instance created at import time for
convenience.

This implementation deliberately avoids external dependencies other
than ``python-dotenv`` and the standard library.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    """Dataclass to hold configuration values.

    Attributes
    ----------
    host:
        Base URL of the Ollama server.
    model:
        Name of the model to use.
    """

    host: str
    model: str


def _load_dotenv() -> None:
    """Load variables from the ``.env`` file in the current working directory.

    We pass an explicit ``dotenv_path`` anchored at ``Path.cwd()`` because
    :func:`dotenv.load_dotenv` without arguments uses
    :func:`dotenv.find_dotenv`, which searches starting from the directory
    of *this* module's file — not the process cwd.  Tests (and users) that
    ``chdir`` into a directory containing a ``.env`` would otherwise be
    silently ignored.

    ``override=False`` (the default) ensures real environment variables win
    over values read from the ``.env`` file.
    """
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)


def get_config() -> Config:
    """Return a :class:`Config` instance populated from the environment.

    Steps:

    1. Load ``.env`` from the cwd via :func:`_load_dotenv`.
    2. Read ``OLLAMA_HOST`` and ``OLLAMA_MODEL``, falling back to defaults.
    3. Validate that both values are non-empty strings.

    Raises
    ------
    ValueError
        If a required configuration value is missing or empty.
    """
    _load_dotenv()

    DEFAULT_HOST = "http://localhost:11434"
    DEFAULT_MODEL = "gpt-oss-32k:latest"

    host = os.getenv("OLLAMA_HOST", DEFAULT_HOST)
    model = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)

    if not isinstance(host, str) or host.strip() == "":
        raise ValueError("Ollama host (OLLAMA_HOST) must be a non-empty string")
    if not isinstance(model, str) or model.strip() == "":
        raise ValueError("Ollama model (OLLAMA_MODEL) must be a non-empty string")

    return Config(host=host.strip(), model=model.strip())


config: Config = get_config()

__all__ = ["Config", "get_config", "config"]