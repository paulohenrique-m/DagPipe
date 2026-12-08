"""dagpipe - Local LLM pipeline experiment platform."""

from dagpipe.config import Config, config, get_config
from dagpipe.ollama_client import (
    ConnectionResult,
    ConnectionTimeoutError,
    ModelUnavailableError,
    OllamaClient,
    check_ollama_connection,
    create_client,
    create_llm_from_config,
)

__version__ = "0.1.0"
__all__ = [
    "Config",
    "config",
    "get_config",
    "OllamaClient",
    "check_ollama_connection",
    "create_client",
    "create_llm_from_config",
    "ConnectionResult",
    "ConnectionTimeoutError",
    "ModelUnavailableError",
]
