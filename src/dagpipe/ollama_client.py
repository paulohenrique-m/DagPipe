"""Ollama client module for dagpipe.

This module provides functionality to create and manage connections
to Ollama local instances using langchain-ollama's ChatOllama.

Responsibilities:
1. Create a ChatOllama instance from configuration.
2. Check connectivity to Ollama server.
3. Verify that the configured model is available.
4. Differentiate between connection errors, model unavailable, and other failures.

Requirements:
- python-dotenv for loading configuration
- langchain-ollama for ChatOllama
"""

from __future__ import annotations

import logging
import time
from typing import TypedDict

try:
    import requests
except ImportError:
    # Optional dependency - will be available at runtime
    requests = None

from langchain_ollama import ChatOllama

from dagpipe.config import config, get_config

logger = logging.getLogger(__name__)


class ConnectionResult(TypedDict):
    """Result of a connection check.

    Attributes
    ----------
    connected : bool
        Whether the connection was successful.
    error_message : str | None
        Error message if connection failed, None otherwise.
    model_available : bool
        Whether the configured model is available (only set if connected).
    models_list : list[str] | None
        List of available models (only set if connected).
    """

    connected: bool
    error_message: str | None
    model_available: bool
    models_list: list[str] | None


class ConnectionError(Exception):
    """Exception raised when Ollama connection fails."""

    pass


class ModelUnavailableError(ConnectionError):
    """Exception raised when the configured model is not available."""

    pass


class ConnectionTimeoutError(ConnectionError):
    """Exception raised when Ollama connection times out."""

    pass


class OllamaClient:
    """Client for interacting with Ollama local instances.

    This class wraps ChatOllama and provides methods to:
    - Create a ChatOllama instance from environment configuration.
    - Check connectivity to the Ollama server.
    - Verify model availability.
    - Handle various error scenarios.

    Usage
    -----
    >>> from dagpipe.ollama_client import OllamaClient, create_client
    >>> client = create_client()
    >>> result = client.check_connection()
    >>> print(result)
    """

    DEFAULT_TIMEOUT = 30  # Class-level default timeout

    def __init__(self, host: str, model: str, timeout: int | None = None) -> None:
        """Initialize the Ollama client.

        Parameters
        ----------
        host : str
            The base URL of the Ollama server (e.g., "http://localhost:11434").
        model : str
            The name of the model to use.
        timeout : int, optional
            Timeout in seconds for connection checks (default: 30).

        Raises
        ------
        ValueError
            If host or model are invalid.
        """
        if not host or not isinstance(host, str):
            raise ValueError("Host must be a non-empty string")
        if not model or not isinstance(model, str):
            raise ValueError("Model must be a non-empty string")

        self.host = host
        self.model = model
        self.timeout = self.DEFAULT_TIMEOUT if timeout is None else timeout
        self._llm: ChatOllama | None = None
        self._models_cache: list[str] | None = None

    def _create_llm(self) -> ChatOllama:
        """Create a ChatOllama instance.

        Returns
        -------
        ChatOllama
            The created LLM instance.
        """
        return ChatOllama(model=self.model, base_url=self.host)

    def create_client(
        self, host: str | None = None, model: str | None = None
    ) -> OllamaClient:
        """Create a new OllamaClient instance.

        This is an alternative constructor that allows creating a client
        with custom host and model parameters, overriding the configuration.

        Parameters
        ----------
        host : str | None, optional
            Custom host to use, or None to use from config (default: None).
        model : str | None, optional
            Custom model to use, or None to use from config (default: None).

        Returns
        -------
        OllamaClient
            A new OllamaClient instance.

        Raises
        ------
        ValueError
            If host is not provided either as argument or in config.
        """
        if host is not None:
            return OllamaClient(host=host, model=model or config.model, timeout=self.timeout)
        if model is not None:
            return OllamaClient(host=config.host, model=model, timeout=self.timeout)
        return OllamaClient(host=config.host, model=config.model, timeout=self.timeout)

    @classmethod
    def create_from_config(cls, timeout: int | None = None) -> OllamaClient:
        """Create an OllamaClient from the current configuration.

        This is a class method that creates a client using values from the
        global configuration (loaded from .env or environment variables).

        Parameters
        ----------
        timeout : int | None, optional
            Custom timeout to use, or None to use default (default: None).

        Returns
        -------
        OllamaClient
            A new OllamaClient instance using configuration values.
        """
        cfg = get_config()
        timeout = timeout if timeout is not None else cls.DEFAULT_TIMEOUT
        return cls(host=cfg.host, model=cfg.model, timeout=timeout)

    def _fetch_available_models(self) -> list[str]:
        """Fetch the list of available models from Ollama.

        Makes an HTTP request to the Ollama API to get available models.

        Returns
        -------
        list[str]
            List of model names available on the server.

        Raises
        ------
        ConnectionError
            If unable to connect to Ollama.
        """
        try:
            import requests
            response = requests.get(f"{self.host}/api/tags", timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            models = [item["name"] for item in data.get("models", [])]
            return models
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error: Ollama may not be running")
            raise ConnectionError("Unable to connect to Ollama. Is it running?") from e
        except requests.exceptions.Timeout:
            logger.error(f"Timeout connecting to Ollama after {self.timeout}s")
            raise ConnectionTimeoutError(f"Connection timed out after {self.timeout}s") from None
        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP error from Ollama: {e.response.status_code}")
            # Some models might not be downloadable, etc.
            raise ConnectionError(f"Ollama returned an HTTP error: {e}") from e
        except Exception as e:
            logger.error(f"Request failed to Ollama: {e}")
            raise ConnectionError(f"Failed to reach Ollama: {e}") from e

    def check_connection(self) -> ConnectionResult:
        """Check if the Ollama server is accessible and model is available.

        This method performs a real call to the Ollama API to verify both
        that the server is running AND that the configured model is present.

        Returns
        -------
        ConnectionResult
            A dict with connection status:
            - connected: True if connection successful
            - error_message: Error details if failed (None otherwise)
            - model_available: True if model found, False otherwise
            - models_list: List of available models on the server

        Raises
        ------
        ConnectionTimeoutError
            If unable to connect within timeout period.
        ConnectionError
            For other connection errors.
        ModelUnavailableError
            If Ollama is running but model not found.
        """
        # First, fetch available models without using the LLM (faster check)
        try:
            self._models_cache = self._fetch_available_models()
            logger.info(f"Fetched models from Ollama: {self._models_cache}")
        except ConnectionTimeoutError:
            raise
        except ConnectionError as e:
            return {
                "connected": False,
                "error_message": f"Connection failed: {e}",
                "model_available": False,
                "models_list": None,
            }

        # Check if the configured model is in the list
        model_available = self.model in self._models_cache
        logger.info(f"Checking model '{self.model}': available={model_available}")

        if not model_available:
            return {
                "connected": True,
                "error_message": f"Model '{self.model}' not found. Available models: {', '.join(self._models_cache)}",
                "model_available": False,
                "models_list": self._models_cache,
            }

        # If we reach here, the model is available - try a real LLM call
        # to verify it can actually run inference (not just metadata)
        logger.info(f"Model '{self.model}' found. Testing inference capability...")
        return self._verify_model_inference()

    def _verify_model_inference(self) -> ConnectionResult:
        """Verify that the model can perform inference.

        This is a lightweight call to ensure the model can actually generate
        responses, not just that it's listed in available models.

        Returns
        -------
        ConnectionResult
            Result of the inference test.
        """
        try:
            self._llm = self._create_llm()
            # Make a minimal call to verify inference works
            # Use a very short prompt - ChatOllama.invoke doesn't accept timeout parameter
            response = self._llm.invoke("brief")
            # If we get here, inference works
            logger.debug("Model inference test successful")
            return {
                "connected": True,
                "error_message": None,
                "model_available": True,
                "models_list": self._models_cache,
            }
        except Exception as e:
            # Catch any inference errors (OOM, model loading issues, etc.)
            error_msg = str(e)
            return {
                "connected": False,
                "error_message": f"Model inference failed: {error_msg}",
                "model_available": False,
                "models_list": self._models_cache,
            }

    def get_connection_info(self) -> ConnectionResult | None:
        """Get cached connection info without re-checking.

        Returns cached result from a previous check_connection() call,
        or checks again if no cache exists.

        Returns
        -------
        ConnectionResult | None
            Connection result or None if not checked yet.
        """
        if self._models_cache is None:
            return self.check_connection()
        # Return cached result with models info
        model_available = self.model in self._models_cache
        if model_available and self._llm is None:
            try:
                response = self._llm.invoke("brief", timeout=10)
                logger.debug("Cached inference test still valid")
            except Exception as e:
                logger.warning(f"Cached inference test failed (will retry): {e}")
                return self.check_connection()
        return {
            "connected": True,
            "error_message": None if model_available else f"Model '{self.model}' not found",
            "model_available": model_available,
            "models_list": self._models_cache,
        }

    def __str__(self) -> str:
        return f"OllamaClient(host={self.host}, model={self.model})"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(host={self.host!r}, model={self.model!r}, timeout={self.timeout})"


def create_client(host: str | None = None, model: str | None = None) -> OllamaClient:
    """Create an Ollama client instance.

    This is the main entry point for creating a client. It can use custom
    parameters or fall back to configuration.

    Parameters
    ----------
    host : str | None, optional
        Custom host URL (e.g., "http://localhost:11434").
        If None, uses OLLAMA_HOST from config.
    model : str | None, optional
        Custom model name.
        If None, uses OLLAMA_MODEL from config.

    Returns
    -------
    OllamaClient
        A configured Ollama client instance.

    Raises
    ------
    ValueError
        If neither host nor OLLAMA_HOST is available.
    """
    cfg = get_config()
    return OllamaClient.create_from_config().create_client(host=host, model=model)


def create_llm_from_config(timeout: int | None = None) -> ChatOllama:
    """Create a ChatOllama instance from configuration.

    Parameters
    ----------
    timeout : int | None, optional
        Custom timeout for the LLM instance (default: client default).

    Returns
    -------
    ChatOllama
        A configured ChatOllama instance.

    Raises
    ------
    ValueError
        If configuration is invalid.
    """
    cfg = get_config()
    client = OllamaClient.create_from_config(timeout=timeout)
    return client._create_llm()


def check_ollama_connection(host: str | None = None, model: str | None = None) -> ConnectionResult:
    """Check connection to Ollama with optional custom parameters.

    Parameters
    ----------
    host : str | None, optional
        Custom host URL (e.g., "http://localhost:11434").
        If None, uses OLLAMA_HOST from config.
    model : str | None, optional
        Custom model name to check availability for.
        If None, uses OLLAMA_MODEL from config.

    Returns
    -------
    ConnectionResult
        Dict with connection status and details.

    Raises
    ------
    ConnectionTimeoutError
        If unable to connect within timeout period.
    """
    cfg = get_config()
    effective_host = host if host is not None else cfg.host
    effective_model = model if model is not None else cfg.model
    client = OllamaClient(host=effective_host, model=effective_model)
    return client.check_connection()


__all__ = [
    "OllamaClient",
    "ConnectionResult",
    "ConnectionError",
    "ModelUnavailableError",
    "ConnectionTimeoutError",
    "create_client",
    "create_llm_from_config",
    "check_ollama_connection",
]
