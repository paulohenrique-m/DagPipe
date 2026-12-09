"""Task runner for dagpipe.

Executes a single user task against the local Ollama model and returns
the textual response. Each call is independent: no persistence, no CLI,
no conversation memory.
"""

from __future__ import annotations

import builtins
import logging

import httpx
import ollama
from langchain_ollama import ChatOllama

from dagpipe.ollama_client import create_llm_from_config

logger = logging.getLogger(__name__)


class TaskError(Exception):
    """Base exception for task execution errors."""


class EmptyTaskError(TaskError, ValueError):
    """Raised when the task is empty or not a string."""


class EmptyResponseError(TaskError):
    """Raised when the model returns an empty response."""


class TaskCommunicationError(TaskError):
    """Raised on connection, timeout or Ollama service errors."""


class TaskExecutionError(TaskError):
    """Raised on unexpected errors while executing the task."""


def _validate_task(task: object) -> str:
    if not isinstance(task, str) or not task.strip():
        raise EmptyTaskError("A tarefa não pode estar vazia.")
    return task


def _invoke(llm: ChatOllama, task: str):
    try:
        return llm.invoke(task)
    except builtins.ConnectionError as e:
        logger.error("Falha de conexão com o Ollama", exc_info=True)
        raise TaskCommunicationError(
            "Não foi possível conectar ao Ollama. Verifique se ele está em execução e se OLLAMA_HOST está correto."
        ) from e
    except httpx.TimeoutException as e:
        logger.error("Timeout na comunicação com o Ollama", exc_info=True)
        raise TaskCommunicationError("Tempo esgotado aguardando resposta do Ollama.") from e
    except ollama.ResponseError as e:
        logger.error("Erro retornado pelo Ollama (status %s)", e.status_code, exc_info=True)
        if e.status_code == 404:
            raise TaskCommunicationError(
                "Modelo não encontrado no Ollama. Verifique OLLAMA_MODEL ou instale o modelo com 'ollama pull'."
            ) from e
        raise TaskCommunicationError(f"O Ollama retornou um erro (status {e.status_code}): {e.error}") from e
    except Exception as e:
        logger.error("Erro inesperado ao executar a tarefa", exc_info=True)
        raise TaskExecutionError(f"Erro inesperado ao executar a tarefa: {type(e).__name__}") from e


def _extract_content(response) -> str:
    content = getattr(response, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise EmptyResponseError("O modelo retornou uma resposta vazia.")
    return content.strip()


def run_task(task: str, llm: ChatOllama | None = None) -> str:
    """Execute a task on the local model and return the response text.

    Parameters
    ----------
    task : str
        The task/prompt to send to the model.
    llm : ChatOllama | None, optional
        LLM instance to use. If None, one is created from configuration.

    Raises
    ------
    EmptyTaskError
        If the task is empty.
    TaskCommunicationError
        On connection, timeout, missing model or service errors.
    EmptyResponseError
        If the model returns empty content.
    TaskExecutionError
        On any other unexpected error.
    """
    task = _validate_task(task)
    if llm is None:
        llm = create_llm_from_config()
    response = _invoke(llm, task)
    return _extract_content(response)


__all__ = [
    "run_task",
    "TaskError",
    "EmptyTaskError",
    "EmptyResponseError",
    "TaskCommunicationError",
    "TaskExecutionError",
]
