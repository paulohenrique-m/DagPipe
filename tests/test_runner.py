"""Tests for dagpipe.runner. No real Ollama is used."""

from unittest.mock import MagicMock, patch

import httpx
import ollama
import pytest
from langchain_core.messages import AIMessage

from dagpipe import runner
from dagpipe.runner import (
    EmptyResponseError,
    EmptyTaskError,
    TaskCommunicationError,
    TaskExecutionError,
    run_task,
)


def make_llm(content=None, side_effect=None):
    llm = MagicMock()
    if side_effect is not None:
        llm.invoke.side_effect = side_effect
    else:
        llm.invoke.return_value = AIMessage(content=content)
    return llm


class TestSuccess:
    def test_returns_response_text(self):
        llm = make_llm("Uma API REST é...")
        assert run_task("Explique o que é uma API REST", llm=llm) == "Uma API REST é..."
        llm.invoke.assert_called_once_with("Explique o que é uma API REST")

    def test_strips_response(self):
        llm = make_llm("  resposta \n")
        assert run_task("tarefa", llm=llm) == "resposta"

    def test_uses_config_llm_by_default(self):
        llm = make_llm("ok")
        with patch.object(runner, "create_llm_from_config", return_value=llm) as factory:
            assert run_task("tarefa") == "ok"
        factory.assert_called_once_with()
        llm.invoke.assert_called_once()


class TestEmptyTask:
    @pytest.mark.parametrize("task", ["", "   ", "\n\t", None, 123])
    def test_raises_and_never_calls_llm(self, task):
        with patch.object(runner, "create_llm_from_config") as factory:
            with pytest.raises(EmptyTaskError):
                run_task(task)
        factory.assert_not_called()

    def test_is_value_error(self):
        with pytest.raises(ValueError):
            run_task("", llm=make_llm("x"))


class TestEmptyResponse:
    @pytest.mark.parametrize("content", ["", "   \n"])
    def test_empty_content(self, content):
        with pytest.raises(EmptyResponseError):
            run_task("tarefa", llm=make_llm(content))

    def test_non_string_content(self):
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content=None)
        with pytest.raises(EmptyResponseError):
            run_task("tarefa", llm=llm)


class TestCommunicationFailure:
    def test_connection_refused(self):
        err = ConnectionError("Failed to connect to Ollama")
        with pytest.raises(TaskCommunicationError, match="conectar ao Ollama") as exc:
            run_task("tarefa", llm=make_llm(side_effect=err))
        assert exc.value.__cause__ is err

    def test_timeout(self):
        with pytest.raises(TaskCommunicationError, match="Tempo esgotado"):
            run_task("tarefa", llm=make_llm(side_effect=httpx.ReadTimeout("timeout")))

    def test_model_not_found(self):
        err = ollama.ResponseError("model 'x' not found", status_code=404)
        with pytest.raises(TaskCommunicationError, match="Modelo não encontrado"):
            run_task("tarefa", llm=make_llm(side_effect=err))

    def test_service_error(self):
        err = ollama.ResponseError("internal error", status_code=500)
        with pytest.raises(TaskCommunicationError, match="status 500"):
            run_task("tarefa", llm=make_llm(side_effect=err))


class TestUnexpectedError:
    def test_wraps_unexpected_exception(self):
        err = RuntimeError("boom")
        llm = make_llm(side_effect=err)
        with pytest.raises(TaskExecutionError, match="RuntimeError") as exc:
            run_task("tarefa", llm=llm)
        assert exc.value.__cause__ is err
        llm.invoke.assert_called_once()
