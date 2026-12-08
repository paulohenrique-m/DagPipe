import os
import importlib
import pytest
from pathlib import Path

# Helper to reload config module after changes

def reload_config():
    import dagpipe.config as cfg
    importlib.reload(cfg)
    return cfg


@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    # Ensure the environment variables are removed before each test
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    # Ensure .env does not exist in current working directory
    if Path(".env").exists():
        Path(".env").unlink()
    yield
    # Clean up any .env that might have been created during tests
    if Path(".env").exists():
        Path(".env").unlink()


def test_default_config(monkeypatch):
    cfg = reload_config()
    # Should use default values
    assert cfg.config.host == "http://localhost:11434"
    assert cfg.config.model == "gpt-oss-32k:latest"


def test_env_override(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://example.com")
    monkeypatch.setenv("OLLAMA_MODEL", "gpt-4o-mini")
    cfg = reload_config()
    assert cfg.config.host == "http://example.com"
    assert cfg.config.model == "gpt-4o-mini"


def test_envfile_loading(tmp_path, monkeypatch):
    # Create a temporary directory with a .env file
    env_content = "OLLAMA_HOST=http://envfile.com\nOLLAMA_MODEL=env-model"
    env_file = tmp_path / ".env"
    env_file.write_text(env_content)

    # Change cwd to the temp dir
    monkeypatch.chdir(tmp_path)
    cfg = reload_config()
    assert cfg.config.host == "http://envfile.com"
    assert cfg.config.model == "env-model"


def test_env_overrides_envfile(tmp_path, monkeypatch):
    env_content = "OLLAMA_HOST=http://envfile.com\nOLLAMA_MODEL=env-model"
    (tmp_path / ".env").write_text(env_content)
    monkeypatch.chdir(tmp_path)
    # Set env vars that should override
    monkeypatch.setenv("OLLAMA_HOST", "http://envvar.com")
    monkeypatch.setenv("OLLAMA_MODEL", "envvar-model")
    cfg = reload_config()
    assert cfg.config.host == "http://envvar.com"
    assert cfg.config.model == "envvar-model"


def test_invalid_host(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "")
    with pytest.raises(ValueError, match="Ollama host"):
        reload_config()


def test_invalid_model(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "")
    with pytest.raises(ValueError, match="Ollama model"):
        reload_config()
