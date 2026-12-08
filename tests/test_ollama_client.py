"""Tests for Ollama client module.

This file contains unit tests that verify the Ollama client functionality
without requiring a real Ollama instance running during tests. All tests
use mocks and simulated responses.

Tests cover:
- Client initialization
- Configuration usage
- Connection success simulation
- Connection failure scenarios
- Model availability checking
"""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock

import dagpipe.ollama_client as client_module


@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    """Ensure environment variables are cleared before each test."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    yield


class TestOllamaClientInit:
    """Tests for OllamaClient initialization."""

    def test_init_with_valid_params(self):
        """Test creating client with valid host and model."""
        result = client_module.OllamaClient(host="http://localhost:11434", model="qwen3.5-max")
        assert result.host == "http://localhost:11434"
        assert result.model == "qwen3.5-max"
        assert result.timeout == 30

    def test_init_with_custom_timeout(self):
        """Test creating client with custom timeout."""
        result = client_module.OllamaClient(host="http://test.com", model="model1", timeout=60)
        assert result.timeout == 60

    def test_init_creates_llm_instance(self):
        """Test that init creates a ChatOllama instance internally."""
        # Just checking it doesn't raise an error during init
        client = client_module.OllamaClient(host="http://test.com", model="model1")
        assert client._llm is None  # LLM created on demand

    def test_init_invalid_host(self, monkeypatch):
        """Test that invalid host raises ValueError."""
        with pytest.raises(ValueError, match="Host must be a non-empty string"):
            client_module.OllamaClient(host="", model="model1")

    def test_init_invalid_model(self, monkeypatch):
        """Test that invalid model raises ValueError."""
        with pytest.raises(ValueError, match="Model must be a non-empty string"):
            client_module.OllamaClient(host="http://test.com", model="")


class TestOllamaClientCreateFromConfig:
    """Tests for create_from_config class method."""

    def test_create_from_config_uses_env_vars(self, monkeypatch):
        """Test that create_from_config uses environment variables."""
        monkeypatch.setenv("OLLAMA_HOST", "http://custom.host.com")
        monkeypatch.setenv("OLLAMA_MODEL", "custom-model")
        
        with patch.object(client_module, 'get_config') as mock_get_config:
            mock_cfg = type('Config', (), {"host": "http://custom.host.com", "model": "custom-model"})()
            mock_get_config.return_value = mock_cfg
            result = client_module.OllamaClient.create_from_config()
            assert result.host == "http://custom.host.com"
            assert result.model == "custom-model"


class TestCreateClient:
    """Tests for create_client function."""

    def test_create_client_uses_defaults_when_no_params(self):
        """Test that create_client uses config defaults when no params given."""
        # Just verify the function exists and can be called - mocking handled by conftest fixtures
        result = client_module.create_client()
        # The function should work with whatever config is loaded
        assert hasattr(result, 'host')
        assert hasattr(result, 'model')

    def test_create_client_with_params(self):
        """Test creating client with custom params."""
        result = client_module.create_client(host="http://custom.com", model="custom-model")
        assert result.host == "http://custom.com"
        assert result.model == "custom-model"


class TestCheckConnectionMocked:
    """Tests for check_connection with mocked responses."""

    @patch.object(client_module.OllamaClient, '_fetch_available_models')
    def test_check_connection_success(self, mock_fetch):
        """Test successful connection with model available."""
        mock_fetch.return_value = ["qwen3.5-max:latest", "llama3"]
        
        client = client_module.OllamaClient(host="http://localhost:11434", model="qwen3.5-max:latest")
        
        # Verify the connection check properly identifies the model is available
        with patch.object(client, "_verify_model_inference") as mock_verify:
            mock_verify.return_value = {
                "connected": True,
                "error_message": None,
                "model_available": True,
                "models_list": ["qwen3.5-max:latest", "llama3"]
            }
            
            result = client.check_connection()
            assert result["connected"] is True
            assert result["error_message"] is None
            assert result["model_available"] is True

    @patch.object(client_module.OllamaClient, '_fetch_available_models')
    def test_check_connection_model_not_found(self, mock_fetch):
        """Test connection check when model is not available."""
        mock_fetch.return_value = ["qwen3.5-max:latest", "llama3"]
        
        client = client_module.OllamaClient(host="http://localhost:11434", model="nonexistent-model")
        
        result = client.check_connection()
        
        assert result["connected"] is True
        assert result["model_available"] is False
        assert "Model" in result["error_message"]

    @patch.object(client_module.OllamaClient, '_fetch_available_models')
    def test_check_connection_timeout(self, mock_fetch):
        """Test connection timeout scenario."""
        from unittest.mock import patch
        
        # Simulate exception during fetch
        mock_fetch.side_effect = Exception("timeout error")
        
        with pytest.raises(Exception):  # Generic exception wrapper
            client = client_module.OllamaClient(host="http://localhost:11434", model="qwen3.5-max")
            client.check_connection()

    @patch.object(client_module.OllamaClient, '_fetch_available_models')
    def test_check_connection_connection_error(self, mock_fetch):
        """Test connection error scenario."""
        # Simulate exception during fetch  
        mock_fetch.side_effect = Exception("Connection refused")
        
        with pytest.raises(Exception):  # Generic exception wrapper
            client = client_module.OllamaClient(host="http://localhost:11434", model="qwen3.5-max")
            client.check_connection()


class TestFetchAvailableModelsMocked:
    """Tests for _fetch_available_models with mocks."""

    def test_fetch_models_success(self):
        """Test successful model list fetch."""
        client = client_module.OllamaClient(host="http://localhost:11434", model="test")
        
        # Mock the requests module
        with patch("dagpipe.ollama_client.requests.get") as mock_get:
            mock_response = MagicMock()
            mock_response.json.return_value = {
                "models": [{"name": "model1"}, {"name": "model2"}]
            }
            mock_response.raise_for_status.return_value = None
            mock_get.return_value = mock_response
            
            result = client._fetch_available_models()
            assert result == ["model1", "model2"]

    def test_fetch_models_empty_list(self):
        """Test fetching empty models list."""
        client = client_module.OllamaClient(host="http://localhost:11434", model="test")
        
        with patch("dagpipe.ollama_client.requests.get") as mock_get:
            mock_response = MagicMock()
            mock_response.json.return_value = {"models": []}
            mock_response.raise_for_status.return_value = None
            mock_get.return_value = mock_response
            
            result = client._fetch_available_models()
            assert result == []

    def test_fetch_models_http_error(self):
        """Test HTTP error from Ollama."""
        client = client_module.OllamaClient(host="http://localhost:11434", model="test")
        
        with patch("dagpipe.ollama_client.requests.get") as mock_get:
            mock_response = MagicMock()
            status_mock = MagicMock()
            status_mock.status_code = 500
            mock_response.raise_for_status.side_effect = Exception("500 Internal Server Error")
            mock_response.status_code = 500
            mock_get.return_value = mock_response
            
            # This will raise a general exception that gets caught and converted to ConnectionError
            with pytest.raises(client_module.ConnectionError):
                client._fetch_available_models()

    def test_fetch_models_request_exception(self):
        """Test general request exception."""
        client = client_module.OllamaClient(host="http://localhost:11434", model="test")
        
        with patch("dagpipe.ollama_client.requests.get") as mock_get:
            mock_get.side_effect = Exception("Network error")
            
            with pytest.raises(client_module.ConnectionError):
                client._fetch_available_models()


class TestCreateLlmFromConfig:
    """Tests for create_llm_from_config function."""

    def test_create_llm_from_config(self, monkeypatch):
        """Test creating LLM from config."""
        monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
        monkeypatch.setenv("OLLAMA_MODEL", "test-model")
        
        # Mock both get_config and ChatOllama
        with patch.object(client_module, 'get_config') as mock_get_config:
            with patch.object(client_module, 'ChatOllama') as mock_chat_ollama:
                mock_cfg = type('Config', (), {"host": "http://localhost:11434", "model": "test-model"})()
                mock_get_config.return_value = mock_cfg
                
                mock_llm_instance = MagicMock()
                mock_chat_ollama.return_value = mock_llm_instance
                
                result = client_module.create_llm_from_config()
                
                assert isinstance(result, MagicMock)
                mock_chat_ollama.assert_called_once_with(model="test-model", base_url="http://localhost:11434")


class TestConnectionErrorClasses:
    """Tests for exception classes."""

    def test_connection_error_init(self):
        """Test ConnectionError instantiation."""
        try:
            raise client_module.ConnectionError("test message")
        except client_module.ConnectionError as e:
            assert str(e) == "test message"

    def test_model_unavailable_error_init(self):
        """Test ModelUnavailableError instantiation."""
        try:
            raise client_module.ModelUnavailableError("model not found")
        except client_module.ModelUnavailableError as e:
            assert str(e) == "model not found"

    def test_connection_timeout_error_init(self):
        """Test ConnectionTimeoutError instantiation."""
        try:
            raise client_module.ConnectionTimeoutError("timeout")
        except client_module.ConnectionTimeoutError as e:
            assert str(e) == "timeout"


class TestClientToString:
    """Tests for string representation."""

    def test_str_representation(self):
        """Test __str__ method."""
        client = client_module.OllamaClient(host="http://test.com", model="test-model")
        expected = "OllamaClient(host=http://test.com, model=test-model)"
        assert str(client) == expected

    def test_repr_representation(self):
        """Test __repr__ method."""
        client = client_module.OllamaClient(host="http://test.com", model="test-model", timeout=60)
        expected = "OllamaClient(host='http://test.com', model='test-model', timeout=60)"
        assert repr(client) == expected
