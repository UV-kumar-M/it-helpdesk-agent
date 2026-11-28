import pytest
from pydantic import ValidationError

from helpdesk_agent.config import Settings


def test_settings_loads_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret")
    monkeypatch.setenv("LLM_MODEL", "custom-model")
    settings = Settings(_env_file=None)
    assert settings.api_key.get_secret_value() == "sk-test-secret"
    assert settings.model == "custom-model"


def test_settings_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_masks_secret_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-super-secret-value")
    settings = Settings(_env_file=None)
    assert "sk-super-secret-value" not in repr(settings)