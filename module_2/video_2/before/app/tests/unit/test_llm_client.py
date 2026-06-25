"""Light smoke test for the Module 1 call layer (video 2: first-call-automation).

This is an educational reference app: the real proof is the app RUNNING with a real key (manual
check). These are just a couple of smoke checks so the package does not silently break. OpenAI is
mocked - no live calls here.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.config import get_settings
from medassist.llm import client


def test_settings_default_model(monkeypatch):
    """get_settings() returns the manifest model id by default."""
    monkeypatch.delenv("MEDASSIST_MODEL_ID", raising=False)
    assert get_settings().model_id == "gpt-4o-mini"


def test_chat_smoke(monkeypatch):
    """chat() sends the messages and returns the reply text (OpenAI mocked)."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    fake = MagicMock()
    fake.chat.completions.create.return_value.choices = [
        MagicMock(message=MagicMock(content="Hi from MedAssist."))
    ]
    with patch.object(client, "OpenAI", return_value=fake):
        assert client.chat([{"role": "user", "content": "hi"}]) == "Hi from MedAssist."
