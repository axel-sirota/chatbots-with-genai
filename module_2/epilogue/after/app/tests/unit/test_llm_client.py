"""Light smoke test for the LiteLLM call layer (video 6: litellm-provider-swap).

Educational app: real proof is the app running. These confirm chat() routes through
litellm.completion with the config model string, and that swapping the provider is a config-only
change. litellm is mocked - no live calls.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.config import get_settings
from medassist.llm import client


def test_settings_default_is_litellm_string(monkeypatch):
    """V6.2: the default model id is a LiteLLM provider-prefixed string."""
    monkeypatch.delenv("MEDASSIST_MODEL_ID", raising=False)
    assert get_settings().model_id == "openai/gpt-4o-mini"


def _mock_completion(text="ok"):
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=text, tool_calls=None))]
    return resp


def test_chat_routes_through_litellm_with_config_model(monkeypatch):
    """V6.1/V6.3: chat() calls litellm.completion with the config model string and returns text."""
    monkeypatch.setenv("MEDASSIST_MODEL_ID", "anthropic/claude-sonnet-4-6")
    with patch.object(client, "completion", return_value=_mock_completion("Hi.")) as comp:
        out = client.chat([{"role": "user", "content": "hi"}])
    assert out == "Hi."
    _, kwargs = comp.call_args
    assert kwargs["model"] == "anthropic/claude-sonnet-4-6"  # provider swap is config-only


def test_chat_routes_through_litellm_with_bedrock_model(monkeypatch):
    """VE.2 (epilogue): the configured bedrock/... model string flows through litellm.completion
    unchanged - pointing the agent at Bedrock is a config-only swap, chat() itself is not touched.
    """
    monkeypatch.setenv("MEDASSIST_MODEL_ID", "bedrock/us.anthropic.claude-3-5-haiku-20241022-v1:0")
    with patch.object(client, "completion", return_value=_mock_completion("Hypertension is high blood pressure.")) as comp:
        out = client.chat([{"role": "user", "content": "what is hypertension?"}])
    assert out == "Hypertension is high blood pressure."
    _, kwargs = comp.call_args
    assert kwargs["model"] == "bedrock/us.anthropic.claude-3-5-haiku-20241022-v1:0"
