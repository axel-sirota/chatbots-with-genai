"""Light smoke test for the Bedrock call layer (epilogue: bedrock-same-calls).

Educational app: real proof is a live Bedrock call with real AWS credentials. This just confirms
chat() has the same contract as the OpenAI client and converts the messages list correctly. boto3
is mocked - no live AWS call here.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.llm import bedrock_client


def test_chat_pulls_system_and_converts_messages(monkeypatch):
    """chat() passes the system message as Bedrock's system param, not in messages."""
    fake_bedrock = MagicMock()
    fake_bedrock.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hi from Claude."}]}}
    }
    with patch.object(bedrock_client.boto3, "client", return_value=fake_bedrock):
        out = bedrock_client.chat(
            [
                {"role": "system", "content": "You are MedAssist."},
                {"role": "user", "content": "What is a fever?"},
            ]
        )

    assert out == "Hi from Claude."
    call_kwargs = fake_bedrock.converse.call_args.kwargs
    assert call_kwargs["system"] == [{"text": "You are MedAssist."}]
    assert call_kwargs["messages"] == [{"role": "user", "content": [{"text": "What is a fever?"}]}]


def test_chat_uses_model_id_and_region_from_config(monkeypatch):
    """chat() reads the Bedrock model id and region from config, not a hardcoded literal."""
    monkeypatch.setenv("MEDASSIST_BEDROCK_MODEL_ID", "us.anthropic.claude-test-v1:0")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    fake_bedrock = MagicMock()
    fake_bedrock.converse.return_value = {
        "output": {"message": {"content": [{"text": "ok"}]}}
    }
    with patch.object(bedrock_client.boto3, "client", return_value=fake_bedrock) as client_ctor:
        bedrock_client.chat([{"role": "user", "content": "hi"}])

    client_ctor.assert_called_once_with("bedrock-runtime", region_name="us-west-2")
    assert fake_bedrock.converse.call_args.kwargs["modelId"] == "us.anthropic.claude-test-v1:0"
