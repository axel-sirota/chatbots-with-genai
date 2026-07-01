"""medassist.llm.client - the OpenAI call layer.

Module 1's whole "brain" is one function: chat(messages) -> str. It turns a list of chat messages
into a single reply string via the OpenAI Chat Completions API. Later modules swap this for LiteLLM
(provider-agnostic) and wrap it in an agent loop; the chat(messages) -> str contract stays.
"""

from __future__ import annotations

from openai import OpenAI

from medassist.config import get_settings


def chat(messages: list[dict]) -> str:
    """Send a messages list to the model and return the reply text.

    messages is a list of {"role": ..., "content": ...} dicts (the OpenAI chat format). The model
    id comes from config.get_settings(), not a hardcoded literal, so the whole app retargets by
    config. Raises a clear error if the OpenAI API key is missing.
    """
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in, "
            "or export OPENAI_API_KEY before running MedAssist."
        )

    client = OpenAI(api_key=settings.openai_api_key)
    response = client.chat.completions.create(
        model=settings.model_id,
        messages=messages,
    )
    return response.choices[0].message.content
