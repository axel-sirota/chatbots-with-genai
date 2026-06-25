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


def chat_with_tools(messages: list[dict], tools: list[dict]) -> dict:
    """Send messages plus tool schemas to the model; return a normalized assistant message.

    This is the model-call layer the agent loop uses once it has tools. We pass the tool schemas
    (built by tools.schemas.tool_spec) to the Chat Completions API and normalize the reply to
        {"content": <str>, "tool_calls": [{"id", "name", "arguments"}, ...]}
    so the loop can detect a tool request and dispatch it. arguments stays a JSON STRING exactly as
    the model produced it; the loop parses it when it runs the tool. chat() is unchanged.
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
        tools=tools,
    )
    msg = response.choices[0].message
    tool_calls = []
    for call in (msg.tool_calls or []):
        tool_calls.append(
            {
                "id": call.id,
                "name": call.function.name,
                "arguments": call.function.arguments,
            }
        )
    return {"content": msg.content or "", "tool_calls": tool_calls}
