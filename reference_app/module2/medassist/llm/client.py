"""medassist.llm.client - the model call layer (LiteLLM from Module 2 video 6 on).

Module 1 called OpenAI directly. Video 6 routes every model call through LiteLLM so the provider is
just a string: completion(model="openai/gpt-4o-mini", ...). Swapping to "anthropic/..." or
"bedrock/..." is a config-only change, no code edit. The chat(messages) -> str contract is unchanged
from Module 1, so everything built on top of it (the loop, the graph) keeps working.
"""

from __future__ import annotations

from litellm import completion

from medassist.config import get_settings


def chat(messages: list[dict]) -> str:
    """Send a messages list to the model via LiteLLM and return the reply text.

    The model string comes from config.get_settings() (default openai/gpt-4o-mini). LiteLLM reads
    the provider API key from the environment (OPENAI_API_KEY for openai/...). Same signature and
    return type as the Module 1 chat().
    """
    settings = get_settings()
    response = completion(model=settings.model_id, messages=messages)
    return response.choices[0].message.content


def chat_with_tools(messages: list[dict], tools: list[dict]) -> dict:
    """Send messages plus tool schemas via LiteLLM; return the raw assistant message.

    Returns {"content": str, "tool_calls": [{"id","name","arguments"}, ...]} so the hand loop can
    detect and dispatch tool calls. LiteLLM keeps the OpenAI tool-calling shape across providers.
    """
    settings = get_settings()
    response = completion(model=settings.model_id, messages=messages, tools=tools)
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
