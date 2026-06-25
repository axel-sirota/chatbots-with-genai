"""medassist.llm.client - the model call layer (LiteLLM from Module 2 video 6 on).

Module 1 called OpenAI directly. Video 6 routes every model call through LiteLLM so the provider is
just a string: completion(model="openai/gpt-4o-mini", ...). Swapping to "anthropic/..." or
"bedrock/..." is a config-only change, no code edit. The chat(messages) -> str contract is unchanged
from Module 1, so everything built on top of it (the loop, the graph) keeps working.

Video 11: every model call now runs inside a `trace("model_call", ...)` span. The span records the
step latency automatically and we read tokens and cost off the LiteLLM response into its info. The
call behavior is unchanged; we only observe it. Read the spans with get_traces() after a run.
"""

from __future__ import annotations

import litellm
from litellm import completion

from medassist.config import get_settings
from medassist.observability.trace import trace


def _record_usage(span, response) -> None:
    """Pull token count and dollar cost off a LiteLLM response into the span's info.

    Both reads are best-effort: usage and cost are always available on a live call, but we never let
    a missing field break the model call, so each is guarded.
    """
    try:
        span.info["tokens"] = response.usage.total_tokens
    except Exception:
        pass
    try:
        span.info["cost"] = round(litellm.completion_cost(response), 6)
    except Exception:
        pass


def chat(messages: list[dict]) -> str:
    """Send a messages list to the model via LiteLLM and return the reply text.

    The model string comes from config.get_settings() (default openai/gpt-4o-mini). LiteLLM reads
    the provider API key from the environment (OPENAI_API_KEY for openai/...). Same signature and
    return type as the Module 1 chat(). Video 11 wraps the call in a model_call span.
    """
    settings = get_settings()
    with trace("model_call", model=settings.model_id) as span:
        response = completion(model=settings.model_id, messages=messages)
        _record_usage(span, response)
    return response.choices[0].message.content


def chat_with_tools(messages: list[dict], tools: list[dict]) -> dict:
    """Send messages plus tool schemas via LiteLLM; return the raw assistant message.

    Returns {"content": str, "tool_calls": [{"id","name","arguments"}, ...]} so the hand loop can
    detect and dispatch tool calls. LiteLLM keeps the OpenAI tool-calling shape across providers.
    Video 11 wraps the call in a model_call span.
    """
    settings = get_settings()
    with trace("model_call", model=settings.model_id) as span:
        response = completion(model=settings.model_id, messages=messages, tools=tools)
        _record_usage(span, response)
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
