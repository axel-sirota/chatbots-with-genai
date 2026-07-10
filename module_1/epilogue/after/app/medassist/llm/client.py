"""medassist.llm.client - the Bedrock call layer.

Epilogue (bedrock-same-calls): moving MedAssist from OpenAI to AWS Bedrock is a call-layer swap,
not a rewrite. chat(messages) -> str keeps the exact same name and signature; only the body
changes, from an OpenAI Chat Completions call to a Bedrock Converse call. The Gradio app, the
memory list, the persona, and web_search/file_search never knew which provider answered them, so
none of them change here.

Bedrock Converse takes the system prompt as a separate `system` parameter, not as a message with
role "system" - the conversation's messages must start with a user turn. That is the one shape
difference from the OpenAI Chat Completions format; chat() handles the conversion internally.

Notice the friction: we hand-edited this one function for the new provider. Module 2 fixes that
with LiteLLM, turning a provider swap into a one-line change instead of a rewrite.
"""

from __future__ import annotations

import boto3

from medassist.config import get_settings


def chat(messages: list[dict]) -> str:
    """Send a messages list to Claude on Bedrock and return the reply text.

    messages is a list of {"role": ..., "content": ...} dicts (the OpenAI chat format the rest of
    the app already builds). The system-role entry (if present) is pulled out and passed as
    Bedrock's separate `system` parameter; the remaining user/assistant turns are converted to
    Bedrock's content-block shape. The model id and AWS region come from config.get_settings(),
    not hardcoded literals, so the whole app retargets by config.
    """
    settings = get_settings()

    system_text = next(
        (m["content"] for m in messages if m["role"] == "system"),
        None,
    )
    converse_messages = [
        {"role": m["role"], "content": [{"text": m["content"]}]}
        for m in messages
        if m["role"] in ("user", "assistant")
    ]

    bedrock = boto3.client("bedrock-runtime", region_name=settings.aws_region)

    kwargs = {
        "modelId": settings.bedrock_model_id,
        "messages": converse_messages,
        "inferenceConfig": {"maxTokens": 512, "temperature": 0.3},
    }
    if system_text:
        kwargs["system"] = [{"text": system_text}]

    response = bedrock.converse(**kwargs)
    return response["output"]["message"]["content"][0]["text"]
