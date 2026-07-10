"""medassist.llm.bedrock_client - the Bedrock Converse call layer.

Epilogue (bedrock-same-calls) points MedAssist's call layer at AWS Bedrock instead of OpenAI. It
exposes the SAME chat(messages) -> str contract as medassist.llm.client, so app.py can be pointed
at either provider by config (MEDASSIST_LLM_PROVIDER) with no other change to the chat loop.

Bedrock Converse takes the system prompt as a separate `system` parameter, not as a message with
role "system" - the conversation's messages must start with a user turn. This is the one shape
difference from the OpenAI Chat Completions format; chat() handles the conversion internally.
"""

from __future__ import annotations

import boto3

from medassist.config import get_settings


def chat(messages: list[dict]) -> str:
    """Send a messages list to Claude on Bedrock and return the reply text.

    messages is the same OpenAI-style {"role": ..., "content": ...} list medassist.llm.client.chat
    accepts. The system-role entry (if present) is pulled out and passed as Bedrock's separate
    `system` parameter; the remaining user/assistant turns are converted to Bedrock's content-block
    shape. The model id and AWS region come from config.get_settings(), not hardcoded literals.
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
