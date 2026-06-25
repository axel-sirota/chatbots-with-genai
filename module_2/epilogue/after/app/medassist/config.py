"""medassist.config - runtime settings for the MedAssist app.

Module 1 reads the OpenAI model id and the API keys from the environment. Later modules extend
get_settings() with their own keys (LiteLLM provider, Pinecone, Langfuse, AWS, ...).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# The course manifest model, as a LiteLLM model string (provider-prefixed). Module 2 routes every
# call through LiteLLM, so swapping provider is just changing this string (openai/..., anthropic/...,
# bedrock/...). Overridable via MEDASSIST_MODEL_ID. (Module 1 used the bare "gpt-4o-mini" form.)
#
# EPILOGUE (Bedrock): the default is now a Claude model on AWS Bedrock, so every model call in the
# whole agent runs inside our own AWS account. This is the ONLY change the epilogue makes; no function
# body is rewritten, because every call already goes through LiteLLM (chat -> litellm.completion) and
# the agent reads this string via _model_string(). Operators who still want OpenAI just set
# MEDASSIST_MODEL_ID=openai/gpt-4o-mini in the environment.
#
# The Bedrock string is a cross-region inference profile id (the "us." prefix). The bare base model id
# would raise a ValidationException about on-demand throughput. The Bedrock path also requires:
#   - AWS creds in the environment that LiteLLM reads: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY,
#     AWS_REGION_NAME (note: AWS_REGION_NAME, not AWS_REGION). Do NOT set api_key for Bedrock; it
#     breaks the AWS credential chain.
#   - the langchain-aws package available for the LangGraph agent path (the bedrock / bedrock_converse
#     provider that create_react_agent resolves the model string into).
# Subtlety: _model_string() turns "bedrock/..." into "bedrock:...", which selects LangChain's
# ChatBedrock; set the config string to "bedrock_converse/..." to use the newer ChatBedrockConverse.
# Both support Anthropic tool calling, so the react agent runs unchanged either way.
DEFAULT_MODEL_ID = "bedrock/us.anthropic.claude-3-5-haiku-20241022-v1:0"


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings for MedAssist."""

    model_id: str
    openai_api_key: str | None
    serper_api_key: str | None


def get_settings() -> Settings:
    """Read settings from the environment.

    The model id defaults to the course manifest model (gpt-4o-mini) and can be overridden with
    MEDASSIST_MODEL_ID. OPENAI_API_KEY and SERPER_API_KEY are read from the environment; they are
    allowed to be missing here (each caller raises a clear error when it actually needs one), so
    the package imports cleanly with no environment set.
    """
    return Settings(
        model_id=os.environ.get("MEDASSIST_MODEL_ID", DEFAULT_MODEL_ID),
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
        serper_api_key=os.environ.get("SERPER_API_KEY"),
    )
