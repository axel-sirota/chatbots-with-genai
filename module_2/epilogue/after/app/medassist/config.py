"""medassist.config - runtime settings for the MedAssist app.

Module 1 reads the OpenAI model id and the API keys from the environment. Later modules extend
get_settings() with their own keys (LiteLLM provider, Pinecone, Langfuse, AWS, ...).

Epilogue (bedrock-agent): running MedAssist on AWS Bedrock is a config-only change, no code edit.
Set MEDASSIST_MODEL_ID to a Bedrock cross-region inference profile id, for example
"bedrock/us.anthropic.claude-3-5-haiku-20241022-v1:0" (the "us." prefix is required, or Bedrock
raises a ValidationException about on-demand throughput). LiteLLM then reads AWS_ACCESS_KEY_ID,
AWS_SECRET_ACCESS_KEY, and AWS_REGION_NAME (not AWS_REGION) from the environment for the call; do
not set an api_key for Bedrock, it breaks the AWS credential chain. The agent path also needs the
langchain-aws package installed for create_react_agent to resolve the "bedrock:..." provider form
that agent.graph._model_string() converts this string into. DEFAULT_MODEL_ID stays the OpenAI
default so the main course track is unaffected; the operator opts into Bedrock via the environment
variable, not by editing this file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# The course manifest model, as a LiteLLM model string (provider-prefixed). Module 2 routes every
# call through LiteLLM, so swapping provider is just changing this string (openai/..., anthropic/...,
# bedrock/...). Overridable via MEDASSIST_MODEL_ID. (Module 1 used the bare "gpt-4o-mini" form.)
DEFAULT_MODEL_ID = "openai/gpt-4o-mini"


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
