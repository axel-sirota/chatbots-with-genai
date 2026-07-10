"""medassist.config - runtime settings for the MedAssist app.

Module 1 reads the OpenAI model id and the API keys from the environment. Later modules extend
get_settings() with their own keys (LiteLLM provider, Pinecone, Langfuse, AWS, ...).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# The course manifest model id. Overridable via MEDASSIST_MODEL_ID for local experiments.
DEFAULT_MODEL_ID = "gpt-4o-mini"


# The epilogue's Bedrock model id, via the cross-region inference profile (the "us." prefix
# avoids a ValidationException about on-demand throughput that the bare base model id raises).
# Claude 3.5 Haiku reached end-of-life on Bedrock; Claude Haiku 4.5 is the current small/fast model.
DEFAULT_BEDROCK_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
DEFAULT_AWS_REGION = "us-east-1"


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings for MedAssist."""

    model_id: str
    openai_api_key: str | None
    serper_api_key: str | None
    llm_provider: str
    bedrock_model_id: str
    aws_region: str


def get_settings() -> Settings:
    """Read settings from the environment.

    The model id defaults to the course manifest model (gpt-4o-mini) and can be overridden with
    MEDASSIST_MODEL_ID. OPENAI_API_KEY and SERPER_API_KEY are read from the environment; they are
    allowed to be missing here (each caller raises a clear error when it actually needs one), so
    the package imports cleanly with no environment set.

    MEDASSIST_LLM_PROVIDER selects the call layer app.py uses: "openai" (default) or "bedrock" -
    the epilogue's config-only switch (DoD VE.2), no other change to the chat loop.
    """
    return Settings(
        model_id=os.environ.get("MEDASSIST_MODEL_ID", DEFAULT_MODEL_ID),
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
        serper_api_key=os.environ.get("SERPER_API_KEY"),
        llm_provider=os.environ.get("MEDASSIST_LLM_PROVIDER", "openai"),
        bedrock_model_id=os.environ.get("MEDASSIST_BEDROCK_MODEL_ID", DEFAULT_BEDROCK_MODEL_ID),
        aws_region=os.environ.get("AWS_REGION", DEFAULT_AWS_REGION),
    )
