"""medassist.config - runtime settings for the MedAssist app.

Epilogue (bedrock-same-calls): the call layer now talks to AWS Bedrock instead of OpenAI, so
settings read the Bedrock model id and AWS region instead of an OpenAI key. Later modules extend
get_settings() with their own keys (LiteLLM provider, Pinecone, Langfuse, ...).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# The epilogue's Bedrock model id, via the cross-region inference profile (the "us." prefix
# avoids a ValidationException about on-demand throughput that the bare base model id raises).
# Claude 3.5 Haiku reached end-of-life on Bedrock; Claude Haiku 4.5 is the current small/fast model.
DEFAULT_BEDROCK_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
DEFAULT_AWS_REGION = "us-east-1"


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings for MedAssist."""

    serper_api_key: str | None
    bedrock_model_id: str
    aws_region: str


def get_settings() -> Settings:
    """Read settings from the environment.

    SERPER_API_KEY is read from the environment; it is allowed to be missing here (the caller
    raises a clear error when it actually needs it), so the package imports cleanly with no
    environment set. The Bedrock model id and AWS region default to the course manifest choices
    and can be overridden with MEDASSIST_BEDROCK_MODEL_ID / AWS_REGION.
    """
    return Settings(
        serper_api_key=os.environ.get("SERPER_API_KEY"),
        bedrock_model_id=os.environ.get("MEDASSIST_BEDROCK_MODEL_ID", DEFAULT_BEDROCK_MODEL_ID),
        aws_region=os.environ.get("AWS_REGION", DEFAULT_AWS_REGION),
    )
