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
DEFAULT_MODEL_ID = "openai/gpt-4o-mini"

# Module 3: which store answers PUBLIC-corpus questions. "local" = the on-disk FAISS index;
# "remote" = the Pinecone + Haystack store. Private uploads always stay local regardless. The
# Pinecone index name and serverless region let the remote store be reproduced. Overridable via env.
DEFAULT_RETRIEVAL_SOURCE = "local"
DEFAULT_PINECONE_INDEX = "medassist-public"
DEFAULT_PINECONE_REGION = "us-east-1"
DEFAULT_PINECONE_CLOUD = "aws"

# Module 7 epilogue (public-space-backed-by-bedrock). "bedrock" is a third retrieval_source value,
# alongside "local" and "remote": public_retrieve routes to a Bedrock Knowledge Base in-account. No
# Knowledge Base id by default; the deployed Space sets MEDASSIST_BEDROCK_KB_ID as a Space Secret.
DEFAULT_KB_ID = None


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings for MedAssist."""

    model_id: str
    openai_api_key: str | None
    serper_api_key: str | None
    retrieval_source: str
    pinecone_api_key: str | None
    pinecone_index: str
    pinecone_region: str
    pinecone_cloud: str
    bedrock_kb_id: str | None
    aws_region: str | None


def get_settings() -> Settings:
    """Read settings from the environment.

    The model id defaults to the course manifest model (gpt-4o-mini) and can be overridden with
    MEDASSIST_MODEL_ID (a bedrock/... string points the model at Claude on Bedrock, epilogue).
    OPENAI_API_KEY, SERPER_API_KEY, and PINECONE_API_KEY are read from the environment; they are
    allowed to be missing here (each caller raises a clear error when it actually needs one), so the
    package imports cleanly with no environment set. MEDASSIST_RETRIEVAL selects the public-corpus
    store ("local", "remote", or "bedrock"). MEDASSIST_BEDROCK_KB_ID names the Bedrock Knowledge Base
    (epilogue); AWS_REGION_NAME is read here for symmetry with LiteLLM's own read of the same var.
    """
    return Settings(
        model_id=os.environ.get("MEDASSIST_MODEL_ID", DEFAULT_MODEL_ID),
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
        serper_api_key=os.environ.get("SERPER_API_KEY"),
        retrieval_source=os.environ.get("MEDASSIST_RETRIEVAL", DEFAULT_RETRIEVAL_SOURCE),
        pinecone_api_key=os.environ.get("PINECONE_API_KEY"),
        pinecone_index=os.environ.get("MEDASSIST_PINECONE_INDEX", DEFAULT_PINECONE_INDEX),
        pinecone_region=os.environ.get("MEDASSIST_PINECONE_REGION", DEFAULT_PINECONE_REGION),
        pinecone_cloud=os.environ.get("MEDASSIST_PINECONE_CLOUD", DEFAULT_PINECONE_CLOUD),
        bedrock_kb_id=os.environ.get("MEDASSIST_BEDROCK_KB_ID", DEFAULT_KB_ID),
        aws_region=os.environ.get("AWS_REGION_NAME"),
    )


# Module 7 video 4 (manage-secrets). Names of the secrets the deployed Space reads from the
# environment (set as Space Secrets, never committed). Keeping the list in one place lets a startup
# check confirm the secrets were injected and lets .env.example stay in sync.
# Module 7 epilogue: the scoped AWS keys the Bedrock-backed Space reads, added to the documented
# optional set so .env.example and the Space-Secrets checklist stay in sync.
REQUIRED_SECRET_ENV_VARS = ("OPENAI_API_KEY",)
OPTIONAL_SECRET_ENV_VARS = (
    "SERPER_API_KEY",
    "PINECONE_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "MEDASSIST_BEDROCK_KB_ID",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
)


def require_secret(name: str) -> str:
    """Return the value of a secret env var, raising a clear error if it is missing.

    Module 7 runs MedAssist on a public Space where secrets arrive as environment variables (the
    Space injects each Secret as an env var at runtime). Nothing is ever hardcoded in the repo. This
    helper turns "the OPENAI_API_KEY Secret was not set on the Space" into one obvious error instead of
    a deep, confusing provider failure. get_settings() still tolerates a missing key on import (so the
    package imports cleanly with no environment), and each caller decides whether it actually needs the
    key; this is the explicit "I need it now" gate the deploy uses.
    """
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Required secret {name} is not set. On a Hugging Face Space, add it under "
            f"Settings -> Secrets (not Variables); locally, set it in your .env. "
            f"No API key is ever hardcoded in the repo."
        )
    return value
