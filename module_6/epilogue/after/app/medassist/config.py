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
# "remote" = the Pinecone + Haystack store; "bedrock" = a Bedrock Knowledge Base (Module 6 epilogue).
# Private uploads always stay local regardless. The Pinecone index name and serverless region let the
# remote store be reproduced. Overridable via env.
DEFAULT_RETRIEVAL_SOURCE = "local"
DEFAULT_PINECONE_INDEX = "medassist-public"
DEFAULT_PINECONE_REGION = "us-east-1"
DEFAULT_PINECONE_CLOUD = "aws"

# Module 6 epilogue (both-agents-bedrock): the Bedrock Knowledge Base id the researcher's
# public-corpus retrieval queries when retrieval_source == "bedrock", plus the AWS Region both
# LiteLLM (AWS_REGION_NAME) and boto3 (AWS_DEFAULT_REGION) resolve to for the in-account path.
DEFAULT_KB_ID = None
DEFAULT_AWS_REGION = "us-east-1"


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
    aws_region: str


def get_settings() -> Settings:
    """Read settings from the environment.

    The model id defaults to the course manifest model (gpt-4o-mini) and can be overridden with
    MEDASSIST_MODEL_ID (including a bedrock/... string, which both the chatbot and the researcher
    read through agent.graph._model_string() - Module 6 epilogue). OPENAI_API_KEY, SERPER_API_KEY,
    and PINECONE_API_KEY are read from the environment; they are allowed to be missing here (each
    caller raises a clear error when it actually needs one), so the package imports cleanly with no
    environment set. MEDASSIST_RETRIEVAL selects the public-corpus store ("local", "remote", or
    "bedrock"). MEDASSIST_BEDROCK_KB_ID is the Knowledge Base id for the "bedrock" retrieval branch.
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
        aws_region=os.environ.get("AWS_REGION_NAME", DEFAULT_AWS_REGION),
    )
