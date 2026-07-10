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

# Module 5 v9: where the trained LoRA specialist adapters live. No default dir (there is no shared
# default adapter); set via env once v4 / v7 have written a real adapter. run_medassist only fills
# the optional specialist slot when BOTH are set, so the app runs unchanged with neither configured.
DEFAULT_SUMMARIZER_ADAPTER_DIR = None
DEFAULT_CLASSIFIER_ADAPTER_DIR = None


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
    summarizer_adapter_dir: str | None
    classifier_adapter_dir: str | None


def get_settings() -> Settings:
    """Read settings from the environment.

    The model id defaults to the course manifest model (gpt-4o-mini) and can be overridden with
    MEDASSIST_MODEL_ID. OPENAI_API_KEY, SERPER_API_KEY, and PINECONE_API_KEY are read from the
    environment; they are allowed to be missing here (each caller raises a clear error when it
    actually needs one), so the package imports cleanly with no environment set. MEDASSIST_RETRIEVAL
    selects the public-corpus store ("local" or "remote"). MEDASSIST_SUMMARIZER_ADAPTER_DIR /
    MEDASSIST_CLASSIFIER_ADAPTER_DIR point at the saved LoRA adapters (v4 / v7); run_medassist fills
    the optional specialist slot only when both are set.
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
        summarizer_adapter_dir=os.environ.get(
            "MEDASSIST_SUMMARIZER_ADAPTER_DIR", DEFAULT_SUMMARIZER_ADAPTER_DIR
        ),
        classifier_adapter_dir=os.environ.get(
            "MEDASSIST_CLASSIFIER_ADAPTER_DIR", DEFAULT_CLASSIFIER_ADAPTER_DIR
        ),
    )
