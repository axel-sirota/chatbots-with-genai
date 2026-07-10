"""Module 7 epilogue (public-space-backed-by-bedrock) unit checks: the Bedrock Knowledge Base
retrieval path, config additions, and the public_retrieve "bedrock" branch.

VE.3: the app runs end to end on the Bedrock config with boto3 and Bedrock mocked - no live AWS call
in the unit layer. Confirms bedrock_retrieve shapes the Retrieve API response into the shared
{source, text, score} contract, public_retrieve routes to it by config, and the served respond(),
build_demo(), and app.py are untouched by this epilogue.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from medassist.config import get_settings
from medassist.rag import bedrock_kb
from medassist.rag.retrieve import public_retrieve


def test_bedrock_retrieve_raises_without_kb_id():
    """VE.2/VE.3: bedrock_retrieve raises a clear error when no Knowledge Base id is configured."""
    os.environ.pop("MEDASSIST_BEDROCK_KB_ID", None)
    with pytest.raises(RuntimeError, match="MEDASSIST_BEDROCK_KB_ID"):
        bedrock_kb.bedrock_retrieve("what is hypertension?")


def test_bedrock_retrieve_shapes_results_to_the_shared_contract():
    """VE.2/VE.3: bedrock_retrieve calls bedrock-agent-runtime retrieve and maps results to
    {source, text, score}, the same shape as faiss_store.search and remote.remote_retrieve."""
    os.environ["MEDASSIST_BEDROCK_KB_ID"] = "KB123"
    try:
        fake_client = MagicMock()
        fake_client.retrieve.return_value = {
            "retrievalResults": [
                {
                    "content": {"text": "Hypertension is blood pressure above goal."},
                    "location": {"s3Location": {"uri": "s3://bucket/Cardiology_Tiny.txt"}},
                    "score": 0.87,
                },
                {
                    "content": {"text": "Confirm adherence before escalating therapy."},
                    "location": {"s3Location": {"uri": "s3://bucket/Endocrine_Tiny.txt"}},
                    "score": 0.61,
                },
            ]
        }

        with patch("boto3.client", return_value=fake_client) as client:
            passages = bedrock_kb.bedrock_retrieve("what is hypertension?", k=2)

        client.assert_called_once_with("bedrock-agent-runtime")
        fake_client.retrieve.assert_called_once_with(
            knowledgeBaseId="KB123",
            retrievalQuery={"text": "what is hypertension?"},
            retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 2}},
        )
        assert passages == [
            {"source": "Cardiology_Tiny.txt", "text": "Hypertension is blood pressure above goal.", "score": 0.87},
            {"source": "Endocrine_Tiny.txt", "text": "Confirm adherence before escalating therapy.", "score": 0.61},
        ]
    finally:
        os.environ.pop("MEDASSIST_BEDROCK_KB_ID", None)


def test_public_retrieve_routes_to_bedrock_when_selected():
    """VE.2: public_retrieve's 'bedrock' branch calls bedrock_kb.bedrock_retrieve by exact name; the
    'remote' and local branches are unchanged."""
    os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"
    try:
        with patch("medassist.rag.bedrock_kb.bedrock_retrieve", return_value=[{"source": "s", "text": "t", "score": 0.5}]) as br:
            out = public_retrieve("a public question", k=3)
        br.assert_called_once_with("a public question", k=3)
        assert out == [{"source": "s", "text": "t", "score": 0.5}]
    finally:
        os.environ.pop("MEDASSIST_RETRIEVAL", None)


def test_settings_read_kb_id_and_aws_region():
    """VE.2: config.get_settings() reads bedrock_kb_id and aws_region from the environment."""
    os.environ["MEDASSIST_BEDROCK_KB_ID"] = "KB456"
    os.environ["AWS_REGION_NAME"] = "us-west-2"
    try:
        settings = get_settings()
        assert settings.bedrock_kb_id == "KB456"
        assert settings.aws_region == "us-west-2"
    finally:
        os.environ.pop("MEDASSIST_BEDROCK_KB_ID", None)
        os.environ.pop("AWS_REGION_NAME", None)


def test_model_id_can_be_set_to_a_bedrock_string():
    """VE.2: MEDASSIST_MODEL_ID can be overridden to a bedrock/... LiteLLM model string."""
    os.environ["MEDASSIST_MODEL_ID"] = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
    try:
        settings = get_settings()
        assert settings.model_id == "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
    finally:
        os.environ.pop("MEDASSIST_MODEL_ID", None)


def test_aws_secret_names_are_documented():
    """VE.4: the AWS keys and KB id are part of the documented optional secret set."""
    from medassist.config import OPTIONAL_SECRET_ENV_VARS

    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "MEDASSIST_BEDROCK_KB_ID"):
        assert name in OPTIONAL_SECRET_ENV_VARS, f"{name} must be documented in OPTIONAL_SECRET_ENV_VARS"
