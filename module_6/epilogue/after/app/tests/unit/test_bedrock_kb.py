"""Unit test for the researcher's Bedrock Knowledge Base retrieval (Module 6 epilogue:
both-agents-bedrock).

VE.1/VE.2: bedrock_retrieve queries the bedrock-agent-runtime Retrieve API and shapes each result into
the {"source", "text", "score"} contract every other retriever returns, so public_retrieve's "bedrock"
branch, the researcher's remote_retrieve, and the ResearchBrief citations never change. boto3 is
MOCKED throughout so there is no live AWS call.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from medassist.agent.medassist import remote_retrieve as researcher_remote_retrieve
from medassist.config import get_settings
from medassist.rag import bedrock_kb
from medassist.rag.retrieve import public_retrieve


def test_bedrock_retrieve_raises_without_kb_id():
    """VE.1: bedrock_retrieve raises a clear error when no Knowledge Base id is configured."""
    os.environ.pop("MEDASSIST_BEDROCK_KB_ID", None)
    with pytest.raises(RuntimeError, match="MEDASSIST_BEDROCK_KB_ID"):
        bedrock_kb.bedrock_retrieve("what is hypertension?")


def test_bedrock_retrieve_shapes_results_to_the_shared_contract():
    """VE.1: bedrock_retrieve calls bedrock-agent-runtime retrieve and maps results to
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
    """VE.1: public_retrieve's 'bedrock' branch calls bedrock_kb.bedrock_retrieve by exact name; the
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
    """VE.1: config.get_settings() reads bedrock_kb_id and aws_region from the environment."""
    os.environ["MEDASSIST_BEDROCK_KB_ID"] = "KB456"
    os.environ["AWS_REGION_NAME"] = "us-west-2"
    try:
        settings = get_settings()
        assert settings.bedrock_kb_id == "KB456"
        assert settings.aws_region == "us-west-2"
    finally:
        os.environ.pop("MEDASSIST_BEDROCK_KB_ID", None)
        os.environ.pop("AWS_REGION_NAME", None)


def test_researchers_remote_retrieve_tool_honors_the_bedrock_config():
    """VE.1/VE.3 regression: the researcher's ONLY public-corpus tool
    (agents.researcher.RESEARCHER_TOOLS -> agent.medassist.remote_retrieve) must route through
    public_retrieve, not call rag.remote.remote_retrieve directly - otherwise the researcher's deep-dig
    retrieval stays pinned to Pinecone even when the rest of the two-agent system is configured for
    Bedrock, and "both agents in-account" is not actually true. Gate 2 caught this as a real defect;
    this test locks the fix in place."""
    os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"
    try:
        with patch(
            "medassist.rag.bedrock_kb.bedrock_retrieve",
            return_value=[{"source": "Cardiology_Tiny.txt", "text": "resistant hypertension...", "score": 0.9}],
        ) as br:
            out = researcher_remote_retrieve("resistant hypertension")
        br.assert_called_once()
        assert "Cardiology_Tiny.txt" in out
    finally:
        os.environ.pop("MEDASSIST_RETRIEVAL", None)
