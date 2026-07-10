"""Unit test for the Bedrock Knowledge Base retrieval (Module 4 epilogue: whole-medassist-bedrock).

No live Bedrock calls: boto3's bedrock-agent-runtime client is mocked. Confirms bedrock_retrieve
maps the Retrieve API response to MedAssist's {"source", "text", "score"} contract, that it reads
the Knowledge Base id from config, and that config routes public_retrieve to it when
MEDASSIST_RETRIEVAL=bedrock.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.rag import bedrock_kb
from medassist.rag import retrieve as retrieve_mod


def _fake_retrieve_response():
    return {
        "retrievalResults": [
            {
                "content": {"text": "Insulin lowers blood glucose."},
                "location": {"s3Location": {"uri": "s3://medassist-corpus/Endocrine_Tiny.txt"}},
                "score": 0.91,
            }
        ]
    }


def test_bedrock_retrieve_maps_response_to_passage_contract(monkeypatch):
    """VE.2: bedrock_retrieve calls the Retrieve API (boto3 mocked) and maps results to
    {source, text, score}, the same shape every other public-corpus backend returns."""
    monkeypatch.setenv("MEDASSIST_BEDROCK_KB_ID", "KB123")
    fake_client = MagicMock()
    fake_client.retrieve.return_value = _fake_retrieve_response()
    with patch.object(bedrock_kb.boto3, "client", return_value=fake_client) as make_client:
        results = bedrock_kb.bedrock_retrieve("what does insulin do", k=3)

    make_client.assert_called_once_with("bedrock-agent-runtime")
    fake_client.retrieve.assert_called_once_with(
        knowledgeBaseId="KB123",
        retrievalQuery={"text": "what does insulin do"},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 3}},
    )
    assert results == [{"source": "Endocrine_Tiny.txt", "text": "Insulin lowers blood glucose.", "score": 0.91}]


def test_bedrock_retrieve_requires_kb_id(monkeypatch):
    """VE.1: with no MEDASSIST_BEDROCK_KB_ID set, bedrock_retrieve raises a clear error instead of
    calling AWS with an empty id."""
    monkeypatch.delenv("MEDASSIST_BEDROCK_KB_ID", raising=False)
    try:
        bedrock_kb.bedrock_retrieve("q")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "MEDASSIST_BEDROCK_KB_ID" in str(exc)


def test_config_routes_public_retrieve_to_bedrock(monkeypatch):
    """VE.1: with MEDASSIST_RETRIEVAL=bedrock, public_retrieve routes to bedrock_kb.bedrock_retrieve;
    the graph, tools, and every other backend are untouched by this branch."""
    monkeypatch.setenv("MEDASSIST_RETRIEVAL", "bedrock")
    with patch(
        "medassist.rag.bedrock_kb.bedrock_retrieve",
        return_value=[{"source": "x", "text": "y", "score": 1.0}],
    ) as br:
        out = retrieve_mod.public_retrieve("q", k=2)
    br.assert_called_once_with("q", k=2)
    assert out[0]["source"] == "x"


def test_config_still_defaults_to_local_when_bedrock_not_selected(monkeypatch):
    """VE.1: the new bedrock branch does not change the default local routing (no regression)."""
    monkeypatch.delenv("MEDASSIST_RETRIEVAL", raising=False)
    with patch.object(retrieve_mod, "retrieve", return_value=[{"source": "local", "text": "t", "score": 0.5}]) as loc:
        out = retrieve_mod.public_retrieve("q")
    loc.assert_called_once()
    assert out[0]["source"] == "local"
