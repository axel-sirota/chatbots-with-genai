"""Light unit test for the Bedrock Knowledge Base retrieval backend (epilogue: bedrock-kb).

No live AWS calls: boto3.client is mocked. Confirms bedrock_retrieve maps Retrieve API results to the
shared {"source", "text", "score"} passage contract, and that public_retrieve routes to it when
MEDASSIST_RETRIEVAL=bedrock.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.rag import bedrock_kb
from medassist.rag import retrieve as retrieve_mod


def test_bedrock_retrieve_maps_results_to_shared_contract(monkeypatch):
    """VE.1/VE.2: bedrock_retrieve calls bedrock-agent-runtime Retrieve and maps each result to
    {source, text, score}; no live AWS call (boto3.client mocked)."""
    monkeypatch.setenv("MEDASSIST_BEDROCK_KB_ID", "kb-123")
    fake_client = MagicMock()
    fake_client.retrieve.return_value = {
        "retrievalResults": [
            {
                "content": {"text": "Hypertension means persistently elevated blood pressure."},
                "location": {"s3Location": {"uri": "s3://medassist-corpus/textbooks/Cardiology.txt"}},
                "score": 0.91,
            }
        ]
    }
    with patch.object(bedrock_kb.boto3, "client", return_value=fake_client) as client_ctor:
        results = bedrock_kb.bedrock_retrieve("what is hypertension", k=3)

    assert results == [
        {"source": "Cardiology.txt", "text": "Hypertension means persistently elevated blood pressure.", "score": 0.91}
    ]
    client_ctor.assert_called_once_with("bedrock-agent-runtime", region_name="us-east-1")
    _, kwargs = fake_client.retrieve.call_args
    assert kwargs["knowledgeBaseId"] == "kb-123"
    assert kwargs["retrievalConfiguration"]["vectorSearchConfiguration"]["numberOfResults"] == 3


def test_bedrock_retrieve_requires_kb_id(monkeypatch):
    """VE.1: bedrock_retrieve raises a clear error when no Knowledge Base id is configured."""
    monkeypatch.delenv("MEDASSIST_BEDROCK_KB_ID", raising=False)
    try:
        bedrock_kb.bedrock_retrieve("what is hypertension")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "MEDASSIST_BEDROCK_KB_ID" in str(exc)


def test_config_routes_public_retrieve_to_bedrock(monkeypatch):
    """VE.2: with MEDASSIST_RETRIEVAL=bedrock, public_retrieve routes to bedrock_retrieve."""
    monkeypatch.setenv("MEDASSIST_RETRIEVAL", "bedrock")
    with patch("medassist.rag.bedrock_kb.bedrock_retrieve", return_value=[{"source": "x", "text": "y", "score": 1.0}]) as br:
        out = retrieve_mod.public_retrieve("q", k=2)
    br.assert_called_once()
    assert out[0]["source"] == "x"
