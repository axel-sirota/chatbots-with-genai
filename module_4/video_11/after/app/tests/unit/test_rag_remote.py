"""Light unit test for the remote Pinecone + Haystack RAG (video 5: remote-pinecone-haystack).

No live Pinecone calls: the document store and the Haystack pipeline are mocked. Confirms the query
pipeline shape returns fixture passages, and that config routes public retrieval to the remote store
when MEDASSIST_RETRIEVAL=remote.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from haystack import Document

from medassist.rag import remote
from medassist.rag import retrieve as retrieve_mod


def test_remote_retrieve_returns_fixture_passages():
    """V5.2/V5.4: remote_retrieve runs the query pipeline and maps documents to the result shape;
    the document store and pipeline are mocked, so there is no live Pinecone call."""
    fake_docs = [Document(content="Insulin lowers blood glucose.", meta={"source": "Endocrine"}, score=0.88)]
    fake_pipe = MagicMock()
    fake_pipe.run.return_value = {"retriever": {"documents": fake_docs}}
    with patch.object(remote, "build_query_pipeline", return_value=fake_pipe):
        results = remote.remote_retrieve("what does insulin do", k=3, document_store=MagicMock())
    assert results == [{"source": "Endocrine", "text": "Insulin lowers blood glucose.", "score": 0.88}]
    # top_k is passed through to the retriever
    _, kwargs = fake_pipe.run.call_args
    assert fake_pipe.run.call_args[0][0]["retriever"]["top_k"] == 3


def test_build_document_store_uses_cosine_384_serverless():
    """V5.1: the Pinecone store is built cosine, 384-dim, serverless, from config (constructor
    mocked, no network)."""
    with patch.object(remote, "PineconeDocumentStore") as PDS:
        remote.build_document_store()
    _, kwargs = PDS.call_args
    assert kwargs["metric"] == "cosine"
    assert kwargs["dimension"] == 384
    assert "serverless" in kwargs["spec"]


def test_config_routes_public_retrieve_to_remote(monkeypatch):
    """V5.3: with MEDASSIST_RETRIEVAL=remote, public_retrieve routes to the remote store."""
    monkeypatch.setenv("MEDASSIST_RETRIEVAL", "remote")
    with patch("medassist.rag.remote.remote_retrieve", return_value=[{"source": "x", "text": "y", "score": 1.0}]) as rr:
        out = retrieve_mod.public_retrieve("q", k=2)
    rr.assert_called_once()
    assert out[0]["source"] == "x"


def test_config_routes_public_retrieve_to_local_by_default(monkeypatch):
    """V5.3: default config keeps public_retrieve on the local FAISS index."""
    monkeypatch.delenv("MEDASSIST_RETRIEVAL", raising=False)
    with patch.object(retrieve_mod, "retrieve", return_value=[{"source": "local", "text": "t", "score": 0.5}]) as loc:
        out = retrieve_mod.public_retrieve("q")
    loc.assert_called_once()
    assert out[0]["source"] == "local"
