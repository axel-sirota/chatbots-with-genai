"""medassist.rag.retrieve - the semantic retrieve function the agent calls.

Video 4 (retrieve-tool). This is the thin call the agent uses to ground its answers: retrieve(query)
returns the nearest corpus passages (source + text + score) from the local FAISS index. The index is
built once and cached, so repeated retrievals during a conversation are fast.

The agent wires this in place of the Module 1/2 keyword file_search (see agent/graph.py): answers are
now grounded in retrieved passages and can cite their source textbook.
"""

from __future__ import annotations

from medassist.config import get_settings
from medassist.rag import faiss_store

# The local index is built once on first retrieve and reused. None until built.
_index: faiss_store.Index | None = None


def get_index() -> faiss_store.Index:
    """Build (once) and return the local FAISS index over the default corpus."""
    global _index
    if _index is None:
        _index = faiss_store.build_index()
    return _index


def set_index(index: faiss_store.Index | None) -> None:
    """Override the cached index (used by tuning and by tests with a fixture corpus)."""
    global _index
    _index = index


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Return up to k passages most relevant to query from the local FAISS index.

    Each result is {"source", "text", "score"}. The index is built on first use and cached.
    """
    return faiss_store.search(get_index(), query, k=k)


def public_retrieve(query: str, k: int = 5) -> list[dict]:
    """Return public-corpus passages from whichever store config selects.

    config.retrieval_source == "remote" routes to the Pinecone + Haystack store (video 5);
    "bedrock" routes to a Bedrock Knowledge Base (Module 6 epilogue - the researcher's deep-dig
    retrieval stays in-account); anything else uses the local FAISS index. Same result shape in all
    three cases: {"source", "text", "score"}, so the researcher's remote_retrieve, the contract's
    citations, and the delegate_to_researcher handoff never change. Private uploads are never routed
    here (they always stay local, video 6).
    """
    source = get_settings().retrieval_source
    if source == "remote":
        # Imported lazily so the package imports without the Haystack/Pinecone stack on the path.
        from medassist.rag import remote

        return remote.remote_retrieve(query, k=k)
    if source == "bedrock":
        # Imported lazily so the package imports without boto3 on the path.
        from medassist.rag import bedrock_kb

        return bedrock_kb.bedrock_retrieve(query, k=k)
    return retrieve(query, k=k)
