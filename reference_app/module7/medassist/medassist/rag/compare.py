"""medassist.rag.compare - local FAISS vs remote Pinecone, head to head.

Video 7 (local-vs-remote). Once both retrievers exist, the natural question is which to use. This runs
the SAME query through the local FAISS index and the remote Pinecone store, times each, and lays the
trade-offs side by side: latency, cost, scale, privacy, quality. The rule of thumb falls out of the
table: private/small/offline -> local; large/shared/always-on public corpus -> remote.
"""

from __future__ import annotations

import time

from medassist.rag import remote
from medassist.rag import retrieve as retrieve_mod

# The fixed trade-off axes (the teaching table). Per query we add measured latency on top of these.
COMPARISON_AXES = {
    "latency": {
        "local": "fast, in-process, no network round trip",
        "remote": "network round trip per query (region-dependent)",
    },
    "cost": {
        "local": "free compute on the user's machine",
        "remote": "managed serverless billing per query and storage",
    },
    "scale": {
        "local": "limited by one machine's RAM; rebuilt each start",
        "remote": "scales to large shared corpora, always on",
    },
    "privacy": {
        "local": "data never leaves the machine (fits PII / uploads)",
        "remote": "data lives in the managed store (public corpus only)",
    },
    "quality": {
        "local": "same embedding model; quality matches for the indexed set",
        "remote": "same embedding model; quality matches at larger scale",
    },
}

RULE_OF_THUMB = (
    "Private, small, or offline data stays LOCAL (FAISS); a large, shared, always-on public corpus "
    "belongs REMOTE (Pinecone). Uploaded patient files are always local."
)


def _timed(fn, query: str, k: int) -> tuple[list[dict], float]:
    """Run a retriever, returning (results, elapsed_ms)."""
    start = time.perf_counter()
    results = fn(query, k=k)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return results, elapsed_ms


def compare_sources(query: str, k: int = 5) -> dict:
    """Run query through both retrievers and return both answers plus the per-axis comparison.

    Returns a dict with:
      - "query": the input query
      - "local":  {"passages": [...], "latency_ms": float}
      - "remote": {"passages": [...], "latency_ms": float}
      - "axes":   the fixed trade-off table (latency, cost, scale, privacy, quality)
      - "rule_of_thumb": the one-line guidance
    """
    local_passages, local_ms = _timed(retrieve_mod.retrieve, query, k)
    remote_passages, remote_ms = _timed(remote.remote_retrieve, query, k)

    return {
        "query": query,
        "local": {"passages": local_passages, "latency_ms": local_ms},
        "remote": {"passages": remote_passages, "latency_ms": remote_ms},
        "axes": COMPARISON_AXES,
        "rule_of_thumb": RULE_OF_THUMB,
    }
