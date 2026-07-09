"""medassist.rag.faiss_store - a local FAISS index over the medical corpus.

Video 3 (faiss-index). Embeddings let us measure meaning; FAISS lets us search millions of them fast.
We chunk each textbook, embed the chunks with the shared all-MiniLM-L6-v2 model, L2-normalize, and add
them to an IndexFlatIP. On unit-normalized vectors inner product equals cosine, so index.search
returns the cosine-nearest passages. This is the local retrieval brain the retrieve tool calls.

The corpus is read from the course repo assets/medical_textbooks/ (gitignored); raw text is never
copied into reference_app/. A tiny fixture corpus is used in tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import faiss
import numpy as np

from medassist.rag.embeddings import embed

# Passage chunking: split each textbook into line-bounded chunks of about this many characters.
CHUNK_CHARS = 800


def _default_corpus_dir() -> str:
    """Locate the shared MedQA corpus regardless of the current working directory.

    The corpus lives ONCE at the course repo root in assets/medical_textbooks/ (never copied into
    the app). Walk up from this file until we find that dir; fall back to the bare relative path.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    d = here
    for _ in range(8):
        candidate = os.path.join(d, "assets", "medical_textbooks")
        if os.path.isdir(candidate):
            return candidate
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return "assets/medical_textbooks"


DEFAULT_CORPUS_DIR = _default_corpus_dir()


@dataclass
class Index:
    """A built FAISS index plus the passages and their source ids, kept together."""

    faiss_index: faiss.Index
    passages: list[str]
    sources: list[str]


def _chunk(text: str) -> list[str]:
    """Split a document into rough fixed-size chunks on line boundaries."""
    chunks, buf = [], ""
    for line in text.splitlines():
        if len(buf) + len(line) + 1 > CHUNK_CHARS and buf:
            chunks.append(buf.strip())
            buf = ""
        buf += line + "\n"
    if buf.strip():
        chunks.append(buf.strip())
    return [c for c in chunks if c]


def build_index(corpus_dir: str = DEFAULT_CORPUS_DIR) -> Index:
    """Read every .txt in corpus_dir, embed its passages, and build a cosine FAISS index.

    Chunks are embedded with the shared 384-dim model (normalized), then added to an IndexFlatIP so
    inner product equals cosine. The corpus is read in place from assets/, never copied.
    """
    passages: list[str] = []
    sources: list[str] = []
    for name in sorted(os.listdir(corpus_dir)):
        if not name.endswith(".txt"):
            continue
        path = os.path.join(corpus_dir, name)
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for chunk in _chunk(fh.read()):
                passages.append(chunk)
                sources.append(name[:-4])  # textbook id without .txt

    vecs = embed(passages, normalize=True)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return Index(faiss_index=index, passages=passages, sources=sources)


def search(index: Index, query: str, k: int = 5) -> list[dict]:
    """Return at most k passages most semantically similar to query.

    Each result is {"source", "text", "score"}. The query vector is normalized the same way the
    passages were, then index.search returns the cosine-ranked neighbors.
    """
    q = embed([query], normalize=True)
    k = min(k, len(index.passages))
    if k == 0:
        return []
    scores, ids = index.faiss_index.search(q, k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        results.append(
            {
                "source": index.sources[idx],
                "text": index.passages[idx],
                "score": float(score),
            }
        )
    return results
