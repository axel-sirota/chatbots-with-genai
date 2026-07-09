"""medassist.tools.file_search - local semantic search over the medical corpus.

Video 6 (file-search) gives MedAssist a way to look things up in its own medical library: it embeds
the MedQA textbook passages with sentence-transformers and searches them with FAISS by meaning, not
keywords. This is the seed of RAG (Module 3 turns it into a real retrieval tool the agent uses).
Called directly in Module 1.

The corpus is read from the course repo assets/medical_textbooks/ (gitignored); the raw text is
never copied into reference_app/. The learner-facing load path is the HF mirror MedRAG/textbooks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Default location of the shared MedQA corpus, relative to the course repo root. file_search reads
# it in place and never copies it.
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

# The embedding model from the course manifest: 384-dim, small, fast.
EMBED_MODEL_ID = "all-MiniLM-L6-v2"

# Passage chunking: split each textbook into line-bounded chunks of about this many characters.
CHUNK_CHARS = 800

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model once (so importing this module does nothing heavy)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_ID)
    return _model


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

    Cosine similarity is done with an inner-product index over L2-normalized vectors
    (IndexFlatIP + faiss.normalize_L2), the standard FAISS cosine recipe.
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

    embeddings = _get_model().encode(passages, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return Index(faiss_index=index, passages=passages, sources=sources)


def file_search(query: str, k: int = 5, index: Index | None = None) -> list[dict]:
    """Return the k passages most semantically similar to query.

    Each result is {"source", "text", "score"}. If no prebuilt index is passed, one is built from
    the default corpus dir (convenient for a direct call; later modules build the index once).
    """
    if index is None:
        index = build_index()

    q = _get_model().encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q)
    k = min(k, len(index.passages))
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
