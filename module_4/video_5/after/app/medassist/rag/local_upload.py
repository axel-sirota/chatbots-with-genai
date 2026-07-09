"""medassist.rag.local_upload - index files the user attaches in Gradio, locally only.

Video 6 (local-file-upload). A patient's own document is PII: it must never go to the remote Pinecone
store. So uploads are embedded and indexed in a LOCAL FAISS index that lives only in this process; the
public corpus and its remote store are untouched. The agent now has TWO retrieval tools: retrieve_local
(private uploads) and the public-corpus retriever, and routes between them.

build_index/search are reused from faiss_store (same cosine FAISS recipe), so an upload index is just
another local index over the uploaded passages.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import faiss

from medassist.rag import faiss_store
from medassist.rag.embeddings import embed

# The single in-process index over the user's uploaded files. None until the first upload.
_upload_index: faiss_store.Index | None = None


def _read_file(path: str) -> str:
    """Read a text file's contents (best-effort decode), returning '' if it cannot be read."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    except OSError:
        return ""


def index_upload(file_paths: list[str]) -> faiss_store.Index:
    """Chunk, embed, and locally index the uploaded files; cache the index in-process.

    Each chunk's source is the uploaded file's base name. Returns the built local FAISS index. The
    files are read from disk on this machine and never sent to the remote store.
    """
    global _upload_index
    passages: list[str] = []
    sources: list[str] = []
    for path in file_paths:
        name = os.path.basename(path)
        for chunk in faiss_store._chunk(_read_file(path)):
            passages.append(chunk)
            sources.append(name)

    if not passages:
        _upload_index = faiss_store.Index(faiss_index=faiss.IndexFlatIP(384), passages=[], sources=[])
        return _upload_index

    vecs = embed(passages, normalize=True)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    _upload_index = faiss_store.Index(faiss_index=index, passages=passages, sources=sources)
    return _upload_index


def has_uploads() -> bool:
    """True if any uploaded file has been indexed this session."""
    return _upload_index is not None and len(_upload_index.passages) > 0


def retrieve_local(query: str, k: int = 5) -> list[dict]:
    """Return up to k passages from the user's uploaded files (the private local index).

    Empty if nothing has been uploaded yet. Result shape matches the public retriever:
    {"source", "text", "score"}.
    """
    if not has_uploads():
        return []
    return faiss_store.search(_upload_index, query, k=k)


def reset_uploads() -> None:
    """Clear the in-process upload index (used between sessions and by tests)."""
    global _upload_index
    _upload_index = None
