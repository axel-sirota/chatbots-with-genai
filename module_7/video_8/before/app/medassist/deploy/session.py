"""medassist.deploy.session - per-user session isolation for the public Space (Module 7 video 6).

A public Hugging Face Space is MANY users at once. Gradio runs one process, so any module-level global
is SHARED across every visitor. The inherited single-user app kept the user's uploaded files in a
module-level global (medassist.rag.local_upload._upload_index); on a multi-user Space that would mean
one stranger's uploaded document (potential PII) becoming visible to every other user through the
shared retrieve_local tool. That is unacceptable for a medical app.

This module fixes that for the deploy WITHOUT touching the bot's brain. Per-user data lives in a
gr.State value (a SessionUploads object) that Gradio scopes to one browser session, so it is never
shared. Uploads are embedded into a PER-SESSION FAISS index held inside that object; the shared public
corpus index (medassist.rag.faiss_store / retrieve.get_index) and the module-level upload global are
NEVER mutated by a stranger's upload. When the session ends, the per-session index is simply dropped.

The embedding + cosine-FAISS recipe is reused from the inherited faiss_store (build_index/search and
_chunk), so this is the same retrieval mechanic, just scoped to one session instead of a global.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import faiss

from medassist.rag import faiss_store
from medassist.rag.embeddings import embed

# Default queue concurrency for the public Space. MedAssist's per-turn work is dominated by remote API
# calls (the LLM via LiteLLM, web search), so it is I/O-bound: the Gradio docs recommend a higher
# default_concurrency_limit for API-bound apps. This is sized for the cpu-upgrade tier (video 5).
DEFAULT_CONCURRENCY_LIMIT = 8


@dataclass
class SessionUploads:
    """One user's private uploaded-file index, scoped to their Gradio session via gr.State.

    Lives only in this session's gr.State, never in a module global, so one user's uploads never leak
    to another. index is None until the user uploads something.
    """

    index: faiss_store.Index | None = None
    names: list[str] = field(default_factory=list)


def new_session() -> SessionUploads:
    """Create a fresh, empty per-session upload holder (the initial gr.State value)."""
    return SessionUploads()


def _read_file(path: str) -> str:
    """Read a text file best-effort, returning '' if it cannot be read."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    except OSError:
        return ""


def index_into_session(session: SessionUploads, file_paths: list[str]) -> SessionUploads:
    """Embed and index the uploaded files into THIS session's private index only.

    Builds a per-session cosine FAISS index over the uploaded passages using the same recipe as the
    shared store, and stores it on the session object. The shared public-corpus index and the
    module-level upload global are NOT touched, so a stranger's upload can never enter everyone's RAG.
    """
    passages: list[str] = []
    sources: list[str] = []
    for path in file_paths:
        name = os.path.basename(path)
        for chunk in faiss_store._chunk(_read_file(path)):
            passages.append(chunk)
            sources.append(name)

    if not passages:
        session.index = faiss_store.Index(faiss_index=faiss.IndexFlatIP(384), passages=[], sources=[])
        session.names = [os.path.basename(p) for p in file_paths]
        return session

    vecs = embed(passages, normalize=True)
    idx = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs)
    session.index = faiss_store.Index(faiss_index=idx, passages=passages, sources=sources)
    session.names = sorted({os.path.basename(p) for p in file_paths})
    return session


def session_retrieve_local(session: SessionUploads, query: str, k: int = 5) -> list[dict]:
    """Retrieve from THIS session's private upload index only (empty if nothing uploaded)."""
    if session is None or session.index is None or not session.index.passages:
        return []
    return faiss_store.search(session.index, query, k=k)
