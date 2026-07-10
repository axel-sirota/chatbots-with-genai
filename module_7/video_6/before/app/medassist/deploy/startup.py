"""medassist.deploy.startup - make MedAssist restart-safe on the ephemeral Space filesystem (v5).

A Hugging Face Space has a NON-persistent filesystem: it is wiped on every restart and rebuild, and
the old persistent-storage feature is gone (Storage Buckets / HF Mount are the new durable path). So
the deploy must NOT assume any file written at runtime survives a restart. MedAssist's local public
corpus index is a FAISS IndexFlatIP built IN MEMORY from the corpus text in assets/ (see
medassist.rag.faiss_store.build_index and medassist.rag.retrieve.get_index); there is no on-disk index
file to lose. ensure_index_ready makes that guarantee explicit and testable: call it on start and the
index is built (or rebuilt) from the corpus, regardless of whether any local index file exists.

If you prefer not to rebuild on every cold start, mount a Storage Bucket holding a prebuilt index and
load it instead; the contract here (an index is ready after ensure_index_ready) is the same either way.
The default, tested path is rebuild-on-start, which is correct for an ephemeral filesystem.
"""

from __future__ import annotations

from medassist.rag import retrieve


def ensure_index_ready() -> None:
    """Ensure the local FAISS index is built and cached, rebuilding it on a fresh (wiped) filesystem.

    On a Space the disk is wiped on restart, so this is called on start. It delegates to the inherited
    retrieve.get_index(), which builds the index in memory from the corpus on first use and caches it.
    Because the index is in memory (not a durable file), a wiped filesystem is harmless: the index is
    simply rebuilt from the corpus. Idempotent: calling it when the index already exists is a no-op.
    """
    retrieve.get_index()
