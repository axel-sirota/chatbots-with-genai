"""medassist.rag.embeddings - text as vectors, similarity by meaning.

Video 2 (embeddings-similarity). A keyword search matches words; an embedding search matches meaning.
sentence-transformers maps a sentence to a 384-dim vector so that "fast heart rate" and "tachycardia"
land close together even though they share no words. cosine_sim then scores how close two meanings are.

The model from the course manifest is all-MiniLM-L6-v2 (384-dim, small, fast), the same one the local
FAISS store and the Haystack embedders use, so every vector in MedAssist lives in one shared space.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

# The shared embedding model id (384-dim). Same model everywhere in the RAG layer so dimensions match.
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model once, so importing this module does nothing heavy."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_ID)
    return _model


def embed(texts: list[str], normalize: bool = True) -> np.ndarray:
    """Embed a list of texts into a float32 array of shape (len(texts), 384).

    With normalize=True the vectors are L2-normalized, so the dot product of any two equals their
    cosine similarity (the recipe the FAISS IndexFlatIP store relies on). Pass normalize=False to get
    raw vectors.
    """
    vecs = _get_model().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return vecs.astype("float32")


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors.

    Related phrases score higher than unrelated ones even with no shared words. If the inputs are
    already L2-normalized this is simply the dot product; we normalize defensively so the function is
    correct for raw vectors too.
    """
    a = np.asarray(a, dtype="float32").ravel()
    b = np.asarray(b, dtype="float32").ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
