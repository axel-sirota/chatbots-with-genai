"""Light unit test for the embeddings layer (video 2: embeddings-similarity).

Real proof is exploring vectors in the notebook. This confirms the wiring: embed returns the right
shape and dtype, and cosine_sim ranks a related medical phrase above an unrelated one even with no
shared words. The model loads locally (no API call); the test is offline.
"""

from __future__ import annotations

from medassist.rag import embeddings


def test_embed_shape_and_dtype():
    """V2.1: embed returns a float32 array of shape (n, 384) for the MiniLM model."""
    vecs = embeddings.embed(["a fast heart rate", "blood pressure"])
    assert vecs.shape == (2, 384)
    assert vecs.dtype.name == "float32"


def test_cosine_ranks_related_above_unrelated():
    """V2.2/V2.3: meaning beats words - 'tachycardia' is closer to 'fast heart rate' than to a
    finance sentence, despite sharing no words with either."""
    query, related, unrelated = embeddings.embed(
        [
            "tachycardia",
            "the heart is beating very fast",
            "the quarterly tax return was filed on time",
        ]
    )
    sim_related = embeddings.cosine_sim(query, related)
    sim_unrelated = embeddings.cosine_sim(query, unrelated)
    assert sim_related > sim_unrelated
