"""Light unit test for the local FAISS store (video 3: faiss-index).

Real proof is searching the full MedQA corpus. This runs against the TINY fixture corpus so it is
fast and offline (the embedding model loads locally; no API). Confirms a query returns the expected
top passage, the k cap holds, and each result carries its source textbook id.
"""

from __future__ import annotations

import os

from medassist.rag import faiss_store

FIXTURE_CORPUS = os.path.join(os.path.dirname(__file__), "..", "fixtures", "corpus")


def test_build_index_and_search_top_passage():
    """V3.1/V3.2/V3.4: a heart-rate query returns the cardiology passage, with source + score, at
    most k results."""
    index = faiss_store.build_index(FIXTURE_CORPUS)
    results = faiss_store.search(index, "what is a normal resting heart rate", k=2)
    assert 1 <= len(results) <= 2
    top = results[0]
    assert "heart rate" in top["text"].lower()
    assert top["source"] == "Cardiology_Tiny"
    assert "score" in top


def test_default_corpus_dir_points_at_assets():
    """V3.3: the default corpus dir resolves to the shared assets/medical_textbooks/, not a copy
    inside reference_app/."""
    assert faiss_store.DEFAULT_CORPUS_DIR.replace("\\", "/").endswith("assets/medical_textbooks")
