"""Light smoke test for file_search (video 6: file-search).

Educational app: real proof is searching the real MedQA corpus. This runs against a TINY fixture
corpus (not the 85MB set) so it is fast and offline (the embedding model loads locally; no API).
Confirms semantic match, the k cap, and source attribution.
"""

from __future__ import annotations

import os

from medassist.tools import file_search

FIXTURE_CORPUS = os.path.join(os.path.dirname(__file__), "..", "fixtures", "corpus")


def test_file_search_finds_relevant_passage():
    """A heart-rate query returns the cardiology passage, with source + at most k results."""
    index = file_search.build_index(FIXTURE_CORPUS)
    results = file_search.file_search("what is a normal heart rate", k=2, index=index)
    assert 1 <= len(results) <= 2
    top = results[0]
    assert "heart rate" in top["text"].lower()
    assert top["source"] == "Cardiology_Tiny"
    assert "score" in top
