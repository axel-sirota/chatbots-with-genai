"""Light unit test for the retrieve function and the agent tool (video 4: retrieve-tool).

retrieve() runs over the local FAISS index; the agent's retrieve tool formats the passages with their
source for citation. The index is set to a tiny fixture corpus so the test is offline. The agent test
mocks the compiled graph so no live model call happens (V4.4).
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

from medassist.agent import graph
from medassist.rag import faiss_store
from medassist.rag import retrieve as retrieve_mod

FIXTURE_CORPUS = os.path.join(os.path.dirname(__file__), "..", "fixtures", "corpus")


def test_retrieve_uses_local_index():
    """V4.1: retrieve returns the nearest passages with source + text + score."""
    retrieve_mod.set_index(faiss_store.build_index(FIXTURE_CORPUS))
    try:
        results = retrieve_mod.retrieve("normal resting heart rate", k=2)
        assert 1 <= len(results) <= 2
        assert results[0]["source"] == "Cardiology_Tiny"
        assert "score" in results[0]
    finally:
        retrieve_mod.set_index(None)


def test_agent_retrieve_tool_returns_cited_passages():
    """V4.2/V4.3: the agent's retrieve tool returns passages tagged with their source textbook so the
    answer can cite them; it replaces the keyword file_search in DEFAULT_TOOLS."""
    fake = [{"source": "Cardiology_Tiny", "text": "Normal resting heart rate is 60 to 100 bpm.", "score": 0.9}]
    with patch.object(retrieve_mod, "retrieve", return_value=fake):
        out = graph.retrieve("normal heart rate")
    assert "[Cardiology_Tiny]" in out
    assert "60 to 100" in out


def test_run_agent_answers_with_citation_via_retrieve():
    """V4.4: with the model mocked, the agent produces a final answer that includes a cited source."""
    fake_graph = MagicMock()
    fake_graph.invoke.return_value = {
        "messages": [MagicMock(content="A normal resting heart rate is 60 to 100 bpm [Cardiology_Tiny].")]
    }
    with patch.object(graph, "build_agent", return_value=fake_graph):
        out = graph.run_agent("what is a normal resting heart rate?")
    assert "Cardiology_Tiny" in out
