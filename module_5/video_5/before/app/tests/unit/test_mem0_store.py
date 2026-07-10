"""Light smoke test for mem0 memory (video 7: mem0-memory).

Educational app: real proof is a cross-session recall in the running app. This confirms the
remember/recall wrappers call mem0 add/search correctly. mem0 is mocked - no vector store, no LLM.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.memory import mem0_store


def test_remember_calls_add():
    """V7.1: remember() stores the text for the user via mem0 add()."""
    fake = MagicMock()
    with patch.object(mem0_store, "_get_memory", return_value=fake):
        mem0_store.remember("user-1", "I am allergic to penicillin")
    fake.add.assert_called_once()
    _, kwargs = fake.add.call_args
    assert kwargs["user_id"] == "user-1"


def test_recall_returns_memory_strings():
    """V7.3: recall() returns the salient memory strings for the user."""
    fake = MagicMock()
    fake.search.return_value = {"results": [{"memory": "allergic to penicillin"}]}
    with patch.object(mem0_store, "_get_memory", return_value=fake):
        out = mem0_store.recall("user-1", "any allergies?")
    assert out == ["allergic to penicillin"]
    _, kwargs = fake.search.call_args
    assert kwargs["filters"] == {"user_id": "user-1"}
