"""Test for the grounding-first, cited-answer policy (Module 4 video 6: grounding-citation-policy).

Educational app: real proof is seeing citations in the UI. These confirm grounding_policy retrieves
first and cites, falls back to the web when retrieval is empty, and refuses when neither grounds the
answer. Retrieval and web are mocked (injected); no live calls.
"""

from __future__ import annotations

from medassist.agent import policy


def test_corpus_answerable_question_retrieves_and_cites():
    """V6.2: a corpus-answerable question is grounded in retrieval and carries source citations."""
    passages = [
        {"source": "Endocrine_Tiny.txt", "text": "Insulin lowers blood glucose.", "score": 0.9},
        {"source": "Endocrine_Tiny.txt", "text": "It is made in the pancreas.", "score": 0.8},
    ]
    ans = policy.grounding_policy(
        "What does insulin do?",
        retrieve_fn=lambda q: passages,
        web_fn=lambda q: (_ for _ in ()).throw(AssertionError("web must not be called")),
    )
    assert ans.grounded_by == "retrieval"
    assert ans.citations == ["Endocrine_Tiny.txt"]
    assert "Insulin" in ans.text


def test_current_events_question_falls_back_to_web():
    """V6.2: when retrieval is empty, the policy falls back to the web and cites the links."""
    web_hits = [{"title": "CDC flu update", "snippet": "This season's guidance...", "link": "https://cdc.gov/flu"}]
    ans = policy.grounding_policy(
        "What are the latest CDC flu recommendations this season?",
        retrieve_fn=lambda q: [],
        web_fn=lambda q: web_hits,
    )
    assert ans.grounded_by == "web"
    assert "https://cdc.gov/flu" in ans.citations
    assert "CDC flu update" in ans.text


def test_out_of_scope_question_is_refused():
    """V6.2: when neither retrieval nor web grounds the answer, the policy refuses with no citations."""
    ans = policy.grounding_policy(
        "What is the capital of France?",
        retrieve_fn=lambda q: [],
        web_fn=lambda q: [],
    )
    assert ans.grounded_by == "none"
    assert ans.citations == []
    assert "could not find" in ans.text.lower()
