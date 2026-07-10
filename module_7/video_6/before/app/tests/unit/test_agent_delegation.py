"""Unit test for the delegation policy (Module 5 v10: delegation-policy).

V10.1 / V10.2: delegation_policy decides classify / summarize / inline without over-calling either
specialist. A routing question classifies (and integrates with Module 4 route_source); a long-context
answer also summarizes; a trivial question is handled inline with no specialist.
"""

from __future__ import annotations

from medassist.agent import delegation


def test_routing_question_classifies():
    """V10.2: a normal medical question triggers classification and routes via route_source."""
    plan = delegation.delegation_policy("What are the symptoms of pneumonia?")
    assert plan.use_classify is True
    assert plan.inline is False
    assert plan.source in ("local", "remote", "web")


def test_classifier_specialist_assists_routing():
    """V10.1: a provided classifier specialist drives route_source (classifier-assisted routing)."""
    plan = delegation.delegation_policy(
        "Anything about my chest x-ray?", classifier=lambda q: "local"
    )
    assert plan.use_classify is True
    assert plan.source == "local"  # the classifier label wins over the heuristic


def test_long_context_answer_summarizes():
    """V10.2: a long retrieved context triggers summarization before answering."""
    long_context = "x" * 600
    plan = delegation.delegation_policy("How does insulin work?", context=long_context)
    assert plan.use_summarize is True
    # short context does NOT summarize (no over-call).
    plan_short = delegation.delegation_policy("How does insulin work?", context="brief note")
    assert plan_short.use_summarize is False


def test_trivial_question_handled_inline():
    """V10.2: a trivial, self-contained turn is handled inline with no specialist over-call."""
    plan = delegation.delegation_policy("hi")
    assert plan.inline is True
    assert plan.use_classify is False
    assert plan.use_summarize is False


def test_context_length_counts_passage_dicts():
    """V10.2: a list of passage dicts is measured by their text so long retrievals summarize."""
    passages = [{"text": "y" * 250}, {"text": "z" * 250}]
    plan = delegation.delegation_policy("explain hypertension", context=passages)
    assert plan.use_summarize is True
