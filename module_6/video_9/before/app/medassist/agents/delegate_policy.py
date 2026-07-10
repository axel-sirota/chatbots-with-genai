"""medassist.agents.delegate_policy - when the chatbot should delegate to the researcher (M6 v6).

Delegation is not free: spinning up the researcher costs steps, latency, and tokens. A quick,
well-known question (a definition, a normal range, a greeting) should be answered DIRECTLY by the
chatbot; only an open-ended, deep, or current-evidence question should go to the researcher. should_
delegate is the trigger the chatbot checks BEFORE invoking delegate_to_researcher (v6.2), so simple
chats are not slowed.

The policy is a lightweight heuristic (no model call): trivial/greeting turns never delegate; short
factual lookups answer direct; questions that signal a deep dig (latest/current guidance, compare/
evidence, why/how-best, multi-part) delegate. It mirrors the inherited delegation._is_trivial style so
the two policies read consistently. The chatbot still owns the final call; this only gates it.

_is_trivial matches a cue only at a word boundary (an exact match or a cue followed by a space), not
as a bare substring: a substring check would misclassify short medical phrases like "chills" or "high
fever" as trivial just because they contain "hi", silently answering them direct instead of delegating
when warranted.
"""

from __future__ import annotations

# Trivial, self-contained turns that never need the researcher (greetings, thanks).
_TRIVIAL_CUES = ("hello", "hi", "thanks", "thank you", "good morning", "good evening")

# Phrases that signal a DEEP dig worth the researcher: current evidence, comparison, open-ended depth.
_DEEP_CUES = (
    "latest",
    "current",
    "recent",
    "this season",
    "guideline",
    "guidelines",
    "guidance",
    "evidence",
    "studies",
    "study",
    "research",
    "compare",
    "versus",
    " vs ",
    "trade-off",
    "tradeoff",
    "pros and cons",
    "best approach",
    "how should",
    "what is the best",
    "conflicting",
    "controversial",
    "outbreak",
    "recall",
)

# A question long enough to likely be multi-part / open-ended (a soft signal toward delegation).
_LONG_QUESTION_WORDS = 25


def _is_trivial(question: str) -> bool:
    """A trivial, self-contained turn (greeting, thanks) that never needs the researcher."""
    q = question.strip().lower()
    return any(q == cue or q.startswith(cue + " ") for cue in _TRIVIAL_CUES) and len(q.split()) <= 4


def should_delegate(question: str, context: str | list | None = None) -> bool:
    """Decide whether this turn should delegate to the researcher (True) or be answered direct (False).

    question is the user message; context is any conversation context (unused by the heuristic today,
    accepted for the contract and future tuning). Returns True for deep / current / open-ended
    questions and False for trivial turns and quick factual lookups, so the chatbot only pays for the
    researcher when the question earns it.
    """
    q = (question or "").strip().lower()
    if not q:
        return False
    if _is_trivial(q):
        return False

    if any(cue in q for cue in _DEEP_CUES):
        return True

    # Long, open-ended questions tend to need a multi-source dig even without an explicit deep cue.
    if len(q.split()) >= _LONG_QUESTION_WORDS:
        return True

    # Otherwise it is a quick, well-known lookup: the chatbot answers directly.
    return False
