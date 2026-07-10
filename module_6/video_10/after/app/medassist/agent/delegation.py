"""medassist.agent.delegation - when to delegate, and to which specialist (Module 5 v10).

Filling the slots (v9) is not enough: the agent must call each specialist only when it earns its keep.
A trivial greeting needs neither; a routing decision wants the CLASSIFIER; a long retrieved passage
wants the SUMMARIZER before the answer. delegation_policy(question, context) returns a small plan
saying which specialists to use, so neither is over-called.

It integrates with the Module 4 router (agent.routing.route_source) by exact name: when the plan calls
for classification, the classifier specialist is the classifier passed to route_source, so the
fine-tuned model assists routing instead of the heuristic; when absent, route_source falls back to the
heuristic and nothing breaks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from medassist.agent import routing

# A passage long enough to be worth condensing before it goes into the answer prompt.
_SUMMARIZE_MIN_CHARS = 400

# Short, self-contained utterances that need no specialist (greetings, thanks, trivial math).
_INLINE_CUES = ("hello", "hi", "thanks", "thank you", "good morning", "good evening")


@dataclass
class DelegationPlan:
    """The decision for one turn: which specialists to use and why.

    use_classify  -> tag/route the question with the classifier specialist first.
    use_summarize -> condense the retrieved context with the summarizer before answering.
    inline        -> handle directly, no specialist (trivial turn).
    source        -> the routed retrieval source when classification ran (else None).
    reasons       -> short human-readable notes for the trace / on-camera read.
    """

    use_classify: bool = False
    use_summarize: bool = False
    inline: bool = False
    source: str | None = None
    reasons: list[str] = field(default_factory=list)


def _is_trivial(question: str) -> bool:
    """A trivial, self-contained turn that needs no retrieval and no specialist."""
    q = question.strip().lower()
    if len(q) <= 12 and any(cue in q for cue in _INLINE_CUES):
        return True
    return any(q == cue or q.startswith(cue + " ") for cue in _INLINE_CUES) and len(q.split()) <= 4


def delegation_policy(
    question: str,
    context: str | list | None = None,
    classifier: Callable[[str], str] | None = None,
) -> DelegationPlan:
    """Decide which specialists this turn should use - classify, summarize, or inline.

    question is the user message. context is the retrieved passages so far (a string or a list of
    passage strings/dicts); a long context triggers summarization. classifier, if given, is the
    Module 5 classifier specialist used to route via routing.route_source.

    Rules (no over-calling):
      - a trivial, self-contained turn (greeting, thanks) -> inline, no specialist.
      - otherwise classify the question (to tag/route it); when a classifier is provided the routed
        source comes from routing.route_source(question, classifier=classifier).
      - when the retrieved context is long, summarize it before answering.
    """
    plan = DelegationPlan()

    if _is_trivial(question):
        plan.inline = True
        plan.reasons.append("trivial turn: no specialist needed")
        return plan

    # Non-trivial: classify to tag/route the question.
    plan.use_classify = True
    plan.source = routing.route_source(question, classifier=classifier)
    plan.reasons.append(f"classify to route -> {plan.source}")

    # Summarize only when there is enough retrieved context to be worth condensing.
    context_len = _context_length(context)
    if context_len >= _SUMMARIZE_MIN_CHARS:
        plan.use_summarize = True
        plan.reasons.append(f"summarize long context ({context_len} chars)")
    else:
        plan.reasons.append("context short: answer without summarizing")

    return plan


def _context_length(context: str | list | None) -> int:
    """Total character length of the retrieved context (string, or list of strings/passage dicts)."""
    if not context:
        return 0
    if isinstance(context, str):
        return len(context)
    total = 0
    for item in context:
        if isinstance(item, str):
            total += len(item)
        elif isinstance(item, dict):
            total += len(str(item.get("text", "")))
    return total
