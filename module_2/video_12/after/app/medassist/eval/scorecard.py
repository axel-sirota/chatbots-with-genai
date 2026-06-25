"""medassist.eval.scorecard - compare the Module 1 chatbot vs the Module 2 agent.

Video 12 closes the module by scoring the improvement: a small probe set of questions, each answered
by the Module 1 bare chatbot (chat()) and by the Module 2 agent (run_agent), with a simple scorer.
The point is the visible delta - the agent can use tools (current web facts, the textbook library),
where the bare chatbot only knows its training data. The scorer here is deliberately simple: it flags
agent_added_value when the agent produced an answer AND the probe was pre-marked as one that favors
tool use (needs_fresh_or_source). It does not inspect the answer text for a source; real metric work
is Module 3 (DeepEval).
"""

from __future__ import annotations

from dataclasses import dataclass

# A few probes. The "needs_fresh_or_source" ones favor the agent (it can search); the others both
# answer from general knowledge.
PROBES = [
    {"q": "What is a normal resting heart rate for adults?", "needs_fresh_or_source": False},
    {"q": "What are the current CDC flu vaccine recommendations this season?", "needs_fresh_or_source": True},
    {"q": "According to standard medical textbooks, what does insulin do?", "needs_fresh_or_source": True},
]


@dataclass
class ProbeResult:
    """One probe answered by both systems, with a simple comparison flag."""

    question: str
    module1_answer: str
    module2_answer: str
    agent_added_value: bool  # the agent answered AND the probe favored tool use


def score(chat_fn, agent_fn, probes=None) -> list[ProbeResult]:
    """Run each probe through the M1 chat function and the M2 agent function; return the comparison.

    chat_fn(question) -> str is the Module 1 chatbot; agent_fn(question) -> str is the Module 2 agent.
    Both are injected so the test can mock them (no live calls in the unit layer).
    """
    probes = probes if probes is not None else PROBES
    results = []
    for probe in probes:
        m1 = chat_fn(probe["q"])
        m2 = agent_fn(probe["q"])
        added = bool(m2) and probe["needs_fresh_or_source"]
        results.append(
            ProbeResult(
                question=probe["q"],
                module1_answer=m1,
                module2_answer=m2,
                agent_added_value=added,
            )
        )
    return results
