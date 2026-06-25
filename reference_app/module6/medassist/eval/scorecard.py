"""medassist.eval.scorecard - compare the Module 1 chatbot vs the Module 2 agent.

Video 12 closes the module by scoring the improvement: a small probe set of questions, each answered
by the Module 1 bare chatbot (chat()) and by the Module 2 agent (run_agent), with a simple scorer.
The point is the visible delta - the agent can use tools (current web facts, the textbook library),
where the bare chatbot only knows its training data. The scorer here is deliberately simple (did the
answer arrive, and did the agent's answer reference a tool-style source); real metric work is
Module 3 (DeepEval).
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


@dataclass
class ScoreRow:
    """One probe scored on the Module 4 scorecard: the bare Module 1 baseline vs the finished agent."""

    question: str
    kind: str
    baseline_answer: str
    finished_answer: str
    agent_added_value: bool  # the finished agent answered AND the probe was one it should improve


def score_probes(baseline_fn, finished_fn, probes=None) -> list[ScoreRow]:
    """Run the full Module 4 probe set through the Module 1 baseline and the finished MedAssist.

    baseline_fn(question) -> str is the bare Module 1 chatbot (llm.client.chat over a one-shot
    messages list); finished_fn(question) -> str is the finished integrated agent (run_medassist).
    Both are injected so the unit layer mocks them (no live calls). For each probe it records both
    answers and flags agent_added_value where the finished agent answered a probe it was expected to
    improve (eval.probes marks these with agent_should_improve). The visible delta is the point:
    grounded/cited knowledge, current web facts, private-file answers, reliable refusals.
    """
    from medassist.eval.probes import PROBES as FULL_PROBES

    probes = probes if probes is not None else FULL_PROBES
    rows = []
    for probe in probes:
        baseline = baseline_fn(probe["q"])
        finished = finished_fn(probe["q"])
        added = bool(finished) and probe.get("agent_should_improve", False)
        rows.append(
            ScoreRow(
                question=probe["q"],
                kind=probe.get("kind", ""),
                baseline_answer=baseline,
                finished_answer=finished,
                agent_added_value=added,
            )
        )
    return rows


@dataclass
class TwoAgentRow:
    """One probe scored for the Module 6 two-agent scorecard against the single-agent baseline.

    kind          - "deep" or "simple".
    delegated     - did the two-agent chatbot actually delegate to the researcher on this probe.
    delegated_ok  - did the delegation decision match the probe's expectation (deep -> yes, simple -> no).
    single_answer - the Module 4 single-agent answer.
    two_agent_answer - the two-agent (chatbot + researcher) answer.
    """

    question: str
    kind: str
    delegated: bool
    delegated_ok: bool
    single_answer: str
    two_agent_answer: str


def score_two_agent(single_agent_fn, two_agent_fn, should_delegate_fn, probes=None) -> list[TwoAgentRow]:
    """Score the two-agent setup against the Module 4 single agent (Module 6 video 10).

    single_agent_fn(question) -> str is the Module 4 single agent (the baseline); two_agent_fn(question)
    -> str is the Module 6 chatbot+researcher; should_delegate_fn(question) -> bool is the delegation
    policy. All three are injected so the unit layer mocks them at the model boundary (no live calls).

    For each TWO_AGENT_PROBE it records both answers and whether the delegation decision matched the
    probe's expectation: deep questions should delegate (the researcher strengthens the answer), simple
    questions should NOT (so they are not slowed). The visible result is the deep-vs-simple comparison.
    """
    from medassist.eval.probes import TWO_AGENT_PROBES

    probes = probes if probes is not None else TWO_AGENT_PROBES
    rows = []
    for probe in probes:
        q = probe["q"]
        delegated = bool(should_delegate_fn(q))
        expected = probe.get("should_delegate", False)
        rows.append(
            TwoAgentRow(
                question=q,
                kind=probe.get("kind", ""),
                delegated=delegated,
                delegated_ok=(delegated == expected),
                single_answer=single_agent_fn(q),
                two_agent_answer=two_agent_fn(q),
            )
        )
    return rows
