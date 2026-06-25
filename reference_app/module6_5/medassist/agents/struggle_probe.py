"""medassist.agents.struggle_probe - the felt-pain measure for the two-agent split (Module 6 v2).

Before we split MedAssist into two agents, we make the problem VISIBLE. A research-heavy question run
through the single Module 5 agent loops many steps, grows the context window, and gets slow - the
single agent doing both conversation and deep research at once. deep_probe runs such a question through
the inherited integrated agent (medassist.agent.medassist.build_medassist) and records the step count,
the wall-clock latency, and how big the running context grew, so the cost of NOT splitting is a number,
not a feeling. The numbers motivate v3+ (peel the deep research off into a dedicated researcher).

The single agent is the inherited one (build_medassist), referenced by exact name. The model is mocked
in the unit layer so a scripted multi-step run reports a high step count and a growing context without
any live call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from medassist.agent import medassist as integrated_agent


@dataclass
class StruggleReport:
    """What the single agent cost on one deep question: steps, latency, context growth."""

    question: str
    steps: int = 0
    latency_s: float = 0.0
    context_chars: int = 0
    messages: int = 0
    notes: list[str] = field(default_factory=list)


def _context_size(messages: list) -> int:
    """Total character size of the running message context (the window the single agent carries)."""
    total = 0
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        total += len(str(content or ""))
    return total


def deep_probe(question: str, agent=None) -> dict:
    """Run a deep question through the SINGLE integrated agent and measure the struggle.

    agent is the integrated agent (defaults to build_medassist()); it is injected so the unit layer
    mocks it with a scripted multi-step run (no live call). Returns a dict with the step count, the
    wall-clock latency, and the final context size - the felt-pain numbers that motivate the split.

    The single agent does conversation AND deep research in one loop, so a research-heavy question
    drives many tool steps and a context window that grows step by step. Each is recorded here.
    """
    agent = agent if agent is not None else integrated_agent.build_medassist()

    start = time.perf_counter()
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    latency = time.perf_counter() - start

    messages = result.get("messages", []) if isinstance(result, dict) else []
    # Steps = every message after the initial user turn (each model/tool turn is one step).
    steps = max(len(messages) - 1, 0)
    report = StruggleReport(
        question=question,
        steps=steps,
        latency_s=latency,
        context_chars=_context_size(messages),
        messages=len(messages),
    )
    if steps >= 4:
        report.notes.append(f"single agent took {steps} steps on a deep question")
    if report.context_chars >= 1000:
        report.notes.append(f"context grew to {report.context_chars} chars in one turn")
    return {
        "question": report.question,
        "steps": report.steps,
        "latency_s": report.latency_s,
        "context_chars": report.context_chars,
        "messages": report.messages,
        "notes": report.notes,
    }
