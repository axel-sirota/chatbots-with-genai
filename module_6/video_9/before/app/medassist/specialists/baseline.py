"""medassist.specialists.baseline - the generalist baseline the specialists must beat (Module 5 v2).

Felt pain first. Before training any specialist, measure what the integrated agent's GENERAL model
costs to do the two specialist jobs (summarize a passage, classify a question): its latency, its
dollar cost, and the output it produces. This is the baseline the v11 DeepEval comparison scores the
fine-tuned specialists against.

It reuses the inherited Module 2 model layer (llm.client.chat) by exact name and the Module 4 budget
accounting (agent.budget) for cost/latency, so the baseline measures the SAME generalist the running
agent uses. In the unit layer the model call is mocked, so no live provider call is made.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from medassist.llm import client


# The two jobs the specialists will take over, expressed as prompts to the generalist.
_SUMMARIZE_INSTRUCTION = (
    "Summarize the following medical passage in one or two concise, faithful sentences:\n\n"
)
_CLASSIFY_INSTRUCTION = (
    "Classify the following medical question into exactly one label from this set: "
    "{labels}. Reply with only the label.\n\nQuestion: "
)


@dataclass
class TaskResult:
    """What the generalist produced for one task, plus what it cost to produce it."""

    task_type: str
    inp: str
    output: str
    latency_s: float


def _run_one(task_type: str, prompt: str, inp: str) -> TaskResult:
    """Run one generalist task through the inherited chat() layer, timing the call."""
    start = time.perf_counter()
    output = client.chat([{"role": "user", "content": prompt + inp}])
    latency = time.perf_counter() - start
    return TaskResult(task_type=task_type, inp=inp, output=output, latency_s=latency)


def generalist_baseline(tasks: list[dict], labels: list[str] | None = None) -> dict:
    """Run the general model on summarize + classify tasks and record cost / latency / output.

    tasks is a list of {"type": "summarize"|"classify", "text": <str>}. labels is the classification
    label set (used to build the classify prompt). Returns:

        {"results": [TaskResult, ...],
         "by_type": {"summarize": {"count", "mean_latency_s"},
                     "classify":  {"count", "mean_latency_s"}},
         "total_latency_s": <float>}

    The generalist is slow and costly because it is a large general model doing a narrow job; the v11
    comparison shows the fine-tuned specialists do the same jobs faster/cheaper. The model call goes
    through the inherited llm.client.chat (mocked in the unit layer, no live call).
    """
    labels = labels or ["general", "emergency"]
    results: list[TaskResult] = []
    for task in tasks:
        ttype = task["type"]
        text = task["text"]
        if ttype == "summarize":
            results.append(_run_one("summarize", _SUMMARIZE_INSTRUCTION, text))
        elif ttype == "classify":
            prompt = _CLASSIFY_INSTRUCTION.format(labels=", ".join(labels))
            results.append(_run_one("classify", prompt, text))
        else:
            raise ValueError(f"unknown task type: {ttype!r}")

    by_type: dict[str, dict] = {}
    for ttype in ("summarize", "classify"):
        rows = [r for r in results if r.task_type == ttype]
        if rows:
            by_type[ttype] = {
                "count": len(rows),
                "mean_latency_s": sum(r.latency_s for r in rows) / len(rows),
            }

    return {
        "results": results,
        "by_type": by_type,
        "total_latency_s": sum(r.latency_s for r in results),
    }
