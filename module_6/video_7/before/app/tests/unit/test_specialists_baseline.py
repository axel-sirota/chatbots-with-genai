"""Unit test for the generalist baseline (Module 5 v2: generalist-wrong-tool).

V2.1 / V2.2: the baseline runs both task types through the inherited generalist (llm.client.chat,
MOCKED here so there is no live call) and returns recorded per-task and per-type metrics.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist.specialists import baseline


def test_generalist_baseline_runs_both_task_types_and_records_metrics():
    """V2.1/V2.2: generalist_baseline runs summarize + classify and reports recorded metrics."""
    tasks = [
        {"type": "summarize", "text": "The patient has elevated blood pressure and headaches."},
        {"type": "classify", "text": "I have chest pain, what should I do?"},
    ]
    with patch.object(baseline.client, "chat", side_effect=["hypertension with headache", "emergency"]):
        report = baseline.generalist_baseline(tasks, labels=["general", "emergency"])

    assert len(report["results"]) == 2
    assert report["by_type"]["summarize"]["count"] == 1
    assert report["by_type"]["classify"]["count"] == 1
    # cost/latency are recorded as numbers for every type the generalist handled.
    assert report["total_latency_s"] >= 0.0
    assert report["by_type"]["summarize"]["mean_latency_s"] >= 0.0
    # the recorded outputs are the generalist's answers for each job.
    outputs = {r.task_type: r.output for r in report["results"]}
    assert outputs["summarize"] == "hypertension with headache"
    assert outputs["classify"] == "emergency"


def test_generalist_baseline_rejects_unknown_task_type():
    """An unknown task type is a clear error (the baseline only does summarize/classify)."""
    with patch.object(baseline.client, "chat", return_value="x"):
        try:
            baseline.generalist_baseline([{"type": "translate", "text": "hi"}])
            assert False, "expected ValueError for unknown task type"
        except ValueError:
            pass
