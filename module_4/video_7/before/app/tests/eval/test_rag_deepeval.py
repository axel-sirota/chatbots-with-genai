"""DeepEval RAG-quality test (video 8: deepeval-eval) [AUTOMATED TEST VIDEO].

This is a MEASURED test, not a manual Gradio check. It scores the RAG fixture cases on the DeepEval
RAG metrics and asserts each meets its threshold. The judge model is STUBBED so the unit layer makes
no live provider call: build_metrics is replaced with deterministic fake metrics whose .measure sets a
score from how well the answer overlaps its retrieval context. This keeps the DeepEval API surface
(LLMTestCase, metric.measure, .score, .is_successful, evaluate) exercised, fully offline.

In real use (on camera, with a key set) the same code runs with a real judge model passed via model=,
producing genuine faithfulness/relevancy/precision/recall scores.
"""

from __future__ import annotations

from unittest.mock import patch

from deepeval.test_case import LLMTestCase

from medassist.rag import eval as rag_eval
from tests.eval.cases import EVAL_CASES

METRIC_NAMES = [
    "FaithfulnessMetric",
    "AnswerRelevancyMetric",
    "ContextualPrecisionMetric",
    "ContextualRecallMetric",
]


class _FakeMetricBase:
    """A deterministic stand-in for a DeepEval metric (no live judge).

    Scores a test case by token overlap between the answer and its retrieval context, so a grounded
    answer scores high and an ungrounded one scores low. Mirrors the metric API the code uses:
    measure(tc), .score, .reason, .is_successful(). One subclass per metric name so the report keys
    (type(metric).__name__) match the real metric names.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.score = 0.0
        self.reason = ""

    def measure(self, tc: LLMTestCase) -> float:
        context = " ".join(tc.retrieval_context or []).lower()
        answer_tokens = [t for t in tc.actual_output.lower().split() if len(t) > 3]
        if not answer_tokens:
            self.score = 0.0
        else:
            hits = sum(1 for t in answer_tokens if t in context)
            self.score = hits / len(answer_tokens)
        self.reason = f"{type(self).__name__}: {self.score:.2f} token overlap with context"
        return self.score

    def is_successful(self) -> bool:
        return self.score >= self.threshold


# One concrete subclass per metric name so type(metric).__name__ matches the real metrics.
_FAKE_METRIC_CLASSES = {name: type(name, (_FakeMetricBase,), {}) for name in METRIC_NAMES}


def _fake_build_metrics(model, threshold: float = 0.5):
    return [_FAKE_METRIC_CLASSES[name](threshold) for name in METRIC_NAMES]


def test_run_eval_reports_all_metrics_per_question():
    """V8.1/V8.4: run_eval scores every fixture case on all four RAG metrics; the report records a
    per-question, per-metric score."""
    with patch.object(rag_eval, "build_metrics", _fake_build_metrics):
        report = rag_eval.run_eval(EVAL_CASES, model="stub-judge", threshold=0.5)

    assert len(report.rows) == len(EVAL_CASES)
    for row in report.rows:
        for name in METRIC_NAMES:
            assert name in row["scores"]
            assert 0.0 <= row["scores"][name] <= 1.0


def test_grounded_answers_pass_each_metric_threshold():
    """V8.3: each grounded fixture answer meets the metric threshold (asserted offline via the stub
    judge), proving the RAG cases are faithful to their retrieved context."""
    with patch.object(rag_eval, "build_metrics", _fake_build_metrics):
        report = rag_eval.run_eval(EVAL_CASES, model="stub-judge", threshold=0.5)

    for name in METRIC_NAMES:
        assert report.mean(name) >= 0.5, f"{name} mean below threshold: {report.mean(name)}"
    for row in report.rows:
        assert all(row["passed"].values()), f"a metric failed for: {row['question']}"
