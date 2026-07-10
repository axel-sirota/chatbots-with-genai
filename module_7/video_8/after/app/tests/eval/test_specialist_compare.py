"""DeepEval specialist-vs-generalist comparison test (Module 5 v11) [AUTOMATED TEST VIDEO].

V11.1 / V11.2 / V11.3: this is the MEASURED proof the specialists earned their place. It reuses the
Module 3 DeepEval setup (rag.eval.run_eval) to score the specialist-backed answers against the
generalist on quality (the RAG metrics) and on cost. The judge is STUBBED (the same deterministic
token-overlap stand-in as the Module 3/4 DeepEval test) so the unit layer makes NO live provider call.

The fixture cases (tests/eval/specialist_cases.py) give the specialist faithful, grounded answers and
the generalist looser ones, so the comparison's verdict is the specialist wins on quality AND on cost.
"""

from __future__ import annotations

from unittest.mock import patch

from deepeval.test_case import LLMTestCase

from medassist.rag import eval as rag_eval
from medassist.specialists import compare_eval
from tests.eval.specialist_cases import SPECIALIST_CASES

METRIC_NAMES = [
    "FaithfulnessMetric",
    "AnswerRelevancyMetric",
    "ContextualPrecisionMetric",
    "ContextualRecallMetric",
]


class _FakeMetricBase:
    """Deterministic stand-in for a DeepEval metric: score = token overlap of answer with context.

    A grounded (specialist) answer overlaps its context and scores high; a drifting (generalist)
    answer overlaps less and scores low. Mirrors the metric API run_eval uses (measure, .score,
    .is_successful), fully offline.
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
        self.reason = f"{type(self).__name__}: {self.score:.2f}"
        return self.score

    def is_successful(self) -> bool:
        return self.score >= self.threshold


_FAKE_METRIC_CLASSES = {name: type(name, (_FakeMetricBase,), {}) for name in METRIC_NAMES}


def _fake_build_metrics(model, threshold: float = 0.5):
    return [_FAKE_METRIC_CLASSES[name](threshold) for name in METRIC_NAMES]


def test_compare_reports_quality_and_cost_for_both_sides():
    """V11.1/V11.2: the comparison reports per-metric means and a total cost for each side."""
    with patch.object(rag_eval, "build_metrics", _fake_build_metrics):
        report = compare_eval.compare_specialists(SPECIALIST_CASES, model="stub-judge", threshold=0.5)

    for name in METRIC_NAMES:
        assert name in report.specialist_metrics
        assert name in report.generalist_metrics
    assert report.specialist_cost_usd > 0.0
    assert report.generalist_cost_usd > 0.0


def test_specialist_verdict_beats_generalist():
    """V11.3: the comparison produces the verdict - the specialist wins on quality and on cost."""
    with patch.object(rag_eval, "build_metrics", _fake_build_metrics):
        report = compare_eval.compare_specialists(SPECIALIST_CASES, model="stub-judge", threshold=0.5)

    assert report.quality_winner() == "specialist"
    assert report.cost_winner() == "specialist"
    # the specialist's faithfulness mean is strictly higher than the generalist's.
    assert report.specialist_metrics["FaithfulnessMetric"] > report.generalist_metrics["FaithfulnessMetric"]
