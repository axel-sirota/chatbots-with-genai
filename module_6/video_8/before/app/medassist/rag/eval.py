"""medassist.rag.eval - score the RAG with DeepEval metrics.

Video 8 (deepeval-eval) [AUTOMATED TEST VIDEO]. Manual Gradio checks tell us the bot feels grounded;
DeepEval tells us by how much. We score retrieval + answers on the standard RAG metrics:
- Faithfulness: does the answer stay true to the retrieved context (no hallucination)?
- Answer Relevancy: does the answer address the question?
- Contextual Precision / Recall: did retrieval surface the right context, ranked well?

Each metric is judged by an LLM. In the unit layer that judge is a stub (DeepEvalBaseLLM) so there are
no live provider calls; in real use it is an OpenAI/Bedrock model passed via `model=`.

Validated 2026-06-24 against deepeval 4.0.7:
  from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric,
      ContextualPrecisionMetric, ContextualRecallMetric
  from deepeval.test_case import LLMTestCase
  from deepeval import evaluate
  metric.measure(test_case) -> metric.score / metric.reason / metric.is_successful()
"""

from __future__ import annotations

from dataclasses import dataclass, field

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase


@dataclass
class EvalCase:
    """One RAG evaluation case: question, the answer produced, the retrieved context, and the gold
    answer (needed by Contextual Precision/Recall)."""

    question: str
    actual_output: str
    retrieval_context: list[str]
    expected_output: str = ""


@dataclass
class EvalReport:
    """Per-question, per-metric scores plus pass/fail against each metric's threshold."""

    rows: list[dict] = field(default_factory=list)

    def mean(self, metric_name: str) -> float:
        """Average score for a metric across all questions (0.0 if absent)."""
        vals = [r["scores"][metric_name] for r in self.rows if metric_name in r["scores"]]
        return sum(vals) / len(vals) if vals else 0.0


def build_metrics(model, threshold: float = 0.5) -> list:
    """Construct the four RAG metrics with a shared judge model and threshold.

    model is the DeepEval judge (an LLM, or a DeepEvalBaseLLM stub in tests).
    """
    return [
        FaithfulnessMetric(threshold=threshold, model=model),
        AnswerRelevancyMetric(threshold=threshold, model=model),
        ContextualPrecisionMetric(threshold=threshold, model=model),
        ContextualRecallMetric(threshold=threshold, model=model),
    ]


def _to_test_case(case: EvalCase) -> LLMTestCase:
    """Turn an EvalCase into a DeepEval LLMTestCase."""
    return LLMTestCase(
        input=case.question,
        actual_output=case.actual_output,
        retrieval_context=case.retrieval_context,
        expected_output=case.expected_output or None,
    )


def run_eval(cases: list[EvalCase], model, threshold: float = 0.5) -> EvalReport:
    """Score every case on the four RAG metrics and return a per-question report.

    Each metric is measured standalone (metric.measure(test_case)); its .score and pass/fail are
    recorded. model is the judge (a real LLM in production, a stub in the unit layer), so this makes
    no live provider call when a stub is passed.
    """
    report = EvalReport()
    for case in cases:
        tc = _to_test_case(case)
        scores: dict[str, float] = {}
        passed: dict[str, bool] = {}
        for metric in build_metrics(model, threshold=threshold):
            metric.measure(tc)
            name = type(metric).__name__
            scores[name] = float(metric.score)
            passed[name] = bool(metric.is_successful())
        report.rows.append({"question": case.question, "scores": scores, "passed": passed})
    return report
