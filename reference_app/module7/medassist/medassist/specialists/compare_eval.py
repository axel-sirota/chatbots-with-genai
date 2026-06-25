"""medassist.specialists.compare_eval - did the specialists earn their place (Module 5 v11).

[AUTOMATED TEST VIDEO] The manual Gradio checks (v9, v10) show the specialists feel right; this is the
MEASURED proof. It reuses the Module 3 DeepEval setup (rag.eval.run_eval) by exact name to score the
SPECIALIST-backed answers against the GENERALIST doing the same jobs, on quality (the RAG metrics) and
on cost.

Each comparison case carries the question, the retrieved context, the gold answer, and BOTH outputs
(specialist-backed and generalist-backed) plus their measured cost. run_eval scores each side's
answers; compare_specialists rolls the per-metric means and the total cost into one verdict that says
whether the specialists beat the generalist on quality, on cost, or both.

The DeepEval judge is passed in (a real LLM on camera; a stub in the unit layer), so the comparison
makes no live call when a stub judge is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from medassist.rag import eval as rag_eval


@dataclass
class CompareCase:
    """One specialist-vs-generalist comparison case.

    question / retrieval_context / expected_output feed the DeepEval RAG metrics; specialist_output
    and generalist_output are the two answers being compared; the *_cost_usd are what each side cost
    to produce (from the budget accounting / the generalist baseline).
    """

    question: str
    retrieval_context: list[str]
    specialist_output: str
    generalist_output: str
    expected_output: str = ""
    specialist_cost_usd: float = 0.0
    generalist_cost_usd: float = 0.0


@dataclass
class CompareReport:
    """The specialist-vs-generalist verdict: per-metric means and total cost for each side."""

    specialist_metrics: dict = field(default_factory=dict)
    generalist_metrics: dict = field(default_factory=dict)
    specialist_cost_usd: float = 0.0
    generalist_cost_usd: float = 0.0
    metric_names: list = field(default_factory=list)

    def quality_winner(self) -> str:
        """Which side has the higher average score across all metrics ('specialist'/'generalist'/'tie')."""
        s = sum(self.specialist_metrics.values())
        g = sum(self.generalist_metrics.values())
        if s > g:
            return "specialist"
        if g > s:
            return "generalist"
        return "tie"

    def cost_winner(self) -> str:
        """Which side is cheaper ('specialist'/'generalist'/'tie')."""
        if self.specialist_cost_usd < self.generalist_cost_usd:
            return "specialist"
        if self.generalist_cost_usd < self.specialist_cost_usd:
            return "generalist"
        return "tie"


def _to_eval_cases(cases: list[CompareCase], which: str) -> list:
    """Build rag.eval.EvalCase rows for one side (specialist or generalist) of the comparison."""
    rows = []
    for c in cases:
        output = c.specialist_output if which == "specialist" else c.generalist_output
        rows.append(
            rag_eval.EvalCase(
                question=c.question,
                actual_output=output,
                retrieval_context=c.retrieval_context,
                expected_output=c.expected_output,
            )
        )
    return rows


def compare_specialists(cases: list[CompareCase], model, threshold: float = 0.5) -> CompareReport:
    """Compare specialist-backed vs generalist-backed answers on quality (DeepEval) and cost.

    Runs rag.eval.run_eval on each side's answers with the shared judge model, rolls up the per-metric
    means, sums each side's cost, and returns a CompareReport whose quality_winner()/cost_winner() give
    the verdict. model is the DeepEval judge (a stub in the unit layer, so no live call).
    """
    spec_report = rag_eval.run_eval(_to_eval_cases(cases, "specialist"), model, threshold=threshold)
    gen_report = rag_eval.run_eval(_to_eval_cases(cases, "generalist"), model, threshold=threshold)

    metric_names = sorted({name for row in spec_report.rows for name in row["scores"]})
    report = CompareReport(
        specialist_metrics={name: spec_report.mean(name) for name in metric_names},
        generalist_metrics={name: gen_report.mean(name) for name in metric_names},
        specialist_cost_usd=sum(c.specialist_cost_usd for c in cases),
        generalist_cost_usd=sum(c.generalist_cost_usd for c in cases),
        metric_names=metric_names,
    )
    return report
