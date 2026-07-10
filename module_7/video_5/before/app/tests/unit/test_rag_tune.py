"""Light unit test for the tuning sweep (video 9: deepeval-tune).

run_eval is mocked to deterministic scores so the sweep is offline and its choice is predictable.
Confirms the sweep scores every setting, picks the highest-scoring config by the objective metric,
and records the chosen config so the agent uses it (V9.1-V9.4).
"""

from __future__ import annotations

from unittest.mock import patch

from medassist.rag import tune
from medassist.rag.eval import EvalReport


def _report_with_faithfulness(score: float) -> EvalReport:
    """An EvalReport carrying a single row with the given faithfulness score."""
    report = EvalReport()
    report.rows.append(
        {
            "question": "q",
            "scores": {
                "FaithfulnessMetric": min(score, 1.0),
                "AnswerRelevancyMetric": 0.7,
                "ContextualPrecisionMetric": 0.7,
                "ContextualRecallMetric": 0.7,
            },
            "passed": {},
        }
    )
    return report


def _score_for(setting: dict) -> float:
    """Deterministic: faithfulness rises with larger chunks and top_k=5, so one setting clearly wins."""
    return 0.5 + 0.0001 * setting["chunk_chars"] + (0.1 if setting["top_k"] == 5 else 0.0)


def test_sweep_scores_every_setting_and_picks_best():
    """V9.1/V9.2/V9.3: the sweep evaluates each grid setting and selects the highest faithfulness."""
    grid = {
        "chunk_chars": [400, 800],
        "overlap": [0],
        "top_k": [3, 5],
        "embed_model": ["sentence-transformers/all-MiniLM-L6-v2"],
    }

    # cases_for passes the setting straight through; the mocked run_eval scores from it.
    def cases_for(setting):
        return [setting]

    def fake_run_eval(cases, model, threshold):
        return _report_with_faithfulness(_score_for(cases[0]))

    with patch("medassist.rag.eval.run_eval", side_effect=fake_run_eval):
        result = tune.sweep(grid, cases_for=cases_for, model="stub-judge", record=False)

    # 2 chunk sizes x 1 overlap x 2 top_k = 4 settings
    assert len(result.rows) == 4
    # best should be the largest chunk with top_k=5
    assert result.best["chunk_chars"] == 800
    assert result.best["top_k"] == 5


def test_sweep_records_chosen_config():
    """V9.4: after a sweep the chosen config is recorded so the retriever/agent can read it."""
    tune.set_chosen_config(None)
    grid = {"chunk_chars": [800], "overlap": [0], "top_k": [5], "embed_model": ["m"]}

    def cases_for(setting):
        return [setting]

    def fake_run_eval(cases, model, threshold):
        return _report_with_faithfulness(_score_for(cases[0]))

    with patch("medassist.rag.eval.run_eval", side_effect=fake_run_eval):
        tune.sweep(grid, cases_for=cases_for, model="stub-judge")

    chosen = tune.get_chosen_config()
    assert chosen is not None
    assert chosen["chunk_chars"] == 800
    tune.set_chosen_config(None)
