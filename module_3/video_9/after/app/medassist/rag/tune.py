"""medassist.rag.tune - metric-guided RAG hyperparameter tuning.

Video 9 (deepeval-tune) [AUTOMATED TEST VIDEO]. v8 scores the RAG; v9 uses those scores to CHOOSE the
RAG. We sweep the knobs that move retrieval quality - chunk size, chunk overlap, top_k, and the
embedding model - rebuild the eval cases under each setting, score them with the v8 DeepEval metrics,
and keep the config the metrics favor. The chosen config is recorded so the agent uses it (it is
config-driven, not hardcoded).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

from medassist.rag import eval as rag_eval

# The default sweep grid: the knobs that move RAG quality. Small by design so it runs fast in CI.
DEFAULT_GRID: dict[str, list] = {
    "chunk_chars": [400, 800],
    "overlap": [0, 100],
    "top_k": [3, 5],
    "embed_model": ["sentence-transformers/all-MiniLM-L6-v2"],
}

# The metric the sweep optimizes by default (DeepEval class name).
DEFAULT_OBJECTIVE = "FaithfulnessMetric"

# The chosen RAG config, recorded after a sweep so the agent/retriever can read it. None until set.
CHOSEN_CONFIG: dict | None = None


@dataclass
class SweepResult:
    """One sweep run: every setting's mean scores plus the winning config by the objective metric."""

    rows: list[dict] = field(default_factory=list)
    best: dict | None = None
    objective: str = DEFAULT_OBJECTIVE


def _grid_settings(grid: dict[str, list]) -> list[dict]:
    """Expand a grid dict into the list of concrete settings (cartesian product)."""
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def sweep(
    grid: dict[str, list] | None = None,
    cases_for: Callable[[dict], list] | None = None,
    model=None,
    objective: str = DEFAULT_OBJECTIVE,
    threshold: float = 0.5,
    record: bool = True,
) -> SweepResult:
    """Run run_eval for each hyperparameter setting and pick the best by the objective metric.

    grid defaults to DEFAULT_GRID. cases_for(setting) -> eval cases lets the caller rebuild the RAG
    cases under each setting (chunking/top_k change the retrieval context); if omitted the same cases
    are scored under each setting (useful when the caller already varied them). model is the DeepEval
    judge (stubbed in the unit layer). The winning setting is recorded in CHOSEN_CONFIG when record.
    """
    grid = grid or DEFAULT_GRID
    result = SweepResult(objective=objective)

    for setting in _grid_settings(grid):
        cases = cases_for(setting) if cases_for is not None else []
        report = rag_eval.run_eval(cases, model=model, threshold=threshold)
        result.rows.append({"setting": setting, "scores": {
            m: report.mean(m) for m in (
                "FaithfulnessMetric",
                "AnswerRelevancyMetric",
                "ContextualPrecisionMetric",
                "ContextualRecallMetric",
            )
        }})

    if result.rows:
        result.best = max(result.rows, key=lambda r: r["scores"].get(objective, 0.0))["setting"]
        if record:
            set_chosen_config(result.best)
    return result


def set_chosen_config(config: dict | None) -> None:
    """Record the chosen RAG config so the retriever/agent can use it (config-driven, not hardcoded)."""
    global CHOSEN_CONFIG
    CHOSEN_CONFIG = config


def get_chosen_config() -> dict | None:
    """Return the config the last sweep chose (None if no sweep has run)."""
    return CHOSEN_CONFIG
