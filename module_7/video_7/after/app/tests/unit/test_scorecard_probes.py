"""Test for the finished-vs-baseline scorecard (Module 4 video 12: finished-medassist-scored).

Educational app: real proof is seeing the finished agent beat the bare baseline in the UI. These
confirm the full probe set is present, that score_probes runs each probe through both systems and
flags where the finished agent adds value, and that app.run_scorecard emits the comparison table. Both
systems are mocked at the model boundary (baseline_fn / finished_fn injected); no live calls.
"""

from __future__ import annotations

from medassist import app
from medassist.eval import probes as probes_mod
from medassist.eval import scorecard


def test_full_probe_set_covers_each_capability():
    """V12.1: the probe set covers knowledge, current, private-file, and refusal kinds."""
    kinds = {p["kind"] for p in probes_mod.PROBES}
    assert {"knowledge", "current", "private_file", "refusal"} <= kinds
    assert len(probes_mod.PROBES) >= 5


def test_score_probes_emits_baseline_vs_finished():
    """V12.2: score_probes runs every probe through both systems and flags agent value."""
    rows = scorecard.score_probes(
        baseline_fn=lambda q: "bare baseline answer",
        finished_fn=lambda q: "finished agent answer with [Source] citation",
        probes=probes_mod.PROBES,
    )
    assert len(rows) == len(probes_mod.PROBES)
    # at least one probe the finished agent should improve is flagged
    assert any(r.agent_added_value for r in rows)
    # the refusal probe is not counted as an improvement
    refusal = [r for r in rows if r.kind == "refusal"][0]
    assert refusal.agent_added_value is False


def test_run_scorecard_builds_the_table():
    """V12.2/V12.3: app.run_scorecard returns rows for the scorecard table with both answers."""
    table = app.run_scorecard(
        baseline_fn=lambda q: "baseline",
        finished_fn=lambda q: "finished",
    )
    assert len(table) == len(probes_mod.PROBES)
    # each row: [kind, question, baseline, finished, improved?]
    assert all(len(row) == 5 for row in table)
    assert any(row[2] == "baseline" and row[3] == "finished" for row in table)
