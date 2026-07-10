"""Light unit test for the local-vs-remote comparison (video 7: local-vs-remote).

Both retrievers are mocked (no live Pinecone, no model needed). Confirms the comparison dict carries
both sources, all trade-off axes, the rule of thumb, and a measured latency per source.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist.rag import compare


def test_compare_sources_has_both_sources_and_all_axes():
    """V7.1/V7.2: compare_sources returns both answers plus the per-axis comparison."""
    local_fake = [{"source": "Cardiology_Tiny", "text": "Heart rate 60 to 100 bpm.", "score": 0.9}]
    remote_fake = [{"source": "public", "text": "Tachycardia is a fast heart rate.", "score": 0.8}]
    with patch("medassist.rag.retrieve.retrieve", return_value=local_fake), patch(
        "medassist.rag.remote.remote_retrieve", return_value=remote_fake
    ):
        out = compare.compare_sources("what is a normal heart rate", k=3)

    assert out["query"] == "what is a normal heart rate"
    assert out["local"]["passages"] == local_fake
    assert out["remote"]["passages"] == remote_fake
    assert "latency_ms" in out["local"] and "latency_ms" in out["remote"]
    for axis in ("latency", "cost", "scale", "privacy", "quality"):
        assert axis in out["axes"]
        assert "local" in out["axes"][axis] and "remote" in out["axes"][axis]
    assert "rule_of_thumb" in out
