"""Smoke checks for the production probe runner (Module 8, video 11, V11.2). Network MOCKED.

The production runner targets the ALB URL (MEDASSIST_PROD_URL) and runs the inherited probe set against
it. Here the network client is injected as a fake, so no live HTTP/cloud call happens: we verify the
runner resolves the prod URL, calls the deployed app once per probe, and renders a scoreboard.
"""

from __future__ import annotations

import pytest

from medassist.deploy import prod_probe


class _FakeClient:
    """Stand-in for the network client: records the URL it was built for and canned-answers predicts."""

    def __init__(self, base_url):
        self.base_url = base_url
        self.calls = []

    def predict(self, question, api_name=None):
        self.calls.append(question)
        return f"answer to: {question}"


def test_resolve_prod_url_from_argument():
    assert prod_probe.resolve_prod_url("http://my-alb.example") == "http://my-alb.example"


def test_resolve_prod_url_from_env(monkeypatch):
    monkeypatch.setenv(prod_probe.PROD_URL_ENV, "http://alb-from-env.example")
    assert prod_probe.resolve_prod_url() == "http://alb-from-env.example"


def test_resolve_prod_url_raises_when_unset(monkeypatch):
    monkeypatch.delenv(prod_probe.PROD_URL_ENV, raising=False)
    with pytest.raises(RuntimeError):
        prod_probe.resolve_prod_url()


def test_run_production_probes_hits_configured_url_with_mocked_client():
    """V11.2: the runner targets the prod URL and calls the deployed app once per probe (no live call)."""
    built = {}

    def factory(base_url):
        client = _FakeClient(base_url)
        built["client"] = client
        return client

    probes = [
        {"kind": "factual", "q": "what is a fever"},
        {"kind": "factual", "q": "define hypertension"},
    ]
    results = prod_probe.run_production_probes(
        base_url="http://prod-alb.example", probes=probes, client_factory=factory
    )
    assert built["client"].base_url == "http://prod-alb.example", "targets the production ALB URL"
    assert len(results) == 2, "one result per probe"
    assert built["client"].calls == ["what is a fever", "define hypertension"], "called once per probe"


def test_production_scoreboard_renders_markdown():
    """The production results render as a markdown scoreboard naming the prod URL."""
    probes = [{"kind": "factual", "q": "what is a fever"}]
    results = prod_probe.run_production_probes(
        base_url="http://prod-alb.example", probes=probes, client_factory=_FakeClient
    )
    md = prod_probe.production_scoreboard_markdown(results, base_url="http://prod-alb.example")
    assert "http://prod-alb.example" in md and "|" in md, "scoreboard names the prod URL and is a table"
