"""Module 7 video 8 (go-live-and-share-scored) unit check: the live-Space probe runner.

V8.3 (no network): a smoke confirming the probe runner can target a CONFIGURABLE base URL (so it can
point at the live Space), with the network mocked in the unit layer. The runner uses the INHERITED
probe set and reaches the deployed app through an injected client, so there is no live call here.

No network. The Gradio client is a fake injected via client_factory.
"""

from __future__ import annotations

import pytest

from medassist.deploy import probe_runner
from medassist.eval import probes as probes_mod


class _FakeClient:
    """Stand-in for gradio_client.Client: records the URL it was built for and the calls it received."""

    def __init__(self, base_url):
        self.base_url = base_url
        self.calls = []

    def predict(self, question, api_name=None):
        self.calls.append((question, api_name))
        return f"hosted answer to: {question}"


def test_runner_targets_a_configurable_base_url_with_network_mocked():
    """V8.3: the runner points at the given base URL and runs every probe through the (mocked) client."""
    built = {}

    def factory(url):
        built["url"] = url
        return _FakeClient(url)

    results = probe_runner.run_probes_against(
        base_url="https://owner-medassist.hf.space", client_factory=factory
    )

    assert built["url"] == "https://owner-medassist.hf.space", "the runner must target the live Space URL"
    assert len(results) == len(probes_mod.PROBES), "every inherited probe must be run against the Space"
    assert all(r.answer.startswith("hosted answer to:") for r in results), "answers come from the host"
    # the runner used the chat API endpoint
    fake = factory("https://owner-medassist.hf.space")
    probe_runner.run_probes_against(base_url="x", probes=[{"q": "hi", "kind": "knowledge"}],
                                    client_factory=lambda u: fake)
    assert fake.calls and fake.calls[0][1] == probe_runner.CHAT_API_NAME


def test_runner_reads_base_url_from_environment(monkeypatch):
    """V8.3: the base URL can come from the env var, so it is configurable for the live Space."""
    monkeypatch.setenv(probe_runner.DEFAULT_SPACE_URL_ENV, "https://env-medassist.hf.space")
    seen = {}

    def factory(url):
        seen["url"] = url
        return _FakeClient(url)

    probe_runner.run_probes_against(probes=[{"q": "q", "kind": "knowledge"}], client_factory=factory)
    assert seen["url"] == "https://env-medassist.hf.space"


def test_runner_raises_when_no_url_configured(monkeypatch):
    """V8.3: a clear error when neither an argument nor the env var provides a Space URL."""
    monkeypatch.delenv(probe_runner.DEFAULT_SPACE_URL_ENV, raising=False)
    with pytest.raises(RuntimeError) as excinfo:
        probe_runner.run_probes_against(client_factory=lambda u: _FakeClient(u))
    assert probe_runner.DEFAULT_SPACE_URL_ENV in str(excinfo.value)


def test_scoreboard_markdown_records_results():
    """V8.2: the scoreboard renders the live-Space results as a markdown table naming the Space URL."""
    results = [probe_runner.ProbeResult(kind="knowledge", question="rate?", answer="60-100 bpm")]
    md = probe_runner.scoreboard_markdown(results, "https://owner-medassist.hf.space")
    assert "https://owner-medassist.hf.space" in md
    assert "| knowledge | rate? | 60-100 bpm |" in md
