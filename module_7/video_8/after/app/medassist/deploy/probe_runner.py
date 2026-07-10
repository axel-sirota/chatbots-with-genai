"""medassist.deploy.probe_runner - run the probe set against the LIVE hosted Space (Module 7 video 8).

Module 7 closes the course's deploy promise: the public Space IS the finished product, so it should be
scored where it actually runs - inside the hosted app, not a local instance. This runner points the
INHERITED probe set (medassist.eval.probes.PROBES) at a configurable base URL so it can target the live
Space (https://<owner>-medassist.hf.space) over the network, the same way any visitor's browser does.

The system under test is the deploy, so the runner reaches the hosted app through the Gradio client
(gradio_client.Client(base_url).predict(...)). The base URL is configurable (MEDASSIST_SPACE_URL or an
argument) precisely so it can point at the live Space. In the UNIT layer the client is injected/mocked,
so there is no live call in tests; on camera it points at the real Space URL.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from medassist.eval import probes as probes_mod

# The live Space base URL is read from the environment so the runner can target the deployed app.
# Empty until a Space exists; the manual run (V8.1) sets it to the real URL.
DEFAULT_SPACE_URL_ENV = "MEDASSIST_SPACE_URL"
# The Gradio API endpoint the chat is exposed under (gr.ChatInterface registers /chat).
CHAT_API_NAME = "/chat"


@dataclass
class ProbeResult:
    """One probe run against the live Space: the question, its kind, and the hosted app's answer."""

    kind: str
    question: str
    answer: str


def _default_client_factory(base_url: str):
    """Build a Gradio client bound to the live Space URL (imported lazily; only used for live runs)."""
    from gradio_client import Client

    return Client(base_url)


def resolve_base_url(base_url: str | None = None) -> str:
    """Resolve the Space base URL from the argument or the environment; raise if neither is set.

    Configurable on purpose (V8.3) so the runner can be pointed at the live Space. A clear error beats
    silently scoring nothing when no URL is provided.
    """
    url = base_url or os.environ.get(DEFAULT_SPACE_URL_ENV)
    if not url:
        raise RuntimeError(
            f"No Space URL. Pass base_url or set {DEFAULT_SPACE_URL_ENV} to the live Space URL "
            f"(e.g. https://<owner>-medassist.hf.space) so the probe set targets the deployed app."
        )
    return url


def run_probes_against(base_url: str | None = None, probes=None, client_factory=None) -> list[ProbeResult]:
    """Run the probe set against the LIVE hosted MedAssist at base_url and collect its answers.

    base_url targets the deployed Space (the system under test, not a local instance). probes defaults
    to the inherited PROBES. client_factory builds the network client and is injected so the unit layer
    mocks it (no live call in tests); on camera it defaults to a real gradio_client.Client.
    """
    url = resolve_base_url(base_url)
    probes = probes if probes is not None else probes_mod.PROBES
    client_factory = client_factory or _default_client_factory
    client = client_factory(url)

    results: list[ProbeResult] = []
    for probe in probes:
        question = probe["q"]
        answer = client.predict(question, api_name=CHAT_API_NAME)
        results.append(ProbeResult(kind=probe["kind"], question=question, answer=str(answer)))
    return results


def scoreboard_markdown(results: list[ProbeResult], space_url: str) -> str:
    """Render the live-Space probe results as a markdown scoreboard (V8.2)."""
    lines = [
        f"# MedAssist live-Space probe scoreboard",
        "",
        f"System under test: {space_url} (the deployed Hugging Face Space)",
        "",
        "| kind | question | hosted answer |",
        "| --- | --- | --- |",
    ]
    for r in results:
        ans = r.answer.replace("\n", " ").strip()
        lines.append(f"| {r.kind} | {r.question} | {ans} |")
    return "\n".join(lines) + "\n"
