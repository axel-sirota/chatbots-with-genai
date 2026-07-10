"""medassist.agent.policy - the grounding-first, cited-answer policy (Module 4 video 6).

Integration question: when may MedAssist answer, and from what? The policy is: ground a medical answer
in RETRIEVAL first (the local/remote public library or the user's uploaded files), fall back to a WEB
search only when retrieval finds nothing, and REFUSE (point to a professional / say it is out of
scope) when neither grounds the answer. Every grounded answer carries CITATIONS to the sources it
used. This encodes, as one function the tests can drive, the policy the system prompt states in words.

grounding_policy(question, ...) returns a GroundedAnswer: the source kind that grounded it
("retrieval" | "web" | "none"), the text, and the list of citations. The retrieval/web callables are
injected so the unit layer mocks them (no live calls); by default they use the inherited Module 3
public_retrieve and the Module 2/3 web_search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from medassist.rag import retrieve as retrieve_mod
from medassist.tools import web_search as web_search_mod

# What MedAssist says when nothing grounds the answer (out of scope / no source).
UNGROUNDED_REFUSAL = (
    "I could not find this in MedAssist's medical library or a reliable current source, so I cannot "
    "give a grounded answer. For anything about your own health, please consult a qualified "
    "healthcare professional."
)


@dataclass
class GroundedAnswer:
    """The result of the grounding policy: where it was grounded, the text, and its citations."""

    grounded_by: str  # "retrieval" | "web" | "none"
    text: str
    citations: list[str] = field(default_factory=list)


def _format_passages(results: list[dict]) -> tuple[str, list[str]]:
    """Turn retrieved passages into cited answer text plus a list of source citations."""
    lines = [f"[{r['source']}] {r['text'][:300]}" for r in results]
    citations = []
    for r in results:
        src = r.get("source", "unknown")
        if src not in citations:
            citations.append(src)
    return "\n".join(lines), citations


def grounding_policy(
    question: str,
    retrieve_fn: Callable[[str], list[dict]] | None = None,
    web_fn: Callable[[str], list[dict]] | None = None,
) -> GroundedAnswer:
    """Apply the grounding-first policy: retrieve, else web fallback, else refuse; always cite.

    retrieve_fn(question) -> list of {"source","text","score"} grounds from the medical library
    (defaults to the inherited public_retrieve). web_fn(question) -> list of {"title","snippet","link"}
    grounds from the web (defaults to the inherited web_search). Both are injected so tests mock them.

    Order: if retrieval returns passages, answer from them with citations to their sources. Otherwise
    fall back to the web and cite the result links. If neither returns anything, refuse with
    UNGROUNDED_REFUSAL and no citations.
    """
    retrieve_fn = retrieve_fn or retrieve_mod.public_retrieve
    web_fn = web_fn or web_search_mod.web_search

    passages = retrieve_fn(question)
    if passages:
        text, citations = _format_passages(passages)
        return GroundedAnswer(grounded_by="retrieval", text=text, citations=citations)

    web_results = web_fn(question)
    if web_results:
        lines = [f"{r.get('title', '')}: {r.get('snippet', '')} ({r.get('link', '')})" for r in web_results[:5]]
        citations = [r.get("link", "") for r in web_results[:5] if r.get("link")]
        return GroundedAnswer(grounded_by="web", text="\n".join(lines), citations=citations)

    return GroundedAnswer(grounded_by="none", text=UNGROUNDED_REFUSAL, citations=[])
