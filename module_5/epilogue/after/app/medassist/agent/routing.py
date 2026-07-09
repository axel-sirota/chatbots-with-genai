"""medassist.agent.routing - route a question to the right retrieval source (Module 4 video 7).

Three sources answer different questions: the LOCAL index over the user's uploaded private files, the
REMOTE public medical-textbook store (the public corpus), and the WEB for current information.
route_source(question) decides which one a question needs.

By default it is a HEURISTIC over the wording (uploaded-file cues -> local; current/latest cues ->
web; otherwise the public corpus -> remote). If the Module 5 classifier specialist is present it is
used instead (classifier-assisted routing); when it is absent the heuristic stands, so Module 4 has no
backward dependency on Module 5. dispatch_retrieval runs the routed source and returns the passages,
reusing the inherited retrieve / public_retrieve / web_search by exact name.
"""

from __future__ import annotations

from typing import Callable

from medassist.rag import local_upload as local_upload_mod
from medassist.rag import retrieve as retrieve_mod
from medassist.tools import web_search as web_search_mod

VALID_SOURCES = ("local", "remote", "web")

# Wording cues for the heuristic router.
_LOCAL_CUES = ("my file", "uploaded", "the attachment", "attached", "my note", "my document", "my report")
_WEB_CUES = ("latest", "current", "this season", "recent", "today", "this year", "news", "right now")


def _heuristic_route(question: str) -> str:
    """Heuristic source routing by wording: uploaded-file cues -> local; current cues -> web; else remote."""
    q = question.lower()
    if any(cue in q for cue in _LOCAL_CUES):
        return "local"
    if any(cue in q for cue in _WEB_CUES):
        return "web"
    return "remote"


def route_source(question: str, classifier: Callable[[str], str] | None = None) -> str:
    """Return the retrieval source for a question: "local", "remote", or "web".

    classifier, if provided (the Module 5 classifier specialist), maps a question to one of the three
    sources and takes precedence; an unknown classifier label falls back to the heuristic. With no
    classifier the heuristic decides, so routing works with the specialist absent (V7.3).
    """
    if classifier is not None:
        label = classifier(question)
        if label in VALID_SOURCES:
            return label
    return _heuristic_route(question)


def dispatch_retrieval(question: str, classifier: Callable[[str], str] | None = None) -> list[dict]:
    """Route the question and run the chosen retrieval source, returning its passages.

    local  -> retrieve_local over the user's uploaded files (private, never sent remote)
    remote -> public_retrieve over the public medical corpus (FAISS local or Pinecone per config)
    web    -> web_search results normalized to the {"source","text","score"} passage shape
    """
    source = route_source(question, classifier=classifier)
    if source == "local":
        return local_upload_mod.retrieve_local(question)
    if source == "web":
        hits = web_search_mod.web_search(question)
        return [
            {"source": h.get("link", "web"), "text": h.get("snippet", ""), "score": 0.0}
            for h in hits[:5]
        ]
    return retrieve_mod.public_retrieve(question)
