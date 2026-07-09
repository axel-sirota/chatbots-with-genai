"""Test for local/remote/web source routing (Module 4 video 7: routing-retrieval).

Educational app: real proof is watching different questions take different sources in the UI. These
confirm route_source sends a private-file question local, a public-corpus question remote, and a
current question to the web, that it works with the Module 5 classifier ABSENT (heuristic), and that
dispatch_retrieval runs the routed source. Retrieval/web are mocked; no live calls.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist.agent import routing


def test_heuristic_routes_private_public_and_current():
    """V7.1/V7.3: with no classifier, a private-file question routes local, a public-corpus question
    routes remote, and a current question routes web."""
    assert routing.route_source("What is in my uploaded note?") == "local"
    assert routing.route_source("What does insulin do?") == "remote"
    assert routing.route_source("What are the latest flu recommendations this season?") == "web"


def test_routing_works_with_classifier_absent_and_present():
    """V7.1/V7.3: classifier absent -> heuristic; classifier present and valid -> its label wins."""
    # absent
    assert routing.route_source("What does insulin do?", classifier=None) == "remote"
    # present and valid
    assert routing.route_source("anything", classifier=lambda q: "web") == "web"
    # present but unknown label -> falls back to heuristic
    assert routing.route_source("What does insulin do?", classifier=lambda q: "??") == "remote"


def test_dispatch_runs_the_routed_source():
    """V7.2: dispatch_retrieval runs the source route_source chose."""
    local_hit = [{"source": "patient_note.txt", "text": "BP 120/80", "score": 0.9}]
    remote_hit = [{"source": "Endocrine_Tiny.txt", "text": "Insulin lowers glucose.", "score": 0.9}]
    with patch.object(routing.local_upload_mod, "retrieve_local", return_value=local_hit) as loc, \
         patch.object(routing.retrieve_mod, "public_retrieve", return_value=remote_hit) as rem:
        out_local = routing.dispatch_retrieval("What is in my uploaded note?")
        out_remote = routing.dispatch_retrieval("What does insulin do?")
    assert out_local == local_hit
    loc.assert_called_once()
    assert out_remote == remote_hit
    rem.assert_called_once()


def test_dispatch_web_normalizes_to_passage_shape():
    """V7.2: a routed web question returns passages in the {source,text,score} shape."""
    web_hits = [{"title": "CDC", "snippet": "guidance", "link": "https://cdc.gov"}]
    with patch.object(routing.web_search_mod, "web_search", return_value=web_hits):
        out = routing.dispatch_retrieval("What is the latest CDC guidance this season?")
    assert out[0]["source"] == "https://cdc.gov"
    assert out[0]["text"] == "guidance"
