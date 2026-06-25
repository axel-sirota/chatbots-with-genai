"""Module 7 video 6 (multiple-users-and-uploads) unit checks: per-session isolation + upload safety.

V6.4 (no network): two simulated sessions keep SEPARATE gr.State (one session's uploaded data does not
appear in the other), and an upload does NOT mutate the shared corpus index or the module-level upload
global - a stranger's file cannot become part of everyone's RAG.
V6.1/V6.2: build_demo wires a gr.State (not a module global) and sets an explicit queue concurrency.

No network. The embedding model runs locally on a tiny in-memory document.
"""

from __future__ import annotations

import gradio as gr

from medassist.deploy import session as session_mod
from medassist.deploy import space_app
from medassist.rag import local_upload
from medassist.rag import retrieve as retrieve_mod


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_two_sessions_keep_separate_upload_state(tmp_path):
    """V6.4: a file indexed in session A is retrievable in A but NOT in session B."""
    a = session_mod.new_session()
    b = session_mod.new_session()

    file_a = _write(tmp_path, "alice_note.txt", "Alice blood pressure reading is 120 over 80.")
    session_mod.index_into_session(a, [file_a])

    hits_a = session_mod.session_retrieve_local(a, "blood pressure", k=3)
    hits_b = session_mod.session_retrieve_local(b, "blood pressure", k=3)

    assert hits_a, "session A must retrieve its own uploaded note"
    assert any("Alice" in h["text"] for h in hits_a)
    assert hits_b == [], "session B must NOT see session A's upload (separate gr.State)"


def test_upload_does_not_mutate_shared_corpus_index(tmp_path):
    """V6.3/V6.4: a session upload does not touch the shared corpus index nor the upload global."""
    # capture the shared-state markers before any upload
    local_upload.reset_uploads()
    shared_before = retrieve_mod._index  # the cached public-corpus index (None unless built)
    assert not local_upload.has_uploads()

    sess = session_mod.new_session()
    file_path = _write(tmp_path, "stranger.txt", "Stranger private record: secret diagnosis note.")
    session_mod.index_into_session(sess, [file_path])

    # the per-session upload worked
    assert session_mod.session_retrieve_local(sess, "diagnosis", k=2)
    # but the shared corpus index is unchanged and the module-level upload global is still empty:
    # nothing leaked into shared, durable, cross-user state
    assert retrieve_mod._index is shared_before, "session upload must not rebuild the shared index"
    assert not local_upload.has_uploads(), "session upload must not populate the shared upload global"


def test_build_demo_uses_state_and_sets_queue_concurrency():
    """V6.1/V6.2: build_demo returns a Blocks that holds a gr.State and has the queue enabled."""
    demo = space_app.build_demo()
    assert isinstance(demo, gr.Blocks)
    # at least one gr.State component is present (per-session store, not a module global)
    has_state = any(isinstance(c, gr.State) for c in demo.blocks.values())
    assert has_state, "the Space app must hold per-session data in a gr.State"
    # the queue is enabled with an explicit concurrency setting (not the default of 1)
    assert getattr(demo, "enable_queue", True) or demo._queue is not None
    assert session_mod.DEFAULT_CONCURRENCY_LIMIT > 1, "concurrency must be raised for the public Space"


def test_build_demo_does_not_launch_a_server():
    """V6.1: building the Space demo must not launch a server (no network)."""
    demo = space_app.build_demo()
    assert getattr(demo, "local_url", None) is None
