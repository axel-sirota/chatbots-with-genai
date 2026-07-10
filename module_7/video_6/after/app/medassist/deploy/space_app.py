"""medassist.deploy.space_app - the multi-user-safe Gradio app served on the public Space (v6).

The inherited medassist.app.demo is the single-user laptop UI: it keeps the user's uploads in a
module-level global, which is fine for one person but leaks across users on a public Space. This module
builds the SAME chat window for the hosted, multi-user case, with two deploy-only changes and NOTHING
else touched in the bot's brain:

  1. per-user uploads live in a gr.State (a SessionUploads object), so one visitor's files never reach
     another visitor and never enter the shared corpus index (medassist.deploy.session);
  2. the queue is configured with an explicit concurrency limit suited to this I/O-bound, CPU-tier app.

The chat answer itself is the inherited medassist.app.respond - the two-agent brain is reused by exact
name, not reimplemented. build_demo() returns the configured Blocks; it does NOT launch a server.
"""

from __future__ import annotations

import gradio as gr

from medassist.app import respond
from medassist.deploy import session as session_mod


def _handle_session_upload(session: session_mod.SessionUploads, file_paths):
    """Index uploaded files into THIS session's private index only; report what was attached.

    session is the per-session gr.State value. The shared corpus index is never touched, so a
    stranger's upload cannot become part of everyone's RAG. Returns the updated session and a status
    string (Gradio writes the session back into its gr.State).
    """
    if session is None:
        session = session_mod.new_session()
    if not file_paths:
        return session, "No files attached."
    paths = file_paths if isinstance(file_paths, list) else [file_paths]
    session_mod.index_into_session(session, paths)
    names = ", ".join(session.names)
    return session, f"Indexed for THIS session only (private, never shared): {names}"


def build_demo() -> gr.Blocks:
    """Build the public, multi-user MedAssist Space app (per-session state + queue concurrency).

    Reuses the inherited respond() for the chat (the brain is unchanged) and isolates uploads per
    session via gr.State. Configures the queue with an explicit default_concurrency_limit appropriate
    to an I/O-bound app on a CPU tier. Returns the Blocks; never launches.
    """
    with gr.Blocks(title="MedAssist") as demo:
        # Per-USER session store: created fresh per browser session, never a module global, so uploads
        # never leak across visitors.
        session_state = gr.State(session_mod.new_session)

        gr.Markdown(
            "# MedAssist\n"
            "An informational medical assistant. Not a substitute for professional care.\n\n"
            "Attach a file to ask about it privately - uploads are indexed for YOUR session only and "
            "are never shared with other users or added to the shared knowledge base."
        )
        with gr.Row():
            upload = gr.File(
                label="Attach files (private to your session)", file_count="multiple", type="filepath"
            )
            upload_status = gr.Markdown("")
        upload.change(
            fn=_handle_session_upload,
            inputs=[session_state, upload],
            outputs=[session_state, upload_status],
        )
        # The chat answer is the inherited two-agent brain, unchanged. The per-listener concurrency
        # limit lets several chats run at once (the work is remote-API-bound).
        gr.ChatInterface(fn=respond, concurrency_limit=session_mod.DEFAULT_CONCURRENCY_LIMIT)

    # Explicit global queue concurrency for the public, multi-user Space (default is 1, far too low for
    # an I/O-bound app). Sized for the cpu-upgrade tier from video 5.
    demo.queue(default_concurrency_limit=session_mod.DEFAULT_CONCURRENCY_LIMIT)
    return demo
