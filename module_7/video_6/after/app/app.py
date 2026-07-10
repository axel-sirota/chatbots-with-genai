"""app.py - the Hugging Face Space entry point for MedAssist (Module 7).

A Hugging Face Gradio Space builds from a git repo and runs the file named by the README frontmatter
`app_file` (default `app.py`) at the repo root. This module IS that entry point (video 2).

It does NOT redefine the bot. MedAssist's brain (the two-agent chatbot + researcher, RAG, memory,
guardrails, tracing, and the Langfuse audit trail) was finished in Modules 1 through 6.5 and lives in
the `medassist` package. The chat answer served here is the inherited `medassist.app.respond`, reused
by exact name. The deploy layer only wraps a public, multi-user shell around that same window:

  - video 2: this entry point exposes `demo` and a launch path for the Space build;
  - video 5: launch() rebuilds the index on the ephemeral (wiped-on-restart) filesystem first;
  - video 6: `demo` is the multi-user-safe app (per-session gr.State uploads + queue concurrency),
    built by medassist.deploy.space_app.build_demo, so one visitor's data never leaks to another.

The Space build imports this module to discover `demo`; importing it must NOT launch a server or make
any network call. build_demo() constructs the Blocks (no launch, no network). The launch happens only
under `__main__` (the local run check, V2.5) or when the Space runtime serves `demo`.
"""

from __future__ import annotations

from medassist.app import main
from medassist.deploy.space_app import build_demo

# The Space app object the build serves. The multi-user-safe Blocks (video 6): per-session gr.State
# uploads + explicit queue concurrency, reusing the inherited respond() brain. Building it does not
# launch a server or make a network call (see space_app.build_demo), so this import is side-effect-free.
demo = build_demo()

__all__ = ["demo", "main", "launch"]


def launch() -> None:
    """Rebuild the index on the (possibly wiped) filesystem, then launch the Space app.

    On a Hugging Face Space the disk is ephemeral and wiped on restart (v5), so we rebuild the local
    FAISS index from the corpus on start via deploy.startup.ensure_index_ready before serving. This is
    the launch path the local run check (V2.5) uses. (When the Space runtime serves `demo` directly
    without calling launch(), the index is built lazily on the first retrieval instead - same end
    state, no durable-disk assumption either way.)
    """
    from medassist.deploy.startup import ensure_index_ready

    ensure_index_ready()
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    # Local run check (V2.5): `python app.py` rebuilds the index then launches MedAssist under the
    # Gradio SDK on 0.0.0.0:7860, exactly as the Space runtime serves it.
    launch()
