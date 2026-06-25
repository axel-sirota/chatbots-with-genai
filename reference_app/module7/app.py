"""app.py - the Hugging Face Space entry point for MedAssist (Module 7 video 2).

A Hugging Face Gradio Space builds from a git repo and runs the file named by the README
frontmatter `app_file` (default `app.py`) at the repo root. This module IS that entry point.

It does NOT redefine the bot. MedAssist's brain (the two-agent chatbot + researcher, RAG, memory,
guardrails, tracing, and the Langfuse audit trail) was finished in Modules 1 through 6.5 and lives in
the `medassist` package. The exact same Gradio window that has been the front end since Module 1 is
the thing being deployed: we import the inherited `demo` (the gr.Blocks app) and its `main()` launch
helper by name and expose them so the Space build can serve them.

The Space build imports this module to discover `demo`; importing it must NOT launch a server or make
any network call. The launch happens only under `__main__` (the local run check, V2.5) or when the
Space runtime calls it.
"""

from __future__ import annotations

# Import the inherited Gradio app by EXACT name. medassist.app.demo is the gr.Blocks UI (the chat
# window, the local upload widget, the scorecards) built in Modules 1 to 6.5; main() launches it.
# Importing medassist.app builds the Blocks object but does not launch a server (see medassist/app.py:
# demo.launch() lives inside main(), guarded by __main__), so this import is side-effect-free.
from medassist.app import demo, main

__all__ = ["demo", "main", "launch"]


def launch() -> None:
    """Rebuild the index on the (possibly wiped) filesystem, then launch the Gradio app.

    On a Hugging Face Space the disk is ephemeral and wiped on restart (v5), so we rebuild the local
    FAISS index from the corpus on start via deploy.startup.ensure_index_ready before serving. This is
    the launch path the local run check (V2.5) uses; the inherited main() then serves the SAME demo.
    (When the Space runtime serves `demo` directly without calling launch(), the index is built lazily
    on the first retrieval instead - same end state, no durable-disk assumption either way.)
    """
    from medassist.deploy.startup import ensure_index_ready

    ensure_index_ready()
    main()


if __name__ == "__main__":
    # Local run check (V2.5): `python app.py` rebuilds the index then launches MedAssist under the
    # Gradio SDK, exactly as the Space runtime will. On a Space the platform serves `demo` on
    # 0.0.0.0:7860 itself.
    launch()
