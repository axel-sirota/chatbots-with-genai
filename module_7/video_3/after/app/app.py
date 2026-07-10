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

__all__ = ["demo", "main"]


if __name__ == "__main__":
    # Local run check (V2.5): `python app.py` launches MedAssist under the Gradio SDK, exactly as the
    # Space runtime will. On a Space the platform serves `demo` on 0.0.0.0:7860 itself.
    main()
