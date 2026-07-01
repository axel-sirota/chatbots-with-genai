"""medassist.app - the Gradio chat UI in front of the call layer.

Video 3 (gradio-chat) turns the one-shot chat(messages) call into a browser back-and-forth. There is
no memory yet: each turn is still independent (that gap is felt and fixed in video 4). The same chat
window stays the front end of MedAssist for the whole course; only the brain behind it grows.
"""

from __future__ import annotations

import gradio as gr

from medassist.llm import client


def respond(message: str, history: list) -> str:
    """Answer one chat turn.

    Gradio passes the new user message plus the prior history. In video 3 we ignore history (no
    memory yet) and just send the single message to the model. Returns the reply string.
    """
    return client.chat([{"role": "user", "content": message}])


# The MedAssist chat UI. Gradio 6 ChatInterface uses the OpenAI-style {role, content} message
# format by default (the old type="tuples"/"messages" kwarg was removed in v6).
demo = gr.ChatInterface(
    fn=respond,
    title="MedAssist",
    description="An informational medical assistant. Not a substitute for professional care.",
)


def main() -> None:
    """Launch the Gradio app. Only called under __main__, never on import."""
    demo.launch()


if __name__ == "__main__":
    main()
