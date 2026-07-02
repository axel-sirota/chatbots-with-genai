"""medassist.app - the Gradio chat UI in front of the call layer.

Video 3 (gradio-chat) turns the one-shot chat(messages) call into a browser back-and-forth. There is
no memory yet: each turn is still independent (that gap is felt and fixed in video 4). The same chat
window stays the front end of MedAssist for the whole course; only the brain behind it grows.
"""

from __future__ import annotations

import gradio as gr

from medassist.config import get_settings
from medassist.llm import bedrock_client, client
from medassist.memory import conversation


def call_model(messages: list[dict]) -> str:
    """Dispatch to the configured LLM provider, same messages list either way.

    Epilogue (bedrock-same-calls): MEDASSIST_LLM_PROVIDER selects "openai" (default) or "bedrock" -
    a config-only switch, no other change to the chat loop (DoD VE.2).
    """
    if get_settings().llm_provider == "bedrock":
        return bedrock_client.chat(messages)
    return client.chat(messages)


def respond(message: str, history: list) -> str:
    """Answer one chat turn, with memory and the MedAssist persona.

    Gradio passes the new user message plus the prior history (a list of {role, content} dicts).
    Video 4 threads them: we start a fresh messages list seeded with SYSTEM_PROMPT, replay the
    history, append the new user turn, and send the whole list - so the model remembers the
    conversation and stays in the MedAssist persona. Returns the reply string.
    """
    messages = conversation.new_conversation()
    for turn in history:
        # gradio history items are {"role": ..., "content": ...}; content may be a string or a
        # list of content blocks in gradio 6 - normalize to text.
        role = turn.get("role")
        content = turn.get("content")
        if isinstance(content, list):
            content = " ".join(
                block.get("text", "") for block in content if isinstance(block, dict)
            )
        if role == "user":
            conversation.add_user(messages, content)
        elif role == "assistant":
            conversation.add_assistant(messages, content)
    conversation.add_user(messages, message)
    return call_model(messages)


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
