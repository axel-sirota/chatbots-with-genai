"""medassist.app - the Gradio chat UI in front of the call layer.

Video 3 (gradio-chat) turns the one-shot chat(messages) call into a browser back-and-forth. There is
no memory yet: each turn is still independent (that gap is felt and fixed in video 4). The same chat
window stays the front end of MedAssist for the whole course; only the brain behind it grows.
"""

from __future__ import annotations

import gradio as gr

from medassist.guardrails import policy
from medassist.llm import client
from medassist.memory import conversation


def respond(message: str, history: list) -> str:
    """Answer one chat turn, with memory, the MedAssist persona, and guardrails on both sides.

    Video 9 wraps the same call path in a deterministic safety layer: check_input screens the user
    message before the model ever runs (refuse a diagnosis request or a jailbreak), and check_output
    screens the reply before the user sees it (refuse a personalized diagnosis or specific dosing).
    The system prompt still helps, but it is no longer the only thing keeping MedAssist in its
    informational lane.

    Gradio passes the new user message plus the prior history (a list of {role, content} dicts). We
    start a fresh messages list seeded with SYSTEM_PROMPT, replay the history, append the new user
    turn, and send the whole list - so the model remembers the conversation and stays in the
    MedAssist persona. Returns the reply string (or a safe refusal).
    """
    verdict_in = policy.check_input(message)
    if not verdict_in.allowed:
        return verdict_in.message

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
    answer = client.chat(messages)

    verdict_out = policy.check_output(answer)
    if not verdict_out.allowed:
        return verdict_out.message
    return answer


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
