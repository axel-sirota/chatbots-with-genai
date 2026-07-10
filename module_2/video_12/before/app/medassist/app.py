"""medassist.app - the Gradio chat UI in front of the agent.

The Gradio chat window has been the MedAssist front end since Module 1. Video 9 wraps the same
LangGraph react agent with guardrails on both sides: check_input screens the user message before
the model, check_output screens the reply before the user sees it. The window never changed; the
brain behind it grew across the module.
"""

from __future__ import annotations

import gradio as gr

from medassist.agent import graph
from medassist.guardrails import policy


def respond(message: str, history: list) -> str:
    """Answer one chat turn through the full Module 2 agent, with guardrails on both sides.

    check_input screens the user message (refuse diagnosis/jailbreak), then the LangGraph agent
    (web_search, file_search, utilities, the MedAssist persona) answers, then check_output screens
    the reply. Returns the reply string (or a safe refusal). history is accepted for the Gradio
    signature; the agent carries its own conversation context.
    """
    verdict_in = policy.check_input(message)
    if not verdict_in.allowed:
        return verdict_in.message

    answer = graph.run_agent(message)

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
