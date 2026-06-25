"""medassist.app - the Gradio chat UI in front of the agent.

The Gradio chat window has been the MedAssist front end since Module 1. The window never changes;
the brain behind it grows across the module. By video 8 respond() drives the LangGraph react agent
through graph.run_agent. Video 9 wraps that same agent call in a deterministic safety layer:
check_input screens the user message before the agent ever runs (refuse a diagnosis request or a
jailbreak), and check_output screens the reply before the user sees it (refuse a personalized
diagnosis or specific dosing). The system prompt still helps, but it is no longer the only thing
keeping MedAssist in its informational lane.
"""

from __future__ import annotations

import gradio as gr

from medassist.agent import graph
from medassist.guardrails import policy


def respond(message: str, history: list) -> str:
    """Answer one chat turn through the Module 2 agent, with guardrails on both sides.

    check_input screens the user message (refuse diagnosis/jailbreak); on refusal we return the safe
    message and never call the agent. Otherwise graph.run_agent (web_search, file_search, the small
    utilities, the MedAssist persona) answers, then check_output screens the reply. Returns the reply
    string (or a safe refusal). history is accepted for the Gradio signature; the agent carries its
    own conversation context.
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
