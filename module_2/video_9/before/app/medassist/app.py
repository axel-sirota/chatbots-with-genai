"""medassist.app - the Gradio chat UI in front of the agent.

The Gradio chat window has been the MedAssist front end since Module 1. The window never changes;
the brain behind it grows across the module. By video 8 that brain is the LangGraph react agent with
the full toolset (web_search, file_search, and the small utilities), so respond() now drives the
agent through graph.run_agent instead of replaying a flat messages list.
"""

from __future__ import annotations

import gradio as gr

from medassist.agent import graph


def respond(message: str, history: list) -> str:
    """Answer one chat turn through the Module 2 LangGraph agent.

    respond() hands the user message to graph.run_agent, which builds the react agent (web_search,
    file_search, the small utilities, the MedAssist persona) and returns the final answer string.
    history is accepted for the Gradio signature; the agent carries its own conversation context.
    """
    return graph.run_agent(message)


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
