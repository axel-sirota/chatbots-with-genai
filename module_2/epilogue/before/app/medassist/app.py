"""medassist.app - the Gradio chat UI in front of the agent.

The Gradio chat window has been the MedAssist front end since Module 1. Video 9 wraps the same
LangGraph react agent with guardrails on both sides: check_input screens the user message before
the model, check_output screens the reply before the user sees it. The window never changed; the
brain behind it grew across the module.

Video 12 adds the SCORECARD: an accordion in the same window that runs the fixed probe set through
the Module 1 baseline (llm.client.chat) and the finished Module 2 agent (graph.run_agent) and
renders the comparison. respond() is UNCHANGED this video; the agent swap happened in video 9.
"""

from __future__ import annotations

import gradio as gr

from medassist.agent import graph
from medassist.eval import scorecard
from medassist.guardrails import policy
from medassist.llm import client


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


def _chat_one(question: str) -> str:
    """Wrap the Module 1 baseline chat() (a messages-list call) as a single-question function."""
    return client.chat([{"role": "user", "content": question}])


def _table_cell(text: str) -> str:
    """Flatten a raw answer into a single Markdown table cell (newlines and pipes break a row)."""
    return text.replace("\n", " ").replace("|", "/")


def run_scorecard() -> str:
    """Run the fixed probe set through the Module 1 baseline and the Module 2 agent.

    Renders a Markdown table: one row per probe, both answers, and whether the agent added value
    (it answered and the probe favored tool use). Called on demand from the scorecard button, not
    on every chat turn, so opening the accordion never triggers extra model calls.
    """
    results = scorecard.score(chat_fn=_chat_one, agent_fn=graph.run_agent)
    lines = ["| Probe | Module 1 (chat) | Module 2 (agent) | Added value |", "|---|---|---|---|"]
    for r in results:
        added = "yes" if r.agent_added_value else "no"
        m1 = _table_cell(r.module1_answer)
        m2 = _table_cell(r.module2_answer)
        lines.append(f"| {r.question} | {m1} | {m2} | {added} |")
    return "\n".join(lines)


# The MedAssist chat UI. Gradio 6 ChatInterface uses the OpenAI-style {role, content} message
# format by default (the old type="tuples"/"messages" kwarg was removed in v6). Video 12 wraps the
# same ChatInterface in a Blocks layout and adds a scorecard accordion below it, run on demand.
with gr.Blocks(title="MedAssist") as demo:
    gr.ChatInterface(
        fn=respond,
        title="MedAssist",
        description="An informational medical assistant. Not a substitute for professional care.",
    )
    with gr.Accordion("Scorecard: Module 1 vs Module 2", open=False):
        scorecard_button = gr.Button("Run scorecard")
        scorecard_output = gr.Markdown()
        scorecard_button.click(fn=run_scorecard, outputs=scorecard_output)


def main() -> None:
    """Launch the Gradio app. Only called under __main__, never on import."""
    demo.launch()


if __name__ == "__main__":
    main()
