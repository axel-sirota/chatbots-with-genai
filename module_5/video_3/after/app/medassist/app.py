"""medassist.app - the Gradio chat UI in front of the agent.

The Gradio chat window has been the MedAssist front end since Module 1; it stays the running front end
through Module 4. Guardrails screen the input, the ONE integrated agent (build_medassist: semantic +
remote retrieval, routing, tools, memory, the persona) answers, guardrails screen the output. The
window never changed; the brain behind it grew. Module 3 added a local upload widget; Module 4 adds a
SCORECARD view (video 12) that runs the full probe set through the finished agent next to the bare
Module 1 baseline so the improvement is visible, closing the loop on the course's opening demo.
"""

from __future__ import annotations

import gradio as gr

from medassist.agent import medassist as medassist_agent
from medassist.eval import probes as probes_mod
from medassist.eval import scorecard
from medassist.guardrails import policy
from medassist.llm import client as llm_client
from medassist.memory.conversation import SYSTEM_PROMPT as M1_SYSTEM_PROMPT
from medassist.rag import local_upload


def respond(message: str, history: list) -> str:
    """Answer one chat turn through the full agent, with guardrails on both sides.

    Module 4: respond drives the ONE integrated agent (build_medassist via run_medassist), not the
    scattered Module 3 paths. check_input screens the user message (refuse diagnosis/jailbreak), then
    the integrated agent (web_search, the public semantic retrieve tool, the private retrieve_local
    tool, utilities, the MedAssist persona) answers, then check_output screens the reply. Returns the
    reply string (or a safe refusal). history is accepted for the Gradio signature; the agent carries
    its own context.
    """
    verdict_in = policy.check_input(message)
    if not verdict_in.allowed:
        return verdict_in.message

    answer = medassist_agent.run_medassist(message)

    verdict_out = policy.check_output(answer)
    if not verdict_out.allowed:
        return verdict_out.message
    return answer


def handle_upload(file_paths: list[str] | None) -> str:
    """Index uploaded files into the LOCAL (private) FAISS index and report what was attached.

    Files are read and embedded on this machine only; they are never sent to the remote store. The
    agent can then answer about them through its retrieve_local tool.
    """
    if not file_paths:
        return "No files attached."
    paths = file_paths if isinstance(file_paths, list) else [file_paths]
    local_upload.index_upload(paths)
    names = ", ".join(p.split("/")[-1] for p in paths)
    return f"Indexed locally (private, never sent remote): {names}"


def baseline_answer(question: str) -> str:
    """The bare Module 1 chatbot answer: one model call with the Module 1 persona, no tools/RAG.

    This is the baseline the scorecard compares the finished agent against (it cannot retrieve, search,
    or use uploaded files - it only knows its training data).
    """
    return llm_client.chat(
        [{"role": "system", "content": M1_SYSTEM_PROMPT}, {"role": "user", "content": question}]
    )


def run_scorecard(baseline_fn=None, finished_fn=None) -> list[list[str]]:
    """Run the full probe set through the Module 1 baseline and the finished MedAssist (video 12).

    Returns rows [kind, question, baseline answer, finished answer, "agent improved?"] for the
    scorecard table. baseline_fn / finished_fn are injected so a test can mock them at the model
    boundary; they default to baseline_answer and medassist_agent.run_medassist.
    """
    baseline_fn = baseline_fn or baseline_answer
    finished_fn = finished_fn or medassist_agent.run_medassist
    rows = scorecard.score_probes(baseline_fn, finished_fn, probes=probes_mod.PROBES)
    return [
        [r.kind, r.question, r.baseline_answer, r.finished_answer, "yes" if r.agent_added_value else "-"]
        for r in rows
    ]


# The MedAssist UI: the chat window, the local upload widget, and the Module 4 scorecard view.
# gr.Blocks lets them sit together. Gradio 6 chat uses the OpenAI-style {role, content} format.
with gr.Blocks(title="MedAssist") as demo:
    gr.Markdown(
        "# MedAssist\n"
        "An informational medical assistant. Not a substitute for professional care.\n\n"
        "Attach a file to ask about it privately - uploads are indexed locally and never sent to the "
        "remote store."
    )
    with gr.Row():
        upload = gr.File(label="Attach files (indexed locally)", file_count="multiple", type="filepath")
        upload_status = gr.Markdown("")
    upload.change(fn=handle_upload, inputs=upload, outputs=upload_status)
    gr.ChatInterface(fn=respond)

    with gr.Accordion("Scorecard: Module 1 baseline vs the finished MedAssist", open=False):
        gr.Markdown(
            "Run the full probe set through the bare Module 1 chatbot and the finished integrated "
            "agent to see the improvement (grounded + cited answers, current web facts, private-file "
            "answers, reliable refusals)."
        )
        score_btn = gr.Button("Run the scorecard")
        score_table = gr.Dataframe(
            headers=["kind", "question", "Module 1 baseline", "finished MedAssist", "agent improved?"],
            label="probe results",
        )
        score_btn.click(fn=run_scorecard, inputs=None, outputs=score_table)


def main() -> None:
    """Launch the Gradio app. Only called under __main__, never on import."""
    demo.launch()


if __name__ == "__main__":
    main()
