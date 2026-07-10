"""medassist.app - the Gradio chat UI in front of the agent.

The Gradio chat window has been the MedAssist front end since Module 1; it stays the running front end
through Module 3. Guardrails screen the input, the LangGraph react agent (semantic retrieval + tools +
memory + the persona) answers, guardrails screen the output. The window never changed; the brain
behind it grew. Module 3 makes the UI clearer: an upload widget that indexes attached files LOCALLY
(private, never sent remote) so the agent can answer about them via its retrieve_local tool.
"""

from __future__ import annotations

import gradio as gr

from medassist.agent import medassist as medassist_agent
from medassist.guardrails import policy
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


# The MedAssist UI: the same chat window plus a local upload widget. gr.Blocks lets the upload sit
# alongside the chat. Gradio 6 chat uses the OpenAI-style {role, content} message format by default.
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


def main() -> None:
    """Launch the Gradio app. Only called under __main__, never on import."""
    demo.launch()


if __name__ == "__main__":
    main()
