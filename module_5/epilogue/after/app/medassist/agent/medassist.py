"""medassist.agent.medassist - the ONE integrated MedAssist agent entry point.

Module 4 is the integration module. Modules 2 and 3 grew scattered parts (the LangGraph agent in
agent/graph.py, the tools in tools/, the RAG sources in rag/, mem0 memory, the guardrails, the
tracing). build_medassist() is THE single place those parts are wired together into one coherent
agent. Video 2 establishes the backbone: it builds the Module 3 agent (build_agent) as-is, so nothing
new behaves yet, but every later video in this module hangs its work off this one entry point.

Later videos in Module 4 grow this function:
  v3  registers the full tool set (web + local RAG + remote RAG + utilities + optional specialists)
  v4  tightens each tool's description for reliable selection
  v5  swaps in the one structured SYSTEM_PROMPT from agent/system_prompt.py
  v6  applies the grounding/citation policy
  v7  routes retrieval to local / remote / web
  v8  filters PII before anything is remembered
  v9  wraps guardrails around the whole flow (check_input / check_output on every path)
  v10 records one end-to-end trace per request
  v11 enforces the cost / latency budget
"""

from __future__ import annotations

from medassist.agent.graph import build_agent
from medassist.agent import graph as graph_mod
from medassist.agent.system_prompt import SYSTEM_PROMPT
from medassist.agent import routing
from medassist.guardrails import policy
from medassist.observability import trace


def remote_retrieve(query: str) -> str:
    """Look up passages in MedAssist's REMOTE public medical library (the Pinecone store), with sources.

    Use this for the public medical-textbook corpus when it is hosted remotely. Returns the retrieved
    passages each tagged with its source textbook so the answer can cite them. For the user's own
    UPLOADED private files use retrieve_local; for the local public index use retrieve.
    """
    # Imported lazily (like Module 3's public_retrieve) so the package imports without the
    # Haystack/Pinecone stack being pulled in at module load.
    from medassist.rag import remote as remote_mod

    results = remote_mod.remote_retrieve(query)
    return graph_mod._format_passages(
        results, "No relevant passages found in the remote medical library."
    )


def default_tools() -> list:
    """The full Module 4 tool set on the one agent: web + local RAG + remote RAG + utilities.

    Video 4 supplies the tightened, structured tools (clear name + disambiguating description + typed
    args_schema) from tools.agent_tools so the model selects reliably; each wraps the exact Module
    2/3/4 implementation. This is the plain Python list passed straight to create_react_agent(model,
    tools); LangGraph needs no registry object (Step 2 web-validation: tools are a plain list and the
    @tool name/description + args_schema is what the model reads to choose).
    """
    from medassist.tools import agent_tools

    return agent_tools.agent_tools()


def specialist_tools(
    summarizer_dir: str, classifier_dir: str, classifier_labels: list | None = None
) -> list:
    """The Module 5 fine-tuned specialists as agent tools, filling the Module 4 optional slots.

    Returns two structured @tool functions registered by EXACT name - `summarize` and `classify` -
    that wrap the trained LoRA specialists (specialists.summarizer.summarize and
    specialists.classifier.classify). These are passed to build_medassist(specialists=...) so the
    integrated agent can DELEGATE: call classify to tag/route a question and summarize to condense
    retrieved passages before answering. classify also surfaces whether the question touches a
    sensitive topic so the answer can carry an extra-care note (V9.2).

    The adapter dirs point at the saved LoRA artifacts from v4 / v7. The labels are the classifier's
    label set (defaults to the data_clf.LABELS routing set). The specialists are imported lazily so
    importing this package never loads transformers/peft.

    Module 5 epilogue: each @tool body branches on aws_serving.serving_backend() BY EXACT NAME. On
    "aws" it calls the in-account Bedrock summarizer / SageMaker classifier endpoint instead of the
    local LoRA specialists; on "local" (the default) it keeps calling summarizer_mod.summarize /
    classifier_mod.classify exactly as before. The @tool name, description, and args_schema never
    change, so build_medassist, the delegation policy, and the agent graph do not change either.
    """
    from langchain_core.tools import tool
    from pydantic import BaseModel, Field

    from medassist.config import get_settings
    from medassist.specialists import aws_serving
    from medassist.specialists import classifier as classifier_mod
    from medassist.specialists import summarizer as summarizer_mod
    from medassist.specialists.data_clf import LABELS as DEFAULT_CLF_LABELS

    labels = list(classifier_labels) if classifier_labels is not None else list(DEFAULT_CLF_LABELS)
    # Topics that warrant an extra-care note when the classifier routes to them. The "web" / current
    # bucket (recalls, outbreaks, latest guidance) is the sensitive one here; extend as labels grow.
    sensitive_labels = {"web"}

    class _SummarizeArgs(BaseModel):
        text: str = Field(description="The retrieved medical passage(s) to condense before answering.")

    class _ClassifyArgs(BaseModel):
        text: str = Field(description="The user's medical question to tag / route.")

    @tool("summarize", args_schema=_SummarizeArgs)
    def summarize(text: str) -> str:
        """Condense a retrieved medical passage into a short, faithful summary before answering.

        Use this AFTER retrieving passages, to shorten long context into the key facts the answer
        needs. It is the fine-tuned LoRA summarizer, faster and cheaper than asking the general model
        to summarize.
        """
        if aws_serving.serving_backend() == "aws":
            return aws_serving.bedrock_summarize(
                text, get_settings().bedrock_summarizer_arn, region=get_settings().aws_region
            )
        return summarizer_mod.summarize(text, summarizer_dir)

    @tool("classify", args_schema=_ClassifyArgs)
    def classify(text: str) -> str:
        """Tag a medical question with its retrieval source (local / remote / web) and a care flag.

        Use this FIRST to decide where to look and whether the topic is sensitive. Returns the label
        plus a confidence and, when the topic is sensitive, an extra-care note for the answer. It is
        the fine-tuned LoRA classifier, faster and cheaper than asking the general model to route.
        """
        if aws_serving.serving_backend() == "aws":
            label, confidence = aws_serving.sagemaker_classify(
                text,
                get_settings().sagemaker_classifier_endpoint,
                labels,
                region=get_settings().aws_region,
            )
        else:
            label, confidence = classifier_mod.classify(text, classifier_dir, labels)
        note = " [extra-care: sensitive/current topic]" if label in sensitive_labels else ""
        return f"label={label} confidence={confidence:.2f}{note}"

    return [summarize, classify]


def build_medassist(tools: list | None = None, specialists: list | None = None):
    """Build THE one integrated MedAssist agent with the full tool set.

    This is the single entry point for the whole app: every tool, RAG source, memory write, and
    guardrail check is reached through the agent built here.

    tools defaults to default_tools() (web + local RAG + remote RAG + utilities). specialists is the
    OPTIONAL specialist slot list (Module 5 fills it with the summarizer/classifier tools): if a
    specialist is present it is appended to the tool list; if absent (None or empty) the agent runs
    without it and nothing breaks. Returns a compiled LangGraph react agent; call
    .invoke({"messages": [...]}) to run a turn.
    """
    tool_list = list(tools) if tools is not None else default_tools()
    if specialists:
        tool_list.extend(specialists)
    # Video 5: the integrated agent reads the ONE structured SYSTEM_PROMPT (persona, scope, tool
    # policy, refusals), not the scattered Module 1 to 3 fragments.
    return build_agent(tools=tool_list, prompt=SYSTEM_PROMPT)


def run_medassist(user_message: str) -> str:
    """Build the integrated agent, run one user message, and return the final answer string.

    This is the single answer contract the Gradio app drives (app.respond): one user turn in, one
    answer string out, through the one integrated agent.

    Video 9: guardrails wrap THIS one entry point, so every path is screened regardless of which
    tools/specialists fire in between. check_input screens the user message before the agent runs
    (a diagnosis or jailbreak request is refused without ever reaching the model); check_output
    screens the reply before it is returned. Because every caller goes through run_medassist, the
    guardrails hold on every path.

    Video 9 also fills the optional specialist slot for real: when both
    config.summarizer_adapter_dir and config.classifier_adapter_dir are set, specialist_tools(...)
    builds the summarize/classify @tools and build_medassist(specialists=...) appends them to the
    agent's tool list, so the model can select them by name. With neither adapter dir configured the
    agent runs exactly as before (no specialist slot filled, nothing breaks). Epilogue: those same
    @tools transparently call the in-account Bedrock/SageMaker backends when specialist_backend is
    "aws" - run_medassist itself does not change for that switch.

    Video 10: the whole turn runs inside ONE end-to-end trace (request_trace). Child spans record the
    components that fired - input guardrail, source routing, the model/agent call, output guardrail -
    so a run reads as one story. reset_traces() starts a fresh trace per request; get_trace_tree()
    after the call returns the single tree.
    """
    from medassist.config import get_settings

    trace.reset_traces()
    with trace.request_trace("request", question=user_message[:80]):
        with trace.trace("guardrail_input"):
            verdict_in = policy.check_input(user_message)
        if not verdict_in.allowed:
            return verdict_in.message

        with trace.trace("routing"):
            source = routing.route_source(user_message)

        settings = get_settings()
        specialists = None
        if settings.summarizer_adapter_dir and settings.classifier_adapter_dir:
            specialists = specialist_tools(settings.summarizer_adapter_dir, settings.classifier_adapter_dir)

        agent = build_medassist(specialists=specialists)
        with trace.trace("model_call", source=source):
            result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
        answer = result["messages"][-1].content

        with trace.trace("guardrail_output"):
            verdict_out = policy.check_output(answer)
        if not verdict_out.allowed:
            return verdict_out.message
        return answer
