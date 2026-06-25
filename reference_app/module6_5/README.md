# MedAssist reference_app

The canonical, runnable MedAssist application. This is the single source of truth the course
teaches toward: the finished product. Course videos and notebooks are derived LATER as slices of
this app; they do not drive it.

This is a self-contained Python project (its own `plans/`, package, and tests). It shares the
course repo's git but is otherwise standalone.

## What it is

MedAssist is a medical-knowledge chatbot, informational and not diagnostic. It is built in slices,
one per course module, all inside the one `medassist/` package:

- Module 1: OpenAI call layer, Gradio chat, simple memory + system prompt, a serper.dev web_search
  function, a local FAISS file_search over the MedQA corpus.
- Module 2: LiteLLM provider-swap, the LangGraph react agent, mem0 memory, guardrails, observability,
  small utility tools.
- Module 3 (this slice): real semantic retrieval (RAG). The `rag/` package adds embeddings +
  cosine similarity, a local FAISS index, a semantic `retrieve` tool that replaces the keyword
  file_search on the agent, a remote Pinecone + Haystack store for the public corpus (config-selected
  local vs remote), a Gradio upload widget that indexes attached files LOCALLY (private uploads via
  retrieve_local), a local-vs-remote comparison harness, and DeepEval RAG scoring + a metric-guided
  tuning sweep.
- Module 4: the integration layer (routing, end-to-end trace, budget) over the RAG stack.
- Module 5: PEFT/LoRA fine-tuned specialists (a FLAN-T5 summarizer + an encoder classifier).
- Module 6: the chatbot / researcher two-agent split with a typed handoff and a cross-agent trace.
- Module 6.5 (this slice, OPTIONAL): the compliance-grade Langfuse AUDIT trail. `observability/
  langfuse_audit.py` adds `audit_handler()` (the Langfuse `CallbackHandler`) and `audit_context(...)`
  (session / user / sources / cost via `propagate_attributes`); both agents attach the handler to
  their LangGraph invocation so every prompt, tool call, retrieval, specialist call, and decision is
  captured in one durable, searchable trace with audit metadata. The bot's brain is unchanged; this is
  auditability behind the same Gradio UI. The lightweight `observability/trace.py` stays alongside it.
- Modules 7-8 (later): Bedrock and deploy.

## Layout

```
reference_app/
  pyproject.toml        installable package + pinned deps
  .env.example          OPENAI_API_KEY, SERPER_API_KEY (copy to .env)
  plans/                this project's DoDs and the whole-app spec
  medassist/            the one package (llm, memory, tools, rag, agents, specialists, app)
  tests/unit/           unit tests (external APIs mocked)
```

The `rag/` package is the Module 3 retrieval brain (embeddings, faiss_store, retrieve, remote,
local_upload, compare, eval, tune). The `specialists/` package is a placeholder; later modules fill it.

## Run it locally (once the Module 1 slice is built)

```
cd reference_app
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # then fill in OPENAI_API_KEY + SERPER_API_KEY
python -m medassist.app     # launches the Gradio chat
pytest tests/unit -q        # run the unit tests
```

The MedQA medical-textbook corpus is referenced from the course repo `assets/medical_textbooks/`
(gitignored; the raw text is never committed here). The learner-facing load path is the Hugging
Face mirror MedRAG/textbooks.

## How it gets built

Each module has a `plans/DEFINITION_OF_DONE_module<N>.md` with objective, testable V-rows.
`/workflow-plan` reads a module's DoD and splits the V-rows into disjoint waves; each wave builds in
its own git worktree (parallel, disjoint files, a single merger), the ticket-ocr model. The DoD is
the gate: a slice is done when its V-rows pass.

## Status

- Module 6.5: built green against `plans/DEFINITION_OF_DONE_module6_5.md`. The Langfuse audit layer
  (`observability/langfuse_audit.py`) is wired into both agents; the unit suite (`tests/unit`) and the
  DeepEval suite (`tests/eval`, judge stubbed) are all green (145 passed). Langfuse is mocked in the
  unit layer (no live calls). Emitting to a real Langfuse instance needs `LANGFUSE_PUBLIC_KEY` /
  `LANGFUSE_SECRET_KEY`; the manual dashboard reconstruction (V2.5 / M6.5-J) is done on camera with a
  live instance.
