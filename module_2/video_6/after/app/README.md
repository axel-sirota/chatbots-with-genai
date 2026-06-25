# MedAssist reference_app

The canonical, runnable MedAssist application. This is the single source of truth the course
teaches toward: the finished product. Course videos and notebooks are derived LATER as slices of
this app; they do not drive it.

This is a self-contained Python project (its own `plans/`, package, and tests). It shares the
course repo's git but is otherwise standalone.

## What it is

MedAssist is a medical-knowledge chatbot, informational and not diagnostic. It is built in slices,
one per course module, all inside the one `medassist/` package:

- Module 1: OpenAI call layer, Gradio chat, simple memory + system prompt, a serper.dev
  web_search function, a local FAISS file_search over the MedQA corpus.
- Module 2 (this slice): the call layer is routed through LiteLLM so the provider is a swappable
  string. The model id carries a provider/ prefix (openai/gpt-4o-mini), and switching providers is
  a one-line config change. Also: a hand-rolled agent loop and a LangGraph react agent.
- Modules 3-8 (later): mem0 memory, Pinecone/Haystack remote RAG, PEFT fine-tuned specialists,
  chatbot/researcher split, Langfuse audit, Bedrock, and deploy.

## Layout

```
reference_app/
  pyproject.toml        installable package + pinned deps
  .env.example          OPENAI_API_KEY, SERPER_API_KEY (copy to .env)
  plans/                this project's DoDs and the whole-app spec
  medassist/            the one package (llm, memory, tools, rag, agents, specialists, app)
  tests/unit/           unit tests (external APIs mocked)
```

The `rag/`, `agents/`, `specialists/` packages are placeholders now; later modules fill them.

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

- Module 1: DoD written (`plans/DEFINITION_OF_DONE_module1.md`); project scaffolded; code not built
  yet (waves pending).
