---
title: MedAssist
emoji: 🩺
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.19.0
app_file: app.py
python_version: "3.12"
suggested_hardware: cpu-upgrade
pinned: false
---

# MedAssist reference_app (Hugging Face Space)

The canonical, runnable MedAssist application, packaged as a Hugging Face Gradio Space. The YAML
block at the very top of this file is the Space configuration the build reads: `sdk: gradio` selects
the managed Gradio runtime, `sdk_version` pins the Gradio version, `app_file: app.py` names the entry
point at the repo root, and `python_version` pins the interpreter. (Validated against the Spaces
Configuration Reference, https://huggingface.co/docs/hub/spaces-config-reference, 2026-06-24.)

This is the single source of truth the course teaches toward: the finished product. Course videos and
notebooks are derived LATER as slices of this app; they do not drive it. Module 7 takes this finished
app off the laptop and puts it on the internet as a public Space; it does NOT change the bot's brain.

## Deploy it as a Space (Module 7 video 3)

A Gradio Space is a git repo. The build reads the frontmatter above, installs `requirements.txt`
(exact pins, reproducible), and runs `app.py`, which imports the inherited Gradio app from the
`medassist` package and serves the SAME chat window MedAssist has had since Module 1.

```
# create the Space (UI or huggingface_hub), then push this repo to it:
git remote add space https://huggingface.co/spaces/<owner>/medassist
git push space main
# the Space builds from the frontmatter and comes live at:
#   https://huggingface.co/spaces/<owner>/medassist
```

The corpus (assets/medical_textbooks/) is NOT committed to the Space repo; the index is rebuilt on
start (see "Hardware and persistence"). Secrets are set as Space Secrets, never committed (see below).

## Hardware and persistence (Module 7 video 5)

`suggested_hardware: cpu-upgrade` in the frontmatter. MedAssist is CPU-bound at request time: the LLM
call is a remote API (OpenAI via LiteLLM), so no GPU is needed. `cpu-basic` works; `cpu-upgrade` gives
the embedding model (all-MiniLM-L6-v2, used to build the FAISS index on start) more headroom on cold
start. A GPU tier would be wasted money here. (Validated against the Spaces Configuration Reference and
Spaces GPUs docs, 2026-06-24.)

The Space filesystem is EPHEMERAL. Each Space gets non-persistent disk that is WIPED on every restart
or rebuild; the old "Persistent Storage" feature has been discontinued (the `suggested_storage`
frontmatter is now ignored), and durable data now lives in Storage Buckets (HF Mount) mounted at a
path. MedAssist does NOT depend on durable local disk: the FAISS index is built IN MEMORY from the
corpus on start (`medassist.deploy.startup.ensure_index_ready` -> `medassist.rag.retrieve.get_index`),
so a wiped filesystem is a non-event - the index is simply rebuilt. The corpus itself is read from the
mounted/cloned `assets/`; if you prefer not to rebuild on every cold start, mount a Storage Bucket with
a prebuilt index, but the default and tested path is rebuild-on-start. Private per-session uploads
(video 6) are intentionally in-process only and are GONE on restart by design - a stranger's PII must
never persist into shared, durable storage.

Sources: Disk usage on Spaces (https://huggingface.co/docs/hub/en/spaces-storage); Storage Buckets for
Spaces (https://huggingface.co/changelog/storage-buckets-for-spaces).

## What it is

MedAssist is a medical-knowledge chatbot, informational and not diagnostic. It is built in slices,
one per course module, all inside the one `medassist/` package:

- Module 1: OpenAI call layer, Gradio chat, simple memory + system prompt, a serper.dev web_search
  function, a local FAISS file_search over the MedQA corpus.
- Module 2: LiteLLM provider-swap, the LangGraph react agent, mem0 memory, guardrails, observability,
  small utility tools.
- Module 3: real semantic retrieval (RAG) - embeddings, a local FAISS index, the semantic `retrieve`
  tool, a remote Pinecone + Haystack store (config-selected local vs remote), a local upload widget
  that indexes attached files privately, and DeepEval RAG scoring + a tuning sweep.
- Module 4: the integration layer (routing, end-to-end trace, budget) over the RAG stack.
- Module 5: PEFT/LoRA fine-tuned specialists (a FLAN-T5 summarizer + an encoder classifier).
- Module 6: the chatbot / researcher two-agent split with a typed handoff and a cross-agent trace.
- Module 6.5 (OPTIONAL): the compliance-grade Langfuse AUDIT trail across both agents.
- Module 7 (this slice): DEPLOY to a Hugging Face Space - the entry point, pinned requirements, this
  Space frontmatter, env-based secrets, ephemeral-fs persistence, multi-user session isolation, and a
  Docker Space variant. The bot's brain is unchanged.
- Module 8 (later): the AWS-native, in-account, HIPAA-ready deployment.

## Layout

```
reference_app/module7/
  app.py                Space entry point (imports medassist.app.demo; the app_file)
  requirements.txt      installable, exactly pinned deps the Space build installs
  README.md             this file - the Space config frontmatter + docs
  Dockerfile            (v7) the Docker Space variant
  .env.example          OPENAI_API_KEY, SERPER_API_KEY, ... (copy to .env locally; Space Secrets live)
  plans/                this project's DoDs and the whole-app spec
  medassist/            the one package (llm, memory, tools, rag, agents, specialists, app)
  tests/unit/           unit tests (external APIs + the Hub mocked; no live calls)
```

## Run it locally

```
cd reference_app/module7
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in OPENAI_API_KEY + SERPER_API_KEY
python app.py               # launches the Gradio chat exactly as the Space will
pytest tests/unit -q        # run the unit tests
```

The MedQA medical-textbook corpus is referenced from the course repo `assets/medical_textbooks/`
(gitignored; never committed here and never committed to the public Space repo). The learner-facing
load path is the Hugging Face mirror MedRAG/textbooks.

## Status

- Module 7: deploy packaging built green against `plans/DEFINITION_OF_DONE_module7.md`. The light
  unit checks (entry import, pin check, no-hardcoded-keys scan, index-rebuild smoke, session-isolation
  smoke, Dockerfile lint) are green; all providers and the Hub are mocked in the unit layer (no live
  calls). The live-Space steps (create + push, set Secrets, pick hardware, two-user check, Docker
  variant, scored share) are MANUAL, done on camera against the real Space URL with HF credentials.
