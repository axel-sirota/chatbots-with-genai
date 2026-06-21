# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

This is the materials repo for the Dometrain course **MedAssist** (working title "Let's Build It:
Chatbots with Generative AI"). It is a **video course recorded on camera**, NOT a software product
and NOT an SDD/kryla repo (no `.claude/pipeline.yaml` + `.claude/markers/` pair). Normal git
practice applies; work on `main` is fine. Do not invoke any `/request` / `/specify` / `/skeleton`
SDD ceremony here.

The course builds ONE application, **MedAssist** (a medical-assistant chatbot), **incrementally**
across modules. Each module is a sequence of videos; the app grows video by video. The instructor
(Axel) records on camera: presents concept slides, explains concepts in notebooks, then builds the
next slice of the app live.

The full course design lives in `new_version/plans/MedAssist_Module_*.md` (8 modules + optional 6.5).
Per-module build plans live in `plans/module<N>/`.

## How Axel likes a course (the teaching philosophy - READ FIRST)

- **One product, built incrementally.** There is a single running app (MedAssist) that gets better
  every video. Nothing is a throwaway toy; each video advances the same codebase toward the finished
  product shown in the very first demo video.
- **Problem-first, felt pain.** Introduce each capability by first showing the app fall short without
  it (the keyword search that misses meaning, the agent that loops forever, the generalist that is
  slow and costly). The learner should FEEL the problem before the solution arrives.
- **Diagrams are the primary teaching device.** Favor diagram-first explanation everywhere. Most
  concepts are taught with a Mermaid diagram before any code. A concept without a diagram is the
  exception, not the rule.
- **Concepts are explained in notebooks; the product is built in app code.** Notebooks are the
  explainer layer (how an API behaves, what an embedding is, how memory grows). The app is the
  spine that carries the concept into the real product.
- **Slides set up the concept.** Short HTML decks (we generate them) present the idea before the
  build. Slides are teaching material the instructor presents, not something the learner fills in.
- **Every module ends scored in Gradio.** The same Gradio UI from Module 1 runs throughout; each
  module re-runs a probe set against the previous baseline so the improvement is visible.
- **Every module has a Bedrock epilogue.** The main track uses OpenAI and local/third-party tools;
  the epilogue migrates that module's work into AWS (Bedrock model, Knowledge Base, SageMaker,
  ECS), building toward a HIPAA-ready in-account deployment by the end of the course.
- **No AI-tells.** Plain ASCII in all authored content: no em dashes, no en dashes, no Unicode
  multiplication sign, no bare `---` markdown separators. Emojis in headers are fine.

## The artifact model (READ BEFORE BUILDING ANY VIDEO)

The course unit is **module -> video**. Folders live at the repo root: `module_<N>/video_<K>/`.
Video counts per module are NOT fixed in advance - do not hardcode them anywhere.

Each `module_<N>/video_<K>/` has two sides, `before/` and `after/`:

- **`before/`** = what the learner STARTS the video with:
  - `before/app/`       - the MedAssist code up to (NOT including) this video's work. A FULL,
    self-contained, runnable copy. Equal to the previous video's `after/app/`.
  - `before/notebooks/` - concept notebook(s), UNSOLVED: teaching cells ship as a bare `# None`
    placeholder the instructor fills live on camera. Used to explain the concept/issue this video
    tackles.
  - `before/slides/`    - the HTML concept deck we generate and present for this video. Slides live
    on the BEFORE side only (they are presented, not filled in).
- **`after/`** = the RESULT of the video:
  - `after/app/`        - the MedAssist code AFTER this video's work. A FULL, self-contained,
    runnable copy (the "solution" state of the app at the end of the video).
  - `after/notebooks/`  - the SAME notebook(s), SOLVED: every `# None` replaced with the real,
    runnable implementation. This is the instructor's on-camera fill reference.
  - (no `after/slides/` - slides are not filled in, so they have no after copy.)

A video omits any sub-folder it does not use:
- a demo/slide-only video (e.g. the opening "see the finished product") has only `before/slides/`.
- a no-new-concept video (e.g. pure Gradio wiring) has no `notebooks/` and no `slides/`, just app.

The **app is a full copy** in each `before/` and `after/` so any video folder runs on its own.
`before/app/` of video K is byte-identical to `after/app/` of video K-1. (Datasets/corpora are the
exception - see Shared assets below - because they are large; code is always copied.)

The **epilogue** is ONE video per module: `module_<N>/epilogue/` with a single `before/` (the
module's app on OpenAI) and `after/` (migrated to Bedrock), plus a Bedrock-API concept notebook and
a `before/slides/` Bedrock deck. No video_E1/E2/E3 split.

### Notebook rules (unsolved -> solved)
- `before/notebooks/` teaching cells are a bare `# None` (maximum blank canvas). No `# YOUR CODE`,
  no tiers, no signature-only stubs. Setup cells (pip install, imports, key load) are ALWAYS fully
  runnable in both before and after - only the conceptual/teaching code is `# None`.
- `after/notebooks/` is the same notebook cell-for-cell, with every `# None` filled and runnable.
- Each `# None` cell is preceded by a short markdown lead-in and an HTML-comment narration cue
  (`<!-- on camera: ... -->`) invisible in the rendered notebook.
- Concept notebooks are diagram-first: explain with a Mermaid diagram before the code.

## Shared assets

Datasets and corpora (medical files, the public corpus, fine-tuning datasets) live ONCE at a
repo-root `assets/` and are referenced by the apps - they are NOT copied into every `after/app/`.
This is the single exception to the full-copy rule, because corpora are large. Code is always
copied; data is shared. (Confirm the exact assets/ layout with Axel before first use.)

## Stack (the course's running tech)

- **Environment**: local laptop + Google Colab for notebooks; the main track runs on the learner's
  machine. The Bedrock epilogues and Module 7/8 move into AWS.
- **LLM**: OpenAI (chat completions) on the main track, via **LiteLLM** from Module 2 on so the
  provider is swappable; the Bedrock epilogues point LiteLLM at Claude on Bedrock.
- **Agent**: a hand-rolled loop first (to teach the mechanic), then **LangGraph** react agents.
- **Memory**: a raw messages list first, then **mem0** for persistent summarized memory.
- **Tools**: **serper.dev** web search, file search; small utility tools.
- **Retrieval (RAG)**: sentence-transformers embeddings, **FAISS** local, **Pinecone + Haystack**
  remote, **Bedrock Knowledge Base** in the epilogues; evaluated and tuned with **DeepEval**.
- **Fine-tuning**: **PEFT / LoRA** with Hugging Face - a FLAN-T5 seq2seq summarizer and an encoder
  classifier; served via Bedrock Custom Model Import and SageMaker endpoints in-account.
- **Multi-agent**: a conversational chatbot + a researcher sub-agent with a typed handoff.
- **Observability**: lightweight tracing, then **Langfuse** for a compliance-grade audit trail.
- **UI**: **Gradio** throughout.
- **Deploy**: Hugging Face **Spaces** (Gradio then Docker Space), then **Docker + ECR + ECS/Fargate
  + Terraform + Grafana**; HIPAA-ready in-account capstone.

## The build pipeline (per video)

Each video is produced in this order. Research is a hard precondition; do not build a video's
artifacts before its plan exists and is verified.

```
1. research the video      -> a per-video build plan in plans/module<N>/video_<K>.md
2. verify the plan         -> the plan matches this CLAUDE.md model (must PASS before build)
3. build before/after      -> app before/after, concept notebook (unsolved + solved), slides
4. build diagrams          -> fill each <!-- DIAGRAM --> placeholder as a Mermaid .mmd
5. validate                -> before/app == prior after/app; notebooks unsolved/solved correct;
                              app runs; AI-tells clean
```

NOTE: the `.claude/commands` and `.claude/skills` are being adapted from the previous
topic/Colab-pair model to this module/video before/after model. Until that adaptation is approved
and complete, treat this CLAUDE.md as the authoritative description of the model and confirm
command behavior against it.

## Repo layout

- `module_<N>/video_<K>/{before,after}/{app,notebooks,slides}` - the course content (canonical).
  `module_<N>/epilogue/{before,after}/...` - the per-module Bedrock epilogue (one video).
- `assets/` - shared datasets/corpora referenced by the apps (not copied per video).
- `plans/` - build plans. `plans/module<N>/` holds the per-video plans + a module overview.
- `new_version/plans/MedAssist_Module_*.md` - the source course design (8 modules + 6.5).
- `old_version/` - the previous course (the flat `notebooks/`, the `medical-rag-chatbot/` submodule,
  the old `ecs-deployment/`), preserved for possible reuse. (Move staged, not yet done.)

## House rules (from the global CLAUDE.md, reinforced here)

- **Sequential tool calls only** - never batch independent tool calls in parallel unless Axel
  explicitly approves that specific batch in his own words.
- **Plan before non-trivial work**: write the plan into `plans/` and get approval before executing.
- **Python via virtualenv**: run `.venv/bin/python3 ...`, never bare `python3`; pip via
  `.venv/bin/python3 -m pip`. Add any installed package to `requirements.txt`.
- **Terraform** (Module 8 + epilogues): `terraform init` for new modules; `plan` writes to a
  gitignored `terraform_plans/{datetime}.tfplan` and every `apply` runs against a saved plan. Never
  run `terraform destroy` and never delete `.tfstate`.
- **Diagrams are central** - favor diagram-first explanations everywhere.
