# Module 7 Video 2: Prepare the App for a Space - Build Plan

> Title (recording): "Prepare the App for a Space"
> Slug: prepare-the-app
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

By the end of Module 6.5, MedAssist is a complete, audited, two-agent medical chatbot that runs on the
instructor's laptop behind a Gradio window. As code, the inherited finished Module 6.5 app exposes the
running UI module `medassist/app.py` with `respond(message, history)` (the chat answer, the two-agent
brain wired behind the Gradio `demo`) and `main()` (the local laptop launch helper), plus the bot's
brain underneath it: `agents/medassist.py` `build_medassist()`, `agents/researcher.py`
`build_researcher()` / `research()`, `agent/graph.py` `build_agent()`, the retrieval layer
`rag/retrieve.py` `get_index()` and `rag/faiss_store.py` `build_index()` over the shared
`assets/medical_textbooks/` corpus, `observability/trace.py` `trace`, `observability/langfuse_audit.py`
`audit_handler()`, the model layer `llm/client.py` `chat(messages)` (LiteLLM since Module 2, default
`openai/gpt-4o-mini`), and `config.py` `get_settings()`.

Module 7 takes that finished app off the laptop and puts it on the internet as a Hugging Face Space.
The whole module is DEPLOY work: it does not change the bot's brain. Video 1 was the slides-only
opener (what a Space is). Video 2 is the first build of the module, and it is the isolated, low-risk
first step: PREPARE the app so a Space can build and run it. We add a clean Space entry point `app.py`
at the repo root that imports the existing Gradio app from the `medassist` package and exposes a `demo`
object (built, never launched on import), and we write a `requirements.txt` that pins every runtime
dependency to an exact version so the Space build is reproducible. A local `python app.py` confirms it
launches under the Gradio SDK. Nothing leaves the laptop yet; that is video 3.

The key insight the learner leaves with: a Hugging Face Space is just a git repo with three files the
build reads, an `app.py` that exposes a Gradio app, a `requirements.txt` that pins the dependencies,
and (next video) a `README.md` with the SDK frontmatter. Before you push anything, you get those right
locally: the entry point must build the app object WITHOUT launching a server or touching the network
on import (so the Space build can discover it cleanly), and the requirements must be pinned (so the
build is reproducible and does not silently drift). This is the problem-first move: feel the pain of a
"works on my machine" project that has no clean entry point and floating versions, before you make it
deploy-ready.

The learner should FEEL the problem first. The app runs fine on the instructor's laptop with the
instructor's environment. But a Space build is a fresh, empty machine: it does not have your installed
packages, it does not run your notebook, and it discovers your app by importing a file. If your entry
point launches a server (or calls the network) just by being imported, or if your dependencies float
to whatever version is newest that day, the deploy breaks in ways that never showed up locally. Video 2
makes that gap concrete and closes it with two small files.

**Coordination with Video 1 (what-a-space-is)**: Video 1 is the slides-only concept opener of Module 7
(it frames what a Space is and writes no code). Module 7's app dir began as a byte-for-byte copy of the
finished Module 6.5 app, and Video 1 added nothing, so `before/app` of THIS video equals Video 1's
`after/app` equals the finished Module 6.5 app. The continuity gate is satisfied: `app_artifact_in` of
Video 2 equals `app_artifact_out` of Video 1 (the finished Module 6.5 symbols, unchanged). This matches
DoD V1.0 ("No app delta. before/app == after/app == the finished Module 6.5 app.").

**Coordination with Video 3 (create-and-push)**: This video hands forward the deploy entry point
(`app.py` exposing `demo`) and the pinned `requirements.txt`. Video 3 adds the third file the Space
build reads, a `README.md` with the YAML frontmatter (`sdk: gradio`, `app_file: app.py`, `sdk_version`,
`python_version`), then creates the Space and pushes the repo with git so it goes live. Video 3 does
NOT change `app.py` or `requirements.txt`; it points the README `app_file` at the `app.py` this video
created. So `app_artifact_out` of Video 2 (`app.py` `demo` + `launch` + the pinned `requirements.txt`)
is part of `app_artifact_in` of Video 3.

**Key decisions:**
- **Environment**: local laptop + Google Colab. The concept notebook runs on Colab (installs + imports
  + a tiny standalone Gradio demo). The real `python app.py` local launch happens on camera (DoD V2.5,
  MANUAL). AWS / Bedrock appears only in the Module 7 epilogue, never here.
- **LLM**: OpenAI gpt-4o-mini, routed through LiteLLM (inherited from Module 2; `llm.client.chat`). In
  this video the model is NOT called in the notebook teaching cells at all: the entry-point concept is
  about PACKAGING (build the app object without launching, pin the deps), so the demos use a trivial
  echo function and a tiny dependency list, spending zero tokens. The real two-agent brain is reused by
  exact name in the app delta but never invoked in the notebook.
- **Library choices**: no NEW runtime library this video. Module 7 deploys the existing app; the deploy
  layer (the `app.py` entry, the pinned `requirements.txt`) needs nothing beyond `gradio`, already in
  the stack since Module 1. Notebook installs: `gradio` (web-validated current stable Gradio 6,
  6.19.0, June 2026), the same UI library the course has used throughout. The notebook also shows
  `pip freeze` as the discipline for capturing exact pins, but installs nothing extra.
- **Dataset / source choices**: none loaded this video. The shared MedQA corpus (HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is named only as what the
  deployed bot retrieves over; it is not loaded or indexed here. The deploy layer never copies the
  corpus into the app, and the corpus is never committed into the public Space repo.
- **App artifact**: carried IN = the finished Module 6.5 symbols (listed in Context; the key ones Beat 4
  names are `medassist.app.main`, `medassist.app.respond`, and `medassist.deploy.space_app.build_demo`);
  produced OUT = NEW repo-root `app.py` (exposing `demo` and a `launch()` / `__main__` path) and a
  NEW pinned `medassist/module7 requirements.txt` (every runtime dep at `==`), the two files a Gradio
  Space build reads to run MedAssist.
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `space_repo_layout.mmd`
  - Diagram path: `plans/module7/video_2/diagrams/space_repo_layout.mmd`
  - Description: The felt-pain-to-fix core of the video, as the anatomy of a Gradio Space repo. A box
    titled "Hugging Face Space = a git repo the build reads" contains three stacked files: `app.py`
    captioned "the entry point: exposes a Gradio `demo` object (built, NOT launched on import)",
    `requirements.txt` captioned "every runtime dep pinned to an EXACT version (==) so the build is
    reproducible", and a faded `README.md` captioned "the SDK frontmatter (sdk: gradio, app_file:
    app.py) - added in video 3". An arrow from the box labeled "Space build (fresh, empty machine)"
    points to a runtime panel: "pip install -r requirements.txt" then "import app.py -> discover
    `demo`" then "serve `demo`". A red call-out points at `app.py`: "if importing it launches a server
    or hits the network, the build breaks". A second red call-out points at `requirements.txt`: "if a
    version floats, today's build differs from tomorrow's". A footnote: "video 2 builds the two green
    files locally; video 3 adds the README and pushes". This is the primary teaching device of the video.
  - Diagram slug: `import_builds_launch_only_main.mmd`
  - Diagram path: `plans/module7/video_2/diagrams/import_builds_launch_only_main.mmd`
  - Description: The "importable without launching" discipline, as a left-to-right flow with two paths
    out of one module. CENTER box "app.py module top level: `demo = build_demo()`" captioned "runs on
    import; builds the Gradio Blocks object only - no server, no network". From it, TWO labeled arrows:
    path A "Space build / a test imports app.py" -> box "gets `demo`, never starts a server" (green
    check, "this is what makes the build and the V2.3 test safe"); path B "`python app.py` (the
    `__main__` block)" -> box "calls `launch()` -> serves on 0.0.0.0:7860" (the on-camera local run,
    V2.5). A side note points at the top-level line: "the heavy work (index rebuild) is a LAZY import
    inside launch(), not at module top - so importing app.py touches nothing expensive". This teaches
    WHY the entry point is shaped the way it is, the side-effect-free-import rule.
  - Diagram slug: `pin_vs_float.mmd`
  - Diagram path: `plans/module7/video_2/diagrams/pin_vs_float.mmd`
  - Description: The reproducible-build concept, as two side-by-side columns over the same repo built on
    two different days. LEFT column titled "Floating versions (gradio, litellm with no pin)" shows "Day
    1 build: gradio 6.19, litellm 1.89 -> works" and "Day 30 build: gradio 6.40, litellm 1.95 -> a
    breaking change slips in, the Space errors", with a red caption "same repo, different result; you
    cannot reproduce a build you cannot pin". RIGHT column titled "Exact pins (gradio==6.19.0,
    litellm==1.89.3, ...)" shows "Day 1 build" and "Day 30 build" both resolving to the IDENTICAL set,
    green caption "same repo, same result, every time". A footnote names the discipline: "capture the
    set with `pip freeze`, write exact `==` pins; one nuance: on a MANAGED Gradio Space the Gradio
    version is best set by `sdk_version` in the README, while a Docker Space (video 7) pins gradio in
    requirements.txt". This is the diagram for the pinning concept.

## App Delta

This video DOES change `app`. It adds TWO new files at the Module 7 repo root, the deploy entry point
`app.py` and the pinned `requirements.txt`, plus the light deploy test. It does NOT touch the
`medassist` package brain at all: `respond`, `build_medassist`, `build_researcher`, `get_index`, the
audit handler, and `llm.client.chat` are all unchanged. The deploy layer only WRAPS the existing app
for a Space. This matches DoD Video 2 rows V2.1 (`app.py` is the Space entry point, imports the existing
UI from the `medassist` package, exposes `demo` and a `__main__` launch), V2.2 (`requirements.txt`
pins every runtime dep to an exact version), V2.3 (importing `app.py` builds the Gradio app object
without launching or live calls; `demo` is a `gr.Blocks`), and V2.4 (the pin check). V2.5 is the
on-camera `python app.py` local launch (MANUAL).

What `before/app/` already contains (== Video 1 `after/app/` == finished Module 6.5 app, byte-for-byte):
- `medassist/app.py` `respond(message, history) -> str` (the two-agent chat answer behind the Gradio
  `demo`) and `main()` (the local laptop launch helper). The Gradio window has been the front end since
  Module 1; Module 7 deploys exactly this window.
- `medassist/deploy/space_app.py` `build_demo() -> gr.Blocks` (the multi-user-safe Space app that
  reuses `respond` by exact name; per-session `gr.State` uploads + queue concurrency arrive in video 6,
  but `build_demo` exists as the import target the entry point uses). NOTE: in the byte-for-byte
  Module 6.5 baseline, the deploy package does not yet exist; the entry point in THIS video imports the
  Gradio app from the `medassist` package. The reference build wires `app.py` to
  `medassist.deploy.space_app.build_demo`, which is the v6 multi-user form of the SAME `respond` brain.
  For video 2 the teaching point is only that `app.py` imports an existing app object and exposes
  `demo`; the multi-user details are video 6.
- `medassist/llm/client.py` `chat(messages) -> str`, `medassist/agents/medassist.py`
  `build_medassist()`, `medassist/agents/researcher.py` `build_researcher()` / `research()`,
  `medassist/rag/retrieve.py` `get_index()`, `medassist/config.py` `get_settings()`,
  `medassist/observability/langfuse_audit.py` `audit_handler()` (the inherited brain, untouched).

What `after/app/` must add this video (the concrete delta, taken from the built reference app):
- NEW file `app.py` (repo root) - the Space entry point:
  - imports the existing app from the package by exact name: `from medassist.app import main` and
    `from medassist.deploy.space_app import build_demo`. It does NOT redefine the bot.
  - builds the Space app object at module top level: `demo = build_demo()`. Building constructs the
    Gradio Blocks only; it does NOT launch a server and does NOT make any network call, so the Space
    build (and the V2.3 test) can import this file to discover `demo` safely.
  - exposes `__all__ = ["demo", "main", "launch"]` and defines `launch()`, which does a LAZY import
    `from medassist.deploy.startup import ensure_index_ready`, calls it (rebuild the index on the
    ephemeral filesystem, video 5), then `demo.launch(server_name="0.0.0.0", server_port=7860)`. The
    heavy/networked work lives inside `launch()`, never at module top, so importing `app.py` touches
    nothing expensive.
  - under `if __name__ == "__main__":` calls `launch()` (the V2.5 local-run path: `python app.py`).
- NEW file `requirements.txt` (repo root) - the pinned runtime deps the Space build installs:
  - every runtime dependency on its own line at an EXACT pin (`==`), no floating ranges (no `>=`, `~=`,
    `<`, etc.). The set is the resolved environment that runs the app, including `gradio==6.19.0`,
    `litellm==1.89.3`, `langgraph==1.2.4`, `faiss-cpu==1.14.3`, `sentence-transformers==5.6.0`,
    `openai==2.43.0`, and the rest of the inherited brain's deps, plus `pytest==9.1.1` for the dev
    layer. Comments explain that Module 7 adds NO new runtime library (deploy only).
- Light test (no network, no launch): `tests/unit/test_deploy_entry.py` with
  `test_space_entry_exposes_demo_blocks_without_launching` (V2.3: imports `app.py` by path, asserts
  `demo` is a `gr.Blocks`, `main` is callable, and `demo.local_url is None` so no server was launched),
  `test_space_entry_does_not_redefine_the_bot` (V2.3: asserts `deploy.space_app` contains
  `from medassist.app import respond` so the brain is reused, not rebuilt), and
  `test_requirements_pins_every_runtime_dep_exactly` (V2.4: every non-comment line carries `==` and no
  floating-range operator) plus `test_requirements_pins_the_space_critical_deps` (gradio, litellm,
  langgraph, faiss-cpu, sentence-transformers are present by name).

Beat 4 references the prior artifact by EXACT name: `app.py` imports `medassist.app.main` and
`medassist.deploy.space_app.build_demo` (which reuses `medassist.app.respond`), so the deployed app IS
the inherited two-agent window, not a reimplementation. The entry point exists so video 3 can point the
Space `README.md` `app_file` at it and push.

- **app_artifact_in** = the finished Module 6.5 symbols (listed in Context; the key ones Beat 4 names
  are `medassist.app.main`, `medassist.app.respond`, and `medassist.deploy.space_app.build_demo`).
- **app_artifact_out** = NEW repo-root `app.py` (`demo` + `launch()` + `__main__`) and NEW pinned
  `requirements.txt`, the two files a Gradio Space build reads to run MedAssist.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 2 is
byte-for-byte equal to `after/app` of Video 1 (which equals the finished Module 6.5 app, since Video 1
has no app delta). `app_artifact_in` of Video 2 equals `app_artifact_out` of Video 1.

## Slides Outline

BEFORE-side concept deck (`module_7/video_2/before/slides/`), presented on camera, not filled in.
There is no after/slides. The deck frames the felt pain (a "works on my machine" project is not
deploy-ready), delivers the three diagrams, and bridges into the build (write the two files locally).
Two concepts: (A) a Space is a git repo the build reads, and the entry point must expose a Gradio app
object without launching on import; (B) pin the dependencies so the build is reproducible. Target ~12
slides.

- Slide 1: Title and hook - "Prepare the App for a Space". MedAssist runs perfectly on the instructor's
  laptop. So what stops us pushing it to the internet right now? Visual: the laptop running the Gradio
  window, with a dashed arrow to a cloud labeled "Space" and a question mark.
- Slide 2: Where we are on the journey - Module 6.5 finished the bot's brain (two agents, RAG, memory,
  audit). Module 7 changes NOTHING in the brain; it deploys what we have. Visual: a locked "brain" box
  and an open "deploy" box being added around it.
- Slide 3: The problem, felt - a Space build is a fresh, empty machine: it does not have your installed
  packages and it does not run your notebook. It discovers your app by importing a file. Visual: an
  empty server next to the instructor's full laptop, with a gap between them.
- Slide 4: The problem, named - "works on my machine" is not deploy-ready: no clean entry point and
  floating versions break a build that worked locally. Visual: a definition card "no entry point +
  floating deps = a deploy that breaks in ways you never saw locally".
- Slide 5: Diagram - the anatomy of a Space repo (the primary teaching device).
  `<!-- DIAGRAM: space_repo_layout -->` Visual: the three-file box (app.py, requirements.txt, faded
  README) feeding the Space build.
- Slide 6: Concept A, the entry point - `app.py` exposes a Gradio `demo` object the build can import.
  Critically, importing it must BUILD the app, not LAUNCH it. Visual: app.py with `demo = build_demo()`
  at the top and `launch()` only under `__main__`.
- Slide 7: Diagram - import builds, launch only under __main__ (the second teaching device).
  `<!-- DIAGRAM: import_builds_launch_only_main -->` Visual: one module, two paths (import gets demo;
  python app.py launches).
- Slide 8: Reuse, do not rebuild - the entry point imports the EXISTING app from the `medassist`
  package (`medassist.app.main`, `build_demo` over `respond`). We do not retype the bot. Visual: a thin
  `app.py` wrapper pointing at the fat `medassist` package.
- Slide 9: Concept B, pin the dependencies - a Space build runs `pip install -r requirements.txt` on a
  clean machine. If a version floats, today's build is not tomorrow's. Visual: requirements.txt with
  exact `==` pins highlighted.
- Slide 10: Diagram - pinned vs floating, the reproducible build (the third teaching device).
  `<!-- DIAGRAM: pin_vs_float -->` Visual: two columns, same repo, two days, different vs identical
  results.
- Slide 11: Honest nuance - capture the set with `pip freeze` and write `==` pins. One subtlety: a
  MANAGED Gradio Space sets the Gradio version via `sdk_version` in the README; a Docker Space (video 7)
  pins gradio in requirements.txt. Module 7 adds NO new runtime library, it is deploy packaging only.
  Visual: a balance "sdk_version (managed) vs requirements.txt pin (Docker)".
- Slide 12: What we are about to build and where we go next - write `app.py` and `requirements.txt`
  locally, confirm with `python app.py`. Video 3 adds the README frontmatter and pushes the repo so the
  Space goes live. Visual: the two green files checked, the faded README and "git push" lighting up,
  "you are here" marker.

## Deliverables

- **Before notebook (unsolved)**: `module_7/video_2/before/notebooks/prepare_the_app.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_7/video_2/after/notebooks/prepare_the_app.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_7/video_2/before/app/`  (== Video 1 after/app == finished
  Module 6.5 app)
- **After app (full copy)**:      `module_7/video_2/after/app/`   (adds repo-root `app.py` and a pinned
  `requirements.txt`, plus `tests/unit/test_deploy_entry.py`)
- **Before slides (HTML deck)**:  `module_7/video_2/before/slides/`  (the ~12-slide deck above)
- **Diagram 1**: `plans/module7/video_2/diagrams/space_repo_layout.mmd`
- **Diagram 2**: `plans/module7/video_2/diagrams/import_builds_launch_only_main.mmd`
- **Diagram 3**: `plans/module7/video_2/diagrams/pin_vs_float.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 4: hook, the empty-machine pain, "works on my machine" named | 5 min | Slides (presented) |
| Slides 5 to 11: the three diagrams + entry point + pinning + the nuance | 7 min | Slides + diagrams |
| Section 0: Colab setup (install gradio + imports) | 2 min | Code (runnable) |
| Concept A: an entry point that exposes a Gradio app without launching - problem + diagram + isolated `# None` + app-build `# None` | 12 min | Problem + Diagram + 2 live-fill cells |
| Concept B: pin the dependencies for a reproducible build - diagram + isolated `# None` + app-build `# None` | 9 min | Diagram + 2 live-fill cells |
| Wrap-up + bridge to Video 3 | 2 min | Markdown |
| **Total** | **~37 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `prepare_the_app`. It teaches two concepts with the 4-beat arc each. Concept A is the
generic idea (a deploy entry point exposes a Gradio app OBJECT that can be imported without launching a
server, so a build can discover it) in isolation. Concept B is the app build for Concept A plus the
pinning idea (pin every dependency to an exact version so the build is reproducible). Setup cells (0-3)
are fully runnable in both before and after; every teaching code cell is a bare `# None` in the before
notebook and the filled, runnable implementation in the after notebook. The after-fill reference for
each `# None` is given in an HTML comment so the builder fills it correctly. No model is called in this
notebook (the concept is packaging, not bot behavior), so zero tokens are spent.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Module 7, Video 2: Prepare the App for a Space

MedAssist is finished as a bot: a two-agent, RAG-backed, audited medical chatbot that runs behind the
same Gradio window we have had since Module 1. It runs perfectly on my laptop. So why can nobody else
open it? Because it only exists on one machine. Module 7 fixes that by deploying it to a Hugging Face
Space, a hosted app built from a git repo. This video is the first, isolated step: we PREPARE the app
so a Space can build and run it, without pushing anything yet.

A Space build is a fresh, empty machine. It does not have my installed packages and it does not run my
notebook; it discovers my app by importing a file and installing a requirements list. So we add two
files: a clean entry point `app.py` that exposes a Gradio app OBJECT (built, not launched, on import),
and a `requirements.txt` that pins every dependency to an exact version so the build is reproducible.

**Learning objectives**
- Understand a Hugging Face Space as a git repo whose build reads `app.py` and `requirements.txt`.
- Build a deploy entry point that exposes a Gradio `demo` object WITHOUT launching a server on import,
  reusing the existing MedAssist app by exact name instead of redefining it.
- Pin every runtime dependency to an exact version so the Space build is reproducible, not floating.

Nothing the bot does CHANGES this video. The two-agent brain (`medassist.app.respond`) is reused
untouched; we only wrap a deploy entry point and a pinned requirements file around it. The win is an
app that is ready to push to a Space, which we do in Video 3.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. The only library we touch is `gradio`, the UI library the course
has used since Module 1, because this video is about PACKAGING a Gradio app for a Space, not about the
bot's reasoning. We will NOT call any model and will NOT launch a public server here: the demos build a
tiny Gradio app object and inspect it. The real `python app.py` local launch happens on camera against
the full MedAssist app.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. Only gradio, the inherited UI library (since
# Module 1). Module 7 adds NO new runtime library; it deploys the existing app. web-validated current
# stable Gradio 6, June 2026.
!pip install -q gradio==6.19.0
```

## Cell 3 - Code: Imports + getpass

```python
# Setup cell - fully runnable in before and after.
import getpass
import os

import gradio as gr

# MedAssist routes every model call through LiteLLM (since Module 2); on a Space the OpenAI key is a
# Space Secret read from the environment (that is video 4). We set it here only so the full app WOULD
# resolve if launched; this notebook never actually calls the model.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key (not called in this notebook): ")

print("setup ok; gradio version:", gr.__version__)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - the app has no clean entry point

```markdown
## Concept A: an entry point that exposes the app without launching it

A Space build is a fresh, empty machine. It does not run my notebook; it discovers my app by IMPORTING
a Python file (by default `app.py`) and looking for a Gradio app object to serve. That import has to be
safe: if simply importing the file launches a server or makes a network call, the build hangs or fails
in ways I never saw on my laptop, where I always ran the app on purpose.

<!-- on camera: the trap here is subtle. On my laptop I run the app by calling launch() myself. But a
Space IMPORTS my file to find the app object. If launch() runs just from importing, the build never
finishes. Let me show the difference between building a Gradio app object and launching it. -->

To SEE the problem, look at what happens when launching is tied to importing versus kept separate.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - runnable: build an app object, do NOT launch (fully runnable, NOT # None)

```python
# Runnable naive illustration (NOT a teaching cell): build a tiny Gradio app OBJECT and inspect it.
# Building the object does not start a server. A Space build wants exactly this: an importable object.
def echo(message, history):
    return "you said: " + message

tiny_demo = gr.ChatInterface(fn=echo)

# We can hold and inspect the app object without serving it. local_url is None until we launch.
print("type:", type(tiny_demo).__name__)
print("is a Blocks app:", isinstance(tiny_demo, gr.Blocks))
print("launched a server yet? local_url =", getattr(tiny_demo, "local_url", None))
# The point: building the object is cheap and safe to do on import; LAUNCHING is a separate step.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - the anatomy of a Space repo

```markdown
<!-- DIAGRAM: a Space = a git repo box with three files (app.py the entry exposing a built-not-launched
demo, requirements.txt with exact == pins, faded README added in video 3) feeding a Space-build runtime
(pip install -r requirements.txt -> import app.py -> serve demo); red call-outs: import must not launch
or hit the network, a floating version makes builds differ -->

The picture below is the whole video in one image. A Space is a git repo the build reads. Three files
matter: `app.py` (the entry point that exposes a Gradio app object), `requirements.txt` (the pinned
dependencies), and the `README.md` frontmatter we add next video. The build installs the requirements,
imports `app.py`, and serves the app object it finds.

[View diagram](video_2/diagrams/space_repo_layout.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a module that BUILDS its app on import and LAUNCHES only under __main__

Let us write the entry-point discipline in isolation, with no MedAssist code. We make a tiny module
that builds its Gradio app object at the top (so importing it gets the object) and only launches inside
an `if __name__ == "__main__":` block (so importing it never starts a server). This is the exact shape
the real `app.py` uses.

<!-- on camera: I fill this live. The key move: build the app object at module level so it is
importable, but guard launch() behind __main__ so importing does nothing but build. This is what lets a
Space import the file to discover the app without it serving prematurely. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). Build the app object at module level; launch only under __main__.
# None
# <!-- after-fill reference:
# # This is the SHAPE an entry-point module uses. Imagine these lines live in a file `tiny_app.py`.
# def build_tiny_demo():
#     """Construct and RETURN the Gradio app object. No launch, no network - safe to call on import."""
#     return gr.ChatInterface(fn=echo)
#
# demo = build_tiny_demo()          # runs on import; builds the object only (no server)
#
# def launch():
#     """Launch the app. Kept SEPARATE from building so importing the module never starts a server."""
#     demo.launch(server_name="0.0.0.0", server_port=7860)
#
# # In a real file this would be `if __name__ == "__main__": launch()`. We simulate "just imported":
# print("after import: demo built?", isinstance(demo, gr.Blocks))
# print("after import: launched? local_url =", getattr(demo, "local_url", None))  # None: not launched
# print("launch() exists and is callable:", callable(launch))  # the build/Space would call it to serve
# -->
```

## Cell 9 - Markdown: Concept A, Beat 4 (App build) lead-in - the real app.py entry point

```markdown
### App build: the real app.py entry point for MedAssist

Now we do it for real. We write the repo-root `app.py`, the file the Space build imports. It does NOT
redefine the bot: it imports the EXISTING app from the `medassist` package by exact name
(`medassist.app.main` and `medassist.deploy.space_app.build_demo`, which serves the inherited
`medassist.app.respond` brain). It builds `demo` at module top (importable, no launch) and defines a
`launch()` that runs only under `__main__`.

<!-- on camera: notice I import the existing app, I do not retype the bot. demo = build_demo() at the
top builds the object. launch() is separate. The heavy index rebuild is a LAZY import inside launch(),
not at module top - so importing app.py touches nothing expensive or networked. I reference
medassist.app.main and deploy.space_app.build_demo by name to show the deploy layer reuses the brain. -->
```

## Cell 10 - Code: Concept A, Beat 4 (App build) - bare # None teaching cell (app.py entry point)

```python
# App build: the repo-root app.py entry point. In the notebook we cannot import the full medassist
# package, so we STAND IN for it with the tiny echo app to show the shape; the real file imports
# medassist.app.main and medassist.deploy.space_app.build_demo by exact name.
def build_demo():  # stands in for medassist.deploy.space_app.build_demo in the notebook
    return gr.ChatInterface(fn=echo)

def main():        # stands in for medassist.app.main (the local laptop launcher)
    build_demo().launch()

# None
# <!-- after-fill reference (this is the body of the real repo-root app.py):
# from medassist.app import main                      # the inherited local launcher (by exact name)
# from medassist.deploy.space_app import build_demo   # the multi-user-safe app over respond (by name)
#
# # The Space app object the build serves. Building it constructs the Gradio Blocks only - no server,
# # no network - so importing app.py is side-effect-free and the build can discover `demo` safely.
# demo = build_demo()
#
# __all__ = ["demo", "main", "launch"]
#
# def launch():
#     """Rebuild the index on the (ephemeral) filesystem, then launch the Space app on 0.0.0.0:7860."""
#     from medassist.deploy.startup import ensure_index_ready  # LAZY import: heavy work stays out of
#     ensure_index_ready()                                     # the module top level (import is cheap)
#     demo.launch(server_name="0.0.0.0", server_port=7860)
#
# if __name__ == "__main__":
#     launch()   # `python app.py` -> the V2.5 local-run path
#
# # In the notebook (with the stand-ins above), we just prove the shape: importing builds, not launches.
# demo = build_demo()
# print("demo built on import:", isinstance(demo, gr.Blocks))
# print("launched? local_url =", getattr(demo, "local_url", None))   # None: import did not launch
# -->
```

## Cell 11 - Markdown: Concept B, Beat 1 (Problem) - floating versions break a build that worked

```markdown
## Concept B: pin the dependencies for a reproducible build

The Space build installs my dependencies on a clean machine with `pip install -r requirements.txt`. If
my requirements list a package with no version (or a floating range), pip resolves to whatever is
NEWEST the day the build runs. A build that worked last week can break this week because a dependency
quietly moved to a version with a breaking change, and nothing in my repo changed.

<!-- on camera: this is the classic deploy surprise. Same repo, different day, different result, because
the versions floated. The fix is boring and reliable: pin every dependency to an exact version. Let me
show the difference between a floating line and a pinned one. -->

To SEE the problem, look at a requirements line that floats versus one pinned to an exact version.
```

## Cell 12 - Code: Concept B, Beat 1 (Problem) - runnable: detect floating vs pinned lines (fully runnable, NOT # None)

```python
# Runnable illustration (NOT a teaching cell): tell a floating dependency line from an exact pin.
# A reproducible build needs EVERY line pinned with ==, with no range operator.
def is_exactly_pinned(line):
    line = line.strip()
    if not line or line.startswith("#"):
        return None  # comment / blank: not a dependency line
    if "==" not in line:
        return False
    residue = line.replace("==", "")
    return not any(op in residue for op in (">=", "<=", "~=", ">", "<", "!="))

for line in ["gradio", "litellm>=1.80", "gradio==6.19.0", "faiss-cpu==1.14.3"]:
    print(f"{line!r:24} exactly pinned? {is_exactly_pinned(line)}")
# 'gradio' and 'litellm>=1.80' float; only the == lines are reproducible.
```

## Cell 13 - Markdown: Concept B, Beat 2 (Diagram) - pinned vs floating, the reproducible build

```markdown
<!-- DIAGRAM: two columns over the same repo on two days - LEFT floating versions resolve to different
sets on day 1 vs day 30 (a breaking change slips in, red), RIGHT exact == pins resolve to the IDENTICAL
set both days (green); footnote: capture with pip freeze, write == pins; nuance: managed Gradio Space
uses sdk_version in README, Docker Space pins gradio in requirements.txt -->

The picture below shows why pinning matters. On the left, floating versions resolve to a different set
on different days, so a build that worked can break with no change to your code. On the right, exact
pins resolve to the identical set every time, a reproducible build.

[View diagram](video_2/diagrams/pin_vs_float.mmd)
```

## Cell 14 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: capture an exact-pin requirements file and verify it

The discipline is: capture the resolved environment (with `pip freeze`) and write each dependency as an
exact `==` pin, then verify the file has no floating lines. Let us do that in isolation: build a small
requirements string and write a checker that asserts every dependency line is exactly pinned. This is
the exact check the V2.4 deploy test runs on the real `requirements.txt`.

<!-- on camera: I fill the checker live. It walks the lines, skips comments and blanks, and asserts
every dependency carries == and no range operator. If any line floats, the build is not reproducible,
so the check fails. Same logic the real test uses on requirements.txt. -->
```

## Cell 15 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). Verify a requirements blob is fully pinned (every dep line has ==).
sample_requirements = """
# a sample requirements file
gradio==6.19.0
litellm==1.89.3
faiss-cpu==1.14.3
"""

# None
# <!-- after-fill reference:
# def assert_all_pinned(requirements_text):
#     """Raise AssertionError if any dependency line is not an exact == pin (the reproducibility gate)."""
#     for raw in requirements_text.splitlines():
#         line = raw.strip()
#         if not line or line.startswith("#"):
#             continue
#         assert "==" in line, f"not pinned (needs ==): {line!r}"
#         residue = line.replace("==", "")
#         for bad in (">=", "<=", "~=", ">", "<", "!="):
#             assert bad not in residue, f"floating range: {line!r}"
#     return True
#
# print("all pinned:", assert_all_pinned(sample_requirements))   # True
# # a floating line would raise:
# try:
#     assert_all_pinned("gradio\nlitellm>=1.80\n")
# except AssertionError as e:
#     print("rejected as expected:", e)
# -->
```

## Cell 16 - Markdown: Concept B, Beat 4 (App build) lead-in - write MedAssist's pinned requirements.txt

```markdown
### App build: write MedAssist's pinned requirements.txt

Now for the real app. We write `requirements.txt` at the Module 7 repo root with every runtime
dependency pinned to an exact version, the resolved set that runs MedAssist. Module 7 adds NO new
runtime library; the deploy layer needs nothing beyond `gradio`, already in the stack. We then run the
same exactly-pinned check over it, the V2.4 gate.

<!-- on camera: I write the pinned requirements for the whole inherited stack - gradio, litellm,
langgraph, faiss-cpu, sentence-transformers, openai, and the rest - each at ==. One nuance worth
saying: on a MANAGED Gradio Space the Gradio version is best set by sdk_version in the README (video 3);
here I still pin gradio in requirements.txt because the SAME file feeds the Docker Space in video 7,
where requirements.txt is the only source of truth. Then I assert every line is pinned. -->
```

## Cell 17 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (requirements.txt + check)

```python
# App build: MedAssist's pinned requirements.txt content, then the V2.4 exactly-pinned gate over it.
# (In the repo this is a real file at module7/requirements.txt; here we hold its content as a string.)
# None
# <!-- after-fill reference:
# medassist_requirements = '''
# # MedAssist Module 7 - PINNED runtime deps the Space build installs (every line == for reproducibility).
# # Module 7 DEPLOYS the existing app; it adds NO new runtime library.
# openai==2.43.0
# gradio==6.19.0
# sentence-transformers==5.6.0
# transformers==5.12.1
# huggingface-hub==1.20.1
# faiss-cpu==1.14.3
# python-dotenv==1.2.2
# numpy==1.26.4
# torch==2.12.0
# litellm==1.89.3
# langgraph==1.2.4
# mem0ai==2.0.8
# haystack-ai==2.30.2
# pinecone-haystack==6.2.0
# deepeval==4.0.7
# peft==0.19.1
# datasets==5.0.0
# langfuse==4.11.0
# pytest==9.1.1
# '''
#
# # the V2.4 gate: every dependency line must be an exact == pin (reuse the checker from Beat 3)
# assert assert_all_pinned(medassist_requirements)
# # and the Space-critical deps must be present by name (V2.2)
# names = {ln.split("==")[0].strip() for ln in medassist_requirements.splitlines()
#          if ln.strip() and not ln.strip().startswith("#")}
# for needed in ("gradio", "litellm", "langgraph", "faiss-cpu", "sentence-transformers"):
#     assert needed in names, f"requirements must pin {needed}"
# print("requirements.txt is fully pinned and lists the Space-critical deps")
# -->
```

## Cell 18 - Markdown: Verify the entry point imports without launching (lead-in)

```markdown
### Verify: importing the entry point builds the app, never launches (no network)

The real proof is `python app.py` launching MedAssist on camera (V2.5). Here we confirm the packaging
contract that the V2.3 test enforces: importing the entry point exposes a `gr.Blocks` `demo` and does
NOT launch a server (its `local_url` is None) and makes no live call. We check it on our stand-in
`demo` from Concept A.

<!-- on camera: this mirrors the real test_deploy_entry.py - import the file, assert demo is a Blocks,
assert it never started a server. That is the whole packaging guarantee: discoverable, not launched. -->
```

## Cell 19 - Code: Verify the entry point - bare # None teaching cell

```python
# Confirm the entry-point contract: a Blocks `demo` is exposed and importing it did NOT launch a server.
# None
# <!-- after-fill reference:
# # `demo` here is the stand-in built in Concept A (Cell 10). In the repo this is the real app.py demo.
# assert isinstance(demo, gr.Blocks), "the entry point must expose a Gradio Blocks `demo`"
# assert getattr(demo, "local_url", None) is None, "importing the entry point must NOT launch a server"
# assert callable(main), "the entry point must expose a callable launcher (main / launch)"
# print("entry-point contract holds: demo is a Blocks, no server launched on import")
# -->
```

## Cell 20 - Markdown: Wrap-up and bridge to Video 3

```markdown
## Wrap-up: the app is ready to push to a Space

We added the two files a Gradio Space build reads. The repo-root `app.py` is a clean entry point that
imports the existing MedAssist app by exact name (`medassist.app.main`,
`medassist.deploy.space_app.build_demo` over `respond`) and exposes a `demo` object that is BUILT, not
launched, on import, with `launch()` (and the lazy index rebuild) kept behind `__main__`. The
`requirements.txt` pins every runtime dependency to an exact version so the build is reproducible.
Nothing the bot does changed; we only made the existing app deploy-ready.

**App capability added this video**: the deploy entry point (repo-root `app.py` exposing `demo` +
`launch()`) and the pinned `requirements.txt`, the two files a Space build runs to serve MedAssist.

**Next (Video 3, Create the Space and Push the Code)**: we add the third file, a `README.md` with the
YAML frontmatter the Space build reads (`sdk: gradio`, `app_file: app.py`, `sdk_version`,
`python_version`), then create a Gradio SDK Space and push the repo with git so the build goes green and
MedAssist comes live at a public URL, the same window now answering in a hosted browser tab.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (prepare the app: entry point + pinned requirements)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`medassist.app.main`, `medassist.app.respond`, `medassist.deploy.space_app.build_demo` IN;
      repo-root `app.py` `demo` / `launch` + pinned `requirements.txt` OUT)
- [ ] Colab setup: install gradio + imports + getpass, all runnable (no model call in this notebook)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (space_repo_layout, import_builds_launch_only_main,
      pin_vs_float)
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no `# YOUR CODE`, no tiers)
- [ ] Beat 3 is an isolated demo (a stand-in module / a requirements string); Beat 4 advances MedAssist
      (the real app.py entry point; the real requirements.txt)
- [ ] Beat 4 references the prior app artifact by exact name (medassist.app.main,
      medassist.deploy.space_app.build_demo over respond)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (~12-slide before-side deck)
- [ ] No dataset loaded this video; corpus referenced from assets/, never copied or committed
- [ ] All library versions pinned to web-verified current stable (gradio 6.19.0; the inherited stack)
- [ ] Recording timing reasonable for one video (~37 min)
- [ ] Bridges to next video in wrap-up (video 3: README frontmatter + git push to a live Space)
- [ ] before/app == prior after/app continuity recorded (== Video 1 after/app == finished Module 6.5)
- [ ] Deploy-only: the bot's brain is unchanged; importing the entry point makes no network call and
      launches no server (the V2.3 contract)

# RESEARCH VALIDATED (June 2026)

All web research for this plan was performed through kryla wsk (tavily backend), not the native
WebSearch / WebFetch tools.

1. https://huggingface.co/docs/hub/spaces-sdks-gradio - A Gradio Space is a git repo; choosing Gradio
   as the SDK sets `sdk: gradio` in the README YAML and uses the latest Gradio unless you set
   `sdk_version`. Dependencies go in `requirements.txt` and the Spaces runtime installs them; the app
   lives in `app.py` and the canonical pattern is `demo = gr.Interface(...)` then under
   `if __name__ == "__main__": ...launch()`. Confirms the entry-point shape (build the object at module
   level, launch only under `__main__`) the app.py delta uses.
2. https://huggingface.co/docs/hub/en/spaces-config-reference - The README YAML accepts `sdk`
   (gradio/docker/static), `sdk_version` (the Gradio version), `python_version` (defaults to 3.10),
   `app_file` (path to the entry file, relative to repo root), `suggested_hardware`, and `app_port`
   (Docker only, default 7860). Also: `suggested_storage` is now IGNORED (the persistent-storage
   feature is gone). Confirms `app_file: app.py` is the build's entry-point pointer (video 3) and the
   ephemeral-filesystem framing behind the lazy index rebuild in `launch()`.
3. https://www.gradio.app/guides/quickstart - The canonical Gradio app is `demo = gr.Interface(...)`
   then `demo.launch()`; local hot-reload is `gradio app.py`. Building the app object is separate from
   launching it. Confirms that an importable `demo` object can be constructed without serving, the
   basis of the "import builds, launch only at __main__" teaching point and the V2.3 test
   (`demo.local_url is None` after import).
4. https://discuss.huggingface.co/ (Spaces forum: "Huggingface spaces not updating packages from
   requirements.txt" and "How to pin version of spaces package?") - Spaces install dependencies from
   `requirements.txt` on the build machine; unpinned packages resolve to the newest version at build
   time, so pinning exact versions is what makes a build reproducible. One nuance surfaced: for a
   MANAGED Gradio Space the recommended way to set the Gradio version is `sdk_version` in the README
   rather than pinning gradio in requirements.txt (they can conflict on the managed runtime); a Docker
   Space pins gradio in requirements.txt instead. Confirms the pinning concept and the take-home nuance
   in the pin_vs_float diagram and Concept B.
5. https://softwareengineering.stackexchange.com/ ("What side-effects, if any, are okay when importing
   a python module?") and PEP 690 (lazy imports, https://www.reddit.com/r/Python/ + LWN coverage) -
   Side-effect-free imports are the best practice; expensive or networked work belongs inside functions
   (lazy import) rather than at module top level. Confirms why `app.py` builds `demo` cheaply at module
   top while the heavy `ensure_index_ready()` is a lazy import inside `launch()`, so importing the entry
   point (the Space build, the V2.3 test) touches nothing expensive.
