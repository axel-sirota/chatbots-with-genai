# Module 7 Video 3: Create the Space and Push the Code - Build Plan

sub_folders: [app, notebooks, slides]
slug: create-and-push

## Context

MedAssist is finished. Across Modules 1 through 6.5 we built a two-agent medical chatbot (a
conversational `medassist` agent that hands off to a `researcher` sub-agent), backed by real RAG
(sentence-transformers embeddings, a local FAISS index, a remote Pinecone + Haystack store),
fine-tuned PEFT/LoRA specialists, mem0 memory, guardrails, a lightweight trace, and (when Module 6.5
is present) a Langfuse audit trail. The whole thing has answered behind the SAME Gradio chat window
since Module 1. In video 2 we made it deployable: we added a clean Space entry point `app.py` at the
repo root that imports the inherited Gradio app and exposes a `demo` object (built by
`medassist.deploy.space_app.build_demo`), plus a fully pinned `requirements.txt` so a Space build is
reproducible. A local `python app.py` already launches the same app.

The felt pain that opens this video: video 2 proved MedAssist launches locally, but it still only
exists on the instructor's laptop. Nobody else can open it. There is no URL to send a colleague. A
Hugging Face Space fixes that with the smallest possible step: a Space is a git repo: you add a
`README.md` whose top YAML block configures the build, you create the Space, and you `git push`. The
build reads the frontmatter (`sdk: gradio`, `app_file: app.py`), installs the pinned
`requirements.txt`, runs `app.py`, and MedAssist comes live at a public URL. The key insight the
learner leaves with: deploying a Gradio app to a Space is not a server-ops project; it is a README
file plus a git push, and the README frontmatter is the entire deploy config.

This video does NOT change the bot's brain. It adds one deploy artifact (the Space `README.md`
frontmatter) and performs the create+push that turns the local app into a public URL. The app code
the Space serves is byte-for-byte the same `demo` from video 2.

**Coordination with Video 2**: `before/app/` of this video equals `after/app/` of video 2,
byte-for-byte. Video 2 produced `app.py` (the `app_file` entry exposing `demo`) and the pinned
`requirements.txt`. Those are the exact artifacts this video's `README.md` frontmatter points at:
`app_file: app.py` names the v2 entry, and `sdk_version` is pinned to the same `gradio==6.19.0` that
v2 pinned in `requirements.txt`. `app_artifact_in` = `app.py` (exposes `demo`) plus pinned
`requirements.txt`.

**Coordination with Video 4**: this video deploys a working Space but with NO keys set, so the live
bot cannot call OpenAI yet. That is the felt pain video 4 opens with: the Space is up but errors on a
real question because `OPENAI_API_KEY` is missing. Video 4 makes the config read keys from
`os.environ` and sets them as Space Secrets. `app_artifact_out` of this video = the Space
`README.md` frontmatter (the deploy config) plus the live (key-less) Space; video 4 carries that
`README.md` and the live Space forward.

**Key decisions:**
- **Environment**: local + Google Colab (the concept notebook runs in Colab; the actual create+push
  is done at a terminal on camera with HF credentials). Bedrock only in the epilogue.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (inherited; unchanged this video). No model code changes.
- **Library choices**: `gradio==6.19.0` (pinned, must match `sdk_version` in the README frontmatter);
  `huggingface_hub` (used ONLY to create the Space programmatically and to illustrate the API in the
  isolated demo, never at request time). No new runtime library is added to the bot's brain.
- **Dataset / source choices**: none new. The MedQA corpus stays referenced from repo-root
  `assets/medical_textbooks/` (gitignored) and is NEVER committed to the public Space repo; the index
  is rebuilt on start (video 5).
- **App artifact**: carried IN = `app.py` (exposes `demo` via `build_demo()`), pinned
  `requirements.txt`; produced OUT = the Space `README.md` YAML frontmatter
  (`sdk: gradio`, `sdk_version: 6.19.0`, `app_file: app.py`, `python_version: "3.12"`, `title`,
  `emoji`, `colorFrom`, `colorTo`, `pinned`) plus the live public Space.
- **Diagram index**:
  - Concept A (a Space is a git repo + a README config):
    - Diagram slug: `space_is_a_git_repo.mmd`
    - Diagram path: `plans/module7/video_3/diagrams/space_is_a_git_repo.mmd`
    - Description: a side-by-side that the local repo (app.py, requirements.txt, README.md with a YAML
      frontmatter block) maps onto a Hugging Face Space, and that the README YAML block is read by the
      Space build as the deploy config. Show the README split into "YAML frontmatter (config the build
      reads)" and "markdown body (docs, ignored by the build)", with arrows from `sdk: gradio` ->
      managed Gradio runtime, `sdk_version: 6.19.0` -> Gradio version installed, `app_file: app.py` ->
      entry the build runs, `python_version: 3.12` -> interpreter.
  - Concept B (create + git push + build lifecycle):
    - Diagram slug: `create_push_build_live.mmd`
    - Diagram path: `plans/module7/video_3/diagrams/create_push_build_live.mmd`
    - Description: a sequence/flow from "create the Space (UI or huggingface_hub create_repo
      repo_type=space space_sdk=gradio)" -> "git remote add space + git push" -> Space build state
      machine (Building: reads README frontmatter, installs pinned requirements.txt, runs app.py) ->
      Running -> public URL huggingface.co/spaces/<owner>/medassist serving the same demo. Include a
      branch for the common stuck-in-Building failure (sdk_version mismatch / bad requirements line)
      looping back to a fix-and-repush.

## App Delta

What `before/app/` already contains (== video 2 `after/app/`, byte-for-byte):
- `app.py` (repo root): the Space entry point. Imports `from medassist.app import main` and
  `from medassist.deploy.space_app import build_demo`, sets `demo = build_demo()`, and defines a
  `launch()` that calls `medassist.deploy.startup.ensure_index_ready()` then
  `demo.launch(server_name="0.0.0.0", server_port=7860)`. Importing it does NOT launch or hit the
  network.
- `requirements.txt`: every runtime dep pinned with `==`, including `gradio==6.19.0`.
- the whole inherited `medassist/` package (agents, agent graph, rag, llm, eval, deploy, guardrails)
  and `tests/unit/`.

What `after/app/` must add this video:
- `README.md` at the repo root (`reference_app/module7/README.md`) carrying a YAML frontmatter block
  at the very top, between two `---` fences, with at least:
  `title: MedAssist`, `emoji` (a clinical emoji), `colorFrom`/`colorTo` (accepted HF gradient colors,
  e.g. `indigo`/`blue`), `sdk: gradio`, `sdk_version: 6.19.0` (EXACTLY matching the `gradio` pin in
  `requirements.txt`), `app_file: app.py` (pointing at the v2 entry), `python_version: "3.12"`,
  `suggested_hardware: cpu-upgrade` (set here, reasoned about in video 5), and `pinned: false`.
- a markdown body below the frontmatter that documents the deploy (a Space is a git repo; create +
  push; the corpus is gitignored and never committed; secrets are Space Secrets, never committed).
- NO change to `app.py`, `requirements.txt`, or any file in `medassist/`. The bot's brain is
  untouched; this video only adds the deploy config file.

This new piece builds on the prior artifacts by exact name: `app_file: app.py` points at the v2
`app.py` (which exposes `demo` via `build_demo()`), and `sdk_version: 6.19.0` matches the
`gradio==6.19.0` pin in the v2 `requirements.txt`.

`app_artifact_in` = `app.py` (exposes `demo`) + pinned `requirements.txt` (`gradio==6.19.0`).
`app_artifact_out` = `README.md` Space frontmatter (the deploy config) + the live public Space URL.

(The offline-verifiable delta is the `README.md` file and the V3.2 static lint. The actual create +
git push + live-URL check are MANUAL, on-camera steps with HF credentials, V3.3 and V3.4 - they are
NOT run in this reference build.)

## Slides Outline

BEFORE-side concept deck (`module_7/video_3/before/slides/`) - presented, not filled in. One slide
group per concept.

- Slide 1: title / hook - "Create the Space and Push the Code". The promise: by the end of this
  video MedAssist has a public URL anyone can open.
- Slide 2: the problem felt - video 2 proved it launches locally, but it lives on one laptop. No URL,
  no way to share it. (Show the local app, then the empty browser of a colleague who cannot reach it.)
- Slide 3 (Concept A): a Space is just a git repo plus a README. Present
  `space_is_a_git_repo.mmd`: the local repo maps onto a Space; the README YAML frontmatter is the
  deploy config the build reads (`sdk: gradio`, `sdk_version`, `app_file`, `python_version`).
- Slide 4 (Concept A): the frontmatter fields, line by line - what each one does and why
  `sdk_version` MUST match the `gradio` pin in `requirements.txt`.
- Slide 5 (Concept B): create + push + build. Present `create_push_build_live.mmd`: create the Space
  (UI or `huggingface_hub`), `git push`, the build reads the frontmatter, installs the pinned
  requirements, runs `app.py`, and the Space goes Running at its URL.
- Slide 6 (Concept B): the gotchas - stuck-in-Building (sdk_version mismatch, a bad requirements
  line, an empty trailing line), the corpus stays gitignored (never pushed), files over 10MB need Git
  LFS, secrets are NOT committed (set as Space Secrets, the bridge to video 4).
- Slide 7: bridge into the build - we add the `README.md` frontmatter to the repo now, then on camera
  create the Space and push; next video we set the keys so the live bot can actually answer.

## Deliverables

- **Before notebook (unsolved)**: `module_7/video_3/before/notebooks/create_and_push.ipynb`
- **After notebook (solved)**:    `module_7/video_3/after/notebooks/create_and_push.ipynb`
- **Before app (full copy)**:     `module_7/video_3/before/app/`  (== video 2 after/app, byte-for-byte)
- **After app (full copy)**:      `module_7/video_3/after/app/`  (adds `README.md` Space frontmatter)
- **Before slides (HTML deck)**:  `module_7/video_3/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (installs, imports, no key needed) | 3 min | Code (runnable) |
| Section 1 (Concept A): A Space is a git repo + a README config | 12 min | Problem + Diagram + isolated # None + app-build # None |
| Section 2 (Concept B): Create + push + the build lifecycle | 13 min | Problem + Diagram + isolated # None + app-build # None |
| Section 3: Wrap-up and bridge to secrets (video 4) | 4 min | Markdown |
| **Total** | **~32 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The concept notebook teaches the two deploy concepts (a Space is a git repo + a README config; and
the create-push-build lifecycle) in isolation, then mirrors them onto MedAssist's actual repo. The
isolated demos use a throwaway toy Gradio app and (optionally) a dry-run `huggingface_hub` API call;
the app-build cells operate on MedAssist's real `app.py` / `requirements.txt` and produce the real
`README.md` frontmatter string. Every teaching code cell is a bare `# None`.

## Cell 0 - Markdown: Title and Overview

```markdown
# Module 7 Video 3: Create the Space and Push the Code 🩺🚀

In video 2 we made MedAssist deployable: a clean `app.py` entry point that exposes a Gradio `demo`,
and a fully pinned `requirements.txt`. It launches locally. But it still only lives on this laptop.

In this video we put it on the internet. A Hugging Face Space is a git repo: you add a `README.md`
whose top YAML block configures the build, you create the Space, and you `git push`. The build reads
the frontmatter, installs the pinned requirements, runs `app.py`, and MedAssist comes live at a
public URL.

**Learning objectives**
- Understand that a Hugging Face Space is just a git repo plus a README config block.
- Read every field of the Space YAML frontmatter and know which file each one points at.
- Create a Space and push code so it builds and goes live.
- Keep the corpus and secrets OUT of the public repo.

We do NOT change the bot's brain. The Space serves the exact same `demo` from video 2.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook is the concept explainer. We install Gradio (to build a tiny throwaway app for the
isolated demo) and `huggingface_hub` (to show how a Space is created programmatically). No API key is
needed for this video - we are not calling the LLM here; we are wiring up deployment. The actual
create + push happens at a terminal on camera with Hugging Face credentials.
```

## Cell 2 - Code: Installs

```python
!pip install -q "gradio==6.19.0" "huggingface_hub>=0.34"
```

## Cell 3 - Code: Imports (no key needed this video)

```python
import os
import gradio as gr
from huggingface_hub import HfApi

# No getpass / OPENAI_API_KEY this video: we are wiring deployment, not calling the model.
# (Setting the key as a Space Secret is the next video.)
print("gradio", gr.__version__)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem)

```markdown
## Section 1: A Space is a git repo plus a README config

<!-- on camera: in video 2 we proved MedAssist launches locally. I run python app.py, it opens, it
answers. Then I imagine sending it to a colleague and there is nothing to send: no URL, no link. The
app exists on exactly one machine. That is the gap this video closes. -->

Our `app.py` and pinned `requirements.txt` are ready, but the app lives on one laptop. There is no
public URL. To share it we need a host that builds from our repo and serves it. The smallest such
host is a Hugging Face Space, and the surprising part is how little it asks for: one README file.
```

## Cell 5 - Code: Beat 1 naive (runnable - the local-only launch, the felt gap)

```python
# RUNNABLE (not a teaching cell): the video-2 reality - a tiny local app that only this machine sees.
toy = gr.Interface(fn=lambda q: f"(local only) you asked: {q}", inputs="text", outputs="text")
# In Colab this would launch a temporary local server; on a laptop it is http://127.0.0.1:7860 -
# reachable only from this machine. There is no public URL to hand to anyone. That is the gap.
print("This launches locally only. No shareable public URL exists yet.")
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram)

```markdown
<!-- DIAGRAM: a Space is a git repo - the local repo (app.py, requirements.txt, README.md with a YAML
frontmatter block) maps onto a Hugging Face Space; the README YAML block is the deploy config the
build reads (sdk: gradio -> managed Gradio runtime, sdk_version -> Gradio version, app_file: app.py ->
entry the build runs, python_version -> interpreter); the markdown body below the frontmatter is docs
the build ignores. -->

The diagram below shows the README doing double duty: the YAML frontmatter at the top is machine-read
deploy config, the markdown body is human docs. [View diagram](diagrams/space_is_a_git_repo.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 lead-in (isolated demo)

```markdown
<!-- on camera: before I touch MedAssist, let me build the frontmatter for a throwaway one-line app
so we can see the YAML in isolation. Fill the dict with the required Space fields. -->

**Isolated demo**: build the YAML frontmatter for a tiny standalone Space (not MedAssist yet). We just
assemble the config dict and render it as the `---` fenced block a README needs.
```

## Cell 8 - Code: Concept A, Beat 3 (isolated # None)

```python
import yaml

# Build the Space config for a TOY app (isolated demo). Fill a dict with the required frontmatter
# fields (title, emoji, colorFrom, colorTo, sdk, sdk_version, app_file, python_version, pinned),
# then render it between two --- fences as a README would carry it. Print the block.
# None
```

## Cell 9 - Markdown: Concept A, Beat 4 lead-in (the app build)

```markdown
<!-- on camera: now the real thing. MedAssist already has app.py (exposing demo from build_demo) and
requirements.txt with gradio==6.19.0. I build the README frontmatter that points app_file at THAT
app.py and pins sdk_version to THAT exact gradio version, then verify they match. -->

**App build**: assemble MedAssist's real Space frontmatter. `app_file` must point at the video-2
`app.py`, and `sdk_version` must equal the `gradio` pin already in `requirements.txt`.
```

## Cell 10 - Code: Concept A, Beat 4 (app-build # None)

```python
# Build MedAssist's REAL Space frontmatter and prove it is consistent with the video-2 artifacts.
# - read the gradio pin out of the repo-root requirements.txt (the line gradio==X.Y.Z from video 2),
# - assemble the frontmatter dict: title=MedAssist, an emoji, colorFrom/colorTo, sdk="gradio",
#   sdk_version = that exact gradio version, app_file="app.py" (the video-2 entry that exposes demo),
#   python_version="3.12", suggested_hardware="cpu-upgrade", pinned=False,
# - assert sdk_version equals the requirements gradio pin and that app_file points at app.py,
# - render the --- fenced YAML block that will sit at the top of README.md.
# None
```


## Cell 11 - Markdown: Concept B, Beat 1 (Problem)

```markdown
## Section 2: Create the Space and push the code

<!-- on camera: we have the README config now. But a config file on my laptop still serves nobody. We
need to actually create the Space and get our code onto it. The question is how - and the answer is
plain git, the same git you already know. -->

We have the deploy config. Now we need a Space that exists on Hugging Face and our code pushed to it
so the build can run. There is no special deploy tool to learn: a Space IS a git repo, so we create it
once and `git push` to it like any other remote.
```

## Cell 12 - Markdown: Concept B, Beat 2 (Diagram)

```markdown
<!-- DIAGRAM: create + push + build lifecycle - create the Space (UI, or huggingface_hub
create_repo(repo_type="space", space_sdk="gradio")) -> git remote add space + git push -> the build
state machine (Building: reads README frontmatter, installs the pinned requirements.txt, runs app.py)
-> Running -> public URL huggingface.co/spaces/<owner>/medassist serving the same demo; include the
common stuck-in-Building failure branch (sdk_version mismatch / bad requirements line) looping back to
fix-and-repush. -->

The diagram below traces the full path from "nothing on the Hub" to a live public URL, including the
one failure mode you will hit most: a Space stuck in Building.
[View diagram](diagrams/create_push_build_live.mmd)
```

## Cell 13 - Markdown: Concept B, Beat 3 lead-in (isolated demo)

```markdown
<!-- on camera: first in isolation. Let me show the huggingface_hub call that creates a Space, as a
dry run - I will not actually create one in the notebook, just build the exact call. -->

**Isolated demo**: the one API call that creates a Gradio Space. We assemble (but do not execute) the
`huggingface_hub` call so the shape is clear before we do it for real on camera.
```

## Cell 14 - Code: Concept B, Beat 3 (isolated # None)

```python
# Isolated demo: build the huggingface_hub call that CREATES a Gradio Space (dry run - do not run it).
# - construct an HfApi() and a repo_id like "<owner>/medassist-demo",
# - show the create_repo(...) call with repo_type="space" and space_sdk="gradio" (the two arguments
#   that make it a Gradio Space rather than a model/dataset repo),
# - print the call as a string instead of executing it (no credentials, no side effects here).
# None
```

## Cell 15 - Markdown: Concept B, Beat 4 lead-in (the app build)

```markdown
<!-- on camera: now MedAssist for real. I write the README.md with the frontmatter we built in
Section 1 to the repo root, then assemble the exact git commands I will run in the terminal to push
this repo to the Space. The corpus and .env stay out - gitignored - and never get pushed. -->

**App build**: write MedAssist's real `README.md` (frontmatter + docs body) to the repo root and
assemble the create + git push sequence. Confirm the corpus and secrets are NOT in what gets pushed.
```

## Cell 16 - Code: Concept B, Beat 4 (app-build # None)

```python
# App build: turn MedAssist into a Space.
# - write README.md at the repo root: the --- fenced frontmatter from Section 1 followed by a short
#   markdown body (what the app is, how the build uses app_file + requirements.txt),
# - assemble the deploy sequence as the commands to run on camera:
#     api.create_repo(repo_id="<owner>/medassist", repo_type="space", space_sdk="gradio")  # once
#     git remote add space https://huggingface.co/spaces/<owner>/medassist
#     git push space main
# - assert .gitignore keeps the corpus (assets/medical_textbooks/) and .env OUT of the push, so no
#   data and no secret ever reaches the public Space repo,
# - print the README path and the command sequence (the create+push itself is the on-camera step).
# None
```

## Cell 17 - Markdown: Concept B, take-home note (gotchas)

```markdown
<!-- on camera: two things that bite everyone. First, a Space stuck in "Building": almost always
sdk_version not matching the gradio pin, or a malformed requirements line. Second, big files: the
corpus would blow up the push, so it stays gitignored; anything over about 10 MB needs Git LFS. -->

**Take-homes**
- A Space stuck in **Building** is usually a `sdk_version` that does not match the `gradio` pin in
  `requirements.txt`, a bad/empty `requirements.txt` line, or a typo in the frontmatter. Fix and
  repush; you can also Factory reboot the Space.
- The corpus is gitignored and never pushed; files over ~10 MB require Git LFS. The index is rebuilt
  on start instead (video 5).
- Secrets are NEVER committed. The Space is live now but key-less; the next video sets the keys as
  Space Secrets so the live bot can actually answer.
```

## Cell 18 - Markdown: Wrap-up and bridge to Video 4

```markdown
## Wrap-up

We added one file - `README.md` with a YAML frontmatter block - then created the Space and pushed the
repo. The build read the frontmatter (`sdk: gradio`, `app_file: app.py`), installed our pinned
`requirements.txt`, ran `app.py`, and MedAssist is now live at a public URL serving the exact same
`demo` from video 2. Deploying a Gradio app is a README plus a git push.

**App capability built this video**: MedAssist is reachable at a public Hugging Face Space URL (the
deploy config `README.md` frontmatter plus the live Space).

**Next video**: the Space is up but key-less - ask it a real question and it errors because
`OPENAI_API_KEY` is not set. Video 4 makes the config read keys from `os.environ` and sets them as
Space Secrets, so the deployed bot answers while the keys stay hidden.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`README.md` frontmatter points `app_file` at the v2 `app.py`; `sdk_version: 6.19.0` matches the
      `gradio==6.19.0` pin)
- [ ] Colab setup: install (Cell 2) + imports (Cell 3) runnable; no key needed this video (documented)
- [ ] Every concept has all 4 beats: Concept A (Cells 4-5 problem, 6 diagram, 7-8 isolated # None,
      9-10 app-build # None); Concept B (Cells 11 problem, 12 diagram, 13-14 isolated # None, 15-16
      app-build # None)
- [ ] Every concept has a diagram placeholder (`space_is_a_git_repo.mmd`, `create_push_build_live.mmd`)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 14, 16); Cell 5 is runnable naive, not
      a teaching cell
- [ ] Beat 3 is an isolated demo (toy app frontmatter; dry-run create_repo); Beat 4 advances MedAssist
      (real README.md + real create/push sequence)
- [ ] Beat 4 references the prior app artifact by exact name (`app.py`, `demo`/`build_demo`,
      `requirements.txt` `gradio==6.19.0`)
- [ ] app_artifact_in / app_artifact_out stated (in = app.py + pinned requirements; out = README
      frontmatter + live Space)
- [ ] before/app == video 2 after/app recorded (byte-for-byte)
- [ ] Slides outline present (7 slides across 2 concepts)
- [ ] Dataset unchanged: corpus stays in gitignored assets/, never committed to the Space repo
- [ ] Library versions pinned to web-verified current stable (`gradio==6.19.0` matching the v2 pin)
- [ ] Recording timing reasonable (~32 min)
- [ ] Bridges to video 4 (secrets) in the wrap-up
- [ ] No live external calls in the notebook (no key; create_repo shown as a dry run)

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/docs/hub/en/spaces-config-reference - the Space is configured by the YAML
   block at the top of README.md; accepted fields include `title`, `emoji`, `colorFrom`/`colorTo`
   (red, yellow, green, blue, indigo, purple, pink, gray), `sdk` (gradio | docker | static),
   `python_version` (default 3.10), `sdk_version` (the Gradio version), `app_file` (path to the entry,
   relative to repo root), `app_port` (docker only, default 7860). Confirms `suggested_storage` "is no
   longer available so this setting will be ignored" (the persistent-storage discontinuation).
2. https://huggingface.co/docs/hub/spaces-overview - to make a new Space, visit the Spaces page and
   click Create new Space; a Space is created and configured, then you deploy code to it.
3. https://huggingface.co/docs/huggingface_hub/en/guides/manage-spaces - the programmatic create call:
   `api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="gradio")` (HfApi); the same library
   manages secrets and hardware. Confirms `repo_type="space"` + `space_sdk="gradio"` are the two
   Space-defining arguments.
4. https://discuss.huggingface.co/ (Spaces forum: "Spaces stuck in Building" / "Space is in Building
   state forever") - the common stuck-in-Building causes are an `sdk_version`/`gradio` mismatch, a bad
   or empty trailing `requirements.txt` line, and frontmatter typos; fix and repush (or Factory
   reboot). Used for the Concept B gotcha take-homes and the diagram failure branch.
5. https://discuss.huggingface.co/ (Hub forum: "Git lfs ... file larger than 10MB") + Spaces docs -
   files over ~10 MB must be tracked with Git LFS; large corpora should stay out of the pushed repo.
   Supports keeping `assets/medical_textbooks/` gitignored and rebuilding the index on start rather
   than committing it to the public Space repo.
