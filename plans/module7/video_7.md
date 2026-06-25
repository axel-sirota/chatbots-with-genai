# Module 7 Video 7: A Docker Space for Full Control - Build Plan

> sub_folders: [app, notebooks, slides]   (a deploy-config video: the app delta is two repo-root
> deploy artifacts plus a concept notebook and a slide deck. No `medassist/` brain change.)

## Context

By the end of Module 7 Video 6, MedAssist is a public, multi-user-safe Hugging Face Space. The
deploy layer already exists in the `medassist` package and at the repo root: the Space entry point
`app.py` (exposes `demo`, calls `launch()`), the multi-user-safe `demo` built by
`medassist.deploy.space_app.build_demo` (per-session `gr.State`, `demo.queue(default_concurrency_limit=8)`),
the per-session upload store `medassist.deploy.session.SessionUploads`, the ephemeral-filesystem
rebuild path `medassist.deploy.startup.ensure_index_ready`, env-only secret reads in `config`
(`get_settings`, `require_secret`), the pinned `requirements.txt`, and the managed-Gradio Space
`README.md` (YAML frontmatter: `sdk: gradio`, `sdk_version`, `app_file: app.py`). The bot's brain
(the two-agent chatbot + researcher, RAG, memory, guardrails, the lightweight trace, the Langfuse
audit) was finished in Modules 1 through 6.5 and is INHERITED unchanged.

The key insight the learner leaves with: the managed Gradio runtime is convenient but it boxes you
in - you cannot install custom system packages or run a non-default server setup. The escape hatch
is a Docker Space (`sdk: docker`): you write a `Dockerfile` that builds and serves the SAME app, and
the Space build runs your Dockerfile instead of the managed runtime. You trade a little setup for
full control over the box. The bot does not change; only the runtime packaging does.

**Coordination with Video 6**: `before/app/` of Video 7 is byte-identical to `after/app/` of Video 6
(the multi-user-safe Space: `app.py`, the `medassist` package with the full deploy layer, the
pinned `requirements.txt`, the managed-Gradio `README.md`). `app_artifact_in` = that Video 6 app,
specifically `demo` (from `build_demo`), the `app.py` entry point, and the pinned `requirements.txt`.

**Coordination with Video 8**: Video 7 hands forward the SAME running app with a second, documented
way to deploy it (the Docker Space variant). Video 8 (go-live-and-share-scored) runs the inherited
`eval/probes.py` probe set against the live hosted MedAssist and shares the public URL; whether the
Space is the managed Gradio variant or the Docker variant, the app and the probes are identical, so
v7's addition does not change v8's behavior - it just gives a fuller-control deploy option.

**Key decisions:**
- **Environment**: local laptop + Google Colab for the concept notebook (the Docker build and the
  live Space are on-camera/manual steps; Bedrock only in the epilogue/deploy work). The notebook
  reasons about the Dockerfile and the frontmatter as text and lints them; it does not run a live
  Docker build inside Colab.
- **LLM**: OpenAI `gpt-4o-mini` via LiteLLM (inherited since Module 2; unchanged this video).
- **Library choices**: `gradio==6.19.0` (inherited; the only library the deploy layer needs - the
  Docker variant adds NO new Python library). `pyyaml` is used by the README-lint check only.
- **Dataset / source choices**: the MedQA 18-textbook corpus stays in repo-root `assets/`; it is NOT
  copied into the image (the filesystem is ephemeral - the index is rebuilt on start or mounted).
- **App artifact**: carried IN = `demo` (from `medassist.deploy.space_app.build_demo`), `app.py`,
  pinned `requirements.txt`; produced OUT = the SAME app plus two deploy artifacts at the repo root,
  `Dockerfile` and `README-docker.md` (the `sdk: docker` README variant). `app_artifact_out` of
  Video 7 = `app_artifact_in` of Video 8.
- **Diagram index**:
  - Diagram slug: `managed_vs_docker_space.mmd`
    - Diagram path: `plans/module7/video_7/diagrams/managed_vs_docker_space.mmd`
    - Description: side-by-side of the two Space build paths. LEFT (managed Gradio SDK): README
      frontmatter `sdk: gradio` + `sdk_version` + `app_file: app.py` -> HF managed runtime installs
      `requirements.txt` and runs `app.py` -> serves `demo` on 7860. RIGHT (Docker): README
      frontmatter `sdk: docker` + `app_port: 7860` -> HF runs YOUR `Dockerfile` (FROM python:3.12-slim,
      uid-1000 user, COPY+pip install requirements, COPY app.py + medassist, EXPOSE 7860, CMD python
      app.py) -> serves the SAME `demo` on 7860. Both converge on the identical running app; the only
      difference is who controls the box. Annotate the right path with "full control: custom system
      packages, server setup".
  - Diagram slug: `dockerfile_build_to_serve.mmd`
    - Diagram path: `plans/module7/video_7/diagrams/dockerfile_build_to_serve.mmd`
    - Description: top-to-bottom flow of the Dockerfile turning into a running Space. `FROM
      python:3.12-slim` -> `useradd -m -u 1000 user` + `USER user` (HF containers run as uid 1000) ->
      `COPY --chown=user requirements.txt` then `pip install --user -r requirements.txt` (deps layer
      cached first) -> `COPY --chown=user app.py` + `COPY --chown=user medassist` (corpus NOT copied -
      ephemeral, rebuilt on start) -> `ENV GRADIO_SERVER_NAME=0.0.0.0` + `EXPOSE 7860` -> `CMD
      ["python", "app.py"]` -> `app.py` `launch()` calls `ensure_index_ready()` then serves `demo` on
      0.0.0.0:7860 -> public visitor reaches it at the Space URL. Mark the requirements-first COPY as
      "layer caching: deps change rarely, code changes often".

## App Delta

What `before/app/` already contains (== Video 6 `after/app/`, byte-for-byte):
- `app.py` (repo root): the Space entry point. Imports `medassist.app.main` and
  `medassist.deploy.space_app.build_demo`; sets `demo = build_demo()`; defines `launch()` which calls
  `medassist.deploy.startup.ensure_index_ready()` then `demo.launch(server_name="0.0.0.0",
  server_port=7860)`; launches under `__main__`.
- `requirements.txt` (repo root): every runtime dep pinned with `==` (gradio==6.19.0, litellm,
  langgraph, the RAG/memory deps, langfuse, etc.) so the build is reproducible.
- `README.md` (repo root): the managed-Gradio Space frontmatter (`sdk: gradio`, `sdk_version: 6.19.0`,
  `app_file: app.py`, `python_version: "3.12"`, `suggested_hardware: cpu-upgrade`, title/emoji/colors).
- the full `medassist` package, including the deploy layer: `deploy/space_app.py` (`build_demo`),
  `deploy/session.py` (`SessionUploads`, per-session indexing), `deploy/startup.py`
  (`ensure_index_ready`), `deploy/probe_runner.py`, plus the inherited brain (`agents/`, `agent/`,
  `observability/`, `ui/`, `config`, `eval/probes.py`).

What `after/app/` must add this video (the concrete delta over `before/app/`):
- `Dockerfile` (repo root) - NEW. Builds the SAME app as a Docker Space:
  - `FROM python:3.12-slim`
  - `RUN useradd -m -u 1000 user` then `USER user`; `ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH`;
    `WORKDIR $HOME/app` (HF Docker Spaces run with uid 1000 - this avoids permission errors).
  - `COPY --chown=user requirements.txt requirements.txt` then
    `RUN pip install --no-cache-dir --user -r requirements.txt` (deps layer first, for caching; the
    SAME pinned `requirements.txt` from Video 2, so the build is reproducible).
  - `COPY --chown=user app.py app.py` and `COPY --chown=user medassist medassist` (the corpus is NOT
    copied: the filesystem is ephemeral, the index is rebuilt on start - Video 5).
  - `ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860` and `EXPOSE 7860` (Gradio must bind
    0.0.0.0 on the Space `app_port` so the platform can route to it).
  - `CMD ["python", "app.py"]` - runs the SAME `app.py` `launch()` (rebuild index, serve `demo`).
- `README-docker.md` (repo root) - NEW. The documented `sdk: docker` README variant: YAML frontmatter
  with `sdk: docker`, `app_port: 7860`, `suggested_hardware: cpu-upgrade`, title/emoji/colors, and
  NO `sdk_version` / `app_file` (the Dockerfile defines the build and the entry command). Prose
  explains it replaces the `sdk: gradio` block, documents the local `docker build`/`docker run`
  manual check, and states everything else is identical to the managed Space.
- NO change to the `medassist` package: the bot's brain, `app.py`, `requirements.txt`, and the
  managed `README.md` are untouched. The Dockerfile reuses `app.py` and `requirements.txt` by exact
  name; it does not redefine the app.

(This is a deploy-config video. The new app artifacts are config/packaging files, not Python logic;
the corresponding unit check is the static Dockerfile/README lint `tests/unit/test_deploy_dockerfile.py`,
which asserts FROM python, pip install -r requirements.txt, EXPOSE 7860, 0.0.0.0, uid-1000 user, and
the README variant's `sdk: docker` + `app_port: 7860` with no `sdk_version`.)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group for the
single concept (the Docker Space escape hatch):
- Slide 1: Title / hook - "A Docker Space for Full Control: when the managed runtime is not enough."
- Slide 2: The problem felt - the managed Gradio Space installs `requirements.txt` and runs `app.py`
  for you, but you cannot add a custom system package (an apt library, a specific server, a
  non-Python tool). You are boxed in.
- Slide 3: The concept + the `managed_vs_docker_space` diagram - two build paths that converge on the
  same running app; `sdk: docker` + `app_port: 7860` tells HF to run YOUR Dockerfile instead of the
  managed runtime.
- Slide 4: Inside the Dockerfile + the `dockerfile_build_to_serve` diagram - python:3.12-slim, the
  uid-1000 user (HF runs containers as uid 1000), COPY requirements first for caching, bind 0.0.0.0
  on 7860, CMD runs the same `app.py`. The corpus is not copied (ephemeral fs, rebuilt on start).
- Slide 5: Bridge into the build - we write the `Dockerfile` and the `sdk: docker` README variant,
  lint them, and note the local `docker build`/`docker run` and the live Docker Space are the
  on-camera steps. The bot's brain is unchanged.

## Deliverables

- **Before notebook (unsolved)**: `module_7/video_7/before/notebooks/docker_space.ipynb`
- **After notebook (solved)**:    `module_7/video_7/after/notebooks/docker_space.ipynb`
- **Before app (full copy)**:     `module_7/video_7/before/app/`  (== Video 6 after/app)
- **After app (full copy)**:      `module_7/video_7/after/app/`   (adds Dockerfile + README-docker.md)
- **Before slides (HTML deck)**:  `module_7/video_7/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: Problem - the managed runtime boxes you in | 5 min | Problem markdown + runnable "what fails" |
| Section 2: Diagram - managed vs Docker Space | 4 min | Diagram + narration |
| Section 3: Isolated demo - a minimal Dockerfile that serves Gradio on 7860 | 8 min | Isolated `# None` live-fill |
| Section 4: App build - the MedAssist Dockerfile + sdk: docker README variant | 9 min | App-build `# None` live-fill |
| Section 5: Lint + wrap-up + bridge to v8 | 4 min | Runnable lint + recap |
| **Total** | **~33 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# 🐳 MedAssist Module 7, Video 7: A Docker Space for Full Control

MedAssist is already a public, multi-user Hugging Face Space (managed Gradio runtime). That runtime
is convenient, but it boxes us in: we cannot install a custom system package or run a non-default
server setup. This video adds the escape hatch - a Docker Space (`sdk: docker`). We write a
`Dockerfile` that builds and serves the SAME app, and the Space build runs our Dockerfile instead of
the managed runtime. The bot's brain does not change; only the runtime packaging does.

Learning objectives:
- Feel where the managed Gradio runtime runs out of room (no custom system packages).
- Read how a Docker Space differs: `sdk: docker` + `app_port: 7860`, your own `Dockerfile`, no
  `sdk_version` / `app_file`.
- Write a minimal Dockerfile that serves a Gradio app on 0.0.0.0:7860 (isolated demo).
- Write the MedAssist Dockerfile and the `sdk: docker` README variant that ship the SAME `app.py`
  and the SAME pinned `requirements.txt` (the app build), then lint them.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This is a deploy-config video. We reason about the `Dockerfile` and the README frontmatter as text,
write them, and lint them. We do NOT run a live `docker build` inside Colab (Colab has no Docker
daemon) - the local `docker build` / `docker run` and the live Docker Space are the on-camera steps.
The only library we import is `yaml` (to parse the README frontmatter we write) plus the standard
library.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. No new runtime library this video: the Docker
# variant adds NOTHING to the bot's stack. We only need pyyaml to lint the README frontmatter we
# write. web-validated current stable, June 2026.
!pip install -q pyyaml==6.0.2
```

## Cell 3 - Code: Imports + (no LLM call this video) + getpass note

```python
# Setup cell - fully runnable in before and after.
import os
import textwrap
import yaml

# MedAssist routes every model call through LiteLLM (since Module 2), and on a Space every key is read
# from the environment (Video 4). This video writes deploy config (a Dockerfile + a README variant);
# it makes NO model call, so no key is required to run the notebook. On the live Space the keys are
# Space Secrets injected as env vars and read with os.environ.get("OPENAI_API_KEY") at RUNTIME (not
# build time) - we keep that env-only discipline in the Docker variant too.
print("Setup ready. This video writes deploy config; no model call is made here.")
```

## Cell 4 - Markdown: Concept (Docker Space), Beat 1 (Problem) - the managed runtime boxes you in

```markdown
## Concept: the managed Gradio runtime is convenient but boxed in

MedAssist runs today as a managed Gradio Space: HF reads our `README.md` frontmatter (`sdk: gradio`,
`sdk_version`, `app_file: app.py`), installs `requirements.txt`, and runs `app.py` for us. That is
great until we need something the managed box does not give: a custom system (apt) package, a
specific server setup, or a non-Python tool. The managed runtime has no place to put that. We feel
the wall the moment a dependency is not a pip package.

<!-- on camera: say "the managed runtime is a sealed box - it installs your pip deps and runs your
app, but you cannot reach into the OS. The moment you need an apt package or a custom server, you are
stuck. The escape hatch is to bring your OWN box: a Dockerfile." -->
```

## Cell 5 - Code: Concept, Beat 1 (Problem) - runnable "what the managed frontmatter can express" (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): the managed Gradio frontmatter. Notice there is no
# field anywhere to say "also apt-get install libfoo" or "run my own server command". The managed
# runtime decides how the app is built and started; you only get to name the SDK version and the
# entry file. That is the ceiling we are about to break through.
managed_frontmatter = textwrap.dedent('''
    title: MedAssist
    emoji: "stethoscope"
    sdk: gradio
    sdk_version: 6.19.0
    app_file: app.py
    python_version: "3.12"
    suggested_hardware: cpu-upgrade
''').strip()

fm = yaml.safe_load(managed_frontmatter)
print("managed Space build is fully controlled by HF; we only declare:")
for k in fm:
    print("  -", k)
print("\nthere is NO field here to install a system package or change the server command.")
```

## Cell 6 - Markdown: Concept, Beat 2 (Diagram) - managed vs Docker Space

```markdown
<!-- DIAGRAM: managed_vs_docker_space - side-by-side of the two Space build paths. LEFT (managed
Gradio SDK): README sdk: gradio + sdk_version + app_file: app.py -> HF managed runtime installs
requirements.txt and runs app.py -> serves demo on 7860. RIGHT (Docker): README sdk: docker +
app_port: 7860 -> HF runs YOUR Dockerfile (FROM python:3.12-slim, uid-1000 user, COPY + pip install
requirements, COPY app.py + medassist, EXPOSE 7860, CMD python app.py) -> serves the SAME demo on
7860. Both converge on the identical running app; the only difference is who controls the box. Mark
the right path "full control: custom system packages, server setup". -->

The diagram shows the two build paths converging on the SAME running app. On the left the managed
runtime builds and starts the app for you; on the right your `Dockerfile` does, and you control every
layer of the box. [View diagram](diagrams/managed_vs_docker_space.mmd)
```

## Cell 7 - Markdown: Concept, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: the smallest Dockerfile that serves a Gradio app on 7860

Before we touch MedAssist, let us build the Docker Space pattern in isolation: a tiny Dockerfile that
serves ANY Gradio app on `0.0.0.0:7860`, plus the `sdk: docker` frontmatter that tells HF to run it.
This is the whole concept in miniature - no MedAssist, just the four moving parts: a Python base, the
uid-1000 user (HF containers run as uid 1000), binding 0.0.0.0 on 7860, and `sdk: docker` +
`app_port: 7860` in the README.

<!-- on camera: fill the Dockerfile string and the docker frontmatter, then assert the lint. Say "this
is the pattern for ANY Docker Space: a base image, a non-root user, bind 0.0.0.0:7860, and tell HF
sdk: docker. MedAssist is just this pattern with our real app copied in." -->
```

## Cell 8 - Code: Concept, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). Write the SMALLEST Docker Space: a Dockerfile string that serves a
# generic Gradio app on 0.0.0.0:7860, and the sdk: docker frontmatter. Then a tiny lint that proves
# the four parts are present. No MedAssist here - just the Docker Space pattern in isolation.
# None
# <!-- after-fill reference:
# mini_dockerfile = textwrap.dedent('''
#     FROM python:3.12-slim
#     RUN useradd -m -u 1000 user
#     USER user
#     ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
#     WORKDIR $HOME/app
#     COPY --chown=user requirements.txt requirements.txt
#     RUN pip install --no-cache-dir --user -r requirements.txt
#     COPY --chown=user app.py app.py
#     ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
#     EXPOSE 7860
#     CMD ["python", "app.py"]
# ''').strip()
#
# mini_docker_frontmatter = textwrap.dedent('''
#     title: Tiny Gradio Docker Space
#     emoji: whale
#     sdk: docker
#     app_port: 7860
# ''').strip()
#
# # the four parts of any Docker Space:
# assert "FROM python:" in mini_dockerfile                       # 1. a Python base
# assert "useradd" in mini_dockerfile and "1000" in mini_dockerfile  # 2. the uid-1000 user
# assert "EXPOSE 7860" in mini_dockerfile and "0.0.0.0" in mini_dockerfile  # 3. bind 0.0.0.0:7860
# fm = yaml.safe_load(mini_docker_frontmatter)
# assert fm["sdk"] == "docker" and fm["app_port"] == 7860       # 4. sdk: docker + app_port
# assert "sdk_version" not in fm and "app_file" not in fm        # the Dockerfile defines the build
# print("isolated Docker Space pattern OK: base, uid-1000 user, 0.0.0.0:7860, sdk: docker")
# -->
```

## Cell 9 - Markdown: Concept, Beat 4 (App build) lead-in

```markdown
### Now we add this to MedAssist: a Dockerfile that ships our SAME app.py and requirements.txt

Time to bring the pattern to MedAssist. The Docker variant must ship the SAME deploy artifacts we
already have - the `app.py` entry point (which exposes `demo` from `build_demo` and `launch()`s it
on 0.0.0.0:7860) and the SAME pinned `requirements.txt` from Video 2 - plus the `medassist` package.
The corpus is NOT copied (the filesystem is ephemeral, Video 5; the index is rebuilt on start by
`ensure_index_ready`). We also write the `sdk: docker` README variant. We do NOT touch the bot's
brain - the Dockerfile reuses `app.py` and `requirements.txt` by exact name.

<!-- on camera: fill the medassist_dockerfile and docker_readme strings. Say "this copies our exact
app.py and pinned requirements.txt - the SAME ones the managed Space used - and runs python app.py,
which calls ensure_index_ready then serves demo on 7860. The brain is untouched; we just brought our
own box. Note we copy medassist but NOT the corpus - that is rebuilt on start." -->
```

## Cell 10 - Code: Concept, Beat 4 (App build) - bare # None teaching cell

```python
# App build (advances MedAssist). Write the REAL MedAssist Dockerfile and the sdk: docker README
# variant. It must: build FROM python:3.12-slim; run as the uid-1000 user; COPY + pip install the
# SAME pinned requirements.txt (Video 2) FIRST for layer caching; COPY the SAME app.py and the
# medassist package (NOT the corpus); bind 0.0.0.0 on 7860; CMD python app.py (which calls
# ensure_index_ready then serves demo). The README variant uses sdk: docker + app_port: 7860, no
# sdk_version / app_file.
# None
# <!-- after-fill reference:
# medassist_dockerfile = textwrap.dedent('''
#     FROM python:3.12-slim
#     RUN useradd -m -u 1000 user
#     USER user
#     ENV HOME=/home/user \\
#         PATH=/home/user/.local/bin:$PATH
#     WORKDIR $HOME/app
#     COPY --chown=user requirements.txt requirements.txt
#     RUN pip install --no-cache-dir --user -r requirements.txt
#     COPY --chown=user app.py app.py
#     COPY --chown=user medassist medassist
#     ENV GRADIO_SERVER_NAME=0.0.0.0 \\
#         GRADIO_SERVER_PORT=7860
#     EXPOSE 7860
#     CMD ["python", "app.py"]
# ''').strip()
#
# docker_readme_frontmatter = textwrap.dedent('''
#     title: MedAssist
#     emoji: stethoscope
#     colorFrom: indigo
#     colorTo: blue
#     sdk: docker
#     app_port: 7860
#     suggested_hardware: cpu-upgrade
#     pinned: false
# ''').strip()
#
# print(medassist_dockerfile)
# print("---")
# print(docker_readme_frontmatter)
# # these are the exact contents of the Dockerfile and the README-docker.md frontmatter we ship.
# -->
```

## Cell 11 - Markdown: Lint lead-in (Section 5)

```markdown
## Section 5: Lint the Dockerfile and the README variant, then wrap up

The on-camera proof for a config video is a static lint (the same check the reference app uses in
`tests/unit/test_deploy_dockerfile.py`): assert the Dockerfile builds from a Python base, installs
the pinned `requirements.txt`, runs as the uid-1000 user, and serves 0.0.0.0:7860; and assert the
README variant declares `sdk: docker` + `app_port: 7860` with no `sdk_version`. The live `docker
build` / `docker run` and the live Docker Space are the on-camera steps (no Docker daemon in Colab).
```

## Cell 12 - Code: Lint check (fully runnable in after; bare # None in before is NOT used here - this is the verification, written live)

```python
# App build (verification). Lint the medassist_dockerfile and docker_readme_frontmatter we wrote in
# Beat 4 - the SAME assertions as tests/unit/test_deploy_dockerfile.py. This is a teaching cell.
# None
# <!-- after-fill reference:
# # Dockerfile lint (V7.3 / V7.1):
# assert "FROM python:" in medassist_dockerfile, "must build from a Python base"
# assert "requirements.txt" in medassist_dockerfile and "-r requirements.txt" in medassist_dockerfile
# assert "pip install" in medassist_dockerfile, "must pip install the pinned requirements"
# assert "EXPOSE 7860" in medassist_dockerfile and "7860" in medassist_dockerfile, "must use app_port 7860"
# assert "0.0.0.0" in medassist_dockerfile, "must bind 0.0.0.0 so the platform can route"
# assert "useradd" in medassist_dockerfile and "1000" in medassist_dockerfile, "uid-1000 user"
# assert "USER user" in medassist_dockerfile, "must switch to the non-root user"
# # README variant lint (V7.2):
# rfm = yaml.safe_load(docker_readme_frontmatter)
# assert rfm["sdk"] == "docker", "the Docker variant must declare sdk: docker"
# assert rfm["app_port"] == 7860, "the Docker variant must set app_port: 7860"
# assert "sdk_version" not in rfm, "no sdk_version - the Dockerfile defines the build"
# print("Docker Space lint OK: Dockerfile + sdk: docker README variant are valid.")
# -->
```

## Cell 13 - Markdown: Wrap-up and bridge to Video 8

```markdown
## What we built this video, and what is next

We added the escape hatch: a `Dockerfile` and a `sdk: docker` README variant that ship the SAME
MedAssist - the same `app.py`, the same pinned `requirements.txt`, the same `demo` from `build_demo`
- now built from a container we fully control. The managed Gradio Space and the Docker Space converge
on the identical running app; the Docker variant just gives us the room to add custom system packages
or a custom server setup when we need it. The bot's brain is unchanged.

Next: Video 8 (Go Live and Share, Scored) treats the public Space as the finished product - it runs
the inherited `eval/probes.py` probe set against the LIVE hosted MedAssist and shares the public URL.
Whether the Space is the managed Gradio variant or this Docker variant, the app and the probes are
the same, so v8 picks up exactly where this video leaves off.

Take-home notes (web-validated, June 2026):
- HF Docker Space containers run as uid 1000 - create the user and use `COPY --chown=user`, or you
  hit permission errors writing files at runtime.
- Secrets are RUNTIME env vars, not build-time - read them with `os.environ.get(...)` at runtime; do
  not bake keys into the image (build-time `ARG`/secrets are a separate, advanced path).
- COPY `requirements.txt` and pip install FIRST, then COPY the code, so the deps layer is cached and
  the (pinned) build stays reproducible.
- The container must bind `0.0.0.0` on `app_port` (7860) or the platform cannot route to it.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear
- [ ] App Delta states before/app contents and the after/app additions (Dockerfile, README-docker.md),
      by exact artifact name (reuses `app.py`, `requirements.txt`, `demo`/`build_demo`)
- [ ] Colab setup: install (pyyaml) + imports, all runnable; no model call needed this video
- [ ] The concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] The concept has a diagram placeholder (2 diagrams indexed; >=1 per concept)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 12)
- [ ] Beat 3 is an isolated demo (a generic tiny Dockerfile, no MedAssist); Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifacts by exact name (`app.py`, `requirements.txt`,
      `demo`/`build_demo`, `ensure_index_ready`, `medassist` package)
- [ ] app_artifact_in (Video 6 app: `demo`, `app.py`, pinned `requirements.txt`) /
      app_artifact_out (same app + `Dockerfile` + `README-docker.md`) stated
- [ ] before/app == Video 6 after/app recorded in the plan (byte-for-byte)
- [ ] Slides outline present
- [ ] No new runtime library; `gradio==6.19.0` inherited; corpus referenced from assets/ (not copied)
- [ ] All library versions pinned to web-verified current stable (gradio 6.19.0, pyyaml 6.0.2)
- [ ] Recording timing reasonable for one video (~33 min)
- [ ] Bridges to Video 8 (go-live-and-share-scored) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/docs/hub/spaces-sdks-docker - a Docker Space sets `sdk: docker` in the
   README YAML; the default exposed port is 7860, changeable via `app_port: 7860`; the container runs
   with user id 1000, so create a `user` (`useradd -m -u 1000 user`, `USER user`) and set WORKDIR
   before any COPY/download, using `COPY --chown=user` to keep files user-owned. Secrets at RUNTIME
   are plain env vars read with `os.environ.get(...)`. Confirms the exact pattern the reference
   `Dockerfile` uses.
2. https://www.gradio.app/guides/deploying-gradio-with-docker - to containerize a Gradio app, set
   `GRADIO_SERVER_NAME="0.0.0.0"` and `EXPOSE 7860` in the Dockerfile so the app is reachable; Docker
   guarantees the app runs the same way regardless of where it is deployed (consistency). Confirms
   binding 0.0.0.0:7860 and the consistency/full-control value of the Docker variant.
3. https://huggingface.co/changelog/storage-buckets-for-spaces - Space disk is ephemeral and resets
   on restart; the old persistent-storage feature is gone, so the corpus/index must be rebuilt on
   start or mounted, not copied into the image and assumed durable. Confirms NOT copying the corpus
   into the Docker image (rebuilt on start via `ensure_index_ready`).
4. https://oneuptime.com - pin package versions in Dockerfiles for reproducible builds; copy
   `requirements.txt` first, run pip install, then copy the rest of the code so the deps layer is
   cached. Confirms the requirements-first COPY ordering and the pinned, reproducible build.
5. https://discuss.huggingface.co - environment variables/secrets in HF Spaces are available at
   RUNTIME, not build time; common Docker Space failures are permission errors (uid-1000) and the
   app not listening on the correct in-container port. Confirms the runtime-secrets take-home and the
   uid-1000 / port-binding gotchas.
