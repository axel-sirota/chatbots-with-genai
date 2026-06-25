# Module 8 Video 2: Containerize MedAssist with Docker - Build Plan

> Title (recording): "Containerize MedAssist with Docker"
> Slug: dockerize-medassist
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

MedAssist is, by the end of the prior module, a fully built medical-assistant chatbot: a two-agent
system (the conversational chatbot plus a researcher sub-agent), RAG over the medical corpus,
specialist tools, mem0 memory, input/output guardrails, request tracing, and (if Module 6.5 is
included) a Langfuse audit trail, all served behind the SAME Gradio chat window that has been the
front end since Module 1. As code, the inherited finished app exposes `agents/medassist.py`
`build_medassist()`, `agents/researcher.py` `build_researcher()` / `research()`, `agent/graph.py`
`build_agent()`, `observability/trace.py` `trace`, optionally `observability/langfuse_audit.py`
`audit_handler()`, `app.py` `respond()` plus the Gradio launch, and `config`. The whole thing runs on
a laptop: you clone the repo, install the pinned `requirements.txt`, set a few keys in the
environment, and run `python app.py`.

The felt pain that opens Module 8 and is named in Video 1: a regulated medical product cannot ship as
"clone my repo and run this script on your machine." Different machines have different Python
versions, different installed libraries, a different OS; the keys live in someone's shell; nothing is
reproducible and nothing is monitored. Before MedAssist can go to AWS at all, it has to become a
single, frozen, runs-anywhere artifact. That artifact is a container image. Video 2 is the first
build of the module, and it is deliberately the smallest possible step toward the cloud: it does NOT
touch the bot's brain at all. It only PACKAGES the inherited app so that the exact same Gradio
MedAssist runs identically inside a Docker container as it does on the laptop, and it adds a tiny
health endpoint the later load balancer will probe.

Concretely this video adds three files alongside the inherited `medassist/` package: a `Dockerfile`
(repo root of the module app) that builds a slim Python image, installs the PINNED
`requirements.txt`, copies `app.py` and the `medassist` package, drops to a non-root user, binds
Gradio to `0.0.0.0:7860`, and runs `python app.py`; a `.dockerignore` that keeps secrets, the large
corpus, and infra/test files OUT of the build context so the image stays small, secret-free, and
reproducible; and a small `medassist/health.py` exposing `health_status()` and `mount_health(demo)`
so a load balancer can probe a cheap `GET /health` that returns 200 without ever calling the model.

The key insight the learner leaves with: a container is the unit of reproducible deployment. You
freeze the OS, the Python, the pinned dependencies, and your code into one image; that image is what
runs the same way on your laptop, on a teammate's machine, and on AWS Fargate later in this module.
Nothing about the agent changes; deployability is a layer you wrap AROUND a finished app, not a
rewrite of it. The corollary the learner also feels: secrets and big data do NOT belong in the image
(secrets are injected at run time, data is referenced from `assets/`), which is exactly why the
`.dockerignore` and the secret-free `Dockerfile` matter.

**Coordination with Video 1 (production-moving-parts)**: Video 1 is the slides-only concept opener of
Module 8. It maps the moving parts of a real AWS deployment (registry, ECS on Fargate, VPC, ALB,
Secrets Manager, IAM, all defined as code with Terraform) and writes NO code. Module 8's app dir
began as a byte-for-byte copy of the finished prior-module app, and Video 1 added nothing, so
`before/app` of THIS video equals Video 1's `after/app` equals the finished prior-module app. The
continuity gate is satisfied: `app_artifact_in` of Video 2 equals `app_artifact_out` of Video 1 (the
finished prior-module symbols, unchanged). Matches DoD V1.0 ("No app delta. before/app == after/app
== the finished prior-module app.").

**Coordination with Video 3 (push-to-ecr)**: This video hands forward a LOCAL container image of
MedAssist plus the health endpoint. Video 3 adds `deploy/build_and_push.sh`, which builds THAT SAME
`Dockerfile`, tags the image with a versioned tag, and pushes it to an Amazon ECR repository so ECS
can pull it. Video 3 does not change the image contents; it ships the image Video 2 defined to the
cloud. So `app_artifact_out` of Video 2 (the `Dockerfile`, `.dockerignore`, and `medassist/health.py`
wrapping the unchanged brain) is exactly `app_artifact_in` of Video 3, and the `HEALTH_PATH` constant
defined here is later consumed by the ALB target group in Video 6's `terraform/alb.tf`.

**Key decisions:**
- **Environment**: local laptop + Google Colab for the CONCEPT notebook. The notebook teaches what a
  container is and how a Dockerfile is structured WITHOUT requiring a Docker daemon (Colab has none):
  the isolated demos write and inspect Dockerfile text and a tiny FastAPI-style health route in pure
  Python, and the real `docker build` / `docker run` is the on-camera manual step (DoD V2.4). Bedrock
  does not appear here; this is the OpenAI/local main track, now being containerized.
- **LLM**: OpenAI (model id per manifest, routed through LiteLLM inherited from Module 2). The model
  is NOT called in this video's teaching cells: containerization is about packaging, so the concept is
  taught with zero token spend. The real model answers on camera when the container is run.
- **Library choices**: NO new Python runtime library is added to the bot. Docker is system tooling,
  not a pip dependency. The image installs the EXISTING pinned `requirements.txt` (gradio==6.19.0,
  openai==2.43.0, litellm==1.89.3, langgraph==1.2.4, faiss-cpu==1.14.3, torch==2.12.0, etc.) on a
  `python:3.12-slim` base (matches the resolved CPython 3.12 runtime). `medassist/health.py` uses only
  the FastAPI instance Gradio already serves (Gradio 6 is built on FastAPI/Starlette); no new pin.
- **Dataset / source choices**: none loaded this video. The medical corpus stays in repo-root
  `assets/` and is explicitly EXCLUDED from the image by `.dockerignore` (`assets/`, `*.faiss`,
  `*.index`); the image carries code only, and the index is rebuilt or mounted on start. This is the
  course-wide rule that data is shared, not copied, applied to the container layer.
- **App artifact**: carried IN = the finished prior-module symbols [`build_medassist`,
  `build_researcher`, `research`, `build_agent`, `trace`, optionally `audit_handler`, `app.py`
  `respond` + the Gradio launch, `config`, the pinned `requirements.txt`]; produced OUT = `Dockerfile`,
  `.dockerignore`, and `medassist/health.py` (`HEALTH_PATH`, `health_status()`, `mount_health(demo)`)
  wrapping that unchanged brain.
- **Diagram index** (three concepts, three diagrams):
  - Diagram slug: `laptop_vs_container.mmd`
  - Diagram path: `plans/module8/video_2/diagrams/laptop_vs_container.mmd`
  - Description: The core felt-pain before/after of the video, two side-by-side panels. LEFT panel
    titled "Laptop: works on my machine" shows a developer box with a loose cloud of mismatched parts
    around the MedAssist app: "OS: macOS / Ubuntu / Windows?", "Python 3.10 vs 3.12?", "pip installed
    the right versions?", "OPENAI key in MY shell", "corpus path on MY disk". A red caption reads "the
    app depends on the machine; a teammate or a server may not reproduce it; nothing is frozen or
    monitored". RIGHT panel titled "Container: one frozen artifact" shows a single sealed box labeled
    "image" containing a neat stack: "python:3.12-slim", "pinned requirements.txt", "app.py +
    medassist/ (code only)", "binds 0.0.0.0:7860". OUTSIDE the box, two arrows point IN at run time:
    "secrets injected at run (Secrets Manager, video 7)" and "corpus from assets/ (mounted/rebuilt)". A
    green caption reads "the same image runs identically on the laptop and on AWS Fargate later;
    secrets and data stay OUT of the image". This is the primary teaching device of the video.
  - Diagram slug: `dockerfile_layers.mmd`
  - Diagram path: `plans/module8/video_2/diagrams/dockerfile_layers.mmd`
  - Description: The Dockerfile read top to bottom as a stack of cached layers, explaining WHY the
    order is what it is. A vertical stack of labeled layers, bottom to top: "FROM python:3.12-slim
    (small, secure base)", "RUN useradd appuser (non-root: least privilege inside the container)",
    "WORKDIR /app", "COPY requirements.txt + RUN pip install --no-cache-dir  <-- cached unless deps
    change", "COPY app.py + medassist/  <-- changes often, kept ABOVE the deps layer", "USER appuser",
    "ENV GRADIO_SERVER_NAME=0.0.0.0  EXPOSE 7860", "CMD [python, app.py]". A side caption with arrows
    points at the two COPY layers: "requirements first so a code edit does NOT reinstall every
    dependency (layer caching)". A second caption points at the base + useradd + USER lines: "slim base
    + non-root + no secrets = small, reproducible, least-privilege image". This is the build mechanic
    teaching device.
  - Diagram slug: `alb_health_probe.mmd`
  - Diagram path: `plans/module8/video_2/diagrams/alb_health_probe.mmd`
  - Description: Why the container needs a cheap health endpoint, drawn as the later production probe
    path (introduced now, used in video 6). LEFT a box "ALB target group (video 6)" with a repeating
    arrow labeled "every few seconds: GET /health" pointing RIGHT into a box "the container (Gradio
    MedAssist, port 7860)". Inside the container two stacked routes are shown: a GREEN small route
    "GET /health -> {status: ok}  (no model, no retrieval, fast)" and a LARGER route "POST /  -> the
    full agent (slow: model + RAG)". A caption on the green route reads "trivial by design: proves the
    process is up so the ALB routes traffic; it must NOT run the agent or it would flap under load". A
    note at the bottom reads "HEALTH_PATH = /health is the ONE constant shared by the app (health.py)
    and the infra (alb.tf, video 6)". A faded fallback arrow shows "if /health is unavailable the ALB
    can probe / (the Gradio UI returns 200)". This is the operability teaching device.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte == the finished
prior-module app):
- the full MedAssist brain in the `medassist/` package: `agents/medassist.py` `build_medassist()`,
  `agents/researcher.py` `build_researcher()` / `research()`, `agent/graph.py` `build_agent()`, the
  RAG layer, specialists, mem0 memory, guardrails, `observability/trace.py` `trace`, optionally
  `observability/langfuse_audit.py` `audit_handler()`.
- `app.py` `respond()` plus the Gradio launch (the same chat window since Module 1), and `config`.
- the PINNED `requirements.txt` (gradio==6.19.0, openai==2.43.0, litellm==1.89.3, langgraph==1.2.4,
  faiss-cpu==1.14.3, torch==2.12.0, sentence-transformers==5.6.0, and the rest of the resolved set).
- NO deploy files yet (Module 8 is the first deploy module; before/app has no Dockerfile, no
  deploy/, no terraform/).

What `after/app/` must add this video (the concrete delta the build realizes; see DoD V2.1 to V2.3):
- `Dockerfile` (at the module app root): `FROM python:3.12-slim`; `RUN useradd --create-home --uid
  1000 appuser`; `WORKDIR /app`; `COPY requirements.txt requirements.txt` then `RUN pip install
  --no-cache-dir -r requirements.txt` (deps layer FIRST, for caching); `COPY app.py app.py` and `COPY
  medassist medassist` (code, NOT the corpus); `RUN chown -R appuser:appuser /app`; `USER appuser`;
  `ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860 PYTHONUNBUFFERED=1`; `EXPOSE 7860`;
  `CMD ["python", "app.py"]`. It packages the EXISTING `app.py` and `medassist` by exact name; it
  adds nothing to the brain.
- `.dockerignore` (at the module app root): excludes Python runtime junk (`__pycache__/`, `*.pyc`,
  `.pytest_cache/`), virtualenvs and env/secret files (`.venv/`, `.env`, `.env.*`), the large shared
  data (`assets/`, `*.faiss`, `*.index`), and infra/test/docs (`terraform/`, `deploy/`, `tests/`,
  `plans/`, `*.md`, `.git/`). Keeps the build context lean, secret-free, and corpus-free.
- `medassist/health.py` (NEW, small, inside the package): `HEALTH_PATH = "/health"` (the single
  constant the ALB target group in video 6 will point at); `health_status()` returning
  `{"status": "ok", "service": "medassist"}` (trivial, no model/retrieval/network); `mount_health(demo)`
  attaching a `GET /health` route onto the Gradio app's underlying FastAPI instance (`demo.app`),
  returning True if mounted and False (safe no-op, ALB falls back to `/`) if the internal FastAPI app
  is unavailable. It builds on the inherited Gradio `demo` object by exact name; it does NOT call the
  agent.

The bot's brain is UNCHANGED: `import medassist` still succeeds with no side effects, and every
prior-module capability still works. This video only adds the packaging and the operability probe.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Three slide groups, one per
concept, problem-first and diagram-led:

- Slide 1: Hook / title - "Containerize MedAssist with Docker". MedAssist is finished and runs on a
  laptop; today we make it a runs-anywhere artifact, the first step toward AWS. Frame: we change the
  PACKAGING, never the brain.
- Slide 2: The problem felt - "works on my machine" is not a deployment. Different OS, Python, and
  installed versions; keys in a shell; data on one disk; nothing reproducible or monitored. (Sets up
  diagram `laptop_vs_container`.)
- Slide 3: The concept + diagram - a container is one frozen artifact (OS + Python + pinned deps +
  code). Show `laptop_vs_container.mmd`. The same image runs on the laptop and on Fargate later.
- Slide 4: Inside the Dockerfile - the layered build and WHY the order matters. Show
  `dockerfile_layers.mmd`: slim base, non-root user, requirements-first for layer caching,
  `--no-cache-dir`, bind `0.0.0.0:7860`, `CMD python app.py`.
- Slide 5: Keep it lean and safe - `.dockerignore` excludes secrets (`.env`), the corpus (`assets/`,
  `*.faiss`), and infra/test files. Secrets are injected at run (video 7); data is referenced from
  `assets/`, never baked in.
- Slide 6: The health probe - the container needs a cheap `GET /health` for the load balancer.
  Show `alb_health_probe.mmd`: trivial 200, no model call, one shared `HEALTH_PATH` constant
  (consumed by `alb.tf` in video 6).
- Slide 7: Bridge into the build - next we write the Dockerfile, the .dockerignore, and health.py,
  build the image, and run the SAME Gradio MedAssist inside a container. Video 3 then pushes it to ECR.

## Deliverables

- **Before notebook (unsolved)**: `module_8/video_2/before/notebooks/dockerize_medassist.ipynb`
- **After notebook (solved)**:    `module_8/video_2/after/notebooks/dockerize_medassist.ipynb`
- **Before app (full copy)**:     `module_8/video_2/before/app/`  (== prior video after/app)
- **After app (full copy)**:      `module_8/video_2/after/app/`   (adds Dockerfile, .dockerignore, medassist/health.py)
- **Before slides (HTML deck)**:  `module_8/video_2/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (imports, no Docker daemon needed) | 3 min | Code (runnable) |
| Section 1: What a container is (problem + diagram + isolated demo) | 9 min | Problem + Diagram + 1 live-fill cell |
| Section 2: Writing the Dockerfile (diagram + isolated demo + app build) | 12 min | Problem + Diagram + 2 live-fill cells |
| Section 3: .dockerignore + the health endpoint (diagram + isolated + app build) | 11 min | Problem + Diagram + 2 live-fill cells |
| Section 4: Wrap-up + build/run on camera (manual) | 5 min | Narration + manual |
| **Total** | **~40 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# Containerize MedAssist with Docker

MedAssist is finished: a two-agent medical chatbot with RAG, memory, guardrails, and tracing, served
behind the same Gradio window since Module 1. So far it runs only on a laptop. In this video we make
it a CONTAINER: one frozen, runs-anywhere artifact, the first step toward shipping it on AWS.

We change the PACKAGING, never the brain. By the end you will understand:
- why "works on my machine" is not a deployment, and what a container fixes
- how a Dockerfile is structured and WHY the layer order matters (slim base, non-root, deps first)
- why secrets and the corpus stay OUT of the image (.dockerignore)
- why the container needs a cheap /health endpoint for the load balancer later

The real `docker build` and `docker run` happen on camera (Colab has no Docker daemon); here we teach
the concepts and inspect the files we will add to MedAssist.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Setup

This is a concept notebook. We do NOT need a Docker daemon here: we write and inspect Dockerfile text
and a tiny FastAPI-style health route in pure Python. Installs are light; the model is never called in
this video (containerization is about packaging, not inference).
```

## Cell 2 - Code: Installs

```python
# fastapi is what Gradio is built on; we use it to demo the health route in isolation.
# (gradio is already part of MedAssist's pinned requirements; here we only need fastapi + the client.)
!pip install -q fastapi==0.115.* "starlette<1" httpx==0.28.1
```

## Cell 3 - Code: Imports + OpenAI/LiteLLM client + getpass (setup, runnable)

```python
import os
import getpass
import textwrap

# The OpenAI key is set up exactly as in earlier videos via LiteLLM, for parity - but note: this
# video does NOT call the model. Containerization is about packaging the finished app, so we keep the
# token spend at zero. The key is read here only to mirror the app's real config flow.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key (not called this video): ")

# litellm is the inherited provider-swappable client from Module 2; imported for parity, unused here.
import litellm  # noqa: F401
print("Setup ready. No model call in this video - we are packaging MedAssist, not running it.")
```

## Cell 4 - Markdown: Concept 1 - "Works on my machine" is not a deployment (Beat 1 Problem)

```markdown
## Section 1: What a container actually is

MedAssist runs today only because YOUR machine happens to have the right Python, the right installed
versions, your keys in the shell, and the corpus on your disk. Hand it to a teammate or a server and
any of those can differ, and the app breaks or behaves differently. There is no frozen, reproducible
unit to ship, and nothing to monitor. That is the pain a container removes.

<!-- on camera: I say out loud the four things that differ machine to machine - OS, Python version,
installed package versions, where the keys and data live - and point out that none of them are frozen
today. This is the felt pain before we reach for Docker. -->
```

## Cell 5 - Markdown: Concept 1 Diagram (Beat 2)

```markdown
<!-- DIAGRAM: laptop_vs_container -->

The diagram contrasts the laptop (the app depends on the machine: OS, Python, versions, keys, data
paths all vary) with a container (one frozen image carrying the slim base, pinned deps, and code
only, with secrets and data injected at run time). The same image will run on the laptop now and on
AWS Fargate later.

[View diagram](diagrams/laptop_vs_container.mmd)
```

## Cell 6 - Markdown: Concept 1 isolated demo lead-in (Beat 3)

```markdown
A container freezes the things that vary. Let's make that concrete with a tiny, app-free example:
capture this machine's "environment fingerprint" - the kind of thing that differs from machine to
machine and that a container would pin. This is NOT MedAssist; it is just to feel what "frozen vs not"
means.

<!-- on camera: I fill the cell live. I read the current Python version and a couple of package
versions, then say "a container pins exactly these, so the image is identical everywhere." -->
```

## Cell 7 - Code: Concept 1 isolated demo (Beat 3, bare # None)

```python
# None
```

## Cell 8 - Markdown: Concept 2 - The Dockerfile and why order matters (Beat 1 Problem)

```markdown
## Section 2: Writing the Dockerfile

So we want a frozen image. The recipe for building it is a Dockerfile. But a naive Dockerfile that
copies everything and reinstalls dependencies on every code change is slow and bloated, and one that
runs as root or bakes in secrets is a security problem. The order of the instructions and the choice
of base image are not cosmetic: they decide build speed, image size, and safety.

<!-- on camera: I describe the naive trap first - "COPY . . then pip install" reinstalls every
dependency whenever any source file changes, and running as root is needless privilege - so the
learner feels why the careful ordering below exists. -->
```

## Cell 9 - Markdown: Concept 2 Diagram (Beat 2)

```markdown
<!-- DIAGRAM: dockerfile_layers -->

The diagram reads the Dockerfile top to bottom as cached layers: slim base, a non-root user, then the
KEY ordering - copy requirements.txt and install deps BEFORE copying the app code, so a code edit does
not reinstall every dependency. It ends with binding 0.0.0.0:7860 and the CMD.

[View diagram](diagrams/dockerfile_layers.mmd)
```

## Cell 10 - Markdown: Concept 2 isolated demo lead-in (Beat 3)

```markdown
Before we write MedAssist's real Dockerfile, let's practice the SHAPE in isolation: assemble a minimal
Dockerfile as a Python string for a trivial one-file app, putting the requirements-install layer
ABOVE the code-copy layer, and print it. This is app-free - it just teaches the layout and the
caching-friendly order.

<!-- on camera: I fill the string live, narrating each line - FROM slim, non-root user, requirements
first then install, code after, EXPOSE, CMD - and point at WHY deps come before code. -->
```

## Cell 11 - Code: Concept 2 isolated demo (Beat 3, bare # None)

```python
# None
```

## Cell 12 - Markdown: Concept 2 app build lead-in (Beat 4)

```markdown
Now the real thing: MedAssist's `Dockerfile`. It packages the EXISTING app by exact name - `app.py`
and the `medassist` package - on a `python:3.12-slim` base, installs the inherited pinned
`requirements.txt`, drops to a non-root `appuser`, binds Gradio to `0.0.0.0:7860`, and runs
`python app.py`. It adds NOTHING to the brain; it only wraps it.

<!-- on camera: this is the after/app delta. I write the Dockerfile that goes at the module app root,
referencing requirements.txt, app.py and medassist/ by exact name, and stress that the corpus is NOT
copied - it comes from assets/ at run time. -->
```

## Cell 13 - Code: Concept 2 app build - MedAssist Dockerfile (Beat 4, bare # None)

```python
# None
```

## Cell 14 - Markdown: Concept 3 - Keep secrets and data out; add a health probe (Beat 1 Problem)

```markdown
## Section 3: A lean, safe image and a health endpoint

Two things are still wrong with a careless image. First, if the build context includes your `.env` or
the corpus, those get baked into the image: secrets leak and the image bloats. Second, when MedAssist
runs behind a load balancer later, the balancer must constantly check "is this container healthy?" -
but it cannot do that by sending a real chat request (that calls the model and is slow; under load it
would make a perfectly healthy task look broken). We need a cheap, dedicated health route.

<!-- on camera: I name both failure modes - a secret-or-corpus-laden image, and a health check that
accidentally runs the agent - so the learner feels why .dockerignore and a trivial /health both
matter. -->
```

## Cell 15 - Markdown: Concept 3 Diagram (Beat 2)

```markdown
<!-- DIAGRAM: alb_health_probe -->

The diagram shows the later production probe path: the load balancer hits a trivial GET /health that
returns 200 without calling the model, separate from the heavy POST / that runs the full agent. One
shared HEALTH_PATH constant ties the app and the infra together, and the balancer can fall back to /
if /health is unavailable.

[View diagram](diagrams/alb_health_probe.mmd)
```

## Cell 16 - Markdown: Concept 3 isolated demo lead-in (Beat 3)

```markdown
Gradio 6 is built on FastAPI. So the health route is just a tiny FastAPI GET that returns a 200
payload. Let's prove the idea in isolation: build a bare FastAPI app, add a `/health` route that
returns `{"status": "ok"}`, and call it with the test client - no model, no Gradio, no MedAssist.

<!-- on camera: I fill this live - a 5-line FastAPI app with a /health route and a TestClient assertion
that it returns 200 and the ok payload. This is the mechanic we will mount onto Gradio next. -->
```

## Cell 17 - Code: Concept 3 isolated demo - FastAPI /health (Beat 3, bare # None)

```python
# None
```

## Cell 18 - Markdown: Concept 3 app build lead-in (Beat 4)

```markdown
Now we add this to MedAssist. We write `medassist/health.py` with the shared `HEALTH_PATH = "/health"`
constant, a trivial `health_status()` (no model, no retrieval), and `mount_health(demo)` that attaches
a GET `/health` route onto the inherited Gradio `demo` object's underlying FastAPI app (`demo.app`),
returning True if it mounted and False (safe no-op) otherwise. The later `alb.tf` (video 6) points its
target-group health check at this exact `HEALTH_PATH`.

<!-- on camera: this is the after/app delta inside the package. I write health.py referencing the
inherited demo by exact name, and explain that this is the ONE constant the infra in video 6 will
share. We also note the .dockerignore that keeps .env and assets/ out of the image. -->
```

## Cell 19 - Code: Concept 3 app build - medassist/health.py (Beat 4, bare # None)

```python
# None
```

## Cell 20 - Markdown: Manual build/run note (on camera)

```markdown
## Section 4: Build and run it (on camera)

With the `Dockerfile`, `.dockerignore`, and `medassist/health.py` in place, the on-camera step is:

    docker build -t medassist:dev .
    docker run -p 7860:7860 -e OPENAI_API_KEY=$OPENAI_API_KEY medassist:dev

Then open http://localhost:7860 and ask MedAssist a question: it answers IDENTICALLY to the laptop
app, because it IS the same app, now frozen in a container. (DoD V2.4 manual check.) The corpus is
referenced from assets/ at run time, and the key is passed in at run time - never baked into the image.

<!-- on camera: I run docker build and docker run live, open the browser, ask one medical question,
and show the answer matches the laptop version - the brain is unchanged, only the packaging is new. -->
```

## Cell 21 - Markdown: Wrap-up and bridge to Video 3

```markdown
## Wrap-up

We containerized MedAssist WITHOUT touching the brain: a `Dockerfile` that freezes a slim Python base,
the pinned dependencies, and the code (deps layer first for caching, non-root user, bound to
0.0.0.0:7860); a `.dockerignore` that keeps secrets and the corpus out so the image is lean and safe;
and a tiny `medassist/health.py` exposing a cheap `/health` the load balancer will probe later. The
same Gradio MedAssist now runs identically in a container.

Next, in Video 3, we push this exact image to Amazon ECR: `deploy/build_and_push.sh` builds this
Dockerfile, tags the image with a versioned tag, and pushes it so AWS ECS can pull it. The local
container becomes a cloud-ready image.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (containerize the finished app, do not change the brain)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (Dockerfile, .dockerignore, medassist/health.py with HEALTH_PATH / health_status / mount_health)
- [ ] Colab setup: install + imports + getpass, all runnable; model deliberately NOT called this video
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 concepts, 3 diagrams indexed)
- [ ] Every teaching code cell is a bare `# None` (cells 7, 11, 13, 17, 19)
- [ ] Beat 3 is an isolated demo (env fingerprint, Dockerfile-string shape, bare FastAPI /health);
      Beat 4 advances MedAssist (the real Dockerfile; medassist/health.py)
- [ ] Beat 4 references the prior app artifact by exact name (app.py, medassist package, the Gradio
      demo, requirements.txt)
- [ ] app_artifact_in / app_artifact_out stated in App Delta and Key decisions
- [ ] before/app == prior after/app recorded (== Video 1 after/app == finished prior-module app)
- [ ] Slides outline present (7 slides, problem-first, diagram-led)
- [ ] No new pip dependency added to the bot; image installs the existing pinned requirements.txt
- [ ] No dataset loaded; corpus stays in assets/ and is excluded by .dockerignore
- [ ] All library versions referenced are the web-verified pinned set (gradio 6.19.0, python 3.12-slim)
- [ ] Recording timing reasonable for one video (~40 min)
- [ ] Bridges to Video 3 (push-to-ecr) in wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://www.gradio.app/main/guides/deploying-gradio-with-docker - The canonical Gradio Docker
   pattern: a Dockerfile with `EXPOSE 7860` and `GRADIO_SERVER_NAME="0.0.0.0"` so the app is reachable
   outside the container; build with `docker build .` and run with `docker run -p 7860:7860 <image>`.
   Confirms the Dockerfile's EXPOSE 7860, ENV GRADIO_SERVER_NAME=0.0.0.0, and CMD running app.py.
2. https://docs.docker.com / Docker best-practices (via "Docker Best Practices for Python Developers",
   testdriven.io, and the non-root/slim posts) - Use a non-root user and a slim base image, copy
   requirements.txt and install dependencies BEFORE copying source so a code change does not bust the
   dependency layer cache, and use `pip install --no-cache-dir`. Confirms the FROM python:3.12-slim,
   useradd appuser / USER appuser, requirements-first ordering, and --no-cache-dir in the Dockerfile.
3. https://stackoverflow.com (Docker non-root User Best Practices for Python Images) and
   jonesrussell.github.io (Secure Your Containers With Non-Root Users) - Non-root users, minimal base
   images, and keeping secrets out of layers are the security basics for every Dockerfile. Confirms
   the non-root runtime user and the secret-free image (secrets injected at run, never baked in).
4. https://www.kdnuggets.com (5 Docker Best Practices for Faster Builds and Smaller Images) and
   medium.com (Getting Control Of Your .dockerignore Files) - Always add `.env` and credential files,
   plus large data files that do not need to be in the image, to `.dockerignore` to keep images small,
   builds fast, and secrets out. Confirms the .dockerignore excluding .env, assets/, *.faiss, and
   infra/test files.
5. https://www.gradio.app (Gradio Docs - mounting Blocks on a FastAPI app) and
   https://github.com/gradio-app/gradio (embedding Gradio within FastAPI) - Gradio is built on FastAPI;
   a Gradio Blocks app is served by / can be mounted on a FastAPI instance, so a custom route (a GET
   /health) can be added to the FastAPI app Gradio serves. Confirms mount_health(demo) attaching a
   GET /health route onto demo.app and the safe no-op fallback when that internal app is unavailable.
6. https://repost.aws (ALB target group health check failures) and AWS ECS/ALB health-check guidance
   (via the FastAPI-Fargate search results) - An ALB target group health-checks each task at a
   lightweight HTTP path expecting a 200; the check should be cheap so a healthy task is not judged
   unhealthy under load. Confirms the trivial /health endpoint design (no model/retrieval) and the
   shared HEALTH_PATH constant the alb.tf target group (video 6) will probe.
```
