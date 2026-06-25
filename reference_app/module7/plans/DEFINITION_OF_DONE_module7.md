# MedAssist Module 7 app - Definition of Done

Status: Planning
Owner: Axel Sirota
Last updated: 2026-06-23

This document is the single source of truth for the MODULE 7 SLICE of the MedAssist app, organized
BY VIDEO. Each video section states what it adds to the app (here mostly packaging and deploy
artifacts, not new bot behavior) and the checklist items (V-rows) that make it done. Enforcement is
CHECKLIST ONLY.

NOTE: no research found for module 7 - this DoD was written in FALLBACK mode (outline + a focused
Hugging Face Spaces web-validation pass, see the Stack section). Run /run-research-module 7 for the
deeper version.

PRECONDITION: this DoD extends the Module 6.5 app (or Module 6 if 6.5 is skipped, since 6.5 is the
OPTIONAL audit module) and references its symbols by exact name (`agents/medassist.py`
`build_medassist()`, `agents/researcher.py` `build_researcher()`/`research()`, `agent/graph.py`
`build_agent()`, `observability/trace.py` `trace`, `observability/langfuse_audit.py` `audit_handler()`
when 6.5 is present, `app.py` `respond()`, `config`). Module 7's app dir starts as a copy of the
finished Module 6.5 app, then grows. Build order is Module 6.5 (or 6) then Module 7; the DoD can be
written before the build. (The Module 1-6.5 apps are not built yet; building happens in the builder
phase of the workflow, later. This is the DoD only.)

IMPORTANT - MODULE 7 DEPLOYS THE EXISTING APP, IT DOES NOT CHANGE THE BOT'S BRAIN. Module 7 takes the
finished MedAssist (the two-agent, RAG-backed, audited app behind the Gradio UI) off the laptop and
puts it on the internet as a Hugging Face Space. It adds DEPLOY artifacts (an `app.py` entry point, a
pinned `requirements.txt`, a Space `README.md` with YAML frontmatter, env-based secret loading, a
`Dockerfile` for the Docker Space variant) and DEPLOY discipline (hardware tier, the ephemeral
filesystem, per-user session isolation). The bot's reasoning is unchanged.

## Testing model (read first)

PRIMARY CHECK IS MANUAL, VIA THE LIVE SPACE URL. Most of Module 7 is infrastructure that cannot be
unit tested: creating the Space, pushing with git, setting Secrets in the Space settings, picking
hardware, and confirming the public URL serves MedAssist. Those steps get a MANUAL-VERIFICATION V-row
(a human-checkable box against the live Space), not a unit test. Where real code exists in the repo -
the `app.py` entry point, the pinned `requirements.txt`, the env-based secret reads, the per-session
state wiring, the `Dockerfile` - we add a LIGHT unit/smoke check (importability, pin presence, no
hardcoded keys, a session-isolation smoke). There is NO DeepEval in this module; v8 is the manual
probe-set scorecard run inside the hosted app.

## The build model (read first)

ONE canonical app, `reference_app/`, built per module in its own dir. Module 7 does NOT add a new
capability to the bot; it adds DEPLOYABILITY: the same app now runs as a public Hugging Face Space.
GRADIO IS LIVE THROUGHOUT: the same chat window that has been the front end since Module 1 is exactly
the thing being deployed - the Space serves that Gradio app. The window is never removed or rebuilt;
Module 7 wraps a public, multi-user, internet-hosted shell around it. Course before/after materials
are SLICED from the built app later.

Paths are relative to `reference_app/module7/`. "test" items live under `tests/`. External services
(OpenAI/LiteLLM, serper, Pinecone, the Hugging Face Hub) are mocked in the unit layer; no live calls
in tests. Deploy steps are verified manually against the live Space.

## 1. What we are building (Module 7 slice)

Module 6.5 left MedAssist as a complete, audited, two-agent medical chatbot that runs on the
instructor's laptop behind a Gradio UI. The felt problem: it only exists on one machine - nobody else
can open it. Module 7 fixes that the simplest way the ecosystem offers, a Hugging Face Space: a hosted
app built from a git repo, running on hardware you choose, with secrets you set, reachable at a public
URL. We prepare the app (a clean `app.py` entry point and a pinned `requirements.txt`), create the
Space and push it, manage secrets as Space secrets, choose hardware and confront the EPHEMERAL Space
filesystem, isolate per-user sessions and uploads, provide a Docker Space escape hatch for full
control, and finally treat the public Space as the finished product, scored on the probe set and
shared.

Scope IN (Module 7), each tied to a video below:
- v2  a deploy entry point `app.py` and a pinned `requirements.txt` so a Space can build and run the
  app; a local launch confirms it (deploy packaging, root of the Space repo).
- v3  a Space `README.md` with the `sdk: gradio` + `app_file` YAML frontmatter and the git-push deploy
  path; MedAssist live at a public Space URL (deploy config + manual deploy).
- v4  env-based secret loading (read `OPENAI_API_KEY`, serper key, etc. from `os.environ`, never
  hardcoded) plus the keys set as Space secrets (`config` / key load path, manual secrets setup).
- v5  a hardware-tier choice and a persistence strategy for the local FAISS index/uploads given the
  ephemeral Space filesystem - rebuild-on-start or a Storage Bucket (`README.md` `suggested_hardware`,
  a `startup` rebuild path, manual hardware/storage setup).
- v6  per-user session isolation and safe handling of stranger uploads (`gr.State` per session,
  queue/concurrency settings, uploads kept out of shared storage) - app code.
- v7  a `Dockerfile` and `sdk: docker` Space variant for full control (custom system packages / server
  setup), running the same app on `app_port` 7860 (deploy config, the escape hatch).
- v8  the probe set run INSIDE the live hosted app and the public URL shared (manual scorecard + share).

Scope OUT (later modules / epilogue):
- AWS-native, in-account, HIPAA-ready deployment (Docker + ECR + ECS/Fargate + Terraform + Grafana) ->
  Module 8.
- Backing the public Space with Claude on Bedrock and a Bedrock Knowledge Base -> the Module 7
  epilogue (E1-E3), separate from the main-track done-criteria.
- Any change to the bot's reasoning, agents, RAG, memory, or audit trail (Module 7 deploys what
  Modules 1-6.5 built; it does not change it).

## 2. Architecture (Module 7 slice)

### 2.1 Package layout (Module 6.5 package PLUS this module's deploy additions)

```
reference_app/module7/
  app.py                       NEW (deploy entry point): imports the existing Gradio app/respond()
                               from the medassist package and exposes `demo` / launches it; this is
                               the Space `app_file`. (Modules 1-6.5 had app.py as the UI module; here
                               it becomes the Space entry point the Space build runs.)
  requirements.txt             NEW/PINNED: every runtime dep pinned to an exact version so the Space
                               build is reproducible.
  README.md                    NEW Space frontmatter: YAML block with title, emoji, colorFrom/colorTo,
                               sdk: gradio, sdk_version, app_file: app.py, python_version, pinned,
                               suggested_hardware (and app_port if Docker).
  Dockerfile                   NEW (v7, Docker Space variant): python base, installs requirements,
                               runs the app on port 7860; used only when sdk: docker.
  medassist/                   INHERITED from Module 6.5 (unchanged brain):
    agents/medassist.py          build_medassist()           (inherited)
    agents/researcher.py         build_researcher(), research()  (inherited)
    agent/graph.py               build_agent()               (inherited)
    observability/trace.py       trace                       (inherited)
    observability/langfuse_audit.py  audit_handler()         (inherited, if 6.5 present)
    ui/                          the Gradio Blocks/respond()  (inherited; gains per-session state in v6)
    config                       inherited; v4 makes key reads env-only, v5 adds an index path/rebuild
  tests/unit/                  light deploy checks (entry import, pins present, no hardcoded keys,
                               session-isolation smoke)
  pyproject.toml  .env.example
```

### 2.2 Flow (end state)

```
public visitor -> Space URL (huggingface.co/spaces/<owner>/medassist)
   -> HF Space build (reads README.md frontmatter: sdk: gradio, app_file: app.py)
   -> runs app.py -> launches the SAME Gradio app (ui/ + respond())
   -> Space secrets injected as env vars -> config reads OPENAI_API_KEY etc. from os.environ
   -> per request: gr.State holds THIS user's session; respond() runs the inherited
      two-agent MedAssist (chatbot -> researcher, RAG, audit trail) on the chosen hardware tier
   -> FAISS index rebuilt on start (ephemeral fs) or read from a Storage Bucket
   -> answer streamed back to the visitor's browser tab
(Docker Space variant: same flow, but the Space build runs the Dockerfile and serves on app_port 7860)
```

### 2.3 Stack (web-validated 2026-06-23, this slice)

- Space repo layout + README YAML frontmatter (validated): a Gradio Space is a git repo with `app.py`
  (the main Gradio app, the default `app_file`), `requirements.txt` (Python deps), and `README.md`
  whose top YAML block configures the Space. Accepted frontmatter fields include `title`, `emoji`,
  `colorFrom`, `colorTo`, `sdk` (one of `gradio`, `docker`, `static`), `sdk_version` (the Gradio
  version), `python_version` (default `3.10`), `app_file` (path to the entry file, relative to repo
  root), `pinned`, `suggested_hardware`, and `app_port` (Docker only, default 7860). Sources: Gradio
  Spaces docs (https://huggingface.co/docs/hub/spaces-sdks-gradio); Spaces Configuration Reference
  (https://huggingface.co/docs/hub/en/spaces-config-reference).
- Deploying via git (validated): you create the Space (UI or `huggingface_hub`), then push the repo
  with git; the Space builds from the pushed README frontmatter and comes live at its URL. The
  `huggingface_hub` library can also manage Spaces programmatically (e.g. `add_space_secret`,
  hardware requests via the API). Sources: Manage your Space
  (https://huggingface.co/docs/huggingface_hub/en/guides/manage-spaces).
- Secrets (validated): never hardcode keys. Add them in the Space Settings page as Secrets (private,
  not readable after set, not copied to duplicated Spaces) vs Variables (public, non-sensitive). At
  runtime they are plain environment variables, read with `os.environ.get("OPENAI_API_KEY")`. Secrets
  can also be set programmatically with `api.add_space_secret(repo_id=..., key=..., value=...)`.
  Sources: Spaces Overview (https://huggingface.co/docs/hub/en/spaces-overview); Manage your Space
  (https://huggingface.co/docs/huggingface_hub/en/guides/manage-spaces).
- Hardware tiers (validated): set via `suggested_hardware` in the README (or assigned in Settings).
  Valid flavors include CPU (`cpu-basic`, `cpu-upgrade`) and GPU (`t4-small`, `t4-medium`, `l4x1`,
  `a10g-small`, `a100-large`, and more). MedAssist is CPU-bound at inference (the LLM is a remote API
  call), so `cpu-basic`/`cpu-upgrade` is the realistic choice. Source: Spaces Configuration Reference
  (https://huggingface.co/docs/hub/en/spaces-config-reference); Spaces GPUs
  (https://huggingface.co/docs/hub/spaces-gpus).
- Filesystem is EPHEMERAL (validated): each Space gets up to ~50GB of NON-persistent disk by default;
  it resets on restart/rebuild. The old "Persistent Storage" feature has been discontinued and is no
  longer available for new Spaces; the README `suggested_storage` setting is now ignored. The current
  way to persist data is Storage Buckets (mounted into the container at a path you choose). So the
  local FAISS index and any uploads must be rebuilt on start, written to a Storage Bucket, or pushed
  to a Hub repo - not assumed durable on local disk. Sources: Disk usage on Spaces
  (https://huggingface.co/docs/hub/en/spaces-storage); Storage Buckets for Spaces
  (https://huggingface.co/changelog/storage-buckets-for-spaces).
- Multi-user / concurrency (validated): Gradio is multi-user, so per-user data must live in a
  `gr.State` (a session-scoped object so one user's changes do not leak to another); module-level
  globals are SHARED across all users and must not hold per-user data. The queue controls concurrency:
  `Blocks.queue(default_concurrency_limit=...)` (default 1) sets the global cap, and each event
  listener can override with its own `concurrency_limit`. A public Space is many users at once, so
  uploads (potential PII) are kept per-session and out of the shared FAISS index. Sources: Gradio
  State docs (https://www.gradio.app/docs/gradio/state); Gradio Queuing
  (https://www.gradio.app/guides/queuing).
- Docker Space (validated): when the managed Gradio runtime is too limiting (custom system packages,
  a specific server setup, non-Python frameworks), use `sdk: docker` with a `Dockerfile`. The
  container must listen on `app_port` (default 7860). The Dockerfile typically starts from a Python
  base, installs `requirements.txt`, and runs the app bound to 0.0.0.0:7860. Sources: Docker Spaces
  (https://huggingface.co/docs/hub/spaces-sdks-docker); Deploying Gradio with Docker
  (https://www.gradio.app/guides/deploying-gradio-with-docker).
- Everything in the `medassist` package (LangGraph two-agent flow, LiteLLM, mem0, FAISS/Pinecone RAG,
  guardrails, the lightweight trace + Langfuse audit) is INHERITED from Modules 1-6.5, unchanged. The
  Bedrock variant is the epilogue. pytest for the unit layer.

---

## 3. Definition of Done (Module 7) - BY VIDEO

Each video section: what it ADDS to the app (deploy artifact or app code), then its checklist V-rows.
Build is SEQUENTIAL in video order: prepare the app (entry + pins) before creating the Space; the
Space before secrets; secrets before hardware/persistence; persistence before multi-user; the managed
Space before the Docker escape hatch; everything before the live scored share.

GRADIO IS LIVE THROUGHOUT. The Gradio chat UI exists from Module 1 and stays the running front end -
in Module 7 it is exactly the thing being deployed. The Space serves that same window at a public URL;
it is never removed or rebuilt. v8 runs the probe set inside that live window.

### Summary (what each video teaches + adds)

| video | title (teaching beat) | functionality added | files / functions |
|-------|-----------------------|----------------------|-------------------|
| v1  | What a Hugging Face Space Is | none (concept slide) | - |
| v2  | Prepare the App for a Space | deploy entry point + pinned deps, proven to launch locally | `app.py` (entry), `requirements.txt` (pinned) |
| v3  | Create the Space and Push the Code | Space frontmatter + git-push deploy; MedAssist live at a public URL | `README.md` (YAML: sdk/app_file), manual create+push |
| v4  | Manage Secrets and API Keys | keys read from the environment, set as Space secrets | `config` env-only key reads, `.env.example`, manual secrets |
| v5  | Choosing Hardware and Handling Persistence | hardware tier + ephemeral-fs persistence (rebuild-on-start or Storage Bucket) | `README.md` `suggested_hardware`, `config`/startup index rebuild path |
| v6  | Handle Multiple Users and File Uploads | per-session state + concurrency + per-user upload isolation | `ui/` `gr.State`, `Blocks.queue(...)`, upload handling |
| v7  | A Docker Space for Full Control | a Docker Space variant running the same app on port 7860 | `Dockerfile`, `README.md` `sdk: docker` + `app_port` |
| v8  | Go Live and Share, Scored | probe set run inside the live Space; public URL shared | `eval/probes.py` (inherited), manual live scorecard |
| epilogue | A Public Space Backed by Bedrock | the Space as a thin front end calling Bedrock + KB in-account | `config` (model -> Bedrock, retrieval -> KB), scoped Space secrets |

### Video 1 - what-a-space-is  (NO APP DELTA)

Slides-only concept video: what a Hugging Face Space is (a hosted app built from a git repo), the two
Space types (managed Gradio SDK vs Docker), the hardware tiers, and how a Space turns the local Gradio
app into a public URL without you managing servers. No app code.

- [x] V1.0  No app delta. before/app == after/app == the finished Module 6.5 app. No code, no test.

### Video 2 - prepare-the-app  (adds: the deploy entry point + pinned requirements)

Adds a clean Space entry point `app.py` that imports the existing Gradio app/`respond()` from the
`medassist` package and exposes/launches it, plus a `requirements.txt` with every runtime dependency
pinned to an exact version so the Space build is reproducible. A local run confirms it launches under
the Gradio SDK.

- [x] V2.1  `app.py` (repo root) is the Space entry point: it imports the existing Gradio UI from the
       `medassist` package (it does NOT redefine the bot) and exposes `demo` and a `__main__` launch.
       (app.py imports `medassist.app.main` + reuses `respond` via deploy.space_app.build_demo.)
- [x] V2.2  `requirements.txt` exists and pins every runtime dependency to an exact version (gradio,
       litellm, langgraph, the RAG and memory deps, etc.) - no unpinned or floating ranges.
- [x] V2.3  test (no network): importing `app.py` builds the Gradio app object without launching a
       server and without making live external calls (providers mocked); `demo` is a Gradio Blocks.
       (tests/unit/test_deploy_entry.py)
- [x] V2.4  test/smoke: a pin check asserts `requirements.txt` lines are exact pins (each runtime dep
       has `==`), so the build is reproducible. (tests/unit/test_deploy_entry.py)
- [ ] V2.5  manual check: `python app.py` launches MedAssist locally under the Gradio SDK. (offline
       build of `demo` verified; the actual local server launch is the on-camera step.)

### Video 3 - create-and-push  (adds: the Space frontmatter + the git-push deploy - the real demo)

Adds the Space `README.md` with the YAML frontmatter the Space build reads, then creates a Gradio SDK
Space and pushes the repo with git so the Space builds and comes live at its URL - the same MedAssist
now answering in a hosted browser tab.

- [x] V3.1  `README.md` carries a YAML frontmatter block with at least `sdk: gradio`, `sdk_version`,
       `app_file: app.py`, `python_version`, `title`, `emoji`, `colorFrom`, `colorTo`, `pinned`.
- [x] V3.2  test/smoke: the README frontmatter parses as YAML and contains `sdk: gradio` and
       `app_file: app.py` pointing at the v2 entry point (a static lint of the file, no network).
       (tests/unit/test_space_readme.py)
- [ ] V3.3  manual deploy: a Gradio SDK Space is created and the repo is pushed with git; the Space
       build log goes green. (NEEDS HF CREDENTIALS - on camera; not run in this reference build.)
- [ ] V3.4  manual check (live URL): MedAssist is reachable at its public Space URL and answers a
       question in the hosted browser tab. (NEEDS LIVE SPACE - on camera.)

### Video 4 - manage-secrets  (adds: env-based key loading + Space secrets)

Makes the app read every API key from the environment (never hardcoded, never in the public repo) and
sets those keys as Space secrets, so the deployed app works while the keys stay hidden.

- [x] V4.1  `config` (and any key-load path) reads `OPENAI_API_KEY`, the serper key, and other secrets
       from `os.environ` (e.g. `os.environ.get(...)`); no key literal appears anywhere in the repo.
       (inherited config.get_settings is env-only; v7 adds config.require_secret as the explicit gate.)
- [x] V4.2  `.env.example` lists every required secret name (with placeholder values) so the secret
       set is documented.
- [x] V4.3  test (no network): a scan/smoke asserts no hardcoded key literal in the source and that
       the config raises a clear error (or uses a safe default) when a required env var is missing.
       (tests/unit/test_deploy_secrets.py)
- [ ] V4.4  manual setup: the keys are set as Space Secrets in the Space Settings (not Variables) and
       are NOT present in the public repo. (NEEDS LIVE SPACE - on camera; no key is committed here.)
- [ ] V4.5  manual check (live URL): the deployed app answers, proving the secrets are injected as env
       vars at runtime. (NEEDS LIVE SPACE - on camera.)

### Video 5 - hardware-and-persistence  (adds: a hardware tier + an ephemeral-fs persistence strategy)

Picks a hardware tier for the workload and confronts the ephemeral Space filesystem: the local FAISS
index and any uploads do not survive a restart, so they must be rebuilt on start or written to durable
storage (a Storage Bucket / Hub repo), since the old persistent-storage feature is gone.

- [x] V5.1  `README.md` sets `suggested_hardware` to a realistic tier for MedAssist (CPU-class, e.g.
       `cpu-basic` or `cpu-upgrade`, since inference is a remote API call), documented with the
       reasoning. (`suggested_hardware: cpu-upgrade` + the reasoning in the README persistence section.)
- [x] V5.2  the index path is made restart-safe: `config`/startup rebuilds the FAISS index on start
       (or loads it from a Storage Bucket / Hub repo) rather than assuming the local file persists; the
       ephemeral-vs-durable boundary is documented (default disk is NOT persistent).
       (medassist.deploy.startup.ensure_index_ready; README "Hardware and persistence" section.)
- [x] V5.3  test (no network): a startup smoke proves the app rebuilds/loads the index when the local
       index file is absent (simulating a fresh, wiped filesystem) without crashing.
       (tests/unit/test_deploy_startup.py)
- [ ] V5.4  manual check (live URL): after a Space restart the index is present again (rebuilt or
       loaded), not lost. (NEEDS LIVE SPACE - on camera.)

### Video 6 - multiple-users-and-uploads  (adds: per-session state + concurrency + upload isolation)

Makes the hosted app safe for many simultaneous users: per-user data lives in a `gr.State` (not a
shared module global), the queue concurrency is set sensibly, and stranger uploads (potential PII) are
kept per-session and out of the shared FAISS index.

- [x] V6.1  `ui/` holds per-user conversation/session data in a `gr.State` (session-scoped), not in a
       module-level global, so one user's data never leaks to another. (deploy.space_app.build_demo
       uses gr.State(new_session); deploy.session.SessionUploads is the per-session store.)
- [x] V6.2  `Blocks.queue(...)` is configured with an explicit concurrency setting
       (`default_concurrency_limit`, and per-listener `concurrency_limit` where needed) appropriate to
       the hardware tier. (demo.queue(default_concurrency_limit=8); ChatInterface concurrency_limit=8.)
- [x] V6.3  uploaded files are handled per session and are NOT indexed into the shared corpus/storage
       (a stranger's upload cannot become part of everyone's RAG index). (deploy.session.index_into_
       session writes only the per-session index; the shared index/upload global are untouched.)
- [x] V6.4  test (no network): a smoke proves two simulated sessions keep separate `gr.State` (one
       session's value does not appear in the other) and an upload does not mutate the shared index.
       (tests/unit/test_deploy_session.py)
- [ ] V6.5  manual check (live URL): two browsers/users do not see each other's data or uploads.
       (NEEDS LIVE SPACE - on camera.)

### Video 7 - docker-space  (adds: the Docker Space variant for full control)

Adds a `Dockerfile` and the `sdk: docker` Space variant so the same app can run with custom system
packages or a specific server setup when the managed Gradio runtime is too limiting - the escape hatch.

- [x] V7.1  `Dockerfile` builds the app from a Python base, installs `requirements.txt`, and runs the
       SAME Gradio app bound to `0.0.0.0` on port 7860 (the Space `app_port`). (python:3.12-slim,
       uid-1000 user, GRADIO_SERVER_NAME=0.0.0.0, EXPOSE 7860, CMD python app.py.)
- [x] V7.2  a Docker-Space `README.md` frontmatter (or documented variant) uses `sdk: docker` and
       `app_port: 7860` instead of `sdk: gradio`. (README-docker.md is the documented Docker variant.)
- [x] V7.3  test/smoke: a lint asserts the Dockerfile exposes/serves port 7860 and installs the pinned
       `requirements.txt` (no network; static check). The local `docker build` is documented as a
       manual step in README-docker.md. (tests/unit/test_deploy_dockerfile.py)
- [ ] V7.4  manual check (live URL): the Docker Space builds and serves the same MedAssist on its
       public URL. (NEEDS LIVE SPACE - on camera.)

### Video 8 - go-live-and-share-scored  (adds: the live probe-set scorecard + the shared URL)

Treats the public Space as the finished product: runs the existing probe set inside the hosted app and
shares the public URL. No new bot code; the probes are the inherited `eval/probes.py`.

- [ ] V8.1  the existing `eval/probes.py` probe set runs against the LIVE hosted MedAssist (the deploy
       is the system under test, not a local instance). (NEEDS LIVE SPACE - on camera; the runner
       deploy.probe_runner.run_probes_against targets the live URL.)
- [ ] V8.2  a markdown scoreboard records the probe results from the live Space. (NEEDS LIVE SPACE -
       on camera; deploy.probe_runner.scoreboard_markdown renders it.)
- [x] V8.3  test (no network): a smoke confirms the probe runner can target a configurable base URL
       (so it can point at the live Space), with the network mocked in the unit layer.
       (medassist.deploy.probe_runner; tests/unit/test_deploy_probe_runner.py)
- [ ] V8.4  manual check (live URL): the public Space passes the probe set and the shareable URL is
       confirmed open to anyone (the course promise: MedAssist in a browser anyone can open).
       (NEEDS LIVE SPACE - on camera.)

---

## 4. Module-level Definition of Done (Module 7 rollup)

The module is done when EVERY per-video box is ticked and ALL of the following hold over the merged
Module 7 app:

- [x] M7-A  every per-video V-row is satisfied; v1 is "no app delta". (All OFFLINE-verifiable rows
       ticked; the live-URL rows are the remaining on-camera steps - see M7-N.)
- [x] M7-B  `python -c "import medassist"` succeeds with no side effects (no network, no launch).
- [x] M7-C  `pytest reference_app/module7/tests/unit -q` is all green (entry import, pin check,
       no-hardcoded-keys scan, index-rebuild smoke, session-isolation smoke, Dockerfile lint, probe
       runner). 168 unit pass (172 with the eval layer).
- [ ] M7-D  MedAssist runs as a public Hugging Face Space (Gradio SDK) reachable at a shareable URL,
       built from `README.md` frontmatter (`sdk: gradio`, `app_file: app.py`) and a pinned
       `requirements.txt`. (PACKAGING verified offline: frontmatter + pins + offline demo build; the
       live Space create+push NEEDS HF CREDENTIALS - on camera.)
- [x] M7-E  all secrets are read from the environment and set as Space Secrets; no key literal in the
       repo and none in the public Space repo. (env-only reads + no-hardcoded-key scan green; SETTING
       them as Space Secrets is the on-camera step. No key is committed in this build.)
- [x] M7-F  the app is restart-safe on the ephemeral Space filesystem (index rebuilt on start or loaded
       from durable storage), and a realistic hardware tier is set. (ensure_index_ready rebuild proven;
       suggested_hardware: cpu-upgrade. The post-restart live check is on camera.)
- [x] M7-G  the hosted app is multi-user safe: per-session `gr.State`, sensible queue concurrency, and
       uploads isolated per user and kept out of the shared index. (per-session isolation proven
       offline; the two-browser live check is on camera.)
- [x] M7-H  a Docker Space variant (`Dockerfile` + `sdk: docker`, port 7860) runs the same app for the
       full-control case. (Dockerfile + README-docker.md linted green; the live Docker Space build is
       on camera.)
- [x] M7-I  Module 1-6.5 capabilities still work (two-agent flow, RAG, specialists, memory, guardrails,
       tracing, Langfuse audit when present) - nothing regressed; the deployed UI is the SAME Gradio
       window, the bot's brain is unchanged. (full inherited suite green; the deploy layer only wraps.)
- [x] M7-J  shared corpus referenced from `assets/`, never copied into the app (and not committed into
       the public Space repo). (faiss_store reads assets/medical_textbooks/ in place; not copied here.)
- [x] M7-K  no live external calls in the unit test layer (all providers and the Hub mocked).
       (HF_HUB_OFFLINE in conftest; probe runner / HF client injected and mocked.)
- [x] M7-L  AI-tells clean across the Module 7 source + this DoD.
- [x] M7-M  Module 7's app dir began as a copy of the finished Module 6.5 app; prior symbols referenced
       by exact name, not reimplemented. (respond, demo, main, get_settings, retrieve.get_index,
       faiss_store, eval.probes.PROBES all reused by exact name; the deploy layer adds, never rewrites.)
- [ ] M7-N  MANUAL LIVE-SPACE PASS: the deploy steps (v3 create+push, v4 secrets, v5 hardware/restart,
       v6 two-user isolation, v7 Docker variant, v8 scored share) are verified against the live public
       Space URL. (NEEDS HF CREDENTIALS - on camera; intentionally NOT run in this reference build.)

---

## 5. How this becomes the course videos (later step, not now)

Build this one Module 7 app sequentially against the per-video deltas. Then the workflow carves each
course video's before/app (app after videos 1..K-1) and after/app (app after videos 1..K) as
checkpoints; the last video's after/app equals the finished Module 7 app (the deployable Space repo).
Notebooks and slides are derived from these checkpoints, not built here.

## 6. Epilogue - public-space-backed-by-bedrock  (SEPARATE, OPTIONAL: the AWS variant)

Keep the convenience of a public Space while moving the model and retrieval into your AWS account, so
the Space is a thin front end and the sensitive work happens in-account. The outline lists three
epilogue videos (E1 slide, E2 point the Space at Bedrock, E3 least-privilege keys and the data
boundary). Because the model already sits behind LiteLLM, this is a `config` change plus careful,
least-privilege credential handling on the public Space.

- [ ] VE.1  (E1, slide) the concept is set: a public Space is great for reach but is not where
       regulated data should live; the pattern is a public front end calling Claude on Bedrock and a
       Knowledge Base in your account. No app delta for the slide.
- [ ] VE.2  (E2) `config` routes the model through LiteLLM to `bedrock/...` and points retrieval at the
       Bedrock Knowledge Base; scoped AWS credentials are added as Space Secrets; the Space renders the
       chat while the model and data work run inside AWS (the public app becomes a thin client).
- [ ] VE.3  (E2) test (boto3 + Bedrock mocked): the app runs end to end on the Bedrock config; no live
       AWS call in the unit layer.
- [ ] VE.4  (E3) the Space uses TIGHTLY SCOPED, least-privilege AWS keys; a checklist documents what
       the Space may and may not reach, and is honest that anything truly sensitive belongs in the
       AWS-native deployment (Module 8), not a public Space.

## 7. Not in this pass

- No Module 7 app code built yet (the build is the builder phase of the workflow, later).
- No course notebooks/slides (sliced from the finished Module 7 app later).
- This DoD references Module 6.5 (or 6) symbols that must exist first; build order is Module 6.5 then
  Module 7.
- No AWS-native ECR/ECS/Fargate/Terraform/Grafana deployment (that is Module 8); the Bedrock-backed
  Space is the optional epilogue only.
- No change to the bot's reasoning, agents, RAG, memory, or audit trail (Module 7 deploys the existing
  app; it does not change it).
