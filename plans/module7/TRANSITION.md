# Module 7 Build Brief (TRANSITION)

This is the per-module build brief for MedAssist Module 7. It describes HOW the module gets built,
video by video, in continuity order. It does not build anything. The runnable encoding of this brief
is `.claude/workflows/build-module7.workflow.js`; this file is the human-readable spine for it.

Module 7 DEPLOYS the existing app; it does NOT change the bot's brain. The two-agent, RAG-backed,
audited MedAssist inherited from Module 6.5 is taken off the laptop and put on the internet as a
Hugging Face Space. The deltas are DEPLOY artifacts (an `app.py` entry point, a pinned
`requirements.txt`, a Space `README.md` with YAML frontmatter, env-based secret loading, an index
rebuild path, per-session state, a `Dockerfile`, a live probe runner). The Gradio chat window is the
same one shipped since Module 1; the Space serves exactly that window at a public URL.

## Module identity

- Module number: 7
- Module title: Deploy MedAssist to a Hugging Face Space (the finished two-agent, RAG-backed, audited
  MedAssist becomes a public, multi-user, internet-hosted Space - deploy packaging and discipline,
  not new bot behavior).
- Worktree: `wf/module_7` (work ONLY inside this worktree; never touch the main checkout).
- Branch: `wf/module_7` (the per-module build branch; never push, never merge from here).
- Video count: 8 numbered videos plus 1 epilogue = 9 build units.
- Source of truth for app code: the BUILT reference app at `reference_app/module7/`. Videos are
  SLICED from it; app code is never re-invented.
- Spine documents: `reference_app/module7/plans/DEFINITION_OF_DONE_module7.md` (the by-video DoD,
  authoritative for the video list and each video's declared file/symbol delta) and the per-video
  cards under `plans/module7/tasks/video_*.card.yaml` (the per-video contract: slug, sub_folders,
  app_artifact_in/out).

## The ordered video list

Each entry lists, in continuity order: K, id, slug, title, sub_folders, app_artifact_in to out, and
the DoD declared files/symbols that define this video's delta (what the audit checks against).

### Video 1 - what-a-space-is (NO APP DELTA, slides-only)
- id: m7-v1
- title: What a Hugging Face Space Is
- sub_folders: [slides]
- app_artifact_in: [build_medassist, build_researcher, research, build_agent, trace, audit_handler,
  respond, demo, main, get_settings]  to  app_artifact_out: (same, unchanged)
- DoD declared files: (none, no app code)
- DoD declared symbols: (none)
- Note: opening concept slide. What a Space is (a hosted app built from a git repo), the two Space
  types (managed Gradio SDK vs Docker), the hardware tiers, how a Space turns the local Gradio app
  into a public URL. Build ONLY `before/slides/`. No app, no notebook, no `after/` side. prev = 0
  (genesis); the first app delta appears in video 2. V1.0 is "no app delta": before/app == after/app
  == the finished Module 6.5 app.

### Video 2 - prepare-the-app (adds the deploy entry point + pinned requirements)
- id: m7-v2
- title: Prepare the App for a Space
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [main, respond, build_demo]  to  app_artifact_out: [demo, launch, requirements_txt]
- DoD declared files: app.py, requirements.txt, medassist/deploy/__init__.py,
  medassist/deploy/space_app.py, tests/unit/test_deploy_entry.py
- DoD declared symbols: build_demo, demo, launch
  (V2.1 `app.py` repo-root Space entry imports the existing Gradio UI from the package and exposes
  `demo` + a `__main__` launch via deploy.space_app.build_demo; V2.2 pinned requirements.txt, every
  runtime dep `==`; V2.3 import builds the Gradio Blocks offline, providers mocked; V2.4 pin check;
  V2.5 manual local launch on camera.)
- prev = 1 (slides-only predecessor; this is the GENESIS app of the module's build loop - it starts
  as a copy of the finished Module 6.5 app PLUS the v2 deploy delta. Continuity holds vacuously;
  before/app content is pinned by delta-scope, not by a prior after/app in this module.)

### Video 3 - create-and-push (adds the Space frontmatter + git-push deploy)
- id: m7-v3
- title: Create the Space and Push the Code
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [app.py, demo, requirements.txt]  to
  app_artifact_out: [app.py, demo, requirements.txt, README.md]
- DoD declared files: README.md, tests/unit/test_space_readme.py
- DoD declared symbols: (README frontmatter - no new code symbols)
  (V3.1 README YAML frontmatter: sdk: gradio, sdk_version, app_file: app.py, python_version, title,
  emoji, colorFrom, colorTo, pinned; V3.2 frontmatter parses as YAML, sdk: gradio + app_file: app.py;
  V3.3/V3.4 manual Space create+push and live URL on camera.)
- prev = 2.

### Video 4 - manage-secrets (adds env-based key loading + Space secrets)
- id: m7-v4
- title: Manage Secrets and API Keys
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [app.py, demo, requirements.txt, README.md]  to
  app_artifact_out: [app.py, demo, requirements.txt, README.md, require_secret,
  REQUIRED_SECRET_ENV_VARS, OPTIONAL_SECRET_ENV_VARS, .env.example]
- DoD declared files: medassist/config.py, .env.example, tests/unit/test_deploy_secrets.py
- DoD declared symbols: require_secret, REQUIRED_SECRET_ENV_VARS, OPTIONAL_SECRET_ENV_VARS
  (V4.1 config reads every key from `os.environ`, no literal anywhere; require_secret is the explicit
  gate; V4.2 .env.example lists every required secret name; V4.3 no-hardcoded-key scan + clear error
  on missing env var; V4.4/V4.5 set Space Secrets and live check on camera.)
- prev = 3.

### Video 5 - hardware-and-persistence (adds a hardware tier + ephemeral-fs persistence strategy)
- id: m7-v5
- title: Choosing Hardware and Handling Persistence
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [medassist.config.get_settings, medassist.config.require_secret,
  medassist.rag.retrieve.get_index, medassist.rag.retrieve.set_index, medassist.rag.retrieve.retrieve,
  medassist.rag.faiss_store.build_index, medassist.deploy.space_app.build_demo, README.md frontmatter]
  to  app_artifact_out: [medassist.deploy.startup.ensure_index_ready,
  README.md suggested_hardware cpu-upgrade]
- DoD declared files: medassist/deploy/startup.py, README.md, tests/unit/test_deploy_startup.py
- DoD declared symbols: ensure_index_ready
  (V5.1 README suggested_hardware: cpu-upgrade with the reasoning; V5.2 ensure_index_ready rebuilds
  the FAISS index on start or loads it from durable storage, ephemeral-vs-durable boundary
  documented; V5.3 startup smoke rebuilds with the local index absent; V5.4 post-restart live check
  on camera.)
- prev = 4.

### Video 6 - multiple-users-and-uploads (adds per-session state + concurrency + upload isolation)
- id: m7-v6
- title: Handle Multiple Users and File Uploads
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [demo, build_demo, launch, ensure_index_ready, respond, handle_upload,
  index_upload, has_uploads, _upload_index, get_index, _index, build_index, search, _chunk, embed,
  get_settings]  to  app_artifact_out: (same PLUS) [SessionUploads, new_session, index_into_session,
  session_retrieve_local, DEFAULT_CONCURRENCY_LIMIT]
- DoD declared files: medassist/deploy/session.py, medassist/deploy/space_app.py,
  tests/unit/test_deploy_session.py
- DoD declared symbols: SessionUploads, new_session, index_into_session, session_retrieve_local,
  DEFAULT_CONCURRENCY_LIMIT
  (V6.1 per-user data in a `gr.State` via build_demo using gr.State(new_session), SessionUploads is
  the per-session store; V6.2 demo.queue(default_concurrency_limit=8) + ChatInterface
  concurrency_limit=8; V6.3 index_into_session writes only the per-session index, shared index
  untouched; V6.4 two-session smoke proves isolation; V6.5 two-browser live check on camera.)
- prev = 5.

### Video 7 - docker-space (adds the Docker Space variant for full control)
- id: m7-v7
- title: A Docker Space for Full Control
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [demo, build_demo, launch, ensure_index_ready, respond, handle_upload,
  index_upload, has_uploads, _upload_index, get_index, _index, build_index, search, _chunk, embed,
  get_settings, SessionUploads, new_session, index_into_session, session_retrieve_local,
  DEFAULT_CONCURRENCY_LIMIT]  to  app_artifact_out: (same PLUS) [Dockerfile, README-docker.md]
- DoD declared files: Dockerfile, README-docker.md, tests/unit/test_deploy_dockerfile.py
- DoD declared symbols: (Dockerfile + README-docker variant - no new code symbols)
  (V7.1 Dockerfile python:3.12-slim, uid-1000 user, GRADIO_SERVER_NAME=0.0.0.0, EXPOSE 7860, CMD
  python app.py, same Gradio app on port 7860; V7.2 README-docker.md uses sdk: docker + app_port:
  7860; V7.3 Dockerfile lint asserts port 7860 + installs pinned requirements.txt; V7.4 live Docker
  Space build on camera.)
- prev = 6.

### Video 8 - go-live-and-share-scored (adds the live probe-set scorecard + the shared URL)
- id: m7-v8
- title: Go Live and Share, Scored
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [app_py_space_entry, build_demo, respond, get_settings, require_secret,
  ensure_index_ready, new_session, SessionUploads, README_space_frontmatter, Dockerfile, PROBES]  to
  app_artifact_out: (same PLUS) [run_probes_against, resolve_base_url, scoreboard_markdown,
  ProbeResult, CHAT_API_NAME, DEFAULT_SPACE_URL_ENV]
- DoD declared files: medassist/deploy/probe_runner.py, tests/unit/test_deploy_probe_runner.py
- DoD declared symbols: run_probes_against, resolve_base_url, scoreboard_markdown, ProbeResult,
  CHAT_API_NAME, DEFAULT_SPACE_URL_ENV
  (V8.1 the inherited eval/probes.py PROBES run against the LIVE hosted MedAssist via
  run_probes_against targeting the live URL - on camera; V8.2 scoreboard_markdown renders the live
  results - on camera; V8.3 probe runner targets a configurable base URL, network mocked in the unit
  layer; V8.4 public Space passes the probe set and the shareable URL is confirmed open - on camera.)
- prev = 7. This is the LAST numbered video: its after/app is the FINISHED Module 7 app (the
  deployable Space repo).

### Epilogue - public-space-backed-by-bedrock (the optional AWS variant)
- id: m7-epilogue
- title: A Public Space Backed by Bedrock
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [demo, main, launch, build_demo, SessionUploads, new_session, index_into_session,
  DEFAULT_CONCURRENCY_LIMIT, ensure_index_ready, run_probes_against, scoreboard_markdown,
  get_settings, require_secret, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, REQUIRED_SECRET_ENV_VARS,
  OPTIONAL_SECRET_ENV_VARS, chat, public_retrieve, retrieve, get_index, set_index, respond, PROBES]
  to  app_artifact_out: (same PLUS) [bedrock_retrieve, DEFAULT_KB_ID, MEDASSIST_BEDROCK_KB_ID,
  aws_region]
- DoD declared files: medassist/config.py, medassist/rag/bedrock_kb.py,
  tests/unit/test_bedrock_space.py
- DoD declared symbols: bedrock_retrieve, DEFAULT_KB_ID, MEDASSIST_BEDROCK_KB_ID, aws_region
  (VE.1 slide-only concept: a public Space is great for reach but not where regulated data lives -
  the pattern is a public front end calling Claude on Bedrock + a Knowledge Base in your account;
  VE.2 config routes the model through LiteLLM to bedrock/... and points retrieval at the Bedrock
  Knowledge Base, scoped AWS creds as Space Secrets; VE.3 boto3 + Bedrock mocked, no live AWS call in
  the unit layer; VE.4 tightly scoped least-privilege AWS keys, the data boundary documented.)
- prev = 8, audited with --last (after/app reconciles against the full reference app). Optional AWS
  tail; the model already sits behind LiteLLM, so this is a config change plus least-privilege
  credential handling on the public Space.

## The build loop (the heart)

For each video K, in the order above, do these steps. Never advance to K+1 until K both BUILDS and
AUDITS clean. A broken video corrupts every later carry, so a failure STOPS the loop at that video.

### Step 1: BUILD video K
Run `/build-video K` in BLANKET-GO mode (autonomous, no human 5-cell checkpoints, but validation and
the AI-tells scan still run at every batch boundary) inside `wf/module_7` on branch `wf/module_7`.
Building means:
- Slice `before/app[K]` and `after/app[K]` from the BUILT reference app `reference_app/module7/` per
  the card diff. Carry `before/app[K]` from `after/app[K-1]` byte-for-byte (CARVE, do not retype).
  For video 2 (genesis) there is no prior after/app in this module; before/app[2] is the finished
  Module 6.5 app and its content is pinned by the DoD video-2 delta-scope.
- Build the concept notebook when the card declares `notebooks`: the BEFORE notebook ships every
  teaching cell as a bare `# None` with a runnable setup; the AFTER notebook fills every `# None`
  with the real, runnable implementation, cell-for-cell identical to the BEFORE.
- When the card's sub_folders includes `slides`, `/build-video` MUST delegate to `/build-slides 7 K`:
  an OFFLINE Dometrain Reveal deck (vendored reveal + embedded diagram PNGs, NO CDN, NO live
  mermaid). Slides are `before/slides/` only - there is NEVER an `after/slides/`.
- Build ONLY the card's sub_folders. Invent no sub-folder a video does not declare.
- Clean runtime junk (no __pycache__, no .pytest_cache, no .ipynb_checkpoints tracked).

### Step 2: COMMIT video K
Commit on `wf/module_7` with message `build(m7 K): <slug>` (for the epilogue, `build(m7 epilogue):
public-space-backed-by-bedrock`). The commit is the durable checkpoint; git is the source of truth,
not any agent return value.

### Step 3: AUDIT video K AGAINST ITS CARD
Two checks, deterministic first:
- DRIFT GATE (deterministic): run `slice_gate.py` with the DoD declared files/symbols for video K:
  `PY GATE wf/module_7 7 K prevK --course-dir wf/module_7 --venv PY --declared-files "<files>"
  --declared-symbols "<symbols>"` (the epilogue adds `--last`). PASS = exit 0 AND the printed
  `problems` array is empty. Soft notes (the slides-only genesis-continuity note for video 2, the
  no-per-video-snapshot checkpoint note) are NOT failures.
- TEACHING-LAYER CHECK (vs the card + DoD V-rows): only the card's declared sub_folders built; the
  notebook (if any) is bare `# None` in before and filled in after with cell-for-cell parity; slides
  present and offline when declared; AI-tells clean (no em/en dash, no Unicode multiply, no bare ---
  in prose). Reported as drift_pass + codex_pass.

### Step 4: gate the advance
- If video K MATCHES its card (both checks pass) -> CONTINUE to video K+1.
- If NOT -> STOP at this video. Do not advance (a broken video poisons every later carry). The
  history up to the last good video is clean and committed; fix the video, then resume from git.

### Step 5: finish
Repeat through the LAST video (the epilogue, audited with --last). When every video passed, run one
module-level audit plus the DoD-increment reconcile (the finished after/app of video 8 equals the
finished Module 7 reference app; the epilogue reconciles --last), then FINISH.

## The continuity rule

- `before/app[K]` == `after/app[K-1]`, byte-for-byte (excluding runtime artifacts).
- Slides-only videos (video 1) have no app and break no chain; the app chain begins at video 2.
- The build is SEQUENTIAL within the module: each before/app is carried forward, never re-sliced or
  guessed. This is exactly why the module cannot be a per-video parallel swarm.
- Parallelism is only BETWEEN modules (each module in its own `wf/module_<N>` worktree, disjoint
  files). Inside Module 7 it is strictly one video at a time.

## Resume rule

The last `build(m7 K)` commit on `wf/module_7` is the resume point. Never rebuild a committed video;
pick up from the next video after the last good commit. Because git is the durable checkpoint, a
skipped agent return or a compaction mid-run does not lose work: re-read the commit log, find the
last `build(m7 K)`, and continue from K+1.
