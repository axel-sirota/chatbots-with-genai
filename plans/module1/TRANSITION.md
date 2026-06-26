# Module 1 Build Brief (TRANSITION) 🎬

This is the per-module build brief for MedAssist Module 1. It describes HOW the module gets built,
video by video, in continuity order. It does not build anything. The runnable encoding of this brief
is `.claude/workflows/build-module1.workflow.js`; this file is the human-readable spine for it.

## Module identity

- Module number: 1
- Module title: Your First Chatbot (MedAssist Module 1: a plain OpenAI script grows into a Gradio
  chat with memory, a persona, and two standalone helper functions).
- Worktree: `wf/module_1` (work ONLY inside this worktree; never touch the main checkout).
- Branch: `wf/module_1` (the per-module build branch; never push, never merge from here).
- Video count: 6 numbered videos plus 1 epilogue = 7 build units.
- Source of truth for app code: the BUILT reference app at `reference_app/module1/`. Videos are
  SLICED from it; app code is never re-invented.
- Spine documents: `reference_app/module1/plans/DEFINITION_OF_DONE_module1.md` (the by-video DoD,
  authoritative for the video list and each video's declared file/symbol delta) and the per-video
  cards under `plans/module1/tasks/video_*.card.yaml` (the per-video contract: slug, sub_folders,
  app_artifact_in/out).

## The ordered video list

Each entry lists, in continuity order: K, id, slug, title, sub_folders, app_artifact_in to out, and
the DoD declared files/symbols that define this video's delta (what the audit checks against).

### Video 1 - finished-demo (NO APP DELTA, slides-only)
- id: m1-v1
- title: See the Finished MedAssist
- sub_folders: [slides]
- app_artifact_in: []  to  app_artifact_out: []
- DoD declared files: (none, no app code)
- DoD declared symbols: (none)
- Note: this is the opening tour. Build ONLY `before/slides/`. There is no app, no notebook, no
  `after/` side. prev = 0 (genesis); the first app appears in video 2.

### Video 2 - first-call-automation (adds the OpenAI call layer + package skeleton)
- id: m1-v2
- title: Your First Call to OpenAI, Automated
- sub_folders: [app, notebooks, slides]
- app_artifact_in: []  to  app_artifact_out: [medassist_script]
- DoD declared files: pyproject.toml, medassist/__init__.py, medassist/config.py,
  medassist/llm/__init__.py, medassist/llm/client.py, tests/unit/test_llm_client.py
- DoD declared symbols: __version__, get_settings, chat
  (V2.1 package + pinned deps, V2.2 __version__, V2.3 get_settings() returns gpt-4o-mini + reads
  OPENAI_API_KEY, V2.4 chat(messages) -> str, V2.5 model id from config not a literal, V2.6
  test_llm_client.py passes with OpenAI mocked)
- prev = 1 (slides-only predecessor; this is the GENESIS app of the module - continuity holds
  vacuously, before/app content is pinned by delta-scope, not by a prior after/app).

### Video 3 - gradio-chat (adds the Gradio chat app over the call layer)
- id: m1-v3
- title: A Conversation in Gradio
- sub_folders: [app, notebooks]
- app_artifact_in: [medassist_script]  to  app_artifact_out: [medassist_app]
- DoD declared files: medassist/app.py, tests/unit/test_app.py
- DoD declared symbols: respond, main, demo
- prev = 2.

### Video 4 - simple-memory (adds messages-list memory + the persona system prompt)
- id: m1-v4
- title: Adding Simple Memory
- sub_folders: [app, notebooks]
- app_artifact_in: [medassist_app]  to  app_artifact_out: [medassist_app, messages, SYSTEM_PROMPT]
- DoD declared files: medassist/memory/__init__.py, medassist/memory/conversation.py,
  medassist/app.py (changed), tests/unit/test_memory_conversation.py
- DoD declared symbols: SYSTEM_PROMPT, new_conversation, add_user, add_assistant
- prev = 3.

### Video 5 - web-search-serper (adds the web_search function)
- id: m1-v5
- title: Build a Web Search Function with serper.dev
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [medassist_app, messages, SYSTEM_PROMPT]  to
  app_artifact_out: [medassist_app, web_search]
- DoD declared files: medassist/tools/__init__.py, medassist/tools/web_search.py,
  medassist/config.py (changed for SERPER_API_KEY), tests/unit/test_web_search.py
- DoD declared symbols: web_search
- prev = 4.

### Video 6 - file-search (adds the FAISS file_search function over the corpus)
- id: m1-v6
- title: Build a File Search Function over the Medical Files
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [medassist_app, web_search]  to
  app_artifact_out: [medassist_app, web_search, file_search]
- DoD declared files: medassist/tools/file_search.py, tests/unit/test_file_search.py
- DoD declared symbols: build_index, file_search
- prev = 5. This is the LAST numbered video: its after/app is the FINISHED Module 1 app.

### Epilogue - bedrock-same-calls (the optional AWS variant)
- id: m1-epilogue
- title: The Same Calls on Bedrock
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [medassist_app, messages, SYSTEM_PROMPT, call_model, web_search, file_search]  to
  app_artifact_out: [medassist_app, messages, SYSTEM_PROMPT, call_model, web_search, file_search]
- DoD declared files: medassist/llm/bedrock_client.py, medassist/config.py (changed),
  tests/unit/test_bedrock_client.py
- DoD declared symbols: chat (the Bedrock-backed chat(messages) -> str contract)
- prev = 6, audited with --last (after/app reconciles against the full reference app). Optional AWS
  tail; same chat contract, different model backend.

## The build loop (the heart)

For each video K, in the order above, do these steps. Never advance to K+1 until K both BUILDS and
AUDITS clean. A broken video corrupts every later carry, so a failure STOPS the loop at that video.

### Step 1: BUILD video K
Run `/build-video K` in BLANKET-GO mode (autonomous, no human 5-cell checkpoints, but validation and
the AI-tells scan still run at every batch boundary) inside `wf/module_1` on branch `wf/module_1`.
Building means:
- Slice `before/app[K]` and `after/app[K]` from the BUILT reference app `reference_app/module1/` per
  the card diff. Carry `before/app[K]` from `after/app[K-1]` byte-for-byte (CARVE, do not retype).
  For video 2 (genesis) there is no prior after/app; before/app is the first app and its content is
  pinned by the DoD delta-scope.
- Build the concept notebook when the card declares `notebooks`: the BEFORE notebook ships every
  teaching cell as a bare `# None` with a runnable setup; the AFTER notebook fills every `# None`
  with the real, runnable implementation, cell-for-cell identical to the BEFORE.
- When the card's sub_folders includes `slides`, `/build-video` MUST delegate to `/build-slides 1 K`:
  an OFFLINE Dometrain Reveal deck (vendored reveal + embedded diagram PNGs, NO CDN, NO live
  mermaid). Slides are `before/slides/` only - there is NEVER an `after/slides/`.
- Build ONLY the card's sub_folders. Invent no sub-folder a video does not declare.
- Clean runtime junk (no __pycache__, no .pytest_cache, no .ipynb_checkpoints tracked).

### Step 2: COMMIT video K
Commit on `wf/module_1` with message `build(m1 K): <slug>` (for the epilogue, `build(m1 epilogue):
bedrock-same-calls`). The commit is the durable checkpoint; git is the source of truth, not any
agent return value.

### Step 3: AUDIT video K AGAINST ITS CARD
Two checks, deterministic first:
- DRIFT GATE (deterministic): run `slice_gate.py` with the DoD declared files/symbols for video K:
  `PY GATE wf/module_1 1 K prevK --course-dir wf/module_1 --venv PY --declared-files "<files>"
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
module-level audit plus the DoD-increment reconcile (the finished after/app of video 6 equals the
finished Module 1 reference app; the epilogue reconciles --last), then FINISH.

## The continuity rule

- `before/app[K]` == `after/app[K-1]`, byte-for-byte (excluding runtime artifacts).
- Slides-only videos (video 1) have no app and break no chain; the app chain begins at video 2.
- The build is SEQUENTIAL within the module: each before/app is carried forward, never re-sliced or
  guessed. This is exactly why the module cannot be a per-video parallel swarm.
- Parallelism is only BETWEEN modules (each module in its own `wf/module_<N>` worktree, disjoint
  files). Inside Module 1 it is strictly one video at a time.

## Resume rule

The last `build(m1 K)` commit on `wf/module_1` is the resume point. Never rebuild a committed video;
pick up from the next video after the last good commit. Because git is the durable checkpoint, a
skipped agent return or a compaction mid-run does not lose work: re-read the commit log, find the
last `build(m1 K)`, and continue from K+1.
