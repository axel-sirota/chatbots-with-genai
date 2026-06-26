# Module 6.5 Build Brief (TRANSITION) 🎬

This is the per-module build brief for MedAssist Module 6.5. It describes HOW the module gets built,
video by video, in continuity order. It does not build anything. The runnable encoding of this brief
is `.claude/workflows/build-module6_5.workflow.js`; this file is the human-readable spine for it.

## Module identity

- Module number: 6.5
- Module title: Compliance-Grade Audit Trails with Langfuse (MedAssist Module 6.5: the SHORT, OPTIONAL
  module that upgrades the lightweight tracing from earlier into a durable, searchable Langfuse audit
  trail across both agents - prompts, tool calls, retrievals, specialist calls, and decisions, with
  session/user/sources/cost metadata. The bot gains no new capability; it gains AUDITABILITY.).
- Worktree: `wf/module_6_5` (work ONLY inside this worktree; never touch the main checkout).
- Branch: `wf/module_6_5` (the per-module build branch; never push, never merge from here).
- Video count: 2 numbered videos, NO epilogue = 2 build units. Module 6.5 is OPTIONAL and has no
  Bedrock epilogue in the source outline (DoD section 6: Langfuse cloud vs self-hosted is a deployment
  choice, not a separate AWS video). The module can be skipped without breaking Modules 7 and 8.
- Source of truth for app code: the BUILT reference app at `reference_app/module6_5/`. Videos are
  SLICED from it; app code is never re-invented.
- Spine documents: `reference_app/module6_5/plans/DEFINITION_OF_DONE_module6_5.md` (the by-video DoD,
  authoritative for the video list and each video's declared file/symbol delta) and the per-video
  cards under `plans/module6_5/tasks/video_*.card.yaml` (the per-video contract: slug, sub_folders,
  app_artifact_in/out).

## The ordered video list

Each entry lists, in continuity order: K, id, slug, title, sub_folders, app_artifact_in to out, and
the DoD declared files/symbols that define this video's delta (what the audit checks against).

### Video 1 - why-auditability (NO APP DELTA, slides-only)
- id: m6_5-v1
- title: Why Auditability, Not Just Debugging
- sub_folders: [slides]
- app_artifact_in: [build_chatbot, answer, delegate_to_researcher, delegate_to_researcher_tool,
  delegate_to_researcher_spec, build_researcher, research, build_medassist, respond, trace,
  request_trace, delegate_span, researcher_span, get_trace_tree, get_traces, reset_traces, Span]  to
  app_artifact_out: (identical - no delta; before/app == after/app == the finished Module 6 app)
- DoD declared files: (none, no app code)
- DoD declared symbols: (none)
- Note: this is the concept slide. It contrasts a debugging trace (why a run was slow or wrong) with
  an AUDIT trail (who asked what, what the agent did, which sources it used, why it answered as it
  did - a durable record for a regulated medical deployment). Build ONLY `before/slides/`. There is
  no app, no notebook, no `after/` side. prev = 0 (genesis for the module's build loop; the app is
  inherited whole from Module 6 and does not change here). (DoD V1.0: before/app == after/app == the
  finished Module 6 app; no code, no test.)

### Video 2 - wire-langfuse (adds: the Langfuse audit trail)
- id: m6_5-v2
- title: Wire Langfuse for Full Reasoning Traces
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [answer, should_delegate, delegate_to_researcher, build_chatbot, build_researcher,
  research, ResearchBrief, BudgetReport.cost_usd, trace, request_trace, delegate_span,
  researcher_span, get_trace_tree, chat, respond]  to
  app_artifact_out: [...all of the above..., audit_handler, audit_client, audit_metadata,
  audit_context, observe, audit]
- DoD declared files: medassist/observability/langfuse_audit.py (new),
  medassist/agents/medassist.py (changed to attach the handler),
  tests/unit/test_langfuse_audit.py (new)
- DoD declared symbols: audit_handler, audit_client, audit_metadata, audit_context, observe, audit
  (V2.1 langfuse_audit.py exposes audit_handler() -> CallbackHandler, configures the client via
  get_client, re-exports @observe as audit, audit_context is the propagate_attributes helper;
  V2.2 agents/medassist.py and the researcher path pass the handler into the LangGraph invocation
  config={"callbacks": [audit_handler()]} so prompts, tools, retrievals, specialist calls, and
  decisions are traced across BOTH agents; V2.3 each trace carries session, user reference, sources,
  and cost - the Module 4 research budget max_cost_usd is threaded in; V2.4 test with Langfuse mocked
  asserts a turn emits a trace with the expected nested observations and the session/user/sources/cost
  metadata, no live call; V2.5 is the live-dashboard manual check, left for on-camera, not built here)
- prev = 1 (the slides-only predecessor; this is the GENESIS app video of the module's build loop -
  before/app is the inherited finished Module 6 app, content pinned by the Module 6.5 video-2
  delta-scope, not by a prior after/app inside this module). This is the LAST video: its after/app is
  the finished Module 6.5 app. Audited with --last (after/app reconciles against the full reference app).

## The build loop (the heart)

For each video K, in the order above, do these steps. Never advance to K+1 until K both BUILDS and
AUDITS clean. A broken video corrupts every later carry, so a failure STOPS the loop at that video.

### Step 1: BUILD video K
Run `/build-video K` in BLANKET-GO mode (autonomous, no human 5-cell checkpoints, but validation and
the AI-tells scan still run at every batch boundary) inside `wf/module_6_5` on branch `wf/module_6_5`.
Building means:
- Slice `before/app[K]` and `after/app[K]` from the BUILT reference app `reference_app/module6_5/` per
  the card diff. Carry `before/app[K]` from `after/app[K-1]` byte-for-byte (CARVE, do not retype).
  Video 1 is slides-only and has no app. Video 2 is the genesis app video: there is no prior after/app
  inside the module, so before/app[2] is the inherited finished Module 6 app and its content is pinned
  by the DoD video-2 delta-scope; slice every app file from the BUILT reference app at its video-2
  state (do not hand-write app code).
- Build the concept notebook when the card declares `notebooks` (video 2): the BEFORE notebook ships
  every teaching cell as a bare `# None` with a runnable setup; the AFTER notebook fills every `# None`
  with the real, runnable implementation, cell-for-cell identical to the BEFORE.
- When the card's sub_folders includes `slides` (videos 1 and 2), `/build-video` MUST delegate to
  `/build-slides 6.5 K`: an OFFLINE Dometrain Reveal deck (vendored reveal + embedded diagram PNGs,
  NO CDN, NO live mermaid). Slides are `before/slides/` only - there is NEVER an `after/slides/`.
- Build ONLY the card's sub_folders. Invent no sub-folder a video does not declare.
- Clean runtime junk (no __pycache__, no .pytest_cache, no .ipynb_checkpoints tracked).

### Step 2: COMMIT video K
Commit on `wf/module_6_5` with message `build(m6.5 K): <slug>` (for example
`build(m6.5 1): why-auditability` and `build(m6.5 2): wire-langfuse`). The commit is the durable
checkpoint; git is the source of truth, not any agent return value.

### Step 3: AUDIT video K AGAINST ITS CARD
Two checks, deterministic first:
- DRIFT GATE (deterministic): run `slice_gate.py` with the DoD declared files/symbols for video K:
  `PY GATE wf/module_6_5 6_5 K prevK --course-dir wf/module_6_5 --venv PY --declared-files "<files>"
  --declared-symbols "<symbols>"` (video 2 adds `--last`). PASS = exit 0 AND the printed `problems`
  array is empty. Soft notes (the slides-only genesis-continuity note, the no-per-video-snapshot
  checkpoint note, the declared-set note for the slides-only video 1) are NOT failures. Note the module
  token is `6_5` (the gate builds the path `module_6_5/video_K/...`).
- TEACHING-LAYER CHECK (vs the card + DoD V-rows): only the card's declared sub_folders built; the
  notebook (video 2) is bare `# None` in before and filled in after with cell-for-cell parity; slides
  present and offline when declared; AI-tells clean (no em or en dash, no Unicode multiply, no bare
  --- in prose). Reported as drift_pass + codex_pass.

### Step 4: gate the advance
- If video K MATCHES its card (both checks pass) -> CONTINUE to video K+1.
- If NOT -> STOP at this video. Do not advance (a broken video poisons every later carry). The
  history up to the last good video is clean and committed; fix the video, then resume from git.

### Step 5: finish
Repeat through the LAST video (video 2, audited with --last). When every video passed, run one
module-level audit plus the DoD-increment reconcile (the finished after/app of video 2 equals the
finished Module 6.5 reference app), then FINISH.

## The continuity rule

- `before/app[K]` == `after/app[K-1]`, byte-for-byte (excluding runtime artifacts).
- Slides-only videos (video 1) have no app and break no chain; the app chain begins at video 2, whose
  before/app is the inherited finished Module 6 app (genesis for this module's loop), and ends at the
  same video 2 (the only app video of this two-video module).
- The build is SEQUENTIAL within the module: each before/app is carried forward, never re-sliced or
  guessed. This is exactly why the module cannot be a per-video parallel swarm.
- Parallelism is only BETWEEN modules (each module in its own `wf/module_<N>` worktree, disjoint
  files). Inside Module 6.5 it is strictly one video at a time.

## Resume rule

The last `build(m6.5 K)` commit on `wf/module_6_5` is the resume point. Never rebuild a committed
video; pick up from the next video after the last good commit. Because git is the durable checkpoint,
a skipped agent return or a compaction mid-run does not lose work: re-read the commit log, find the
last `build(m6.5 K)`, and continue from K+1.
