# Transition - Module 7 Video 8: Go Live and Share, Scored

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m7-v8
- slug: go_live_and_share_scored
- title: Go Live and Share, Scored
- research plan (read it first, it is the cell-by-cell skeleton): plans/module7/video_8.md

## Continuity (app artifacts)
- app_artifact_in:  [app_py_space_entry, build_demo, respond, get_settings, require_secret, ensure_index_ready, new_session, SessionUploads, README_space_frontmatter, Dockerfile, PROBES]
  (the deployable Space repo as left by Video 7, byte-for-byte, brain frozen since Module 6.5: the
  repo-root app.py Space entry point, deploy.space_app.build_demo, the inherited medassist.app.respond
  chat exposed under the Gradio /chat endpoint, config.get_settings and config.require_secret env-only
  key reads, deploy.startup.ensure_index_ready, deploy.session.new_session and SessionUploads,
  README.md Space frontmatter, the Dockerfile, and the inherited medassist.eval.probes.PROBES set.)
- app_artifact_out: [run_probes_against, resolve_base_url, scoreboard_markdown, ProbeResult, CHAT_API_NAME, DEFAULT_SPACE_URL_ENV]
  (the NEW medassist/deploy/probe_runner.py: run_probes_against() points the inherited PROBES at the
  live Space over the network, resolve_base_url() reads the URL from an argument or MEDASSIST_SPACE_URL,
  scoreboard_markdown() renders the live results, the ProbeResult dataclass, and the CHAT_API_NAME /
  DEFAULT_SPACE_URL_ENV constants.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_7/video_8/before/
- module_7/video_8/after/
- plans/module7/video_8/diagrams/

## What to do
1. Read plans/module7/video_8.md fully.
2. Run /build-video 8 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 7's after/app byte-for-byte (the deployable Space repo with the Docker variant,
   brain frozen). after/app adds exactly medassist/deploy/probe_runner.py (run_probes_against,
   resolve_base_url, scoreboard_markdown, ProbeResult, CHAT_API_NAME, DEFAULT_SPACE_URL_ENV) plus
   tests/unit/test_deploy_probe_runner.py. Build the concept notebook (before = bare # None teaching
   cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == prior after/app: before/app of Video 8 is byte-for-byte equal to after/app of Video 7
  (the deployable Space repo, unchanged brain). Do NOT re-slice or guess; carry it forward.
- after/app runs: after/app imports and smoke-runs; the new medassist/deploy/probe_runner.py exposes
  run_probes_against, resolve_base_url, scoreboard_markdown, ProbeResult, CHAT_API_NAME, and
  DEFAULT_SPACE_URL_ENV by exact name; tests/unit/test_deploy_probe_runner.py passes with the network
  mocked (gradio_client never imported in tests; the fake client is injected via client_factory).
- Beat 4 references app_artifact_in by exact name: run_probes_against defaults its probes to the
  inherited medassist.eval.probes.PROBES and reaches the deployed medassist.app.respond chat registered
  under CHAT_API_NAME = "/chat"; it scores them, it does not redefine the probe set or the bot.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, placeholder URL) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_7/video_8 plans/module7/video_8 && git commit.
