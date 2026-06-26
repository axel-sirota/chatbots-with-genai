# Transition - Module 8 Video 11: The Production MedAssist, Scored and Observed

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-v11
- slug: production-scored-observed
- title: The Production MedAssist, Scored and Observed
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_11.md

## Continuity (app artifacts)
- app_artifact_in:  [run_probes_against, scoreboard_markdown, PROBES, alb_dns_name]
  (the deployed, monitored production app from v10: the Module 7 live runner
  `medassist.deploy.probe_runner.run_probes_against` + `scoreboard_markdown`, the inherited probe set
  `medassist.eval.probes.PROBES`, and the `terraform/outputs.tf` `alb_dns_name` output that surfaces
  the production URL. The bot brain was never changed in Module 8.)
- app_artifact_out: [run_production_probes, production_scoreboard_markdown, resolve_prod_url, PROD_URL_ENV]
  (the NEW thin production wrapper `medassist/deploy/prod_probe.py`: `resolve_prod_url`,
  `run_production_probes` reusing `run_probes_against`, `production_scoreboard_markdown` reusing
  `scoreboard_markdown`, and the `PROD_URL_ENV` = "MEDASSIST_PROD_URL" constant.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_8/video_11/before/
- module_8/video_11/after/
- plans/module8/video_11/diagrams/

## What to do
1. Read plans/module8/video_11.md fully.
2. Run /build-video 11 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the v10 after/app (the live, monitored, operable deployment). after/app
   adds the NEW `medassist/deploy/prod_probe.py` (resolve_prod_url, run_production_probes,
   production_scoreboard_markdown, PROD_URL_ENV) and `tests/smoke/test_prod_probe.py`. The wrapper
   REUSES the inherited `probe_runner.run_probes_against` / `scoreboard_markdown` by exact name and only
   changes where the URL comes from (the ALB URL via MEDASSIST_PROD_URL); it does NOT reimplement the
   runner, the probe set, or the agent. Build the concept notebook (before = bare # None teaching cells,
   after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == prior after/app byte-for-byte: before/app of v11 equals v10 after/app exactly; the
  inherited brain plus the Module 8 deploy artifacts are UNCHANGED.
- after/app runs: `import medassist` succeeds with no side effects; the smoke layer
  (tests/smoke/test_prod_probe.py) passes with the network mocked, no live HTTP/cloud call.
- Beat 4 references app_artifact_in by exact name: `run_probes_against` and `scoreboard_markdown`
  (the Module 7 runner), the inherited `PROBES`, and the ALB URL from the `alb_dns_name` terraform
  output via MEDASSIST_PROD_URL (Cells 13 to 16).
- after/app produces app_artifact_out by exact name: run_production_probes,
  production_scoreboard_markdown, resolve_prod_url, PROD_URL_ENV.
- before notebook teaching cells are bare # None (Cells 8, 12, 14, 16, 18); setup/naive/stub cells that
  are meant to run are fully runnable (Cells 2, 3, 5, the FakeRemoteClient + demo_probes, the
  probe_runner stub).
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- Datasets referenced from assets/, never copied into the app (no new dataset or library this video).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_8/video_11 plans/module8/video_11 && git commit.
