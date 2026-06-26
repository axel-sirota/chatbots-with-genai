# Transition - Module 8 Video 4: Terraform Basics for This Stack

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-v4
- slug: terraform-basics
- title: Terraform Basics for This Stack
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_4.md

## Continuity (app artifacts)
- app_artifact_in:  [Dockerfile, .dockerignore, health_status, mount_health, HEALTH_PATH, requirements.txt, build_medassist, build_researcher, research, build_agent, trace, respond, config, build_and_push.sh]
  (equals Video 3 app_artifact_out byte-for-byte: the inherited brain plus the v2 Docker artifacts and v3 build_and_push.sh. before/app of this video == Video 3 after/app.)
- app_artifact_out: [Dockerfile, .dockerignore, health_status, mount_health, HEALTH_PATH, requirements.txt, build_medassist, build_researcher, research, build_agent, trace, respond, config, build_and_push.sh, provider.tf, backend.tf, variables.tf]
  (the same set carried forward plus this video's delta: the new terraform/ project skeleton - provider.tf, backend.tf, variables.tf, and the gitignored terraform/terraform_plans/ directory. NO medassist/ code changes; the inherited brain and Gradio UI are untouched. No cloud resource is created until v5.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_8/video_4/before/
- module_8/video_4/after/
- plans/module8/video_4/diagrams/

## What to do
1. Read plans/module8/video_4.md fully.
2. Run /build-video 4 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 3 after/app byte-for-byte (the inherited medassist/ brain plus the v2 Dockerfile,
   .dockerignore, health.py and the v3 deploy/build_and_push.sh; NO terraform/ yet). after/app adds the
   new terraform/ directory: provider.tf (pinned aws provider ~> 6.0, region = var.aws_region, default
   tags), backend.tf (S3 remote state, encrypt = true, use_lockfile = true native locking), variables.tf
   (region, image_uri with no default, container_port 7860, cpu/memory, desired_count, vpc_cidr, az_count,
   log_retention_days, and the sensitive openai_api_key / serper_api_key), and the gitignored
   terraform/terraform_plans/ directory. Build the concept notebook (before = bare # None teaching cells,
   after = filled + runnable) and the before/slides deck exactly per the plan. This is an INFRA notebook:
   it runs the terraform CLI on the laptop with NO cloud calls (init -backend=false, plan on a null
   config). No OpenAI key, no LiteLLM, not Colab.

## Self-verify before reporting done
- before/app == Video 3 after/app byte-for-byte (the inherited brain plus the v2 Docker artifacts and the
  v3 build_and_push.sh; no terraform/ directory present in before/app).
- after/app runs: import medassist still succeeds; the Gradio app still builds; the three terraform files
  pass terraform fmt -check and terraform validate after terraform init (no apply, no cloud).
- Beat 4 references app_artifact_in by exact name: var.image_uri carries the versioned ECR URI that
  deploy/build_and_push.sh produces, and var.container_port defaults to 7860 to match the Dockerfile
  EXPOSE. No medassist/ code is changed.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (terraform version check, the tf() helper,
  the scratch dir) runnable. after notebook: every # None filled and runnable; before/after cell-for-cell parity.
- Two diagram placeholders filled: iac-vs-clickops and terraform-state-loop, under plans/module8/video_4/diagrams/.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_8/video_4 plans/module8/video_4 && git commit.
