# Transition - Module 8 Video 3: Push the Image to Amazon ECR

You are a build agent building ONE video. Touch ONLY the files you own. Build straight through.

## Identity
- id: m8-v3
- slug: push-to-ecr
- title: Push the Image to Amazon ECR
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_3.md

## Continuity (app artifacts)
- app_artifact_in:  [Dockerfile, .dockerignore, health_status, mount_health, HEALTH_PATH, requirements.txt, build_medassist, build_researcher, research, build_agent, trace, respond, config]
  (the full Video 2 after/app: the container packaging the v2 video produced - the app-root `Dockerfile`,
  the `.dockerignore`, and `medassist/health.py` (`health_status`, `mount_health`, `HEALTH_PATH`) - plus
  the pinned `requirements.txt` and the frozen `medassist` brain it wraps (`build_medassist`,
  `build_researcher`, `research`, `build_agent`, `trace`, `app.py` `respond` + the Gradio launch, `config`).)
- app_artifact_out: [Dockerfile, .dockerignore, health_status, mount_health, HEALTH_PATH, requirements.txt, build_medassist, build_researcher, research, build_agent, trace, respond, config, build_and_push.sh]
  (everything carried in, UNCHANGED, PLUS the one new file this video adds: `deploy/build_and_push.sh` -
  idempotent `aws ecr create-repository`, ECR login via `get-login-password | docker login`, `docker build`
  from the inherited app-root Dockerfile, `docker tag` to the versioned URI plus `latest`, and `docker push`
  of both. The runtime product is a versioned image URI in ECR
  (`<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>`) that ECS can pull and Video 4 consumes.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_8/video_3/before/
- module_8/video_3/after/
- plans/module8/video_3/diagrams/

## What to do
1. Read plans/module8/video_3.md fully.
2. Run /build-video 3 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 2 after/app byte-for-byte (the inherited container packaging plus the frozen
   medassist brain). after/app adds ONLY `deploy/build_and_push.sh` next to the package (NOT inside it);
   the `Dockerfile`, `.dockerignore`, `medassist/`, `app.py`, and `requirements.txt` are unchanged.
   Build the concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan (3 diagrams: local-image-cannot-deploy, ecr-push-flow,
   versioned-vs-latest; the 5-slide concept deck, before side only).

## Self-verify before reporting done
- before/app == Video 2 after/app BYTE-FOR-BYTE (the inherited container packaging is carried forward,
  not re-sliced or guessed); the only after/app delta is the new `deploy/build_and_push.sh`.
- after/app runs: `python -c "import medassist"` succeeds with no side effects; `deploy/build_and_push.sh`
  parses with `bash -n` and runs the five steps in order (create-repo, login, build, tag, push) against
  mocked aws + docker CLIs; the pinned image URI is a version (git sha), never only `latest`.
- Beat 4 references the app_artifact_in by exact name: `docker build` builds from the inherited app-root
  `Dockerfile` (APP_DIR resolved from the script location); the tag namespace is `medassist` (the same app);
  the pushed image is exactly the Video 2 container. No change to the Dockerfile, medassist/, app.py, or
  requirements.txt.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (pip install boto3, imports, AWS creds via
  getpass, account/registry resolve) runnable in BOTH before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets/corpora referenced from assets/, never copied into the app or the image (.dockerignore excludes
  assets/, carried in from Video 2 unchanged).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches, do NOT git commit - the orchestrator commits.
- Sequential tool calls only. Never delete or edit outside your three owned paths; create only.
