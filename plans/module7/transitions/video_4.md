# Transition - Module 7 Video 4: Manage Secrets and API Keys

You are a build agent for this ONE video. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m7-v4
- slug: manage-secrets
- title: Manage Secrets and API Keys
- research plan (read it first, it is the cell-by-cell skeleton): plans/module7/video_4.md

## Continuity (app artifacts)
- app_artifact_in:  [app.py, demo, requirements.txt, README.md]
  (carried IN == Video 3 after/app: the Space entry point app.py serving demo = build_demo(), the
  pinned requirements.txt, and the README.md Space frontmatter; plus the inherited medassist package
  whose config.get_settings() / config.Settings already read OPENAI_API_KEY / SERPER_API_KEY /
  PINECONE_API_KEY from os.environ, and app.respond() unchanged.)
- app_artifact_out: [app.py, demo, requirements.txt, README.md, require_secret, REQUIRED_SECRET_ENV_VARS, OPTIONAL_SECRET_ENV_VARS, .env.example]
  (the carried-in deploy artifacts are unchanged; this video ADDS, in medassist/config.py next to
  get_settings(): require_secret(name) -> str, the REQUIRED_SECRET_ENV_VARS and
  OPTIONAL_SECRET_ENV_VARS constants, and a NEW repo-root .env.example documenting every secret name
  with empty placeholder values. The bot's brain, app.py, requirements.txt, README.md, and respond()
  are NOT changed.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_7/video_4/before/
- module_7/video_4/after/
- plans/module7/video_4/diagrams/

## What to do
1. Read plans/module7/video_4.md fully.
2. Run /build-video 4 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 3 after/app byte-for-byte. after/app adds require_secret +
   REQUIRED_SECRET_ENV_VARS + OPTIONAL_SECRET_ENV_VARS to medassist/config.py and a repo-root
   .env.example documenting every secret name. Build the concept notebook (before = bare # None
   teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.
4. Fill each <!-- DIAGRAM --> placeholder (key-in-repo-leaks, secrets-as-env-on-space) as a Mermaid
   .mmd under plans/module7/video_4/diagrams/.

## Self-verify before reporting done
- before/app == Video 3 after/app byte-for-byte (no drift in the carried-in deploy artifacts).
- after/app imports and smoke-runs: importing medassist.config exposes require_secret,
  REQUIRED_SECRET_ENV_VARS, OPTIONAL_SECRET_ENV_VARS by exact name; the repo-root .env.example exists
  and documents every secret name with empty values; no API key literal anywhere in the source.
- Beat 4 references the app_artifact_in by exact name (config.get_settings, the Settings dataclass,
  os.environ reads, app.py / demo / respond unchanged) and grows the SAME medassist/config.py.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (install python-dotenv, imports, getpass
  throwaway key) runnable. after notebook: every # None filled and runnable; before/after notebooks
  cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the work for the orchestrator to commit.
- Sequential tool calls only. Never delete outside your owned files; create only.
