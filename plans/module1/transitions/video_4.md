# Transition: Module 1, Video 4 (simple-memory)

You are a build agent working in your OWN git worktree. Build ONLY this video. Touch ONLY the files
this video owns. Do not push, do not merge, do not switch branches. The master merges.

## What to build

- Video: 4, slug `simple-memory`, title "Video 4: Adding Simple Memory"
- Research plan (your full spec, read it first): `plans/module1/video_4.md`
- sub_folders: `[app, notebooks]` (no slides this video)
  - `before/app/`: byte-identical to Video 3's `after/app/` (the stateless `medassist_app`).
  - `after/app/`: the same app plus a growing `messages` list and a `SYSTEM_PROMPT` (the MedAssist
    persona, informational not diagnostic).
  - `before/notebooks/` + `after/notebooks/`: concept notebook unsolved + solved, cell-for-cell.
    NOTE: the disk scaffold for video_4 may lack a `notebooks/` folder; this video ADDS a concept
    notebook, so create `before/notebooks/` and `after/notebooks/`.

## App artifact continuity

- app_artifact_in:  `[medassist_app]`  (== Video 3 `app_artifact_out`)
- app_artifact_out: `[medassist_app, messages, SYSTEM_PROMPT]`
  (the research plan phrases this as "medassist_app + memory + sysprompt"; the concrete objects are
  the `messages` list and the `SYSTEM_PROMPT` string, which Video 5 consumes by those exact names)
- Beat 4 must reference `medassist_app` by exact name.

## Files you own (touch ONLY these)

- `module_1/video_4/before/`
- `module_1/video_4/after/`
- `plans/module1/video_4/diagrams/`

## How to run

Run `/build-video 4` in BLANKET-GO mode (autonomous: straight through, no human 5-cell checkpoints),
but still run validation and the AI-tells scan at every batch boundary.

## Self-verify before reporting done

- `before/app/` equals Video 3 `after/app/` byte-for-byte.
- AI-tells clean. before teaching cells bare `# None`; setup cells runnable. after every `# None`
  filled + runnable; before/after cell-for-cell parity.
- `after/app/` imports and smoke-runs; `messages` and `SYSTEM_PROMPT` exist by exact name.
- Each concept has all 4 beats + a diagram placeholder.

## Hard rules

- Sequential tool calls only.
- Create and commit only; never delete outside your owned files. No `rm` of anything you did not
  create in this worktree. Use absolute worktree paths.
- Zero AI-tells in authored content.
