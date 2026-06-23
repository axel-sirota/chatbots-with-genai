# Transition: Module 1, Video 5 (web-search-serper)

You are a build agent working in your OWN git worktree. Build ONLY this video. Touch ONLY the files
this video owns. Do not push, do not merge, do not switch branches. The master merges.

## What to build

- Video: 5, slug `web-search-serper`, title "Video 5: Build a Web Search Function with serper.dev"
- Research plan (your full spec, read it first): `plans/module1/video_5.md`
- sub_folders: `[app, notebooks, slides]`
  - `before/app/`: byte-identical to Video 4's `after/app/` (`medassist_app` with `messages` +
    `SYSTEM_PROMPT`).
  - `after/app/`: the same app plus a new plain Python `web_search` function calling serper.dev. The
    chat loop is not changed this video; `web_search` is a standalone function for now.
  - `before/notebooks/` + `after/notebooks/`: concept notebook unsolved + solved, cell-for-cell.
  - `before/slides/`: the concept deck.

## App artifact continuity

- app_artifact_in:  `[medassist_app, messages, SYSTEM_PROMPT]`  (== Video 4 `app_artifact_out`)
- app_artifact_out: `[medassist_app, web_search]`
- Beat 4 must reference the carried-in artifacts by exact name.

## Files you own (touch ONLY these)

- `module_1/video_5/before/`
- `module_1/video_5/after/`
- `plans/module1/video_5/diagrams/`

## How to run

Run `/build-video 5` in BLANKET-GO mode (autonomous: straight through, no human 5-cell checkpoints),
but still run validation and the AI-tells scan at every batch boundary.

## Self-verify before reporting done

- `before/app/` equals Video 4 `after/app/` byte-for-byte.
- AI-tells clean. before teaching cells bare `# None`; setup cells runnable. after every `# None`
  filled + runnable; before/after cell-for-cell parity.
- `after/app/` imports and smoke-runs; `web_search` exists by exact name.
- Each concept has all 4 beats + a diagram placeholder.

## Hard rules

- Sequential tool calls only.
- Create and commit only; never delete outside your owned files. No `rm` of anything you did not
  create in this worktree. Use absolute worktree paths.
- Zero AI-tells in authored content.
