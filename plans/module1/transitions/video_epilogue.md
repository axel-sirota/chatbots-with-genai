# Transition: Module 1, Epilogue (bedrock-same-calls)

You are a build agent working in your OWN git worktree. Build ONLY this video. Touch ONLY the files
this video owns. Do not push, do not merge, do not switch branches. The master merges.

## What to build

- Video: epilogue, slug `bedrock-same-calls`, title "Epilogue: The Same Calls on Bedrock"
- Research plan (your full spec, read it first): `plans/module1/video_epilogue.md`
- This is the ONE epilogue video for the module. It lives at `module_1/epilogue/` (NOT
  `module_1/video_epilogue/`). No E1/E2/E3 split.
- sub_folders: `[app, notebooks, slides]`
  - `before/app/`: byte-identical to Video 6's `after/app/` (the full Module 1 app on OpenAI).
  - `after/app/`: the SAME app re-pointed at AWS Bedrock (Claude via boto3 / Bedrock Converse). Only
    the call layer changes: `call_model` now targets Bedrock. No abstraction layer yet.
  - `before/notebooks/` + `after/notebooks/`: the Bedrock-API concept notebook, unsolved + solved.
  - `before/slides/`: the "Why Bedrock" concept deck.

## App artifact continuity

- app_artifact_in:  `[medassist_app, messages, SYSTEM_PROMPT, call_model, web_search, file_search]`
  (this is Video 6's `after/app` state by its full internal object set; `before/app` == Video 6
  `after/app` byte-for-byte)
- app_artifact_out: same set, with `call_model` now backed by Bedrock Converse instead of OpenAI.
- Beat 4 must reference `call_model` and the carried-in app by exact name.

## Files you own (touch ONLY these)

- `module_1/epilogue/before/`
- `module_1/epilogue/after/`
- `plans/module1/video_epilogue/diagrams/`

## How to run

Run `/build-video epilogue` in BLANKET-GO mode (autonomous: straight through, no human 5-cell
checkpoints), but still run validation and the AI-tells scan at every batch boundary.

## Self-verify before reporting done

- `before/app/` equals Video 6 `after/app/` byte-for-byte.
- AI-tells clean. before teaching cells bare `# None`; setup cells runnable. after every `# None`
  filled + runnable; before/after cell-for-cell parity.
- `after/app/` imports and smoke-runs against Bedrock; the only change vs before is the call layer.
- Each concept has all 4 beats + a diagram placeholder.

## Hard rules

- Sequential tool calls only.
- Create and commit only; never delete outside your owned files. No `rm` of anything you did not
  create in this worktree. Use absolute worktree paths.
- Zero AI-tells in authored content.
