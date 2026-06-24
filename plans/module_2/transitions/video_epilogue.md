# Transition: Epilogue: The Agent on Bedrock

You are a BUILD agent for ONE MedAssist course video, working alone in your own git worktree.
Build ONLY this video's artifacts; touch ONLY the files you own.

## Video
- id: m2-epilogue  (Module 2, video epilogue, slug: bedrock-agent)
- research plan (read it fully first): plans/module2/video_epilogue.md
- sub_folders that exist this video: [app, notebooks, slides]

## App artifact continuity (by EXACT name)
- carries IN  (from the prior video's after/app): [respond, run_agent, get_settings]
- produces OUT (in this video's after/app):        [respond, run_agent, get_settings]

The before/app and after/app for this video are SLICED from the BUILT reference app at
reference_app/module2/ (the single source of truth). before/app == the reference app state after the
prior video's deltas; after/app == the reference app state after THIS video's deltas. Do not invent
app code: carve it from reference_app/module2/medassist/.

## Build
Run /build-video epilogue in BLANKET-GO mode (autonomous: build straight through, no human 5-cell checkpoints), but
still run validation + the AI-tells scan at every batch, and save state at 10-cell boundaries.

## Files you own (touch ONLY these)
- module_2/video_epilogue/before/
- module_2/video_epilogue/after/
- plans/module2/video_epilogue/diagrams/

## Self-verify before reporting done
- AI-tells clean (plain ASCII: no em dash, no en dash, no Unicode multiplication, no bare separators).
- before notebook teaching cells are bare `# None`; setup cells fully runnable.
- after notebook: every `# None` filled and runnable; before/after notebooks cell-for-cell identical.
- before/app runs and equals the prior video's after/app byte-for-byte (the reference-app checkpoint).
- after/app runs and contains the OUT artifacts by exact name.
- Beat 4 of each concept references the IN artifacts by exact name.
- Build only the sub_folders listed above; never invent a sub-folder.

Commit on your wf branch only. Do NOT push. Do NOT merge. The master merges.
