# Transition - Module 2 Video 4: A Second Tool and Letting the Agent Choose

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v4
- slug: multi-tool-routing
- title: A Second Tool and Letting the Agent Choose
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_4.md

## Continuity (app artifacts)
- app_artifact_in:  [run_loop, web_search, _run_tool, tool_spec]
  - This is video 3's produced OUT: the one-tool hand loop. run_loop, the TOOLS registry holding ONLY
    web_search, the _run_tool dispatcher, and tool_spec. before/app of this video is byte-for-byte
    video 3's after/app.
- app_artifact_out: [run_loop, web_search, file_search, _run_tool, tool_spec]
  - The SAME loop now routing between two tools. The one new symbol this video adds to the package
    surface is file_search (a wrapper in loop.py around the Module 1 tools.file_search.file_search,
    registered in the same TOOLS dict next to web_search). run_loop and _run_tool are UNCHANGED in
    body; they route between two tools for free once TOOLS has two entries. This OUT set equals video
    5's app_artifact_in exactly, so the chain holds.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_4/before/
- module_2/video_4/after/
- plans/module2/video_4/diagrams/

## What to do
1. Read plans/module2/video_4.md fully.
2. Run /build-video 4 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte video 3's after/app (the one-tool hand loop: run_loop, TOOLS holding
   only web_search, _run_tool, _tool_specs, tool_spec). after/app adds a file_search wrapper around
   the Module 1 file_search function in medassist/agent/loop.py and registers it in the SAME TOOLS dict
   next to web_search, so TOOLS = {web_search, file_search}; _tool_specs() now emits two schemas and
   run_loop routes between them with no body change. _run_tool already dispatches by name via
   TOOLS.get and returns a clean "Error: unknown tool 'name'." string for an unknown name. after/app
   stays a FULL runnable copy of the whole medassist package, not a patch.
4. Build the concept notebook multi-tool-routing.ipynb (before = bare # None teaching cells at the
   four teaching beats, after = filled + runnable, cell-for-cell parity) and the before/slides deck
   exactly per the plan. The two diagrams are tool-routing-decision.mmd and dispatch-by-name.mmd.

## Self-verify before reporting done
- before/app == video 3 after/app byte-for-byte (the one-tool hand loop; TOOLS holds only web_search).
  Do not re-slice or guess it.
- after/app is a FULL runnable copy with file_search registered in TOOLS and _run_tool routing by
  name; after/app imports + smoke-runs. _run_tool returns a clean error string for an unknown tool
  name (no crash).
- Beat 4 of both concepts references the prior app artifacts by exact name (run_loop, TOOLS,
  _run_tool from the video 3 loop.py, i.e. the app_artifact_in symbols); those names appear by exact
  name in those cells, and file_search is added to the same TOOLS dict.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None (cells 9, 11, 16, 18); setup cells (install, imports,
  model string, getpass, stand-in tools) runnable in BOTH before and after; felt-pain and proof demos
  (cells 6, 13, 19) runnable, not # None. after notebook: every # None filled and runnable; before and
  after notebooks cell-for-cell parity.
- Datasets (the MedQA corpus under assets/medical_textbooks/) referenced from assets/, never copied
  into the app; the notebook mocks both tools so it needs no live keys or the corpus.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_4 plans/module2/video_4 && git commit.
