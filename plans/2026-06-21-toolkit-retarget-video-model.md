# Plan: Retarget the toolkit to the module/video before-after model

Date: 2026-06-21
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Status: ARCHITECTURE - written for Axel's approval. NO edits until approved (plan-first rule).
Authoritative model: this repo's CLAUDE.md (module -> video; before/after x app/notebooks/slides).

## Why
The course was remodeled from topic/Colab-pairs to MedAssist module/video before-after (see
plans/2026-06-21-medassist-remodel.md, now reflected in CLAUDE.md). The Module 1 scaffold exists on
disk and is correct. But the .claude toolkit still speaks the OLD model: "topic"/"week" units,
exercise/solution .ipynb pairs at exercises/topic_N/ + solutions/topic_N/, research plans at
plans/topic_N_slug.md. Axel's two instructions this session:
1. Each VIDEO runs in its own git worktree (the worktree IS the isolation) - the commands must know it.
2. All the commands must be driven by the generic /workflow-plan and /workflow-execute engines.

To honor #2, the engines themselves must also move to the video model, or the wiring will not connect
(a card pointing at /build-topic-notebook + exercises/topic_N/ would be stale). So this pass covers
the commands AND the two engine skill markdown files.

## Locked decisions (from Axel, this session) - FINAL, all 4 answered
- Vocabulary depth: WIRE + RETARGET. Convert topic/week -> video/module, and the exercise/solution
  pair model -> the before/after model (before/after x app/notebooks/slides).
- [1] RENAME the 6 command files (git mv to video/module names) AND update content. Confirmed.
- [2] The two "week" files become MODULE ORCHESTRATORS (NOT thin aliases, NOT deleted):
  - run_research_week -> run-research-module: researches every video in the module and CREATES the
    Claude workflow (drives /workflow-plan). User-facing entry to research a whole module.
  - build-week-notebook -> build-module: EXECUTES that workflow (drives /workflow-execute). User-facing
    entry to run the parallel video-build swarm for a whole module.
  Both are thin user-facing wrappers over the generic engines - they own the module-level loop only.
- [3] Status index: per-module plans/module<N>/INDEX.md (matches the engine output contract), owned
  and updated by the module orchestrators. NOT a global plans/TOPICS.md.
- [4] PORT wave-execute.js + its load_wave.py CONTRACT NOW (pulled OUT of the deferred bucket):
  - .claude/workflows/wave-execute.js: copy from ticket-ocr, strip ALL SDD/kryla specifics (alembic
    migrations, kryla.specify/clarify/skeleton/implement/tests/dod-test ritual, firm_id tenancy,
    tests/skeletons/, .env.worktree schema/consume split), substitute the video model: build agent
    runs /build-video <K> in blanket-go; review agent checks before/after notebook+app structure;
    cross-task seam check becomes before/app == prior after/app. Keep pipeline() build->review,
    serial merge loop in MERGE_ORDER with is-ancestor post-condition, final codex o3 wave audit.
  - load_wave.py: port its .plan shape from { schema_tasks[], consume_tasks[], merge_order[],
    overlaps{}, expect_migrations, lock_groups{}, dod_tests{} } to { videos[], merge_order[],
    overlaps{}, module } where each video = { id, slug, research_plan, build_command, files_owned,
    app_artifact_in, app_artifact_out }. No schema/consume split - all videos are equivalent.
- Engine ripple (option C, AMENDED by [4]): retarget the 6 command .md + 2 engine skill .md NOW,
  PLUS port wave-execute.js + load_wave.py NOW. Edited set this pass = 8 markdown + 2 ported scripts.
  STILL DEFER (flag precisely, do not touch): worktree.sh, gen_transition.py, migration_reconcile.py,
  validate_notebooks.py, audit.md, audit-notebook.md, build-diagrams.md.

## The model translation (OLD -> NEW), applied uniformly
| Concept | OLD (topic/Colab pair) | NEW (module/video before-after) |
|---|---|---|
| Unit | topic_<N> / week_<N> | module_<N> / video_<K> |
| Research plan | plans/topic_<N>_<slug>.md | plans/module<N>/video_<K>.md |
| Diagrams | plans/topic_<N>_<slug>/diagrams/*.mmd | plans/module<N>/video_<K>/diagrams/*.mmd |
| Unsolved artifact | exercises/topic_<N>/...ipynb | module_<N>/video_<K>/before/notebooks/*.ipynb |
| Solved artifact | solutions/topic_<N>/...ipynb | module_<N>/video_<K>/after/notebooks/*.ipynb |
| NEW: app (before) | (did not exist) | module_<N>/video_<K>/before/app/ (full runnable copy) |
| NEW: app (after) | (did not exist) | module_<N>/video_<K>/after/app/ (full runnable copy) |
| NEW: slides | (did not exist) | module_<N>/video_<K>/before/slides/ (HTML deck, before only) |
| Continuity object | "chatbot artifact in/out" by exact name | SAME idea, renamed "app artifact in/out": names carried before->after and video K-1 -> K |
| Worktree | wf/module_<N>/topic_<N> | wf/module_<N>/video_<K> |
| Build command | /build-topic-notebook <N> | /build-video <K> (or kept name - see naming note) |

### What is PRESERVED unchanged (do not touch the pedagogy)
- The 4-beat arc (problem / diagram / isolated-demo `# None` / project-build `# None`).
- The bare `# None` live-fill rule; setup cells always fully runnable in both before and after.
- Diagram-first, one diagram placeholder per concept; `<!-- DIAGRAM: ... -->` convention.
- Markdown lead-in + `<!-- on camera: ... -->` narration cue above each `# None` cell.
- before/after notebooks are CELL-FOR-CELL IDENTICAL except `# None` (before) vs filled (after).
  (This replaces "exercise/solution cell-for-cell identical" - same rule, new folder names.)
- AI-tells ASCII scan; /research-every-cycle rule; 5-cell approval checkpoints; /save-state at
  10-cell boundaries; one-cell-per-NotebookEdit + cell_id verification; blanket-go semantics.
- Beat 4 continuity ENFORCED: video K>first references the prior video's app artifact by exact name.

### NEW concept this model introduces (the app spine) - must be added to the commands
- The video's real deliverable is the APP advancing before -> after (a full runnable copy each side),
  PLUS a concept notebook (before unsolved / after solved) that EXPLAINS what the app gains, PLUS
  before/slides. Notebooks are the explainer; the app is the product spine (per CLAUDE.md).
- before/app of video K must equal after/app of video K-1 (byte-for-byte; reconciled by the engine
  master, exactly as the engine already reconciles disjoint files). video_1 may be slides-only.
- A video OMITS sub-folders it does not use (slides-only demo; app-only wiring video). The command
  must build ONLY the sub-folders that exist for that video, never invent new ones.

## Naming note (one sub-decision inside the locked "retarget")
The command FILES can either (a) keep their filenames (run-research-topic.md, build-topic-notebook.md,
...) and only change their CONTENT to the video model, or (b) be renamed (run-research-video.md,
build-video.md, ...). Axel's earlier answer said "rename to video/module + adapt". Renaming the .md
files changes the slash-command names (/build-video instead of /build-topic-notebook), which the
engine cards + transitions reference. Because the engines are being retargeted in the SAME pass, the
references stay consistent. PROPOSAL: rename the 6 command files to video/module names AND update the
2 engine skills to call the new names. Exact rename map in the file-by-file section. If Axel prefers
keep-filenames-change-content-only, say so and I drop the git mv steps (lower blast radius).

## Files edited THIS pass (8 markdown files)

### A. Engines (2 skill .md)
1. .claude/skills/workflow-plan/skill.md
   - "topic" -> "video" throughout; module still the workflow unit (one workflow per module).
   - Output contract dir stays plans/module_<N>/ but cards/transitions become per-VIDEO.
   - card schema: build_command -> /build-video <K>; files_owned -> module_<N>/video_<K>/before/,
     module_<N>/video_<K>/after/, plans/module<N>/video_<K>/diagrams/; research_plan ->
     plans/module<N>/video_<K>.md; chatbot_artifact_* -> app_artifact_* (before/after + prior video).
   - DoD list reworded to the before/after notebook + app + slides deliverables.
   - Disjoint-files invariant restated for video folders (each video owns its module_N/video_K/ tree).
   - Reference section: point at the renamed commands.
   - Flag (do NOT edit): load_wave.py / gen_transition.py still emit/parse topic cards -> staged.

2. .claude/skills/workflow-execute/skill.md
   - "topic" -> "video"; worktree naming wf/module_<N>/video_<K>; helper invocation line
     `worktree.sh up video_<K> module_<N>` (NOTE: worktree.sh still takes topic args -> flag as
     staged; the .md documents the INTENDED call, with a "script port pending" note).
   - Per-video pipeline: build before/after app + before/after notebooks + before slides via
     /build-video; self-verify; master merges the disjoint video folder; module-level codex audit +
     final verify sweep unchanged in spirit.
   - before/app == prior after/app reconciliation called out as the cross-video property the master
     checks (the analogue of the Beat-4 continuity chain), in ADDITION to artifact-name continuity.
   - dry-run output lines reworded to videos.
   - Hard rules reworded (one worktree per video; single merger into feat; blanket-go unchanged;
     two audit points; codex graceful skip; one workflow per module; 600s watchdog note kept).
   - Flag (do NOT edit): worktree.sh, load_wave.py, wave-execute.js (the named workflow is ALSO
     missing on disk - see open items) -> staged.

### B. Research commands (2)
3. run-research-topic.md  -> (rename) run-research-video.md
   - Output contract path -> plans/module<N>/video_<K>.md; diagram paths -> module<N>/video_<K>/.
   - "prior topic notebook" continuity read -> prior video after/notebooks + after/app artifact names.
   - Plan File Structure: add the APP-DELTA section (what before/app is, what after/app must add) and
     a slides outline section; keep the per-cell concept-notebook plan. Beat-4 continuity field
     renamed app_artifact in/out.
   - Deliverables block -> the before/after notebook + before/after app + before/slides paths.
   - All 5 cycles kept; vocabulary topic->video; /research-every-cycle preserved; pre-write
     self-check + cycle tracker kept (paths updated). TOPICS.md update -> plans/module<N>/ status
     (or plans/TOPICS.md if that index is kept - confirm in open items).
4. run_research_week.md  -> DECISION NEEDED (see open item 2). It is an explicit near-duplicate alias
   of the topic command ("prefer /run-research-topic; use week only when the outline groups by week").
   PROPOSAL: collapse it into a thin alias of run-research-video.md (one short file that says "video
   is the canonical unit; this alias exists only if an outline groups several videos") OR delete it.
   Default in this plan: convert to a thin video alias, do not delete (reversible, low risk).

### C. Build command (1)
5. build-topic-notebook.md  -> (rename) build-video.md
   - GUARD (manifest) kept. "What kind of course" kept (recorded, live-fill).
   - Command args: topic number -> video number; example /build-video 2.
   - Pre-work reading: read prior video after/notebooks + after/app for artifact names (not
     exercises/topic_N-1).
   - REWORK MODE kept (design-doc driven) but base/twin paths -> before/notebooks + after/notebooks.
   - Notebook Structure + 4 beats KEPT verbatim in spirit; diagram link path ->
     ../../plans/module<N>/video_<K>/diagrams/<slug>.mmd (relative from before/notebooks/).
   - Exercise/Solution section -> BEFORE/AFTER notebooks section (same cell-for-cell rule; copy
     before/notebooks -> after/notebooks, fill each # None).
   - ADD the app build steps: produce before/app (= prior after/app, full copy) and after/app (the
     advanced state); these are real code files, NOT notebooks, so the 5-cell/cell_id protocol
     applies to NOTEBOOKS only - app files use normal Write/Edit. State this boundary explicitly.
   - ADD a note: build ONLY the sub-folders that exist for this video; never create new ones.
   - 5-cell checkpoints, /save-state at 10, one-cell-per-edit, cell_id, blanket-go: KEPT.
   - Workflow Summary + Checklist reworded to before/after + app + slides deliverables.
   - validate_notebooks.py invocations -> flagged "script topic-pathed, port pending; markdown
     checks in /validate-notebooks are authoritative for the video model meanwhile".

### D. Verify + validate (2)
6. verify-research.md  (research-plan gate)
   - Locate plan: plans/module<N>/video_<K>.md.
   - Check 1 path/slug -> video path. Check 2 required sections -> add APP-DELTA + slides sections.
   - Check 3 deliverables -> before/after notebooks + before/after app + before/slides paths.
   - Check 4 cell count -> concept-notebook cells (kept); ADD app-delta presence check.
   - Checks 5-9 (4-beat, diagram index, beat shapes, beat-4 continuity, setup runnable): KEPT,
     paths updated, "chatbot artifact" -> "app artifact", continuity now also covers
     before/app==prior after/app expectation recorded in the plan.
   - Check 10 AI-tells: KEPT verbatim. Check 11 stack alignment: KEPT (OpenAI + LiteLLM from M2;
     HF/torch/pandas/PEFT/LangGraph/FAISS; Bedrock in epilogues; no SageMaker on main track).
   - Check 12 branding KEPT. Check 13 RESEARCH VALIDATED KEPT. Check 14 status index -> module path.
   - Report wording -> "ready for /build-video K".
7. validate-notebooks.md  (built-artifact gate)
   - Exercise checks -> BEFORE notebook checks (bare # None, setup runnable, 4 beats, diagram
     placeholder, lead-in+cue, beat-4 artifact by name, no leaked solution, no tiers, no branding,
     first person).
   - Solution checks -> AFTER notebook checks (every # None filled+runnable; cell-for-cell parity).
   - Both -> add APP check: before/app and after/app exist, import/smoke-run; before/app == prior
     video after/app (the engine master owns the byte-equality, the command notes it).
   - Usage patterns + See Also -> flag validate_notebooks.py as topic-pathed/port-pending; the
     markdown checklist is authoritative for the video model until the script is ported.
   - AI-tells scan + cell-order verification: KEPT verbatim.

## NOT edited this pass (deferred, flagged precisely inside the edited files)
- Scripts: worktree.sh (topic args -> video args), load_wave.py + gen_transition.py (card schema:
  video, before/after, app_artifact, files_owned video paths), migration_reconcile.py,
  validate_notebooks.py (path + --type before/after instead of exercise/solution). Each edited .md
  that calls a script gets a one-line "SCRIPT PORT PENDING" note so nobody assumes it runs as-is.
- audit.md, audit-notebook.md (audit layer) - deferred per option C.
- build-diagrams.md - already diagram-first/ASCII; only its diagram PATH (topic -> video) is stale.
  NOT in the locked scope; flag it in the follow-up plan (it will break diagram links otherwise).
- CLAUDE.md - already on the video model; no change.
- Module content build - none. This pass is toolkit only.

## Execution order (after approval) - sequential, one Write/Edit per block
1. workflow-plan/skill.md  2. workflow-execute/skill.md  (engines first so command refs land right)
3. run-research-topic.md -> run-research-video.md  4. run_research_week.md (thin alias)
5. build-topic-notebook.md -> build-video.md  6. verify-research.md  7. validate-notebooks.md
(Renames: `git mv` old -> new, then edit content. One file per response block. Read-before-edit is
already done for all 8 via this session's reads + the Explore digest.)

## Open items - ALL RESOLVED (answers folded into Locked decisions above)
1. [RESOLVED] Rename the 6 command files -> YES, git mv to video/module names + update content.
2. [RESOLVED] "week" files fate -> NOT aliases/delete; they become MODULE ORCHESTRATORS
   (run-research-module drives /workflow-plan; build-module drives /workflow-execute).
3. [RESOLVED] Status index -> per-module plans/module<N>/INDEX.md, owned by the module orchestrators.
4. [RESOLVED] wave-execute.js missing on disk -> PORT it now from ticket-ocr (+ load_wave.py contract),
   no longer deferred. It is created and video-modeled in THIS pass.

## Verification at end of this pass
- grep the 8 edited files: NO remaining "topic_"/"week_"/"exercises/"/"solutions/" path references
  except where intentionally documenting the OLD->NEW or a flagged deferred script.
- grep present: "video_", "module_", "before/", "after/", "before/slides", "app artifact",
  "/build-video", "/workflow-plan", "/workflow-execute", "worktree".
- Cross-consistency: the card schema in workflow-plan.md, the worktree + build_command in
  workflow-execute.md, and the actual command name/paths in build-video.md all AGREE (no dangling
  /build-topic-notebook or exercises/ in any of the 8).
- before/after cell-for-cell rule present in build + validate + verify.
- Beat-4 (app artifact) continuity enforcement present in run-research-video + verify-research.
- Every deferred script that any edited .md invokes carries a visible "SCRIPT PORT PENDING" note.
- AI-tells: the 8 edited files are themselves plain ASCII (no em/en dash, no unicode x, no bare ---).

## Out of scope (explicit)
- No script edits (.py/.sh), no audit.md/audit-notebook.md, no build-diagrams.md, no wave-execute.js
  creation, no CLAUDE.md change, no course content. Those are the staged follow-up pass.
