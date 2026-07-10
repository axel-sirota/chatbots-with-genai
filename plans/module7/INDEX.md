# Module 7: Deploy MedAssist to Hugging Face Spaces - INDEX

Research status index for Module 7. Owned by /run-research-module. This row set is seeded from
reference_app/module7/plans/DEFINITION_OF_DONE_module7.md (the built-app spine). Per-video research
plans land in plans/module7/video_<K>.md.

| id          | slug                            | research plan                    | research | verified | card  | build |
|-------------|----------------------------------|-----------------------------------|----------|----------|-------|-------|
| m7-v1       | what-a-space-is                  | plans/module7/video_1.md          | [x]      | [x]      | [x]   | [x]   |
| m7-v2       | prepare-the-app                  | plans/module7/video_2.md          | [x]      | [x]      | [x]   | [x]   |
| m7-v3       | create-and-push                  | plans/module7/video_3.md          | [x]      | [x]      | [x]   | [x]   |
| m7-v4       | manage-secrets                   | plans/module7/video_4.md          | [x]      | [x]      | [x]   | [x]   |
| m7-v5       | hardware-and-persistence         | plans/module7/video_5.md          | [x]      | [x]      | [x]   | [x]   |
| m7-v6       | multiple-users-and-uploads       | plans/module7/video_6.md          | [x]      | [x]      | [x]   | [x]   |
| m7-v7       | docker-space                     | plans/module7/video_7.md          | [x]      | [x]      | [x]   | [x]   |
| m7-v8       | go-live-and-share-scored         | plans/module7/video_8.md          | [x]      | [x]      | [x]   | [x]   |
| m7-epilogue | public-space-backed-by-bedrock   | plans/module7/video_epilogue.md   | [x]      | [x]      | [x]   | [x]   |

## Build note

The Module 7 reference app (reference_app/module7/) is built and green (168 tests, after installing
langfuse==4.11.0 into the shared ai-global venv - the pinned Module 6.5 audit-trail dependency was
missing before the build started). These research plans drive the COURSE before/after slicing
(/build-module 7) from the built reference app. Module 7 does NOT change the bot's brain: it deploys
the finished Module 6.5 two-agent, audited MedAssist as a public Hugging Face Space (entry point +
pinned deps, Space frontmatter + git-push deploy, env-based secrets, hardware tier + ephemeral-fs
persistence, per-session multi-user isolation, a Docker Space escape hatch, and a live probe-set
scorecard). Gradio is live throughout - the same chat window from Module 1 is exactly what gets
deployed. Most V-rows are code-verifiable offline (entry import, pin checks, README frontmatter lint,
startup/session smokes, Dockerfile lint, probe-runner smoke); the live-Space checks (create+push,
secrets, hardware/restart, two-user isolation, Docker build, scored share) are manual, on-camera,
NEEDS-HF-CREDENTIALS steps not run in this reference build.

## Card note

Cards + transitions were produced by /workflow-plan 7 (plans/module7/tasks/*.card.yaml, both present
and validated via load_wave.py: problems=[], overlaps={}). This INDEX.md was reconstructed on
2026-07-10 (found stale - all research/verified/card columns still showing [ ] despite the cards and
research plans completing normally on disk, the same gap seen in Modules 5 and 6) to give
/build-module 7 its build-column tracker before starting the build.

## Build complete (2026-07-10)

All 9 units built, committed, and gated on branch `wf/module_7`: videos 1-8 (main track) plus the
epilogue (public-space-backed-by-bedrock, hand-built from the DoD - no reference-app commit exists
for it, matching the Module 5/6 epilogue pattern). Every video passed Gate 1 (slice_gate.py,
deterministic checkpoint/scope/continuity/tests) and Gate 2 (codex/adversarial teaching-layer audit).

Checkpoint drift audits ran every 3 videos per the autopilot instruction: videos 1-3 (PASS, clean),
videos 4-6 (PASS, clean), videos 7-8 (PASS, one low-severity documentation note, not a defect), plus
a final module-level DoD-increment reconcile across all 9 adjacent pairs (PASS, clean) and a
dedicated Gate 2 for the epilogue (raised a real interpretive question about the numbered-comment
`# None` teaching-cell style already established in videos 4-8 this session; resolved in favor of
keeping that established pattern - see build history for the full reasoning).

Real defects found and fixed during the build:
- Video 1: Slide 6 leaked the module's second diagram two slides early - fixed by switching to a
  plain deploy-files table matching the plan's actual Slide 6 visual.
- Videos 2 and 3: before-notebook teaching cells had a trailing commented-out "after-fill reference"
  solution block after the bare `# None`, violating the blank-canvas rule - fixed by truncating each
  cell at the bare `# None` line (commit a36be85). All later videos (4 onward) were built with the
  corrected numbered-comment pattern from the start.
- Video 5: the Beat-4 rebuild demo cell bypassed `ensure_index_ready()`'s own rebuild path with a
  manual `set_index()` call, so the cell never actually exercised the function it claimed to
  demonstrate - fixed by patching `faiss_store.build_index` so `ensure_index_ready()` itself performs
  the rebuild, verified with `assert_called_once()` / `assert_not_called()`.
- Video 5: Gate 1's declared-files set needed the full inherited Module 6.5 file list (not just the
  video's own new files) because the immediate predecessor (video 1) is slides-only with no
  `after/app` - a genesis-adjacent scope-check quirk, resolved by declaring the complete inherited set.
- Video 5: `medassist/deploy/__init__.py` and `app.py`'s `launch()` body are genuinely introduced in
  video 5's reference commit (83b2caa), not video 2 as the research plans' prose implied - the DoD/
  reference-app won over the plan's prose per house rule, and this was verified against ground truth
  at each subsequent video (6 introduces `deploy/space_app.py` and `build_demo` for real).

Final test counts (all green, confirmed at build time and re-confirmed in the final reconcile):
video 2 = 145, video 3 = 148, video 4 = 153, video 5 = 156, video 6 = 160, video 7 = 164,
video 8 = 168 (matches the DoD's own stated M7-C expectation exactly), epilogue = 174.
video_8/after/app confirmed byte-identical to the fully built reference_app/module7/ app.

Branch `wf/module_7` is ready for review. Not merged or pushed - per house rules, the user reviews
and pushes.
