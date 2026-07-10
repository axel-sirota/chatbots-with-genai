# Module 7: Deploy MedAssist to Hugging Face Spaces - INDEX

Research status index for Module 7. Owned by /run-research-module. This row set is seeded from
reference_app/module7/plans/DEFINITION_OF_DONE_module7.md (the built-app spine). Per-video research
plans land in plans/module7/video_<K>.md.

| id          | slug                            | research plan                    | research | verified | card  | build |
|-------------|----------------------------------|-----------------------------------|----------|----------|-------|-------|
| m7-v1       | what-a-space-is                  | plans/module7/video_1.md          | [x]      | [x]      | [x]   | [ ]   |
| m7-v2       | prepare-the-app                  | plans/module7/video_2.md          | [x]      | [x]      | [x]   | [ ]   |
| m7-v3       | create-and-push                  | plans/module7/video_3.md          | [x]      | [x]      | [x]   | [ ]   |
| m7-v4       | manage-secrets                   | plans/module7/video_4.md          | [x]      | [x]      | [x]   | [ ]   |
| m7-v5       | hardware-and-persistence         | plans/module7/video_5.md          | [x]      | [x]      | [x]   | [ ]   |
| m7-v6       | multiple-users-and-uploads       | plans/module7/video_6.md          | [x]      | [x]      | [x]   | [ ]   |
| m7-v7       | docker-space                     | plans/module7/video_7.md          | [x]      | [x]      | [x]   | [ ]   |
| m7-v8       | go-live-and-share-scored         | plans/module7/video_8.md          | [x]      | [x]      | [x]   | [ ]   |
| m7-epilogue | public-space-backed-by-bedrock   | plans/module7/video_epilogue.md   | [x]      | [x]      | [x]   | [ ]   |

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

## Next step

/build-module 7 slices the course before/after videos FROM the built reference app (sequential MODULE
mode; parallel-safe across modules). Video 1's before/app starts as a copy of the finished Module 6.5
app (reference_app/module6_5), per the DoD precondition, not Module 6.
