# Module 4: Integration - One Coherent MedAssist - INDEX

Research status index for Module 4. Owned by /run-research-module.
All 13 per-video research plans are written, verified, and merged. Research focused on the TEACHING
SLICE (the M4 reference app is already built); each plan's app-delta is taken from the built
reference_app/module4 code by exact symbol name.

| id          | slug                    | research plan                    | research | verified | card  | build |
|-------------|-------------------------|----------------------------------|----------|----------|-------|-------|
| m4-v1       | parts-to-system         | plans/module4/video_1.md         | [x]      | [x]      | [x]   | [x]   |
| m4-v2       | one-project-one-agent   | plans/module4/video_2.md         | [x]      | [x]      | [x]   | [x]   |
| m4-v3       | register-all-tools      | plans/module4/video_3.md         | [x]      | [x]      | [x]   | [x]   |
| m4-v4       | tool-selection          | plans/module4/video_4.md         | [x]      | [x]      | [x]   | [x]   |
| m4-v5       | coherent-system-prompt  | plans/module4/video_5.md         | [x]      | [x]      | [x]   | [x]   |
| m4-v6       | grounding-citation-policy | plans/module4/video_6.md       | [x]      | [x]      | [x]   | [x]   |
| m4-v7       | routing-retrieval       | plans/module4/video_7.md         | [x]      | [x]      | [x]   | [x]   |
| m4-v8       | memory-rag-pii          | plans/module4/video_8.md         | [x]      | [x]      | [x]   | [x]   |
| m4-v9       | guardrails-whole-flow   | plans/module4/video_9.md         | [x]      | [x]      | [x]   | [x]   |
| m4-v10      | end-to-end-trace        | plans/module4/video_10.md        | [x]      | [x]      | [x]   | [x]   |
| m4-v11      | cost-latency-budget     | plans/module4/video_11.md        | [x]      | [x]      | [x]   | [ ]   |
| m4-v12      | finished-scored         | plans/module4/video_12.md        | [x]      | [x]      | [x]   | [ ]   |
| m4-epilogue | bedrock-whole           | plans/module4/video_epilogue.md  | [x]      | [x]      | [x]   | [ ]   |

## Build note

The Module 4 reference app (reference_app/module4/) is built and green (90 tests). These research
plans drive the COURSE before/after slicing (/build-module 4) from the built reference app. v1 is
slides-only (NO APP DELTA). Module 4 is the integration module: build_medassist() one entry point,
tool registry with optional specialist slots, one SYSTEM_PROMPT, grounding/citation policy, routing,
PII-safe memory, whole-flow guardrails, end-to-end trace, cost/latency budget, Gradio scorecard.

## Swarm note

13 videos researched in 13 isolated worktrees, batches of 3, agents create+commit only. Zero research
failures. KNOWN INFRA ISSUE: v10/v11/v12 worktrees nested under .worktrees/build-module3/wf/module_4/
(cwd drift while the M3 build worktree was active when batch 4 launched) instead of repo-root wf/.
Their plans were gathered correctly; the nested worktrees are pending cleanup once the M3 build is
idle, and worktree.sh is to be fixed to resolve paths from the repo root.

## Next step

Cards (GATE 2): /workflow-plan 4 reads these verified plans and emits per-video cards + transitions
into plans/module_4/. After approval, /build-module 4 slices the course before/after videos FROM the
built reference app (sequential MODULE mode; parallel-safe across modules).
