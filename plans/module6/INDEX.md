# Module 6: One Agent to Two - The Researcher Sub-Agent - INDEX

Research status index for Module 6. Owned by /run-research-module.
All 11 per-video research plans are written, verified, and merged. Research focused on the TEACHING
SLICE (the M6 reference app is already built); each plan's app-delta is taken from the built
reference_app/module6 code by exact symbol name.

| id          | slug                              | research plan                    | research | verified | card  | build |
|-------------|-----------------------------------|-----------------------------------|----------|----------|-------|-------|
| m6-v1       | one-agent-not-enough              | plans/module6/video_1.md          | [x]      | [x]      | [x]   | [x]   |
| m6-v2       | single-agent-struggles            | plans/module6/video_2.md          | [x]      | [x]      | [x]   | [x]   |
| m6-v3       | design-two-agent-split            | plans/module6/video_3.md          | [x]      | [x]      | [x]   | [x]   |
| m6-v4       | researcher-in-isolation           | plans/module6/video_4.md          | [x]      | [x]      | [x]   | [x]   |
| m6-v5       | delegate-to-researcher-tool       | plans/module6/video_5.md          | [x]      | [x]      | [x]   | [x]   |
| m6-v6       | when-to-delegate                  | plans/module6/video_6.md          | [x]      | [x]      | [x]   | [x]   |
| m6-v7       | typed-handoff                     | plans/module6/video_7.md          | [x]      | [x]      | [x]   | [ ]   |
| m6-v8       | errors-timeouts-cost-two-agents   | plans/module6/video_8.md          | [x]      | [x]      | [x]   | [ ]   |
| m6-v9       | observability-two-agents          | plans/module6/video_9.md          | [x]      | [x]      | [x]   | [ ]   |
| m6-v10      | two-agent-scored                  | plans/module6/video_10.md         | [x]      | [x]      | [x]   | [ ]   |
| m6-epilogue | both-agents-bedrock               | plans/module6/video_epilogue.md   | [x]      | [x]      | [x]   | [ ]   |

## Build note

The Module 6 reference app (reference_app/module6/) is built and green (136 tests). These research
plans drive the COURSE before/after slicing (/build-module 6) from the built reference app. Module 6
splits the single integrated agent (Module 4/5) into TWO agents: a conversational CHATBOT (the
inherited build_medassist agent) and a dedicated RESEARCHER sub-agent the chatbot calls only when a
question needs deep digging, with a typed handoff contract (ResearchRequest/ResearchBrief), a
delegation policy (should_delegate), and timeout/budget/fallback around the second agent
(guarded_research). Gradio is live throughout; v10 scores the two-agent app against the Module 4
single-agent baseline. No DeepEval this module; the primary check is manual via Gradio.

## Card note

Cards + transitions were produced by /workflow-plan 6 (plans/module6/tasks/*.card.yaml,
plans/module6/transitions/*.md, both present and validated via load_wave.py: problems=[],
overlaps={}, continuity chain holds v1 through the epilogue). This INDEX.md was reconstructed on
2026-07-10 (missing from the original /workflow-plan 6 run despite the cards/transitions completing
normally, the same gap seen in Module 5) to give /build-module 6 its build-column tracker before
starting the build.

## Next step

/build-module 6 slices the course before/after videos FROM the built reference app (sequential
MODULE mode; parallel-safe across modules).
