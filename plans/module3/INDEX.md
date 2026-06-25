# Module 3: Retrieval-Augmented Generation (RAG) - INDEX

Research status index for Module 3. Owned by /run-research-module.
All 10 per-video research plans are written, verified, and merged. Research focused on the TEACHING
SLICE (the Module 3 reference app is already built); each plan's app-delta is taken from the built
reference_app/module3 code by exact symbol name.

| id          | slug                   | research plan                    | research | verified | card  | build |
|-------------|------------------------|----------------------------------|----------|----------|-------|-------|
| m3-v1       | text-as-vectors        | plans/module3/video_1.md         | [x]      | [x]      | [ ]   | [ ]   |
| m3-v2       | embeddings-similarity  | plans/module3/video_2.md         | [x]      | [x]      | [ ]   | [ ]   |
| m3-v3       | faiss-index            | plans/module3/video_3.md         | [x]      | [x]      | [ ]   | [ ]   |
| m3-v4       | retrieve-tool          | plans/module3/video_4.md         | [x]      | [x]      | [ ]   | [ ]   |
| m3-v5       | remote-pinecone-haystack | plans/module3/video_5.md       | [x]      | [x]      | [ ]   | [ ]   |
| m3-v6       | local-file-upload      | plans/module3/video_6.md         | [x]      | [x]      | [ ]   | [ ]   |
| m3-v7       | local-vs-remote        | plans/module3/video_7.md         | [x]      | [x]      | [ ]   | [ ]   |
| m3-v8       | deepeval-eval          | plans/module3/video_8.md         | [x]      | [x]      | [ ]   | [ ]   |
| m3-v9       | deepeval-tune          | plans/module3/video_9.md         | [x]      | [x]      | [ ]   | [ ]   |
| m3-epilogue | bedrock-kb             | plans/module3/video_epilogue.md  | [x]      | [x]      | [ ]   | [ ]   |

## Build note

The Module 3 reference app (reference_app/module3/) is built and green (54 tests). These research
plans drive the COURSE before/after slicing (/build-module 3), which carves each video's before/app
and after/app from the built reference app as checkpoints. v1 is slides-only (NO APP DELTA). v8 and
v9 are the DeepEval automated-test videos (the RAG-quality exception); everything else is verified
manually in Gradio.

## Swarm note

10 videos researched in 10 isolated HEAD-based worktrees (worktree.sh), batches of 3, agents
create+commit only. Zero failures this run. Plans merged (disjoint files) to the branch and the
worktrees torn down.

## Next step

Cards (GATE 2): /workflow-plan 3 reads these verified plans and emits the per-video cards +
transitions into plans/module_3/. After approval, /build-module 3 slices the course before/after
videos FROM the built reference app (parallel-safe with other modules, sequential internally).
