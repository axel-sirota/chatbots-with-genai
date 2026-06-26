# Transition - Module 3 Video 2: Embeddings and Similarity with Sentence Transformers

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-v2
- slug: embeddings-similarity
- title: Embeddings and Similarity with Sentence Transformers
- research plan (read it first, it is the cell-by-cell skeleton): plans/module3/video_2.md

## Continuity (app artifacts)
- app_artifact_in:  [build_agent, run_agent, DEFAULT_TOOLS, file_search, build_index, web_search, tool_spec, check_input, check_output, SYSTEM_PROMPT, new_conversation, add_user, add_assistant, get_settings, respond]
  (the finished Module 2 app, carried in byte-for-byte; identical to Video 1 app_artifact_out)
- app_artifact_out: [build_agent, run_agent, DEFAULT_TOOLS, file_search, build_index, web_search, tool_spec, check_input, check_output, SYSTEM_PROMPT, new_conversation, add_user, add_assistant, get_settings, respond, embed, cosine_sim, EMBED_MODEL_ID]
  (the same Module 2 set PLUS the three new rag symbols this video adds: embed, cosine_sim, EMBED_MODEL_ID, exposed by the new medassist/rag/ package)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_3/video_2/before/
- module_3/video_2/after/
- plans/module3/video_2/diagrams/

## What to do
1. Read plans/module3/video_2.md fully (the cell-by-cell skeleton, slides outline, and the two diagram specs).
2. Run /build-video 2 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 1 after/app (== the finished Module 2 app) byte-for-byte. after/app realizes the
   new medassist/rag/__init__.py and medassist/rag/embeddings.py (embed, cosine_sim, EMBED_MODEL_ID,
   _get_model), with nothing in the Module 2 code reimplemented. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly
   per the plan, including the two diagrams (text-to-embedding, cosine-similarity-angle).

## Self-verify before reporting done
- before/app == Video 1 after/app (== finished Module 2 app) byte-for-byte.
- after/app imports + smoke-runs; the new rag/ package sits alongside agent/, tools/, llm/, app.py.
- after/app exposes app_artifact_out by exact name: the carried-in Module 2 symbols PLUS embed,
  cosine_sim, EMBED_MODEL_ID (medassist.rag.embeddings).
- Beat 4 references app_artifact_in by exact name: the new rag/ package sits alongside the existing
  build_agent / run_agent / DEFAULT_TOOLS / file_search / web_search / tool_spec / check_input /
  check_output and app.py respond, none reimplemented; embed and EMBED_MODEL_ID are the exact symbols
  Video 3's faiss_store build_index / search will import and call.
- before notebook teaching cells are bare # None; setup cells (install, imports, model load) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- No OpenAI/LiteLLM call in the notebook (embeddings are a local model); no faiss/pinecone (Videos 3/5).
- Datasets referenced from assets/, never copied into the app (no corpus loaded this video).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_3/video_2 plans/module3/video_2 && git commit.
