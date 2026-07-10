# Module 3 build brief (TRANSITION) 🎬

This is the per-module build brief for MedAssist Module 3. It describes HOW the module gets built,
one video at a time, by the runnable workflow `.claude/workflows/build-module3.workflow.js`. It
authors nothing itself: it is the map the build loop follows.

## Module identity

- Module number: 3
- Title: Retrieval (RAG) for MedAssist (Module 3 slice of the MedAssist app)
- Worktree: `wf/module_3` (absolute: `/Users/axelsirota/repos/chatbots-with-genai/wf/module_3`)
- Branch: module_3 (the branch checked out in this worktree)
- Video count: 10 (v1 through v9, plus the epilogue)

Module 3 inherits the finished Module 2 app (LangGraph react agent via LiteLLM, mem0 memory,
guardrails, observability, Gradio UI) and replaces the keyword `file_search` with real semantic
retrieval. Gradio stays the live front end the whole way; each video grows the retrieval brain
behind the same chat window and makes the UI clearer.

## The ordered video list

The order below is continuity order (the build order). For each video K: id, slug, title,
sub_folders, app_artifact_in to app_artifact_out, and the DoD declared files and symbols that
define this video's delta (what `slice_gate.py` checks the slice against). v1 is slides-only and
carries no app; v2 is the genesis app video (its before/app is the finished Module 2 app); the
epilogue is the last video.

### v1  id m3-v1  slug text-as-vectors

- Title: Representing Text as Vectors
- sub_folders: [slides]
- App: NO APP DELTA. before/app == after/app == the finished Module 2 app. prev = 0.
- DoD declared files: (none)
- DoD declared symbols: (none)
- Note: slides-only concept video (matching words vs matching meaning). Build before/slides only;
  create no app folders.

### v2  id m3-v2  slug embeddings-similarity

- Title: Embeddings and Similarity with Sentence Transformers
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (the Module 2 surface: build_agent, run_agent, DEFAULT_TOOLS, file_search,
  build_index, web_search, tool_spec, check_input, check_output, SYSTEM_PROMPT, new_conversation,
  add_user, add_assistant, get_settings, respond) to app_artifact_out (same surface PLUS embed,
  cosine_sim, EMBED_MODEL_ID). prev = 1 (genesis: v1 has no after/app; before/app[v2] = the
  finished Module 2 app).
- DoD declared files: medassist/rag/__init__.py, medassist/rag/embeddings.py,
  tests/unit/test_rag_embeddings.py
- DoD declared symbols: embed, cosine_sim, EMBED_MODEL_ID

### v3  id m3-v3  slug faiss-index

- Title: Store and Search with FAISS
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (embed, cosine_sim, EMBED_MODEL_ID) to app_artifact_out (PLUS build_index,
  search, Index, CHUNK_CHARS, DEFAULT_CORPUS_DIR). prev = 2.
- DoD declared files: medassist/rag/faiss_store.py, tests/unit/test_rag_faiss_store.py
- DoD declared symbols: build_index, search, Index, CHUNK_CHARS, DEFAULT_CORPUS_DIR

### v4  id m3-v4  slug retrieve-tool

- Title: Integrate Retrieval into the Agent as a Retrieve Tool
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (faiss_store.build_index, faiss_store.search, faiss_store.Index,
  agent.graph.DEFAULT_TOOLS, agent.graph.build_agent, tools.file_search.file_search) to
  app_artifact_out (rag.retrieve.retrieve, rag.retrieve.get_index, rag.retrieve.set_index,
  agent.graph.retrieve, agent.graph.DEFAULT_TOOLS with file_search superseded by retrieve).
  prev = 3.
- DoD declared files: medassist/rag/retrieve.py, medassist/agent/graph.py,
  tests/unit/test_rag_retrieve.py
- DoD declared symbols: retrieve, get_index, set_index, DEFAULT_TOOLS

### v5  id m3-v5  slug remote-pinecone-haystack

- Title: Going Remote with Pinecone and Haystack
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (retrieve.public_retrieve local-only, agent.graph.retrieve in DEFAULT_TOOLS,
  embeddings.EMBED_MODEL_ID, config.get_settings) to app_artifact_out (rag.remote with
  build_document_store, build_indexing_pipeline, build_query_pipeline, build_remote_index,
  remote_retrieve; config extended with retrieval_source + Pinecone settings;
  retrieve.public_retrieve routing local-vs-remote on config.retrieval_source). prev = 4.
- DoD declared files: medassist/rag/remote.py, medassist/config.py, medassist/rag/retrieve.py,
  tests/unit/test_rag_remote.py
- DoD declared symbols: build_document_store, build_indexing_pipeline, build_query_pipeline,
  build_remote_index, remote_retrieve, public_retrieve, retrieval_source

### v6  id m3-v6  slug local-file-upload

- Title: Attach Local Files from Gradio, Indexed Locally
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (retrieve.public_retrieve config-routed, agent.graph.retrieve in
  DEFAULT_TOOLS, faiss_store.build_index, faiss_store.search, faiss_store._chunk,
  embeddings.embed, agent.graph.DEFAULT_TOOLS, agent.graph.build_agent, app.demo, app.respond) to
  app_artifact_out (rag.local_upload with index_upload, retrieve_local, has_uploads, reset_uploads;
  agent.graph.retrieve_local registered in DEFAULT_TOOLS; app.handle_upload + the gr.File upload
  widget wired into demo Blocks via upload.change). prev = 5.
- DoD declared files: medassist/rag/local_upload.py, medassist/agent/graph.py, medassist/app.py,
  tests/unit/test_rag_local_upload.py
- DoD declared symbols: index_upload, retrieve_local, has_uploads, reset_uploads, handle_upload,
  retrieve_local (registered in DEFAULT_TOOLS)

### v7  id m3-v7  slug local-vs-remote

- Title: Compare Local RAG vs Remote RAG
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (retrieve, remote_retrieve, retrieve_local, DEFAULT_TOOLS, build_agent,
  demo, respond) to app_artifact_out (compare_sources, _timed, COMPARISON_AXES, RULE_OF_THUMB).
  prev = 6.
- DoD declared files: medassist/rag/compare.py, tests/unit/test_rag_compare.py
- DoD declared symbols: compare_sources, _timed, COMPARISON_AXES, RULE_OF_THUMB

### v8  id m3-v8  slug deepeval-eval  [AUTOMATED TEST VIDEO]

- Title: Evaluate RAG with DeepEval
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (retrieve, compare_sources, remote_retrieve, retrieve_local) to
  app_artifact_out (EvalCase, EvalReport, build_metrics, run_eval, EVAL_CASES). prev = 7.
- DoD declared files: medassist/rag/eval.py, tests/eval/cases.py, tests/eval/test_rag_deepeval.py
- DoD declared symbols: EvalCase, EvalReport, build_metrics, run_eval, EVAL_CASES
- Note: this is a MEASURED video. The DeepEval judge is stubbed in the unit layer (no live calls);
  the eval suite runs under tests/eval/.

### v9  id m3-v9  slug deepeval-tune  [AUTOMATED TEST VIDEO]

- Title: Tune RAG Hyperparameters with DeepEval
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (EvalCase, EvalReport, build_metrics, run_eval) to app_artifact_out
  (DEFAULT_GRID, DEFAULT_OBJECTIVE, CHOSEN_CONFIG, SweepResult, _grid_settings, sweep,
  set_chosen_config, get_chosen_config). prev = 8.
- DoD declared files: medassist/rag/tune.py, tests/unit/test_rag_tune.py
- DoD declared symbols: DEFAULT_GRID, DEFAULT_OBJECTIVE, CHOSEN_CONFIG, SweepResult, _grid_settings,
  sweep, set_chosen_config, get_chosen_config

### epilogue  id m3-epilogue  slug bedrock-kb

- Title: Secure Retrieval with Bedrock Knowledge Bases
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (the full Module 3 retrieval surface: retrieve, public_retrieve, get_index,
  set_index, remote_retrieve, build_index, search, Index, embed, get_settings, retrieval_source,
  DEFAULT_RETRIEVAL_SOURCE, graph.retrieve, retrieve_local, DEFAULT_TOOLS, build_agent, respond,
  app.demo) to app_artifact_out (same PLUS bedrock_retrieve, DEFAULT_KB_ID,
  MEDASSIST_BEDROCK_KB_ID). prev = 9. This is the LAST video (pass --last to slice_gate.py).
- DoD declared files: medassist/rag/bedrock_kb.py, tests/unit/test_rag_bedrock_kb.py
- DoD declared symbols: bedrock_retrieve, DEFAULT_KB_ID, MEDASSIST_BEDROCK_KB_ID
- Note: the retrieve tool can point at a Bedrock Knowledge Base over S3 (boto3 mocked in tests),
  selected by config, with no change to the graph, tools, memory, or guardrails.

## The build loop (the heart) 🔁

For each video K in the ordered list above, in order, the workflow does exactly this:

1. BUILD video K. Run `/build-video K` in BLANKET-GO inside the worktree
   `/Users/axelsirota/repos/chatbots-with-genai/wf/module_3`. `/build-video`:
   - Slices before/app and after/app for video K from `reference_app/module3` per the card diff
     (CARVE from the built reference app; do not retype). before/app[K] = after/app[K-1]
     byte-for-byte; after/app[K] = before/app[K] PLUS exactly this video's DoD delta. For v2 the
     genesis before/app is the finished Module 2 app (`reference_app/module2`).
   - Builds the concept notebook: the before notebook ships every teaching cell as a bare `# None`
     with runnable setup cells; the after notebook fills every `# None`, cell-for-cell parity with
     the before. (v1 is slides-only and has no notebook.)
   - If the card's sub_folders includes slides, `/build-video` MUST delegate to `/build-slides 3 K`
     (the offline Dometrain Reveal deck: vendored reveal, embedded diagram PNGs, NO CDN, NO live
     mermaid). before/slides only; there is never an after/slides.
   - Builds ONLY the card's sub_folders, never invents a sub-folder a video does not declare.

2. COMMIT video K on the module_3 branch:
   `git -C /Users/axelsirota/repos/chatbots-with-genai/wf/module_3 commit -m "build(m3 K): <slug>"`.
   The commit is the durable checkpoint: once video K is committed, it is never rebuilt.

3. AUDIT video K AGAINST ITS CARD. Two checks, deterministic first:
   - GATE 1 (deterministic, the drift-vs-card gate): run
     `slice_gate.py <repo> 3 K prevK --declared-files <DoD files> --declared-symbols <DoD symbols>
     --venv /Users/axelsirota/.venv/ai-global/bin/python3` (the epilogue also passes `--last`).
     PASS = exit 0 AND `problems == []`. Soft notes (a missing per-video ref snapshot, a
     slides-only genesis-continuity note) are NOT failures.
   - GATE 2 (teaching-layer check, only if Gate 1 passed): review the slice against the card + the
     DoD V-rows: app delta correct, notebook 4-beat arc with bare `# None` in before and filled in
     after with parity, slides present, AI-tells clean. This layer never judges equality or scope
     (those belong to Gate 1).

4. If video K MATCHES its card (both checks pass), CONTINUE to video K+1. If NOT, STOP at this
   video: do not advance. A broken video corrupts every later carry (before/app[K+1] copies
   after/app[K]), so the loop breaks here. The history up to the last good video is clean and
   committed; fix the video and resume from git.

5. Repeat until the LAST video (the epilogue). Then the module is done: run one module-level audit
   plus the DoD-increment reconcile (every per-video V-row satisfied, the Module 3 rollup M3-A
   through M3-K hold), and FINISH.

## The continuity rule

- before/app[K] == after/app[K-1], byte-for-byte (excluding runtime junk: __pycache__, .pyc,
  .deepeval, .pytest_cache, .ipynb_checkpoints, .DS_Store).
- Slides-only videos have no app (v1), so they carry nothing forward; the next app video is the
  genesis app and continuity holds vacuously (a soft note, not a failure).
- The build is SEQUENTIAL within the module precisely because of this carry: video K cannot start
  until video K-1 is committed. Parallelism is only BETWEEN modules (separate worktrees, one per
  module). Never parallelize videos inside a module.

## Resume rule

The last `build(m3 K): <slug>` commit on the module_3 branch is the resume point. On a restart, the
loop reads git, finds the last good committed video, and continues from the NEXT video. Never
rebuild a committed video. git is the source of truth, not any agent return value.
