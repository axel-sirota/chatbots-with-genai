# Module 3: Retrieval-Augmented Generation (RAG) - SWARM PLAN (cards)

Emitted by /workflow-plan 3. Build-runner input (sequential MODULE mode:
/workflow-execute plans/module_3, or /build-module 3). One card + one transition per video. Cards
validated against the Module 3 DoD; load_wave: overlaps {}, problems [].

The per-video RESEARCH plans live at plans/module3/video_<K>.md (verified; see plans/module3/INDEX.md).

## Videos

| id          | card                                          | transition                                |
|-------------|-----------------------------------------------|-------------------------------------------|
| m3-v1       | plans/module_3/tasks/video_1.card.yaml        | plans/module_3/transitions/video_1.md     |
| m3-v2       | plans/module_3/tasks/video_2.card.yaml        | plans/module_3/transitions/video_2.md     |
| m3-v3       | plans/module_3/tasks/video_3.card.yaml        | plans/module_3/transitions/video_3.md     |
| m3-v4       | plans/module_3/tasks/video_4.card.yaml        | plans/module_3/transitions/video_4.md     |
| m3-v5       | plans/module_3/tasks/video_5.card.yaml        | plans/module_3/transitions/video_5.md     |
| m3-v6       | plans/module_3/tasks/video_6.card.yaml        | plans/module_3/transitions/video_6.md     |
| m3-v7       | plans/module_3/tasks/video_7.card.yaml        | plans/module_3/transitions/video_7.md     |
| m3-v8       | plans/module_3/tasks/video_8.card.yaml        | plans/module_3/transitions/video_8.md     |
| m3-v9       | plans/module_3/tasks/video_9.card.yaml        | plans/module_3/transitions/video_9.md     |
| m3-epilogue | plans/module_3/tasks/video_epilogue.card.yaml | plans/module_3/transitions/video_epilogue.md |

merge_order (default = video order): m3-v1 .. m3-v9, m3-epilogue
overlaps: {}

## App-artifact continuity chain (salient new symbols per video)

```
v1  in  [finished M2: respond, build_medassist, retrieve, DEFAULT_TOOLS, SYSTEM_PROMPT]  out same (NO APP DELTA, slides only)
v2  in  M2 app                       out [embed, cosine_sim]                 (rag/embeddings.py)
v3  in  [embed, cosine_sim]          out [build_index, search, Index]        (rag/faiss_store.py)
v4  in  [build_index, search]        out [retrieve, DEFAULT_TOOLS]           (rag/retrieve.py; swaps keyword file_search)
v5  in  [retrieve]                   out [remote_retrieve, public_retrieve]  (rag/remote.py; Pinecone+Haystack)
v6  in  [public_retrieve, DEFAULT_TOOLS]  out [index_upload, retrieve_local] (rag/local_upload.py; Gradio upload)
v7  in  [retrieve, remote_retrieve, retrieve_local]  out [compare_sources]   (rag/compare.py)
v8  in  [retrieve, public_retrieve]  out [run_eval, EvalReport]              (rag/eval.py; DeepEval - automated)
v9  in  [run_eval, EvalReport]       out [sweep, CHOSEN_CONFIG]              (rag/tune.py; DeepEval - automated)
ep  in  [retrieve, run_eval]         out same (Bedrock KB, config-selected)  (rag/bedrock_kb.py)
```

before/app of video K == after/app of video K-1 byte-for-byte, sliced from the BUILT
reference_app/module3 at each checkpoint.

## Run command

After GATE 2 approval: /build-module 3 (drives /workflow-execute in MODULE mode - sequential,
build -> codex review -> next; before/app[K] carried from after/app[K-1]; per-video commit; final
DoD-increment reconcile). Runs in its own worktree, parallel-safe with other modules.
