# Module 4: Integration - SWARM PLAN (cards)

Emitted by /workflow-plan 4. Build-runner input (sequential MODULE mode: /build-module 4). One card +
one transition per video. Cards validated against the Module 4 DoD; load_wave: overlaps {}, problems [].
Per-video research lives at plans/module4/video_<K>.md (verified; see plans/module4/INDEX.md).

## Videos

| id          | card                                          | transition                                |
|-------------|-----------------------------------------------|-------------------------------------------|
| m4-v1       | plans/module_4/tasks/video_1.card.yaml        | plans/module_4/transitions/video_1.md     |
| m4-v2       | plans/module_4/tasks/video_2.card.yaml        | plans/module_4/transitions/video_2.md     |
| m4-v3       | plans/module_4/tasks/video_3.card.yaml        | plans/module_4/transitions/video_3.md     |
| m4-v4       | plans/module_4/tasks/video_4.card.yaml        | plans/module_4/transitions/video_4.md     |
| m4-v5       | plans/module_4/tasks/video_5.card.yaml        | plans/module_4/transitions/video_5.md     |
| m4-v6       | plans/module_4/tasks/video_6.card.yaml        | plans/module_4/transitions/video_6.md     |
| m4-v7       | plans/module_4/tasks/video_7.card.yaml        | plans/module_4/transitions/video_7.md     |
| m4-v8       | plans/module_4/tasks/video_8.card.yaml        | plans/module_4/transitions/video_8.md     |
| m4-v9       | plans/module_4/tasks/video_9.card.yaml        | plans/module_4/transitions/video_9.md     |
| m4-v10      | plans/module_4/tasks/video_10.card.yaml       | plans/module_4/transitions/video_10.md    |
| m4-v11      | plans/module_4/tasks/video_11.card.yaml       | plans/module_4/transitions/video_11.md    |
| m4-v12      | plans/module_4/tasks/video_12.card.yaml       | plans/module_4/transitions/video_12.md    |
| m4-epilogue | plans/module_4/tasks/video_epilogue.card.yaml | plans/module_4/transitions/video_epilogue.md |

merge_order (default = video order): m4-v1 .. m4-v12, m4-epilogue
overlaps: {}

## App-artifact continuity chain (salient new symbols per video)

```
v1  in  finished M3 symbols                       out same (NO APP DELTA, slides only)
v2  in  M3 app                                    out [build_medassist, run_medassist, respond]
v3  in  [build_medassist, run_medassist]          out [default_tools]
v4  in  [default_tools]                           out [agent_tools]
v5  in  [build_medassist, default_tools, build_agent] out [system_prompt, SYSTEM_PROMPT]
v6  in  [build_medassist, public_retrieve, web_search, SYSTEM_PROMPT] out [grounding_policy]
v7  in  [retrieve_local, public_retrieve, web_search] out [route_source, dispatch_retrieval]
v8  in  [remember, recall, run_medassist]         out [safe_to_remember, safe_remember]
v9  in  [run_medassist, check_input, check_output] out [run_medassist (guardrail-wrapped)]
v10 in  [run_medassist, trace]                    out [request_trace, get_trace_tree]
v11 in  [run_medassist, request_trace]            out [budget_guard, BudgetConfig]
v12 in  [run_medassist, budget_guard]             out [probes, run_scorecard]
ep  in  [build_medassist, run_medassist, default_tools] out same (Bedrock: bedrock_retrieve)
```

before/app of video K == after/app of video K-1 byte-for-byte, sliced from the BUILT
reference_app/module4 at each checkpoint.

## Run command

After GATE 2 approval: /build-module 4 (sequential MODULE mode - build -> codex review -> next;
before/app[K] carried from after/app[K-1]; per-video commit; final DoD-increment reconcile). Runs in
its own worktree, parallel-safe with other modules.
