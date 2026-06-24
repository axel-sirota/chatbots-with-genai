# Module 2: From Chatbot to Agent - SWARM PLAN (cards)

Emitted by /workflow-plan 2. This is the build-swarm input the runner consumes
(/workflow-execute plans/module_2). One card + one transition per video. All 13 videos are ONE
parallel wave: each owns disjoint files, so overlaps is {} and the merge is a trivial union.

The per-video RESEARCH plans live at plans/module2/video_<K>.md (verified; see plans/module2/INDEX.md).
The cards are validated against the Module 2 DoD (reference_app/module2/plans/DEFINITION_OF_DONE_module2.md).

## Videos

| id          | card                                          | transition                                |
|-------------|-----------------------------------------------|-------------------------------------------|
| m2-v1       | plans/module_2/tasks/video_1.card.yaml        | plans/module_2/transitions/video_1.md     |
| m2-v2       | plans/module_2/tasks/video_2.card.yaml        | plans/module_2/transitions/video_2.md     |
| m2-v3       | plans/module_2/tasks/video_3.card.yaml        | plans/module_2/transitions/video_3.md     |
| m2-v4       | plans/module_2/tasks/video_4.card.yaml        | plans/module_2/transitions/video_4.md     |
| m2-v5       | plans/module_2/tasks/video_5.card.yaml        | plans/module_2/transitions/video_5.md     |
| m2-v6       | plans/module_2/tasks/video_6.card.yaml        | plans/module_2/transitions/video_6.md     |
| m2-v7       | plans/module_2/tasks/video_7.card.yaml        | plans/module_2/transitions/video_7.md     |
| m2-v8       | plans/module_2/tasks/video_8.card.yaml        | plans/module_2/transitions/video_8.md     |
| m2-v9       | plans/module_2/tasks/video_9.card.yaml        | plans/module_2/transitions/video_9.md     |
| m2-v10      | plans/module_2/tasks/video_10.card.yaml       | plans/module_2/transitions/video_10.md    |
| m2-v11      | plans/module_2/tasks/video_11.card.yaml       | plans/module_2/transitions/video_11.md    |
| m2-v12      | plans/module_2/tasks/video_12.card.yaml       | plans/module_2/transitions/video_12.md    |
| m2-epilogue | plans/module_2/tasks/video_epilogue.card.yaml | plans/module_2/transitions/video_epilogue.md |

merge_order (default = video order): m2-v1, m2-v2, ... m2-v12, m2-epilogue
overlaps: {}

## App-artifact continuity chain (cards mirror it)

```
v1  in  [chat, web_search, file_search, SYSTEM_PROMPT, respond]   out same (NO APP DELTA, slides only)
v2  in  [chat, SYSTEM_PROMPT, messages helpers]                   out [run_loop]
v3  in  [run_loop]                                                out [run_loop, tool_spec, chat_with_tools]
v4  in  [run_loop, tool_spec, chat_with_tools]                    out [run_loop, TOOLS, _run_tool]
v5  in  [run_loop, TOOLS, _run_tool]                              out [build_agent, run_agent, DEFAULT_TOOLS]
v6  in  [build_agent, run_agent, chat]                            out [chat, get_settings]
v7  in  [build_agent, run_agent, get_settings]                    out [remember, recall]
v8  in  [build_agent, DEFAULT_TOOLS, remember, recall]            out [calculator, now, bmi, DEFAULT_TOOLS]
v9  in  [build_agent, run_agent]                                  out [check_input, check_output]
v10 in  [run_loop, _run_tool, check_input, check_output]          out [safe_tool, with_retries]
v11 in  [build_agent, run_agent, safe_tool, with_retries]         out [trace, get_traces, reset_traces]
v12 in  [run_agent, check_input, check_output, trace]             out [respond, score, PROBES]
ep  in  [respond, run_agent, get_settings]                        out same (Bedrock, config-only swap)
```

Note: before/app of video K == after/app of video K-1 byte-for-byte, sliced from the BUILT
reference_app/module2/ at each checkpoint. The names above are the salient new symbols per video
(each after/app is a full runnable package, not just these symbols).

## Run command

After GATE 2 approval: /workflow-execute plans/module_2  (or /build-module 2, which drives it).
The runner slices each course before/after video FROM the built reference_app/module2/.
