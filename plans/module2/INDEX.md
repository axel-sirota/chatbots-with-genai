# Module 2: From Chatbot to Agent - INDEX

Research status index for Module 2. Owned by /run-research-module.
All 13 per-video research plans are written, verified, and merged to main.
Research focused on the TEACHING SLICE (slides + concept-notebook cell plan + diagrams + felt-pain),
because the Module 2 reference app is already BUILT and green (reference_app/module2/); the app-delta
in each plan is taken from that built code, not re-derived.

| id          | slug                  | research plan                     | research | verified | card  | build |
|-------------|-----------------------|-----------------------------------|----------|----------|-------|-------|
| m2-v1       | what-makes-an-agent   | plans/module2/video_1.md          | [x]      | [x]      | [x]   | [x]   |
| m2-v2       | pure-python-loop      | plans/module2/video_2.md          | [x]      | [x]      | [x]   | [ ]   |
| m2-v3       | web-search-tool       | plans/module2/video_3.md          | [x]      | [x]      | [x]   | [ ]   |
| m2-v4       | multi-tool-routing    | plans/module2/video_4.md          | [x]      | [x]      | [x]   | [ ]   |
| m2-v5       | langgraph-react-agent | plans/module2/video_5.md          | [x]      | [x]      | [x]   | [ ]   |
| m2-v6       | litellm-provider-swap | plans/module2/video_6.md          | [x]      | [x]      | [x]   | [ ]   |
| m2-v7       | mem0-memory           | plans/module2/video_7.md          | [x]      | [x]      | [x]   | [ ]   |
| m2-v8       | small-tools           | plans/module2/video_8.md          | [x]      | [x]      | [x]   | [ ]   |
| m2-v9       | guardrails            | plans/module2/video_9.md          | [x]      | [x]      | [x]   | [ ]   |
| m2-v10      | error-handling        | plans/module2/video_10.md         | [x]      | [x]      | [x]   | [ ]   |
| m2-v11      | observability         | plans/module2/video_11.md         | [x]      | [x]      | [x]   | [ ]   |
| m2-v12      | gradio-scorecard      | plans/module2/video_12.md         | [x]      | [x]      | [x]   | [ ]   |
| m2-epilogue | bedrock-agent         | plans/module2/video_epilogue.md   | [x]      | [x]      | [x]   | [ ]   |

## Continuity chain (from the DoD + the built app)

```
v1  in  [M1: chat, web_search, file_search, SYSTEM_PROMPT, messages helpers, app]   out same (NO APP DELTA)
v2  in  M1 app                                  out + agent/loop.py run_loop (hand loop, max_steps cap)
v3  in  run_loop                                out + tools/schemas.py tool_spec; loop dispatches web_search
v4  in  run_loop + tool_spec                    out + file_search tool; loop routes between two tools
v5  in  two-tool hand loop                      out + agent/graph.py build_agent/run_agent (LangGraph)
v6  in  graph + openai-direct chat()            out chat() routed through litellm.completion (config string)
v7  in  litellm-backed graph + messages list    out + memory/mem0_store.py remember/recall (alongside list)
v8  in  agent + memory                          out + tools/utilities.py calculator/now/bmi (graph tools)
v9  in  agent                                   out + guardrails/policy.py check_input/check_output
v10 in  agent                                   out + agent/hardening.py safe_tool/with_retries + cap
v11 in  agent                                   out + observability/trace.py trace (spans)
v12 in  all of the above                        out app.respond -> guardrails + graph agent; eval/scorecard
ep  in  full Module 2 agent                     out same agent on Bedrock (config-only LiteLLM swap)
```

## Build note

The reference app (reference_app/module2/) is already built and green (M2-A..M2-J ticked). These
research plans drive the COURSE before/after slicing (/build-module 2), which carves each video's
before/app and after/app from the built reference app as checkpoints. The plans' app-delta sections
match the built code by exact symbol name.

## Swarm note (how this research ran)

13 videos researched in 13 isolated HEAD-based worktrees (worktree.sh), agents create+commit only
(never delete). The swarm hit transient API-overload / structured-output failures on a few videos;
those were retried, and v5 + v7 (which kept failing in the swarm) were written directly from the
built app by the orchestrator. All 13 plans then merged (disjoint files) to main and the worktrees
torn down.

## Next step

Cards (GATE 2): /workflow-plan 2 reads these verified plans and emits the per-video cards +
transitions into plans/module_2/. After you approve the cards, /build-module 2 slices the course
before/after videos FROM the built reference app.
