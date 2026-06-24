# Module 2 Video 2: Build the Agent as a Pure Python Loop - Build Plan

sub_folders: [app, notebooks, slides]
slug: pure-python-loop

## Context

MedAssist today is a Module 1 Gradio chatbot. It answers ONE turn and stops. Its whole brain is a
single function call: `client.chat(messages)` sends the running messages list to the model and
returns one reply string. Memory is the `conversation` messages list seeded with `SYSTEM_PROMPT`
(the informational-not-diagnostic persona). It also has two standalone functions, `web_search` and
`file_search`, but nothing calls them on the model's behalf yet.

This video flips the chatbot into an AGENT by adding the one thing that separates the two: a loop.
We place the same model inside a plain Python `for` loop that keeps calling it, feeds its own output
back in, and keeps going until the model signals it is done OR we hit a hard step cap. With no tools
yet the model can only talk to itself, which makes the next video's problem (it needs hands) obvious.

The key insight the learner leaves with: an agent is not a new kind of model. It is the same model
placed in a loop, with the STOP decision enforced in our code, not trusted to the prompt. "Chatbots
talk, agents act, and the difference is one while loop."

**Coordination with Video 1**: Video 1 is the slides-only concept video "What Makes Something an
Agent" with no app delta. So `before/app` of this video equals the finished Module 1 app
byte-for-byte (the same app Video 1 starts and ends with). `app_artifact_in` of this video equals
`app_artifact_out` of Video 1, which is the unchanged Module 1 app.

**Coordination with Video 3**: This video hands forward `medassist/agent/loop.py` with a working
`run_loop()`. Video 3 (web-search-tool) gives that loop HANDS: it adds `tools/schemas.py`
`tool_spec()`, upgrades the model call to `client.chat_with_tools()`, detects a tool call for
`web_search`, runs it, and feeds the result back. The bare `run_loop` built here is the exact spine
Video 3 extends.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work).
- **LLM**: OpenAI gpt-4o-mini. In THIS video the model call is still Module 1's OpenAI-direct
  `client.chat()`. LiteLLM does not arrive until Video 6, so the notebook setup uses the `openai`
  SDK plus `getpass` for the key. Do not introduce litellm in this video.
- **Library choices**: `openai` (current 1.x SDK) only. No new heavyweight libraries this video
  (no langgraph, no litellm, no faiss yet).
- **Dataset / source choices**: none new. The loop reasons in plain language with no retrieval yet;
  the medical corpus under repo-root `assets/` is not touched here.
- **App artifact**: carried IN = `client.chat`, `conversation.new_conversation`,
  `conversation.add_user`, `conversation.add_assistant`, `conversation.SYSTEM_PROMPT` (all Module 1,
  by exact name). Produced OUT = the new package `medassist/agent/` with `medassist/agent/loop.py`
  exposing `run_loop(user_message, max_steps=...)` and `DEFAULT_MAX_STEPS`.
- **Diagram index**:
  - Diagram slug: `single-call-vs-loop.mmd`
  - Diagram path: `plans/module2/video_2/diagrams/single-call-vs-loop.mmd`
  - Description: side-by-side comparison. LEFT: a single chatbot call (user message -> one model
    call -> one reply -> stop). RIGHT: the looping agent (user message -> model call -> append reply
    -> check done or step cap -> loop back to model call). The visual punchline is that the only
    structural difference is the loop arrow.
  - Diagram slug: `reason-act-observe-loop.mmd`
  - Diagram path: `plans/module2/video_2/diagrams/reason-act-observe-loop.mmd`
  - Description: the reason-act-observe loop for a tool-less agent. Nodes: start -> model call
    (reason) -> append assistant reply to messages -> decision diamond "model said it is done?".
    On yes -> return final answer. On no -> "step < max_steps?" guard. Within budget loops back to
    the model call; over budget exits with the last reply. The max_steps guard is drawn in a bold
    color to show it is the hard, code-enforced termination guarantee (not a prompt instruction).

## App Delta

What `before/app/` already contains (== Video 1 `after/app/` == finished Module 1 app,
byte-for-byte):
- `medassist/llm/client.py` -> `chat(messages) -> str` (Module 1 OpenAI-direct call).
- `medassist/memory/conversation.py` -> `SYSTEM_PROMPT`, `new_conversation()`, `add_user()`,
  `add_assistant()`.
- `medassist/tools/web_search.py` -> `web_search(query)` and
  `medassist/tools/file_search.py` -> `file_search(query)` (standalone, not yet agent tools).
- `medassist/config.py` -> `get_settings()`, `medassist/app.py` (the Gradio chat UI).

What `after/app/` must add this video:
- NEW package `medassist/agent/` with `medassist/agent/__init__.py`.
- NEW module `medassist/agent/loop.py` exposing:
  - `DEFAULT_MAX_STEPS = 6` (a small, hard cap; ReAct itself uses a 5-7 step ceiling).
  - `run_loop(user_message: str, max_steps: int = DEFAULT_MAX_STEPS) -> str`. It seeds a fresh
    conversation with `conversation.new_conversation()`, appends the user turn with
    `conversation.add_user()`, then loops up to `max_steps` times. Each step calls the model via
    `client.chat(messages)` (Module 1 function, by exact name), appends the reply with
    `conversation.add_assistant()`, and decides whether the model is done. With no tools yet, a
    plain text reply is treated as the final answer and the loop returns it; the `for _ in
    range(max_steps)` guarantees termination even if a stop is never reached, returning the last
    reply at the cap.
- No tools are wired in this video (TOOLS dispatch, `tool_spec`, and `chat_with_tools` all arrive
  in Video 3). `app.py` is NOT repointed at the agent yet (that is Video 12); the Gradio UI keeps
  driving the Module 1 `chat()` so the app still runs unchanged for the learner.

Beat 4 builds `run_loop` on the Module 1 artifacts by exact name: `client.chat`,
`conversation.new_conversation`, `conversation.add_user`, `conversation.add_assistant`.

app_artifact_in: `client.chat`, `conversation.new_conversation`, `conversation.add_user`,
`conversation.add_assistant`, `conversation.SYSTEM_PROMPT`
app_artifact_out: `medassist.agent.loop.run_loop`, `medassist.agent.loop.DEFAULT_MAX_STEPS`, the
`medassist/agent/` package

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(the agent loop):
- Slide 1: Title hook - "Build the Agent as a Pure Python Loop." Subtitle: chatbots talk, agents act.
- Slide 2: The problem felt - our chatbot answers one turn and stops. It cannot take a step, look at
  the result, and keep going. Show the single-call shape.
- Slide 3: The concept - an agent is the SAME model placed in a loop (reason, act, observe, repeat),
  formalized by the ReAct pattern (Yao et al. 2022). Present `single-call-vs-loop.mmd`.
- Slide 4: The danger - a loop with no brakes runs forever. Cite the real $47,000, 11-day runaway
  agent loop. The cure is a hard step cap enforced in code, not in the prompt. Present
  `reason-act-observe-loop.mmd` with the max_steps guard highlighted.
- Slide 5: Bridge into the build - we add `medassist/agent/loop.py` with `run_loop`, reusing the
  Module 1 `chat()` and the `conversation` helpers. With no tools yet it can only talk to itself,
  which sets up Video 3 (give the agent hands).

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_2/before/notebooks/pure_python_loop.ipynb`
- **After notebook (solved)**:    `module_2/video_2/after/notebooks/pure_python_loop.ipynb`
- **Before app (full copy)**:     `module_2/video_2/before/app/`  (== Video 1 after/app == finished M1 app)
- **After app (full copy)**:      `module_2/video_2/after/app/`   (adds medassist/agent/loop.py)
- **Before slides (HTML deck)**:  `module_2/video_2/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - one call stops | 4 min | Problem markdown + naive single-call demo (runnable) |
| Section 2: The agent loop diagram | 4 min | Diagram (primary teaching device) |
| Section 3: Isolated loop demo | 8 min | Beat 3, live-fill # None |
| Section 4: App build - run_loop in medassist.agent.loop | 10 min | Beat 4, live-fill # None |
| Section 5: Wrap-up and bridge to Video 3 | 3 min | Markdown |
| **Total** | **~32 min** | |
