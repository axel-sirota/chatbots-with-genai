# Module 2 Video 1: What Makes Something an Agent - Build Plan

> Title (recording): "What Makes Something an Agent"
> Slug: what-makes-an-agent
> sub_folders: [slides]   (slides only; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Module 1, MedAssist is a Gradio chatbot with a persona and simple memory. As code it
is: `chat(messages)` (the OpenAI call layer), `web_search(query)` and `file_search(query, k)` (two
plain helper functions), `SYSTEM_PROMPT` plus `new_conversation()` / `add_user()` / `add_assistant()`
(the messages-list memory), and `app.py` with `respond(message, history)` driving the Gradio window.
Crucially, in Module 1 those two tool functions are called DIRECTLY by our code: WE decide when to
run `web_search`, the model never does.

This video is the opening concept slide of Module 2. It writes no code. Its single job is to install
one mental model: a chatbot is the same model answering ONE turn and stopping; an AGENT is that same
model placed inside a LOOP, free to decide it needs to act (call a tool), look at the result, and
keep going until the task is done. That one shift, the model deciding to call `web_search` /
`file_search` itself inside a loop rather than us calling them by hand, is the whole module.

The key insight the learner leaves with: an agent is not a different kind of model, it is the same
model wrapped in a reason-act-observe loop with a stop condition. Everything Module 2 builds (the
hand-rolled loop, tools, LangGraph, LiteLLM, mem0, guardrails, error handling, observability) is a
refinement of that one loop. The learner should FEEL the gap first: a single call cannot decide to
look up the latest treatment and then synthesize an answer; it answers once and stops.

**Coordination with Video 0 / Module 1 (continuity)**: This is the first video of Module 2. Module
2's app dir began as a byte-for-byte copy of the finished Module 1 app, so `before/app` of this video
equals the finished Module 1 `after/app`. This video adds no code, so `after/app` equals `before/app`
equals the finished Module 1 app. The continuity gate is satisfied: `app_artifact_in` equals the
finished Module 1 symbols and `app_artifact_out` is identical (no delta).

**Coordination with Video 2 (pure-python-loop)**: This video hands forward only the mental model and
the vocabulary, not code. Video 2 writes the first real Module 2 code, `medassist/agent/loop.py` with
`run_loop(user_message, max_steps=...)`, the hand-rolled reason-act-observe loop with a max-steps cap.
Nothing here is a dependency Video 2 imports; the loop diagram authored here is the reference image
the instructor calls back to when building `run_loop`.

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs nothing. It
  is a presented slide deck. No Colab, no installs, no keys, no live coding.
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM from Module 2 on so the
  provider is swappable. Named on the closing roadmap slide only; not called in this video.
- **Library choices**: none installed or imported this video. The closing roadmap NAMES the Module 2
  stack so the learner hears the vocabulary once: a hand-rolled loop, then LangGraph
  (`create_react_agent`), LiteLLM (provider swap by model string), mem0 (persistent memory),
  guardrails, retries, and observability.
- **Dataset / source choices**: none loaded. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is the thing
  `file_search` already reads; named only when explaining what the agent will be able to reach.
- **App artifact**: carried IN = the finished Module 1 symbols [`chat`, `web_search`, `file_search`,
  `SYSTEM_PROMPT`, `new_conversation`, `add_user`, `add_assistant`, `app.py` `respond`];
  produced OUT = IDENTICAL (no app delta; this is a concept slide).
- **Diagram index** (one concept, one diagram):
  - Diagram slug: `chatbot_vs_agent_loop.mmd`
  - Diagram path: `plans/module2/video_1/diagrams/chatbot_vs_agent_loop.mmd`
  - Description: A single side-by-side Mermaid diagram contrasting a chatbot and an agent. LEFT
    (chatbot, one call): user message -> model -> answer -> STOP. A straight line, one pass, no
    branches. RIGHT (agent, the loop): user message -> model reasons -> "need to act?" decision; if
    YES, act (call a tool such as `web_search` / `file_search`) -> observe the result -> feed it back
    -> loop to the model again; if NO, emit the final answer and stop. A guard box on the loop reads
    "max steps cap" so it cannot run forever, and the stop node is labeled "done condition". A small
    caption under the right side notes "with no tools wired in yet, the loop can only talk to itself,
    that is what Video 2 builds, then Video 3 gives it hands". The diagram is the single teaching
    device of the video and is rendered to PNG for the recording.

## App Delta

This video has NO `app` sub-folder change. It is the slides-only concept opener for the module. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an
omission.

What `before/app/` already contains (== finished Module 1 `after/app/`, byte-for-byte):
- `medassist/llm/client.py` `chat(messages: list[dict]) -> str` (the OpenAI call layer).
- `medassist/tools/web_search.py` `web_search(query) -> list[dict]` (serper.dev; called directly).
- `medassist/tools/file_search.py` `file_search(query, k=5) -> list[dict]` and `build_index(...)`
  (FAISS over the MedQA corpus; called directly).
- `medassist/memory/conversation.py` `SYSTEM_PROMPT`, `new_conversation()`, `add_user()`,
  `add_assistant()` (the messages-list memory + persona).
- `medassist/app.py` `respond(message, history)` and the Gradio `demo` (the running UI).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished Module 1 app. The Module 2 code
  artifact chain begins in Video 2 with `medassist/agent/loop.py` `run_loop(...)`.

- **app_artifact_in** = [`chat`, `web_search`, `file_search`, `SYSTEM_PROMPT`, `new_conversation`,
  `add_user`, `add_assistant`, `app.py` `respond`] (the finished Module 1 app, copied in).
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; concept slide only).

(This is the demo/slide-only case named in CLAUDE.md: a slides-only concept video has only
`before/slides/`. sub_folders = [slides]. No notebook, so the 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_2/video_1/before/slides/`), presented on camera, not filled in.
There is no after/slides. One concept ("a chatbot is one call, an agent is a loop"), taught with the
one side-by-side diagram. The deck is short (~11 slides) because it is a concept opener: it frames
the problem, delivers the one diagram, and maps the module. Full slide content, slide by slide, is
below (this is the descriptive content `/build-video` turns into the HTML deck; do not re-outline,
build these slides).

### Slide 1 - Title and hook
- Title: "What Makes Something an Agent"
- Body: "We finished Module 1 with a real chatbot. It answers a question, then it stops and waits for
  the next one. In this module we turn it into an AGENT. Before we write a line of agent code, let us
  be precise about what that word actually means, because most of the confusion around agents is just
  a fuzzy definition."
- Visual: the MedAssist Gradio window from Module 1 answering one question, then idle. No diagram.

### Slide 2 - Where we are on the journey
- Title: "From a chatbot to an agent"
- Body (two short lines):
  - "Module 1: a chatbot that remembers the conversation, with two helper functions, web_search and
    file_search, that WE call by hand in our code."
  - "Module 2: the model decides for itself when to call those functions, and keeps going until the
    job is done."
- Visual: a two-box before/after strip (chatbot box -> agent box). No new diagram (callback only).

### Slide 3 - The problem, felt: one question, one answer, stop
- Title: "A chatbot answers once and stops"
- Body: "Ask MedAssist for the latest treatment guidance for a condition. To answer well it would
  need to search the web first, read what it found, and then write the answer. A single model call
  cannot do that. It answers in one pass from what it already knows, which may be out of date, and
  then it stops. It has no way to say to itself, I should look this up first."
- Visual: a single-pass strip (question -> model -> answer -> stop), with a red note "no chance to
  act in between". No diagram yet (the diagram is Slide 6).
- On-camera note: keep this concrete and felt. The point is the learner recognizes the gap from the
  Module 1 demo, where WE had to decide to call web_search.

### Slide 4 - The problem, felt: multi-step questions
- Title: "Some questions need more than one step"
- Body: "Now imagine a question that needs a calculation, then a lookup, then a careful answer. A
  human would do those steps one at a time, checking each result before the next. A one-shot call has
  to do it all in a single breath, with no chance to look at an intermediate result and adjust. That
  is exactly where one call falls short and a loop wins."
- Visual: a short list of the implied steps (look up, then reason, then answer) shown as a chain a
  single call cannot walk. No diagram.

### Slide 5 - The definition
- Title: "An agent is a model in a loop"
- Body (the core line, stated plainly): "An agent is the same model, placed inside a loop. Each time
  around, it reasons about what to do, optionally takes an action such as calling a tool, observes
  the result, and decides whether it is done. It keeps going until the task is finished or it hits a
  safety cap. That is the whole idea. Reason, act, observe, repeat."
- Body (second line): "Anthropic put it simply: agents are language models autonomously using tools
  in a loop. A chatbot is one call. An agent is a loop until done."
- Visual: the three words reason, act, observe arranged in a small cycle. No full diagram yet.
- On-camera note: this is the sentence the whole module hangs on; say it slowly.

### Slide 6 - The one diagram: chatbot vs agent
- Title: "One call versus a loop"
- Body: "Here is the difference in one picture. On the left, the chatbot: one call, one answer, stop.
  On the right, the agent: the model reasons, decides whether it needs to act, acts if so, observes
  the result, and loops back, until a done condition or a max-steps cap. The cap matters: without it,
  a confused agent could loop forever and quietly burn money."
- Visual: THE diagram of this video.
  - `<!-- DIAGRAM: chatbot_vs_agent_loop -->`
  - [View diagram](video_1/diagrams/chatbot_vs_agent_loop.mmd)
  - This is the primary teaching device of the video. Side-by-side: left straight-line chatbot, right
    the reason-act-observe loop with a "need to act?" decision, an act node that calls a tool, an
    observe node, a loop-back edge, a "done condition" stop, and a "max steps cap" guard. Full
    description in the Diagram index above.

### Slide 7 - A loop with no tools just talks to itself
- Title: "A loop alone is not enough, it needs hands"
- Body: "An important subtlety: a loop with no tools wired in can only talk to itself. It reasons,
  produces text, reads its own text, reasons again. Useful for thinking out loud, but it still cannot
  reach the web or your files. That is why Module 2 builds the loop FIRST, in plain Python, so you see
  the mechanic with nothing hidden, and only then gives it hands by exposing web_search and
  file_search as tools."
- Visual: the right side of the loop with the act node greyed out and labeled "no tools yet". No new
  diagram.

### Slide 8 - Why build it by hand first
- Title: "We build the loop by hand before we reach for a framework"
- Body: "We could start with a framework. We will not, not yet. Building the loop in plain Python
  first means nothing is magic: you will see exactly how the model is asked, how a tool call is
  detected, how the result is fed back. Once that is concrete, switching to LangGraph later is a
  relief, not a mystery. Start simple, add machinery only when the simple version starts to hurt."
- Visual: a small "hand-rolled loop -> LangGraph" arrow. No new diagram.
- On-camera note: this is the Anthropic guidance, start with the simplest thing that works.

### Slide 9 - The road for this module
- Title: "What we will build, one felt problem at a time"
- Body (a compact ordered list, each item is the gap then the fix):
  - "The loop itself, in pure Python (Video 2)."
  - "Give it hands: the web_search tool, then a second tool and letting it choose (Videos 3 to 4)."
  - "The hand loop gets clunky, so we move to LangGraph (Video 5)."
  - "Swap the model with one line using LiteLLM (Video 6)."
  - "Real memory across sessions with mem0 (Video 7), plus a few small tools (Video 8)."
  - "Make it safe and solid: guardrails that refuse to diagnose, error handling and retries, an
    iteration cap, and observability (Videos 9 to 11)."
  - "Run the whole agent in the same Gradio window and score it against the Module 1 chatbot
    (Video 12)."
- Visual: the module roadmap as a left-to-right strip, "you are here" on the first node. No new
  diagram (a labeled strip, not the loop diagram).

### Slide 10 - Why this matters for a medical assistant
- Title: "An agent that stays in its lane"
- Body: "For a medical assistant the stakes are higher, so the loop is not enough on its own. Later in
  this module we add guardrails so the agent refuses to diagnose and resists being talked out of its
  scope, and we add observability so every step, tool call, and cost can be inspected and audited.
  Powerful and careful, both."
- Visual: a small shield icon over the loop. No new diagram.
- On-camera note: frame MedAssist as informational, not diagnostic, the whole way through.

### Slide 11 - Where we go next
- Title: "Next: build the loop in pure Python"
- Body: "Enough definition. In the next video we build the agent loop by hand, a plain while loop
  that calls the model, feeds its output back, and stops at a done condition or a max-steps cap, with
  no tools yet. That is the seed everything else in this module grows from."
- Visual: the loop diagram with the "you are here" marker on the loop and an arrow to "Video 2:
  pure Python loop". No new diagram.

## Deliverables

- **Before slides (HTML deck)**: `module_2/video_1/before/slides/` (the ~11-slide concept deck above;
  before side only, no after/slides)
- **Loop diagram**: `plans/module2/video_1/diagrams/chatbot_vs_agent_loop.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-only concept video; the app is unchanged from finished Module 1.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 2: hook, where we are on the journey | 3 min | Slides (presented) |
| Slides 3 to 4: the problem felt (one-shot stops; multi-step) | 4 min | Slides (presented) |
| Slides 5 to 7: the definition, the one diagram, the no-tools subtlety | 6 min | Slide + diagram |
| Slides 8 to 9: build-by-hand-first, the module roadmap | 3 min | Slides (presented) |
| Slides 10 to 11: medical framing, bridge to Video 2 | 2 min | Slides (presented) |
| **Total** | **~18 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only concept video: sub_folders = [slides]. There is no concept
notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no cells, no `# None`
teaching cells, and no 4-beat concept arc in notebook form. The single teaching device is the
chatbot-vs-agent loop diagram presented on Slide 6, indexed in the Context section as
`chatbot_vs_agent_loop.mmd`. The 4-beat arc, the bare `# None` rule, and Beat 4 app-continuity all
apply only when `notebooks` is a declared sub-folder, which it is not here. The next Module 2 video
that ships code is Video 2 (pure-python-loop); the first concept notebook arrives with that build.

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: define an agent as a model in a reason-act-observe
      loop and set up the whole module (slides-only concept video).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (slides-only concept video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out == the finished
      Module 1 symbols (no delta), with the reason (concept slide; Module 2 code starts in Video 2).
- [ ] before/app == prior after/app continuity recorded: Module 2 app dir is a byte-for-byte copy of
      the finished Module 1 app; this video changes nothing, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (11 slides), not just an outline.
- [ ] Exactly one diagram, indexed in Context with all three fields (slug, path, description):
      chatbot_vs_agent_loop.mmd at plans/module2/video_1/diagrams/chatbot_vs_agent_loop.mmd.
- [ ] The one `<!-- DIAGRAM: chatbot_vs_agent_loop -->` placeholder on Slide 6 matches the one
      diagram-index entry (1 placeholder, 1 indexed diagram).
- [ ] Diagram contrasts a single chatbot call (one pass, stop) with the agent loop (reason, act,
      observe, done condition, max-steps cap), and notes a loop with no tools talks to itself.
- [ ] Problem-first framing present: the one-shot chatbot cannot search-then-synthesize (latest
      treatment) and cannot walk a multi-step question; the gap is felt before the definition.
- [ ] The agent definition stated plainly and cited (Anthropic: LLMs autonomously using tools in a
      loop; chatbot = one call, agent = loop until done; ReAct reason-act-observe).
- [ ] Roadmap slide names the Module 2 build order (hand loop -> tools -> LangGraph -> LiteLLM ->
      mem0 -> small tools -> guardrails -> errors/retries/cap -> observability -> Gradio scorecard).
- [ ] Module 1 symbols named by exact name where referenced (web_search, file_search, called
      directly today; the model will decide to call them in Module 2).
- [ ] Medical scope framed as informational, not diagnostic; guardrails (refuse to diagnose) and
      observability named as where the module goes.
- [ ] Stack named matches the manifest (OpenAI gpt-4o-mini via LiteLLM, LangGraph create_react_agent,
      mem0, guardrails, retries, observability); no SageMaker / get_execution_role on the main track.
- [ ] No branding (no Datatrainers / Pluralsight / external training-company names).
- [ ] Recording timing reasonable for one video (~18 min, within 20 to 40 for a concept opener).
- [ ] Wrap-up bridges to Video 2 (build the loop in pure Python, run_loop with a max-steps cap).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://www.anthropic.com/research/building-effective-agents - Anthropic defines agents as
   "LLMs autonomously using tools in a loop" and draws the augmented-LLM vs workflow vs agent
   distinction (workflows have control flow in code; agents put the LLM in charge of control flow).
   Their guidance is to start simple and add agentic complexity only when simpler solutions fall
   short. This is the definition and the build-by-hand-first framing on Slides 5 and 8.
2. https://arxiv.org/abs/2210.03629 - ReAct (Yao et al., ICLR 2023) interleaves reasoning traces and
   actions so the model can induce and update a plan while acting on external sources; this is the
   canonical Thought-Action-Observation loop the Slide 6 diagram depicts and underpins LangChain /
   LangGraph agents.
3. https://docs.litellm.ai/docs/providers - LiteLLM selects a provider by a model-string prefix
   (openai/, anthropic/, bedrock/) and offers drop-in OpenAI compatibility, so swapping the model is
   a one-line change. Named on the roadmap (Slide 9) as the Video 6 capability.
4. https://github.com/mem0ai/mem0 - mem0 exposes a Memory class with add() and search() scoped by
   user_id for persistent, summarized agent memory across turns and sessions. Named on the roadmap
   (Slide 9) as the Video 7 capability.
5. https://openai.com/index/new-tools-for-building-agents/ - OpenAI describes the built-in agent loop
   that handles tool invocation, sends results back to the model, and continues until the task is
   complete, matching the chatbot = one call vs agent = loop until done framing on Slides 5 and 6.
6. https://www.arthur.ai/blog/best-practices-for-building-agents-guardrails - production agents use
   pre-LLM and post-LLM guardrails (input checks, output validation) and bounded retries; for a
   medical assistant, refusal behavior and escalation are core, justifying the Slide 10 framing that
   the module adds guardrails (refuse to diagnose) and observability.
