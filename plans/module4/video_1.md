# Module 4 Video 1: From Parts to a System - Build Plan

> Title (recording): "From Parts to a System"
> Slug: parts-to-system
> sub_folders: [slides]   (slides only; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Module 3, MedAssist is a real agent with a real retrieval brain, but its capabilities
live as scattered, separately-built parts. As code, the inherited finished Module 3 app exposes:
`agent/graph.py` `build_agent()` / `run_agent()` (the LangGraph react agent the model drives),
`tools/web_search.py` `web_search()`, `tools/file_search.py` `file_search()`, `tools/utilities.py`
(`calculator`, `now`, `bmi`), `tools/schemas.py` `tool_spec()`, the RAG sources `rag/retrieve.py`
`retrieve()` (local public index), `rag/remote.py` `remote_retrieve()` (Pinecone + Haystack), and
`rag/local_upload.py` `retrieve_local()` (the user's private uploaded files), the memory layer
`memory/conversation.py` `SYSTEM_PROMPT` plus the raw messages list and `memory/mem0_store.py`,
the safety layer `guardrails/policy.py` `check_input()` / `check_output()`, the
`observability/trace.py` `trace()` hook, `llm/client.py` `chat()` routed through LiteLLM, and
`app.py` `respond()` driving the same Gradio window the course has used since Module 1.

In the COURSE NARRATIVE, every one of those parts was built and proven IN ISOLATION, in its own
notebook or script: the agent loop in one place, the tools in another, the two RAG paths each in
their own experiment, memory and guardrails and tracing each demonstrated alone. They have never all
run together as one program. That is the gap this module closes.

This video is the opening concept slide of Module 4, the INTEGRATION module. It writes no code. Its
single job is to install one mental model: the hard part is no longer any single piece, it is making
the pieces COOPERATE inside ONE codebase instead of a pile of notebooks. New problems appear the
moment everything runs together, problems that simply do not exist when each part runs alone:

- with MANY tools on one agent, the model picks the wrong one (web-searches when it should retrieve);
- a single coherent SYSTEM PROMPT must replace the scattered instruction fragments each module added;
- with three retrieval sources (local private, remote public, web) the agent must ROUTE correctly;
- a GROUNDING and CITATION policy must decide retrieve-first, web-fallback, then refuse;
- MEMORY must keep useful preferences but never silently store PII pulled from private files;
- GUARDRAILS must wrap the WHOLE flow, not one path, whichever tools fire in between;
- ONE end-to-end TRACE must tell the story of a request across routing, retrieval, memory, model;
- a COST and LATENCY budget must cap a system that can now make many calls per question.

The key insight the learner leaves with: integration is its own engineering discipline. A pile of
working parts is not a working system; the system-level problems (selection, routing, one prompt,
grounding, PII-safe memory, whole-flow guardrails, one trace, a budget) only become visible once the
parts are wired into ONE entry point, and Module 4 is the work of solving them so MedAssist becomes
the single coherent product promised in the very first demo of the course.

The learner should FEEL the gap first: the parts all "work" on their own, yet there is no single
program you can point at and call MedAssist. Ask "where does a question actually go?" and the honest
Module 3 answer is "it depends which notebook you run." Module 4 gives one answer: it goes through
`build_medassist()`.

**Coordination with Module 3 (continuity)**: This is the first video of Module 4. Module 4's app dir
began as a byte-for-byte copy of the finished Module 3 app, so `before/app` of this video equals the
finished Module 3 `after/app`. This video adds no code, so `after/app` equals `before/app` equals the
finished Module 3 app. The continuity gate is satisfied: `app_artifact_in` equals the finished
Module 3 symbols and `app_artifact_out` is identical (no delta). This matches DoD row V1.0
("No app delta. before/app == after/app == the finished Module 3 app. No code, no test.").

**Coordination with Video 2 (one-project-one-agent)**: This video hands forward only the mental model
and the integration vocabulary, not code. Video 2 writes the first real Module 4 code,
`medassist/agent/medassist.py` with `build_medassist()`, the ONE entry point where tools, memory, and
guardrails are wired together, and rewires `app.py` `respond()` to drive it. Nothing here is a
dependency Video 2 imports; the two diagrams authored here (the scattered-parts-versus-one-agent
before/after, and the eight integration problems that emerge at the system level) are the reference
images the instructor calls back to as the module builds `build_medassist()` up across videos 2 to 12.

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs nothing. It
  is a presented slide deck. No Colab, no installs, no keys, no live coding.
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM (inherited from
  Modules 2 to 3). Not called in this video. Named only when explaining that the same model now has to
  drive a much bigger, integrated system than it did in any single isolated experiment.
- **Library choices**: none installed or imported this video. Module 4 adds NO new library; it is
  wiring, policy, and refinement over what Modules 2 to 3 already built and web-validated (LangGraph
  `create_react_agent` / `build_agent`, LiteLLM `completion`, mem0, FAISS, Pinecone + Haystack, the
  tracing hooks, the guardrails, Gradio). The deck NAMES this stack so the learner hears that nothing
  new is being installed, only connected.
- **Dataset / source choices**: none loaded. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is the same corpus the
  Module 3 retrieval already reaches; named only as the thing the integrated agent will ground on.
- **App artifact**: carried IN = the finished Module 3 symbols [`build_agent`, `run_agent`,
  `web_search`, `file_search`, `calculator`, `now`, `bmi`, `tool_spec`, `retrieve`, `remote_retrieve`,
  `retrieve_local`, `SYSTEM_PROMPT` (the Module 1 to 3 conversation prompt), `mem0_store`,
  `check_input`, `check_output`, `trace`, `chat`, `app.py` `respond`]; produced OUT = IDENTICAL
  (no app delta; this is a concept slide). The destination this module builds toward, named on the
  closing slide so the learner has the target in mind, is `agent/medassist.py` `build_medassist()`.
- **Diagram index** (one concept, taught with two diagrams):
  - Diagram slug: `scattered_parts_to_one_agent.mmd`
  - Diagram path: `plans/module4/video_1/diagrams/scattered_parts_to_one_agent.mmd`
  - Description: The integration move, as a BEFORE / AFTER split panel. LEFT panel titled
    "Module 3: working parts, no system": a loose scatter of disconnected boxes with NO lines between
    them, each labelled with its real Module 3 symbol and a small "(its own notebook)" tag: the agent
    (`build_agent` / `run_agent`), the tools (`web_search`, `file_search`, `calculator` / `now` /
    `bmi`), the three RAG sources (`retrieve` local, `remote_retrieve` Pinecone, `retrieve_local`
    private uploads), memory (`mem0_store` + messages list), guardrails (`check_input` /
    `check_output`), and tracing (`trace`). A faded question mark hovers over the panel with the
    caption "where does a question actually go? it depends which notebook you run." RIGHT panel titled
    "Module 4: one agent, one entry point": the SAME boxes, now all connected by arrows INTO a single
    central node labelled `build_medassist()` (a dashed outline marked "built across videos 2 to 12,
    starts in Video 2"), with one arrow IN from `app.py respond()` (the Gradio window) and one arrow
    OUT back to it. A caption reads "one place where tools, memory, and guardrails are wired
    together." This is the first teaching device of the video.
  - Diagram slug: `integration_problems_emerge.mmd`
  - Diagram path: `plans/module4/video_1/diagrams/integration_problems_emerge.mmd`
  - Description: The eight problems that appear only at the system level, as a ring of eight labelled
    cards around the central `build_medassist()` node, each card naming the problem AND the Module 4
    video that solves it, so the deck previews the whole module. The eight cards, clockwise:
    (1) "Tool selection: many tools, model picks the wrong one (v3, v4)";
    (2) "One system prompt: scattered fragments become one brief (v5)";
    (3) "Grounding + citation: retrieve first, web fallback, then refuse (v6)";
    (4) "Source routing: local vs remote vs web (v7)";
    (5) "Memory vs PII: keep preferences, never store private-file PII (v8)";
    (6) "Whole-flow guardrails: wrap every path in and out (v9)";
    (7) "One end-to-end trace: one request, one story (v10)";
    (8) "Cost + latency budget: cap a system that makes many calls (v11)".
    A footnote reads "none of these exist when each part runs alone; all of them appear the moment
    they run together", and a small banner at the bottom reads "v12: the finished MedAssist, scored in
    Gradio against the Module 1 baseline." This is the second teaching device of the video.

## App Delta

This video has NO `app` sub-folder change. It is the slides-only concept opener for the module. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an
omission. This matches DoD Video 1 (V1.0): "No app delta. before/app == after/app == the finished
Module 3 app. No code, no test."

What `before/app/` already contains (== finished Module 3 `after/app/`, byte-for-byte):
- `medassist/agent/graph.py` `build_agent()` / `run_agent()` (the LangGraph react agent the model
  drives; Module 4 wires the integrated agent on top of it).
- `medassist/tools/web_search.py` `web_search()`, `medassist/tools/file_search.py` `file_search()`,
  `medassist/tools/utilities.py` (`calculator`, `now`, `bmi`), `medassist/tools/schemas.py`
  `tool_spec()` (the tool set and the spec helper Module 4 will register on one agent).
- `medassist/rag/retrieve.py` `retrieve()` (local public FAISS index), `medassist/rag/remote.py`
  `remote_retrieve()` (Pinecone + Haystack remote store), `medassist/rag/local_upload.py`
  `retrieve_local()` (the user's private uploaded files) - the three retrieval sources Module 4 routes.
- `medassist/memory/conversation.py` `SYSTEM_PROMPT` plus the messages-list memory and
  `medassist/memory/mem0_store.py` (the memory Module 4 makes PII-safe).
- `medassist/guardrails/policy.py` `check_input()` / `check_output()` (the guardrails Module 4 wraps
  around the whole flow).
- `medassist/observability/trace.py` `trace()` (the tracing hook Module 4 grows into one end-to-end
  span); `medassist/llm/client.py` `chat()` (routed through LiteLLM).
- `medassist/app.py` `respond(message, history)` and the Gradio `demo` (the running UI that Video 2
  rewires to drive the one entry point).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished Module 3 app. The Module 4 code
  artifact chain begins in Video 2 with `medassist/agent/medassist.py` `build_medassist()` (the one
  integrated agent entry point), which the rest of the module grows.

- **app_artifact_in** = [`build_agent`, `run_agent`, `web_search`, `file_search`, `calculator`, `now`,
  `bmi`, `tool_spec`, `retrieve`, `remote_retrieve`, `retrieve_local`, `SYSTEM_PROMPT`, `mem0_store`,
  `check_input`, `check_output`, `trace`, `chat`, `app.py` `respond`] (the finished Module 3 app,
  copied in).
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; concept slide only). The named
  TARGET the module builds toward is `agent/medassist.py` `build_medassist()` (first written in
  Video 2), stated on the deck so the learner carries the destination forward.

(This is the demo/slide-only case named in CLAUDE.md: a slides-only concept video has only
`before/slides/`. sub_folders = [slides]. No notebook, so the 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_4/video_1/before/slides/`), presented on camera, not filled in.
There is no after/slides. One concept ("a pile of working parts is not a working system; integration
is making them cooperate in one codebase, and that surfaces new problems we will solve across this
module"), taught with the two diagrams above. The deck is short (~13 slides) because it is a concept
opener and the module map: it frames the felt problem, delivers the two diagrams, and previews the
eight integration problems mapped to videos. Full slide content, slide by slide, is below (this is the
descriptive content `/build-video` turns into the HTML deck; do not re-outline, build these slides).

### Slide 1 - Title and hook
- Title: "From Parts to a System"
- Body: "Over the last three modules we built a lot: an agent that reasons in a loop and calls tools,
  web search, a keyword file tool, three different ways to retrieve from a medical library, memory,
  guardrails, and tracing. Every one of those works. And yet there is still no single program you can
  point at and call MedAssist. Each piece lives in its own notebook. In this module we change that. We
  fold the parts into ONE agent, in ONE codebase, and we discover that the hard part was never any
  single piece, it was making them work together."
- Visual: the MedAssist Gradio window the course has used since Module 1, surrounded by a scatter of
  small notebook icons (agent, tools, RAG, memory, guardrails, tracing) floating around it,
  disconnected. No diagram (the diagram is Slide 7).

### Slide 2 - Where we are on the journey
- Title: "Three modules of parts, now one system"
- Body (three short lines):
  - "Module 2: the agent, tools, guardrails, tracing, the LiteLLM swap, mem0."
  - "Module 3: a retrieval brain, local, remote, and private-file RAG, evaluated and tuned."
  - "Module 4: fold all of it into ONE coherent MedAssist agent and solve what only breaks when it
    all runs together."
- Visual: a three-step journey strip (Module 2 box -> Module 3 box -> Module 4 box), the Module 4 box
  highlighted and labelled "integration." No new diagram (callback only).

### Slide 3 - The problem, felt: where does a question actually go?
- Title: "A pile of working parts is not a working system"
- Body: "Here is the uncomfortable question at the end of Module 3. A patient types a question. Where
  does it go? To the agent loop notebook? To the retrieval experiment? To the remote-store script? To
  the guardrails demo? The honest answer is, it depends which notebook you happen to run. Every part
  works in isolation, but there is no one front door, no single place that takes a question and
  returns an answer. That is not a product. That is a folder of experiments."
- Visual: a question ("what are the warning signs of a heart attack?") with arrows fanning out to
  several different notebook icons, each with a small "works alone" tag, and a big "?" over the
  middle. No diagram yet (the diagrams are Slides 7 and 8).
- On-camera note: keep this concrete and felt. The learner has built every one of these parts and
  should recognize that none of them is the whole app.

### Slide 4 - The problem, felt: new failures appear only when parts combine
- Title: "Combining the parts creates brand-new problems"
- Body: "It gets worse the moment you do wire them together. Put many tools on one agent and the model
  starts reaching for the wrong one, searching the web when the answer is sitting in our corpus. Stack
  three modules of instruction fragments and they start to contradict each other. Give the agent three
  retrieval sources and nothing decides which one to use. None of these problems existed when each part
  ran alone. They are problems OF integration, and they only show up when everything runs at once."
- Visual: two small before/after vignettes: LEFT "one tool, picks right" (green check), RIGHT "many
  tools, picks wrong" (red x, web-search chosen for a corpus question). No diagram (the diagrams are
  Slides 7 and 8).
- On-camera note: this is the felt pain that motivates videos 3 to 11; name it as "integration
  problems", a phrase that returns on Slide 8.

### Slide 5 - Naming the problem
- Title: "Integration is its own engineering discipline"
- Body: "This has a name worth saying out loud. Getting each part to work is component engineering.
  Getting the parts to cooperate, reliably, in one program, is integration, and it is a different
  discipline with its own failure modes. The industry learned this the hard way: teams that bolt every
  tool and every instruction onto one agent get what people now call the god agent, and it collapses
  in production even though every piece passed its own test. We are going to integrate deliberately,
  one coherent agent with one front door, not a grab-bag."
- Visual: a single clean definition card "integration: making working parts cooperate reliably in one
  system, with its own problems that component testing never sees." No diagram.
- On-camera note: this is the hinge of the video; say "integration is its own discipline" clearly, it
  is the thesis of the whole module.

### Slide 6 - The idea: one project, one agent, one entry point
- Title: "The fix: one agent, one front door"
- Body: "Here is the move. We stop running notebooks and we build ONE project with ONE agent entry
  point, a single function where tools, memory, and guardrails are wired together. Every question goes
  in the same door and comes out the same door. That function does not exist yet, we build it in the
  very next video and call it build_medassist, and then every video after that hangs its work off this
  one place. Nothing new behaves on day one; we are giving the system a backbone to grow on."
- Visual: a single labelled door icon `build_medassist()` with one arrow in (a question) and one
  arrow out (an answer), the scattered parts now lined up behind the door. The full picture is the
  next slide. No new diagram yet.
- On-camera note: name `build_medassist()` here so the learner hears the target before the diagram.

### Slide 7 - The first diagram: scattered parts become one agent
- Title: "Before and after: parts to a system"
- Body: "Here is the whole module in one picture. On the left, Module 3 as it really is: real,
  working, but disconnected, each part in its own notebook, with no single place a question flows
  through. On the right, where Module 4 takes us: the same parts, now all wired into one entry point,
  build_medassist, with the Gradio window as the one way in and out. We do not throw any part away. We
  connect them."
- Visual: THE first diagram of this video.
  - `<!-- DIAGRAM: scattered_parts_to_one_agent -->`
  - [View diagram](video_1/diagrams/scattered_parts_to_one_agent.mmd)
  - This is the first primary teaching device. A before/after split: LEFT, disconnected Module 3
    boxes named by their real symbols (`build_agent`, `web_search`, `file_search`, `retrieve`,
    `remote_retrieve`, `retrieve_local`, `mem0_store`, `check_input` / `check_output`, `trace`) with a
    "where does a question go?" caption; RIGHT, the same boxes all wired into a central
    `build_medassist()` node fed by `app.py respond()` (Gradio). Full description in the Diagram index
    above.
- On-camera note: point at the LEFT panel first and let the disconnection land before revealing the
  RIGHT; stress "we connect, we do not rebuild."

### Slide 8 - The second diagram: the problems that emerge, and the map of the module
- Title: "Eight problems that only appear when it all runs together"
- Body: "Wiring the parts into one agent does not make the problems go away, it reveals them. Here are
  the eight that show up the moment everything runs together, and each one is a video in this module.
  Tool selection across many tools. One coherent system prompt. A grounding and citation policy.
  Routing across local, remote, and web. Memory that respects the PII line. Guardrails over the whole
  flow. One end-to-end trace. A cost and latency budget. Solve all eight and the loose parts become
  the finished MedAssist."
- Visual: THE second diagram of this video.
  - `<!-- DIAGRAM: integration_problems_emerge -->`
  - [View diagram](video_1/diagrams/integration_problems_emerge.mmd)
  - This is the second primary teaching device. A ring of eight problem cards around the central
    `build_medassist()` node, each card naming the problem and the video (v3 to v11) that solves it,
    with a v12 banner for the final scorecard. Full description in the Diagram index above.
- On-camera note: walk the ring once, fast; the point is that the learner sees the WHOLE module mapped
  to one picture and knows every later video is solving one of these.

### Slide 9 - Problem 1 to 4: making the agent choose and answer well
- Title: "Choosing, grounding, routing"
- Body: "Look closer at the first four. With many tools the model picks the wrong one, so we fix tool
  selection by writing better descriptions, the text the model actually reads. We replace three
  modules of instruction fragments with one coherent system prompt. We set a grounding policy:
  retrieve from our corpus first, fall back to web only when needed, always cite the source, and
  refuse when we cannot ground. And we route each question to the right source, the local index for
  private files, the remote store for the public corpus, the web for anything current."
- Visual: a four-row mini table (problem -> the fix -> video), rows for tool selection (v3, v4), one
  system prompt (v5), grounding and citation (v6), source routing (v7). No new diagram (a labelled
  list; the diagram is Slide 8).

### Slide 10 - Problem 5 to 8: making the whole system safe, observable, affordable
- Title: "Memory, safety, observability, cost"
- Body: "Now the other four, the ones about the system as a whole. Memory keeps useful preferences but
  must never silently store sensitive details pulled from a patient's private file, so we hold the PII
  line at the memory layer. Guardrails must wrap every path in and out, whichever tools fire between.
  One request now touches routing, retrieval, memory, and the model, so we make it produce one
  end-to-end trace, one readable story. And because an integrated agent can make many calls per
  question, we measure end-to-end cost and latency and set a budget with caps."
- Visual: a four-row mini table (problem -> the fix -> video), rows for memory vs PII (v8), whole-flow
  guardrails (v9), one trace (v10), cost and latency budget (v11). No new diagram (a labelled list).
- On-camera note: stress that these four are invisible to component testing; you only see them once
  the system runs as one.

### Slide 11 - The payoff: the finished MedAssist, scored
- Title: "Where this lands: the product we promised"
- Body: "And then we close the loop. In the last video of the module we run the fully integrated
  MedAssist on the entire probe set, side by side with the Module 1 baseline, in the same Gradio
  window we have used the whole course. That is the moment the scattered parts become the single
  working product the very first demo of the course promised, ready for the deployment modules."
- Visual: a compact strip, "parts (M2 to M3) -> one agent (build_medassist) -> scored in Gradio vs
  Module 1 baseline (v12)", with a small note "Gradio has been the front end since Module 1 and stays
  the front end." No new diagram (a labelled strip).

### Slide 12 - Honest note: integration is not free
- Title: "What integration costs you"
- Body: "One honest caveat so nobody thinks integration is just glue code. Wiring parts together adds
  its own work: one more thing to test, more ways for a request to go sideways, and a real bill,
  because a single question can now fan out into several model and retrieval calls. That is exactly why
  this module ends with guardrails over the whole flow, one trace to see what happened, and a cost and
  latency budget. Integration buys you a coherent product; it also buys you the responsibility of
  keeping that product safe, observable, and affordable."
- Visual: a small two-row table, "you gain -> one coherent product, one front door" and "you owe ->
  whole-flow guardrails, one trace, a cost and latency budget", with an "integrate deliberately" tag.
  No new diagram.
- On-camera note: this keeps the teaching honest and sets up exactly why v9 to v11 exist.

### Slide 13 - Where we go next
- Title: "Next: one project, one agent"
- Body: "Enough framing. In the next video we make the first move real: we create one project with one
  agent entry point, build_medassist, the single place where tools, memory, and guardrails come
  together. Nothing new will behave yet, that is the point, we are building the backbone the rest of
  the module grows on. Everything we just mapped hangs off that one function."
- Visual: the scattered-parts-to-one-agent diagram with a "you are here" marker on the LEFT panel and
  an arrow pointing to the RIGHT panel labelled "Video 2: one project, one agent (build_medassist)".
  No new diagram (callback to the Slide 7 diagram).

## Deliverables

- **Before slides (HTML deck)**: `module_4/video_1/before/slides/` (the ~13-slide concept deck above;
  before side only, no after/slides)
- **Diagram 1**: `plans/module4/video_1/diagrams/scattered_parts_to_one_agent.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)
- **Diagram 2**: `plans/module4/video_1/diagrams/integration_problems_emerge.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-only concept video; the app is unchanged from finished Module 3.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 2: hook, where we are on the journey | 3 min | Slides (presented) |
| Slides 3 to 5: the problem felt (parts are not a system) and naming it | 5 min | Slides (presented) |
| Slides 6 to 8: one agent, the two diagrams, the eight problems | 8 min | Slides + 2 diagrams |
| Slides 9 to 11: the eight problems mapped to videos, the payoff | 5 min | Slides (presented) |
| Slides 12 to 13: honest cost note, bridge to Video 2 | 3 min | Slides (presented) |
| **Total** | **~24 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only concept video: sub_folders = [slides]. There is no concept
notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no cells, no `# None`
teaching cells, and no 4-beat concept arc in notebook form. The two teaching devices are the
scattered-parts-to-one-agent before/after diagram (Slide 7) and the integration-problems-emerge ring
diagram (Slide 8), both indexed in the Context section. The 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity all apply only when `notebooks` is a declared sub-folder, which it is not here.
The next Module 4 video that ships code is Video 2 (one-project-one-agent); the first integration code
arrives with that build (`medassist/agent/medassist.py` `build_medassist()`).

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: frame the integration problem (a pile of working
      parts is not a working system; integration is its own discipline) and map the whole module to
      eight problems solved across videos 2 to 12 (slides-only concept video).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (slides-only concept video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out == the finished
      Module 3 symbols (no delta), with the reason (concept slide; Module 4 code starts in Video 2 with
      build_medassist); matches DoD V1.0.
- [ ] before/app == prior after/app continuity recorded: Module 4 app dir is a byte-for-byte copy of
      the finished Module 3 app; this video changes nothing, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (13 slides), not just an outline.
- [ ] Exactly two diagrams, each indexed in Context with all three fields (slug, path, description):
      scattered_parts_to_one_agent.mmd and integration_problems_emerge.mmd, both under
      plans/module4/video_1/diagrams/.
- [ ] The two `<!-- DIAGRAM: -->` placeholders (Slides 7 and 8) match the two diagram-index entries
      (2 placeholders, 2 indexed diagrams).
- [ ] Diagram 1 shows the before (disconnected Module 3 parts named by real symbol) and after (the
      same parts wired into build_medassist fed by app.py respond / Gradio); Diagram 2 shows the eight
      integration problems as a ring around build_medassist, each mapped to its video (v3 to v11) with a
      v12 scorecard banner.
- [ ] Problem-first framing present: the parts all work in isolation yet there is no single front door
      (Slide 3) and combining them creates new failures (Slide 4); the gap is felt before the one-agent
      fix is introduced.
- [ ] "Integration is its own discipline" named explicitly (Slide 5) and the one-agent / one-entry-point
      fix introduced (Slides 6 to 8), naming build_medassist as the target.
- [ ] The eight integration problems are mapped to the Module 4 videos (Slides 9 to 10: tool selection
      v3/v4, system prompt v5, grounding/citation v6, routing v7, memory/PII v8, whole-flow guardrails
      v9, one trace v10, cost/latency budget v11) and the v12 scorecard payoff is stated (Slide 11).
- [ ] Honest cost caveat present: integration adds testing surface, failure paths, and a real bill,
      which is why v9 to v11 exist (Slide 12).
- [ ] Module 3 symbols named by exact name where referenced (build_agent / run_agent, web_search,
      file_search, calculator / now / bmi, tool_spec, retrieve, remote_retrieve, retrieve_local,
      SYSTEM_PROMPT, mem0_store, check_input / check_output, trace, chat, app.py respond), and the
      target build_medassist named in App Delta as produced from Video 2 on.
- [ ] Medical scope framed as informational, not diagnostic; the felt-pain example uses a plain medical
      question ("warning signs of a heart attack") routed through the scattered parts.
- [ ] Stack named matches the manifest (no NEW library; LangGraph build_agent / create_react_agent,
      LiteLLM, mem0, FAISS, Pinecone + Haystack, the tracing hooks, the guardrails, Gradio; OpenAI
      gpt-4o-mini via LiteLLM inherited); no SageMaker / get_execution_role on the main track; Bedrock
      only named for the epilogue road, not used.
- [ ] No branding: no external training-company names appear anywhere in the slide content.
- [ ] Recording timing reasonable for one video (~24 min, within 20 to 40 for a concept opener).
- [ ] Wrap-up bridges to Video 2 (one project, one agent: build the build_medassist entry point).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent
   - LangGraph v1.0 (stable, October 2025) models a react agent as a graph; create_react_agent takes a
   model and a plain Python list of tools, and adding a capability is "write the function, add it to
   the tools list" with the graph unchanged. Grounds the Slide 6 to 7 "one entry point, wire the parts
   in, do not rebuild" framing and the App Delta note that build_medassist passes one tools list to
   create_react_agent.
2. https://dev.to/thedailyagent/the-god-agent-mistake-why-one-mega-agent-always-fails-in-production-1fk1
   - the "god agent" anti-pattern (one agent, one prompt, every tool attached at once) works in demos
   but collapses in production as rule-adherence degrades and error rates compound. Grounds the Slide 5
   naming ("integration is its own discipline; integrate deliberately, not a grab-bag").
3. https://tianpan.co/blog/2026-04-09-tool-selection-problem-agent-tool-routing-at-scale
   - tool-selection accuracy collapses as the tool count grows (Berkeley Function Calling Leaderboard:
   accuracy fell from 43% to 2% as tools went from 4 to 51); the failure mode is the model hallucinating
   or picking a "close enough" tool. Grounds the Slide 4 felt pain (many tools, model picks wrong) and
   the Slide 8/9 mapping of tool selection to v3 and v4.
4. https://you.com/resources/ai-hallucination-prevention-guide
   - RAG prevents hallucination by retrieving verified sources before generating, and citation systems
   create audit trails; standard RAG alone does not prevent fabricated or citation-shaped hallucinations.
   Grounds the Slide 9 grounding-and-citation policy (retrieve first, web fallback, cite, refuse) mapped
   to v6.
5. https://futureagi.com/glossary/pii-leak/
   - in 2026 agentic systems leak PII through memory, file uploads, tool output, and handoffs; control
   must run at model boundaries and against stored traces, since a single input scanner cannot see the
   whole path. Grounds the Slide 10 memory-versus-PII problem (keep preferences, never store private-file
   PII) mapped to v8.
6. https://www.braintrust.dev/articles/best-ai-observability-tools-2026
   - production failures in agent systems are emergent failures from component interactions and
   cascading error propagation that component-level monitoring cannot see; agent-native observability
   models a run as one connected trace, and per-trace cost attribution is essential because otherwise you
   discover problems via the cloud bill. Grounds the Slide 8/10 "problems only appear when it all runs
   together" thesis, the one-end-to-end-trace problem (v10), and the cost/latency budget (v11).
7. https://mlflow.org/articles/building-production-ready-ai-agents-in-2026/
   - the practices that separate a prototype from a maintainable production system are tracing token
   usage per request, logging inputs/outputs, versioning prompts with code, and monitoring cost and
   latency over time; monolithic single-LLM designs are easy to prototype but brittle in production.
   Grounds the Slide 12 honest-cost caveat (integration adds testing surface, failure paths, and a real
   bill; v9 to v11 pay for it).
8. https://galileo.ai/blog/multi-agent-ai-failures-prevention
   - production failures stem from emergent failures from component interactions, not individual-part
   bugs; a single part's errors stay bounded but combined parts create non-deterministic failures that
   propagate. Grounds the Slide 4 to 5 thesis that integration problems do not exist until the parts run
   together, which is the core mental model of this concept opener.
