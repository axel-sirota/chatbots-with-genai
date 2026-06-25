# Module 6.5 Video 1: Why Auditability, Not Just Debugging - Build Plan

> Title (recording): "Why Auditability, Not Just Debugging"
> Slug: why-auditability
> sub_folders: [slides]   (slides only; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Module 6, MedAssist is a real two-agent product: a conversational chatbot that can hand
a hard question to a researcher sub-agent and weave the result back into one answer. As code, the
inherited finished Module 6 app exposes, among the rest of the Module 1 to 6 spine:
`agents/medassist.py` `build_chatbot()` / `answer()` (the chatbot, built from the integrated
`build_medassist`) plus `delegate_to_researcher()` and its tool wrapper, `agents/researcher.py`
`build_researcher()` / `research()` (the researcher sub-agent), the integrated entry point
`agent/medassist.py` `build_medassist()`, `app.py` `respond()` driving the same Gradio window the
course has used since Module 1, and the lightweight tracer `observability/trace.py` `trace`,
`request_trace()`, `delegate_span()`, `researcher_span()`, `get_trace_tree()`, `reset_traces()`.

That lightweight tracer is the star of THIS video, and it is the thing the video puts on trial. It was
born in Module 2 (video 11) to answer one question: when a run is slow or gives a bad answer, what
happened inside the agent? It records one in-memory `Span` per step (the model call, each tool call,
each retrieval), with its name, its latency, and any token or cost info, collected in a plain Python
list. Module 4 (video 10) grew it into ONE end-to-end trace tree: `request_trace()` opens a single
root span and every component that fires during the request nests under it, so a run reads as one
story. Module 6 (video 9) extended that across BOTH agents: `delegate_span()` makes the researcher's
sub-steps nest under the chatbot's delegate call, so a delegated request is still one tree. It is good
engineering. It is also, by design, ephemeral: the spans live in module-level lists (`_TRACES`,
`_ROOTS`, `_STACK`) that exist only while the process is alive, and `reset_traces()` wipes them at the
start of every run. The moment the process exits, every trace it ever held is gone.

This video is the opening concept slide of Module 6.5, the OPTIONAL AUDITABILITY module. It writes no
code. Its single job is to install one mental model: a DEBUGGING trace and an AUDIT trail look alike
but answer different questions for different people, and a regulated medical deployment needs the
second kind, which we do not yet have.

- a DEBUGGING trace answers "why was THIS run slow or wrong?" for a DEVELOPER, RIGHT NOW, and is fine
  to throw away once the bug is found;
- an AUDIT trail answers "who asked what, what did the agent do, what sources did it use, and why did
  it answer as it did?" for a REVIEWER or REGULATOR, MONTHS LATER, and is worthless unless it is kept;
- the lightweight tracer is a fine debugger and a terrible auditor: it is in-memory (gone on exit),
  it is not searchable (you cannot ask "show me every answer this patient got last March"), it has no
  durable session or user identity, and it keeps no record of the sources behind an answer or its cost;
- a medical assistant lives in a regulated setting where you are often asked to show not just THAT an
  answer was given but exactly HOW it was reached, as a tamper-resistant record kept for review.

The key insight the learner leaves with: observability is not one thing. The lightweight tracer we
built is DEBUGGING observability, scoped to a developer in the moment; an AUDIT TRAIL is a different
artifact with different requirements (durable, searchable, identified, source-and-cost aware) and a
different audience (reviewers, auditors, regulators). Module 6.5 is the work of adding that second
artifact, with Langfuse, ALONGSIDE the debugger we keep.

The learner should FEEL the gap first. They have built and trusted the trace tree across three
modules; this video makes them watch it fail at a question it was never meant to answer. A reviewer
asks, three months after a consultation, "what exactly did MedAssist tell this patient about their
medication, and what did it base that on?" The honest answer with today's tracer is: nothing. The run
finished, the process recycled, `reset_traces()` cleared the list, and there is no record at all. That
is not a debugging problem you can fix with a better breakpoint. It is a missing artifact.

**Coordination with Module 6 (continuity)**: This is the first video of Module 6.5. Module 6.5's app
dir began as a byte-for-byte copy of the finished Module 6 app, so `before/app` of this video equals
the finished Module 6 `after/app`. This video adds no code, so `after/app` equals `before/app` equals
the finished Module 6 app. The continuity gate is satisfied: `app_artifact_in` equals the finished
Module 6 symbols and `app_artifact_out` is identical (no delta). This matches DoD row V1.0 ("No app
delta. before/app == after/app == the finished Module 6 app. No code, no test.").

**Coordination with Video 2 (wire-langfuse)**: This video hands forward only the mental model and the
audit vocabulary, not code. Video 2 writes the first and only Module 6.5 code,
`medassist/observability/langfuse_audit.py` (`audit_handler()`, `audit_context()`, `audit_metadata()`,
`audit_client()`, and `@observe` re-exported as `audit`), and wires the Langfuse callback handler into
the agent invocation so every prompt, tool call, retrieval, specialist call, and decision across BOTH
agents is captured as one durable, searchable trace with session, user, sources, and cost metadata.
Nothing here is a dependency Video 2 imports; the two diagrams authored here (the debugging-trace
versus audit-trail contrast, and the audit trail attaching alongside the kept debugger across both
agents) are the reference images the instructor calls back to as Video 2 builds `langfuse_audit.py`.

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs nothing. It
  is a presented slide deck. No Colab, no installs, no keys, no live coding.
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM (inherited from Modules 2
  to 6). Not called in this video. Named only when explaining that every call the model makes is one of
  the things an audit trail must record (the prompt, the decision, the cost).
- **Library choices**: none installed or imported this video. Module 6.5 adds exactly one new library,
  Langfuse, and that arrives in Video 2, not here. The deck NAMES Langfuse as the tool the next video
  introduces and NAMES the inherited `observability/trace.py` tracer it sits beside, so the learner
  hears that the debugger is kept, not replaced.
- **Dataset / source choices**: none loaded. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is named only as the place
  the audit trail's "sources used" come from when MedAssist grounds an answer.
- **App artifact**: carried IN = the finished Module 6 symbols [`build_chatbot`, `answer`,
  `delegate_to_researcher`, `delegate_to_researcher_tool`, `build_researcher`, `research`,
  `build_medassist`, `respond`, `trace`, `request_trace`, `delegate_span`, `researcher_span`,
  `get_trace_tree`, `reset_traces`]; produced OUT = IDENTICAL (no app delta; this is a concept slide).
  The destination this module builds toward, named on the closing slide so the learner has the target
  in mind, is `observability/langfuse_audit.py` `audit_handler()` (first written in Video 2).
- **Diagram index** (one concept, taught with two diagrams):
  - Diagram slug: `debug_trace_vs_audit_trail.mmd`
  - Diagram path: `plans/module6_5/video_1/diagrams/debug_trace_vs_audit_trail.mmd`
  - Description: The core contrast, as a side-by-side two-column panel. LEFT column titled "Debugging
    trace (what we have)": the lightweight `observability/trace.py` tracer, shown as an in-memory
    `request_trace()` tree of `Span` nodes (root "request" with children "route", "retrieve",
    "delegate_to_researcher" holding the researcher's nested "researcher_web_search" /
    "researcher_retrieve" spans, then "model_call"), drawn INSIDE a dashed box labelled "RAM, this
    process only" with a small clock icon and the caption "answers: why was THIS run slow or wrong?
    audience: a developer, now. cleared by reset_traces(), gone on exit." RIGHT column titled "Audit
    trail (what regulated medicine needs)": the SAME run, now drawn as a durable record card persisted
    to a database-cylinder labelled "kept for review", carrying explicit fields the left side lacks
    (session_id, user_id, timestamp, prompts, tool calls, retrievals, specialist calls, decisions,
    SOURCES used, COST), with a magnifying-glass "searchable" icon and the caption "answers: who asked
    what, what did the agent do, what sources, why that answer? audience: a reviewer/auditor, months
    later." A center divider lists the four gaps the left side has and the right side fills: DURABLE,
    SEARCHABLE, IDENTIFIED (session + user), SOURCE + COST aware. This is the first teaching device.
  - Diagram slug: `audit_alongside_debugger.mmd`
  - Diagram path: `plans/module6_5/video_1/diagrams/audit_alongside_debugger.mmd`
  - Description: Where the audit trail attaches in Module 6.5, drawn so it is clearly ALONGSIDE the
    kept debugger, not a replacement, and clearly spanning BOTH agents. Center: one request entering at
    `app.py respond()` (the Gradio window), flowing into the chatbot `agents/medassist.py` `answer()`,
    which calls its tools and, for a hard question, `delegate_to_researcher()` into the researcher
    `agents/researcher.py` `research()` (its own web search and retrieval). Below that whole two-agent
    flow, TWO parallel capture rails drawn as horizontal tracks under the same steps: rail 1 (existing,
    solid) labelled "observability/trace.py - in-memory debug spans (KEPT)" feeding the small dashed
    "RAM" box from diagram 1; rail 2 (NEW, dashed, marked "Video 2") labelled "Langfuse callback
    handler - config={callbacks:[audit_handler()]}" feeding a "Langfuse: durable audit trail" cylinder,
    with a side tag "audit_context(session, user, sources, cost)" attaching the metadata. A banner
    reads "same steps, two records: a debugger you keep for dev, an audit trail you keep for review,
    across BOTH agents." A faded `langfuse_audit.py` label marks the new file as "built in Video 2,
    previewed here." This is the second teaching device.

## App Delta

This video has NO `app` sub-folder change. It is the slides-only concept opener for the module. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an
omission. This matches DoD Video 1 (V1.0): "No app delta. before/app == after/app == the finished
Module 6 app. No code, no test."

What `before/app/` already contains (== finished Module 6 `after/app/`, byte-for-byte):
- `medassist/agents/medassist.py` `build_chatbot()` / `answer()` (the conversational chatbot built on
  the integrated `build_medassist`), `delegate_to_researcher()` and `delegate_to_researcher_tool()` /
  `delegate_to_researcher_spec()` (the handoff to the researcher) - the chatbot side an audit trail
  must record.
- `medassist/agents/researcher.py` `build_researcher()` / `research()` (the researcher sub-agent with
  its own web search and remote retrieval) - the second agent the audit trail must also span.
- `medassist/agent/medassist.py` `build_medassist()` (the ONE integrated agent entry point the chatbot
  is built from; the place a Langfuse handler will later attach).
- `medassist/observability/trace.py` `trace`, `request_trace()`, `delegate_span()`,
  `researcher_span()`, `get_trace_tree()`, `get_traces()`, `reset_traces()`, `Span` (the lightweight
  in-memory DEBUGGING tracer - the artifact this video contrasts with an audit trail; KEPT, not
  replaced).
- `medassist/app.py` `respond(message, history)` and the Gradio `demo` (the running UI; the one front
  door whose every turn an audit trail must capture).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished Module 6 app. The Module 6.5 code
  artifact chain begins in Video 2 with `medassist/observability/langfuse_audit.py` `audit_handler()`
  (the Langfuse callback handler) and `audit_context()` (the session/user/sources/cost metadata
  scope), wired into the agent invocation across both agents.

- **app_artifact_in** = [`build_chatbot`, `answer`, `delegate_to_researcher`,
  `delegate_to_researcher_tool`, `delegate_to_researcher_spec`, `build_researcher`, `research`,
  `build_medassist`, `respond`, `trace`, `request_trace`, `delegate_span`, `researcher_span`,
  `get_trace_tree`, `get_traces`, `reset_traces`, `Span`] (the finished Module 6 app, copied in).
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; concept slide only). The named
  TARGET the module builds toward is `observability/langfuse_audit.py` `audit_handler()` /
  `audit_context()` (first written in Video 2), stated on the deck so the learner carries the
  destination forward.

(This is the demo/slide-only case named in CLAUDE.md: a slides-only concept video has only
`before/slides/`. sub_folders = [slides]. No notebook, so the 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_6_5/video_1/before/slides/`), presented on camera, not filled in.
There is no after/slides. One concept ("a debugging trace and an audit trail look alike but answer
different questions for different people; regulated medicine needs the audit trail, which we do not yet
have"), taught with the two diagrams above. The deck is short (~13 slides) because it is a concept
opener for a two-video optional module: it frames the felt problem against the tracer the learner
already trusts, delivers the two diagrams, names the four gaps, and bridges into the Langfuse wiring.
Full slide content, slide by slide, is below (this is the descriptive content `/build-video` turns
into the HTML deck; do not re-outline, build these slides).

### Slide 1 - Title and hook
- Title: "Why Auditability, Not Just Debugging"
- Body: "Three modules ago we built a tracer so we could see inside the agent: one span per step, the
  model call, each tool, each retrieval, all nested into one trace tree, and in Module 6 we stretched
  it across both agents so a delegated question still reads as one story. It is genuinely useful, and
  we are keeping it. But there is a question it was never built to answer, and in a medical product
  that question matters more than any bug. Not why was this run slow. Instead: months from now, can you
  show exactly what MedAssist told a patient, and what it based that on? Today the honest answer is no.
  This short, optional module fixes that."
- Visual: the MedAssist Gradio window the course has used since Module 1, with the familiar trace tree
  drawn beside it, and a faded calendar marked "3 months later" with a question mark over the tree. No
  diagram (the diagrams are Slides 7 and 8).

### Slide 2 - Where we are on the journey
- Title: "From a debugger to an audit trail"
- Body (three short lines):
  - "Module 2: we built the lightweight tracer, one span per step, to debug a slow or wrong run."
  - "Modules 4 and 6: we grew it into ONE end-to-end trace tree, then stretched it across both agents."
  - "Module 6.5: we add a second, different artifact, a durable audit trail, alongside the debugger."
- Visual: a journey strip (Module 2 box "tracer born" -> Module 4 box "one trace tree" -> Module 6 box
  "across both agents" -> Module 6.5 box "audit trail", highlighted and tagged "optional"). No new
  diagram (callback only).

### Slide 3 - The problem, felt: a question the tracer cannot answer
- Title: "Three months later, a reviewer asks one question"
- Body: "Picture it. A patient asked MedAssist about their medication back in March. Now, in June, a
  clinical reviewer needs to know exactly what the assistant said and what it grounded that answer on.
  We reach for our tracer. We call get_trace_tree(). It returns an empty list. Of course it does. That
  run finished months ago, the process recycled long since, and even within a single run reset_traces()
  clears the list at the start. The tracer was never holding history. It was holding the last run, in
  memory, for a developer staring at it right now."
- Visual: a split moment: LEFT, the reviewer's question in plain words ("what did MedAssist tell this
  patient in March, and based on what?"); RIGHT, a terminal showing get_trace_tree() returning [] with
  a small "in-memory, this process only" tag. A big quiet "?" between them. No diagram yet.
- On-camera note: keep this concrete and felt. The learner has trusted get_trace_tree() for three
  modules; let the empty list land before naming why.

### Slide 4 - The problem, felt: the tracer is a great debugger and a useless auditor
- Title: "Same trace, wrong job"
- Body: "It is not that the tracer is broken. It is doing exactly what we built it for. The trouble is
  we are now asking it to be something it is not. Walk the gaps. It is in-memory, so it does not
  survive the process, let alone three months. It is not searchable, so even if it did survive you
  could not ask it 'show me every answer this patient got.' It carries no durable identity, no kept
  session, no user reference. And it never recorded the two things a medical reviewer cares about most:
  the SOURCES behind the answer and what the call COST. A debugger does not need any of that. An
  auditor needs all of it."
- Visual: the trace tree from earlier with four red gap-tags pinned on it: "not durable", "not
  searchable", "no kept session/user", "no sources/cost". No diagram (the diagrams are Slides 7 and 8).
- On-camera note: this is the felt pain that motivates the whole module; name the four gaps clearly,
  they return on Slide 9.

### Slide 5 - Naming the problem
- Title: "Debugging observability is not an audit trail"
- Body: "This distinction has a name worth saying out loud. What we built is DEBUGGING observability:
  it answers why a run was slow or wrong, for a developer, in the moment, and it is fine to throw away.
  What regulated medicine needs is an AUDIT TRAIL: a durable, searchable record of who asked what, what
  the agent did, what sources it used, and why it answered as it did, kept for review by someone who
  was not there when it happened. Both are observability. They are not the same artifact, and one does
  not give you the other for free."
- Visual: a single clean definition card with two rows: "Debugging trace -> why was THIS run slow or
  wrong? developer, now, disposable" and "Audit trail -> who/what/sources/why? reviewer, later,
  durable + searchable." No diagram.
- On-camera note: this is the hinge of the video; say "a debugging trace is not an audit trail"
  clearly, it is the thesis of the whole module.

### Slide 6 - Why medicine, specifically, needs the second one
- Title: "In a regulated setting, 'how' is not optional"
- Body: "Why make a whole module of this? Because a medical assistant does not live in a vacuum. In a
  regulated setting you are routinely asked to show not just THAT an answer was given but exactly HOW
  it was reached, as a record that can be reviewed later and that nobody can quietly change. Frameworks
  like the EU AI Act treat clinical decision support as high-risk and expect that kind of traceability;
  HIPAA-aligned deployments expect a kept record of who accessed and produced what. You cannot
  reconstruct an answer you never recorded. So before we wire anything, we accept the requirement: the
  audit trail is a deliverable, not a nice-to-have."
- Visual: a small "what a reviewer can ask, and what we must be able to show" card: who asked,
  when, what the agent did, which sources, why that answer, what it cost, all kept and searchable. A
  small "high-risk / regulated" stamp in the corner. No diagram.
- On-camera note: keep this grounded and non-preachy; the point is the requirement is real and external,
  not something we invented.

### Slide 7 - The first diagram: debugging trace versus audit trail
- Title: "Two records, two questions, two audiences"
- Body: "Here is the whole idea in one picture. On the left, the tracer we have: an in-memory trace
  tree, the request span with routing, retrieval, the delegate-to-researcher span and its nested
  researcher steps, then the model call, all sitting in RAM for this one process, cleared on the next
  run. It answers 'why was this run slow or wrong' for a developer right now. On the right, the same
  run as an audit trail: a durable, searchable record kept for review, carrying the fields the left
  side never had, session, user, timestamp, the prompts and tool calls and retrievals, the SOURCES
  used, and the COST. Same run. Different artifact. Different reader."
- Visual: THE first diagram of this video.
  - `<!-- DIAGRAM: debug_trace_vs_audit_trail -->`
  - [View diagram](video_1/diagrams/debug_trace_vs_audit_trail.mmd)
  - This is the first primary teaching device. A two-column contrast: LEFT, the in-memory
    `request_trace()` Span tree (route, retrieve, delegate_to_researcher with nested researcher spans,
    model_call) in a dashed "RAM, this process only" box, captioned "why slow/wrong? developer, now";
    RIGHT, the same run as a durable searchable record persisted to a "kept for review" cylinder with
    session_id, user_id, timestamp, prompts, tools, retrievals, specialist calls, decisions, SOURCES,
    COST, captioned "who/what/sources/why? reviewer, later"; a center divider naming the four gaps:
    durable, searchable, identified, source + cost aware. Full description in the Diagram index above.
- On-camera note: point at the LEFT first and let "in RAM, this process only" land before revealing
  the RIGHT; stress that the four center gaps are the entire job of Module 6.5.

### Slide 8 - The second diagram: the audit trail attaches alongside the debugger, across both agents
- Title: "We add a record, we do not replace one"
- Body: "And here is how we get there without losing what works. We do not rip out the tracer. We add a
  second capture rail. The same request flows through the same steps, the Gradio window into the
  chatbot, its tools, the handoff into the researcher and its own searches. Underneath, two parallel
  rails record it: the existing in-memory debug spans we keep, and a new Langfuse callback handler that
  writes a durable, searchable audit trail, with the session, the user, the sources, and the cost
  attached. One flow, two records, and the audit rail spans BOTH agents, exactly the way our trace tree
  already does. That new rail is the one file we build in the next video."
- Visual: THE second diagram of this video.
  - `<!-- DIAGRAM: audit_alongside_debugger -->`
  - [View diagram](video_1/diagrams/audit_alongside_debugger.mmd)
  - This is the second primary teaching device. The two-agent request flow (app.py respond -> chatbot
    answer -> tools + delegate_to_researcher -> researcher research) with TWO parallel capture rails
    underneath: rail 1 solid "observability/trace.py in-memory debug spans (KEPT)" to the RAM box;
    rail 2 dashed, marked "Video 2", "Langfuse callback handler config={callbacks:[audit_handler()]}"
    plus "audit_context(session, user, sources, cost)" to a "Langfuse durable audit trail" cylinder.
    Full description in the Diagram index above.
- On-camera note: stress "alongside, not instead": the debugger stays; Langfuse is the second,
  durable artifact. Name langfuse_audit.py and audit_handler() as next video's build.

### Slide 9 - The four gaps, named as the spec for Video 2
- Title: "What the audit trail must have that the tracer does not"
- Body: "So here is the checklist the next video has to satisfy, drawn straight from the four gaps.
  DURABLE: the record survives the run and the process, kept for review. SEARCHABLE: you can find a
  past answer, by session, by user, by time, instead of staring at the last run. IDENTIFIED: each
  trace carries who asked, a session and a user reference, not an anonymous in-memory blob. SOURCE and
  COST aware: each trace records the sources the answer was grounded in and what the turn cost, the two
  things a reviewer asks for first. Hit all four and a debugging tracer becomes an audit trail."
- Visual: a four-row table (gap -> what it means -> how the tracer falls short today), rows for
  durable, searchable, identified, source + cost aware. No new diagram (a labelled list; the diagrams
  are Slides 7 and 8).
- On-camera note: this is the bridge from "why" to "what"; these four rows are literally the Video 2
  metadata: session, user, sources, cost, kept and searchable.

### Slide 10 - What stays the same, on purpose
- Title: "What we are NOT changing"
- Body: "One honest note so the scope is clear. MedAssist does not get smarter in this module. The
  chatbot, the researcher, the routing, the retrieval, the memory, the guardrails, the budget, all of
  it behaves exactly as it did at the end of Module 6. The Gradio window is the same window. The
  lightweight tracer stays right where it is. We are not adding a capability the patient can feel. We
  are adding a record the operator and the reviewer can rely on. Auditability is invisible to the user
  and essential to the deployment."
- Visual: a small two-column card, "unchanged: chatbot, researcher, routing, RAG, memory, guardrails,
  budget, Gradio, the lightweight tracer" and "added in this module: a durable, searchable audit
  trail (Video 2)". No new diagram.
- On-camera note: prevents the learner from expecting a behavior change; the win here is governance,
  not features.

### Slide 11 - The payoff: a past answer, reconstructed
- Title: "Where this lands: replay any answer, later"
- Body: "And here is what we will be able to do by the end of the module. Take any single answer
  MedAssist gave, days or months ago, and reconstruct it step by step from the audit trail: the exact
  prompt, every tool it called, every retrieval, the handoff to the researcher and what it did, the
  sources it grounded on, the decision it made, and the cost, all under one durable trace tied to a
  session and a user. In the next video we wire Langfuse and do exactly that in its dashboard. That
  replay is the whole promise of auditability made real."
- Visual: a compact strip, "in-memory debug trace (we have) -> add Langfuse rail (Video 2) -> durable
  searchable audit trail -> replay one past answer end to end", with a small thumbnail of a Langfuse
  trace reconstructing one answer. No new diagram (a labelled strip).

### Slide 12 - Honest note: an audit trail has its own cost
- Title: "What auditability asks of you"
- Body: "One caveat so nobody thinks an audit trail is free. Keeping a durable, searchable record of
  every answer means you are now storing data, in a medical setting, which is exactly the data you must
  handle most carefully. The record itself becomes something to secure, to retain for the right window
  and no longer, and to keep free of details it should not hold. That is why this kind of tooling ships
  with access controls, retention policies, and HIPAA-aligned options, and why we attach a deliberate
  session and user reference rather than dumping raw content. Auditability buys you accountability; it
  also buys you the responsibility of guarding the record."
- Visual: a small two-row table, "you gain -> a durable, searchable, accountable record of how each
  answer was reached" and "you owe -> securing it, retaining it correctly, keeping sensitive detail
  out", with an "audit deliberately" tag. No new diagram.
- On-camera note: keep it honest and short; this sets up why Video 2 attaches structured metadata
  (session, user, sources, cost) instead of logging everything raw.

### Slide 13 - Where we go next
- Title: "Next: wire Langfuse for full reasoning traces"
- Body: "Enough framing. In the next video we make it real. We add one file,
  observability/langfuse_audit.py, build a Langfuse callback handler, and pass it into the agent run so
  every prompt, tool call, retrieval, specialist call, and decision, across both the chatbot and the
  researcher, is captured as one durable trace, with the session, user, sources, and cost attached.
  Then we open the dashboard and reconstruct a single past answer end to end. The debugger stays; the
  audit trail joins it."
- Visual: the audit-alongside-debugger diagram with a "you are here" marker on the dashed Langfuse rail
  and an arrow pointing to it labelled "Video 2: wire Langfuse (langfuse_audit.py, audit_handler)". No
  new diagram (callback to the Slide 8 diagram).

## Deliverables

- **Before slides (HTML deck)**: `module_6_5/video_1/before/slides/` (the ~13-slide concept deck above;
  before side only, no after/slides)
- **Diagram 1**: `plans/module6_5/video_1/diagrams/debug_trace_vs_audit_trail.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)
- **Diagram 2**: `plans/module6_5/video_1/diagrams/audit_alongside_debugger.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-only concept video; the app is unchanged from finished Module 6.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 2: hook, where we are on the journey | 3 min | Slides (presented) |
| Slides 3 to 6: the problem felt (the empty trace tree), naming it, why medicine needs it | 7 min | Slides (presented) |
| Slides 7 to 8: the two diagrams (debug vs audit; the audit rail alongside, both agents) | 7 min | Slides + 2 diagrams |
| Slides 9 to 11: the four gaps as the Video 2 spec, what stays, the replay payoff | 5 min | Slides (presented) |
| Slides 12 to 13: honest cost note, bridge to Video 2 | 3 min | Slides (presented) |
| **Total** | **~25 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only concept video: sub_folders = [slides]. There is no concept
notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no cells, no `# None`
teaching cells, and no 4-beat concept arc in notebook form. The two teaching devices are the
debugging-trace-versus-audit-trail contrast diagram (Slide 7) and the audit-trail-alongside-the-kept-
debugger diagram spanning both agents (Slide 8), both indexed in the Context section. The 4-beat arc,
the bare `# None` rule, and Beat 4 app-continuity all apply only when `notebooks` is a declared
sub-folder, which it is not here. The next Module 6.5 video that ships code is Video 2 (wire-langfuse);
the first audit code arrives with that build (`medassist/observability/langfuse_audit.py`
`audit_handler()` / `audit_context()`).

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: separate DEBUGGING observability (why a run was slow or
      wrong, developer, now, disposable) from an AUDIT TRAIL (who asked what, what the agent did, what
      sources, why, kept and searchable for a reviewer) and motivate the optional Module 6.5
      (slides-only concept video).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (slides-only concept video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out == the finished Module 6
      symbols (no delta), with the reason (concept slide; Module 6.5 code starts in Video 2 with
      langfuse_audit.py audit_handler / audit_context); matches DoD V1.0.
- [ ] before/app == prior after/app continuity recorded: Module 6.5 app dir is a byte-for-byte copy of
      the finished Module 6 app; this video changes nothing, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (13 slides), not just an outline.
- [ ] Exactly two diagrams, each indexed in Context with all three fields (slug, path, description):
      debug_trace_vs_audit_trail.mmd and audit_alongside_debugger.mmd, both under
      plans/module6_5/video_1/diagrams/.
- [ ] The two `<!-- DIAGRAM: -->` placeholders (Slides 7 and 8) match the two diagram-index entries
      (2 placeholders, 2 indexed diagrams).
- [ ] Diagram 1 contrasts the in-memory debug trace tree (request_trace Span tree, RAM only, cleared by
      reset_traces) against a durable searchable audit trail (session, user, timestamp, prompts, tools,
      retrievals, specialist calls, SOURCES, COST), naming the four gaps; Diagram 2 shows the Langfuse
      audit rail attaching ALONGSIDE the kept observability/trace.py debugger across BOTH agents
      (app.py respond -> chatbot answer -> delegate_to_researcher -> researcher research).
- [ ] Problem-first framing present: the tracer the learner trusts returns an empty get_trace_tree() to
      a reviewer's months-later question (Slide 3) and falls short on four named gaps (Slide 4); the
      gap is felt before the audit-trail fix is introduced.
- [ ] "A debugging trace is not an audit trail" named explicitly (Slide 5) and the audit-trail fix
      introduced (Slides 6 to 8), naming Langfuse and langfuse_audit.py / audit_handler as the target.
- [ ] The four gaps are named as the Video 2 spec (Slide 9: durable, searchable, identified
      session/user, source + cost aware) and the replay payoff is stated (Slide 11: reconstruct one
      past answer step by step in the Langfuse dashboard).
- [ ] Honest cost caveat present: the audit record is itself stored medical data that must be secured,
      retained correctly, and kept free of detail it should not hold (Slide 12), motivating structured
      session/user/sources/cost metadata over raw logging.
- [ ] Module 6 symbols named by exact name where referenced (build_chatbot / answer,
      delegate_to_researcher, build_researcher / research, build_medassist, app.py respond, and the
      tracer trace / request_trace / delegate_span / researcher_span / get_trace_tree / reset_traces),
      and the target langfuse_audit.py audit_handler / audit_context named in App Delta as produced from
      Video 2 on.
- [ ] Medical scope framed as informational, not diagnostic; the felt-pain example is a regulated-review
      scenario (a reviewer asking, months later, what MedAssist told a patient about their medication
      and on what basis).
- [ ] Stack named matches the manifest (one NEW library, Langfuse, introduced in Video 2 not here; the
      inherited observability/trace.py tracer KEPT; OpenAI gpt-4o-mini via LiteLLM inherited); no
      SageMaker / get_execution_role on the main track; Bedrock only named for the deploy road, not used.
- [ ] No branding: no external training-company names appear anywhere in the slide content.
- [ ] Recording timing reasonable for one video (~25 min, within 20 to 40 for a concept opener).
- [ ] Wrap-up bridges to Video 2 (wire Langfuse for full reasoning traces: build langfuse_audit.py,
      attach audit_handler across both agents, replay one answer in the dashboard).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators in
      authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://langfuse.com/docs/audit-logs - kryla wsk (tavily) fetch confirmed Langfuse's audit logging
   system "provides comprehensive tracking of all system activities, capturing detailed information
   about who performed what actions, when they occurred, and what changed." Grounds the Slide 5 / Slide
   7 definition of an audit trail as a durable record of who-did-what-when, distinct from a debugging
   trace, and confirms Langfuse (named for Video 2) is the audit-trail tool the module wires.
2. https://langfuse.com/security/hipaa - kryla wsk (tavily) result: "Langfuse Cloud is aligned with
   HIPAA, enabling healthcare organizations and partners to use Langfuse while adhering to the
   requirements" (BAA available). Grounds Slides 6 and 12: a medical deployment needs HIPAA-aligned
   audit tooling, and the audit record is itself protected data that must be secured/retained.
3. https://intuitionlabs.ai/articles/eu-ai-act-high-risk-compliance-pharma-medical-devices - kryla wsk
   (tavily) result snippet: the EU AI Act (Regulation (EU) 2024/1689) governs AI in pharmaceutical and
   medical-device settings as high-risk, requiring traceability/auditability and transparency. Grounds
   Slide 6's claim that regulated clinical settings require showing HOW an answer was reached, not just
   THAT one was given.
4. https://cubeapm.com/blog/log-management-2026 - kryla wsk (tavily) result: in ephemeral environments
   (e.g. Kubernetes pods) "they disappear, and local logs disappear" unless shipped to durable storage,
   and durable retention is what makes observability persist beyond process termination. Grounds the
   Slide 3 / Slide 4 felt pain that the in-memory tracer (request_trace spans in RAM, cleared by
   reset_traces) holds nothing after the process exits, so get_trace_tree() returns [] for a past run.
5. https://www.braintrust.dev/articles/how-to-track-llm-costs-2026 - kryla wsk (tavily) result: robust
   LLM cost tracking requires per-trace attribution because "token spend often hides inside long
   prompts, retries, agent loops, and tool calls," and the provider invoice alone cannot attribute it;
   the fix is tagging every call/trace with identity metadata. Grounds the Slide 9 spec that each audit
   trace must carry session, user, sources, and COST (reusing the Module 4 budget cost figure in
   Video 2), since the debugging tracer records no durable cost.
6. https://mlflow.org/articles/what-is-agent-observability - kryla wsk (tavily) result: agent
   observability in 2026 models a run as a connected trace for debugging/evaluation/monitoring, which
   is exactly the developer-facing role our lightweight tracer already fills. Grounds the Slide 5
   distinction that what we built is DEBUGGING observability, and an audit trail is a separate artifact
   with a separate audience (reviewers/auditors).
7. https://www.confident-ai.com/blog/best-ai-observability-tools-for-healthcare-companies-2026 - kryla
   wsk (tavily) result: healthcare AI teams in 2026 evaluate observability tools specifically for
   HIPAA-aligned audit-trail features (traceability, retention, governance), confirming that a durable
   audit trail (not just debugging tracing) is the recognized requirement for a medical deployment.
   Grounds the Slide 6 / Slide 10 framing that the audit trail is a deployment deliverable, invisible
   to the patient but essential to the operator.
