# Module 6 Video 1: When One Agent Is Not Enough - Build Plan

> Title (recording): "When One Agent Is Not Enough"
> Slug: when-one-agent-not-enough
> sub_folders: [slides]   (slides only; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Module 5, MedAssist is ONE agent that does everything. As code, the inherited finished
Module 5 app exposes a single integrated entry point `agent/medassist.py` `build_medassist()` (the
LangGraph agent the model drives, built on `agent/graph.py` `build_agent()`), with its full toolset
wired in: `tools/web_search.py` `web_search()`, `rag/remote.py` `remote_retrieve()` (Pinecone +
Haystack) and the other RAG sources, the `specialists/` classifier and summarizer, `tools/schemas.py`
`tool_spec()`, the memory layer (mem0 plus the messages list), the `guardrails/policy.py` input and
output checks, `observability/trace.py` `trace`, `agent/budget.py` `budget_guard()`, the LiteLLM
client, and `app.py` `respond()` driving the same Gradio window the course has used since Module 1.

In the COURSE NARRATIVE, that one agent has grown capable but heavy. When a question needs genuine
DEEP RESEARCH (many web searches, several retrievals, synthesis across sources), the single agent
does all of that work INLINE, in the middle of the conversation. Every raw search result and every
retrieved passage piles into its own context window. The turn gets slow, the context fills with
intermediate junk, and that junk lingers and slows every later turn in the same chat. The agent is
not broken; it is doing too much in one place.

This video is the opening concept slide of Module 6, the DECOUPLE-INTO-TWO-AGENTS module. It writes
no code. Its single job is to install one mental model: a single agent is the right DEFAULT, and you
reach for a SECOND agent only when the single one VISIBLY STRUGGLES. The fix this module builds is
the supervisor / sub-agent pattern: a conversational CHATBOT (the inherited `build_medassist` agent)
that talks to the user, and a dedicated RESEARCHER sub-agent it calls only when a topic truly needs
digging. The researcher runs in its OWN clean context window, returns a synthesized cited brief, and
the chatbot folds that brief into its answer without ever absorbing the raw research mess.

The key insight the learner leaves with: splitting into two agents is a deliberate engineering move
with real upside AND real cost. The upside is CONTEXT ISOLATION (the researcher's many searches stay
out of the chatbot's context, so the conversation stays fast and focused) and SEPARATION OF CONCERNS
(a specialist tuned for deep digging). The cost is COORDINATION and MONEY: a second agent means a
handoff to design, a typed contract to keep them from misunderstanding each other, a policy for WHEN
to delegate, timeouts and a budget and a fallback for when the researcher is slow or fails, and one
trace that spans both agents. Reach for the second agent only when one agent cannot keep up, and pay
those costs on purpose.

The learner should FEEL the gap first: the single agent the course has built for five modules works,
yet on a hard research question it grinds, and the next turn is slower because the last one's clutter
is still in its head. Ask "should every question really run all that research inline, in the same
context the user is chatting in?" and the honest Module 5 answer is no. Module 6 gives a better one:
hand the deep digging to a researcher that works in its own context and hands back only the brief.

**Coordination with Module 5 (continuity)**: This is the first video of Module 6. Module 6's app dir
began as a byte-for-byte copy of the finished Module 5 app, so `before/app` of this video equals the
finished Module 5 `after/app`. This video adds no code, so `after/app` equals `before/app` equals the
finished Module 5 app. The continuity gate is satisfied: `app_artifact_in` equals the finished
Module 5 symbols and `app_artifact_out` is identical (no delta). This matches DoD row V1.0
("No app delta. before/app == after/app == the finished Module 5 app. No code, no test.").

**Coordination with Video 2 (single-agent-struggles)**: This video hands forward only the mental
model and the two-agent vocabulary, not code. Video 2 writes the first real Module 6 code,
`medassist/agents/struggle_probe.py` with `deep_probe()`, which runs a research-heavy question
through the inherited single `build_medassist` agent and RECORDS the step count, latency, and context
growth, turning the felt pain this slide names into a measured number. Nothing here is a dependency
Video 2 imports; the two diagrams authored here (the single-agent-doing-everything before/after and
the upside-versus-cost balance of a second agent) are the reference images the instructor calls back
to as the module builds the chatbot / researcher split across videos 2 to 10.

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs nothing. It
  is a presented slide deck. No Colab, no installs, no keys, no live coding.
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM (inherited from
  Modules 2 to 5). Not called in this video. Named only when explaining that BOTH agents will run on
  the same LiteLLM client, so the researcher is just another agent behind the same swappable model
  boundary, and that the epilogue points both at Claude on Bedrock unchanged.
- **Library choices**: none installed or imported this video. Module 6 adds NO new library; it uses
  the LangGraph agent the course already has (`create_react_agent` / `build_agent` /
  `build_medassist`), wrapping a second `create_react_agent` (the researcher) as a single tool the
  chatbot calls, with a Pydantic v2 typed handoff (`BaseModel` is already in the stack). The deck
  NAMES this stack so the learner hears that nothing new is installed, only that a second agent is
  added behind the same tools.
- **Dataset / source choices**: none loaded. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is the same corpus the
  researcher's remote RAG will reach; named only as the thing the researcher digs through on a deep
  question, not loaded here.
- **App artifact**: carried IN = the finished Module 5 symbols [`build_medassist`, `build_agent`,
  `web_search`, `remote_retrieve`, `tool_spec`, `trace`, `budget_guard`, the `specialists/`
  classifier and summarizer, the mem0 memory, `check_input` / `check_output`, `app.py` `respond`];
  produced OUT = IDENTICAL (no app delta; this is a concept slide). The destination this module
  builds toward, named on the closing slide so the learner has the target in mind, is the two-agent
  split: `agents/medassist.py` `build_chatbot()` plus its `delegate_to_researcher` tool, and
  `agents/researcher.py` `build_researcher()` / `research()`, with the `agents/contract.py`
  `ResearchRequest` / `ResearchBrief` typed handoff between them.
- **Diagram index** (one concept, taught with two diagrams):
  - Diagram slug: `one_agent_to_chatbot_researcher.mmd`
  - Diagram path: `plans/module6/video_1/diagrams/one_agent_to_chatbot_researcher.mmd`
  - Description: The split, as a BEFORE / AFTER split panel. LEFT panel titled "Module 5: one agent
    does everything": a single central node `build_medassist()` with the user / Gradio `app.py
    respond()` on one side and ALL its work hanging off it INLINE: `web_search` (drawn firing several
    times), `remote_retrieve` (firing several times), the specialists, memory, guardrails. A speech
    bubble over the agent reads "deep research happens here, in the same context the user chats in",
    and a small "context" bar attached to the agent is shown FULL / overflowing with little
    "raw result" chips, captioned "every search result piles into the chat context; the next turn is
    slower." RIGHT panel titled "Module 6: a chatbot that delegates to a researcher": the SAME
    `build_medassist`-derived agent, now relabelled the CHATBOT (`build_chatbot()`), still talking to
    the Gradio window, but the deep work is gone from its context. One arrow labelled
    `delegate_to_researcher` runs from the chatbot to a SEPARATE node `build_researcher()` that has
    its OWN small context bar and its own `web_search` + `remote_retrieve` loop; one arrow back to the
    chatbot is labelled `ResearchBrief (cited)`. The chatbot's context bar is now SMALL and clean,
    captioned "the researcher's searches stay in the researcher's context; the chat stays fast." This
    is the first teaching device of the video.
  - Diagram slug: `second_agent_upside_vs_cost.mmd`
  - Diagram path: `plans/module6/video_1/diagrams/second_agent_upside_vs_cost.mmd`
  - Description: The deliberate-trade-off balance, as a two-pan scale (or a two-column split) with the
    rule "split only when one agent visibly struggles" written across the top as the fulcrum. LEFT pan
    titled "What the second agent BUYS you": three cards: (1) "Context isolation: the researcher's
    many searches run in a CLEAN, separate context window, so the chat does not bloat"; (2)
    "Separation of concerns: a specialist tuned for deep digging, the chatbot stays light and
    conversational"; (3) "Stateless per call: fresh context every research run, no leftover clutter".
    RIGHT pan titled "What the second agent COSTS you", with each cost tagged by the Module 6 video
    that pays for it: (1) "A handoff / contract to design so they do not misunderstand each other
    (v3, v7)"; (2) "A policy for WHEN to delegate, or simple chats get slow (v6)"; (3) "Timeout +
    budget + fallback so a slow or failing researcher cannot hang the chat (v8)"; (4) "More tokens
    and latency from coordination, and one trace that must span both agents (v9, v10)". A footnote
    reads "two agents is more power AND more moving parts; reach for the second one ONLY when the
    single agent cannot keep up", and a small banner at the bottom reads "v10: the two-agent MedAssist
    scored in Gradio against the Module 4 single-agent baseline." This is the second teaching device
    of the video.

## App Delta

This video has NO `app` sub-folder change. It is the slides-only concept opener for the module. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an
omission. This matches DoD Video 1 (V1.0): "No app delta. before/app == after/app == the finished
Module 5 app. No code, no test."

What `before/app/` already contains (== finished Module 5 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` `build_medassist()` (the ONE integrated agent the module splits into
  a chatbot plus a researcher), built on `medassist/agent/graph.py` `build_agent()`.
- `medassist/tools/web_search.py` `web_search()` and `medassist/rag/remote.py` `remote_retrieve()`
  (the web + remote RAG tools the researcher will own), plus `medassist/tools/schemas.py`
  `tool_spec()` (the spec helper the chatbot uses to register the delegate tool).
- the `medassist/specialists/` classifier and summarizer, the mem0 memory layer plus the messages
  list, and `medassist/guardrails/policy.py` `check_input()` / `check_output()` (everything the
  chatbot keeps).
- `medassist/observability/trace.py` `trace` (the hook Module 6 grows into one cross-agent span) and
  `medassist/agent/budget.py` `budget_guard()` (reused as the researcher's research budget).
- `medassist/app.py` `respond(message, history)` and the Gradio `demo` (the running UI that stays the
  front end while Module 6 changes what happens behind it).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished Module 5 app. The Module 6 code
  artifact chain begins in Video 2 with `medassist/agents/struggle_probe.py` `deep_probe()` (the
  felt-pain measure), then the two-agent split grows across videos 3 to 10
  (`agents/contract.py`, `agents/researcher.py`, `agents/medassist.py` `build_chatbot()` plus
  `delegate_to_researcher`, `agents/delegate_policy.py`, `agents/researcher_guard.py`).

- **app_artifact_in** = [`build_medassist`, `build_agent`, `web_search`, `remote_retrieve`,
  `tool_spec`, `trace`, `budget_guard`, the `specialists/` classifier and summarizer, the mem0
  memory, `check_input`, `check_output`, `app.py` `respond`] (the finished Module 5 app, copied in).
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; concept slide only). The named
  TARGET the module builds toward is the two-agent split: `agents/medassist.py` `build_chatbot()`
  with its `delegate_to_researcher` tool, `agents/researcher.py` `build_researcher()` / `research()`,
  and the `agents/contract.py` `ResearchRequest` / `ResearchBrief` typed handoff (first code in
  Video 2), stated on the deck so the learner carries the destination forward.

(This is the demo/slide-only case named in CLAUDE.md: a slides-only concept video has only
`before/slides/`. sub_folders = [slides]. No notebook, so the 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_6/video_1/before/slides/`), presented on camera, not filled in.
There is no after/slides. One concept ("one agent is the right default; reach for a second agent only
when the single one visibly struggles, and pay its coordination and cost on purpose"), taught with
the two diagrams above. The deck is short (~13 slides) because it is a concept opener and the module
map: it frames the felt problem, delivers the two diagrams, and previews the two-agent work mapped to
videos. Full slide content, slide by slide, is below (this is the descriptive content `/build-video`
turns into the HTML deck; do not re-outline, build these slides).

### Slide 1 - Title and hook
- Title: "When One Agent Is Not Enough"
- Body: "For five modules we have built ONE agent, and we have made it good: it reasons in a loop,
  picks the right tool, retrieves from a medical library, remembers, stays safe, and watches its own
  cost. One agent has carried us a long way, and most of the time one agent is exactly right. But
  there is a kind of question that makes even a good single agent strain, the deep research question
  that needs many searches and a lot of digging. In this module we learn when to stop asking one
  agent to do everything, and how to hand the hardest work to a second agent built for it."
- Visual: the MedAssist Gradio window the course has used since Module 1, with a single large agent
  icon behind it labelled `build_medassist`, and a thought bubble overflowing with little search-
  result chips. No diagram (the diagram is Slide 7).

### Slide 2 - Where we are on the journey
- Title: "From one capable agent to a coordinated pair"
- Body (three short lines):
  - "Modules 2 to 3: the agent, its tools, and a real retrieval brain."
  - "Modules 4 to 5: fold it all into ONE coherent agent, build_medassist, scored in Gradio."
  - "Module 6: split off a researcher the chatbot calls only when a question truly needs digging,
    and handle the cost of a second agent."
- Visual: a journey strip (Modules 2 to 3 box -> Modules 4 to 5 box -> Module 6 box), the Module 6
  box highlighted and labelled "two agents." No new diagram (callback only).

### Slide 3 - The problem, felt: deep research jams the one agent
- Title: "One agent, doing deep research in the middle of a chat"
- Body: "Here is where the single agent strains. A patient asks something that needs real digging, the
  latest guidance on a treatment, say. Our one agent does what it always does: it runs a web search,
  then another, then a few retrievals, then more, all INLINE, in the same turn, in the same context
  the user is chatting in. Every raw result, every retrieved passage, gets stuffed into its context
  window. The turn drags. And it gets worse, because that pile of raw research does not go away, it
  sits in the context and slows the NEXT turn too. The agent is not broken. It is doing too much in
  one place."
- Visual: a single agent node with five or six `web_search` / `remote_retrieve` calls fanning out
  inline, a context bar beside it filling up red with "raw result" chips, and a small clock showing a
  long turn. No diagram yet (the diagrams are Slides 7 and 8).
- On-camera note: keep this concrete and felt. The learner built this exact agent over five modules
  and should recognize that asking it to do deep research inline is what makes it grind.

### Slide 4 - The problem, felt: the clutter lingers and the chat slows
- Title: "The research clutter never leaves the chat"
- Body: "The hidden cost is the leftover. A model only has so much context, and once a deep-research
  turn has packed it with raw search dumps, every later turn in that conversation is reading past all
  of it. Answers get slower and a little less focused, not because the next question is hard, but
  because the last one's mess is still in the agent's head. You can FEEL a chat get sluggish after one
  heavy research question. That is the single agent paying, turn after turn, for work it did once."
- Visual: a left-to-right strip of three chat turns, each agent context bar fuller and redder than the
  last, with a small "still carrying turn 1's research" tag on turns 2 and 3. No diagram (the diagrams
  are Slides 7 and 8).
- On-camera note: this is the felt pain that Video 2 will MEASURE (step count, latency, context
  growth) with deep_probe; name it here so the number lands later.

### Slide 5 - Naming the fix: the supervisor and sub-agent pattern
- Title: "The pattern: a chatbot that delegates to a researcher"
- Body: "This problem has a well-known shape and a well-known fix. It is the supervisor and sub-agent
  pattern. You keep one agent as the conversational front, the CHATBOT, the one that talks to the
  user. And you give it a single tool: hand a hard research question to a second agent, the
  RESEARCHER, that does the digging in its OWN context and hands back a short, cited brief. The
  chatbot never sees the raw search mess, only the finished brief. The deep work moves out of the
  conversation's context and into a specialist's."
- Visual: a clean two-box sketch, CHATBOT box (talking to a user) with one arrow labelled
  "delegate" to a RESEARCHER box (with its own little search loop) and one arrow back labelled
  "cited brief." The full picture is the next-but-one slide. No new diagram yet.
- On-camera note: say "supervisor and sub-agent" and "chatbot and researcher" as the same idea; name
  the pattern clearly, it is the thesis of the module.

### Slide 6 - The mechanic: the researcher is just a tool the chatbot calls
- Title: "How the handoff works: the researcher is one tool"
- Body: "Here is the mechanic, and it is simpler than it sounds. The researcher is its own agent, but
  to the chatbot it looks like a single tool, delegate_to_researcher. When the chatbot decides a
  question needs digging, it calls that tool, the researcher runs its own multi-step loop in a fresh,
  clean context, and returns a synthesized cited brief. Because the researcher runs STATELESS, a new
  context each call, none of its searching ever leaks back into the chat. The chatbot weaves the brief
  into its reply and moves on. We build this exact tool in Video 5."
- Visual: a labelled tool icon `delegate_to_researcher` on the chatbot, an arrow into a separate
  `build_researcher()` agent with a small "fresh context each call" tag, and an arrow back carrying a
  `ResearchBrief`. No new diagram yet (the full diagram is Slide 7).
- On-camera note: name delegate_to_researcher and build_researcher here so the learner hears the
  targets before the diagram and again when the module builds them.

### Slide 7 - The first diagram: one agent becomes a chatbot and a researcher
- Title: "Before and after: one agent to two"
- Body: "Here is the whole move in one picture. On the left, Module 5 as it is: one agent,
  build_medassist, doing deep research inline, its context filling with raw results that slow every
  turn. On the right, where Module 6 takes us: the same agent becomes the chatbot, and the deep work
  moves into a separate researcher it calls as a tool. The researcher's many searches run in the
  researcher's context; the chat stays small and fast. Same Gradio window, same user, very different
  load behind the scenes."
- Visual: THE first diagram of this video.
  - `<!-- DIAGRAM: one_agent_to_chatbot_researcher -->`
  - [View diagram](video_1/diagrams/one_agent_to_chatbot_researcher.mmd)
  - This is the first primary teaching device. A before/after split: LEFT, the single
    `build_medassist()` agent doing `web_search` / `remote_retrieve` inline with an overflowing
    context bar; RIGHT, the `build_chatbot()` agent delegating via `delegate_to_researcher` to a
    separate `build_researcher()` that owns the searching and returns a cited `ResearchBrief`, the
    chatbot's context now small and clean. Full description in the Diagram index above.
- On-camera note: point at the LEFT panel's full context bar first and let the bloat land before
  revealing the RIGHT; stress "the searches move, the chat stays light."

### Slide 8 - The second diagram: a second agent buys you something and costs you something
- Title: "Two agents: more power, more moving parts"
- Body: "A second agent is not a free win, and pretending it is gets people in trouble. So here is the
  honest balance. On one side, what it buys you: context isolation, so the researcher's searches stay
  out of the chat; separation of concerns, a specialist for digging and a light chatbot for talking;
  and a fresh context every research run. On the other side, what it costs you, and each cost is a
  video in this module: a handoff and a typed contract so the two do not misunderstand each other, a
  policy for WHEN to delegate so simple chats stay fast, a timeout and budget and fallback so a slow
  researcher cannot hang the chat, and more tokens and one trace that has to span both agents. The
  rule across the top says it: split only when one agent visibly struggles."
- Visual: THE second diagram of this video.
  - `<!-- DIAGRAM: second_agent_upside_vs_cost -->`
  - [View diagram](video_1/diagrams/second_agent_upside_vs_cost.mmd)
  - This is the second primary teaching device. A two-pan balance: LEFT pan the upside (context
    isolation, separation of concerns, stateless per call); RIGHT pan the cost, each tagged with the
    Module 6 video that pays for it (handoff/contract v3 + v7, delegate policy v6, timeout/budget/
    fallback v8, coordination cost + one cross-agent trace v9 + v10), with the fulcrum rule "split
    only when one agent visibly struggles." Full description in the Diagram index above.
- On-camera note: walk the two pans once; the point is that the learner sees the WHOLE module as
  paying down the costs of the second agent, and knows every later video buys back one cost.

### Slide 9 - The costs, mapped to videos (part 1): the handoff and the trigger
- Title: "Designing the split: contract and when to delegate"
- Body: "Look closer at the first costs. Two agents have to agree on what they pass each other, so we
  DESIGN the handoff before we wire anything: what the chatbot sends in and what the researcher sends
  back. We measure the pain first in Video 2, sketch the contract in Video 3, build the researcher
  alone in Video 4, then give the chatbot its delegate tool in Video 5. And because delegating
  EVERYTHING would slow simple chats as much as delegating nothing would weaken hard ones, Video 6
  sets the policy for when to call the researcher at all."
- Visual: a five-row mini table (cost / the work / video): measure the struggle (v2), design the
  contract (v3), researcher in isolation (v4), delegate tool (v5), when-to-delegate policy (v6). No
  new diagram (a labelled list; the diagram is Slide 8).

### Slide 10 - The costs, mapped to videos (part 2): typed, safe, observable, scored
- Title: "Making the pair reliable: typed, guarded, traced, scored"
- Body: "Now the costs about reliability. Loose prose between agents is where multi-agent systems
  quietly break, so Video 7 makes the handoff TYPED, a structured request in and a structured cited
  brief out, rejected if malformed rather than silently misused. Video 8 wraps the researcher in a
  timeout, a research budget, and a fallback, so a slow or failing researcher never hangs the chat.
  Video 9 makes one trace follow a request from the chatbot down into the researcher's steps. And
  Video 10 runs the two-agent MedAssist in Gradio and scores it against the Module 4 single-agent
  baseline, proving deep questions got stronger while simple ones stayed fast."
- Visual: a four-row mini table (cost / the work / video): typed handoff (v7), timeout + budget +
  fallback (v8), one cross-agent trace (v9), scored in Gradio vs the Module 4 baseline (v10). No new
  diagram (a labelled list).
- On-camera note: stress that the typed contract and the guard are what separate a reliable pair from
  two agents that drift apart; these are the costs people skip and regret.

### Slide 11 - The payoff: a two-agent MedAssist, scored
- Title: "Where this lands: stronger on research, just as fast on chat"
- Body: "And then we close the loop, the way every module does. In the last video we run the full
  two-agent MedAssist in the same Gradio window, on the same probe set, side by side with the single-
  agent baseline from Module 4. Deep research questions come back stronger, with cited briefs the
  single agent struggled to assemble. And simple questions are no slower, because the policy keeps
  them on the fast direct path and never wakes the researcher. That is the whole point of the split,
  proven on screen."
- Visual: a compact strip, "one agent (build_medassist) -> chatbot + researcher (delegate_to_
  researcher) -> scored in Gradio vs Module 4 baseline (v10)", with a small note "Gradio has been the
  front end since Module 1 and stays the front end." No new diagram (a labelled strip).

### Slide 12 - Honest note: do not reach for a second agent too soon
- Title: "The caution: one agent until it cannot keep up"
- Body: "One honest caveat, because this is easy to overdo. A second agent is not automatically
  better. The coordination between two agents costs real tokens and real latency, and badly split
  agents misunderstand each other and produce worse answers than one agent would have. The industry
  warning is blunt: most production systems are one agent, and the ones that add more keep it to two
  or three with a clean contract between them. So the rule for the whole module is, reach for the
  researcher only when the single agent VISIBLY struggles, the deep research case, and answer
  everything else directly. We split deliberately, not by default."
- Visual: a small two-row table, "you gain -> context isolation, a specialist, a fast chat" and
  "you owe -> a contract, a delegate policy, timeouts, a budget, one trace, more tokens", with a
  "split only when one agent struggles" tag. No new diagram.
- On-camera note: this keeps the teaching honest and sets up exactly why v3, v6, v7, and v8 exist;
  name the "one agent by default" rule clearly.

### Slide 13 - Where we go next
- Title: "Next: watch the single agent struggle"
- Body: "Enough framing. In the next video we make the pain real and measurable. We hand the current
  single agent, build_medassist, a genuinely research-heavy question and watch it run search after
  search inline, recording the step count, the latency, and how its context grows. Seeing the one
  agent strain on a number, not just a feeling, is what earns the split we spend the rest of the
  module building."
- Visual: the one-agent-to-chatbot-researcher diagram with a "you are here" marker on the LEFT panel
  and an arrow toward the RIGHT panel labelled "Video 2: measure the single agent's struggle
  (deep_probe)". No new diagram (callback to the Slide 7 diagram).

## Deliverables

- **Before slides (HTML deck)**: `module_6/video_1/before/slides/` (the ~13-slide concept deck above;
  before side only, no after/slides)
- **Diagram 1**: `plans/module6/video_1/diagrams/one_agent_to_chatbot_researcher.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)
- **Diagram 2**: `plans/module6/video_1/diagrams/second_agent_upside_vs_cost.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-only concept video; the app is unchanged from finished Module 5.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 2: hook, where we are on the journey | 3 min | Slides (presented) |
| Slides 3 to 4: the problem felt (deep research jams the one agent, clutter lingers) | 5 min | Slides (presented) |
| Slides 5 to 8: the pattern, the mechanic, the two diagrams | 8 min | Slides + 2 diagrams |
| Slides 9 to 11: the costs mapped to videos, the payoff | 5 min | Slides (presented) |
| Slides 12 to 13: honest caution, bridge to Video 2 | 3 min | Slides (presented) |
| **Total** | **~24 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only concept video: sub_folders = [slides]. There is no concept
notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no cells, no `# None`
teaching cells, and no 4-beat concept arc in notebook form. The two teaching devices are the
one-agent-to-chatbot-researcher before/after diagram (Slide 7) and the second-agent upside-versus-cost
balance diagram (Slide 8), both indexed in the Context section. The 4-beat arc, the bare `# None`
rule, and Beat 4 app-continuity all apply only when `notebooks` is a declared sub-folder, which it is
not here. The next Module 6 video that ships code is Video 2 (single-agent-struggles); the first
Module 6 code arrives with that build (`medassist/agents/struggle_probe.py` `deep_probe()`).

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: a single agent is the right default, but deep research
      inline bloats its context and slows the chat; introduce the supervisor / sub-agent (chatbot +
      researcher) pattern and the caution that a second agent adds coordination and cost, so split
      only when one agent visibly struggles (slides-only concept video).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (slides-only concept video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out == the finished
      Module 5 symbols (no delta), with the reason (concept slide; Module 6 code starts in Video 2 with
      deep_probe, the split grows across v3 to v10); matches DoD V1.0.
- [ ] before/app == prior after/app continuity recorded: Module 6 app dir is a byte-for-byte copy of
      the finished Module 5 app; this video changes nothing, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (13 slides), not just an outline.
- [ ] Exactly two diagrams, each indexed in Context with all three fields (slug, path, description):
      one_agent_to_chatbot_researcher.mmd and second_agent_upside_vs_cost.mmd, both under
      plans/module6/video_1/diagrams/.
- [ ] The two `<!-- DIAGRAM: -->` placeholders (Slides 7 and 8) match the two diagram-index entries
      (2 placeholders, 2 indexed diagrams).
- [ ] Diagram 1 shows the before (one build_medassist agent doing web_search / remote_retrieve inline
      with an overflowing context) and after (build_chatbot delegating via delegate_to_researcher to a
      separate build_researcher that returns a cited ResearchBrief, chat context now small); Diagram 2
      shows the upside (context isolation, separation of concerns, stateless per call) versus the cost
      (contract v3/v7, delegate policy v6, timeout/budget/fallback v8, coordination + one trace v9/v10)
      with the "split only when one agent struggles" rule.
- [ ] Problem-first framing present: the single agent does deep research inline and its context fills
      (Slide 3) and that clutter lingers and slows later turns (Slide 4); the gap is felt before the
      two-agent fix is introduced.
- [ ] The supervisor / sub-agent (chatbot + researcher) pattern named explicitly (Slide 5) and the
      delegate-to-researcher mechanic introduced (Slides 6 to 7), naming build_chatbot,
      build_researcher, and delegate_to_researcher as the targets.
- [ ] The costs of a second agent are mapped to the Module 6 videos (Slides 9 to 10: measure v2,
      contract v3, researcher in isolation v4, delegate tool v5, when-to-delegate v6, typed handoff v7,
      timeout/budget/fallback v8, one cross-agent trace v9) and the v10 scored payoff is stated
      (Slide 11).
- [ ] Honest caution present: a second agent is not automatically better, coordination costs tokens
      and latency, most production systems stay at one to three agents; split only when one agent
      visibly struggles (Slide 12).
- [ ] Module 5 symbols named by exact name where referenced (build_medassist, build_agent, web_search,
      remote_retrieve, tool_spec, trace, budget_guard, the specialists classifier/summarizer, mem0
      memory, check_input / check_output, app.py respond), and the targets build_chatbot,
      build_researcher, delegate_to_researcher, ResearchRequest / ResearchBrief named in App Delta as
      produced from Video 2 on.
- [ ] Medical scope framed as informational, not diagnostic; the felt-pain example uses a plain
      medical research question (the latest guidance on a treatment) run through the single agent.
- [ ] Stack named matches the manifest (no NEW library; LangGraph build_agent / create_react_agent /
      build_medassist, a second create_react_agent wrapped as one tool, Pydantic v2 BaseModel for the
      typed handoff, LiteLLM for both agents' models, web_search + remote_retrieve, the trace hook, the
      budget_guard, Gradio; OpenAI gpt-4o-mini via LiteLLM inherited); no SageMaker / get_execution_role
      on the main track; Bedrock only named for the epilogue road, not used.
- [ ] No branding: no external training-company names appear anywhere in the slide content.
- [ ] Recording timing reasonable for one video (~24 min, within 20 to 40 for a concept opener).
- [ ] Wrap-up bridges to Video 2 (watch the single agent struggle: measure the step count, latency,
      and context growth with deep_probe).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://docs.langchain.com/oss/python/langchain/multi-agent/subagents
   - In the subagents architecture a central main agent (the supervisor) coordinates subagents by
   CALLING THEM AS TOOLS; subagents are STATELESS (they do not remember past interactions, the main
   agent holds the conversation memory), which gives CONTEXT ISOLATION: each subagent invocation works
   in a CLEAN context window, preventing context bloat in the main conversation. The core mechanism
   wraps the subagent as a tool whose body calls subagent.invoke({"messages": [...]}) and returns
   result["messages"][-1].content. "For simpler cases with just a few tools, use a single agent."
   Grounds the Slide 5 to 7 supervisor / sub-agent framing, the Slide 6 "researcher is one stateless
   tool" mechanic, the Slide 8 context-isolation upside, and the App Delta agent-as-tool note.
2. https://docs.langchain.com/oss/python/langchain/multi-agent/subagents (context-engineering section)
   - "Subagents isolate context from the main agent to help avoid quickly entering the dumb zone. When
   your agent makes dozens of web searches or file reads, those large tool outputs would otherwise
   bloat the main context." Grounds the Slide 3 to 4 felt pain (deep research inline fills the agent's
   context and the clutter lingers, slowing later turns).
3. https://cognition.ai/blog/dont-build-multi-agents
   - Cognition argues most people should NOT build multi-agent systems: a divide-into-subagents
   architecture is "very fragile" because subagents act on conflicting implicit decisions and the
   final agent must reconcile their miscommunications; the simplest reliable choice is a single-
   threaded agent, and you only move beyond it for truly long tasks where the context window overflows,
   with a clean way to carry context across the boundary. Grounds the Slide 12 honest caution (do not
   reach for a second agent too soon; split only when one agent visibly struggles; keep the contract
   clean) and the Slide 8 cost pan (coordination is the price you pay on purpose).
4. https://learn.microsoft.com/azure/architecture/ai-ml/guide/ai-agent-design-patterns
   - Microsoft guidance: choose single agents when workflows follow predictable patterns within
   bounded contexts, which keeps systems maintainable; reach for multiple agents when distinct domains
   or specialized behaviors justify the coordination overhead. Grounds the Slide 1 to 2 and Slide 12
   "one agent is the right default" thesis and the deliberate-trade-off balance of Slide 8.
5. https://www.anthropic.com/engineering/built-multi-agent-research-system
   - Anthropic's multi-agent research system uses a LEAD agent that decomposes a query and delegates
   subtasks to RESEARCHER subagents, each given a clear objective, output format, and tool list, with
   the subagents working in parallel in their own context windows and returning condensed findings to
   the lead. Grounds the Slide 5 to 6 chatbot-delegates-to-a-researcher shape, the cited-brief return,
   and the App Delta target (build_chatbot delegating to build_researcher that returns a ResearchBrief).
6. https://reference.langchain.com/python/langgraph_supervisor/
   - The langgraph-supervisor tool-calling approach (the supervisor calls destination agents via
   handoff tools) "gives you more control over context engineering and is the recommended pattern in
   the LangChain multi-agent guide"; production multi-agent systems are typically small (two to three
   agents) and optimize for cost, latency, and operational simplicity. Grounds the Slide 8 and Slide 12
   note that real systems stay small and add a second agent deliberately, with one clean handoff.
