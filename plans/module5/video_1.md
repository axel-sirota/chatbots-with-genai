# Module 5 Video 1: Fine-Tuning and PEFT - Build Plan

> Title (recording): "Fine-Tuning and PEFT"
> Slug: finetuning-peft
> sub_folders: [slides]   (slides only; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Module 4, MedAssist is ONE integrated agent: every question goes through a single
front door. As code, the inherited finished Module 4 app exposes the one entry point
`agent/medassist.py` `build_medassist(tools=None, specialists=None)` and `run_medassist(user_message)`
(the composition root the Gradio app drives), with the OPTIONAL `specialists=` slot deliberately left
empty for this module to fill. It also has the tool registry helper `agent/medassist.py`
`default_tools()`, the tool schema helper `tools/schemas.py` `tool_spec()`, the source routing
`agent/routing.py` `route_source()`, the DeepEval harness `rag/eval.py` `run_eval()` (from Module 3),
the cost and latency accounting `agent/budget.py` `budget_guard` / `BudgetConfig` (from Module 4),
the model layer `llm/client.py` `chat(messages)` (LiteLLM since Module 2, default
`openai/gpt-4o-mini`), `config.py` `get_settings()`, and `app.py` `respond(message, history)` driving
`run_medassist` behind the Module 1 Gradio window.

The agent can already summarize a retrieved passage and classify a question today, by prompting that
big general model. On one example it looks fine. So Module 5 asks a sharper question: is the big
general model the RIGHT tool for a narrow, repeated job? Sometimes it is not. It is slow, it is costly
at scale, and it is inconsistent on jobs a small fine-tuned model does better and far cheaper. Module
5 fine-tunes two small specialists with PEFT and LoRA, a summarizer and a classifier, checks each in
isolation, then teaches the agent to DELEGATE the right task to the right specialist, and finally
proves with DeepEval numbers that the specialists earned their place.

This video is the opening concept slide of Module 5, the FINE-TUNING module. It writes no code. Its
single job is to install one mental model before any training begins: you do not always have to use a
giant general model. With fine-tuning you teach a SMALLER model to do one narrow thing well, and with
PEFT and LoRA you train only a tiny set of new parameters while the base weights stay FROZEN, which
makes it cheap enough for modest hardware. The slide also introduces the TWO shapes the module will
build, because fine-tuning is not one thing:

- a SEQUENCE-TO-SEQUENCE summarizer (FLAN-T5, an encoder-decoder that reads text and writes text);
- an ENCODER classifier (DistilBERT plus a classification head that reads text and picks a label).

These two shapes are the two main ways you adapt a model, and the module builds one of each so the
learner sees both. The slide previews where they land in code: they fill the empty `specialists=` slot
on `build_medassist`, registered later as the agent tools `summarize` and `classify`.

The key insight the learner leaves with: prompting a giant model solves most problems, but for a
narrow, high-volume job a small fine-tuned specialist is cheaper, faster, and more consistent, and
PEFT/LoRA makes that fine-tune affordable by freezing the base and training only small low-rank
adapters. Fine-tuning is not a monolith: there is a seq2seq shape and a classification-head shape, and
this module builds both.

The learner should FEEL the setup first: MedAssist looks fine summarizing one passage with the general
model, which is exactly why the cost is invisible. The honest question this opener plants is "what does
it cost to do that narrow job a thousand times?", and the answer ("a giant model billed per token is
the wrong tool for a narrow repeated job") is what the rest of the module measures and fixes. This is a
framing video: it names fine-tuning, PEFT, and LoRA, and it draws the two shapes, so every later video
in the module is "now we build the thing the opener promised."

**Coordination with Module 4 (continuity)**: This is the first video of Module 5. Module 5's app dir
began as a byte-for-byte copy of the finished Module 4 app, so `before/app` of this video equals the
finished Module 4 `after/app`. This video adds no code, so `after/app` equals `before/app` equals the
finished Module 4 app. The continuity gate is satisfied: `app_artifact_in` equals the finished Module 4
symbols and `app_artifact_out` is identical (no delta). This matches DoD row V1.0 ("No app delta.
before/app == after/app == the finished Module 4 app. No code, no test.").

**Coordination with Video 2 (generalist-wrong-tool)**: This video hands forward only the mental model
and the fine-tuning vocabulary (fine-tuning, PEFT, LoRA, the two shapes, the empty `specialists=`
slot), not code. Video 2 writes the first real Module 5 code, the NEW `medassist/specialists/` package
and `specialists/baseline.py` `generalist_baseline()`, which records what the generalist costs on the
summarize and classify jobs (the slow, costly baseline the module beats). Nothing here is a dependency
Video 2 imports; the two diagrams authored here (the prompting-versus-fine-tuned-specialist before/after,
and the two-fine-tuning-shapes map) are the reference images the instructor calls back to as videos 2
through 11 build, check, delegate, and measure the specialists.

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs nothing. It
  is a presented slide deck. No Colab, no installs, no keys, no live coding. The training that needs a
  GPU starts in Videos 4 and 7; this opener only frames it.
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM (inherited from Modules
  2 to 4; `llm/client.py` `chat`). Not called in this video. Named only as the general model the agent
  uses today for the narrow jobs, the one the fine-tuned specialists are meant to replace on those
  jobs.
- **Library choices**: none installed or imported this video. The deck NAMES the fine-tuning stack the
  module will use so the learner hears it once before any install: Hugging Face PEFT (`LoraConfig`,
  `get_peft_model`, `PeftModel`, `TaskType.SEQ_2_SEQ_LM` and `TaskType.SEQ_CLS`), Hugging Face
  transformers + datasets, and PyTorch. Web-validated current stable for the module: peft 0.19.1,
  transformers 5.12.1 (validated 2026-06-24 in the built reference app). The base models the module
  fine-tunes are `google/flan-t5-base` (summarizer; `flan-t5-small` for the smoke fixture) and
  `distilbert-base-uncased` (classifier).
- **Dataset / source choices**: none loaded. The medical training data (a summarization set in Video 3,
  a classification set in Video 6) is named only as what the specialists will learn from; nothing is
  downloaded in this opener. The MedQA corpus (HF mirror `MedRAG/textbooks`, referenced from repo-root
  `assets/medical_textbooks/`) is named only as the passages the summarizer will condense in production.
- **App artifact**: carried IN = the finished Module 4 symbols [`build_medassist`, `run_medassist`,
  `default_tools`, the empty `specialists=` slot, `tool_spec`, `route_source`, `run_eval`,
  `budget_guard` / `BudgetConfig`, `llm/client.py` `chat`, `get_settings`, `app.py` `respond`];
  produced OUT = IDENTICAL (no app delta; this is a concept slide). The destinations this module builds
  toward, named on the deck so the learner has the target in mind, are the NEW `medassist/specialists/`
  package (the home for the two specialists) and the `summarize` / `classify` tools that fill the empty
  `specialists=` slot on `build_medassist` (first code in Video 2, the slot filled in Video 9).
- **Diagram index** (one concept, taught with two diagrams):
  - Diagram slug: `prompting_vs_finetuned_specialist.mmd`
  - Diagram path: `plans/module5/video_1/diagrams/prompting_vs_finetuned_specialist.mmd`
  - Description: The core of the video, as a BEFORE / AFTER split panel comparing the same narrow job
    done two ways. LEFT panel titled "Today: prompt the giant generalist": one large box "general model
    (gpt-4o-mini via llm.client.chat)" with TWO inbound narrow jobs drawn as small arrows labeled
    "summarize this passage" and "classify this question", and OUTBOUND a tall red cost bar labeled
    "high $ per call (billed per token)" and a tall red clock bar labeled "high latency", with a caption
    "one big general model, billed per token, doing a narrow repeated job; slow, costly at scale, and
    inconsistent". RIGHT panel titled "Fine-tune a small specialist per job": the SAME two narrow jobs
    each pointing at its OWN small box, "LoRA summarizer (FLAN-T5)" and "LoRA classifier (DistilBERT)",
    each drawn with a small green "frozen base + tiny LoRA adapter" badge, with SHORT green cost and
    clock bars and a caption "a small fine-tuned model per job; cheaper, faster, and consistent". A
    footnote reads "prompting solves most problems; fine-tuning is the narrow, high-volume case, and
    PEFT/LoRA makes it affordable". This is the first primary teaching device of the video.
  - Diagram slug: `lora_two_shapes.mmd`
  - Diagram path: `plans/module5/video_1/diagrams/lora_two_shapes.mmd`
  - Description: How PEFT/LoRA works AND the two shapes the module builds, in one figure with three
    stacked rows. ROW 1 ("What LoRA does") shows a frozen base weight matrix W (drawn locked / shaded)
    with a small parallel path of two stacked low-rank matrices A and B (drawn bright/trainable) added
    into the attention q and v projections, captioned "freeze the base weights; train only small
    low-rank adapter matrices injected into attention; ~100-1000x fewer trainable parameters". ROW 2
    ("Shape 1: seq2seq summarizer") shows an encoder-decoder box "FLAN-T5 (google/flan-t5-base)" reading
    "long medical passage" and writing "short faithful summary", tagged "TaskType.SEQ_2_SEQ_LM,
    target_modules=[q, v]". ROW 3 ("Shape 2: encoder classifier") shows an encoder box
    "DistilBERT (distilbert-base-uncased) + classification head" reading "a medical question" and
    emitting "one label + confidence", tagged "TaskType.SEQ_CLS, the head is learned too". A footnote
    reads "two main fine-tuning shapes: text-to-text (seq2seq) and pick-a-label (encoder + head); this
    module builds one of each, in Videos 3-5 and 6-8". This is the second primary teaching device of the
    video.

## App Delta

This video has NO `app` sub-folder change. It is the slides-only concept opener for the module. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an omission.
This matches DoD Video 1 (V1.0): "No app delta. before/app == after/app == the finished Module 4 app.
No code, no test."

What `before/app/` already contains (== finished Module 4 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` `build_medassist(tools=None, specialists=None)` (the one integrated
  agent entry point; `specialists=` is the EMPTY optional slot this module fills later),
  `run_medassist(user_message)`, and `default_tools()` (the registered tool set).
- `medassist/tools/schemas.py` `tool_spec()`, `medassist/agent/routing.py` `route_source()`
  (the source routing Video 10's delegation policy integrates with).
- `medassist/rag/eval.py` `run_eval()` (DeepEval, from Module 3; reused in Video 11 to compare
  specialist vs generalist), `medassist/agent/budget.py` `budget_guard` / `BudgetConfig` (the Module 4
  cost and latency accounting, which reads LiteLLM `response_cost`).
- `medassist/llm/client.py` `chat(messages) -> str` (the LiteLLM model call layer, default
  `openai/gpt-4o-mini`; the SAME generalist the running agent uses for the narrow jobs today).
- `medassist/config.py` `get_settings()` and `medassist/app.py` `respond(message, history)` driving
  `run_medassist` behind the Gradio `demo` (the running UI, unchanged this module until the specialists
  are wired in Video 9).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished Module 4 app. The Module 5 code
  artifact chain begins in Video 2 with the NEW `medassist/specialists/` package and
  `specialists/baseline.py` `generalist_baseline()` (the recorded baseline), then grows the two
  specialists across Videos 3 to 8 and fills the `specialists=` slot on `build_medassist` in Video 9.

- **app_artifact_in** = [`build_medassist`, `run_medassist`, `default_tools`, the empty `specialists=`
  slot, `tool_spec`, `route_source`, `run_eval`, `budget_guard`, `BudgetConfig`, `llm/client.py` `chat`,
  `get_settings`, `app.py` `respond`] (the finished Module 4 app, copied in).
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; concept slide only). The named
  TARGETS the module builds toward are the NEW `medassist/specialists/` package and the `summarize` /
  `classify` tools that fill the empty `specialists=` slot on `build_medassist` (first written in
  Video 2 as `generalist_baseline`, the slot filled in Video 9), stated on the deck so the learner
  carries the destination forward.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 1 is
byte-for-byte equal to the finished Module 4 `after/app` (Module 5's dir is a copy of it). This video
changes nothing, so `after/app` equals `before/app`. `app_artifact_in` of Video 1 equals
`app_artifact_out` of Video 1 (no delta), which equals the finished Module 4 symbols.

(This is the demo/slide-only case named in CLAUDE.md: a slides-only concept video has only
`before/slides/`. sub_folders = [slides]. No notebook, so the 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_5/video_1/before/slides/`), presented on camera, not filled in.
There is no after/slides. One concept ("for a narrow, repeated task a small fine-tuned specialist can
beat the giant generalist, and PEFT/LoRA makes that fine-tune affordable; fine-tuning comes in two
shapes, seq2seq and encoder-classifier, and this module builds one of each"), taught with the two
diagrams above. The deck is short (~12 slides) because it is a concept opener and the module map: it
frames the felt setup, names fine-tuning / PEFT / LoRA, delivers the two diagrams, and previews how the
module unfolds. Full slide content, slide by slide, is below (this is the descriptive content
`/build-video` turns into the HTML deck; do not re-outline, build these slides).

### Slide 1 - Title and hook
- Title: "Fine-Tuning and PEFT"
- Body: "MedAssist already answers, retrieves, remembers, and stays inside the rails. It can even
  summarize a passage and label a question, by asking the big general model to do it. On one example
  that looks fine. So here is the question that opens this module: is a giant general model really the
  right tool for a small, repeated job? Sometimes the answer is no. In this module we teach two small
  models to do one narrow thing each, really well and really cheaply, with a technique called
  fine-tuning, made affordable by PEFT and LoRA."
- Visual: the MedAssist Gradio window summarizing a passage, with a dollar sign and a slow clock
  floating beside the answer, and a small thought bubble "is this the right tool for the job?". No
  diagram (the diagrams are Slides 6 and 8).

### Slide 2 - Where we are on the journey
- Title: "Four modules of capability, one empty slot"
- Body (three short lines):
  - "Modules 2 to 3: the agent, tools, memory, guardrails, tracing, and a retrieval brain."
  - "Module 4: folded all of it into ONE agent, build_medassist, with one front door, and left a
    specialists slot open on purpose."
  - "Module 5: fill that slot with two small fine-tuned specialists, and teach the agent to delegate to
    them."
- Visual: a journey strip (Module 2-3 box -> Module 4 box -> Module 5 box), the Module 5 box
  highlighted and labelled "fine-tuned specialists", with a small empty slot icon on the Module 4 box
  labelled "specialists=". No new diagram (callback only).

### Slide 3 - The setup, felt: the narrow job that looks free
- Title: "The narrow job that looks free, until you scale it"
- Body: "Watch the agent summarize a retrieved passage and classify a question with the general model.
  It works. The summary is fine, the label is right. So what is the problem? The problem is invisible
  on one call. A giant general model is billed per token and is slow per call, and these narrow jobs run
  constantly, on every retrieved passage and every incoming question. Do a narrow job a thousand times
  with a giant model and the bill and the latency are very real. That is the felt setup this module
  acts on."
- Visual: two small jobs ("summarize this passage", "classify this question") feeding one big general
  model box, with a single green check on the output but a faint, growing dollar meter and clock under
  it labelled "fine once, expensive at scale". No diagram yet (the diagram is Slide 6).
- On-camera note: keep this concrete. The pain is not wrong output, it is cost and inconsistency at
  scale; name that clearly so the fix lands.

### Slide 4 - The idea: a smaller model that does one thing well
- Title: "Fine-tuning: teach a small model one job"
- Body: "Here is the move. Instead of renting a giant generalist for a narrow job, we take a small base
  model and TEACH it that one job on examples, so it does the job well by itself. That is fine-tuning:
  continue training a pretrained model on task-specific data so its own weights carry the skill. A small
  fine-tuned model that only summarizes, or only classifies, is faster, cheaper, and more consistent on
  that one job than prompting a giant generalist every time."
- Visual: a definition card "fine-tuning: keep training a pretrained model on examples of one task so a
  SMALL model does that task well on its own", with a small-model icon labelled "does one job well"
  next to a crossed-out giant-model icon labelled "rented per call". No diagram.
- On-camera note: this is the hinge. Say "fine-tuning teaches the model the skill, prompting just
  describes it each time."

### Slide 5 - The catch, and PEFT/LoRA as the fix
- Title: "Full fine-tuning is expensive; PEFT and LoRA make it cheap"
- Body: "There is a catch. Classic fine-tuning updates ALL of a model's weights, which needs a lot of
  memory and compute, more than most of us have. PEFT, parameter-efficient fine-tuning, fixes that. Its
  most popular method, LoRA, freezes the original weights entirely and injects a tiny pair of low-rank
  matrices into the attention layers, and trains ONLY those. You end up training on the order of a
  hundred to a thousand times fewer parameters, which fits on modest hardware, and the result is a small
  adapter file you can save, share, and swap."
- Visual: a balance scale, LEFT "full fine-tune: update every weight, heavy" (a big stack), RIGHT
  "LoRA: freeze the base, train a tiny adapter, light" (a tiny chip), with a label "~100-1000x fewer
  trainable parameters". No new diagram yet (the mechanism is the Slide 6 diagram).
- On-camera note: stress FROZEN base plus tiny trainable adapter; that is the whole reason this is
  affordable.

### Slide 6 - The first diagram: prompt the generalist vs fine-tune a specialist
- Title: "Same job, two tools"
- Body: "Here is the choice in one picture. On the left, today: one big general model does both narrow
  jobs, billed per token, with tall cost and latency bars and inconsistent output. On the right, where
  this module takes us: a small fine-tuned specialist per job, a summarizer and a classifier, each a
  frozen base with a tiny LoRA adapter, with short cost and latency bars. The honest footnote: prompting
  still solves most problems; fine-tuning is the narrow, high-volume case, and PEFT/LoRA is what makes
  it affordable."
- Visual: THE first diagram of this video.
  - `<!-- DIAGRAM: prompting_vs_finetuned_specialist -->`
  - [View diagram](video_1/diagrams/prompting_vs_finetuned_specialist.mmd)
  - This is the first primary teaching device. A before/after split: LEFT, one big general model
    (`llm.client.chat`, gpt-4o-mini) doing both narrow jobs with tall red cost and latency bars; RIGHT,
    a small LoRA summarizer (FLAN-T5) and a small LoRA classifier (DistilBERT), each a frozen base plus
    a tiny adapter, with short green bars. Full description in the Diagram index above.
- On-camera note: point at the LEFT first and let the cost land before revealing the RIGHT; stress "we
  do not replace prompting everywhere, only for these narrow high-volume jobs."

### Slide 7 - Fine-tuning is not one thing: two shapes
- Title: "Two shapes of fine-tuning"
- Body: "One more thing before we build: fine-tuning is not a single recipe, it depends on the shape of
  the task. We will build the two main ones. First, a sequence-to-sequence model: it reads text and
  writes text, perfect for summarizing a passage into a shorter one. We will use FLAN-T5 for that.
  Second, an encoder with a classification head: it reads text and picks one label from a fixed set,
  perfect for tagging a question. We will use DistilBERT for that. Same LoRA idea, two different model
  shapes, so you see both."
- Visual: two side-by-side cards: LEFT "seq2seq: text in, text out (FLAN-T5)" with a passage shrinking
  into a summary; RIGHT "encoder + head: text in, one label out (DistilBERT)" with a question pointing
  at one of several label chips. No new diagram yet (the diagram is the next slide).
- On-camera note: this is why the module trains two models, not one; name FLAN-T5 and DistilBERT here so
  the diagram is familiar.

### Slide 8 - The second diagram: how LoRA works and the two shapes
- Title: "What LoRA does, and the two shapes we build"
- Body: "Here is LoRA itself and both shapes in one figure. Up top: the base weights are frozen, and we
  inject a small pair of low-rank matrices into the attention projections and train only those, the
  whole reason this is cheap. Below that, the two shapes: the seq2seq summarizer, FLAN-T5, reads a long
  passage and writes a short faithful summary, trained as SEQ_2_SEQ_LM on the q and v projections; and
  the encoder classifier, DistilBERT plus a head, reads a question and emits one label with a
  confidence, trained as SEQ_CLS where the new head is learned too. One LoRA idea, two task shapes."
- Visual: THE second diagram of this video.
  - `<!-- DIAGRAM: lora_two_shapes -->`
  - [View diagram](video_1/diagrams/lora_two_shapes.mmd)
  - This is the second primary teaching device. Three rows: (1) LoRA mechanism (frozen base W plus tiny
    trainable A and B injected into attention q/v); (2) seq2seq summarizer FLAN-T5
    (TaskType.SEQ_2_SEQ_LM, target_modules q and v); (3) encoder classifier DistilBERT plus head
    (TaskType.SEQ_CLS, head learned too). Full description in the Diagram index above.
- On-camera note: walk top to bottom: first the mechanism (frozen base, tiny adapter), then the two
  shapes; this single image is the backbone of Videos 3 to 8.

### Slide 9 - Where these specialists land in MedAssist
- Title: "They fill the slot Module 4 left open"
- Body: "These two specialists are not a side project, they plug straight into the agent. Remember the
  empty specialists slot on build_medassist from Module 4? That is exactly where these go. Once trained
  and checked, the summarizer and the classifier become two tools, summarize and classify, that the
  integrated agent can delegate to: classify a question to tag and route it, summarize a retrieved
  passage before answering. The agent does not change shape, it just gains two sharp new tools."
- Visual: the Module 4 `build_medassist(specialists=[])` box with the empty slot highlighted, and two
  small specialist boxes ("summarize", "classify") with a dashed arrow into the slot labelled "Video 9
  fills this". No new diagram (callback to the Slide 8 shapes and the Module 4 entry point).
- On-camera note: name build_medassist and the specialists= slot so the learner connects this module to
  the integrated agent they just built.

### Slide 10 - How the module unfolds
- Title: "The plan: prepare, train, check, delegate, measure"
- Body: "Here is the shape of the module so you know where each video fits. First we measure the
  generalist on these jobs so we have a baseline to beat. Then, for each specialist, we prepare its
  data, fine-tune it with LoRA, and check it on its own. Then we wire both into the agent as tools and
  give it a policy for when to call which. And we close by measuring, with DeepEval, whether the
  specialists actually beat the generalist on quality and cost. We never adopt a specialist on faith, we
  prove it with numbers."
- Visual: a left-to-right module strip: "v2 baseline -> v3-5 summarizer (prep, train, check) -> v6-8
  classifier (prep, train, check) -> v9-10 delegate + policy -> v11 measure with DeepEval", with a "you
  are here" marker on v1. No new diagram (a labelled strip).
- On-camera note: this is the module map; keep it quick, the point is the learner can place every later
  video.

### Slide 11 - Honest note: when NOT to fine-tune
- Title: "Fine-tune deliberately, not by default"
- Body: "One honest caveat so nobody fine-tunes everything. Fine-tuning costs you: you need task data,
  a training run, an artifact to store and version, and a model to serve. For most problems, prompting a
  good general model is simpler and good enough, and that is what MedAssist still does for general
  questions. Reach for a fine-tuned specialist when a narrow task is high volume, when prompting is too
  costly or inconsistent at that scale, and when you can get the data. That is precisely the summarize
  and classify case in this app, which is why these two earn a fine-tune and the rest does not."
- Visual: a two-row card, "fine-tune when -> narrow + high volume + prompting too costly/inconsistent +
  data available" and "stay with prompting when -> broad, low volume, or no task data", with a small
  "deliberately" stamp. No new diagram.
- On-camera note: keep the teaching honest; this sets up Video 2, which measures the generalist before
  we commit to any fine-tune.

### Slide 12 - Where we go next
- Title: "Next: measure the generalist first"
- Body: "Enough framing. Before we fine-tune anything, we have to earn the decision with a number. In
  the next video we make the integrated agent do the summarize and classify jobs with the general model
  and we RECORD what it costs in latency and dollars. That recorded baseline is what every fine-tuned
  specialist in this module gets measured against. You do not claim an improvement without a number to
  improve on."
- Visual: the prompting-vs-specialist diagram with a "you are here" marker on the LEFT (generalist)
  panel and an arrow to a "Video 2: record the baseline" tag under it, the RIGHT (specialist) panel
  faded with "built next, videos 3 to 8". No new diagram (callback to the Slide 6 diagram).

## Deliverables

- **Before slides (HTML deck)**: `module_5/video_1/before/slides/` (the ~12-slide concept deck above;
  before side only, no after/slides)
- **Diagram 1**: `plans/module5/video_1/diagrams/prompting_vs_finetuned_specialist.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)
- **Diagram 2**: `plans/module5/video_1/diagrams/lora_two_shapes.mmd` (built by `/build-diagrams` from
  the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-only concept video; the app is unchanged from finished Module 4.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 3: hook, where we are, the narrow-job pain felt | 4 min | Slides (presented) |
| Slides 4 to 5: fine-tuning named, the catch, PEFT/LoRA as the fix | 5 min | Slides (presented) |
| Slides 6 to 8: the two diagrams (prompt vs specialist; LoRA + two shapes) | 8 min | Slides + 2 diagrams |
| Slides 9 to 11: where the specialists land, the module map, the honest caveat | 5 min | Slides (presented) |
| Slide 12: bridge to Video 2 (measure the generalist first) | 2 min | Slides (presented) |
| **Total** | **~24 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only concept video: sub_folders = [slides]. There is no concept
notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no cells, no `# None`
teaching cells, and no 4-beat concept arc in notebook form. The two teaching devices are the
prompting-versus-fine-tuned-specialist before/after diagram (Slide 6) and the LoRA-mechanism-plus-two-shapes
diagram (Slide 8), both indexed in the Context section. The 4-beat arc, the bare `# None` rule, and Beat
4 app-continuity all apply only when `notebooks` is a declared sub-folder, which it is not here. The
next Module 5 video that ships code is Video 2 (generalist-wrong-tool); the first Module 5 code arrives
with that build (the NEW `medassist/specialists/` package and `specialists/baseline.py`
`generalist_baseline()`).

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: frame fine-tuning, PEFT, and LoRA (freeze the base,
      train tiny low-rank adapters) and the TWO fine-tuning shapes (seq2seq summarizer, encoder
      classifier) this module builds, as a slides-only concept opener.
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (slides-only concept video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out == the finished Module 4
      symbols (no delta), with the reason (concept slide; Module 5 code starts in Video 2 with the
      specialists package and generalist_baseline); matches DoD V1.0.
- [ ] before/app == prior after/app continuity recorded: Module 5 app dir is a byte-for-byte copy of the
      finished Module 4 app; this video changes nothing, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (12 slides), not just an outline.
- [ ] Exactly two diagrams, each indexed in Context with all three fields (slug, path, description):
      prompting_vs_finetuned_specialist.mmd and lora_two_shapes.mmd, both under
      plans/module5/video_1/diagrams/.
- [ ] The two `<!-- DIAGRAM: -->` placeholders (Slides 6 and 8) match the two diagram-index entries
      (2 placeholders, 2 indexed diagrams).
- [ ] Diagram 1 shows prompting the giant generalist on both narrow jobs (tall cost/latency bars)
      versus a small LoRA summarizer (FLAN-T5) and LoRA classifier (DistilBERT) per job (short bars);
      Diagram 2 shows the LoRA mechanism (frozen base + tiny trainable low-rank adapter on attention
      q/v) and the two shapes (SEQ_2_SEQ_LM FLAN-T5; SEQ_CLS DistilBERT + head).
- [ ] Problem-first framing present: the narrow job looks fine on one call (Slide 3) but is slow,
      costly, and inconsistent at scale; the fine-tuning fix is introduced only after the cost is felt.
- [ ] Fine-tuning, PEFT, and LoRA named explicitly (Slides 4 to 5), with LoRA's freeze-base /
      train-tiny-adapter / ~100-1000x fewer trainable parameters stated, and the two shapes named
      (Slides 7 to 8).
- [ ] The module unfolding is mapped to the videos (Slide 10: v2 baseline, v3-5 summarizer, v6-8
      classifier, v9-10 delegate + policy, v11 DeepEval measure), and the honest "when NOT to fine-tune"
      caveat is stated (Slide 11).
- [ ] Module 4 symbols named by exact name where referenced (build_medassist, the empty specialists=
      slot, run_medassist, route_source, run_eval, budget_guard / BudgetConfig, llm/client.py chat,
      app.py respond), and the targets (the NEW specialists/ package and the summarize / classify tools
      that fill the slot) named in App Delta as produced from Video 2 / filled in Video 9.
- [ ] Medical scope framed as informational, not diagnostic; the narrow-job examples use plain medical
      content (summarize a retrieved passage, classify a question) and no personalized diagnosis.
- [ ] Stack named matches the manifest: Hugging Face PEFT (LoraConfig, get_peft_model, PeftModel,
      TaskType.SEQ_2_SEQ_LM / SEQ_CLS), transformers + datasets, PyTorch; base models
      google/flan-t5-base and distilbert-base-uncased; OpenAI gpt-4o-mini via LiteLLM inherited; no
      SageMaker / get_execution_role on the main track; Bedrock only named for the epilogue road, not
      used.
- [ ] No branding: no external training-company names appear anywhere in the slide content.
- [ ] Recording timing reasonable for one video (~24 min, within 20 to 40 for a concept opener).
- [ ] Wrap-up bridges to Video 2 (measure the generalist baseline before fine-tuning anything).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators in
      authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://www.ibm.com/think/topics/parameter-efficient-fine-tuning - PEFT is a method of adapting a
   pretrained model by fine-tuning only a small number of parameters instead of all of them, which cuts
   the memory and compute cost of customization. Grounds the Slide 5 PEFT framing and the Slide 1 claim
   that fine-tuning can be made affordable.
2. https://huggingface.co/docs/peft - PEFT supports task types including SEQ_CLS (text classification)
   and SEQ_2_SEQ_LM (sequence-to-sequence language modeling), and a model is prepared with
   get_peft_model(base, config). Grounds the two-shapes framing (Slides 7 to 8) and the TaskType tags
   on the lora_two_shapes diagram, and matches the built reference app
   (train_summarizer SEQ_2_SEQ_LM, train_classifier SEQ_CLS).
3. https://huggingface.co/docs/peft/conceptual_guides/lora - LoRA freezes the pretrained model weights
   and injects trainable rank-decomposition matrices (a small pair of low-rank matrices) into the
   attention layers, training only those. Grounds the Slide 5 / Slide 8 LoRA mechanism (frozen base plus
   tiny trainable adapter on attention q/v).
4. https://mbrenndoerfer.com/writing/lora-low-rank-adaptation-explained - LoRA reduces the number of
   trainable fine-tuning parameters by roughly 100x to 1000x through low-rank matrix decomposition.
   Grounds the "~100-1000x fewer trainable parameters" claim on Slides 5 and 8.
5. https://subirverma.medium.com/flan-t5-sweet-results-with-the-smaller-more-efficient-llm-a4ad732c2d4e -
   FLAN-T5 is an encoder-decoder (sequence-to-sequence) model, which is what makes it suited to
   text-to-text tasks like summarization. Grounds Shape 1 (seq2seq summarizer, FLAN-T5) on Slides 7 to 8
   and matches the built train_summarizer (google/flan-t5-base, target_modules q and v).
6. https://cbtw.tech/insights/when-fine-tuning-llms-is-and-isnt-worth-it - fine-tuning is worth it when a
   narrow task needs accuracy or structure that prompting cannot reliably hit and when cost/latency
   favor a smaller specialized model, while for many cases lighter methods (prompting) are enough.
   Grounds the Slide 11 honest "fine-tune deliberately, not by default" caveat and the Slide 6 footnote
   that prompting solves most problems.
7. https://developer.nvidia.com/blog/seamlessly-deploying-a-swarm-of-lora-adapters-with-nvidia-nim/ -
   LoRA adapters are small artifacts that can be saved, swapped, and served against a shared base model
   (or merged into the base for standalone deployment). Grounds the Slide 5 "a small adapter file you can
   save, share, and swap" claim and foreshadows the Module 5 AWS epilogue (merge_and_unload for Bedrock
   Custom Model Import).
