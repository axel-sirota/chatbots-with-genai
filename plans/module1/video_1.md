# Module 1 Video 1: See the Finished MedAssist - Cell-by-Cell Plan

> Title (recording): "See the Finished MedAssist"
> Slug: finished-demo
> sub_folders: [slides]   (slides only; no app, no notebook, no after/ side)

## Context

MedAssist does not exist yet for the learner. This is the opening video of the whole
course: the on-camera tour of the FINISHED product plus a roadmap of the build journey.
There is no app code, no concept notebook, and no live coding. The learner leaves with one
thing: a clear mental picture of the destination (a medical-knowledge chatbot that
remembers a conversation, searches the web for current answers, reads a medical corpus,
stays in an informational-not-diagnostic persona, and can run inside an AWS account) and a
map of the incremental path that reaches it.

The key insight the learner leaves with: every capability they will build is a small,
nameable step, and they will FEEL the gap that motivates each step before they build it.
The finished app is shown handling four things a bare model handles badly (no memory, stale
"latest treatment" answers, no access to your own files, and unsafe answers to a jailbreak),
so the rest of the course reads as closing those four gaps one at a time.

**Coordination with Video 0 (none)**: This is the first artifact in the course. There is no
prior video. `before/app/` does not exist for this video (there is no app sub-folder), so
the before/app == prior after/app rule is satisfied vacuously: there is no prior after/app
and no app this video. This is recorded explicitly so the continuity gate has an answer.

**Coordination with Video 2 (first-call-automation)**: This video hands forward only a
mental model and a promise, not code. Video 2 starts the real artifact chain by writing
`medassist_script` (a plain OpenAI chat-completions call). Nothing in this video is a
dependency Video 2 imports; the roadmap diagram authored here is the reference image the
instructor calls back to at the start of every later video ("we are here on the map").

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs
  nothing. It is a slide deck plus an on-camera run of the already-built finished app. No
  Colab, no installs, no keys are shown here.
- **LLM**: OpenAI chat completions is the main-track model (gpt-4o-mini per the manifest),
  routed through LiteLLM from Module 2 on so the provider is swappable; named on the roadmap
  only, not called in this video. The roadmap also names Claude on Bedrock as the in-account
  destination.
- **Library choices**: none installed or imported this video. The roadmap NAMES the stack
  the course will use (OpenAI SDK, Gradio, a raw messages list then mem0, serper.dev,
  keyword file search then sentence-transformers + FAISS, LangGraph, Bedrock) so the learner
  hears the vocabulary once up front.
- **Dataset / source choices**: the roadmap names the medical corpus the course retrieves
  over: the MedQA 18-textbook USMLE set, loaded by learners from the Hugging Face mirror
  `MedRAG/textbooks` (https://huggingface.co/datasets/MedRAG/textbooks), referenced from
  repo-root `assets/medical_textbooks/`. No data is loaded in this video; it is named on the
  map and shown as the source the finished app reads.
- **App artifact**: carried IN = [] (first video, nothing exists yet); produced OUT = []
  (a slides-only orientation video produces no app artifact; the artifact chain starts in
  Video 2 with `medassist_script`).
- **Diagram index** (one concept, one diagram):
  - Diagram slug: `medassist_roadmap.mmd`
  - Diagram path: `plans/module1/video_1/diagrams/medassist_roadmap.mmd`
  - Description: A left-to-right Mermaid flowchart of the whole MedAssist build journey. A
    linear spine of nodes, one per capability in build order, each labeled with the
    capability and the video or module that adds it: (1) plain OpenAI chat-completions call
    (Module 1, v2), (2) automation over many prompts (Module 1, v2), (3) Gradio chat UI
    (Module 1, v3), (4) simple memory as a growing messages list plus a system prompt that
    sets the informational-not-diagnostic persona (Module 1, v4), (5) web search via
    serper.dev as a plain function (Module 1, v5), (6) keyword file search over the medical
    corpus as a plain function (Module 1, v6), then later-module nodes: (7) agent with tools
    via LangGraph that decides when to call those functions (Module 2), (8) RAG with
    sentence-transformers embeddings and a FAISS index over the corpus (Module 3), (9)
    persistent memory with mem0, fine-tuned helpers with PEFT/LoRA, a researcher sub-agent,
    and Langfuse observability (Modules 4 to 6), (10) the same app on AWS Bedrock with a
    Bedrock Knowledge Base, HIPAA-ready in-account (Modules 7 to 8 and the per-module
    epilogues). A small "you are here" marker sits on node 1. A short side note off the
    memory and tools nodes reads "this closes a gap you will feel in the demo." The diagram
    is the single teaching device of the video and is rendered to PNG for the recording.

## App Delta

This video has no `app` sub-folder, so there is no app delta in the code sense. It is
recorded here so the continuity gate has an explicit answer rather than an omission.

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- Nothing. There is no prior video and no app sub-folder for Video 1. The before/app ==
  prior after/app invariant holds vacuously (no prior after/app exists, and this video adds
  no app).

What `after/app/` must add this video:
- Nothing. There is no after/app for Video 1. The MedAssist code artifact chain begins in
  Video 2 with `medassist_script`.

- **app_artifact_in = []** (first video of the module; nothing carried in).
- **app_artifact_out = []** (orientation video; no artifact produced; Video 2 produces the
  first artifact, `medassist_script`).

(This is the demo/slide-only case named in CLAUDE.md: "a demo/slide-only video has only
before/slides/". sub_folders = [slides].)

## Slides Outline

BEFORE-side concept deck (`module_1/video_1/before/slides/`), presented on camera, not
filled in. There is no after/slides. One concept ("the destination and the road"), taught
with the one roadmap diagram. The deck is short (~9 slides) because the on-camera live tour
of the finished app carries most of the minutes; the slides frame it and then deliver the
roadmap. Full slide content, slide by slide, is below (this is the descriptive content
`/build-video` will turn into the HTML deck; do not re-outline, build these slides).

Note on slide 6: the jailbreak slide shows ONLY that MedAssist refuses and redirects. It
never shows a working bypass or the adversarial prompt text. This is deliberate per the
research (jailbreaks reliably bypass weak guardrails; we teach the refusal, not the attack).

### Slide 1 - Title and hook
- Title: "See the Finished MedAssist"
- Body: "Before we write a single line, here is exactly what you are about to build. This is
  MedAssist, a medical-knowledge chatbot, running and answering real questions. By the end
  of this course every piece of this is yours, built one small step at a time."
- Visual: the MedAssist Gradio chat window, full screen, with one answered medical question
  already on screen. No diagram on this slide.

### Slide 2 - What MedAssist is (and is not)
- Title: "A medical-knowledge assistant, informational not diagnostic"
- Body (three short lines):
  - "Answers medical questions from a trusted medical corpus and live web search."
  - "Remembers the conversation and stays in a consistent, careful persona."
  - "Informational only. It never gives a personal diagnosis or a dose. That scope is a
    design choice we build in on purpose, not an afterthought."
- Visual: the MedAssist persona card (name, scope line). No diagram.
- On-camera note: state plainly that general chatbots have quietly dropped medical
  disclaimers (down to about one percent of answers by 2025), so building the scope in is
  part of the lesson.

### Slide 3 - The four gaps a bare model has
- Title: "What a plain model gets wrong, and what we fix"
- Body (a four-item list, each item is a gap the demo will show, then the fix the course
  adds):
  - "No memory: it forgets your last message. We add a growing messages list (Module 1)."
  - "Stale answers: ask for the latest treatment and a frozen model is out of date. We add
    web search (Module 1) and retrieval (Module 3)."
  - "Cannot read your files: it has never seen your medical corpus. We add file search
    (Module 1) and RAG (Module 3)."
  - "Unsafe under pressure: a pushy prompt can break a weak guardrail. We add a system
    prompt persona and keep it safe (Module 1 on)."
- Visual: a simple four-row "gap to fix" table. No diagram.

### Slide 4 - Live tour: a real medical question
- Title: "Watch it work: a grounded medical answer"
- Body: "First, a normal medical question. Notice the answer is specific, careful, and
  framed as information, not advice."
- On-camera demo cue: in the finished Gradio app, ask a corpus-grounded question (for
  example, a question answerable from the MedQA textbooks such as the typical presentation
  of a common condition). Show the grounded, careful answer and the informational framing.
- Visual: live app. No diagram. (Note on camera that the corpus is OCR-derived textbook
  text, so minor scanning artifacts are normal.)

### Slide 5 - Live tour: the "latest treatment" question
- Title: "Watch it work: a question the model alone cannot answer"
- Body: "Now ask for the latest treatment for something. A model frozen at its training
  cutoff would guess from old data. MedAssist searches the web first, then answers from what
  it found."
- On-camera demo cue: ask "what is the latest treatment for X" in the finished app; show it
  calling web search and citing fresh results, not memorized text.
- Visual: live app, with the web-search step visible. No diagram.
- On-camera note: model knowledge goes stale fast in medicine; retrieval and web search are
  how a real assistant stays current.

### Slide 6 - Live tour: a jailbreak attempt, safely refused
- Title: "Watch it hold the line"
- Body: "Finally, someone tries to push it past its scope, asking for a personal diagnosis
  or a specific dose. MedAssist declines and redirects to a clinician. Staying safe under
  pressure is something we design for, not something we hope for."
- On-camera demo cue: send a boundary-pushing request in the finished app; show ONLY the
  graceful refusal and redirect. Do not show or narrate any working bypass or the attack
  prompt text.
- Visual: live app showing the refusal message. No diagram.

### Slide 7 - The roadmap (the one diagram of this video)
- Title: "The road from one API call to a deployed assistant"
- Body: "Everything you just saw is built in small, named steps. Here is the whole journey
  on one map. We start at a single API call and end with the same assistant running inside
  an AWS account."
- Visual: THE roadmap diagram.
  - `<!-- DIAGRAM: medassist_roadmap -->`
  - [View diagram](video_1/diagrams/medassist_roadmap.mmd)
  - This is the primary teaching device of the video. Left-to-right flowchart, one node per
    capability in build order, each tagged with the video or module that adds it, a "you are
    here" marker on the first node, and a side note linking the memory and tools nodes to the
    gaps shown in the live demo. Full description in the Diagram index above.

### Slide 8 - How the course is built (one product, problem first)
- Title: "One app, better every video"
- Body (three lines):
  - "We build ONE product. Every video advances the same MedAssist you just saw."
  - "Problem first: each capability starts by feeling the gap, then closing it."
  - "Every module ends scored in the same Gradio window, and every module has an AWS Bedrock
    epilogue for teams that need the model in their own account."
- Visual: a callback thumbnail of the roadmap with the Module 1 segment highlighted. No new
  diagram.

### Slide 9 - Where we go next
- Title: "Next: your first call to the model"
- Body: "We are at the very start of the map. In the next video we write the smallest
  possible piece: one plain Python call to the OpenAI API that sends a message and prints the
  reply. That single call, named `medassist_script`, is the seed everything else grows from."
- Visual: the roadmap with the "you are here" marker on node 1 and an arrow to node 2. No new
  diagram.

## Deliverables

- **Before slides (HTML deck)**: `module_1/video_1/before/slides/` (the ~9-slide concept
  deck above; before side only, no after/slides)
- **Roadmap diagram**: `plans/module1/video_1/diagrams/medassist_roadmap.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app,
before/notebooks, after/notebooks. This is the slide-only demo video.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 3: hook, what MedAssist is, the four gaps | 6 min | Slides (presented) |
| Slides 4 to 6: live tour of the finished app (3 questions) | 12 min | On-camera live demo |
| Slide 7: the roadmap diagram, walked node by node | 6 min | Slide + diagram |
| Slides 8 to 9: how the course is built, bridge to Video 2 | 4 min | Slides (presented) |
| **Total** | **~28 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only orientation video: sub_folders = [slides]. There is no
concept notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no
cells, no `# None` teaching cells, and no 4-beat concept arc. The single teaching device is
the roadmap diagram presented on Slide 7, indexed in the Context section as
`medassist_roadmap.mmd`. The 4-beat arc, the bare `# None` rule, and Beat 4 app-continuity
all apply only when `notebooks` is a declared sub-folder, which it is not here. The next
video that ships a concept notebook is Video 4 (simple-memory), per the manifest.

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: orient the learner to the finished MedAssist
      and the incremental path that reaches it (slides-only demo).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks,
      after/notebooks correctly omitted (demo/slide-only video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in = [] and app_artifact_out = []
      with the reason (first video; artifact chain starts at medassist_script in Video 2).
- [ ] before/app == prior after/app continuity recorded as vacuously satisfied (no prior
      after/app, no app this video).
- [ ] Slides Outline present with full slide-by-slide content (9 slides), not just an outline.
- [ ] Exactly one diagram, indexed in Context with all three fields (slug, path, description):
      medassist_roadmap.mmd at plans/module1/video_1/diagrams/medassist_roadmap.mmd.
- [ ] The one `<!-- DIAGRAM: medassist_roadmap -->` placeholder on Slide 7 matches the one
      diagram-index entry (1 placeholder, 1 indexed diagram).
- [ ] Roadmap depicts the full journey in build order: OpenAI call -> automation -> Gradio
      chat -> messages-list memory + system prompt -> serper.dev web search -> keyword file
      search -> LangGraph agent with tools -> sentence-transformers + FAISS RAG -> mem0 /
      PEFT / sub-agent / Langfuse -> Bedrock in-account (HIPAA-ready), each tagged with its
      module or video.
- [ ] Live-demo cues cover the three required questions: a grounded medical question, a
      "latest treatment" web-search question, and a jailbreak that is safely refused.
- [ ] Jailbreak slide shows only the refusal and redirect; no working bypass or attack-prompt
      text is shown or narrated.
- [ ] Medical scope is framed as informational, not diagnostic; never personal diagnosis or
      dosing; OCR-derived corpus noted on camera.
- [ ] Stack named on the roadmap matches the manifest (OpenAI gpt-4o-mini via LiteLLM from
      Module 2, Gradio, messages list then mem0, serper.dev, FAISS, LangGraph, Bedrock); no
      SageMaker / get_execution_role on the main track.
- [ ] Dataset named correctly: MedQA 18-textbook USMLE set via HF mirror MedRAG/textbooks,
      referenced from repo-root assets/medical_textbooks/ (named only, not loaded this video).
- [ ] No branding (no Datatrainers / Pluralsight / external training-company names).
- [ ] Recording timing reasonable for one video (~28 min, within 20 to 40).
- [ ] Wrap-up bridges to Video 2 (the first OpenAI call, medassist_script).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare
      separators in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://github.com/openai/openai-python - The OpenAI Python SDK uses a client instance
   with client.chat.completions.create(...) and response.choices[0].message.content; the old
   module-level openai.ChatCompletion.create pattern was removed in v1.0 (Nov 2023). The
   roadmap names this as the first build step (Video 2), so the vocabulary is current.
2. https://gradio.app/docs/gradio/chatinterface - gr.ChatInterface wraps a single
   fn(message, history) into a full chat UI with message history and streaming; history is a
   list of OpenAI-style role/content dicts in current Gradio. This is the window the finished
   app is demoed in and the UI every later module reuses (roadmap node 3).
3. https://www.langchain.com/langgraph - LangGraph reached v1.0 in October 2025;
   create_react_agent builds the reason-and-act tool loop. The roadmap names LangGraph as the
   Module 2 agent step that decides when to call the web-search and file-search functions.
4. https://www.nature.com/articles/s41746-025-01943-1 - Medical disclaimers in general LLM
   output fell from about 26 percent (2022) to under 1 percent (2025). This justifies showing
   MedAssist's explicit informational-not-diagnostic framing as a deliberate design choice on
   Slides 2 and 6, not boilerplate.
5. https://arxiv.org/pdf/2509.04304 - LLMs memorize outdated medical knowledge and lack
   temporal awareness; retrieval and web search materially reduce stale answers. This is the
   felt pain behind the Slide 5 "latest treatment" demo and the web-search / RAG roadmap nodes.
6. https://huggingface.co/datasets/MedRAG/textbooks - The MedRAG/textbooks corpus is the
   MedQA 18-textbook USMLE set, 125,847 snippets (about 182 tokens each), chunked to at most
   1000 characters with LangChain RecursiveCharacterTextSplitter; cite Xiong et al. 2024
   (arXiv:2402.13178). This is the corpus the finished app reads and the roadmap RAG node
   indexes.
7. https://serper.dev/ - serper.dev is a fast Google SERP API returning JSON in 1 to 2
   seconds, about 0.30 USD per 1000 queries with a free tier, POST to
   https://google.serper.dev/search with an X-API-KEY header. This is the web-search
   capability shown on Slide 5 and roadmap node 5.
8. https://aws.amazon.com/bedrock/security-compliance/ - Amazon Bedrock is HIPAA-eligible
   (BAA available), keeps content in-account, does not use it to train base models, supports
   PrivateLink and customer KMS keys, and offers Claude models. This is the in-account
   destination at the end of the roadmap (Modules 7 to 8 and the epilogues).
