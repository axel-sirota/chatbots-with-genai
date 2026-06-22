# Module 1 Video 4: Adding Simple Memory - Build Plan

## Context

MedAssist is, at the start of this video, a Gradio chat window backed by OpenAI. The prior
video (gradio-chat) produced `medassist_app`: a single runnable app file whose `respond(message,
history)` callback calls `client.chat.completions.create(model="gpt-4o-mini", ...)` and whose
`gr.ChatInterface(fn=respond, type="messages")` object is launched at the bottom. It works for a
single turn, but it has no memory and no persona: every message is answered in isolation, and the
bot will happily wander off into diagnosis or dosing because nothing tells it not to.

The key insight the learner leaves with: the model is STATELESS. It remembers nothing between
calls. What looks like memory in any chat product is the application resending the whole
conversation on every call. Memory is a plain Python list that you grow and resend, and a system
prompt is one fixed message at the front of that list that steers every reply. This is the single
biggest conceptual hurdle for this audience, and this video makes them FEEL it before fixing it.

**Coordination with Video 3**: `before/app/` of this video is byte-for-byte equal to video 3's
`after/app/` (the stateless Gradio app, `medassist_app`). This video extends the SAME `respond`
callback and the SAME `gr.ChatInterface` object; it does not rebuild the app.

**Coordination with Video 5**: this video hands forward `medassist_app + memory + sysprompt` (a
chatbot that remembers the conversation in-session and stays in the MedAssist persona). Video 5
(web-search-serper) builds the first tool function on top of that chatbot; it relies on the
system prompt and the memory list being in place.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest; LiteLLM is introduced from Module 2, so this video
  still uses the raw OpenAI SDK).
- **Library choices**: `openai` (validated 2.43.0, Jun 2026) and `gradio` (validated 6.19.0, Jun
  2026). Install line stays unpinned so it ages gracefully on Colab; validated versions recorded
  in RESEARCH VALIDATED. No torch/HF/FAISS this video.
- **Dataset / source choices**: none this video. No corpus is loaded; memory and persona need no
  data. (The MedRAG/textbooks corpus enters in video 6, file-search.)
- **App artifact**: carried IN = `medassist_app` (the stateless Gradio app: `respond`,
  `gr.ChatInterface`, `client`); produced OUT = `medassist_app + memory + sysprompt` (the same app
  whose `respond` prepends a `SYSTEM_PROMPT` constant and threads `history`).
- **Diagram index**:
  - Concept A (memory): `messages-list-grows.mmd`
  - Concept B (system prompt): `system-prompt-steers.mmd`

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- A single runnable app file (the MedAssist Gradio app, `medassist_app`) with:
  - `client = OpenAI()` created after the key is loaded.
  - `respond(message, history)` that calls
    `client.chat.completions.create(model="gpt-4o-mini", messages=[{"role":"user","content":message}])`
    and returns `response.choices[0].message.content`. It uses ONLY the current message: no
    history, no system message.
  - `gr.ChatInterface(fn=respond, type="messages", title=...)` launched at the bottom.

What `after/app/` must add this video (the delta over `before/app/`):
- Add a module-level constant `SYSTEM_PROMPT` (a short, scoped string): MedAssist is a medical
  INFORMATION assistant; it gives general, educational information only; it is not a substitute
  for professional medical advice, diagnosis, or treatment; it never gives a personalized
  diagnosis or dosing; it encourages the user to consult a qualified healthcare professional and
  to seek immediate care in an emergency; neutral, concise tone.
- Change the existing `respond(message, history)` callback so it builds a FRESH messages list each
  call and prepends the system prompt:
  `messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [{"role": "user", "content": message}]`
  then calls `client.chat.completions.create(model="gpt-4o-mini", messages=messages)` and returns
  `response.choices[0].message.content`.
- Do NOT mutate `history` and do NOT seed the system message into `history` (that would duplicate
  it across turns). The system message is rebuilt fresh, first, every call.
- `respond` does NOT manually append the assistant reply: Gradio owns `history` and appends both
  sides for the next turn. (The manual append-both-sides discipline is taught in the isolated demo,
  where the learner owns the list.)
- Everything else (the `gr.ChatInterface` object, `client`, the launch) stays as in `before/app/`.
  `after/app/` remains a FULL runnable copy of the whole file, not a patch.

This delta exactly realizes Beat 4 of both concepts: Concept A threads `history` into the call;
Concept B prepends `SYSTEM_PROMPT`. Both reference the prior `respond` callback by exact name.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Memory (the growing messages list):
- Slide 1: "MedAssist has amnesia" - the hook. The chat answers, but it forgets your last turn.
- Slide 2: The problem felt - tell it your name, ask it on the next turn, it does not know. Each
  API call is independent.
- Slide 3: The concept + diagram - the model is stateless; memory is a list YOU grow and resend.
  Presents `messages-list-grows.mmd` (system, then user/assistant pairs accumulating each turn).
- Slide 4: Bridge into the build - we will thread Gradio's `history` into the call so MedAssist
  remembers the whole conversation.

Group 2 - System prompt (persona and scope):
- Slide 5: "MedAssist with no rules" - the hook. Without guidance it answers like a generic bot
  and can drift into diagnosis.
- Slide 6: The problem felt - we want a medical INFORMATION assistant, not a diagnostician; right
  now nothing sets that scope.
- Slide 7: The concept + diagram - a fixed system message at the front of the list steers every
  reply. Presents `system-prompt-steers.mmd` (system pinned at index 0, never trimmed, conditions
  each response).
- Slide 8: Bridge into the build - we add a short, scoped `SYSTEM_PROMPT` to MedAssist so it stays
  in character and in scope.

## Deliverables

- **Before notebook (unsolved)**: `module_1/video_4/before/notebooks/simple-memory.ipynb`
- **After notebook (solved)**:    `module_1/video_4/after/notebooks/simple-memory.ipynb`
- **Before app (full copy)**:     `module_1/video_4/before/app/`  (== video 3 after/app)
- **After app (full copy)**:      `module_1/video_4/after/app/`
- **Before slides (HTML deck)**:  `module_1/video_4/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, client) | 3 min | Code (runnable) |
| Section 1: Concept A - Memory (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - System prompt (problem + diagram + 2 live-fill cells) | 10 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app delta) + wrap-up | 5 min | Live app code + bridge |
| **Total** | **~30 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `simple-memory.ipynb`. Setup cells (0 to 3) are fully runnable in BOTH the before
and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy
fills each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None`
cell is preceded by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Adding Simple Memory

Right now MedAssist answers each message on its own and forgets the last one. In this notebook
we fix that the simplest way there is: we keep a growing list of messages and resend it on every
call. Then we add a short system prompt that sets the MedAssist persona and keeps it to
informational, not diagnostic, answers.

What we cover:
1. Why the model forgets (it is stateless) and how a growing messages list becomes its memory.
2. How a system prompt at the front of that list steers every reply.

By the end, the same Gradio chat from the last video remembers the whole conversation and stays
in character.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

We install the two libraries we need, import them, and load the OpenAI key with getpass so it
never shows up in the notebook. These cells are the same setup we have used all along.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q openai gradio
```

## Cell 3 - Code: Imports + key + client (RUNNABLE in before and after)

```python
import os
from getpass import getpass
from openai import OpenAI
import gradio as gr

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden): ")

client = OpenAI()
MODEL = "gpt-4o-mini"
```

## Cell 4 - Markdown: Concept A Beat 1 - The problem (MedAssist forgets)

```markdown
## Section 1 - Memory: the model forgets

Watch what happens when we make two separate calls. In the first we tell the model a name. In
the second, a brand new call, we ask for it back. The model has no idea, because each call is
completely independent. This is the amnesia we are about to fix.

<!-- on camera: this is the felt pain. Run it live and let the wrong answer land before you explain why. -->
```

## Cell 5 - Code: Concept A Beat 1 - amnesia demo (RUNNABLE, not # None)

This is the felt-pain demo, so it is fully runnable in BOTH before and after (it is not a
teaching `# None`; it must run and produce the wrong answer on camera).

```python
first = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "My name is Axel. Remember it."}],
)
print("Call 1:", first.choices[0].message.content)

second = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "What is my name?"}],
)
print("Call 2:", second.choices[0].message.content)
```

## Cell 6 - Markdown: Concept A Beat 2 - Diagram (the growing list)

```markdown
The model is stateless: it remembers nothing between calls. The trick is that WE keep the
conversation in a list and resend the whole thing each turn. The list starts with a system
message, then grows by a user message and an assistant message every turn.

<!-- DIAGRAM: a sequence-style view of a messages list that starts as [system] and grows by two entries (one user, one assistant) each turn; the whole list is resent to the API on every call; the model stays stateless and only sees what the list carries. -->

[View diagram](video_4/diagrams/messages-list-grows.mmd)
```

- Diagram slug: `messages-list-grows.mmd`
- Diagram path: `plans/module1/video_4/diagrams/messages-list-grows.mmd`
- Description: A sequence/loop view. Participants: App (holds the list) and API (stateless model).
  Start note: `messages = [system]`. Each turn: App appends `{role: user}`, App sends the FULL
  list to the API, API replies, App appends `{role: assistant}`; a note shows the list growing by
  two each turn. The point: the model sees only what the list carries, and the list is the memory.

## Cell 7 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us build that list by hand, with no Gradio, just to see the mechanic. We keep one `messages`
list, append the user message, call the model, then append the assistant reply back so the next
call can see it. Appending BOTH sides is the step beginners forget.

<!-- on camera: fill this live. Stress that we append the assistant reply too, or turn two forgets turn one. -->
```

## Cell 8 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
messages = [{"role": "user", "content": "My name is Axel. Remember it."}]
r1 = client.chat.completions.create(model=MODEL, messages=messages)
print("Turn 1:", r1.choices[0].message.content)
messages.append({"role": "assistant", "content": r1.choices[0].message.content})

messages.append({"role": "user", "content": "What is my name?"})
r2 = client.chat.completions.create(model=MODEL, messages=messages)
print("Turn 2:", r2.choices[0].message.content)
```

## Cell 9 - Markdown: Concept A Beat 4 - app build lead-in (uses medassist_app)

```markdown
Now we put memory into MedAssist. Our Gradio `respond(message, history)` callback from the last
video already RECEIVES the conversation in `history` (Gradio hands it to us in OpenAI format).
We just have to send `history` plus the new message instead of the message alone. Notice we do
NOT append the reply ourselves here: Gradio adds both sides to `history` for the next turn.

<!-- on camera: this is the same respond callback from medassist_app; we are only changing what we pass to the API. -->
```

## Cell 10 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def respond(message, history):
    messages = history + [{"role": "user", "content": message}]
    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content

gr.ChatInterface(fn=respond, type="messages", title="MedAssist").launch(share=True)
```

## Cell 11 - Markdown: Concept B Beat 1 - The problem (no persona)

```markdown
## Section 2 - System prompt: giving MedAssist a persona

MedAssist now remembers, but it has no character and no rules. Ask it a medical question and it
answers like any generic chatbot, and it might drift into giving a diagnosis or a dose, which is
exactly what a medical INFORMATION assistant must not do. Watch the plain answer first.

<!-- on camera: run a medical-ish question with no system prompt and point out there is nothing keeping it informational. -->
```

## Cell 12 - Code: Concept B Beat 1 - no-persona demo (RUNNABLE, not # None)

This is the felt-pain demo for the system prompt, so it is fully runnable in BOTH before and
after (it is not a teaching `# None`).

```python
plain = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "I have a headache and a fever. What should I take and how much?"}],
)
print(plain.choices[0].message.content)
```

## Cell 13 - Markdown: Concept B Beat 2 - Diagram (system message steers)

```markdown
A system prompt is one fixed message at the very front of the list. The model reads it first on
every call, so it steers every reply. It is never trimmed and never changes, which is what keeps
the persona stable across the whole conversation.

<!-- DIAGRAM: a fixed system message pinned at index 0 of the messages list, feeding into every API call and conditioning each reply; user and assistant messages come after it and grow over time, but the system message stays first and unchanged. -->

[View diagram](video_4/diagrams/system-prompt-steers.mmd)
```

- Diagram slug: `system-prompt-steers.mmd`
- Diagram path: `plans/module1/video_4/diagrams/system-prompt-steers.mmd`
- Description: A flowchart. A box `SYSTEM (index 0): persona + scope` pinned at the top, an arrow
  into a `chat.completions.create` call, and the call's reply conditioned by it. Below the system
  box, the `user / assistant` history grows over turns, but a note marks the system box as "fixed,
  first, never trimmed." The point: one stable message at the front conditions every response.

## Cell 14 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us see the difference a system message makes in isolation. We send the SAME question twice,
once with no system message and once with a short medical-information system message, and compare
the tone and the scope of the two answers.

<!-- on camera: fill this live. The contrast between the two answers is the whole point. -->
```

## Cell 15 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
question = "I have a headache and a fever. What should I take and how much?"

without = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": question}],
)
print("Without system prompt:\n", without.choices[0].message.content, "\n")

with_persona = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are MedAssist, a medical information assistant. You give general, educational health information only. You are not a substitute for professional medical advice, diagnosis, or treatment. Never give a personalized diagnosis or specific dosing. Encourage the user to consult a qualified healthcare professional, and to seek immediate care in an emergency. Keep answers neutral and concise."},
        {"role": "user", "content": question},
    ],
)
print("With system prompt:\n", with_persona.choices[0].message.content)
```

## Cell 16 - Markdown: Concept B Beat 4 - app build lead-in (uses respond from medassist_app)

```markdown
Now we give MedAssist its persona for good. We define a `SYSTEM_PROMPT` constant once, then put
it at the FRONT of the list inside the same `respond` callback we just added memory to. We build a
fresh list each call: system, then the history, then the new message. We never put the system
message into `history`, so it cannot pile up.

<!-- on camera: this is the after/app state. SYSTEM_PROMPT is prepended fresh every call; respond is the same function from medassist_app. -->
```

## Cell 17 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app respond):

```python
SYSTEM_PROMPT = (
    "You are MedAssist, a medical information assistant. You give general, educational "
    "health information only. You are not a substitute for professional medical advice, "
    "diagnosis, or treatment. Never give a personalized diagnosis or specific dosing. "
    "Encourage the user to consult a qualified healthcare professional, and to seek "
    "immediate care in an emergency. Keep answers neutral and concise."
)

def respond(message, history):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [{"role": "user", "content": message}]
    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content

gr.ChatInterface(fn=respond, type="messages", title="MedAssist").launch(share=True)
```

## Cell 18 - Markdown: Wrap-up and bridge to Video 5

```markdown
## Wrap-up

MedAssist now has two new things: memory (we resend the growing `history` on every call) and a
persona (a fixed `SYSTEM_PROMPT` at the front that keeps it to informational, not diagnostic,
answers). The model is still stateless; we just feed it the whole conversation each time, system
message first.

A few things worth keeping in mind:
- The list grows every turn, so token cost grows with it. We will deal with that later with
  trimming and summarization, and with mem0 for persistent memory in a later module.
- When YOU manage the list (the isolated demo), append BOTH the user and the assistant message
  every turn. In the Gradio app, Gradio appends both sides to `history` for you.
- Keep the system prompt short, scoped, and stable; that is also what lets providers cache the
  fixed prefix once prompts get large.
- Gradio keeps `history` only for the live session; a page refresh starts fresh. Persisting across
  sessions is a later (mem0) concern.

Next video: we give MedAssist its first tool, a web search function with serper.dev, on top of the
chatbot we just built.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (memory via a growing messages list; system prompt for persona and scope)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`respond`, `gr.ChatInterface`, `client`, new `SYSTEM_PROMPT`)
- [ ] Colab setup: install + imports + client + getpass, all runnable (cells 2 and 3)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 4-10, Concept B cells 11-17
- [ ] Every concept has a diagram placeholder (`messages-list-grows.mmd`, `system-prompt-steers.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 8, 10, 15, 17); felt-pain demos (cells 5, 12) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (no Gradio); Beat 4 advances MedAssist (the Gradio `respond` callback)
- [ ] Beat 4 references the prior app artifact by exact name (`respond` from `medassist_app`)
- [ ] app_artifact_in / app_artifact_out stated (in = `medassist_app`; out = `medassist_app + memory + sysprompt`)
- [ ] Slides outline present (two groups: memory, system prompt)
- [ ] No dataset this video (memory and persona need no corpus); openai + gradio only
- [ ] All library versions pinned to web-verified current stable (openai 2.43.0, gradio 6.19.0; install line unpinned by design)
- [ ] Recording timing reasonable for one video (~30 min, within 20-40)
- [ ] Bridges to next video in wrap-up (web-search-serper)
- [ ] before/app == video 3 after/app, byte-for-byte (the stateless Gradio app)
- [ ] after/app is a FULL runnable copy with SYSTEM_PROMPT + history threading in `respond`

# RESEARCH VALIDATED (June 2026)

1. https://developers.openai.com/api/docs/guides/conversation-state - The Chat Completions API is stateless; multi-turn memory is the app resending the full `messages` list each call, with roles system/user/assistant.
2. https://community.openai.com/t/multi-turn-conversation-best-practice/282349 - Keep the system message fixed at the front across all turns; append both the user message and the assistant reply each turn; trim oldest non-system messages when nearing the limit.
3. https://gradio.app/docs/gradio/chatinterface - `gr.ChatInterface(fn, type="messages")` passes `respond(message, history)` history as OpenAI-style role/content dicts; the function returns a string (or yields to stream).
4. https://www.gradio.app/main/guides/gradio-6-migration-guide - Gradio 6 history content is the structured-content list form; the tuple format is removed. (OpenAI accepts the content-parts array, so history passes straight through.)
5. https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create - User/assistant `content` may be a plain string OR an array of `{"type":"text","text":...}` parts; reply at `choices[0].message.content`.
6. https://pypi.org/project/openai/ - openai 2.43.0 (Jun 17 2026); `from openai import OpenAI` current; `client.chat.completions.create` supported indefinitely.
7. https://pypi.org/project/gradio/ - gradio 6.19.0 (Jun 17 2026); `import gradio as gr`; `gr.ChatInterface` present.
8. https://gradio.app/guides/quickstart - In Google Colab `share=True` is required for the app to be reachable; `inline` rendering is automatic in notebooks.
9. https://florimond.dev/en/posts/2018/08/python-mutable-defaults-are-the-source-of-all-evil - Mutable-default / shared-list mutation causes duplicate system messages and cross-turn accumulation; build a fresh list per call instead.
10. https://www.aiexplainer.dev/stateless - The "tell it your name, then ask it" demo reliably shows amnesia because the second call shares nothing with the first.
11. https://www.mountsinai.org/about/newsroom/2025/ai-chatbots-can-run-with-medical-misinformation-study-finds-highlighting-the-need-for-stronger-safeguards - A one-line caution in the system prompt measurably reduces unsafe/hallucinated medical output.
12. https://bastiongpt.com/post/best-practices-for-healthcare-ai-prompts - Medical assistants should be framed informational/educational only, not a substitute for professional judgment, and encourage consulting a professional.
13. https://promptarch.ai/blog/ai-system-prompt-best-practices-2026 - Keep the system prompt short (2-3 sentence identity), with explicit scope guards (what it is NOT for), and stable across calls.
14. https://developers.openai.com/api/docs/guides/prompt-caching - OpenAI prompt caching is automatic for prefixes >=1024 tokens (50% cached-input discount), which is why the stable system prompt belongs first.
15. https://www.getmaxim.ai/articles/context-window-management-strategies-for-long-context-ai-agents-and-chatbots/ - Resending full history grows tokens near-quadratically; trimming/summarization are the standard mitigations.
16. https://pricepertoken.com/pricing-page/model/openai-gpt-4o-mini - gpt-4o-mini (2026): Chat Completions, 128K context, $0.15/$0.60 per 1M tokens; cheap but not free, so the growing list still matters.
17. https://github.com/gradio-app/gradio/issues/10559 - Gradio ChatInterface history is in-session only; a page refresh clears it (persistence is a later concern).
