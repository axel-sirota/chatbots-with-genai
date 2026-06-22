# Module 1 Video 3: A Conversation in Gradio (gradio-chat) - Build Plan

## Context

Up to now MedAssist is a command-line script. Coming out of Video 2 the learner has
`medassist_script`: a small `medassist` package whose model-call logic is a single shared function
`get_response(messages)` that calls `client.chat.completions.create(...)` and returns
`resp.choices[0].message.content`, plus a `run_script.py` driver that programmatically builds prompts
and prints answers. It works, but you only talk to it from a terminal: you edit the prompt, re-run,
read the print. There is no window, no back and forth.

This video wraps that exact call logic in a browser chat window using Gradio. The key insight the
learner leaves with: a chat UI is a thin shell over the same OpenAI call. Gradio's
`gr.ChatInterface` hands our function `(message, history)` on every turn and shows whatever string we
return. We reuse `get_response` unchanged inside a new `respond(message, history)` function. The
second insight, set up deliberately and left unresolved: Gradio re-feeding `history` to our function
each turn is NOT the same as our app having memory. `respond` stores nothing; reload the page and the
conversation is gone. That felt gap is exactly what Video 4 closes.

The MedAssist component built this video is `medassist_app`: the same `medassist` package PLUS an
`app.py` entrypoint that defines `respond` and launches `gr.ChatInterface`. This Gradio window is the
UI every later module runs in.

**Coordination with Video 2**: `before/app/` of this video equals `after/app/` of Video 2
byte-for-byte (the `medassist` package + `run_script.py`). `app_artifact_in` = `[medassist_script]`,
which equals Video 2's `app_artifact_out`. Beat 4 reuses Video 2's `get_response` function by exact
name; we do not re-implement the OpenAI call.

**Coordination with Video 4**: this video hands forward `medassist_app` (the Gradio chat app). Video
4 adds simple memory (a persisted messages list) and a system prompt that sets the informational,
not diagnostic, MedAssist persona, resolving the "it forgets on reload" pain this video makes the
learner feel.

**Key decisions:**
- **Environment**: local laptop + Google Colab for the concept notebook (Bedrock only in the
  epilogue/deploy work, not here)
- **LLM**: OpenAI chat completions, model `gpt-4o-mini` (validated current; the cheap, fast teaching
  default). Plain `openai` SDK this module; LiteLLM is introduced from Module 2 on, so no LiteLLM
  here. No manifest pins a different id; `gpt-4o-mini` is the plan default.
- **Library choices**: `gradio==6.19.0`, `openai==2.43.0`, `python-dotenv` (all current stable as of
  June 2026; Python >=3.10, satisfied by Colab)
- **Dataset / source choices**: none this video. MedAssist talks to the model only; the medical files
  and corpora at repo-root `assets/` arrive in later videos (file search, RAG).
- **App artifact**: carried IN = `[medassist_script]` (the `medassist` package + `get_response` +
  `run_script.py`); produced OUT = `[medassist_app]` (adds `app.py`: `respond` + `gr.ChatInterface`
  reusing `get_response`)
- **Diagram index**:
  - Diagram slug: `gradio_openai_round_trip.mmd`
    - Diagram path: `plans/module1/video_3/diagrams/gradio_openai_round_trip.mmd`
    - Description: Mermaid sequenceDiagram of one chat turn. Participants: Browser Chat UI, respond()
      function (our Python), OpenAI API. Browser sends the typed message to respond() (solid arrow
      ->>); respond() sends the assembled messages list to the OpenAI API (->>); OpenAI returns the
      completion (dashed arrow -->>); respond() returns the answer string to the Browser (-->>),
      which renders the assistant bubble. Time flows downward.
  - Diagram slug: `respond_message_history_flow.mmd`
    - Diagram path: `plans/module1/video_3/diagrams/respond_message_history_flow.mmd`
    - Description: Mermaid flowchart LR of how the data Gradio passes becomes an OpenAI call. Nodes:
      `message` (current user turn) and `history` (list of prior {role, content} dicts) both flow
      into an "assemble: history + [{'role':'user','content': message}]" node, which flows to
      `get_response(messages)`, which flows to the OpenAI API, whose `choices[0].message.content`
      flows back as the answer rendered in the chat window. A side note node marks that history is
      re-supplied by Gradio each turn and is lost on page reload (no real memory yet).

## App Delta

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `medassist/__init__.py`
- `medassist/config.py` - loads `.env` via `load_dotenv()`, builds the OpenAI client
  (`client = OpenAI()`, which reads `OPENAI_API_KEY` from the environment), and defines
  `MODEL = "gpt-4o-mini"`.
- `medassist/chat.py` - `get_response(messages)`: calls
  `client.chat.completions.create(model=MODEL, messages=messages)` and returns
  `resp.choices[0].message.content`. This is the shared call function carried in.
- `run_script.py` - the Video 2 command-line driver that builds a messages list for each prompt,
  calls `get_response`, and prints the answers.
- `requirements.txt` - `openai`, `python-dotenv`.
- `.env.example` - `OPENAI_API_KEY=` (the real `.env` is gitignored).

What `after/app/` must add this video (the concrete delta):
- `app.py` - NEW file, the Gradio entrypoint. It:
  - imports the shared call function: `from medassist.chat import get_response`
  - defines `respond(message, history)`: assembles
    `messages = history + [{"role": "user", "content": message}]`, calls `get_response(messages)`,
    and returns the resulting string (no streaming this video)
  - builds `demo = gr.ChatInterface(fn=respond, type="messages", title="MedAssist",
    description="Informational only. Not a diagnosis. For emergencies call your local services.")`
  - ends with `demo.launch()` (Spaces-compatible entrypoint convention; in Colab the notebook uses
    `demo.launch(share=True)`)
- `requirements.txt` - now also lists `gradio`.
- Everything else (`medassist/config.py`, `medassist/chat.py`, `run_script.py`, `.env.example`) is
  UNCHANGED byte-for-byte from `before/app/`.

`app_artifact_in` = `[medassist_script]` (consumed: `get_response` is reused unchanged).
`app_artifact_out` = `[medassist_app]` (produced: `app.py` exposing `respond` + `gr.ChatInterface`).
Continuity: `before/app` (video 3) == `after/app` (video 2) byte-for-byte; `app_artifact_in` (video
3) == `app_artifact_out` (video 2).

## Slides Outline

No slides this video. `sub_folders` = `[app, notebooks]`. The disk scaffold for
`module_1/video_3/` has only `before/{app,notebooks}` and `after/{app,notebooks}` (no `before/slides`),
matching this declaration.

## Deliverables

- **Before notebook (unsolved)**: `module_1/video_3/before/notebooks/gradio_chat.ipynb`
- **After notebook (solved)**:    `module_1/video_3/after/notebooks/gradio_chat.ipynb`
- **Before app (full copy)**:     `module_1/video_3/before/app/`  (== Video 2 after/app)
- **After app (full copy)**:      `module_1/video_3/after/app/`   (adds `app.py`, gradio in reqs)

(No slides sub-folder this video.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, client, getpass) | 3 min | Code (runnable) |
| Concept 1: From a script to a chat window | 10 min | Problem + Diagram + isolated echo `# None` + app respond `# None` |
| Concept 2: What Gradio hands my function (message + history) | 9 min | Problem + Diagram + inspect `# None` + app messages `# None` |
| Wrap-up + bridge to Video 4 (memory) | 3 min | Markdown |
| **Total** | **~25 min** | |

**sub_folders for this video**: `[app, notebooks]` (no slides).

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook: `module_1/video_3/before/notebooks/gradio_chat.ipynb` (unsolved) and the cell-for-cell
twin `after/notebooks/gradio_chat.ipynb` (solved). Setup cells (0-4) are fully runnable in BOTH.
Only the Beat 3 and Beat 4 teaching code cells ship as a bare `# None` in the before notebook; the
after notebook replaces each `# None` with the filled runnable code shown under "AFTER (filled)".

## Cell 0 - Markdown: Title and Overview

```markdown
# Video 3: A Conversation in Gradio for MedAssist

In Video 2 we drove MedAssist from a script: edit a prompt, run, read the printout. This video
gives MedAssist a real chat window in the browser using Gradio, wrapped around the exact same
OpenAI call we already wrote.

## Learning objectives

By the end of this section you will:
- Wrap our existing OpenAI call in a Gradio chat UI with `gr.ChatInterface`
- Understand what Gradio hands our function on every turn: the new `message` and the `history`
- See why Gradio passing history to our function is not the same as our app having memory

MedAssist component we build today: `app.py`, a Gradio entrypoint whose `respond(message, history)`
reuses the `get_response` function from Video 2. We turn `medassist_script` into `medassist_app`.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab)

We install Gradio and the OpenAI SDK, import what we need, and load our API key. This is the same
key flow as before. Run these setup cells top to bottom; we only stop to fill code once we reach
the teaching cells.
```

## Cell 2 - Code: Installs (fully runnable)

```python
# Install the libraries this video needs.
# gradio gives us the chat UI; openai is the same SDK from Video 2.
!pip install -q gradio==6.19.0 openai==2.43.0
# If Colab shows a dependency warning after this, use Runtime > Restart session once, then re-run.
```

## Cell 3 - Code: Imports + OpenAI client + getpass (fully runnable)

```python
# Imports and the OpenAI client. In Colab we read the key with getpass so it is never hardcoded.
import getpass
import os
import gradio as gr
from openai import OpenAI

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

client = OpenAI()  # reads OPENAI_API_KEY from the environment
MODEL = "gpt-4o-mini"

def get_response(messages):
    # The same call function we wrote in Video 2: send a messages list, return the reply text.
    resp = client.chat.completions.create(model=MODEL, messages=messages)
    return resp.choices[0].message.content

print("Setup ready. Model:", MODEL)
```

## Cell 4 - Markdown: What are we building today?

```markdown
## What are we building today?

Before: MedAssist answers from the command line, one prompt at a time, no window.

After: MedAssist answers in a browser chat window you can type into turn after turn. The trick is
small. Gradio's `gr.ChatInterface` calls a function of ours, `respond(message, history)`, every
time the user sends a message, and shows whatever string we return. Inside `respond` we call the
SAME `get_response` from Video 2. The UI is a thin shell over the call we already have.
```

## Cell 5 - Markdown: Concept 1 Beat 1 - Problem (the script has no window)

```markdown
## Concept 1: From a script to a chat window

Here is the pain. Right now to ask MedAssist anything I open the script, edit the prompt string,
run the cell, and read a printout. To ask a follow-up I edit and run again. There is no window a
person could actually use, and no sense of a conversation. I want to type in a box, hit enter, and
see MedAssist reply, the way any chat app works.

<!-- on camera: re-run the Video 2 style one-shot call, show the bare printout, and say "this is
fine for us, but no real user would talk to a chatbot by editing source code and re-running" -->
```

## Cell 6 - Code: Concept 1 Beat 1 - naive one-shot recap (fully runnable, the felt pain)

```python
# The Video 2 experience: one hardcoded question, one printed answer, no UI.
messages = [{"role": "user", "content": "What is a normal resting heart rate for adults?"}]
print(get_response(messages))
# To ask anything else, I have to edit this cell and run it again. No window, no conversation.
```

## Cell 7 - Markdown: Concept 1 Beat 2 - Diagram (the round trip)

```markdown
### How the chat window, our code, and the API connect

Before any Gradio code, let us see the shape of one chat turn. The browser sends the typed message
to a function of ours; our function calls the OpenAI API; the answer comes back and the browser
shows it. Gradio runs the window and the wiring; we only write the function in the middle.

<!-- DIAGRAM: gradio_openai_round_trip -->
[View diagram: Gradio - our code - OpenAI round trip](../../../../plans/module1/video_3/diagrams/gradio_openai_round_trip.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

This sequence diagram shows one turn: Browser Chat UI sends the message to our `respond()` function,
`respond()` sends the messages to the OpenAI API, OpenAI returns the completion, and `respond()`
returns the answer string back to the chat window.
```

## Cell 8 - Markdown: Concept 1 Beat 3 - Isolated demo lead-in

```markdown
### Isolated demo: the smallest possible chat window

Before we touch MedAssist, let us prove the UI on its own with the tiniest function imaginable: an
echo bot that just repeats what you type. No OpenAI, no MedAssist. This isolates the one new idea,
`gr.ChatInterface` calling our `(message, history)` function and showing what we return.

<!-- on camera: fill an echo function that returns the message unchanged, wrap it in ChatInterface
with type="messages", launch it, and type a couple of lines to show the window working -->
```

## Cell 9 - Code: Concept 1 Beat 3 - isolated echo (bare # None)

```python
# Isolated demo: an echo chat window. No OpenAI yet - just prove the UI calls our function.
# None
```

AFTER (filled):
```python
# Isolated demo: an echo chat window. No OpenAI yet - just prove the UI calls our function.
def echo(message, history):
    # Gradio calls this every turn with the new message and the prior history.
    # We just return a string; here we echo the message straight back.
    return "You said: " + message

gr.ChatInterface(fn=echo, type="messages").launch(share=True)
```

## Cell 10 - Markdown: Concept 1 Beat 4 - App build lead-in

```markdown
### Now we add this to MedAssist, using `get_response`

The echo bot proved the window. Now we make the window talk to the model. We write
`respond(message, history)` that calls the SAME `get_response` function from Video 2 (our
`medassist_script` call logic) and returns its answer, then wrap it in `gr.ChatInterface`. This is
the `app.py` we will save into `after/app/`. The medical disclaimer goes in the interface
description so every user sees that MedAssist is informational, not a diagnosis.

<!-- on camera: fill respond() so it calls get_response on the current message, build the
ChatInterface with a MedAssist title and a not-a-diagnosis description, and launch with share=True
so the public Colab link works; ask a real medical question to show MedAssist answering in the UI -->
```

## Cell 11 - Code: Concept 1 Beat 4 - MedAssist in Gradio (bare # None)

```python
# Beat 4 - wrap MedAssist in a chat window. respond() reuses get_response from Video 2.
# None
```

AFTER (filled):
```python
# Beat 4 - wrap MedAssist in a chat window. respond() reuses get_response from Video 2.
def respond(message, history):
    # For now we answer using only the current message; history is wired in next concept.
    messages = [{"role": "user", "content": message}]
    return get_response(messages)

demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="MedAssist",
    description="Informational only. Not a diagnosis. For emergencies call your local services.",
)
demo.launch(share=True)
```

## Cell 12 - Markdown: Concept 2 Beat 1 - Problem (what does Gradio actually pass me?)

```markdown
## Concept 2: What Gradio hands my function, and why that is not memory yet

MedAssist now answers in the window, but it only ever sees the latest message. Ask "what is a normal
heart rate?" then "and for children?" and the second answer has no idea what we were talking about.
Gradio is actually handing my function more than the new message: it also hands a `history`. To use
it well I first need to see exactly what `message` and `history` look like on each turn.

<!-- on camera: in the running MedAssist window, ask a question then a vague follow-up; show the
follow-up answer is generic because respond() ignored history; say "Gradio is giving us history, we
just are not using it yet, let us look at what it passes" -->
```

## Cell 13 - Markdown: Concept 2 Beat 2 - Diagram (message + history into the call)

```markdown
### The data Gradio passes, turned into an OpenAI call

Every turn, Gradio calls `respond(message, history)`. `message` is the new line the user typed.
`history` is the list of earlier turns as `{"role", "content"}` dictionaries, the same shape the
OpenAI API wants. To answer in context we glue them together: `history + [the new user message]`,
and pass that list to `get_response`.

<!-- DIAGRAM: respond_message_history_flow -->
[View diagram: message + history become the OpenAI messages list](../../../../plans/module1/video_3/diagrams/respond_message_history_flow.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

This flowchart shows `message` and `history` flowing into an assemble step, then into
`get_response(messages)`, then to the OpenAI API and back as the answer. A side note marks that
Gradio re-supplies `history` each turn and it is lost on page reload: this is not real memory yet.
```

## Cell 14 - Markdown: Concept 2 Beat 3 - Isolated demo lead-in

```markdown
### Isolated demo: print what Gradio passes

Let us see it directly. We write a tiny chat function that does not call the model at all; it just
prints `message` and `history` and returns a fixed line. Type two or three messages and watch the
history list grow in the output. This isolates the data shape before we use it in MedAssist.

<!-- on camera: fill a function that prints message and history and returns a constant string; send
two or three messages and point out history starts empty, then accumulates {role, content} dicts -->
```

## Cell 15 - Code: Concept 2 Beat 3 - inspect message/history (bare # None)

```python
# Isolated demo: print exactly what Gradio hands us each turn. No model call.
# None
```

AFTER (filled):
```python
# Isolated demo: print exactly what Gradio hands us each turn. No model call.
def show_inputs(message, history):
    # message is the new user line; history is the list of prior turns as role/content dicts.
    print("message:", message)
    print("history:", history)
    return "Check the cell output to see message and history."

gr.ChatInterface(fn=show_inputs, type="messages").launch(share=True)
```

## Cell 16 - Markdown: Concept 2 Beat 4 - App build lead-in

```markdown
### Now we feed history into MedAssist, using `get_response`

We update `respond` so it sends the conversation so far, not just the latest line. We build
`messages = history + [{"role": "user", "content": message}]` and hand that to `get_response` (still
the Video 2 function). Now the follow-up question is answered in context. This is the final
`respond` that ships in `app.py` for `after/app/`.

<!-- on camera: fill respond() to concatenate history with the new user message and pass it to
get_response; re-ask "what is a normal heart rate?" then "and for children?" and show the second
answer now follows the thread -->
```

## Cell 17 - Code: Concept 2 Beat 4 - MedAssist uses history (bare # None)

```python
# Beat 4 - respond() now sends history + the new message to get_response so answers stay in context.
# None
```

AFTER (filled):
```python
# Beat 4 - respond() now sends history + the new message to get_response so answers stay in context.
def respond(message, history):
    # history is already a list of {"role","content"} dicts; append the new user turn and call.
    messages = history + [{"role": "user", "content": message}]
    return get_response(messages)

demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="MedAssist",
    description="Informational only. Not a diagnosis. For emergencies call your local services.",
)
demo.launch(share=True)
```

## Cell 18 - Markdown: Concept 2 wrap of the idea (history is not memory)

```markdown
### Important: this is not memory yet

Notice what just happened. Gradio kept the visible transcript and handed it back to `respond` each
turn, so the model could follow the thread within this session. But `respond` itself stores nothing.
Reload the page and the history is empty again; open a second tab and it does not share the chat.
The OpenAI API is stateless too: it only knows what we pass in each call. We faked memory by
re-sending the transcript. A real app has to store the conversation itself. That is the next video.

<!-- on camera: reload the Gradio page and show the chat is blank again; say "Gradio held it for the
session, but our app remembers nothing; next video we give MedAssist its own memory" -->
```

## Cell 19 - Markdown: Key takeaways and what comes next

```markdown
## Key takeaways

- MedAssist now has a real browser chat window. We did it by wrapping our existing `get_response`
  call in a `respond(message, history)` function and handing it to `gr.ChatInterface`. The UI is a
  thin shell over the OpenAI call we already had: `medassist_script` became `medassist_app`.
- `type="messages"` is the format to use: `history` arrives as openai-style `{"role","content"}`
  dicts, the same shape the API wants, so we glue `history + [new user message]` and call.
- `respond` must return a string. Returning `None` shows an empty bubble.

## What MedAssist can now do

Answer in a chat window, in context within a session, behind a visible "informational, not a
diagnosis" disclaimer.

## What comes next

Reloading the page wipes the chat: Gradio held the transcript for us, but our app stores nothing,
and the model is stateless. Next video we give MedAssist real memory, a messages list it keeps,
plus a system prompt that sets its informational, not diagnostic, persona.

## Take-home notes (production)

- Show a medical disclaimer in the UI. Studies found medical disclaimers in model outputs fell from
  about a quarter of responses in 2022 to near zero by 2025, and their absence makes people more
  likely to trust unsafe advice. MedAssist keeps the disclaimer visible in the interface.
- Never hardcode the API key in `app.py`. In the notebook we use `getpass`; in the app we read it
  from a `.env` (via `python-dotenv`) that is gitignored. Before deploying to a public Hugging Face
  Space, set the key as a Space secret: Hugging Face injects secrets as environment variables and
  even scans for hardcoded keys.
- `respond` is stateless. Gradio re-feeding `history` each turn is a memory facade, not storage.
  Real chat apps accumulate and persist the conversation themselves, mindful that re-sending the
  whole transcript grows token cost and can hit the context window. That trade-off motivates the
  memory work in Video 4.
```

## App Delta (recap, for the builder)

`app_artifact_in` = `[medassist_script]`. `app_artifact_out` = `[medassist_app]`.

before/app (== Video 2 after/app, byte-for-byte): `medassist/__init__.py`, `medassist/config.py`
(load_dotenv + `client = OpenAI()` + `MODEL = "gpt-4o-mini"`), `medassist/chat.py`
(`get_response(messages)`), `run_script.py`, `requirements.txt` (openai, python-dotenv),
`.env.example`.

after/app delta: add `app.py` (imports `get_response` from `medassist.chat`; defines
`respond(message, history)` building `messages = history + [{"role":"user","content":message}]` and
returning `get_response(messages)`; builds `gr.ChatInterface(fn=respond, type="messages",
title="MedAssist", description="Informational only. Not a diagnosis...")`; ends `demo.launch()`); add
`gradio` to `requirements.txt`. All other files unchanged. after/app must import and smoke-run, and
`respond` plus the `medassist_app` entrypoint must exist by these exact names so Video 4 can extend
them.

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] sub_folders declared: [app, notebooks]; no slides built; no after/slides
- [ ] App Delta states before/app contents and after/app additions by exact artifact name
      (`get_response`, `respond`, `app.py`, `medassist_app`)
- [ ] before/app == Video 2 after/app byte-for-byte recorded; app_artifact_in == Video 2 out
- [ ] Colab setup: install (Cell 2) + imports + client + getpass (Cell 3), all runnable
- [ ] Concept 1 has all 4 beats: problem (5,6), diagram (7), isolated echo `# None` (9), app `# None` (11)
- [ ] Concept 2 has all 4 beats: problem (12), diagram (13), isolated inspect `# None` (15), app `# None` (17)
- [ ] Every concept has a diagram placeholder; 2 diagrams indexed, 2 `<!-- DIAGRAM: -->` in cells
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 11, 15, 17); no leaked solution, no tiers
- [ ] Beat 3 cells are isolated demos (echo, print) not the app; Beat 4 cells advance MedAssist
- [ ] Beat 4 references the prior app artifact `get_response` by exact name
- [ ] app_artifact_in `[medassist_script]` / app_artifact_out `[medassist_app]` stated
- [ ] No slides this video (noted explicitly)
- [ ] No dataset needed this video (stated); assets/ untouched
- [ ] Library versions pinned to web-verified current stable (gradio 6.19.0, openai 2.43.0)
- [ ] Recording timing reasonable for one video (~25 min)
- [ ] Wrap-up (Cell 19) bridges to Video 4 (memory + system prompt)

# RESEARCH VALIDATED (June 2026)

1. https://gradio.app/guides/chatinterface-examples - `gr.ChatInterface(fn=chat, type="messages")`
   with `def chat(message, history)` is the current OpenAI chat pattern; `history` is a list of
   `{"role","content"}` dicts.
2. https://github.com/gradio-app/gradio/issues/9007 - `type="tuples"` deprecated in Gradio 5; the
   messages format is recommended.
3. https://gradio.app/guides/gradio-6-migration-guide - in Gradio 6 `type="messages"` is the default
   and only supported format; passing it explicitly still works (we write it for clarity).
4. https://pypi.org/project/gradio/ - gradio latest stable 6.19.0 (2026-06-17), Python >=3.10.
5. https://pypi.org/project/openai/ - openai latest stable 2.43.0 (2026-06-17); `from openai import
   OpenAI` is current.
6. https://developers.openai.com/api/docs/models/gpt-4o-mini - gpt-4o-mini still exists as the fast,
   affordable small model; valid teaching default.
7. https://gradio.app/docs/gradio/chatinterface - respond must return a `str`; returning None gives
   an empty response.
8. https://github.com/gradio-app/gradio/issues/10559 - ChatInterface history is not persistent across
   reload/restart (sets up the "not memory yet" point).
9. https://www.gradio.app/guides/interface-state - Gradio session state is not shared across users
   and is lost on page refresh.
10. https://apxml.com/courses/python-llm-workflows/chapter-2-python-environment-setup-llm/setting-up-api-keys-securely - load_dotenv + os.getenv pattern for the OpenAI key from a .env.
11. https://huggingface.co/docs/hub/spaces-overview - Hugging Face Spaces inject secrets as env vars
    and scan for hardcoded secrets; app.py + requirements.txt is the deploy convention.
12. https://www.technologyreview.com/2025/07/21/1120522/ai-companies-have-stopped-warning-you-that-their-chatbots-arent-doctors/ - medical disclaimers in model outputs fell from ~26% (2022) to ~1% (2025); their absence raises user risk.
13. https://www.vasundhara.io/blogs/stateful-vs-stateless-llms-whats-the-difference-and-why-it-matters - LLM chat APIs are stateless; context must be re-passed each call (the memory facade).
14. https://mermaid.js.org/syntax/sequenceDiagram.html - sequenceDiagram uses `->>` for requests and
    `-->>` for dashed responses (round-trip diagram convention).

