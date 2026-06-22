# Module 1 Video 3: A Conversation in Gradio (gradio-chat) - Build Plan

## Context

MedAssist so far is a plain Python automation. The learner already has `medassist_script`,
the artifact produced in Video 2 (first-call-automation): a small module whose call function
builds an OpenAI `messages` list, calls `client.chat.completions.create(model="gpt-4o-mini",
messages=...)`, and returns `completion.choices[0].message.content`. It answers from code, but
it only runs in a notebook cell. Nobody can actually talk to it.

This video wraps `medassist_script` in a Gradio chat window so the learner can converse with
MedAssist in the browser, turning one-off calls into a back-and-forth. That Gradio window,
`medassist_app`, becomes the UI every later module plugs into. The video closes by showing the
felt gap that Video 4 fixes: the window shows a full transcript, yet the model answers every
turn as if the previous turns never happened, because the handler sends only the current message
to the API. The transcript is in the browser, not in the model.

The key insight the learner leaves with: a chat UI does not give a model memory. The model is
stateless on every call. What looks like memory is the application choosing to resend prior turns,
and this video deliberately does not resend them yet.

**Coordination with Video 2**: `before/app/` is byte-for-byte Video 2's `after/app/`. It contains
`medassist_script` (the call function plus its OpenAI client setup). This video imports and calls
that exact function from the Gradio handler. It does not re-implement the OpenAI call.

**Coordination with Video 4**: this video hands forward `medassist_app`, a working Gradio
`ChatInterface` whose handler ignores conversation history. Video 4 (simple-memory) takes that same
handler and starts using `history`, appending each user and assistant turn to a messages list it
resends on every call, and adds a short system prompt that sets the MedAssist persona and its
informational, not diagnostic, scope. The amnesia demonstrated at the end of this video is exactly
what Video 4 resolves.

**Key decisions:**
- **Environment**: local laptop + Google Colab (Bedrock only in epilogue/deploy work).
- **LLM**: OpenAI gpt-4o-mini via the OpenAI Python SDK (LiteLLM enters from Module 2; this video
  stays on the raw SDK, consistent with the Module 1 manifest).
- **Library choices**: `gradio>=6,<7` (verified current 6.19.0, June 2026; the tuple chat format was
  removed in gradio 6 and the OpenAI-style messages format is now the default), `openai>=2,<3`
  (verified current 2.43.0, June 2026).
- **Dataset / source choices**: none this video. gradio-chat does not touch the medical corpus; the
  corpus first appears at file-search (Video 6) and the Module 1 epilogue Knowledge Base.
- **App artifact**: carried IN = `medassist_script`; produced OUT = `medassist_app`.
- **Diagram index**:
  - Concept A diagram: `gradio_chat_loop.mmd` (browser to handler to OpenAI request and response loop)
  - Concept B diagram: `stateless_vs_transcript.mmd` (the visible transcript versus what the API call
    actually receives)

## App Delta

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `medassist_script` - the call module from Video 2. It holds the OpenAI client construction
  (`from openai import OpenAI`, key via `getpass`) and a call function that takes a prompt string,
  builds a single-message `messages` list, calls `client.chat.completions.create(model="gpt-4o-mini",
  messages=...)`, and returns `completion.choices[0].message.content`.

What `after/app/` must add this video:
- A new Gradio app module (`medassist_app`) that:
  - imports the existing call function from `medassist_script` (single source of truth; the OpenAI
    call is not duplicated),
  - defines a handler `respond(message, history)` matching the gradio ChatInterface signature. The
    handler IGNORES `history` and calls the `medassist_script` function with only the current
    `message`, then returns the reply string. A `try/except` wraps the call and returns a friendly
    error string on failure.
  - builds `medassist_app = gr.ChatInterface(fn=respond, type="messages", title=..., description=...)`
    where `description` carries a plain informational-not-diagnostic disclaimer (UI level, since no
    system prompt exists yet), and
  - launches it with `medassist_app.launch()`.
- The handler references `medassist_script`'s call function by its exact name. Nothing about the
  OpenAI call changes; this video only puts a UI in front of it and exposes the still-stateless
  behavior.

## Slides Outline

No slides this video. (sub_folders = [app, notebooks]; this is a build-plus-concept video with no
`before/slides/` deck.)

## Deliverables

- **Before notebook (unsolved)**: `module_1/video_3/before/notebooks/gradio_chat.ipynb`
- **After notebook (solved)**:    `module_1/video_3/after/notebooks/gradio_chat.ipynb`
- **Before app (full copy)**:     `module_1/video_3/before/app/`  (== Video 2 after/app)
- **After app (full copy)**:      `module_1/video_3/after/app/`

(No slides deliverable this video.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, client, key) | 3 min | Code (runnable) |
| Section 1: Concept A - wrap the script in a Gradio chat window | 13 min | Problem + Diagram + echo demo (# None) + app build (# None) |
| Section 2: Concept B - the model still forgets (stateless) | 7 min | Problem + Diagram + isolated demo (# None) + app demo (# None) |
| Section 3: Wrap-up and bridge to Video 4 (simple memory) | 3 min | Markdown |
| **Total** | **~26 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

Notebook slug: `gradio_chat.ipynb`. Setup cells (installs, imports, client, key) are fully runnable
in BOTH before and after. Every teaching code cell is a bare `# None` in the before notebook; the
after notebook fills each one with the runnable reference shown under "After fill".

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Video 3: A Conversation in Gradio

So far MedAssist is a script. We call `medassist_script` from a cell, it returns one answer, and
that is the whole interaction. In this video we put a chat window in front of it so we can actually
talk to MedAssist in the browser, the same window every later module will keep using.

By the end you will:
- wrap the existing `medassist_script` call in a Gradio `ChatInterface`,
- talk to MedAssist turn by turn in a browser chat,
- and see, clearly, that the model still forgets every previous turn. That last part is the gap
  Video 4 closes.

Note on scope: MedAssist is informational, not diagnostic. It answers medical questions from
general knowledge and never gives a personalized diagnosis or dosing.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Setup

We install two libraries: `gradio` for the chat UI and `openai` for the model call. If you are on
Colab and an import complains right after install, use Runtime then Restart session once and run the
setup cells again. Installing `gradio` can bump shared packages like `typing_extensions`, and a
restart clears that up.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
!pip install -q "gradio>=6,<7" "openai>=2,<3"
```

## Cell 3 - Code: Imports + OpenAI client + getpass (runnable in before and after)

```python
import getpass
import gradio as gr
from openai import OpenAI

# Same key pattern as Video 2: typed in, never hardcoded.
client = OpenAI(api_key=getpass.getpass("OpenAI API key: "))

MODEL = "gpt-4o-mini"
```

## Cell 4 - Code: The Video 2 call function we are wrapping (runnable in before and after)

```python
# This is medassist_script from Video 2: one prompt in, one answer out.
# We are NOT changing it. Video 3 only puts a UI in front of it.
def ask_medassist(prompt):
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return completion.choices[0].message.content

# Quick sanity check that the carried-in artifact still works:
print(ask_medassist("In one sentence, what is blood pressure?"))
```

## Cell 5 - Markdown: Concept A, Beat 1 - Problem (a chatbot you cannot chat with)

```markdown
## Section 1: Put a chat window in front of MedAssist

<!-- on camera: run ask_medassist once, then point out the obvious problem. It works, but the only
way to use it is to edit a string in a cell and rerun. That is not a chatbot. A real user needs a
window they can type into. -->

`ask_medassist` works, but the only way to use it is to edit a Python string and rerun a cell. No
real user will do that. We need a chat window. Gradio gives us one in a few lines.
```

## Cell 6 - Markdown: Concept A, Beat 2 - Diagram (the chat loop)

```markdown
<!-- DIAGRAM: gradio_chat_loop - a left-to-right loop. The browser chat window sends the typed
message to our Python handler function respond(message, history); the handler calls the OpenAI API
with that message; the API returns a reply; the handler returns the reply string; Gradio renders it
back in the browser as the assistant bubble. Show it as a request going right and a response coming
back left, with the handler in the middle as the only code we write. -->

The diagram below shows the loop: the browser sends your message to a Python function we write, that
function calls OpenAI, and the answer travels back to the browser. Gradio runs the window and the
plumbing; we only write the function in the middle.

- Diagram slug: `gradio_chat_loop.mmd`
- Diagram path: `plans/module1/video_3/diagrams/gradio_chat_loop.mmd`
- Description: Browser chat window to handler `respond(message, history)` to OpenAI API and back; the
  handler is the only piece we author.

[View diagram](diagrams/gradio_chat_loop.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 - Isolated demo lead-in (echo bot)

```markdown
Before we wire the real model, here is the smallest possible Gradio chat: an echo bot. It teaches
the one thing we must get right, the handler signature. A `ChatInterface` handler always takes
`(message, history)` in that order and returns a string. The echo bot just returns whatever you
typed.

<!-- on camera: type the echo handler live. Stress that message is the new text, history is the
past turns Gradio hands us, and we simply return a string. Launch it, type "hello", show it echoes.
This is the shape every chat handler has. -->
```

## Cell 8 - Code: Concept A, Beat 3 - Isolated demo (echo bot) - TEACHING CELL

Before notebook: bare placeholder.

```python
# None
```

After fill:

```python
# Isolated demo: the smallest chat handler. Signature is always (message, history).
def echo(message, history):
    return message

demo = gr.ChatInterface(fn=echo, type="messages", title="Echo Bot")
demo.launch()
```

## Cell 9 - Markdown: Concept A - what the echo bot taught us

```markdown
That is the whole contract. A `ChatInterface` handler is a normal Python function with the signature
`(message, history)`, and whatever string it returns becomes the assistant bubble. The echo bot
returned the message unchanged. To make MedAssist answer, we just return the model's reply instead.

<!-- on camera: pause on the echo bot. Drive home that there is nothing magic here: message in,
string out. The only difference for a real assistant is WHAT string we return. -->
```

## Cell 10 - Markdown: Concept A, Beat 4 - App build lead-in (wire the real model)

```markdown
Now we swap the echo for the real thing. We keep the exact same `(message, history)` signature, but
instead of returning the message we call our carried-in `ask_medassist` function from
`medassist_script` and return its reply. This produces `medassist_app`, the chat window every later
module reuses.

<!-- on camera: write respond(message, history). Call ask_medassist(message). Wrap it in try/except
so a failed call shows a friendly line instead of a red traceback in the chat. Then build
medassist_app as a ChatInterface and launch it. Point at the description text: that is our
informational-not-diagnostic disclaimer, sitting in the UI because we have no system prompt yet. -->
```

## Cell 11 - Code: Concept A, Beat 4 - App build (medassist_app) - TEACHING CELL

Before notebook: bare placeholder.

```python
# None
```

After fill:

```python
# App build: wrap the carried-in ask_medassist in a chat handler.
def respond(message, history):
    # history is the past turns Gradio gives us. We ignore it on purpose this video.
    try:
        return ask_medassist(message)
    except Exception as e:
        return f"Sorry, something went wrong calling the model: {e}"

medassist_app = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="MedAssist",
    description=(
        "MedAssist is an AI assistant for general medical information and education. "
        "It is not a diagnosis and not medical advice. For any real concern, talk to a clinician."
    ),
)
medassist_app.launch()
```

## Cell 12 - Markdown: Concept A - try MedAssist in the browser

```markdown
The cell above opened a real chat window. Ask MedAssist a plain informational question, for example
"What is a fever?" or "What does the liver do?", and watch the answer come back in the browser. This
is the window we keep for the rest of the course; everything we add later shows up right here.

<!-- on camera: type a medical question into the live window, get an answer, and note the
description banner above the chat stating MedAssist is informational, not a diagnosis. Then set up
the next beat: ask a follow-up that depends on the previous turn, and let it fail. -->
```

## Cell 13 - Markdown: Concept B, Beat 1 - Problem (it forgot already)

```markdown
## Section 2: Why does it keep forgetting?

<!-- on camera: in the running chat, ask a first question, get an answer, then ask a pure follow-up
that depends on the first turn, for example "what are its common causes?" with no noun. The model
has no idea what "it" is. Do this live in the chat window so the learner FEELS it. The transcript is
right there on screen, yet the model answered blind. -->

Try this in the chat: ask "What is hypertension?", read the answer, then ask "What are its common
causes?". The model stumbles, because it never saw the first turn. The transcript is sitting right
there in the window, so why does the model not use it? That is the puzzle this section solves.
```

## Cell 14 - Markdown: Concept B, Beat 2 - Diagram (transcript vs what the API sees)

```markdown
<!-- DIAGRAM: stateless_vs_transcript - two stacked lanes for the same second turn. Top lane, "What
the browser shows": the full transcript, user turn 1, assistant turn 1, user turn 2. Bottom lane,
"What our API call sends": only user turn 2, a single message. An arrow from the bottom lane into a
box labeled "OpenAI model (stateless: sees only what we send)". The visual point is the gap: the UI
holds the history, the API call does not, because respond() ignored the history argument. -->

The diagram makes the gap visible. The browser keeps the whole transcript, but our `respond`
function threw the `history` argument away and sent only the latest message. The model is stateless:
it answers using only what we hand it on that one call. The memory we think we see lives in the
browser, not in the model.

- Diagram slug: `stateless_vs_transcript.mmd`
- Diagram path: `plans/module1/video_3/diagrams/stateless_vs_transcript.mmd`
- Description: Two lanes for the same turn. The UI transcript (all turns) versus the single message
  the API call sends; the model box is labeled stateless and sees only what we send.

[View diagram](diagrams/stateless_vs_transcript.mmd)
```

## Cell 15 - Markdown: Concept B, Beat 3 - Isolated demo lead-in (two blind calls)

```markdown
Let us prove the model is stateless with two plain API calls, no Gradio involved. We make one call,
then a second call that refers back to the first. Because each call is independent, the second one
cannot resolve the reference. This is the same amnesia, stripped down to its core.

<!-- on camera: make call one ("Name one common chronic illness."), print it. Then make call two
("What are its main risk factors?") as a brand new, separate request, and show the model has no
anchor for "its". Two separate create() calls means two separate, memoryless conversations. -->
```

## Cell 16 - Code: Concept B, Beat 3 - Isolated demo (two independent calls) - TEACHING CELL

Before notebook: bare placeholder.

```python
# None
```

After fill:

```python
# Isolated demo: two SEPARATE calls. The second cannot see the first.
first = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Name one common chronic illness."}],
)
print("Call 1:", first.choices[0].message.content)

# A brand new call. Nothing from call 1 is included, so "its" has no anchor.
second = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "What are its main risk factors?"}],
)
print("Call 2:", second.choices[0].message.content)
```

## Cell 17 - Markdown: Concept B, Beat 4 - App build lead-in (name the fix, do not build it yet)

```markdown
Back in `medassist_app`, this is exactly what happens on every turn: `respond` ignores `history` and
sends one message. To give MedAssist memory, we would stop ignoring `history`, turn it into a
messages list, append the new turn, and send the whole list every call. We will NOT do that here.
Building that messages list is the whole job of Video 4, simple memory. For now we just confirm the
gap inside our app and name the fix.

<!-- on camera: show respond() again and point at the ignored history argument. Say out loud: "the
fix is to use this, resend it as a messages list. That is the next video." Do not implement memory
now. Leaving the gap open is deliberate. -->
```

## Cell 18 - Code: Concept B, Beat 4 - App-level confirmation (still stateless) - TEACHING CELL

Before notebook: bare placeholder.

```python
# None
```

After fill:

```python
# Confirm the gap at the app level: respond() receives history but does not use it.
# We print what we WOULD have had available, to make the ignored history concrete.
def respond_debug(message, history):
    print("Turns Gradio handed us (ignored this video):", len(history))
    return respond(message, history)

# Re-launch with the debug handler to SEE history arriving while the model still ignores it.
gr.ChatInterface(
    fn=respond_debug,
    type="messages",
    title="MedAssist (history arrives, model ignores it)",
).launch()
```

## Cell 19 - Markdown: Concept B - the one-line change Video 4 will make

```markdown
So the gap is precise and small. `respond` already RECEIVES the full history from Gradio. The only
reason MedAssist forgets is that we do not pass that history on to the model. Video 4 changes exactly
that: it builds a messages list from `history`, appends the new turn, and sends the whole list to
`client.chat.completions.create`. Nothing about the UI changes. Memory is a code decision, not a UI
feature.

<!-- on camera: end on this framing. The window is done. What is missing is one deliberate choice we
make next video: use the history we already have. -->
```

## Cell 20 - Markdown: Section 3 - Wrap-up and bridge to Video 4

```markdown
## What we built and what is next

This video added `medassist_app`: a Gradio chat window wrapping our `ask_medassist` call from
`medassist_script`. We can now talk to MedAssist in the browser, and this same window carries through
every later module.

We also saw the model is stateless. The browser shows a full transcript, but each API call sends only
the current message, so MedAssist forgets every previous turn. The `history` argument is right there,
unused.

Video 4 (simple memory) fixes exactly that: we start using `history`, append every user and assistant
turn to a messages list we resend on each call, and add a short system prompt that sets the MedAssist
persona and its informational, not diagnostic, scope. The amnesia ends there.

Take-homes for a real chat app:
- A simple `return` is fine to learn with, but production chats stream: pass `stream=True` to the
  OpenAI call and `yield` partial text so users see the answer appear instead of waiting.
- Wrap the model call in `try/except` and return a friendly string; never show a raw traceback in chat.
- Never hardcode the API key; we use `getpass`. In Colab, `launch()` creates a public `gradio.live`
  link for about 72 hours that anyone with the URL can use and that spends your key, so close the
  notebook when you are done.
- A chat UI does not give a model memory. Memory is the messages list your code resends. That is the
  one idea to carry into Video 4.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (wrap the script in a Gradio chat; see the model is stateless)
- [ ] App Delta states before/app contents (`medassist_script`) and after/app additions (`medassist_app`), by exact name
- [ ] Colab setup runnable: `!pip install -q "gradio>=6,<7" "openai>=2,<3"`, imports, `OpenAI` client, `getpass`
- [ ] Concept A has all 4 beats (problem, `gradio_chat_loop` diagram, echo-bot `# None`, app-build `# None`)
- [ ] Concept B has all 4 beats (problem, `stateless_vs_transcript` diagram, two-calls `# None`, app-confirm `# None`)
- [ ] Every concept has a diagram placeholder (`gradio_chat_loop.mmd`, `stateless_vs_transcript.mmd`)
- [ ] Every teaching code cell is a bare `# None` in the before notebook (cells 8, 10, 14, 16)
- [ ] Setup cells (2, 3, 4) are fully runnable in both before and after
- [ ] Beat 3 demos are isolated (echo bot; two raw calls); Beat 4 advances `medassist_app`
- [ ] Beat 4 references the prior app artifact `medassist_script` (via `ask_medassist`) by exact name
- [ ] app_artifact_in = `medassist_script`; app_artifact_out = `medassist_app` stated
- [ ] Slides outline present and marked "No slides this video"
- [ ] No dataset this video (gradio-chat does not touch the medical corpus); noted explicitly
- [ ] Library versions pinned to web-verified current stable (gradio 6.19.0, openai 2.43.0; June 2026)
- [ ] `type="messages"` noted as the gradio 6 default, kept explicit for teaching clarity
- [ ] Recording timing reasonable for one video (~26 min, within 20-40)
- [ ] Wrap-up bridges to Video 4 (simple memory: resend the messages list, add the system prompt)
- [ ] Medical scope framed informational-not-diagnostic at the UI level; system-prompt persona deferred to Video 4
- [ ] AI-tells clean (plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators in prose)

# RESEARCH VALIDATED (June 2026)

1. https://gradio.app/guides/creating-a-chatbot-fast - `gr.ChatInterface` handler signature is
   `(message, history)`; with the messages format, `history` is a list of OpenAI-style
   `{"role", "content"}` dicts that Gradio passes automatically each turn.
2. https://gradio.app/docs/gradio/chatinterface - current `ChatInterface` API: `fn`, `title`,
   `description` parameters and `.launch()`; the handler returns or yields a `str` for a simple text reply.
3. https://gradio.app/guides/gradio-6-migration-guide - gradio 6.0 removed the tuple chat format;
   the OpenAI-style messages format is now the default, so `type="messages"` is the default (kept
   explicit in the plan for teaching clarity).
4. https://pypi.org/project/gradio/ - gradio latest stable 6.19.0 (June 17, 2026), requires Python >=3.10;
   `gr.ChatInterface` present.
5. https://pypi.org/project/openai/ - openai latest stable 2.43.0 (June 17, 2026); `from openai import OpenAI`
   is the current client style: `client = OpenAI(api_key=...)`.
6. https://platform.openai.com/docs/guides/completions - `client.chat.completions.create(model=..., messages=...)`
   and `completion.choices[0].message.content` is the current response shape for gpt-4o-mini.
7. https://www.gradio.app/guides/interface-state - a ChatInterface handler may accept but ignore
   `history`, sending only the current message, so each LLM call is independent (the stateless demo).
8. https://atlan.com/know/are-llms-stateless/ - LLMs are stateless per call; apparent memory is the
   application re-injecting prior turns as tokens, not native model memory (the core teaching insight).
9. https://gradio.app/guides/understanding-gradio-share-links - Colab `launch()` share links are
   public `gradio.live` URLs, expire after ~72 hours, and anyone with the link can use the app.
10. https://www.gradio.app/guides/streaming-outputs - production responsiveness uses `stream=True`
    plus `yield` of accumulated partials; Gradio sends only the diff (the streaming take-home).

