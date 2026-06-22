# Module 1 Video 2: Your First Call to OpenAI, Automated - Cell-by-Cell Build Plan

slug: first_call_automation
sub_folders: [app, notebooks, slides]
(human-facing label: first-call-automation)

## Context

MedAssist does not exist yet as code. Video 1 was the finished-product demo (slides only, no app),
so this video is the FIRST one that produces real MedAssist code. The learner starts from an empty
project that holds only an API key in a `.env` file, and leaves with `medassist_script`: a small,
clean Python program that asks OpenAI medical questions and prints the answers, driven entirely from
code.

This video merges the two source topics "Your First Call to the OpenAI API (script)" and "Automating
Calls in a Script" into one story: we make ONE call, understand exactly what went over the wire and
what came back, then turn that single call into a tiny automation that runs the same prompt over a
list of questions. Every call is independent. The model remembers nothing between calls. That felt
gap is deliberate: it is the exact pain we solve with memory in Video 5.

The key insight the learner leaves with: talking to an LLM from code is a plain request and response.
You send a list of messages with roles, you get back a completion object, and you read the reply out
of `response.choices[0].message.content`. There is no hidden state. If you want the model to remember,
you have to resend the history yourself.

**Coordination with Video 1**: Video 1 is a slides-only demo (`sub_folders: [slides]`), so it produces
NO app. There is no prior `after/app/` to copy. This video's `before/app/` therefore starts from the
module baseline: an empty project containing only a `.env` file with `OPENAI_API_KEY`. `app_artifact_in`
is `[]`. This is the documented, expected state for the first app-producing video of the module.

**Coordination with Video 3**: This video hands forward `medassist_script` with a reusable
`ask(question)` function. Video 3 ("A Conversation in Gradio", the next app video) wraps that exact
`ask` function in a Gradio `gr.ChatInterface(fn=...)` so the same call logic runs in a browser chat.
Defining `ask` now is the seam the UI plugs into later, not over-engineering.

**Key decisions:**
- **Environment**: local laptop + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI Chat Completions API, model id `gpt-4o-mini` per the manifest. Called with the raw
  OpenAI SDK in Module 1 (LiteLLM is introduced from Module 2 on, so it is NOT used here).
- **Library choices**: `openai` (>= 1.50, the explicit-client pattern; the SDK is at v2.x in 2026 and
  the `client.chat.completions.create` pattern is unchanged), `python-dotenv` (for the .py script's
  `.env` loading). No torch/transformers/langgraph/faiss this video - they arrive in later videos.
- **Dataset / source choices**: none loaded this video. The MedQA `MedRAG/textbooks` corpus enters at
  Video 6 (file search). Here the "medical questions" are a small hardcoded Python list, not a dataset.
- **App artifact**: carried IN = `[]` (Video 1 produced no app); produced OUT = `medassist_script`
  (the module `medassist_script.py` exposing `ask(question) -> str`, plus `.env.example`, `.gitignore`,
  `requirements.txt`, `README.md`).
- **Medical-domain framing**: informational, not diagnostic. A single light system-prompt line keeps
  MedAssist honest about scope here; the full MedAssist persona and scope are formalized in Video 5,
  so we stay deliberately light now to avoid stealing that lesson.

**Diagram index:**
- Diagram slug: `round_trip.mmd`
- Diagram path: `plans/module1/video_2/diagrams/round_trip.mmd`
- Description: A Mermaid sequenceDiagram of ONE chat-completion round trip. Lifelines: Script,
  OpenAI API, Model. Script sends the messages list (system + user) with `->>`; OpenAI API forwards
  the prompt to the Model; the Model returns a completion which OpenAI API sends back to the Script
  with `-->>`; the Script reads `choices[0].message.content`. Happy path only, no error arrows, kept
  deliberately simple for a first-timer.

- Diagram slug: `automation_loop.mmd`
- Diagram path: `plans/module1/video_2/diagrams/automation_loop.mmd`
- Description: A Mermaid flowchart (LR) of the automation. A `questions` list feeds a loop; each
  iteration calls `ask(question)` which makes one independent API call and appends to an `answers`
  list. A side note bubble states "each call is independent - the model remembers nothing between
  calls", visually planting the memory gap that Video 5 fills.

## App Delta

What `before/app/` already contains (the module baseline; there is no prior video after/app to copy
because Video 1 was slides-only):
- An empty project skeleton with only a `.env` file holding `OPENAI_API_KEY=...` (the API key the
  source design says the learner starts with). No Python modules yet.
- `app_artifact_in = []`.

What `after/app/` must add this video (this realizes Beat 4 of both concepts):
- `medassist_script.py` - the module that IS `medassist_script`. It contains, in order:
  - imports: `import os`, `from dotenv import load_dotenv`, `from openai import OpenAI`
  - `load_dotenv()` then `api_key = os.getenv("OPENAI_API_KEY")` with a one-line guard that raises a
    clear `RuntimeError` if the key is missing (the only defensive code; error handling beyond this is
    a documented take-home, not baked in)
  - `client = OpenAI()` (auto-reads `OPENAI_API_KEY` from the environment)
  - `MODEL = "gpt-4o-mini"` (a single constant; the one line to change to refresh the model later)
  - `SYSTEM_PROMPT` - one light informational line: MedAssist gives general educational health
    information only, does not diagnose or prescribe, and tells users to consult a professional
  - `def ask(question: str) -> str:` - builds `messages = [{"role": "system", ...},
    {"role": "user", "content": question}]`, calls `client.chat.completions.create(model=MODEL,
    messages=messages)`, returns `response.choices[0].message.content`
  - `if __name__ == "__main__":` - a `questions` list of a few medical questions, a `for` loop that
    calls `ask(q)` for each and prints the question and answer; each call is independent
- `.env.example` - `OPENAI_API_KEY=sk-...` template (the real `.env` is git-ignored)
- `.gitignore` - ignores `.env`
- `requirements.txt` - `openai` and `python-dotenv` (every installed package is recorded here)
- `README.md` - how to set the key and run `python medassist_script.py`

`app_artifact_out = medassist_script` (the importable `medassist_script.py` exposing `ask(question)`,
`client`, `MODEL`, and `SYSTEM_PROMPT`). Continuity rule recorded: because Video 1 produced no app,
`before/app` of this video is the module baseline rather than a byte-for-byte copy of a prior
`after/app`; from Video 3 on, the standard `before/app (K) == after/app (K-1)` invariant applies, and
Video 3's `app_artifact_in` will equal this video's `app_artifact_out` (`medassist_script`).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented by the instructor, not filled in. Standalone
sentence titles, at most about six lines per slide, diagram-forward. Seven slides:

- Slide 1 (title / hook): "MedAssist starts with a single sentence sent to a model."
  Body: We open the project. There is nothing here yet except an API key in a `.env` file. By the end
  of this video we will have code that asks a medical question and prints the model's answer.
- Slide 2 (the problem felt): "Typing questions into a chat window does not scale."
  Body: A human can paste one question into a website. We want our software to ask, on its own, from
  code, and to repeat that for many questions. To do that we have to learn how the call actually works.
- Slide 3 (the concept): "An LLM call is a plain request and response."
  Body: We send a list of messages, each with a role. We get back a completion object. We read the
  reply out of it. No magic, no hidden memory.
- Slide 4 (the diagram): "One question makes one round trip to the API." Carries `round_trip.mmd`.
  Body: Script sends the messages, the API runs the model, the answer comes back, we read
  `choices[0].message.content`. Points at the sequence diagram.
- Slide 5 (message roles): "Roles tell the model who is speaking."
  Body: system sets behavior and scope, user is the question, assistant is the model's reply. Today we
  send system + user. The growing list of messages is how memory will work later.
- Slide 6 (automation): "One call becomes many with a simple loop." Carries `automation_loop.mmd`.
  Body: We put the call in a function and run it over a list of questions. Each call is independent.
  The model remembers nothing between them. Points at the flowchart.
- Slide 7 (bridge into the build): "Next we write `medassist_script` and run it."
  Body: We turn this into a small clean script, `medassist_script`, with an `ask` function and a loop
  over medical questions. That script is the seed of MedAssist.

## Deliverables

- **Before notebook (unsolved)**: `module_1/video_2/before/notebooks/first_call_automation.ipynb`
- **After notebook (solved)**:    `module_1/video_2/after/notebooks/first_call_automation.ipynb`
- **Before app (full copy)**:     `module_1/video_2/before/app/` (module baseline: `.env` only; no prior after/app to copy)
- **After app (full copy)**:      `module_1/video_2/after/app/` (contains `medassist_script`)
- **Before slides (HTML deck)**:  `module_1/video_2/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, OpenAI client, getpass key) | 3 min | Code (runnable) |
| Section 1, Concept A: Your first call (problem, round_trip diagram, isolated `# None`, app-build `# None`) | 12 min | Problem + Diagram + 2 live-fill cells |
| Section 2, Concept B: Automating the calls (problem, automation_loop diagram, isolated `# None`, app-build `# None`) | 9 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Assemble `medassist_script` (after/app delta) and run it | 3 min | Live app code |
| Section 4: Wrap-up, take-homes, bridge to Video 3 | 1 min | Markdown |
| **Total** | **~28 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `first_call_automation`. Two concepts, each with the full 4-beat arc. Setup cells
(install, imports, client, getpass) are fully runnable in BOTH the before and after notebooks; only
the four teaching cells (Beat 3 and Beat 4 of each concept) are a bare `# None` in the before
notebook and filled, runnable code in the after notebook. The filled code shown under each `# None`
cell below is the AFTER-notebook reference the instructor reads while filling the before cell live.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🩺 Video 2: Your First Call to OpenAI, Automated

In this video we write the very first piece of MedAssist: a small Python program that asks OpenAI a
question and prints the answer, then runs that same call over a list of questions on its own.

## Learning objectives

By the end of this video you will be able to:
- Call the OpenAI chat API from Python and read the reply out of the response
- Explain the message roles (system, user, assistant) and the shape of the completion object
- Turn a single call into a small automation loop over many questions
- See, first hand, that every call is independent and the model has no memory yet

## What MedAssist gains today

We produce `medassist_script`: a clean script with an `ask(question)` function and a loop over a few
medical questions. This script is the seed that every later video grows.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab) ⚙️

We are running in Google Colab. Colab does not ship the OpenAI library, so first we install it. Then
we import what we need and set our API key for this session. We never paste the key into the code; we
type it into a hidden prompt so it does not get saved in the notebook.
```

## Cell 2 - Code: Installs (fully runnable, both notebooks)

```python
# Install the libraries this video needs.
# openai: the official OpenAI Python SDK (the explicit-client pattern).
# python-dotenv: lets the standalone medassist_script.py read the key from a .env file.
!pip install -q openai python-dotenv
```

## Cell 3 - Code: Imports + OpenAI client + getpass key (fully runnable, both notebooks)

```python
import os
from getpass import getpass
from openai import OpenAI

# Type the key into a hidden prompt; it is stored only for this Colab session.
# The OpenAI() client automatically reads OPENAI_API_KEY from the environment.
os.environ["OPENAI_API_KEY"] = getpass("OpenAI API Key: ")

client = OpenAI()
MODEL = "gpt-4o-mini"  # a small, fast, inexpensive model - perfect for learning

print("Client ready. Model:", MODEL)
```

## Cell 4 - Markdown: What are we building today?

```markdown
## What are we building today? 🛠️

Right now we have nothing but a client and a model name. We are going to:

1. Send ONE question and read the answer (understanding exactly what goes out and comes back).
2. Wrap that in a tiny function and run it over a LIST of questions, automatically.

Before: an empty project with only an API key.
After: `medassist_script`, a script that asks medical questions and prints the answers from code.
```

## Cell 5 - Markdown: Concept A, Beat 1 - The problem

```markdown
## 1. Your first call: from a question to an answer, in code 💬

I can open a chat website and type a medical question and get an answer. But MedAssist is software.
It has to ask the model from code and read the answer back as a Python string I can use.

So the first thing I need to understand is: what exactly do I send, and what exactly comes back? If I
do not understand the shape of the request and the response, everything later (memory, tools, RAG)
will feel like magic. Let's make one real call and look at it closely.

<!-- on camera: open a chat site, paste a question, then say "now I need this same thing, but from code, returning a Python string" -->
```

## Cell 6 - Markdown: Concept A, Beat 2 - Diagram (round trip)

```markdown
### One question, one round trip 🔁

<!-- DIAGRAM: sequenceDiagram of one chat-completion round trip. Lifelines: Script, OpenAI API, Model. Script ->> OpenAI API: messages [system, user]. OpenAI API ->> Model: run the prompt. Model -->> OpenAI API: completion. OpenAI API -->> Script: choices[0].message.content. Happy path only, no error arrows. -->
[View diagram: one call round trip](../../../../plans/module1/video_2/diagrams/round_trip.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the whole trip: our script sends a list of messages, the API runs the model, and a
completion object comes back. We pull the answer out of `choices[0].message.content`. That is the
entire mechanic of talking to an LLM from code.
```

## Cell 7 - Markdown: Concept A, Beat 3 - Isolated demo lead-in

```markdown
### Isolated demo: one call, then look at what came back 🔬

Let's make a single call in isolation, not the app yet, just to see it work. We will send a system
message that sets a helpful tone and one user question, then print the reply. After that we will peek
at the rest of the completion object so the envelope is not a mystery.

<!-- on camera: type the messages list live, run it, read the answer, then print the whole object and point at finish_reason and usage -->
```

## Cell 8 - Code: Concept A, Beat 3 - Isolated demo (# None in before)

```python
# None
```

After-notebook fill (the instructor's reference for Cell 8):

```python
# A single, isolated call - not the app yet, just to see the round trip.
response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are a helpful assistant. Answer briefly."},
        {"role": "user", "content": "What is a common symptom of seasonal allergies?"},
    ],
)

# The reply lives at choices[0].message.content.
print(response.choices[0].message.content)

# Peek at the envelope: why it stopped, and how many tokens it used (tokens drive cost).
print("finish_reason:", response.choices[0].finish_reason)
print("usage:", response.usage)
```

## Cell 9 - Markdown: Concept A, Beat 4 - App-build lead-in

```markdown
### Now we start MedAssist: an `ask` function 🩺

The isolated call works, but a one-off call buried in a cell is not a program. Let's give MedAssist
its first real piece: a function `ask(question)` that takes a question string, sends it with a light
medical system prompt, and returns the answer string. This is the function `medassist_script` is
built around, and the same function Video 3 will hand to the Gradio chat UI.

<!-- on camera: explain we are writing the seed of the app; ask() is the seam everything plugs into later -->
```

## Cell 10 - Code: Concept A, Beat 4 - App build, the ask function (# None in before)

```python
# None
```

After-notebook fill (the instructor's reference for Cell 10):

```python
# The first real piece of MedAssist: a reusable ask() function.
# A light, informational system prompt - the full MedAssist persona is formalized in Video 5.
SYSTEM_PROMPT = (
    "You are MedAssist, a medical information assistant. "
    "You give general, educational health information only. "
    "You do not diagnose, prescribe, or give personalized medical advice. "
    "Always remind the user to consult a qualified healthcare professional."
)

def ask(question: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content

# Try it once.
print(ask("What is a fever?"))
```

## Cell 11 - Markdown: Concept A recap

```markdown
We now have `ask(question)`: one function that turns a question into an answer using OpenAI, with a
medical, informational system prompt. That is the heart of MedAssist. Next, let's make it do more than
one question at a time.
```

## Cell 12 - Markdown: Concept B, Beat 1 - The problem

```markdown
## 2. Automating the calls: one function, many questions ⚡

Calling `ask(...)` once is fine, but I do not want to retype the call for every question. Real software
asks many questions, often the same way, without me sitting there. I want to hand it a list of
questions and get back a list of answers.

There is one thing to notice while we do this, and it matters a lot later: each call is completely
independent. The API does not remember the previous question. If I ask a follow-up, the model has no
idea what we were just talking about. We will FEEL that gap here, and we will fix it with memory in
Video 5.

<!-- on camera: stress that the API is stateless; ask a follow-up that obviously needs context and show it falls flat -->
```

## Cell 13 - Markdown: Concept B, Beat 2 - Diagram (automation loop)

```markdown
### Many questions in, many answers out 📃

<!-- DIAGRAM: flowchart LR of the automation loop. A questions list -> a loop -> ask(question) makes one independent API call -> append to an answers list -> repeat. A side note bubble reads "each call is independent: the model remembers nothing between calls", planting the memory gap that Video 5 fills. -->
[View diagram: automation loop](../../../../plans/module1/video_2/diagrams/automation_loop.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows a list of questions flowing through a loop. Each turn of the loop makes one fresh,
independent call and collects one answer. Nothing is shared between the calls - that independence is
the point.
```

## Cell 14 - Markdown: Concept B, Beat 3 - Isolated demo lead-in

```markdown
### Isolated demo: loop over a small list 🔁

Let's prove the idea in isolation first. We take a tiny list of plain questions and loop over them,
calling the API once per question and printing each answer. No app yet, just the loop mechanic.

<!-- on camera: type the list and the for loop live; point out that each iteration is a brand new call -->
```

## Cell 15 - Code: Concept B, Beat 3 - Isolated demo loop (# None in before)

```python
# None
```

After-notebook fill (the instructor's reference for Cell 15):

```python
# Isolated demo: the same call, run over a list - not the app yet.
prompts = [
    "What is hypertension?",
    "Name two common symptoms of the flu.",
    "What does 'BMI' stand for?",
]

for prompt in prompts:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    print("Q:", prompt)
    print("A:", response.choices[0].message.content)
    print("-" * 40)
```

## Cell 16 - Markdown: Concept B, Beat 4 - App-build lead-in

```markdown
### MedAssist runs a batch of medical questions 🩺

Now we bring the loop into MedAssist by reusing the `ask` function we wrote in part 1. We give
MedAssist a list of medical questions and have it answer each one, collecting the answers. This is the
`__main__` behavior `medassist_script` will have: hand it questions, get answers, every call
independent.

<!-- on camera: reuse ask() from before; emphasize we are not rewriting the call, we are reusing the app's function -->
```

## Cell 17 - Code: Concept B, Beat 4 - App build, the loop over ask (# None in before)

```python
# None
```

After-notebook fill (the instructor's reference for Cell 17):

```python
# Reuse the MedAssist ask() function over a list of medical questions.
questions = [
    "What is a common symptom of seasonal allergies?",
    "What is hypertension?",
    "What does 'BMI' stand for?",
]

answers = []
for question in questions:
    answer = ask(question)          # each call is independent - no memory between them
    answers.append(answer)
    print("Q:", question)
    print("A:", answer)
    print("-" * 40)

print(f"Collected {len(answers)} answers.")
```

## Cell 18 - Markdown: Concept B recap

```markdown
We just drove MedAssist over a whole list of questions from code, reusing the same `ask` function.
Notice we never told it about earlier questions - every answer was produced from scratch. That is the
automation working, and also the memory gap we will close in Video 5.
```

## Cell 19 - Markdown: Wrap-up, take-homes, and what comes next

```markdown
## Wrap-up: MedAssist can talk now 🎉

### What MedAssist can do now
- It has an `ask(question)` function that sends a question to OpenAI and returns the answer.
- It can run that over a list of medical questions, all from code.

### Take-homes worth remembering
- Keep your key secret: never hardcode it, never commit `.env`. Leaked keys get scraped within seconds
  and can run up real bills.
- The API is stateless. Each call is independent and the model remembers nothing. For a real
  conversation you have to resend the history yourself - that is exactly what memory is (Video 5).
- Watch tokens and cost: the `usage` field shows how many tokens a call used, and output tokens cost
  more than input tokens. `gpt-4o-mini` is a small, cheap model, ideal while learning.
- Real software adds error handling (for invalid keys, rate limits, network blips). We kept the first
  script simple on purpose; robust handling is a step up toward production, not part of the first call.

### What comes next (Video 3)
We will wrap this exact `ask` function in a Gradio chat window so we can talk to MedAssist in the
browser, turning one-off calls into an actual back-and-forth.
```

## App build reference (after/app delta)

This section restates, for `/build-video`, the concrete `after/app/` that realizes Beat 4. `before/app/`
is the module baseline (a `.env` with `OPENAI_API_KEY` only; no prior `after/app` exists because Video 1
was slides-only). `after/app/` adds the `medassist_script` artifact:

```
module_1/video_2/after/app/
  medassist_script.py
  .env.example
  .gitignore
  requirements.txt
  README.md
```

`medassist_script.py` (the realized `app_artifact_out`, this is the filled solution state):

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load the key from a local .env file (never hardcode it, never commit .env).
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY is not set. Create a .env file from .env.example.")

client = OpenAI()                # auto-reads OPENAI_API_KEY from the environment
MODEL = "gpt-4o-mini"            # one line to change if you want a different model

SYSTEM_PROMPT = (
    "You are MedAssist, a medical information assistant. "
    "You give general, educational health information only. "
    "You do not diagnose, prescribe, or give personalized medical advice. "
    "Always remind the user to consult a qualified healthcare professional."
)


def ask(question: str) -> str:
    """Send one question to OpenAI and return the answer text. Each call is independent."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    questions = [
        "What is a common symptom of seasonal allergies?",
        "What is hypertension?",
        "What does 'BMI' stand for?",
    ]
    for question in questions:
        print("Q:", question)
        print("A:", ask(question))
        print("-" * 40)
```

`requirements.txt`:

```
openai>=1.50
python-dotenv>=1.0
```

`.env.example`:

```
OPENAI_API_KEY=sk-your-key-here
```

`.gitignore`:

```
.env
__pycache__/
```

`README.md` (short): how to copy `.env.example` to `.env`, paste the key, `pip install -r
requirements.txt`, and run `python medassist_script.py`.

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has the emoji title + objectives)
- [ ] App Delta states before/app contents (module baseline, `.env` only) and the after/app additions
      (`medassist_script`) by exact artifact name
- [ ] Colab setup runnable: Cell 2 install (`openai`, `python-dotenv`), Cell 3 imports + `OpenAI()`
      client + `getpass` key
- [ ] Concept A has all 4 beats (problem Cell 5, diagram Cell 6, isolated `# None` Cell 8, app-build
      `# None` Cell 10)
- [ ] Concept B has all 4 beats (problem Cell 12, diagram Cell 13, isolated `# None` Cell 15, app-build
      `# None` Cell 17)
- [ ] Every concept has a diagram placeholder (round_trip.mmd, automation_loop.mmd) with an index entry
- [ ] Every teaching code cell is a bare `# None` in the before notebook (Cells 8, 10, 15, 17)
- [ ] Beat 3 cells are isolated demos (Cells 8, 15: standalone, do not depend on the app)
- [ ] Beat 4 cells advance MedAssist (Cell 10 defines `ask`; Cell 17 loops `ask` over questions)
- [ ] app_artifact_in (`[]`) and app_artifact_out (`medassist_script`) stated
- [ ] before/app == prior after/app continuity recorded (documented exception: Video 1 produced no app,
      so before/app is the module baseline; Video 3 onward uses the byte-for-byte invariant)
- [ ] Slides outline present (7-slide before deck)
- [ ] No dataset loaded this video (the MedQA corpus enters at Video 6); medical questions are a Python list
- [ ] Library versions web-verified current (openai v2.x in 2026, Chat Completions pattern unchanged)
- [ ] Recording timing reasonable (~28 min, sectioned by the 4-beat arc)
- [ ] Wrap-up (Cell 19) bridges to Video 3 (Gradio wraps `ask`)
- [ ] AI-tells clean (plain ASCII, no em/en dashes, no Unicode multiplication, no bare separators in prose)

# RESEARCH VALIDATED (June 2026)

1. https://github.com/openai/openai-python - The official SDK uses the explicit client pattern
   `client = OpenAI()` then `client.chat.completions.create(model=..., messages=[...])`, reply read from
   `response.choices[0].message.content`. This is the pattern used in the notebook and `medassist_script`.
2. https://pypi.org/project/openai/ - The OpenAI Python SDK is at v2.x in 2026 (v2.43.0, June 17 2026);
   `pip install openai` installs the current series and the `chat.completions.create` interface is
   unchanged from v1. Justifies the loose floor `openai>=1.50` rather than an aggressive pin.
3. https://platform.openai.com/docs/guides/migrate-to-responses - Chat Completions remains supported
   indefinitely even though OpenAI now recommends the Responses API for new agentic projects. The course
   uses Chat Completions deliberately: the explicit `messages` list is what teaches the stateless/memory
   lesson in Video 5.
4. https://platform.openai.com/docs/models/gpt-4o-mini - `gpt-4o-mini` is available in 2026, a fast,
   affordable small model - the manifest-pinned model id used as the `MODEL` constant. Advisory: it is
   now considered legacy versus GPT-5.4 mini/nano, but it is fully available and a one-line swap; the
   manifest pin is followed to keep the course consistent.
5. https://community.openai.com/t/hi-i-want-to-pass-multiple-prompts-in-chatcompletion-create-api/698428
   - The OpenAI API is stateless; every call is independent and retains no memory of previous calls. This
   is the basis of the automation concept and the felt memory gap that motivates Video 5.
6. https://help.openai.com/en/articles/5112595-best-practices-for-api-key-safety and
   https://markaicode.com/howto/openai-api-install-and-environment-variables-setup/ - Use environment
   variables / `.env` for the key, never hardcode or commit it; load with `python-dotenv`
   (`load_dotenv()` + `os.getenv("OPENAI_API_KEY")`) in a script and `getpass.getpass()` in a notebook.
   Justifies the dual key handling: getpass in the notebook, dotenv in `medassist_script`.
7. https://gradio.app/docs/gradio/chatinterface - `gr.ChatInterface(fn=...)` wraps any Python function,
   confirming that defining `ask(question)` now is the exact seam Video 3 plugs the Gradio UI into.
8. https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create
   - The completion object exposes `choices[0].finish_reason` ("stop" = complete) and `usage`
   (prompt/completion/total tokens); these are the fields the notebook inspects to demystify the envelope
   and introduce token/cost awareness.




