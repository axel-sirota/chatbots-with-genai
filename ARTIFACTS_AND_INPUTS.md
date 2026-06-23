# MedAssist Course: Artifacts and Inputs Documentation

## Overview

This document describes the **INPUT** sources that drive a module's design, and the **OUTPUTS** that research and build phases produce. It is the specification for understanding module continuity, artifact flow, and research plan structure.

---

## PART 1: COURSE MANIFEST (Input)

**Source file:** `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`

This is the definitive course specification, read by every research and build command. It is updated via `/init-course`. It contains:

### 1.1 The Audience

- Software developers and ML-adjacent engineers, mid-level, building their first real LLM application
- Python and PyTorch beginner to intermediate
- Beginner at LLM chatbots and agents
- Known misconceptions addressed: LLMs do not have memory by default; tools are plain functions, not magic

### 1.2 The Course Arc

- **Project:** MedAssist, a medical-knowledge chatbot (informational, not diagnostic)
- **Scope:** built cumulatively across 8 modules + optional 6.5, from a single OpenAI call to a HIPAA-ready Bedrock in-account deployment
- **Corpus:** MedQA 18-textbook set, stored gitignored at `assets/medical_textbooks/`, mirrored on HF as `MedRAG/textbooks` (~125,847 chunks, 1000 chars max, LangChain RecursiveCharacterTextSplitter)
  - License: Textbooks are copyrighted, research-use only; cite Xiong et al. 2024 (arXiv:2402.13178)
  - Raw text never committed or redistributed; learners load from HF mirror
- **Continuity chain:** medassist_script → medassist_app → +memory +persona → +web_search → +file_search → same on Bedrock
  - Each video K's `app_artifact_in` equals video K-1's `app_artifact_out` by exact artifact name
  - Beat 4 of every concept references the prior video's artifact

### 1.3 Stack (Locked Decisions)

- **Environment:** local laptop + Google Colab (Bedrock only in epilogue/Module 7–8)
- **LLM:** OpenAI `gpt-4o-mini` (Chat Completions), via raw SDK in Module 1, then LiteLLM from Module 2 on
- **Libraries:** transformers, PyTorch, pandas, PEFT, LangGraph, sentence-transformers + FAISS, Pinecone + Haystack, Bedrock KB, mem0, serper.dev, Gradio, Langfuse, DeepEval, boto3 (epilogues only)
- **Key constraint:** gpt-4o-mini is the pinned model id; one-line swap allowed if research confirms a different model

### 1.4 Teaching Philosophy

- **One product, built incrementally:** same codebase grows video by video; nothing is throwaway
- **Problem-first, felt pain:** show the app fall short (memory gap, keyword search missing synonyms) BEFORE the fix
- **Diagrams are primary teaching device:** every concept taught with Mermaid diagram before code
- **Concepts in notebooks, product in app code:** notebooks explain "how does this API work?", the app is the spine carrying concepts into the real product
- **Slides set up the concept:** short HTML decks presented before builds; learner-facing slides are not lecture notes
- **Every module ends scored in Gradio:** same Gradio UI from Module 1, each module re-runs a probe set to show improvement visible
- **Every module has a Bedrock epilogue:** migrate that module's work into AWS (Bedrock model, Knowledge Base, later SageMaker/ECS)
- **No AI-tells:** Plain ASCII in all authored content (no em/en dashes, no Unicode multiplication, no bare `---` separators); emojis in headers are encouraged

---

## PART 2: MODULE-LEVEL DESIGN (Input)

**Source file:** `new_version/plans/MedAssist_Module_N.md`

Each module's design document specifies the per-video learning objectives and deliverable state, upstream of research and build. Example (Module 1, excerpt):

```markdown
### Video 2: Your First Call to the OpenAI API (script)

**Description:** We write the smallest possible Python script that sends one message to 
the OpenAI chat API and prints the reply...

**Explained with:** a Mermaid sequence diagram of one request and response round trip 
between the script and the API.

**Before:** an empty project with only an API key in a .env file.
**After:** a script that gets a single answer from the model.

**Learning objective towards:** call the OpenAI chat API from Python and read the response.
```

The upstream design is **minimal and outcome-focused**, not task-detailed. It specifies the PROBLEM and the GOAL, not the implementation steps. Research fills in the details.

---

## PART 3: SHARED ASSETS (Input)

**Locations:** `assets/medical_textbooks/`, `assets/fine_tuning_datasets/`, etc.

### 3.1 Medical Textbooks Corpus

**Pattern:** Gitignored shared corpus, referenced (not copied) by all videos that need it.

- **Location:** `assets/medical_textbooks/` (gitignored, only README.md + .gitignore tracked)
- **What it is:** 18 USMLE-reference medical textbooks, ~125,847 chunks pre-split
- **Learner load path:** `from datasets import load_dataset; ds = load_dataset("MedRAG/textbooks", split="train")`
- **Raw text source:** `en/*.txt` from the MedQA release (https://github.com/jind11/MedQA)
- **gitignore pattern:**
  ```
  *
  !.gitignore
  !README.md
  ```
  All raw text files are ignored; only documentation is tracked.

**Critical rule:** Code is COPIED full into every `before/` and `after/` folder (so every video is runnable standalone). **Data is SHARED** — not copied — because corpora are large. Apps reference the data by path or HF dataset id.

---

## PART 4: MODULE INDEX (Output of Research, Input to Build)

**Source file:** `plans/module<N>/INDEX.md`

Produced by `/run-research-module`, this is the **status tracker** and **continuity manifest** for the module.

### 4.1 Example Structure (Module 1 INDEX)

```markdown
| id        | slug                  | research plan                    | research | verified | card  | build |
|-----------|----------------------|----------------------------------|----------|----------|-------|-------|
| m1-v1     | finished-demo        | plans/module1/video_1.md         | [x]      | [x]      | [ ]   | [ ]   |
| m1-v2     | first-call-automation| plans/module1/video_2.md         | [x]      | [x]      | [ ]   | [ ]   |
| m1-v3     | gradio-chat          | plans/module1/video_3.md         | [x]      | [x]      | [ ]   | [ ]   |
...
| m1-epilogue | bedrock-same-calls | plans/module1/video_epilogue.md  | [x]      | [x]      | [ ]   | [ ]   |

## Continuity chain (verified)

v1  in []                                            out []
v2  in []                                            out medassist_script
v3  in medassist_script                              out medassist_app
v4  in medassist_app                                 out medassist_app + memory + sysprompt
v5  in medassist_app, messages, SYSTEM_PROMPT        out + web_search
v6  in medassist_app, web_search                     out + file_search
ep  in medassist_app, messages, SYSTEM_PROMPT,       out same, on Bedrock
       call_model, web_search, file_search
```

### 4.2 Columns

| Column | Meaning |
|--------|---------|
| **id** | Module-video shorthand (m1-v1, m1-v2, m1-epilogue) |
| **slug** | URL-safe, human-readable video name (finished-demo, first-call-automation) |
| **research plan** | Path to the per-video plan in `plans/module<N>/video_<K>.md` |
| **research** | [x] = plan written and validated |
| **verified** | [x] = plan matches CLAUDE.md model, continuity chain confirmed |
| **card** | [ ] future: /workflow-plan produces task cards for each video |
| **build** | [ ] future: /workflow-execute or /build-video runs this video |

### 4.3 Continuity Chain

Lists every video's `app_artifact_in` and `app_artifact_out` by exact name. Critical rules:

1. **Every video K's input equals video K-1's output:** `before/app (K) == after/app (K-1)` byte-for-byte
2. **Exception: first app video** (v2 in Module 1): `before/app` is the module baseline (a `.env` with only the API key), not a prior `after/app`
3. **Exception: slides-only videos** (v1): produce no `app_artifact_out` (they only have `before/slides/`)
4. **Epilogue input = last regular video's output:** epilogue's `before/app` == last regular video's `after/app`

---

## PART 5: PER-VIDEO RESEARCH PLAN (Output of Research Phase)

**Source file:** `plans/module<N>/video_<K>.md`

The **research plan is the most detailed artifact**. It is produced by `/run-research-video` and verified before any build work begins. It contains the full cell-by-cell specification for the video's notebook, the app delta, diagrams, slides outline, and a research validation section.

### 5.1 Structure (Top-Level Headers)

```
# Module N Video K: [Human-Facing Title] - Cell-by-Cell Build Plan

slug: video_slug_name
sub_folders: [app, notebooks, slides]   # or subset

## Context

[Narrative: what MedAssist has now, what this video adds, why the change matters,
 key decisions, coordination with prior/next videos, continuity rule, diagram index]

## App Delta

[Detailed spec: what before/app contains (or the module baseline), what after/app adds,
 by exact artifact name and file path]

## Slides Outline

[Before-side HTML deck: per-slide body copy, diagram carries, 6–8 slides typical]

## Deliverables

[List of exact file paths that will exist after this video is built:
 - before/notebooks/slug.ipynb
 - after/notebooks/slug.ipynb
 - before/app/
 - after/app/
 - before/slides/]

## Session Timing (~20–40 min recording)

[Table: Section | Duration | Type
 e.g. "Section 0: Colab Setup (install, imports, client) | 3 min | Code (runnable)"]

# CONCEPT NOTEBOOK - Cell-by-Cell Content

[For every notebook cell, in order:
 - Cell N - Markdown: [title]
   ```markdown
   [exact markdown content the cell will have]
   ```
 - Cell M - Code: [title]
   ```python
   [exact Python code]
   ```
   If the cell is a teaching blank (# None in before), include the AFTER fill:
   "After-notebook fill (the on-camera reference in `after/notebooks/`):"
   ```python
   [the real, runnable implementation the instructor reads while filling live]
   ```
]

## [Concept N] - 4-Beat Arc

Every concept has exactly 4 beats, embedded in the notebook:

1. **Beat 1 - The Problem:** markdown cell naming the gap or pain point
2. **Beat 2 - Diagram:** markdown cell with a <!-- DIAGRAM: description --> comment + optional placeholder link
3. **Beat 3 - Isolated Demo:** a bare `# None` code cell (teaching blank), standalone, does not depend on the app
4. **Beat 4 - App Build:** a bare `# None` code cell that advances MedAssist by exact artifact name

Example from video_2:

```
Cell 5: Concept A, Beat 1 - The problem (markdown)
Cell 6: Concept A, Beat 2 - Diagram round_trip.mmd (markdown + placeholder)
Cell 8: Concept A, Beat 3 - Isolated demo (# None code cell)
Cell 10: Concept A, Beat 4 - App build, the ask function (# None code cell)
```

# VERIFICATION CHECKLIST

[Checklist items the plan author ticks off:
 - [ ] Video title and learning objectives clear
 - [ ] App Delta states before/app and after/app additions
 - [ ] Every concept has all 4 beats
 - [ ] Every teaching code cell is a bare # None
 - [ ] Beat 3 cells are isolated demos
 - [ ] Beat 4 cells advance MedAssist by exact artifact name
 - [ ] app_artifact_in and app_artifact_out explicitly stated
 - [ ] Continuity rule recorded (if applicable)
 - [ ] Slides outline present
 - [ ] Diagrams have placeholder <!-- DIAGRAM: ... --> comments
 - [ ] Recording timing reasonable (~20–40 min per video)
 - [ ] No AI-tells (plain ASCII)
 ... (12–20 items typical)
]

# RESEARCH VALIDATED

[Numbered list of web sources validating key claims:
 1. https://github.com/openai/openai-python - [description of what was confirmed]
 2. https://pypi.org/project/openai/ - [library version, API shape]
 3. [more sources as needed]
 ... (8–12 items typical)
]
```

### 5.2 Key Sections Explained

#### **Context**
Narrative setting: what the learner has when they START, what they GAIN by the end, why it matters. References prior/next videos by exact artifact name. States continuity rule explicitly (e.g., "before/app == video_5 after/app byte-for-byte"). Diagram index.

#### **App Delta**
Two-part spec:
1. **What `before/app/` contains:** the baseline (either the module's initial `.env` only, or a byte-for-byte copy of the prior video's `after/app/`)
2. **What `after/app/` adds:** NEW files, NEW functions, EDITS to existing functions — all by exact name and path

Example from video_2:
```
What before/app already contains (module baseline):
- A .env file with OPENAI_API_KEY only (no Python modules)
- app_artifact_in = []

What after/app must add:
- medassist_script.py (the artifact)
  - imports: os, dotenv, OpenAI
  - load_dotenv() + os.getenv("OPENAI_API_KEY") with guard
  - client = OpenAI()
  - MODEL = "gpt-4o-mini"
  - SYSTEM_PROMPT = "You are MedAssist..."
  - def ask(question: str) -> str: ...
  - if __name__ == "__main__": loop over questions
- .env.example
- .gitignore (ignores .env)
- requirements.txt (openai, python-dotenv)
- README.md
```

#### **Diagram Index**
For every concept:
- **Diagram slug:** the short name (round_trip.mmd, automation_loop.mmd, call_layer_swap.mmd)
- **Diagram path:** `plans/module<N>/video_<K>/diagrams/slug.mmd`
- **Description:** what the diagram shows (Mermaid shape, key nodes, labels, relationships)

The diagram is authored during research as a `.mmd` source file in `plans/module<N>/video_<K>/diagrams/`. At build time, `/build-diagrams` renders it to PNG and the notebook references it.

#### **CONCEPT NOTEBOOK - Cell-by-Cell Content**
The notebook is specified **cell by cell**, in order. For every cell:
- **Type and title:** "Cell 5 - Markdown: Concept A, Beat 1 - The problem"
- **Content in a code fence** (markdown or python, exact as it will appear)
- **If a teaching blank** (`# None` cell in before): the AFTER fill (the on-camera reference the instructor reads while filling live)

Teaching cells are bare `# None` with NO signature stubs, NO "YOUR CODE HERE" comments, NO tiers. The cell **immediately precedes** the placeholder comment for that concept and beat.

#### **Session Timing**
Table: Section | Duration | Type. Example:
```
| Section 0: Colab Setup (install, imports, client, getpass key) | 3 min  | Code (runnable) |
| Section 1: Concept A (problem, diagram, isolated #None, app #None) | 12 min | Problem + Diagram + 2 live-fill |
| Section 2: Concept B (problem, diagram, isolated #None, app #None) | 9 min  | Problem + Diagram + 2 live-fill |
| Section 3: Assemble and run | 3 min | Live app code |
| Total | ~28 min | |
```

#### **VERIFICATION CHECKLIST**
Author ticks off 12–20 items ensuring the plan matches CLAUDE.md model. Examples:
- [ ] Video title and learning objectives clear (Cell 0 has emoji title + objectives)
- [ ] App Delta states before/app and after/app by exact artifact name
- [ ] Every concept has all 4 beats (problem, diagram, isolated # None, app-build # None)
- [ ] Every teaching code cell is a bare # None (Cells X, Y, Z) — no stubs, no comments
- [ ] Slides outline present and diagram-forward
- [ ] Continuity rule recorded (before/app == prior video's after/app)
- [ ] Recording timing reasonable (~20–40 min)
- [ ] AI-tells clean (plain ASCII, no em/en dashes, no bare --- separators)
- [ ] Research validated (web sources confirm every key claim)

#### **RESEARCH VALIDATED**
Numbered list of web sources, 8–12 items typical. Example entries:
```
1. https://github.com/openai/openai-python - The official SDK uses the explicit client 
   pattern client = OpenAI() then client.chat.completions.create(...); reply at 
   response.choices[0].message.content.
2. https://pypi.org/project/openai/ - v2.x in 2026 (v2.43.0, June 17 2026); Chat 
   Completions unchanged from v1. Justifies openai>=1.50 loose floor.
3. https://platform.openai.com/docs/guides/migrate-to-responses - Chat Completions 
   remains supported indefinitely even though Responses API is now recommended.
4. [more sources confirming library versions, API shapes, best practices, design patterns]
```

---

## PART 6: DISK STRUCTURE (Output of Build Phase)

**Pattern:** Full copies (code), shared refs (data).

### 6.1 Module Scaffold: `module_<N>/`

```
module_1/
├── video_1/
│   └── before/
│       └── slides/          ← HTML deck, slides-only video
├── video_2/
│   ├── before/
│   │   ├── app/             ← module baseline: .env only
│   │   ├── notebooks/       ← unsolved notebook
│   │   └── slides/          ← HTML concept deck
│   └── after/
│       ├── app/             ← full copy with medassist_script
│       └── notebooks/       ← solved notebook
├── video_3/
│   ├── before/
│   │   ├── app/             ← == video_2/after/app (byte-for-byte)
│   │   ├── notebooks/
│   │   └── slides/
│   └── after/
│       ├── app/             ← adds medassist_app (Gradio UI)
│       └── notebooks/
├── video_4/
│   ├── before/
│   │   └── app/             ← == video_3/after/app
│   └── after/
│       └── app/             ← adds memory + sysprompt
├── video_5/
│   ├── before/
│   │   ├── app/
│   │   ├── notebooks/
│   │   └── slides/
│   └── after/
│       ├── app/             ← adds web_search function
│       └── notebooks/
├── video_6/
│   ├── before/
│   │   ├── app/
│   │   ├── notebooks/
│   │   └── slides/
│   └── after/
│       ├── app/             ← adds file_search function
│       └── notebooks/
└── epilogue/
    ├── before/
    │   ├── app/             ← == video_6/after/app
    │   ├── notebooks/
    │   └── slides/          ← Bedrock concept deck
    └── after/
        ├── app/             ← call_model + file_search swapped to Bedrock
        └── notebooks/
```

### 6.2 Folder Rules

| Folder | when exists | what it contains |
|--------|-------------|-----------------|
| `before/app/` | always | full, runnable MedAssist copy as the learner STARTS the video |
| `after/app/` | always (except slides-only) | full, runnable MedAssist copy as the learner ENDS the video |
| `before/notebooks/` | if video has teaching cells | Jupyter notebook(s), unsolved: teaching cells are bare `# None` |
| `after/notebooks/` | if video has teaching cells | **same notebook file-for-file**, solved: every `# None` is filled, runnable |
| `before/slides/` | if video has slides | HTML Reveal.js deck, presented (not filled in) |
| `after/slides/` | never | slides are not filled; no after copy exists |

**Diagram files live in the build plan folder,** not in the module structure:
- `plans/module<N>/video_<K>/diagrams/slug.mmd` (Mermaid source)
- (Rendered PNG goes to same folder at build time)

### 6.3 Full-Copy Rule (Code)

Every `before/app` and `after/app` is a **complete, independent, runnable copy** of MedAssist at that point in the story. `before/app (K) == after/app (K-1)` byte-for-byte.

**Why:** a learner can pick any video folder and run the app immediately without hunting for shared files. Modules are self-contained learning units.

### 6.4 Shared-Ref Rule (Data)

The medical corpus is loaded by **reference**, not copied:

```python
# In app code:
from datasets import load_dataset
ds = load_dataset("MedRAG/textbooks", split="train")

# Or for local file search:
import os
corpus_path = "../../assets/medical_textbooks/"  # relative, shared reference
```

**Why:** corpora are large (~125 MB uncompressed); copying into every `after/app/` would bloat the repo and waste disk.

---

## PART 7: EXAMPLE: VIDEO 2 RESEARCH PLAN STRUCTURE

To illustrate concretely, here is how video_2 of Module 1 is specified:

### File: `plans/module1/video_2.md`

**Frontmatter:**
```
slug: first_call_automation
sub_folders: [app, notebooks, slides]
```

**Context:** (paragraph format)
- What MedAssist has: nothing (Video 1 was slides-only, no code)
- What it gains: `medassist_script`, an ask(question) function and a loop over medical questions
- Coordination: next video (v3) wraps this ask() function in Gradio
- Continuity rule: `before/app` is the module baseline (`.env` only, exception for first app video); `after/app` produces medassist_script
- Diagram index: two diagrams (round_trip.mmd, automation_loop.mmd) with paths and descriptions

**App Delta:** (two subsections)
- before/app contains: `.env` file with OPENAI_API_KEY only
- after/app adds: medassist_script.py (with ask() function, SYSTEM_PROMPT, main block), .env.example, .gitignore, requirements.txt, README.md

**Slides Outline:** (7-slide before deck)
- Slide 1 (hook): "MedAssist starts with a single sentence sent to a model."
- Slide 2 (problem): "Typing questions into a chat window does not scale."
- Slide 3 (concept): "An LLM call is a plain request and response."
- Slide 4 (diagram): "One question makes one round trip to the API." → round_trip.mmd
- Slide 5 (roles): "Roles tell the model who is speaking."
- Slide 6 (automation): "One call becomes many with a simple loop." → automation_loop.mmd
- Slide 7 (bridge): "Next we write `medassist_script` and run it."

**Session Timing:**
- Section 0: Colab Setup (3 min, runnable code)
- Section 1, Concept A: Your first call (12 min, problem + diagram + 2 live-fill cells)
- Section 2, Concept B: Automating calls (9 min, problem + diagram + 2 live-fill cells)
- Section 3: Assemble and run (3 min, live app code)
- Total: ~28 min

**CONCEPT NOTEBOOK — Cell-by-Cell Content:**

20 cells total. Two concepts (Concept A, Concept B), each with 4 beats:

```
Cell 0 - Markdown: Title + Learning Objectives
  # 🩺 Video 2: Your First Call to OpenAI, Automated
  By the end of this video you will be able to:
  - Call the OpenAI chat API from Python
  - Explain the message roles (system, user, assistant)
  - Turn a single call into a small automation loop
  - See that every call is independent

Cell 1 - Markdown: Section 0 - Environment Setup
  ## Section 0: Environment setup (Colab) ⚙️
  [setup description]

Cell 2 - Code: Installs (fully runnable, both notebooks)
  !pip install -q openai python-dotenv

Cell 3 - Code: Imports + client + getpass (fully runnable)
  import os
  from getpass import getpass
  from openai import OpenAI
  os.environ["OPENAI_API_KEY"] = getpass("OpenAI API Key: ")
  client = OpenAI()
  MODEL = "gpt-4o-mini"
  print("Client ready. Model:", MODEL)

Cell 4 - Markdown: What are we building today?
  [overview of 4-beat arc]

Cell 5 - Markdown: Concept A, Beat 1 - The problem
  ## 1. Your first call: from a question to an answer, in code 💬
  [problem narrative]

Cell 6 - Markdown: Concept A, Beat 2 - Diagram
  ### One question, one round trip 🔁
  <!-- DIAGRAM: sequenceDiagram of one chat-completion round trip ... -->
  [View diagram: one call round trip](../../../../plans/module1/video_2/diagrams/round_trip.mmd)

Cell 7 - Markdown: Concept A, Beat 3 - Isolated demo lead-in
  ### Isolated demo: one call, then look at what came back 🔬
  [lead-in narrative]

Cell 8 - Code: Concept A, Beat 3 - Isolated demo (# None in before)
  # None
  
  AFTER fill:
  response = client.chat.completions.create(
      model=MODEL,
      messages=[
          {"role": "system", "content": "You are a helpful assistant. Answer briefly."},
          {"role": "user", "content": "What is a common symptom of seasonal allergies?"},
      ],
  )
  print(response.choices[0].message.content)
  print("finish_reason:", response.choices[0].finish_reason)
  print("usage:", response.usage)

Cell 9 - Markdown: Concept A, Beat 4 - App-build lead-in
  ### Now we start MedAssist: an `ask` function 🩺
  [lead-in narrative emphasizing ask() is the seam v3 plugs into]

Cell 10 - Code: Concept A, Beat 4 - App build, the ask function (# None in before)
  # None
  
  AFTER fill:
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

  print(ask("What is a fever?"))

Cell 11 - Markdown: Concept A recap
  [recap: ask() is the heart of MedAssist]

Cell 12 - Markdown: Concept B, Beat 1 - The problem
  ## 2. Automating the calls: one function, many questions ⚡
  [problem narrative about independence and the memory gap]

Cell 13 - Markdown: Concept B, Beat 2 - Diagram
  ### Many questions in, many answers out 📃
  <!-- DIAGRAM: flowchart LR of automation loop ... -->
  [View diagram: automation loop](../../../../plans/module1/video_2/diagrams/automation_loop.mmd)

Cell 14 - Markdown: Concept B, Beat 3 - Isolated demo lead-in
  ### Isolated demo: loop over a small list 🔁
  [lead-in narrative]

Cell 15 - Code: Concept B, Beat 3 - Isolated demo loop (# None in before)
  # None
  
  AFTER fill:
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

Cell 16 - Markdown: Concept B, Beat 4 - App-build lead-in
  ### MedAssist runs a batch of medical questions 🩺
  [lead-in narrative emphasizing reuse of ask()]

Cell 17 - Code: Concept B, Beat 4 - App build, the loop over ask (# None in before)
  # None
  
  AFTER fill:
  questions = [
      "What is a common symptom of seasonal allergies?",
      "What is hypertension?",
      "What does 'BMI' stand for?",
  ]
  answers = []
  for question in questions:
      answer = ask(question)          # each call is independent
      answers.append(answer)
      print("Q:", question)
      print("A:", answer)
      print("-" * 40)
  print(f"Collected {len(answers)} answers.")

Cell 18 - Markdown: Concept B recap
  [recap: every answer is fresh, no memory]

Cell 19 - Markdown: Wrap-up, take-homes, and what comes next
  ## Wrap-up: MedAssist can talk now 🎉
  ### What MedAssist can do now
  - Has an ask(question) function
  - Can run that over a list of questions
  ### Take-homes worth remembering
  - Keep your key secret
  - The API is stateless; resend history for memory
  - Watch tokens and cost
  ### What comes next (Video 3)
  We will wrap this ask function in a Gradio chat window
```

**App build reference (after/app delta):**

```
module_1/video_2/after/app/
  medassist_script.py  (the artifact)
  .env.example
  .gitignore
  requirements.txt
  README.md

medassist_script.py contains:
- imports (os, dotenv, OpenAI)
- load_dotenv() and .getenv guard
- client = OpenAI()
- MODEL = "gpt-4o-mini"
- SYSTEM_PROMPT = "You are MedAssist..."
- def ask(question: str) -> str:
    [send to OpenAI, return reply]
- if __name__ == "__main__":
    [questions list and loop]

requirements.txt:
openai>=1.50
python-dotenv>=1.0

.env.example:
OPENAI_API_KEY=sk-your-key-here

.gitignore:
.env
__pycache__/

README.md: [short, how to set up and run]
```

**VERIFICATION CHECKLIST:** 14 items, all ticked off
- [x] Video title and learning objectives clear (Cell 0)
- [x] App Delta states before/app (module baseline) and after/app (medassist_script)
- [x] Colab setup runnable
- [x] Concept A has all 4 beats (Cells 5, 6, 8, 10)
- [x] Concept B has all 4 beats (Cells 12, 13, 15, 17)
- [x] Every diagram placeholder present (round_trip.mmd, automation_loop.mmd)
- [x] Every teaching cell is bare # None (Cells 8, 10, 15, 17)
- [x] Beat 3 cells isolated (Cells 8, 15)
- [x] Beat 4 cells advance MedAssist (Cell 10 defines ask; Cell 17 loops ask)
- [x] app_artifact_in ([]) and app_artifact_out (medassist_script) stated
- [x] Continuity rule recorded (exception: first app video)
- [x] Slides outline present (7-slide before deck)
- [x] Recording timing reasonable (~28 min)
- [x] AI-tells clean (plain ASCII)

**RESEARCH VALIDATED:** 8 sources
1. OpenAI SDK github: explicit client pattern + Chat Completions shape
2. PyPI openai: version 2.x, Chat Completions unchanged from v1
3. OpenAI docs: Chat Completions remains supported indefinitely
4. OpenAI models: gpt-4o-mini available in 2026
5. OpenAI community: API is stateless, every call independent
6. OpenAI best practices + MarkAICode: .env for keys, python-dotenv loader, getpass in notebook
7. Gradio docs: ChatInterface wraps any Python function (confirms ask() seam)
8. OpenAI docs: completion object exposes choices[0].finish_reason and usage (token fields)

---

## PART 8: CONTINUITY AND EXAMPLES

### 8.1 Module 1 Continuity Chain (From INDEX)

```
v1  in []                                            out []
v2  in []                                            out medassist_script
v3  in medassist_script                              out medassist_app
v4  in medassist_app                                 out medassist_app + memory + sysprompt
v5  in medassist_app, messages, SYSTEM_PROMPT        out + web_search
v6  in medassist_app, web_search                     out + file_search
ep  in medassist_app, messages, SYSTEM_PROMPT,       out same, on Bedrock
       call_model, web_search, file_search
```

### 8.2 Key Observations

1. **Video 1 (slides-only):** produces no app artifact. `module_1/video_1/` has only `before/slides/`.

2. **Video 2 (first app):** `before/app` is **the module baseline** (`.env` only), NOT a copy of video 1's after (which doesn't exist). This is the documented exception to the continuity rule.

3. **Video 3 onward:** strict `before/app (K) == after/app (K-1)` byte-for-byte. `module_1/video_3/before/app/` is an **exact copy** of `module_1/video_2/after/app/`.

4. **Epilogue:** `before/app` == video_6's `after/app`, then the epilogue edits two function bodies (call_model, file_search) to use Bedrock instead of OpenAI.

5. **Shared assets:** every video loads `assets/medical_textbooks/` by reference (HF dataset or local path), never copies it.

---

## PART 9: DIAGRAM NAMING AND STRUCTURE

### 9.1 Diagram Files

```
plans/module<N>/video_<K>/diagrams/
  round_trip.mmd           (Mermaid source: sequenceDiagram)
  automation_loop.mmd      (Mermaid source: flowchart LR)
  call_layer_swap.mmd      (Mermaid source: composition diagram)
  bedrock_kb_rag_flow.mmd  (Mermaid source: 2-lane flowchart)
  ... (more as needed)
```

### 9.2 Diagram Placeholders in Notebooks

In the notebook markdown, a placeholder comment is inserted:

```markdown
### One question, one round trip 🔁

<!-- DIAGRAM: sequenceDiagram of one chat-completion round trip. 
Lifelines: Script, OpenAI API, Model. Script ->> OpenAI API: messages [system, user]. 
OpenAI API ->> Model: run the prompt. Model -->> OpenAI API: completion. 
OpenAI API -->> Script: choices[0].message.content. Happy path only, no error arrows. -->

[View diagram: one call round trip](../../../../plans/module1/video_2/diagrams/round_trip.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.
```

At build time, `/build-diagrams` reads the description, creates the `.mmd` file, and optionally renders it to PNG. The notebook link becomes live.

---

## PART 10: SUMMARY TABLE

| Artifact | Source | Purpose | Produced By | Consumed By |
|----------|--------|---------|------------|------------|
| CORE_TECHNOLOGIES_AND_DECISIONS.md | `/init-course` | Course manifest, stack, teaching philosophy | Axel or `/init-course` | every research/build command |
| MedAssist_Module_N.md | Axel (course design) | upstream learning objectives, before/after state | Axel | research phase (informs the detailed plan) |
| assets/medical_textbooks/ | HF mirror MedRAG/textbooks | shared medical corpus, gitignored raw files | external (HF) or MedQA release | all videos that use RAG/file search |
| plans/module<N>/INDEX.md | `/run-research-module` | per-module research status, continuity chain | research phase | `/workflow-plan`, `/build-module` |
| plans/module<N>/video_<K>.md | `/run-research-video` | detailed per-video spec: notebook cells, app delta, diagrams, slides | research phase | verify-research, /build-video |
| plans/module<N>/video_<K>/diagrams/*.mmd | research phase (manual author) | Mermaid diagram sources | research phase | /build-diagrams (renders to PNG) |
| module_<N>/video_<K>/before/ | /build-video (or manual) | learner's starting state: app, notebook (unsolved), slides | build phase | the recorded video (instructor reference) |
| module_<N>/video_<K>/after/ | /build-video (or manual) | learner's ending state: app, notebook (solved) | build phase | module_<N>/video_<K+1>/before/ (copy for continuity) |

---

## PART 11: WORKFLOW (from Research through Build)

```
1. Upstream: Axel writes MedAssist_Module_N.md (goal + before/after state)
   ↓
2. Research phase: /run-research-video
   ├─ researches the upstream spec
   ├─ validates via web searches (8–12 sources)
   ├─ produces plans/module<N>/video_<K>.md (cell-by-cell detail)
   ├─ produces plans/module<N>/video_<K>/diagrams/*.mmd (Mermaid sources)
   ├─ tick off VERIFICATION CHECKLIST
   └─ record RESEARCH VALIDATED section
   ↓
3. Verify: /verify-research
   └─ confirm plan matches CLAUDE.md model, continuity is correct
   ↓
4. Gate: Human approval of research plan
   ↓
5. Card production: /workflow-plan
   ├─ converts per-video plans into task cards + transition prompts
   └─ stores in plans/module<N>/
   ↓
6. Build phase (per video): /build-video or /workflow-execute
   ├─ reads the research plan
   ├─ authors module_<N>/video_<K>/before/ (app, notebooks, slides)
   ├─ authors module_<N>/video_<K>/after/ (app, notebooks)
   ├─ renders diagrams to PNG
   ├─ validates notebooks (before = unsolved, after = solved)
   ├─ validates before/app == prior after/app (continuity)
   └─ runs both notebooks to confirm they execute
   ↓
7. Module complete: all videos built, diagrams rendered, notebooks verified
```

---

## PART 12: AUTHORING GUIDELINES FOR RESEARCH PLANS

When writing a research plan (`plans/module<N>/video_<K>.md`):

1. **Read CLAUDE.md first:** understand the teaching philosophy, 4-beat arc, notebook rules
2. **Read the module design (upstream):** what are the learning objectives and before/after state?
3. **Read the prior video's research plan:** understand continuity and artifact names
4. **Run web searches** (4–5 per concept) to validate library versions, API shapes, design patterns
5. **Specify EVERY cell by cell:** don't summarize; write the exact markdown and Python
6. **Use the 4-beat arc for every concept:** problem (markdown) → diagram (markdown + placeholder) → isolated demo (# None) → app build (# None)
7. **Reference artifacts by exact name:** if the prior video produced `medassist_script`, reference it by that name in Beat 4
8. **State the continuity rule explicitly:** "before/app == video_N after/app byte-for-byte" or "exception: module baseline"
9. **Diagram placeholders:** use the exact format `<!-- DIAGRAM: description -->` + link
10. **Tick the VERIFICATION CHECKLIST:** do not mark a plan complete until every item is ticked
11. **Record RESEARCH VALIDATED:** every major claim (library version, API shape, best practice) must cite a web source
12. **No AI-tells:** plain ASCII everywhere (no em/en dashes, no Unicode multiplication, no bare --- separators)

---

## CONCLUSION

This document specifies:
- **INPUT:** course manifest, module design, shared assets
- **OUTPUT OF RESEARCH:** per-video research plan (cell-by-cell, diagrams, slides, app delta)
- **OUTPUT OF BUILD:** module folder structure (before/after, app/notebooks/slides, continuity)
- **THE FLOW:** upstream design → research (detailed spec) → verify → approve → card → build → completed video

The research plan is the **most detailed artifact** and the **hard precondition** for build work. It encodes every decision, every cell, every diagram, and the validation that the approach is sound.
