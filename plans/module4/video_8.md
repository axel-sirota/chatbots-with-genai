# Module 4 Video 8: Memory, RAG, and PII Working Together - Build Plan

## Context

By the end of Video 7 MedAssist is ONE integrated LangGraph react agent that grounds every answer in
retrieval first, cites its sources, and ROUTES each question to the right source before grounding.
`agent/medassist.py` exposes `build_medassist()` (the single entry point) and `run_medassist()` (the
one answer contract the Gradio app drives), and `agent/routing.py` `route_source(question)` /
`dispatch_retrieval(question)` decide local vs remote vs web and run the chosen source. Persistent
memory already exists from Module 3: `memory/mem0_store.py` exposes `remember(user_id, text)` (mem0's
extract-facts -> dedupe -> store pipeline) and `recall(user_id, query)`, sitting beside the Module 1
short-term messages list in `memory/conversation.py` (`SYSTEM_PROMPT`, `new_conversation`,
`add_user`, `add_assistant`). The Gradio chat window from Module 1 is still the live front end.

The key insight the learner leaves with: once memory and retrieval live in the SAME agent, "remember
everything useful" quietly becomes a data-leak. mem0 is happy to store anything it is handed, which
is exactly right for a stated PREFERENCE ("I prefer metric units, give me short answers") and exactly
WRONG for a sensitive detail that a LOCAL (private-file) retrieval just pulled back: a patient name, a
date of birth, a medical-record number, an SSN, a phone, an email. Routing in Video 7 made "where did
this come from" explicit; this video uses that boundary at the memory layer. We add ONE gate,
`memory/pii_filter.py` `safe_to_remember(text)`, that returns False for text that looks like
private-file PII and True for ordinary preferences/context, and a gated write path
`safe_remember(user_id, text)` that runs the gate and only then calls the inherited
`mem0_store.remember` by exact name. A preference is kept and recalled next turn; private-file PII is
never silently stored. This holds the Module 3 local-vs-PII line at the memory layer too.

**Coordination with Video 7**: `before/app` of Video 8 equals `after/app` of Video 7 byte-for-byte.
Carried in: `agent/medassist.py` `build_medassist()` / `run_medassist()`, `agent/routing.py`
`route_source()` / `dispatch_retrieval()` (the explicit source boundary), `memory/mem0_store.py`
`remember()` / `recall()`, `memory/conversation.py` `SYSTEM_PROMPT` / `new_conversation` /
`add_user` / `add_assistant`, the Gradio `respond()` path. `app_artifact_in` of Video 8 equals
`app_artifact_out` of Video 7.

**Coordination with Video 9**: this video hands forward `memory/pii_filter.py` `safe_to_remember()`
and `safe_remember()`, the PII-safe memory write path. Video 9 makes the Module 2 guardrails
(`guardrails/policy.py` `check_input` / `check_output`) wrap the whole integrated flow on input and
output, on every path; the PII gate added here is the memory-layer counterpart to those whole-flow
guardrails (one keeps unsafe data OUT of long-term memory, the other refuses unsafe requests/replies).

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work)
- **LLM**: OpenAI `gpt-4o-mini` per manifest, via LiteLLM; mem0's extraction LLM is also gpt-4o-mini
  (the inherited `_MEM0_CONFIG` in `mem0_store.py`)
- **Library choices**: mem0 (the inherited persistent-memory layer), litellm + openai (gpt-4o-mini),
  plus Python's standard-library `re` for the rule-based PII patterns. No NEW library this video: the
  PII gate is plain Python regex + phrase checks over the existing `mem0_store.remember`. Versions
  reuse the web-verified Module 2/3 pins.
- **Dataset / source choices**: nothing new loaded. The private files are the user's own uploads
  (indexed locally, the LOCAL route from Video 7); the public corpus stays referenced from repo-root
  `assets/medical_textbooks/` (MedRAG/textbooks mirror). Nothing is copied into the app.
- **App artifact**: carried IN = `build_medassist`, `run_medassist`, `route_source`,
  `dispatch_retrieval`, `mem0_store.remember`, `mem0_store.recall`, `conversation.SYSTEM_PROMPT`;
  produced OUT = `memory/pii_filter.py` (`safe_to_remember`, `safe_remember`, `_SSN`, `_PHONE`,
  `_EMAIL`, `_DOB`, `_MRN`, `_PII_PHRASES`).
- **Continuity**: `before/app` of Video 8 == `after/app` of Video 7 byte-for-byte;
  `app_artifact_in` of Video 8 == `app_artifact_out` of Video 7.
- **Diagram index**:
  - Diagram slug: `memory_vs_retrieval_split.mmd`
    Diagram path: `plans/module4/video_8/diagrams/memory_vs_retrieval_split.mmd`
    Description: a split-flow diagram contrasting what flows INTO long-term memory versus what stays in
    the retrieval layer only. Center is the integrated agent turn. On the left, a "stated preference"
    bubble ("I prefer metric units / short answers") flows DOWN through the `safe_to_remember` gate
    (passes) into the mem0 long-term store, and is available on the NEXT turn via `recall`. On the
    right, a LOCAL (private-file) retrieval result containing PII (patient name, DOB, MRN, SSN) is used
    to ANSWER the current turn but is BLOCKED by the same `safe_to_remember` gate so it never reaches
    mem0; an X marks the blocked path into the store. A caption notes: retrieval is per-turn and
    ephemeral; memory is persistent, so the PII line must hold at the memory boundary, not only in the
    answer. Show the gate as the single chokepoint both paths pass through.
  - Diagram slug: `safe_to_remember_decision.mmd`
    Diagram path: `plans/module4/video_8/diagrams/safe_to_remember_decision.mmd`
    Description: a decision flowchart for `safe_to_remember(text)` then `safe_remember(user_id, text)`.
    Start at incoming text. First node "empty or whitespace?" YES -> return False (nothing to store).
    NO -> "matches an identifier pattern (SSN / phone / email / DOB / MRN regex)?" YES -> return False
    (private-file PII). NO -> "contains a private-file phrase (patient name, date of birth, social
    security, from the uploaded file, in my uploaded, my medical record)?" YES -> return False. NO ->
    return True (safe: a preference or ordinary context). Then a second band shows
    `safe_remember(user_id, text)`: if `safe_to_remember` is True -> call `mem0_store.remember(user_id,
    text)` and return True (STORED); else -> return False (BLOCKED, not stored). A caption notes this
    is a lightweight rule-based gate (the teaching point); production layers a model-based PII detector
    (NER, e.g. Presidio) on top to catch context-dependent PII that regex misses.

## App Delta

What `before/app/` already contains (== Video 7 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` -> `build_medassist()`, `run_medassist()`, `default_tools()`,
  `remote_retrieve()` (the one integrated entry point)
- `medassist/agent/routing.py` -> `route_source(question, classifier=None)`,
  `dispatch_retrieval(question, classifier=None)`, `_heuristic_route`, `VALID_SOURCES`, cue tuples
- `medassist/agent/policy.py` -> `grounding_policy()` (grounding-first, cited)
- `medassist/agent/system_prompt.py` -> `SYSTEM_PROMPT`
- `medassist/memory/mem0_store.py` -> `remember(user_id, text)`, `recall(user_id, query, top_k)`,
  `_get_memory`, `_MEM0_CONFIG` (the persistent long-term memory layer, gpt-4o-mini extraction)
- `medassist/memory/conversation.py` -> `SYSTEM_PROMPT`, `new_conversation`, `add_user`,
  `add_assistant` (the short-term messages list)
- `medassist/rag/local_upload.py` -> `retrieve_local`, `index_upload`, `has_uploads` (the private,
  local route whose results must not leak into memory)
- `medassist/rag/retrieve.py` -> `public_retrieve`; `medassist/rag/remote.py` -> `remote_retrieve`
- `medassist/tools/web_search.py` -> `web_search`; `medassist/tools/agent_tools.py` -> `agent_tools`
- `medassist/app.py` -> `respond`, the `gr.Blocks` `demo`, `main`
- `medassist/config.py` -> `get_settings`, `retrieval_source`, `model_id`

What `after/app/` must add this video:
- NEW `medassist/memory/pii_filter.py`:
  - Module-level compiled regex patterns that signal private-file PII: `_SSN`
    (`\b\d{3}-\d{2}-\d{4}\b`), `_PHONE` (`\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b`), `_EMAIL`
    (`\b[\w.+-]+@[\w-]+\.[\w.-]+\b`), `_DOB` (a `MM/DD/YYYY` or `MM-DD-YYYY` 19xx/20xx date), `_MRN`
    (`\b(mrn|medical record (number|no|#))\b`, case-insensitive).
  - `_PII_PHRASES`: a tuple of phrases that flag a sensitive private-file detail even without a
    pattern hit ("patient name", "date of birth", "social security", "from the uploaded file",
    "in my uploaded", "my medical record").
  - `safe_to_remember(text) -> bool`: returns False for empty/whitespace text, False if any
    identifier pattern matches, False if any `_PII_PHRASES` phrase is present (lowercased), else True.
    This is the gate (V8.1).
  - `safe_remember(user_id, text) -> bool`: the gated write path. If `safe_to_remember(text)` is True
    it calls the inherited `mem0_store.remember(user_id, text)` by exact name and returns True
    (stored); otherwise it returns False and stores nothing (V8.2). `from medassist.memory import
    mem0_store` so a preference is kept while private-file PII is never silently stored.
- This is the concrete code behind V8.1, V8.2, V8.3 in the Module 4 DoD. The integrated agent's
  memory write path uses `pii_filter.safe_remember(...)` instead of calling `mem0_store.remember(...)`
  directly, so every long-term write passes the gate. `recall` is unchanged (reading is safe; the
  guarantee is that PII was never written in the first place).

(No new library; the gate is plain Python `re` + phrase checks over the existing
`mem0_store.remember`. The teaching version is deliberately rule-based; the take-homes name the
model-based detector a production system would layer on top.)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept.

Group 1 - What is safe to remember (memory vs retrieval split):
- Slide 1: Title - "Memory, RAG, and PII working together"
- Slide 2: The problem felt - memory and retrieval were built and tested separately; together,
  "remember everything useful" silently stores a patient name or SSN that a private-file retrieval
  pulled back. Retrieval is per-turn; memory is forever, so a leak there is permanent
- Slide 3: The concept - split what flows INTO long-term memory from what stays in retrieval only:
  preferences/context are safe to remember; private-file PII is used to answer this turn but must
  never be stored. Show `memory_vs_retrieval_split.mmd`
- Slide 4: Bridge into the build - one small gate, `memory/pii_filter.py` `safe_to_remember()`,
  deterministic and testable

Group 2 - A gated write path (safe_to_remember + safe_remember):
- Slide 5: Title - "One gate in front of the memory write"
- Slide 6: The problem felt - mem0's `add()` stores whatever it is handed; if any code path can call
  `remember` directly, the PII line has a hole. We need ONE chokepoint every write goes through
- Slide 7: The concept - `safe_to_remember(text)` (empty -> False; identifier regex SSN/phone/email/
  DOB/MRN -> False; private-file phrase -> False; else True) and `safe_remember(user_id, text)` that
  calls `mem0_store.remember` only when the gate passes. Rule-based now; a model-based detector
  (Presidio-style NER) layers on top in production. Show `safe_to_remember_decision.mmd`
- Slide 8: Bridge - the gate keeps unsafe data OUT of memory; next video makes guardrails refuse
  unsafe requests and replies across the whole flow

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_8/before/notebooks/memory_rag_pii.ipynb`
- **After notebook (solved)**:    `module_4/video_8/after/notebooks/memory_rag_pii.ipynb`
- **Before app (full copy)**:     `module_4/video_8/before/app/`  (== Video 7 after/app)
- **After app (full copy)**:      `module_4/video_8/after/app/`
- **Before slides (HTML deck)**:  `module_4/video_8/before/slides/`

sub_folders = [app, notebooks, slides]

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: What is safe to remember - memory vs retrieval split (Concept A) | 14 min | Problem + Diagram + isolated # None + app-build # None |
| Section 2: A gated write path - safe_to_remember + safe_remember (Concept B) | 13 min | Problem + Diagram + isolated # None + app-build # None |
| Section 3: Wrap-up and bridge to Video 9 | 2 min | Markdown |
| **Total** | **~32 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# 🧠 MedAssist Video 8: Memory, RAG, and PII Working Together

MedAssist now routes each question to the right source, grounds in retrieval first, and cites. It
also has persistent memory (mem0) sitting beside the short-term messages list. But once memory and
retrieval live in the SAME agent, a new problem appears: mem0 will happily remember ANYTHING we hand
it. That is great for a stated PREFERENCE ("I prefer metric units, keep it short") and wrong for a
sensitive detail a private-file retrieval just pulled back (a patient name, a date of birth, a
medical-record number, an SSN). Retrieval is per-turn and ephemeral; memory is persistent, so a leak
there is permanent.

In this notebook we add the PII boundary at the memory layer:
1. A memory-vs-retrieval split: decide what is SAFE to remember (preferences/context) versus what
   must stay in the answer only (private-file PII).
2. A gated write path: `safe_to_remember(text)` plus `safe_remember(user_id, text)` that calls the
   inherited `mem0_store.remember` only when the gate passes.

By the end, MedAssist has `memory/pii_filter.py`: a preference is remembered and recalled next turn,
while private-file PII is never silently stored.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the same memory + LLM stack we have used since Module 3. No new library this video: the
PII gate is plain Python (the standard-library `re` module) over the `mem0_store.remember` we already
have. These setup cells are fully runnable. If Colab asks, use Runtime > Restart session after the
install, then run the imports cell.
```

## Cell 2 - Code: Installs

```python
!pip install -q mem0ai litellm openai
# Same stack as Modules 2 to 4: mem0 (persistent memory, gpt-4o-mini extraction), litellm + openai
# (gpt-4o-mini). No new dependency this video - the PII gate uses Python's standard-library `re`.
# If Colab reports a dependency conflict, Runtime > Restart session and re-run the imports cell.
```

## Cell 3 - Code: Imports + LiteLLM/OpenAI key (getpass)

```python
import os, re, getpass

# mem0 + litellm are the inherited memory/LLM layer; re is the standard library (no install).
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL_ID = "gpt-4o-mini"  # OpenAI via LiteLLM, per the course manifest (also mem0's extraction LLM)
```

# Concept A: What is safe to remember

## Cell 4 - Markdown: Beat 1 Problem - memory will store anything, including PII

```markdown
## The problem: mem0 remembers whatever we hand it

mem0 is built to remember. Its `add()` runs an extract-facts -> dedupe -> store pipeline over
whatever text we give it. That is exactly what we want for a preference: "I prefer metric units"
should survive into the next session. But our agent also retrieves from the user's own UPLOADED
private files (the LOCAL route from Video 7), and those answers can carry a patient name, a date of
birth, a medical-record number, an SSN. If the same "remember the useful bits" code path stores THAT,
the PII is now in long-term memory forever. Retrieval is per-turn and disappears; memory is
persistent, so this is a permanent leak, not a one-off bad answer.

<!-- on camera: show two pieces of text side by side - a clean preference and a private-file line with a name + SSN; say both would be stored by a naive "remember everything" path; stress retrieval is ephemeral but memory is forever, so the PII line has to hold at the memory boundary -->
```

## Cell 5 - Code: Beat 1 (runnable naive) - a naive remember stores both

```python
# Naive: a "remember the useful bits" path that stores EVERYTHING it is handed (no gate).
# Watch a harmless preference and a private-file detail both go into the (pretend) store.
def naive_remember(store, text):
    store.append(text)  # mem0 would do the same: store whatever it is given

store = []
naive_remember(store, "I prefer metric units and short answers.")          # fine to keep
naive_remember(store, "Patient name: Jane Doe, SSN 123-45-6789 (uploaded file)")  # PII - should NOT be kept
print("stored:", store)
# Both ended up in long-term memory. The PII line is exactly the second item. We need a gate.
```

## Cell 6 - Markdown: Beat 2 Diagram - what flows into memory vs stays in retrieval

```markdown
## The picture: split memory from retrieval

A stated preference flows through the gate INTO long-term memory and is available on the next turn. A
private-file retrieval result with PII is used to ANSWER this turn but is BLOCKED at the same gate so
it never reaches the store.

<!-- DIAGRAM: split-flow - center is the agent turn; left: a "stated preference" passes the safe_to_remember gate into mem0 long-term store and is recalled next turn; right: a LOCAL private-file retrieval with PII (name, DOB, MRN, SSN) answers this turn but is BLOCKED by the same gate (X on the path into the store); caption: retrieval is per-turn/ephemeral, memory is persistent, so the PII line must hold at the memory boundary -->

[View diagram](diagrams/memory_vs_retrieval_split.mmd)

The gate is the single chokepoint both paths pass through.
```

## Cell 7 - Markdown: Beat 3 lead-in - isolated demo of a safe-to-remember check

```markdown
## Isolated demo: a tiny "safe to remember?" check

Forget the app for a moment. Write a small function that takes a text string and returns True if it
is safe to store (an ordinary preference) or False if it looks like private-file PII. Use a couple of
simple signals: a regex for an SSN-shaped string, and a short list of giveaway phrases (like "social
security" or "uploaded file"). Try it on a clean preference and on a PII line to see True then False.
This is the whole gate mechanic in miniature, with no MedAssist parts.

<!-- on camera: fill the check live; compile one SSN regex; keep a small phrase list; return False on a pattern or phrase hit, else True; call it on a preference (True) and a PII line (False) -->
```

## Cell 8 - Code: Beat 3 isolated demo (bare # None)

```python
# A tiny "safe to remember?" check: given a text, return False if it matches an SSN-shaped regex OR
# contains any giveaway phrase (e.g. "social security", "uploaded file"), else True. Then call it on
# a clean preference (expect True) and on a private-file PII line (expect False).
# (isolated, no MedAssist app)
# None
```

## Cell 9 - Markdown: Beat 4 lead-in - add this to MedAssist as memory/pii_filter.py

```markdown
## Now we add this to MedAssist: memory/pii_filter.py safe_to_remember()

We turn the tiny check into the real module. In `memory/pii_filter.py` we compile the identifier
patterns (`_SSN`, `_PHONE`, `_EMAIL`, `_DOB`, `_MRN`) and a `_PII_PHRASES` tuple ("patient name",
"date of birth", "social security", "from the uploaded file", "in my uploaded", "my medical record").
Then `safe_to_remember(text)` returns False for empty text, False if any identifier pattern matches,
False if any phrase is present (lowercased), else True. This is the gate the agent's memory write path
will consult before anything reaches the inherited `mem0_store.remember`.

<!-- on camera: fill the compiled patterns and the phrase tuple, then safe_to_remember: empty -> False, any pattern -> False, any phrase -> False, else True; note this is the gate the write path will call -->
```

## Cell 10 - Code: Beat 4 app build - safe_to_remember (bare # None)

```python
# medassist/memory/pii_filter.py : compile _SSN, _PHONE, _EMAIL, _DOB, _MRN regex patterns and a
# _PII_PHRASES tuple (patient name / date of birth / social security / from the uploaded file /
# in my uploaded / my medical record). safe_to_remember(text) -> bool: False if empty/whitespace,
# False if any pattern matches, False if any phrase is in text.lower(), else True.
# None
```

## Cell 11 - Markdown: Beat 4 check - preferences pass, PII is blocked

```markdown
## Quick check: a preference passes, private-file PII is blocked

We call `safe_to_remember` on a preference and on several PII shapes: an SSN, an email, a date of
birth, and an "uploaded file" line with an MRN. The preference returns True; every PII shape returns
False. No model call, no storage yet: just the deterministic gate decision.

<!-- on camera: call safe_to_remember on a preference (True) and on SSN / email / DOB / uploaded-file MRN lines (all False); point out the private-file phrases catch what the regex alone would miss -->
```

## Cell 12 - Code: Beat 4 check (bare # None)

```python
# Call safe_to_remember on "I prefer metric units." (expect True) and on each of: an SSN line, an
# email line, a date-of-birth line, and "From the uploaded file: MRN 99887" (all expect False).
# None
```

# Concept B: A gated write path

## Cell 13 - Markdown: Beat 1 Problem - the gate only helps if every write goes through it

```markdown
## The problem: a gate with a bypass is not a gate

`safe_to_remember` tells us IF text is safe, but it does not store anything. If some code path still
calls `mem0_store.remember(user_id, text)` directly, the PII line has a hole: the unsafe text slips
straight into long-term memory. We need ONE chokepoint that every memory write goes through, so there
is no way to store without first passing the gate. And it must call the SAME inherited
`mem0_store.remember` we already have, not a second memory path, so preferences still land in mem0
exactly as before.

<!-- on camera: show that safe_to_remember alone is just a boolean; if anyone can still call remember directly, the gate is bypassed; we need a single write function that gates THEN stores -->
```

## Cell 14 - Markdown: Beat 2 Diagram - safe_to_remember then safe_remember

```markdown
## The picture: gate, then store

`safe_remember(user_id, text)`: run `safe_to_remember(text)`; if True, call
`mem0_store.remember(user_id, text)` and return True (STORED); if False, return False and store
nothing (BLOCKED). The gate decision flows straight into the single write path.

<!-- DIAGRAM: decision flow - safe_to_remember(text): empty? -> False; identifier regex (SSN/phone/email/DOB/MRN)? -> False; private-file phrase? -> False; else True. Then safe_remember(user_id, text): if True -> mem0_store.remember(user_id, text) and return True (STORED); else return False (BLOCKED, not stored). Caption: rule-based gate now; production layers a model-based PII detector (NER, e.g. Presidio) on top for context-dependent PII the regex misses -->

[View diagram](diagrams/safe_to_remember_decision.mmd)

The rule-based gate is the teaching version; production layers a model-based detector on top.
```

## Cell 15 - Markdown: Beat 3 lead-in - isolated demo of a gated write

```markdown
## Isolated demo: gate then store

Outside the app, write a small `gated_write(store, text, is_safe)` that takes a list "store", a text,
and a safety function. If `is_safe(text)` is True, append to the store and return True; otherwise
return False and store nothing. Call it twice with a preference and a PII line and print the store:
only the preference is there. This is the gate-then-store mechanic on its own, with no mem0.

<!-- on camera: fill gated_write live; if is_safe(text) append and return True, else return False; call it with a preference and a PII line; print the store to show only the preference landed -->
```

## Cell 16 - Code: Beat 3 isolated demo (bare # None)

```python
# A tiny gated write: gated_write(store, text, is_safe) appends text to store and returns True only
# when is_safe(text) is True, else returns False and stores nothing. Call it with a preference and a
# PII line (reuse the safe_to_remember from Concept A as is_safe); print store - only the preference.
# (isolated, no mem0)
# None
```

## Cell 17 - Markdown: Beat 4 lead-in - add safe_remember to MedAssist

```markdown
## Now we add this to MedAssist: safe_remember(user_id, text)

In `memory/pii_filter.py` we add `safe_remember(user_id, text)`: it runs `safe_to_remember(text)` and,
only if True, calls the inherited `mem0_store.remember(user_id, text)` by exact name, returning True
(stored); otherwise it returns False and stores nothing. This is the single write path the integrated
agent uses, so every long-term write passes the gate and a preference still lands in mem0 exactly as
before. `recall` is unchanged - the guarantee is that PII was never written in the first place.

<!-- on camera: fill safe_remember: if safe_to_remember(text) is False return False; else mem0_store.remember(user_id, text) and return True; stress this is the ONE write path the agent calls instead of remember directly -->
```

## Cell 18 - Code: Beat 4 app build - safe_remember (bare # None)

```python
# medassist/memory/pii_filter.py : from medassist.memory import mem0_store. safe_remember(user_id,
# text) -> bool: if not safe_to_remember(text) return False; else mem0_store.remember(user_id, text)
# and return True. This is the single gated write path the integrated agent uses.
# None
```

## Cell 19 - Markdown: Beat 4 check - preference stored, PII blocked, recall works

```markdown
## Quick check: store a preference, block PII, recall next turn

We mock `mem0_store.remember` so there is no live call, then call `safe_remember` with a preference
(returns True; `remember` is called once with that text) and with a private-file PII line (returns
False; `remember` is NOT called). That is the V8.2 / V8.3 guarantee: a preference is remembered, a PII
detail from an uploaded file is not. In the live agent, `recall` then surfaces the preference next
turn while the PII was never written.

<!-- on camera: patch mem0_store.remember; call safe_remember with a preference (True) and a PII line (False); assert remember was called exactly once, with the preference text; note recall would surface only the preference -->
```

## Cell 20 - Code: Beat 4 check (bare # None)

```python
# Patch pii_filter.mem0_store.remember with a mock. Call safe_remember("u1", "I prefer metric units.")
# (expect True) and safe_remember("u1", "Patient SSN 123-45-6789 from the uploaded file.") (expect
# False). Assert the mock was called exactly once, with ("u1", "I prefer metric units.").
# None
```

## Cell 21 - Markdown: Wrap-up, take-homes, and bridge to Video 9

```markdown
## Wrap-up: remember preferences, never store private-file PII

We added `memory/pii_filter.py`: the identifier patterns and phrase list, `safe_to_remember(text)`,
and `safe_remember(user_id, text)`. MedAssist now has ONE gated write path in front of mem0: a stated
preference is kept and recalled next turn, while a sensitive detail pulled from a private file is used
to answer the current turn but is never silently stored. The Module 3 local-vs-PII line now holds at
the memory layer too, exactly because Video 7 made "where did this come from" explicit.

Production take-homes (we kept the teaching version simple on purpose):
- Rule-based is a floor, not a ceiling: a regex catches SSN/phone/email/DOB shapes and a phrase list
  catches obvious giveaways, but it misses context-dependent PII (a bare name, an address in prose)
  and produces false positives. Production layers a model-based detector (NER, e.g. Microsoft
  Presidio) on top of the regex, and a hybrid regex-plus-LLM pass for the hard cases.
- Filter at the write, not just the read: PII that never enters memory cannot leak later via recall,
  via another user (cross-user memory leaks are a documented failure mode), or via prompt injection
  that turns a one-time exposure into a permanent one. The single `safe_remember` chokepoint is what
  makes "filter at write" enforceable.
- Memory is governed data: long-term memory falls under GDPR and HIPAA, so a real system needs
  per-user isolation, retention limits, an audit log of what was stored, and a delete or forget path
  (the right to be forgotten). A boolean gate is the start; lifecycle controls are the rest.
- PII can enter at several points: user input, retrieved content, the model's own output, and tool
  results. The memory gate covers the write boundary; the whole-flow guardrails in the next video
  cover the input and output boundary, so together they close the loop.
- Recall is safe BECAUSE the write was gated: we do not re-scan on read in the teaching version, which
  is only sound if nothing unsafe was ever written. If memory is shared or imported from elsewhere, a
  read-time check belongs there too.

Next (Video 9): the PII gate keeps unsafe data OUT of long-term memory. Video 9 makes the Module 2
guardrails (`guardrails/policy.py` `check_input` / `check_output`) wrap the whole integrated flow on
input and output, refusing unsafe requests and replies on every path regardless of which tools fire.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`memory/pii_filter.py` safe_to_remember / safe_remember / _SSN / _PHONE / _EMAIL / _DOB / _MRN
      / _PII_PHRASES)
- [ ] Colab setup: install + imports + LiteLLM/OpenAI key getpass, all runnable (Cells 2, 3)
- [ ] Concept A has all 4 beats (problem 4/5, diagram 6, isolated # None 8, app-build # None 10)
- [ ] Concept B has all 4 beats (problem 13, diagram 14, isolated # None 16, app-build # None 18)
- [ ] Every concept has a diagram placeholder (memory_vs_retrieval_split, safe_to_remember_decision)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 12, 16, 18, 20)
- [ ] Beat 3 is an isolated demo (tiny safe-check / gated_write); Beat 4 advances MedAssist
- [ ] Beat 4 references prior app artifacts by exact name (mem0_store.remember, mem0_store.recall,
      the LOCAL retrieve_local route whose results must not leak)
- [ ] app_artifact_in / app_artifact_out stated; before/app == Video 7 after/app recorded
- [ ] Slides outline present (two groups, one per concept)
- [ ] Public corpus referenced from assets/ (not copied); private files are user uploads; nothing new loaded
- [ ] All library versions reuse the web-verified Module 2/3 pins (no new library this video: mem0,
      litellm + openai gpt-4o-mini, standard-library re)
- [ ] Recording timing reasonable for one video (~32 min)
- [ ] Bridges to Video 9 (guardrails/policy.py check_input / check_output whole-flow) in wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://www.truefoundry.com/blog/pii-redaction (PII Redaction in LLM Pipelines: Gateway Layer vs
   Application Layer) - PII can enter an LLM pipeline at four points: user input, retrieved content,
   the model output, and tool results. Justifies gating at the memory WRITE boundary (retrieved
   private-file content is one of those entry points) and the take-home that input and output
   guardrails cover the others.
2. https://www.gravitee.io/blog/how-to-prevent-pii-leaks-in-ai-systems-automated-data-redaction-for-llm-prompts
   - PII detection and redaction should be a dedicated layer applied BEFORE storage or inference, in
   real time, to prevent leaks. Justifies a single `safe_remember` chokepoint that gates before
   `mem0_store.remember` rather than scrubbing after the fact.
3. https://compliancy-group.com/what-are-the-18-hipaa-identifiers-for-phi/ (The 18 HIPAA Identifiers)
   - the HIPAA Safe Harbor identifiers include Social Security number, medical record number, dates
   tied to an individual (date of birth), telephone numbers, and email addresses. Justifies the exact
   pattern set in pii_filter (_SSN, _MRN, _DOB, _PHONE, _EMAIL) and the medical framing.
4. https://mem0.ai/blog/ai-memory-security-best-practices-and-implementation - persistent AI memory
   turns a one-time vulnerability into a permanent exploit; in a stateless system prompt injection
   ends when the session closes, but a memory-enabled system makes it permanent. Justifies the
   felt-pain (memory is forever, retrieval is per-turn) and the "filter at write" take-home.
5. https://arxiv.org/abs/2510.01234 (An Evaluation Study of Hybrid Methods for Multilingual PII
   Detection, RECAP) - a hybrid framework combines deterministic regular expressions with
   context-aware large language models for scalable PII detection; regex-only misses context-dependent
   PII. Justifies the rule-based gate as a teaching FLOOR and the production take-home to layer a
   model-based (NER or LLM) detector on top.
6. https://bmdpat.com/57-71-of-ai-agents-leak-data-between-users (Mem0 survey, June 2026) - over half
   of major agent harnesses leak memory across users; keyword retrieval over a shared store is a
   security risk. Justifies the per-user isolation and cross-user-leak take-home and reinforces gating
   what enters memory in the first place.
7. https://iapp.org/news/a/global-recall-how-the-gdpr-impacts-product-recalls - GDPR data-subject
   rights (including erasure, the right to be forgotten) constrain how long personal data may be
   retained. Justifies the "memory is governed data" take-home (retention limits, audit log, a delete
   or forget path), not just a boolean gate.
8. https://docs.mem0.ai/ (mem0 long-term memory) - mem0's add() runs an extract-facts -> dedupe ->
   store pipeline and stores user preferences in long-term memory; it differentiates personal
   preference from sensitive data only if the caller controls what is handed in. Confirms the inherited
   `mem0_store.remember` behaviour and why a caller-side gate (safe_remember) is required.
