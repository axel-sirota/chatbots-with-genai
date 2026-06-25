# Module 4 Video 8: Memory, RAG, and PII Working Together - Build Plan

sub_folders: [app, notebooks, slides]
slug: memory-rag-pii

## Context

By the start of this video MedAssist is one coherent agent. From video 2 there is a single entry
point, `agent/medassist.py` `build_medassist()` (and `run_medassist()` driving the Gradio app). From
videos 3 and 4 the full tool set (`web_search`, `retrieve` local, `remote_retrieve`, utilities, plus
optional specialist slots) is registered with tightened descriptions. From video 5 the agent reads one
structured `agent/system_prompt.py` `SYSTEM_PROMPT`. From video 6 `agent/policy.py` `grounding_policy()`
enforces retrieve-first, cite, web-fallback. From video 7 `agent/routing.py` `route_source(question)`
sends each question to local, remote, or web. Memory itself was built back in Module 3: `memory/
mem0_store.py` exposes `remember(user_id, text)` (mem0 extracts and stores salient facts) and
`recall(user_id, query)` (mem0 search returns those facts), sitting beside the short-term messages
list in `memory/conversation.py`. So the agent both RETRIEVES from documents and REMEMBERS across
sessions, but those two were built and tested apart.

This video puts memory and retrieval in the same room and asks the question that only appears once they
coexist: what is safe to remember? mem0 happily stores whatever it is handed. That is exactly right for
a stated PREFERENCE ("I prefer metric units and short answers") and exactly wrong for a sensitive
detail pulled from a patient's uploaded private file (a name, a date of birth, an SSN, a phone, an
email, a medical record number). The key insight the learner leaves with: a retrieved document can be
USED in a turn without being PROMOTED into long-term memory. Short-term turn context, RAG retrieval
context, and long-term promoted memory are three different layers, and the PII line drawn in Module 3
has to hold at the memory write path too, not just at the retrieval source. We add a gate,
`memory/pii_filter.py` `safe_to_remember(text)`, and a gated write path `safe_remember(user_id, text)`
that calls `mem0_store.remember` only for safe text. Preferences are kept; private-file PII is never
silently stored.

**Coordination with Video 7**: `before/app/` of this video is byte-for-byte equal to video 7's
`after/app/`. That state is the integrated agent: `agent/medassist.py` `build_medassist`/`run_medassist`,
the registered tools in `tools/agent_tools.py`, `agent/system_prompt.py` `SYSTEM_PROMPT`,
`agent/policy.py` `grounding_policy`, `agent/routing.py` `route_source`, plus the inherited Module 3
memory `memory/mem0_store.py` `remember`/`recall` and `memory/conversation.py`. This video ADDS a new
module `memory/pii_filter.py` that CALLS the existing `mem0_store.remember`; it changes none of the
prior modules. `app_artifact_in` of this video equals `app_artifact_out` of video 7.

**Coordination with Video 9**: this video hands forward `memory/pii_filter.py` with
`safe_to_remember(text)` and `safe_remember(user_id, text)`. Video 9 (guardrails-whole-flow) does not
touch the PII filter; it wraps `guardrails.policy.check_input`/`check_output` around the integrated
`run_medassist` on every path. The memory PII boundary added here and the input/output guardrails added
there are complementary layers of the same defense-in-depth story.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` via LiteLLM (inherited; mem0's extraction LLM is pinned to gpt-4o-mini
  in `mem0_store.py`). The teaching notebook does NOT call any model: it mocks `mem0_store.remember`.
- **Library choices**: this video adds NO new library. `pii_filter.py` uses only the Python standard
  library `re`. The notebook also uses stdlib `unittest.mock` to mock `mem0_store.remember`, so it runs
  with no live OpenAI key, no mem0 vector store, and no network. The real memory it gates is mem0
  (`from mem0 import Memory`, `Memory.add(..., user_id=...)` / `Memory.search(query, filters=...)`),
  validated in the Module 3 DoD; nothing new to install.
- **Dataset / source choices**: none new. The notebook uses a handful of hand-written strings (a
  preference plus a few private-file PII lines) so the focus stays on the gate decision, not a corpus.
- **App artifact**: carried IN = `memory/mem0_store.py` `remember`/`recall` (the long-term memory write
  and read), plus the integrated `agent/medassist.py` `build_medassist`/`run_medassist`. Produced OUT =
  `memory/pii_filter.py` `safe_to_remember(text) -> bool` and `safe_remember(user_id, text) -> bool`
  (the gate and the gated write path over `mem0_store.remember`).
- **Diagram index**:
  - Concept A (three layers: turn context vs RAG retrieval vs promoted long-term memory, and where the
    PII gate sits):
    - Diagram slug: `memory-vs-rag.mmd`
    - Diagram path: `plans/module4/video_8/diagrams/memory-vs-rag.mmd`
    - Description: A three-lane data-flow diagram for one user turn. TOP, a user message and any
      retrieved private-file passage enter SHORT-TERM TURN CONTEXT (the messages list in
      `memory/conversation.py`): used in this turn, discarded after. MIDDLE, the RAG RETRIEVAL LAYER
      (`rag/retrieve.py` `retrieve`, `rag/remote.py` `remote_retrieve`, the private upload index)
      fetches passages per query and feeds them into the turn, but those passages are NOT automatically
      stored. BOTTOM, the LONG-TERM PROMOTED MEMORY (`memory/mem0_store.py` mem0): facts persist across
      sessions and, per the research, are structurally hard to forget. Between the turn and the
      long-term lane sits the WRITE GATE `pii_filter.safe_to_remember`: a stated preference passes
      through to `mem0_store.remember`; a private-file PII detail is blocked and stays only in the
      transient turn. Callout: retrieval may USE a private file in a turn; promotion into durable memory
      is the line we guard.
  - Concept B (the gate itself: a regex + phrase decision tree, fail-closed, on the write path):
    - Diagram slug: `pii-gate.mmd`
    - Diagram path: `plans/module4/video_8/diagrams/pii-gate.mmd`
    - Description: A decision flow for `safe_remember(user_id, text)`. INPUT, candidate text to remember.
      STEP 1, `safe_to_remember(text)`: empty/blank -> not safe. STEP 2, regex identifier checks (SSN
      `\d{3}-\d{2}-\d{4}`, phone, email, DOB `MM/DD/YYYY`, MRN keyword) -> any hit means PII -> blocked.
      STEP 3, private-file phrase flags ("patient name", "date of birth", "from the uploaded file",
      "my medical record") -> any hit -> blocked. If nothing matched -> SAFE -> call
      `mem0_store.remember(user_id, text)` and return True. If blocked -> return False, store nothing.
      Side callout: this is fail-closed and rule-based (the teaching baseline); the regex misses PII
      written without delimiters and narrative PII, so production layers a model/NER detector plus an
      audit record on the write. These 18-style identifiers (name, SSN, phone, email, DOB, MRN) line up
      with HIPAA Safe Harbor PHI.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `memory/mem0_store.py`: `remember(user_id, text)` (mem0 `Memory.add([{...}], user_id=...)`, extract +
  dedupe + store), `recall(user_id, query, top_k)` (mem0 `Memory.search(query, filters={"user_id":...})`),
  and the lazy `_get_memory()` client pinned to gpt-4o-mini extraction.
- `memory/conversation.py`: the short-term messages list and the Module 1 conversation helpers.
- `agent/medassist.py`: `build_medassist()` (the one integrated agent with the full tool set + optional
  specialists + the structured `SYSTEM_PROMPT`) and `run_medassist()` (the single answer contract the
  Gradio app drives, with routing wired in).
- `agent/routing.py` `route_source`, `agent/policy.py` `grounding_policy`, `agent/system_prompt.py`
  `SYSTEM_PROMPT`, `tools/agent_tools.py` (the tightened structured tools), and the inherited Module 2/3
  RAG, guardrails, and tracing modules. `app.py` still drives the same Gradio chat window.

What `after/app/` must add this video (the delta over `before/app/`):
- A new file `medassist/memory/pii_filter.py` exposing:
  - module-level compiled patterns: `_SSN` (`\b\d{3}-\d{2}-\d{4}\b`), `_PHONE`, `_EMAIL`, `_DOB`
    (`MM/DD/YYYY` or `MM-DD-YYYY`), `_MRN` (the "mrn"/"medical record number" keyword), and a
    `_PII_PHRASES` tuple ("patient name", "date of birth", "social security", "from the uploaded file",
    "in my uploaded", "my medical record").
  - `safe_to_remember(text) -> bool`: returns False for empty/blank text, False if any identifier
    pattern matches, False if any private-file phrase appears (case-insensitive), True otherwise. This
    is the rule-based teaching check (production would layer a model-based detector on top).
  - `safe_remember(user_id, text) -> bool`: the gated write path the agent uses. If
    `safe_to_remember(text)` is False, store nothing and return False; otherwise call
    `mem0_store.remember(user_id, text)` (the exact Module 3 symbol) and return True.
- `pii_filter.py` imports `from medassist.memory import mem0_store` and CALLS `mem0_store.remember`; it
  does not reimplement memory. None of the prior modules change. `after/app/` stays a FULL runnable copy.

These map to the DoD V-rows for video 8:
- V8.1: `memory/pii_filter.py` `safe_to_remember(text) -> bool` blocks PII from private-file context.
- V8.2: the memory write path runs `safe_to_remember` before `mem0_store.remember` (via
  `pii_filter.safe_remember`); preferences are kept, private-file PII is not stored.
- V8.3: test - a preference is remembered; a PII detail from an uploaded file is not
  (`tests/unit/test_pii_filter.py`, mem0 mocked).
- V8.4: manual Gradio check (on camera): the bot recalls a stated preference next turn but does not echo
  back stored PII.

before/app == video 7 after/app byte-for-byte; `app_artifact_in` (this video) == `app_artifact_out`
(video 7). The new `pii_filter.py` builds strictly on top of the existing `mem0_store.remember`.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Memory and RAG in the same agent: what is safe to remember:
- Slide 1: "Our agent retrieves AND remembers. Now they share a room." - the hook. mem0 memory (Module
  3) and RAG retrieval (Module 3) were built apart; now both run inside `run_medassist`.
- Slide 2: The problem felt - mem0 stores whatever it is handed. Hand it a patient's uploaded detail and
  it quietly keeps a name, an SSN, a DOB across sessions. A retrieved private file should be USABLE in a
  turn without being PROMOTED into durable memory.
- Slide 3: The concept + diagram - three layers: short-term turn context, RAG retrieval context, and
  long-term promoted memory. The PII line lives on the WRITE path into the long-term layer. Presents
  `memory-vs-rag.mmd`.
- Slide 4: Bridge into the build - we add `memory/pii_filter.py` `safe_to_remember` and the gated
  `safe_remember` over `mem0_store.remember`.

Group 2 - The write gate: keep PII out before it ever persists:
- Slide 5: "Prevention beats deletion" - the hook. The cheapest time to keep PII out of memory is before
  it is written.
- Slide 6: The problem felt - erasing a fact from a derived vector memory is far harder than deleting a
  log line (GDPR right-to-forget on promoted memory). If PII never enters the durable store, there is
  nothing to chase later.
- Slide 7: The concept + diagram - `safe_to_remember` is a fail-closed decision tree: regex identifiers
  (SSN, phone, email, DOB, MRN) plus private-file phrase flags; safe text passes to
  `mem0_store.remember`, PII is blocked. Presents `pii-gate.mmd`.
- Slide 8: Bridge into the build - the rule-based gate is the teaching baseline; in production layer a
  NER/model detector and an audit record. Then we see the bot recall a preference but not echo PII in
  Gradio.

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_8/before/notebooks/memory-rag-pii.ipynb`
- **After notebook (solved)**:    `module_4/video_8/after/notebooks/memory-rag-pii.ipynb`
- **Before app (full copy)**:     `module_4/video_8/before/app/`  (== video 7 after/app)
- **After app (full copy)**:      `module_4/video_8/after/app/`
- **Before slides (HTML deck)**:  `module_4/video_8/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (imports, mocked mem0) | 3 min | Code (runnable) |
| Section 1: Concept A - memory vs RAG, what is safe to remember (problem + diagram + 2 live-fill cells) | 14 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - the write gate, fail-closed (problem + diagram + 2 live-fill cells) | 13 min | Problem + Diagram + 2 `# None` |
| Section 3: Wrap-up, take-homes, bridge to video 9 | 4 min | Bridge |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The notebook is `memory-rag-pii.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the before and
after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills each
`# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is preceded
by a short markdown lead-in and an HTML-comment narration cue. To teach the PII boundary without a live
mem0 store or an OpenAI key, the notebook mocks `mem0_store.remember` with a tiny stand-in so the focus
stays on the gate decision and on which texts reach the store.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Memory, RAG, and PII Working Together 🩺

Our agent now both RETRIEVES from documents and REMEMBERS across sessions. Built apart, those two are
fine. Together they raise one sharp question: what is safe to remember? mem0 stores whatever we hand
it, which is perfect for a preference ("I prefer metric units") and dangerous for a patient detail
pulled from a private file (a name, an SSN, a date of birth).

What we cover:
1. Three layers that look alike but are not: short-term turn context, RAG retrieval context, and
   long-term promoted memory. A retrieved private file may be USED in a turn without being stored.
2. Build `memory/pii_filter.py` `safe_to_remember` (a fail-closed regex + phrase gate) and the gated
   `safe_remember` that calls `memory/mem0_store.py` `remember` only for safe text. Preferences are
   kept; private-file PII never persists.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

This notebook is about the gate DECISION, not about running a live memory store, so we mock the memory
write. In MedAssist the gate sits in front of `memory/mem0_store.py` `remember`, which calls mem0
(`Memory.add(..., user_id=...)`). Here we replace that write with a tiny stand-in that just records
what it was asked to store, so we can SEE which texts get through and which are blocked. We only need
the standard library: `re` for the patterns and `unittest.mock` for the stand-in. No installs, no key,
no network.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
# Nothing to install for this notebook: the gate uses only the standard library (re).
# In the real app the memory it gates uses mem0 (Memory.add / Memory.search), installed in Module 3.
print("No extra installs needed for the PII-gate notebook.")
```

## Cell 3 - Code: Imports + a mocked memory store (RUNNABLE in before and after)

```python
import re
from unittest.mock import MagicMock

# Stand-in for memory/mem0_store.py: records every text it is asked to remember so we can inspect it.
# In MedAssist this is the real mem0_store.remember(user_id, text) -> mem0 Memory.add(..., user_id=...).
mem0_store = MagicMock()
_stored = []
mem0_store.remember.side_effect = lambda user_id, text: _stored.append((user_id, text))

print("Ready. Using re for the patterns and a mocked mem0_store.remember (no live mem0, no key).")
```

## Cell 4 - Code: Sample texts (RUNNABLE in before and after)

```python
# A few candidate texts: one ordinary preference, several private-file PII details.
preference = "I prefer metric units and short answers."
pii_samples = [
    "Patient name: Jane Doe, SSN 123-45-6789",
    "email jane@example.com",
    "date of birth 03/14/1980",
    "From the uploaded file: MRN 99887",
]
print("Preference:", preference)
for s in pii_samples:
    print("PII sample:", s)
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (memory stores whatever we hand it)

```markdown
## Section 1 - Memory and RAG together: what is safe to remember?

When memory and retrieval live in the same agent, it is tempting to remember everything that flows
through a turn, including a passage retrieved from a patient's uploaded file. But mem0 keeps what it is
handed, and it keeps it across sessions. Watch what happens if we naively remember a private-file
detail: it lands in the store exactly like a harmless preference would. That is the trap, because a
retrieved document should be usable in the turn without being promoted into long-term memory.

<!-- on camera: call the mocked remember on both a preference and a private-file PII line, then show _stored holds BOTH. Say out loud that mem0 does not redact for us. -->
```

## Cell 6 - Code: Concept A Beat 1 - naive remember stores PII too (RUNNABLE, not # None)

```python
_stored.clear()
mem0_store.remember("u1", preference)
mem0_store.remember("u1", pii_samples[0])  # a private-file PII line, stored just as readily
print("Stored so far:")
for uid, text in _stored:
    print(" ", text)
print("\nBoth landed in memory. Nothing stopped the PII. We need a gate.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (three layers, and where the gate sits)

```markdown
So where SHOULD the line be? There are three layers that look alike but behave differently. The
short-term turn context (the messages list) holds this turn and is discarded after. The RAG retrieval
layer fetches passages per query and feeds them into the turn, but does not store them. The long-term
promoted memory (mem0) persists across sessions and is hard to forget. The PII line belongs on the
WRITE path into that long-term layer: a preference passes through, a private-file detail does not.

<!-- DIAGRAM: see memory-vs-rag.mmd. Walk the turn-context lane, the RAG-retrieval lane, and the long-term-memory lane, then land on the write gate safe_to_remember between the turn and long-term memory. -->

[View diagram](video_8/diagrams/memory-vs-rag.mmd)
```

- Diagram slug: `memory-vs-rag.mmd`
- Diagram path: `plans/module4/video_8/diagrams/memory-vs-rag.mmd`
- Description: A three-lane data-flow diagram for one user turn. TOP, a user message and any retrieved
  private-file passage enter SHORT-TERM TURN CONTEXT (the messages list in `memory/conversation.py`):
  used this turn, discarded after. MIDDLE, the RAG RETRIEVAL LAYER (`rag/retrieve.py` `retrieve`,
  `rag/remote.py` `remote_retrieve`, the private upload index) fetches passages per query into the turn
  but does NOT auto-store them. BOTTOM, the LONG-TERM PROMOTED MEMORY (`memory/mem0_store.py` mem0):
  facts persist across sessions and are structurally hard to forget. Between the turn and the long-term
  lane sits the WRITE GATE `pii_filter.safe_to_remember`: a stated preference passes to
  `mem0_store.remember`; a private-file PII detail is blocked and stays only in the transient turn.
  Callout: retrieval may USE a private file in a turn; promotion into durable memory is the guarded line.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in (a standalone safe_to_remember)

```markdown
Let us write the decision in isolation first: a tiny `safe_to_remember(text)` that returns True for an
ordinary preference and False for text that looks like private-file PII. We check a couple of identifier
patterns (an SSN, an email) and a private-file phrase, and run it over our preference and PII samples.
This is the mechanic only, no MedAssist app yet.

<!-- on camera: fill this live. Compile a couple of regexes (SSN, email), check a phrase like "patient name", return False on any hit, True otherwise. Run it over preference and pii_samples. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
ssn = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
email = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

def safe_to_remember(text):
    if not text or not text.strip():
        return False
    if ssn.search(text) or email.search(text):
        return False
    if "patient name" in text.lower() or "date of birth" in text.lower():
        return False
    return True

print("preference ->", safe_to_remember(preference))
for s in pii_samples:
    print(f"{safe_to_remember(s)!s:5} <- {s}")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (memory/pii_filter.py)

```markdown
Now the real thing in MedAssist. We add `medassist/memory/pii_filter.py`. It keeps the full pattern set
(SSN, phone, email, DOB, MRN) plus a tuple of private-file phrases, exposes `safe_to_remember(text)`,
and crucially adds the GATED write path `safe_remember(user_id, text)` that calls our existing
`memory/mem0_store.py` `remember` only when the text is safe. It gates the real memory; it does not
reimplement it.

<!-- on camera: this is the after/app pii_filter.py. Point out it imports mem0_store and calls remember by exact name only when safe_to_remember passes; otherwise it stores nothing and returns False. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app memory/pii_filter.py core):

```python
# from medassist.memory import mem0_store   # in the app; here mem0_store is the mocked stand-in.

_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE = re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_DOB = re.compile(r"\b(0?[1-9]|1[0-2])[/-](0?[1-9]|[12]\d|3[01])[/-](19|20)\d{2}\b")
_MRN = re.compile(r"\b(mrn|medical record (number|no|#))\b", re.IGNORECASE)
_PII_PHRASES = ("patient name", "date of birth", "social security",
                "from the uploaded file", "in my uploaded", "my medical record")

def safe_to_remember(text):
    if not text or not text.strip():
        return False
    for pattern in (_SSN, _PHONE, _EMAIL, _DOB, _MRN):
        if pattern.search(text):
            return False
    low = text.lower()
    if any(phrase in low for phrase in _PII_PHRASES):
        return False
    return True

def safe_remember(user_id, text):
    if not safe_to_remember(text):
        return False
    mem0_store.remember(user_id, text)
    return True
```

## Cell 12 - Markdown: See the gate in action (lead-in)

```markdown
With `safe_remember` written, the store only ever receives safe text. We clear the stand-in, run the
preference and every PII sample through `safe_remember`, and confirm the preference was stored while
every PII line was blocked. In the app this runs in front of the real `mem0_store.remember`.
```

## Cell 13 - Code: Run safe_remember over all samples (RUNNABLE, not # None)

```python
_stored.clear()
print("stored?  text")
print(f"{safe_remember('u1', preference)!s:7}  {preference}")
for s in pii_samples:
    print(f"{safe_remember('u1', s)!s:7}  {s}")
print("\nWhat actually reached memory:")
for uid, text in _stored:
    print(" ", text)
assert _stored == [("u1", preference)], "only the preference should be stored"
print("\nExactly one item stored: the preference. All PII was blocked.")
```

## Cell 14 - Markdown: Concept B Beat 1 - The problem (deletion is harder than prevention)

```markdown
## Section 2 - The write gate: keep PII out before it ever persists

Why gate on the WRITE path instead of cleaning up later? Because long-term memory is a derived,
promoted artifact: mem0 extracts facts and stores them across sessions, and a vector memory is
structurally hard to forget. Honoring a "delete my data" request against promoted memory is far harder
than deleting one log line. The cheapest, safest moment to keep PII out is before it is ever written.
Watch the difference between a transient turn and a promotion into the durable store.

<!-- on camera: contrast a logged turn (easy to drop) with a fact promoted into mem0 (hard to chase across embeddings/sessions). Make the point: prevention beats deletion. -->
```

## Cell 15 - Code: Concept B Beat 1 - promoted memory is hard to undo (RUNNABLE, not # None)

```python
# A turn lives in a list we can clear; a promoted memory is spread across the store and persists.
turn_context = ["user: From the uploaded file: MRN 99887"]
turn_context.clear()                     # dropping a turn is trivial
print("Turn context after clear:", turn_context)
print("But if 'MRN 99887' had been PROMOTED into mem0, it would persist across sessions,")
print("and erasing it from a derived vector memory is far harder than clearing a list.")
print("So we block it at the write gate, before it is ever stored.")
```

## Cell 16 - Markdown: Concept B Beat 2 - Diagram (the fail-closed decision tree)

```markdown
The gate itself is a fail-closed decision tree. Given candidate text: blank means do not store; then
the identifier patterns (SSN, phone, email, DOB, MRN); then the private-file phrase flags. Any hit
blocks the write. Only text that clears every check reaches `mem0_store.remember`. These identifiers
are the same ones HIPAA calls out as PHI (name, SSN, phone, email, DOB, MRN).

<!-- DIAGRAM: see pii-gate.mmd. Trace safe text down to mem0_store.remember, and a PII hit out to "blocked, store nothing". Note the fail-closed default and the production "add a model detector + audit" callout. -->

[View diagram](video_8/diagrams/pii-gate.mmd)
```

- Diagram slug: `pii-gate.mmd`
- Diagram path: `plans/module4/video_8/diagrams/pii-gate.mmd`
- Description: A decision flow for `safe_remember(user_id, text)`. INPUT, candidate text. STEP 1,
  `safe_to_remember`: empty/blank -> not safe. STEP 2, regex identifier checks (SSN `\d{3}-\d{2}-\d{4}`,
  phone, email, DOB `MM/DD/YYYY`, MRN keyword) -> any hit means PII -> blocked. STEP 3, private-file
  phrase flags ("patient name", "date of birth", "from the uploaded file", "my medical record") -> any
  hit -> blocked. If nothing matched -> SAFE -> call `mem0_store.remember(user_id, text)`, return True.
  If blocked -> return False, store nothing. Side callout: fail-closed and rule-based (the teaching
  baseline); regex misses PII written without delimiters and narrative PII, so production layers a
  model/NER detector plus an audit record on the write. The identifiers map to HIPAA Safe Harbor PHI.

## Cell 17 - Markdown: Concept B Beat 3 - isolated demo lead-in (prove the gate is fail-closed)

```markdown
Let us stress the gate in isolation. We feed it the obvious PII, but also two trickier cases: empty
text (must not store) and a borderline preference that mentions numbers but is not PII. We assert the
preference passes and the PII and the blank are blocked, so the default is fail-closed.

<!-- on camera: fill this live. Assert safe_to_remember is False for "" and for an SSN line, True for the preference; show that a number-y but harmless preference still passes. -->
```

## Cell 18 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
assert safe_to_remember("") is False                       # blank: never store
assert safe_to_remember("   ") is False                    # whitespace only: never store
assert safe_to_remember("Patient SSN 123-45-6789") is False  # clear PII: blocked
assert safe_to_remember("I prefer answers under 3 sentences.") is True  # harmless preference: kept
print("Gate is fail-closed: blank and PII are blocked, ordinary preferences pass.")
```

## Cell 19 - Markdown: Concept B Beat 4 - app build lead-in (the write path the agent uses)

```markdown
In MedAssist the agent never calls `mem0_store.remember` directly anymore; it calls
`pii_filter.safe_remember`, so every promotion into long-term memory goes through the gate. We make
that guarantee explicit and testable: `safe_remember` calls `mem0_store.remember` exactly once for a
preference and never for a private-file PII line.

<!-- on camera: this is the after/app guarantee. safe_remember is the only write path; assert remember was called once (for the preference) and not for the PII. -->
```

## Cell 20 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference: the guarantee the test in tests/unit/test_pii_filter.py locks):

```python
mem0_store.remember.reset_mock()
_stored.clear()
stored_pref = safe_remember("u1", "I prefer metric units.")
stored_pii = safe_remember("u1", "Patient SSN 123-45-6789 from the uploaded file.")
print("preference stored?", stored_pref)   # True
print("PII stored?       ", stored_pii)    # False
# remember was called exactly once, for the preference only:
mem0_store.remember.assert_called_once_with("u1", "I prefer metric units.")
print("safe_remember is the one write path: preference kept, private-file PII never stored.")
```

## Cell 21 - Markdown: Wrap-up and bridge to Video 9

```markdown
## Wrap-up

MedAssist now respects the PII boundary at the memory layer. We added `medassist/memory/pii_filter.py`
with `safe_to_remember(text)` (a fail-closed regex + phrase gate) and `safe_remember(user_id, text)`,
the single write path that calls `memory/mem0_store.py` `remember` only for safe text. A stated
preference is kept and recalled next session; a private-file detail (name, SSN, DOB, email, MRN) is
used in the turn if retrieved but never promoted into long-term memory.

A few things worth keeping in mind:
- Prevention beats deletion. Erasing a fact from a derived, promoted vector memory is far harder than
  dropping a log line, and a "delete my data" request against mem0 is genuinely tricky. Keeping PII out
  at the write gate means there is nothing to chase later.
- Defense in depth. A regex + phrase gate is the right teaching baseline, but it misses PII written
  without delimiters (an SSN with no hyphens) and narrative PII regex cannot see. General-purpose PII
  detectors score only around 60 to 70 percent on free-form clinical text, so production layers a
  model/NER detector on top of the rules and writes an audit record of what was blocked.
- The identifiers we block line up with HIPAA's Safe Harbor PHI list (name, SSN, phone, email, DOB,
  MRN), which is why this gate matters for a medical assistant specifically.
- mem0 can also keep useful preferences while dropping noise via a custom fact-extraction prompt; that
  complements the explicit gate rather than replacing it. The gate is the hard, testable guarantee.

Next video: we make the Module 2 guardrails wrap the WHOLE integrated flow. `run_medassist` will run
`guardrails.policy.check_input` before the agent and `check_output` after, on every path, so a
diagnosis request or a jailbreak attempt is refused end to end no matter which tools fire in between.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (combine mem0 memory with RAG while respecting the PII boundary at the write path)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`memory/pii_filter.py`, `safe_to_remember`, `safe_remember`; gates `memory/mem0_store.py` `remember`)
- [ ] Colab setup: imports + mocked mem0_store + sample texts, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 14-20
- [ ] Every concept has a diagram placeholder (`memory-vs-rag.mmd`, `pii-gate.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 18, 20); felt-pain and proof demos (cells 6, 13, 15) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (a standalone safe_to_remember / a fail-closed assertion set, no MedAssist app); Beat 4 advances MedAssist (memory/pii_filter.py safe_remember gating mem0_store.remember)
- [ ] Beat 4 references the prior app artifact by exact name (`memory/mem0_store.py` `remember`)
- [ ] app_artifact_in / app_artifact_out stated (in = mem0_store.remember/recall + the integrated build_medassist/run_medassist; out = pii_filter.safe_to_remember + safe_remember)
- [ ] Slides outline present (two groups: memory vs RAG / the fail-closed write gate)
- [ ] No new library; uses stdlib re; notebook mocks mem0_store with unittest.mock so it needs no live store/key
- [ ] Library versions for the real memory validated upstream (mem0 Memory.add/search, pinned in Module 3 DoD)
- [ ] Recording timing reasonable for one video (~34 min, within 20-40)
- [ ] Bridges to next video in wrap-up (guardrails-whole-flow)
- [ ] before/app == video 7 after/app, byte-for-byte (the integrated agent + inherited mem0 memory present)
- [ ] after/app is a FULL runnable copy with memory/pii_filter.py added and the prior modules unchanged

# RESEARCH VALIDATED (June 2026)

1. https://mem0.ai/blog/ai-memory-security-best-practices - mem0 does not auto-redact PII; "my SSN is X" gets extracted and stored, so the recommended pattern is a pre-processing/pre-write step that detects and blocks PII before storage. Basis for the safe_remember write gate in front of mem0_store.remember.
2. https://docs.mem0.ai/core-concepts/memory-operations/add - the memory surface is Memory.add (infer=True extracts facts) and Memory.search (entity id required in filters); custom fact-extraction prompts can keep preferences while excluding PII. Basis for the carried-in mem0_store remember/recall and the "mem0 custom extraction complements the gate" take-home.
3. https://www.protecto.ai/blog/why-regex-fails-pii-detection-in-unstructured-text/ - a simple SSN regex misses SSNs written without hyphens (false negatives) and flags harmless numeric strings (false positives), and regex cannot use context, so narrative PII slips through. Basis for the _PII_PHRASES phrase-flag supplement and the defense-in-depth take-home.
4. https://www.mdpi.com/1999-5903/17/4/151 - erasing personal data from derived stores (vector memory, embeddings) is far harder than deleting a source record; keeping personal data outside the durable store makes GDPR erasure feasible. Basis for the "prevention beats deletion" framing and the write-gate placement.
5. https://www.getlimina.ai/en/blog/18-hipaa-identifiers-de-identification-guide - HIPAA Safe Harbor lists 18 PHI identifiers including name, SSN, phone, email, date of birth, and medical record number. Basis for the exact pattern set (_SSN, _PHONE, _EMAIL, _DOB, _MRN) the gate blocks for a medical assistant.
6. https://intuitionlabs.ai/articles/open-source-phi-de-identification-tools - general-purpose NLP/PII APIs reach only ~60-70% accuracy on free-form clinical text vs ~99.5% for specialized PHI detectors, so a regex baseline must be layered with a model/NER detector in production. Basis for the defense-in-depth and audit-trail take-homes.
