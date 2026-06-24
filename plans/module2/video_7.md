# Module 2 Video 7: Real Memory with mem0 - Build Plan

sub_folders: [app, notebooks, slides]
slug: mem0-memory

## Context

At the start of this video MedAssist is a LangGraph react agent (video 5) whose model calls route
through LiteLLM (video 6). Its memory is still the Module 1 messages list: a list seeded with
`SYSTEM_PROMPT` that we resend on each call. That list remembers the CURRENT conversation, but it
forgets everything the moment the session ends, and it grows without bound as a chat gets long. A
medical assistant that cannot remember "I am allergic to penicillin" from a past session, or that has
to resend a thousand-message transcript every turn, is not really remembering, it is just replaying.

This video adds real memory with mem0. The key insight the learner leaves with: there are two kinds
of memory, and they are complementary. Short-term memory is the messages list (this turn's context).
Long-term memory is a small set of SALIENT FACTS extracted from past conversations and recalled when
relevant. mem0's `add()` runs an extract-facts then dedupe then store pipeline; `search()` retrieves
the facts relevant to a query, scoped to a user. We keep the messages list AND add mem0 alongside it.

**Coordination with Video 6**: `before/app/` of this video is byte-for-byte equal to video 6's
`after/app/`. That state is: `medassist/agent/graph.py` `build_agent`/`run_agent`; `medassist/llm/
client.py` `chat` routed through `litellm.completion`; `config.get_settings().model_id` defaulting to
`openai/gpt-4o-mini`; `medassist/memory/conversation.py` (the messages list + `SYSTEM_PROMPT`). This
video ADDS a new memory module alongside the messages list; it does not change the graph or the call
layer. `app_artifact_in` of this video equals `app_artifact_out` of video 6.

**Coordination with Video 8**: this video hands forward `medassist/memory/mem0_store.py` with
`remember`/`recall`. Video 8 (small-tools) is unrelated to memory (it adds utility tools); mem0_store
is untouched there. The agent path's use of recalled memories settles in video 12 when the full agent
goes behind Gradio.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini`. mem0's extract-facts step needs an LLM; we pin it to `gpt-4o-mini`.
- **Library choices**: `mem0ai` (validated 2.0.8, Jun 2026): `from mem0 import Memory`,
  `m.add(messages, user_id=...)`, `m.search(query, top_k=..., filters={"user_id": ...})`. IMPORTANT
  (validated by a live run): mem0's DEFAULT extraction model rejects a non-default temperature and
  silently returns no facts, so we configure mem0 explicitly with `Memory.from_config({"llm":
  {"provider": "openai", "config": {"model": "gpt-4o-mini", "temperature": 0.1}}})`. The default
  local vector store (Qdrant in-memory) is fine for the course.
- **Dataset / source choices**: none new. mem0 stores the facts it extracts from conversation; the
  notebook mocks mem0 so it teaches the two-memory model without a live LLM or vector store.
- **App artifact**: carried IN = the LiteLLM-backed LangGraph agent (`build_agent`/`run_agent`) +
  `conversation` messages list + `SYSTEM_PROMPT`. Produced OUT = `memory/mem0_store.py` `remember(
  user_id, text)` + `recall(user_id, query) -> list[str]`, alongside the unchanged messages list.
- **Diagram index**:
  - Concept A (two kinds of memory: short-term list vs long-term facts):
    - Diagram slug: `two-memories.mmd`
    - Diagram path: `plans/module2/video_7/diagrams/two-memories.mmd`
    - Description: Two lanes. SHORT-TERM: the messages list for this conversation (system prompt +
      turns), resent each call, discarded at session end. LONG-TERM: mem0, where past conversations
      are distilled to salient facts ("allergic to penicillin", "age 30"), stored per user, and
      recalled by relevance on a later session. A note: the messages list handles the turn; mem0
      handles what should outlive the turn.
  - Concept B (mem0 add/search: extract, dedupe, store, recall):
    - Diagram slug: `mem0-add-search.mmd`
    - Diagram path: `plans/module2/video_7/diagrams/mem0-add-search.mmd`
    - Description: A pipeline. add(messages, user_id) -> mem0 LLM EXTRACTS candidate facts -> DEDUPE
      against existing memories (add/update/skip) -> STORE in the per-user vector store. Separately,
      search(query, user_id) -> embed the query -> return the top relevant facts as strings. A note
      marks that user_id scopes both store and recall so users never see each other's memories.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/agent/graph.py` `build_agent`/`run_agent` (the LiteLLM-backed LangGraph agent).
- `medassist/llm/client.py` `chat`/`chat_with_tools` routed through `litellm.completion`.
- `medassist/memory/conversation.py`: `new_conversation`, `add_user`, `add_assistant`, `SYSTEM_PROMPT`
  (the short-term messages list).
- `medassist/config.py` `get_settings().model_id` default `openai/gpt-4o-mini`.

What `after/app/` must add this video (the delta over `before/app/`):
- A new file `medassist/memory/mem0_store.py` exposing:
  - a lazily-created mem0 client via `Memory.from_config(_MEM0_CONFIG)`, where `_MEM0_CONFIG` pins the
    extraction LLM to `gpt-4o-mini` (so fact extraction actually works; the default model rejects the
    temperature mem0 uses). Lazy creation keeps `import medassist` side-effect-free.
  - `remember(user_id: str, text: str) -> None`: wraps `mem0.add([{"role": "user", "content": text}],
    user_id=user_id)` (the extract -> dedupe -> store pipeline).
  - `recall(user_id: str, query: str, top_k: int = 5) -> list[str]`: wraps `mem0.search(query,
    top_k=top_k, filters={"user_id": user_id})` and returns the memory strings (handling both the
    `{"results": [...]}` and bare-list response shapes).
- The messages list (`conversation.py`) is UNCHANGED and stays as short-term memory; mem0 is added
  ALONGSIDE it, not as a replacement.
- The graph and call layer are unchanged this video. `after/app/` remains a FULL runnable copy.

These map to the DoD V-rows for video 7:
- V7.1: `memory/mem0_store.py` exposes `remember(user_id, text)` and `recall(user_id, query) ->
  list[str]` wrapping mem0 add/search.
- V7.2: the agent path retrieves relevant memories and includes them in context before the model call
  (the recall surface lands here; full wiring into respond settles in video 12).
- V7.3: a fact stored in one turn is recalled in a later turn (the cross-session memory proof).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Two kinds of memory:
- Slide 1: "Our agent forgets you the moment you leave" - the hook. The messages list remembers this
  chat and nothing else.
- Slide 2: The problem felt - ask MedAssist to recall "I am allergic to penicillin" in a new session;
  it cannot. And a very long chat means resending a huge transcript every turn.
- Slide 3: The concept + diagram - short-term memory (the messages list, this turn) vs long-term
  memory (salient facts that outlive the session). Presents `two-memories.mmd`. We keep both.
- Slide 4: Bridge into the build - we add mem0 alongside the messages list to hold the long-term
  facts.

Group 2 - How mem0 remembers (add and search):
- Slide 5: "Remembering is not logging" - the hook. We do not store the whole transcript; we store the
  facts worth keeping.
- Slide 6: The problem felt - dumping every message would be noise; we want "allergic to penicillin",
  not "um, hello, are you there".
- Slide 7: The concept + diagram - add() extracts facts, dedupes, and stores per user; search()
  recalls the relevant ones. Presents `mem0-add-search.mmd`. user_id scopes everything.
- Slide 8: Bridge into the build - we write mem0_store.py remember/recall and prove a fact stored once
  is recalled later.

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_7/before/notebooks/mem0-memory.ipynb`
- **After notebook (solved)**:    `module_2/video_7/after/notebooks/mem0-memory.ipynb`
- **Before app (full copy)**:     `module_2/video_7/before/app/`  (== video 6 after/app)
- **After app (full copy)**:      `module_2/video_7/after/app/`
- **Before slides (HTML deck)**:  `module_2/video_7/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install mem0ai, imports, mocked Memory) | 4 min | Code (runnable) |
| Section 1: Concept A - Two kinds of memory (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - mem0 add/search (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app mem0_store.py) + wrap-up | 5 min | Live app code + bridge |
| **Total** | **~33 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The notebook is `mem0-memory.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the before and
after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills
each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is
preceded by a short markdown lead-in and an HTML-comment narration cue. To teach the two-memory model
without a live LLM or vector store, the notebook uses a tiny fake mem0 so the focus stays on add/search
and the short-term-vs-long-term distinction.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Real Memory with mem0

Our agent remembers the current conversation through the messages list, but it forgets everything when
the session ends, and that list grows without bound. In this notebook we add real long-term memory
with mem0: a small set of salient facts extracted from past conversations and recalled when relevant.

What we cover:
1. Two kinds of memory: short-term (the messages list, this turn) and long-term (salient facts that
   outlive the session). We keep both.
2. How mem0 remembers: add() extracts facts, dedupes, and stores per user; search() recalls the
   relevant ones. We prove a fact stored once is recalled in a later turn.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

We install mem0ai, import it, and set up a tiny fake Memory so we can study add and search without a
live LLM or vector store. In the real app, mem0's Memory uses gpt-4o-mini to extract facts and a local
vector store to hold them.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q mem0ai
```

## Cell 3 - Code: Imports + getpass (RUNNABLE in before and after)

```python
import os
from getpass import getpass

# mem0's fact extraction uses an LLM; it reads the provider key from the environment. The demos below
# use a fake Memory, so a live key is optional here.
if not os.environ.get("OPENAI_API_KEY"):
    try:
        os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden, optional): ")
    except Exception:
        pass
```

## Cell 4 - Code: Fake mem0 Memory (RUNNABLE in before and after)

```python
# A tiny fake of mem0's Memory so we can study add/search deterministically with no live LLM or
# vector store. In MedAssist this is the real mem0 Memory configured with gpt-4o-mini.
class FakeMemory:
    def __init__(self):
        self._facts = {}  # user_id -> list of fact strings
    def add(self, messages, user_id=None):
        text = messages[-1]["content"]
        # pretend the LLM extracted the salient fact (here: just the sentence)
        self._facts.setdefault(user_id, []).append(text)
    def search(self, query, top_k=5, filters=None):
        user_id = (filters or {}).get("user_id")
        hits = self._facts.get(user_id, [])
        return {"results": [{"memory": f} for f in hits[:top_k]]}
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (the agent forgets you)

```markdown
## Section 1 - Two kinds of memory

The messages list remembers the current chat: it is the system prompt plus the turns so far, resent on
every call. But start a new session and it is empty again, and in a long chat it just keeps growing.
Watch a fresh messages list have no idea who you are.

<!-- on camera: build a new messages list, point out it starts empty of any past fact, and note it would be discarded at session end. -->
```

## Cell 6 - Code: Concept A Beat 1 - the forgetful messages list (RUNNABLE, not # None)

```python
SYSTEM_PROMPT = "You are MedAssist, an informational medical assistant."

def new_conversation():
    return [{"role": "system", "content": SYSTEM_PROMPT}]

# A brand-new session: nothing remembered about the user.
messages = new_conversation()
print("New session messages:", messages)
print("Does it know the user is allergic to penicillin? No - that was a past session.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (short-term vs long-term)

```markdown
The fix is a second kind of memory. Short-term memory is the messages list: this conversation's turns,
resent each call, gone at session end. Long-term memory is a small set of salient facts distilled from
past conversations, stored per user, recalled when relevant. We keep both: the list handles the turn,
mem0 handles what should outlive the turn.

<!-- DIAGRAM: see two-memories.mmd. Walk the short-term lane and the long-term lane and what each keeps. -->

[View diagram](video_7/diagrams/two-memories.mmd)
```

- Diagram slug: `two-memories.mmd`
- Diagram path: `plans/module2/video_7/diagrams/two-memories.mmd`
- Description: Two lanes. SHORT-TERM: messages list for this conversation, resent each call, discarded
  at session end. LONG-TERM: mem0, past conversations distilled to salient facts, stored per user,
  recalled by relevance later. Note: the list handles the turn; mem0 handles what outlives the turn.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us see the two memories side by side with the fake Memory. We add a fact for a user, then start a
fresh messages list (short-term, empty) and recall the user's facts from mem0 (long-term, remembered).

<!-- on camera: fill this live. Store a fact, then show short-term is empty but long-term recalls it. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
mem = FakeMemory()
uid = "patient-1"
mem.add([{"role": "user", "content": "I am allergic to penicillin."}], user_id=uid)

# New session: short-term memory is empty...
messages = new_conversation()
print("Short-term (this session):", [m["content"] for m in messages if m["role"] != "system"])

# ...but long-term memory recalls the fact.
hits = mem.search("any allergies?", filters={"user_id": uid})
print("Long-term (mem0):", [h["memory"] for h in hits["results"]])
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (mem0_store.py)

```markdown
Now the real thing in MedAssist. We add medassist/memory/mem0_store.py with remember and recall, thin
wrappers over mem0's add and search. mem0's Memory is created lazily so importing the package stays
cheap, and we pin its extraction model to gpt-4o-mini.

<!-- on camera: this is the after/app mem0_store.py. Note the lazy client and the gpt-4o-mini config; remember wraps add, recall wraps search. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app mem0_store.py core):

```python
from mem0 import Memory

_memory = None

# Pin mem0's extraction LLM to gpt-4o-mini; the default model rejects a custom temperature and
# silently extracts nothing, breaking recall.
_MEM0_CONFIG = {
    "llm": {"provider": "openai", "config": {"model": "gpt-4o-mini", "temperature": 0.1}},
}

def _get_memory():
    global _memory
    if _memory is None:
        _memory = Memory.from_config(_MEM0_CONFIG)
    return _memory

def remember(user_id: str, text: str) -> None:
    _get_memory().add([{"role": "user", "content": text}], user_id=user_id)
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (remembering is not logging)

```markdown
## Section 2 - How mem0 remembers: add and search

We do not want to store the whole transcript. Logging every "um, hello" is noise. We want the FACTS
worth keeping: "allergic to penicillin", "age 30". And we need to find them later by relevance, not by
scrolling. Watch how dumping raw messages gives us noise, not memory.

<!-- on camera: show a raw transcript dump and point out most of it is not worth remembering. -->
```

## Cell 13 - Code: Concept B Beat 1 - raw dump is noise (RUNNABLE, not # None)

```python
transcript = [
    "hello are you there",
    "ok so",
    "I am allergic to penicillin",
    "thanks bye",
]
print("Raw transcript (what NOT to store):")
for line in transcript:
    print("  -", line)
print("\nOnly one line is a fact worth keeping long-term.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (add/search pipeline)

```markdown
mem0's add() does the distilling: it runs an LLM to EXTRACT candidate facts, DEDUPES them against what
it already knows (add, update, or skip), and STORES them per user. search() embeds a query and returns
the top relevant facts. user_id scopes both, so users never see each other's memories.

<!-- DIAGRAM: see mem0-add-search.mmd. Trace add (extract -> dedupe -> store) and search (embed -> top facts). -->

[View diagram](video_7/diagrams/mem0-add-search.mmd)
```

- Diagram slug: `mem0-add-search.mmd`
- Diagram path: `plans/module2/video_7/diagrams/mem0-add-search.mmd`
- Description: A pipeline. add(messages, user_id) -> LLM EXTRACTS facts -> DEDUPE against existing
  (add/update/skip) -> STORE per-user. Separately search(query, user_id) -> embed query -> return top
  relevant facts as strings. Note: user_id scopes store and recall.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us write recall in isolation: it calls search with the query and a user_id filter, then returns
just the memory strings. We store two facts and recall the one relevant to a question.

<!-- on camera: fill this live. recall calls search with filters={"user_id": ...} and pulls out the memory strings. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def recall(user_id, query, memory, top_k=5):
    result = memory.search(query, top_k=top_k, filters={"user_id": user_id})
    items = result.get("results", result) if isinstance(result, dict) else result
    return [item["memory"] for item in items if isinstance(item, dict) and "memory" in item]

mem = FakeMemory()
mem.add([{"role": "user", "content": "I am allergic to penicillin."}], user_id="patient-1")
mem.add([{"role": "user", "content": "I run 5km three times a week."}], user_id="patient-1")
print("Recalled:", recall("patient-1", "any allergies?", mem))
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (recall in mem0_store.py)

```markdown
The real recall in mem0_store.py is the same shape: search with the user_id filter, return the memory
strings, handling mem0's response shape. With remember and recall in place, the agent can store
salient facts and pull them back on a later session.

<!-- on camera: this is the after/app mem0_store.py recall. Same filter-by-user, same string extraction. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app mem0_store.py recall):

```python
def recall(user_id: str, query: str, top_k: int = 5) -> list[str]:
    """Return up to top_k salient memories for a user relevant to the query, as plain strings."""
    result = _get_memory().search(query, top_k=top_k, filters={"user_id": user_id})
    items = result.get("results", result) if isinstance(result, dict) else result
    return [item["memory"] for item in items if isinstance(item, dict) and "memory" in item]
```

## Cell 19 - Code: Store once, recall later (RUNNABLE, not # None)

A small runnable proof with the fake Memory: store a fact in one "turn", then recall it in a later
"turn", mirroring remember/recall across sessions.

```python
mem = FakeMemory()
uid = "patient-2"

# Turn 1 (one session): store a fact.
mem.add([{"role": "user", "content": "I am allergic to penicillin and I am 30."}], user_id=uid)

# Turn 2 (a later session): recall it.
result = mem.search("what are my allergies?", filters={"user_id": uid})
print("Later session recalled:", [h["memory"] for h in result["results"]])
```

## Cell 20 - Markdown: Wrap-up and bridge to Video 8

```markdown
## Wrap-up

MedAssist now has real memory. We added medassist/memory/mem0_store.py with remember (wraps mem0 add:
extract, dedupe, store per user) and recall (wraps mem0 search: top relevant facts for a user). The
messages list stays as short-term memory; mem0 holds the long-term salient facts that outlive a
session. A fact stored in one turn is recalled in a later one.

A few things worth keeping in mind:
- Pin mem0's extraction model. The default model rejects the temperature mem0 sends and silently
  extracts nothing; configuring gpt-4o-mini is what makes recall actually work (we learned this the
  hard way by running it live and getting an empty recall).
- user_id scopes everything. Always pass it to add and as a filter to search so users never see each
  other's memories.
- Remember facts, not transcripts. add distills; do not dump raw messages.

Next video: with the agent, tools, and memory in place, we add a few small utility tools (a
calculator, the current date, a BMI helper) to show how cheaply the tool pattern extends.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (two kinds of memory; mem0 add/search; a fact stored once is recalled later)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`mem0_store.py`, `remember`, `recall`, `_get_memory`, `_MEM0_CONFIG`; messages list unchanged)
- [ ] Colab setup: install mem0ai + imports + getpass + fake Memory, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`two-memories.mmd`, `mem0-add-search.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain and proof demos (cells 6, 13, 19) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (fake Memory, no MedAssist app); Beat 4 advances MedAssist (mem0_store.py remember/recall)
- [ ] Beat 4 references the prior app artifact by exact name (messages list / SYSTEM_PROMPT kept as short-term memory; mem0 added alongside)
- [ ] app_artifact_in / app_artifact_out stated (in = LiteLLM-backed graph + messages list; out = mem0_store.py remember/recall alongside the list)
- [ ] Slides outline present (two groups: two kinds of memory; how mem0 remembers)
- [ ] mem0 config pins gpt-4o-mini (the live-run temperature fix); notebook mocks mem0 so it needs no live keys
- [ ] All library versions pinned to web-verified current stable (mem0ai 2.0.8)
- [ ] Recording timing reasonable for one video (~33 min, within 20-40)
- [ ] Bridges to next video in wrap-up (small-tools)
- [ ] before/app == video 6 after/app, byte-for-byte (the LiteLLM-backed LangGraph agent)
- [ ] after/app is a FULL runnable copy with memory/mem0_store.py added and the messages list unchanged

# RESEARCH VALIDATED (June 2026)

1. https://docs.mem0.ai/open-source/python-quickstart - from mem0 import Memory; m.add(messages, user_id=...) runs the extract-then-store pipeline; m.search(query, ...) retrieves relevant memories scoped by user. Confirms remember/recall wrappers.
2. https://pypi.org/project/mem0ai/ - mem0ai current stable 2.0.8 (Jun 2026); Memory.from_config(config_dict) configures the LLM/embedder/vector store; the default vector store is a local Qdrant. Basis for _MEM0_CONFIG and the lazy client.
3. https://docs.mem0.ai/components/llms/config - mem0's LLM is configured under config["llm"]["provider"/"config"]; the model and temperature are set there. This is where we pin gpt-4o-mini; the live run showed the default model errors on a non-default temperature ("only the default (1) is supported"), so pinning is required for extraction to work.
4. https://docs.mem0.ai/open-source/python-quickstart#search-memories - search returns results under a "results" key (each item has a "memory" string); recall handles both the dict-with-results and bare-list shapes. Confirms recall's parsing.
5. https://docs.mem0.ai/core-concepts/memory-operations - add extracts salient facts and dedupes (ADD/UPDATE/NOOP) against existing memories rather than storing raw text; this is the "remember facts, not transcripts" teaching point and the add/search diagram.
