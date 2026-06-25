# Module 7 Video 5: Choosing Hardware and Handling Persistence - Build Plan

sub_folders: [app, notebooks, slides]
slug: hardware_and_persistence

## Context

By the start of this video MedAssist is a fully deployable Hugging Face Gradio Space. Video 2 added
the deploy entry point `app.py` (it imports the inherited Gradio app via
`medassist.deploy.space_app.build_demo` and reuses the Module 1 to 6.5 `respond` path) and a pinned
`requirements.txt`. Video 3 added the Space `README.md` YAML frontmatter (`sdk: gradio`,
`sdk_version`, `app_file: app.py`, `python_version`, `title`, `emoji`, `colorFrom`, `colorTo`,
`pinned`) and the git-push deploy path, so the same chat window MedAssist has had since Module 1 now
answers at a public URL. Video 4 made every key env-only: `medassist/config.py` `get_settings()`
reads `OPENAI_API_KEY`, `SERPER_API_KEY`, `PINECONE_API_KEY` from `os.environ` (no key literal in the
repo), `config.require_secret()` is the explicit gate, and `.env.example` documents the secret set.
The retrieval brain is the inherited local FAISS index from Module 3: `medassist/rag/faiss_store.py`
`build_index()` builds an `IndexFlatIP` IN MEMORY from the MedQA corpus text under repo-root
`assets/medical_textbooks/`, and `medassist/rag/retrieve.py` caches it behind `get_index()` (with
`set_index()` to override) and serves it through `retrieve()`.

The felt pain this video opens with is two-sided. First, the Space settings ask you to pick a
hardware tier, and it is tempting to reach for a GPU "to be safe" - but MedAssist does no local model
inference at request time: the LLM is a remote API call (OpenAI via LiteLLM), so a GPU is wasted
money and the wrong default. Second, a Space filesystem is EPHEMERAL: it is wiped on every restart
and rebuild, and the old "Persistent Storage" feature has been discontinued (durable data now lives
in Storage Buckets mounted as volumes). Any code that assumes a file written at runtime survives a
restart will silently lose it. If MedAssist quietly depended on a durable on-disk index file, the
first Space restart would leave it with no retrieval brain and broken answers.

This video closes both gaps with one small, testable deploy helper and one frontmatter line. We add
`README.md` `suggested_hardware: cpu-upgrade` (with the reasoning written into a "Hardware and
persistence" section), and we add `medassist/deploy/startup.py` `ensure_index_ready()`, which is
called on start and guarantees the FAISS index is built (or rebuilt) from the corpus regardless of
whether any local index file exists. Because the inherited index is built in memory from the corpus,
a wiped filesystem is a non-event: `ensure_index_ready()` just delegates to `retrieve.get_index()`,
which builds the index on first use and caches it, and is idempotent when the index already exists.
The corpus itself is read from the mounted/cloned `assets/`; if a team prefers not to rebuild on
every cold start, they mount a Storage Bucket holding a prebuilt index and load it instead - the
contract (an index is ready after `ensure_index_ready()`) is identical either way. The bot's brain is
unchanged; this is pure deploy discipline wrapped around the inherited retrieval stack.

The key insight the learner leaves with: a hosted app must be sized for the work it actually does
(MedAssist is CPU-bound because inference is a remote call, so a CPU tier is correct and a GPU is
waste), and it must treat its local filesystem as throwaway (rebuild derived state on start, or load
it from durable storage), because the Space disk is ephemeral and persistent storage is gone.

**Coordination with Video 4**: `before/app/` for this video equals `after/app/` of video 4,
byte-for-byte. It contains the env-only `medassist/config.py` (`get_settings()`, `require_secret()`),
`.env.example`, the deploy entry `app.py` + `medassist/deploy/space_app.py` `build_demo()`, the
`README.md` frontmatter (no `suggested_hardware` yet), the inherited `medassist/rag/faiss_store.py`
`build_index()` and `medassist/rag/retrieve.py` `get_index()`/`set_index()`/`retrieve()`, and the
pinned `requirements.txt`. `app_artifact_in` of this video equals `app_artifact_out` of video 4
(the deployable Space repo with env-only secrets, no hardware tier set and no explicit startup
rebuild contract).

**Coordination with Video 6**: this video hands forward `README.md` `suggested_hardware: cpu-upgrade`
and `medassist/deploy/startup.py` `ensure_index_ready()` (called on start, rebuilds the in-memory
FAISS index on a wiped filesystem). Video 6 makes the hosted app multi-user safe: it adds per-session
`gr.State` (`medassist/deploy/session.py`) and `Blocks.queue(...)` concurrency, and isolates stranger
uploads so they never enter the shared FAISS index that `ensure_index_ready()` rebuilds. The
ephemeral-by-design rule established here ("derived state is rebuilt, not assumed durable") is exactly
why video 6 keeps per-user uploads in-process only.

**Key decisions:**
- **Environment**: local + Google Colab for the concept notebook; the deploy target is a Hugging Face
  Gradio Space (Bedrock only in the epilogue). The notebook teaches the concept; the app realizes it.
- **LLM**: OpenAI gpt-4o-mini per the manifest, via LiteLLM (inherited, unchanged). No model work this
  video; the point is precisely that inference is a REMOTE call, which is why CPU hardware is correct.
- **Library choices**: no new runtime library. The startup helper uses the inherited
  `medassist.rag.retrieve` / `medassist.rag.faiss_store` (FAISS + sentence-transformers
  all-MiniLM-L6-v2). The notebook reads the README frontmatter with `pyyaml` (already a dep). Pin to
  current stable already in `requirements.txt`: `gradio>=6.19`, `faiss-cpu>=1.9`,
  `sentence-transformers>=3.3`, `pyyaml>=6.0`.
- **Dataset / source choices**: the MedQA 18-textbook corpus is referenced ONCE from repo-root
  `assets/medical_textbooks/` (learner-facing load path: the HF mirror `MedRAG/textbooks`), never
  copied into the app and never committed to the public Space repo. A tiny fixture corpus is used in
  tests so the rebuild check is offline and fast.
- **App artifact**: carried IN = `medassist.config.get_settings`/`require_secret`,
  `medassist.rag.retrieve.get_index`/`set_index`/`retrieve`, `medassist.rag.faiss_store.build_index`,
  `medassist.deploy.space_app.build_demo`, `README.md` frontmatter (no `suggested_hardware`);
  produced OUT = `medassist.deploy.startup.ensure_index_ready` and `README.md`
  `suggested_hardware: cpu-upgrade` + the "Hardware and persistence" section.
- **Diagram index**:
  - Diagram slug: `ephemeral_wipe_pain.mmd`
  - Diagram path: `plans/module7/video_5/diagrams/ephemeral_wipe_pain.mmd`
    Description: a felt-pain timeline of a Space restart on an EPHEMERAL filesystem. Top row, three
    boxes left to right: "Build/start: app writes derived state to local disk (e.g. an index file)"
    -> "Running: answers work, disk is full of runtime files" -> "Restart or rebuild (deploy, idle
    timeout, crash)". A red lightning bolt over the restart box labeled "filesystem WIPED - up to
    ~50GB non-persistent disk reset; old Persistent Storage feature discontinued". Bottom row after
    the wipe: "Fresh process, empty disk: any file written at runtime is GONE". A red note pointing at
    a naive app: "if MedAssist depended on a durable on-disk index file -> no retrieval brain ->
    broken answers after the first restart". A green side panel labeled "two safe options": (1)
    "rebuild derived state on start from the source corpus" and (2) "load it from a mounted Storage
    Bucket (durable volume)". The visual point: the Space disk is throwaway; derived state must be
    rebuilt or loaded, never assumed to persist.
  - Diagram slug: `rebuild_on_start_contract.mmd`
  - Diagram path: `plans/module7/video_5/diagrams/rebuild_on_start_contract.mmd`
    Description: the fix as a flow. Entry node "Space start -> ensure_index_ready()". A decision
    diamond "is the in-memory index cached (retrieve._index is not None)?". The NO branch:
    "build_index() reads the corpus from assets/medical_textbooks/ (in memory) -> retrieve caches it"
    -> "index READY". The YES branch (idempotent): "no rebuild, return" -> "index READY". From "index
    READY" an arrow to "retrieve(query) serves grounded passages". Drawn dimmed off to the side as the
    alternative path: "Storage Bucket mounted at /data with a prebuilt index -> load instead of
    rebuild (same READY contract)". A green note: "the index lives in MEMORY built from the corpus, so
    a wiped disk loses NO durable file - it is simply rebuilt; ensure_index_ready makes that explicit
    and testable". The point: one idempotent startup call gives a restart-safe retrieval brain on an
    ephemeral filesystem.
  - Diagram slug: `hardware_tier_choice.mmd`
  - Diagram path: `plans/module7/video_5/diagrams/hardware_tier_choice.mmd`
    Description: a decision tree for picking a Space hardware tier, framed by where the heavy compute
    actually runs. Root question: "Where does inference run for this app?". Branch A "Local model on
    the Space (a model loaded into the container)" -> "GPU tier may be justified (t4-small, a10g, ...)
    - measure first". Branch B "Remote API call (the model runs at the provider)" -> "CPU tier:
    cpu-basic or cpu-upgrade - a GPU is wasted money". A box pinned under branch B labeled "MedAssist:
    the LLM is OpenAI via LiteLLM (remote); only a small all-MiniLM-L6-v2 embedding model runs locally
    to build the FAISS index on start". An arrow from that box to the chosen leaf "cpu-upgrade
    (cpu-basic works; cpu-upgrade gives the embedding build more headroom on cold start)". A side note
    listing the valid CPU flavors (cpu-basic, cpu-upgrade) vs the GPU flavors (t4-small, t4-medium,
    l4x1, a10g-small, a100-large, ...) and "set via README suggested_hardware or in Settings". The
    point: size the tier to the work the app actually does, not to a worst-case guess.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/config.py`: `get_settings()` reads `OPENAI_API_KEY`, `SERPER_API_KEY`, `PINECONE_API_KEY`
  and the retrieval/model settings from `os.environ`; `require_secret(name)` raises a clear error when
  a required env var is missing. (video 4, env-only secrets)
- `medassist/rag/faiss_store.py`: `build_index(corpus_dir=DEFAULT_CORPUS_DIR)` builds an
  `IndexFlatIP` in memory from the corpus text; `search(index, query, k)` returns
  `{source, text, score}` passages. (Module 3, inherited)
- `medassist/rag/retrieve.py`: `_index` module cache; `get_index()` builds once via
  `faiss_store.build_index()` and caches; `set_index(index)` overrides the cache; `retrieve(query, k)`
  serves passages; `public_retrieve(...)` routes local vs remote. (Module 3, inherited)
- `medassist/deploy/space_app.py` `build_demo()` and the repo-root `app.py` entry point that launches
  it; the pinned `requirements.txt`; the `README.md` YAML frontmatter (sdk/app_file/python_version,
  NO `suggested_hardware` yet). (videos 2 to 3)
- `medassist/deploy/__init__.py` (the deploy package). (video 2)

What `after/app/` must add this video:
- New module `medassist/deploy/startup.py`:
  - `ensure_index_ready() -> None` - called on Space start. It delegates to the inherited
    `medassist.rag.retrieve.get_index()`, which builds the FAISS index in memory from the corpus on
    first use and caches it. Because the index is in memory (no durable file), a wiped filesystem is
    harmless: the index is simply rebuilt. Idempotent: when the index is already cached it is a no-op
    (it does NOT call `faiss_store.build_index` again). The module docstring documents the
    ephemeral-vs-durable boundary and the Storage Bucket alternative (mount a prebuilt index and load
    it; the "index ready" contract is the same). (realizes V5.2, V5.3)
  - Built ON the inherited `medassist.rag.retrieve.get_index` (exact name) - it adds the explicit
    restart-safe startup contract; it does NOT reimplement the index.
- Edit `README.md`:
  - Add `suggested_hardware: cpu-upgrade` to the YAML frontmatter. (realizes V5.1)
  - Add a "Hardware and persistence" prose section explaining: CPU-class tier because inference is a
    remote API call (cpu-basic works; cpu-upgrade gives the embedding model headroom on cold start; a
    GPU would be wasted), and the ephemeral-vs-durable boundary (disk wiped on restart, old Persistent
    Storage discontinued, durable data lives in Storage Buckets, MedAssist rebuilds the in-memory
    index on start via `ensure_index_ready`). Cite the Spaces Configuration Reference and Disk usage
    docs. (realizes V5.1, V5.2)
- Wire `ensure_index_ready()` to be invoked on start (called from the deploy entry/`build_demo` path
  before the first request), so a fresh process has a ready index. (supports V5.3, V5.4)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept,
plus a hook, a take-home, and a bridge.

- Slide 1 (hook): "MedAssist is live at a public URL. Two settings can quietly break it: the hardware
  tier you pick, and the disk you assume survives a restart." One line setting up hardware sizing and
  the ephemeral filesystem.
- Slide 2 (problem felt, Concept A - persistence): a Space filesystem is EPHEMERAL. It is wiped on
  every restart and rebuild; the old "Persistent Storage" feature is discontinued; durable data now
  lives in Storage Buckets. If MedAssist depended on a durable on-disk index file, the first restart
  would leave it with no retrieval brain and broken answers. Carries the `ephemeral_wipe_pain`
  diagram.
- Slide 3 (Concept A continued, the fix): treat derived state as throwaway and rebuild it on start (or
  load it from a mounted Storage Bucket). `medassist/deploy/startup.py` `ensure_index_ready()`
  delegates to `retrieve.get_index()`, which builds the FAISS index in memory from the corpus - so a
  wiped disk loses no durable file; it is simply rebuilt. Idempotent on a warm process. Carries the
  `rebuild_on_start_contract` diagram.
- Slide 4 (problem + fix, Concept B - hardware): the Space asks you to pick a tier, and a GPU is
  tempting. But MedAssist does no local inference at request time: the LLM is a remote API call. Size
  the tier to the work the app actually does. Only a small all-MiniLM-L6-v2 embedding model runs
  locally (to build the index on start). So a CPU tier is correct: `suggested_hardware: cpu-upgrade`
  (cpu-basic works; cpu-upgrade adds cold-start headroom; a GPU is wasted money). Carries the
  `hardware_tier_choice` diagram.
- Slide 5 (take-home): stateless-app discipline - never assume the local disk persists; rebuild
  derived state on start or store it durably (Storage Bucket / Hub repo / object store). Size hardware
  to measured need, not a worst-case guess. For a medical app, ephemeral-by-default is also a safety
  feature: per-user uploads (potential PII) should NOT persist into shared durable storage.
- Slide 6 (bridge): the app is restart-safe and right-sized. Next (Video 6) we make it multi-user
  safe: per-session `gr.State`, queue concurrency, and stranger uploads kept in-process only so a
  stranger's PII never enters the shared FAISS index that `ensure_index_ready()` rebuilds.

## Deliverables

- **Before notebook (unsolved)**: `module_7/video_5/before/notebooks/hardware_and_persistence.ipynb`
- **After notebook (solved)**:    `module_7/video_5/after/notebooks/hardware_and_persistence.ipynb`
- **Before app (full copy)**:     `module_7/video_5/before/app/`  (== prior video after/app)
- **After app (full copy)**:      `module_7/video_5/after/app/`
- **Before slides (HTML deck)**:  `module_7/video_5/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The ephemeral filesystem (Concept A) | 13 min | Problem + 2 Diagrams + isolated # None + app-build # None |
| Section 2: Choosing the hardware tier (Concept B) | 11 min | Problem + Diagram + isolated # None + app-build # None |
| Section 3: Wrap-up + take-homes | 4 min | Markdown |
| **Total** | **~31 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# Module 7 Video 5: Choosing Hardware and Handling Persistence 🩺

MedAssist is live at a public Hugging Face Space. In this video we confront two deploy realities that
quietly break hosted apps: the HARDWARE TIER you pick, and the EPHEMERAL filesystem you must not
assume survives a restart.

By the end you will be able to:
- Explain why a Space filesystem is ephemeral (wiped on every restart, Persistent Storage gone,
  durable data now in Storage Buckets) and what that means for derived state like a search index.
- Make MedAssist restart-safe by rebuilding its FAISS index on start (or loading it from durable
  storage) instead of assuming a local file persists - the new `medassist/deploy/startup.py`
  `ensure_index_ready()`.
- Pick a realistic hardware tier by asking where inference actually runs: MedAssist calls the LLM as
  a remote API, so it is CPU-bound and a GPU is wasted money - `suggested_hardware: cpu-upgrade`.

The bot's brain does not change this video. This is deploy discipline wrapped around the inherited
retrieval stack (Module 3 FAISS) and the inherited config (video 4 env-only secrets).
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

No new dependency this video. We use the inherited retrieval stack (FAISS + sentence-transformers)
and read the Space `README.md` frontmatter with PyYAML to inspect the hardware setting. We pin to
current stable and load the OpenAI key with getpass (only so the inherited app imports cleanly; the
point of the video is that the heavy inference is a remote call, not local compute).
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# No new runtime library this video. The startup rebuild uses the inherited RAG stack; PyYAML reads
# the Space README frontmatter. Pinned to current stable (already in the app requirements.txt).
!pip install -q "faiss-cpu>=1.9" "sentence-transformers>=3.3" "pyyaml>=6.0" "litellm>=1.89"
```

## Cell 3 - Code: Imports + OpenAI key (runnable in before and after)

```python
import os
import getpass
import yaml   # to read the Space README YAML frontmatter (the hardware tier)

# Load the OpenAI key with getpass so nothing secret is typed into a cell. The inherited MedAssist
# config reads it from the environment at call time. The model id matches the manifest
# (gpt-4o-mini via LiteLLM). Note: this is a REMOTE call - no model runs on the Space hardware.
os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")

print("Setup complete. The LLM is a remote API call; only a small embedding model runs locally.")
```

## Cell 4 - Markdown: Concept A Beat 1 - Problem (the filesystem is wiped on restart)

```markdown
## Section 1: The Space filesystem is ephemeral

Here is a trap that does not show up until your Space restarts. A Space gets a small amount of LOCAL
disk, but that disk is EPHEMERAL: its contents are lost on every restart or rebuild (a deploy, an idle
timeout, a crash). The old "Persistent Storage" feature has been discontinued, and durable data now
lives in Storage Buckets mounted as volumes. So any file your app writes at runtime - a cached search
index, an uploaded document, a SQLite file - is GONE after the next restart. If MedAssist quietly
depended on a durable on-disk index file, the first restart would leave it with no retrieval brain and
broken answers. Let us feel that by simulating a "wipe" against a tiny index and watching a naive
load-from-disk approach fail.

<!-- on camera: stress that the disk is throwaway. The app worked yesterday and is empty today, with no error at write time. -->
```

## Cell 5 - Code: Concept A Beat 1 - runnable naive example (NOT # None, it runs)

```python
# A naive "persist to disk" assumption: write a marker file at runtime, then simulate a Space restart
# by wiping the directory, and try to read it back the way a restarted process would.
import os, shutil, tempfile

work = tempfile.mkdtemp()
index_file = os.path.join(work, "medassist_index.bin")
with open(index_file, "w") as fh:
    fh.write("pretend this is a built FAISS index")
print("after build: index file exists?", os.path.exists(index_file))

# Simulate the ephemeral wipe that happens on a Space restart: the local disk is reset.
shutil.rmtree(work); os.makedirs(work)

# A restarted process tries to load the index from disk, as a naive app would.
print("after restart: index file exists?", os.path.exists(index_file))
# False. The build succeeded, no error was raised, yet the file is gone. A naive load-from-disk app
# now has no index and answers without retrieval. The disk did not warn us; it just disappeared.
```

## Cell 6 - Markdown: Concept A Beat 2 - Diagram (the ephemeral wipe)

```markdown
<!-- DIAGRAM: ephemeral_wipe_pain -->

The diagram shows a Space restart timeline: the app writes derived state to local disk, the disk is
WIPED on restart (Persistent Storage discontinued), and a naive app that depended on a durable file
is left broken - with two safe options: rebuild on start, or load from a Storage Bucket.

[View diagram](diagrams/ephemeral_wipe_pain.mmd)

- Diagram slug: `ephemeral_wipe_pain.mmd`
- Diagram path: `plans/module7/video_5/diagrams/ephemeral_wipe_pain.mmd`
- Description: a felt-pain timeline of a Space restart on an ephemeral filesystem. Top row: "app
  writes derived state to local disk" -> "running, answers work" -> "restart/rebuild". A red wipe over
  the restart box: "filesystem WIPED - non-persistent disk reset; Persistent Storage discontinued".
  Bottom: "fresh process, empty disk - any runtime file is GONE", with a red note "naive durable
  on-disk index -> no retrieval brain -> broken answers". A green panel "two safe options: (1) rebuild
  on start from the corpus; (2) load from a mounted Storage Bucket". Point: the disk is throwaway.
```

## Cell 7 - Markdown: Concept A Beat 2b - Diagram (the rebuild-on-start contract)

```markdown
<!-- DIAGRAM: rebuild_on_start_contract -->

Here is the fix as a picture: one idempotent startup call, ensure_index_ready(), that builds the
in-memory FAISS index from the corpus when it is absent and is a no-op when it is already cached, with
a Storage Bucket as the alternative durable path - same "index ready" contract either way.

[View diagram](diagrams/rebuild_on_start_contract.mmd)

- Diagram slug: `rebuild_on_start_contract.mmd`
- Diagram path: `plans/module7/video_5/diagrams/rebuild_on_start_contract.mmd`
- Description: a flow from "Space start -> ensure_index_ready()" through a decision "is the in-memory
  index cached?": NO -> "build_index() reads assets/medical_textbooks/ in memory -> cache" -> "READY";
  YES -> "no rebuild" -> "READY"; READY -> "retrieve(query) serves grounded passages". Dimmed
  alternative: "Storage Bucket mounted at /data with a prebuilt index -> load instead of rebuild (same
  READY contract)". Green note: "the index lives in MEMORY built from the corpus, so a wiped disk
  loses no durable file - it is simply rebuilt". Point: one idempotent call gives a restart-safe brain.
```

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: an idempotent "ensure ready" pattern

Before we touch MedAssist, let us see the pattern in miniature: a module-level cache and an
`ensure_ready()` that builds the cached object only when it is absent (rebuilding it after a "wipe")
and does nothing when it is already present. This is exactly the shape the app's startup helper takes.

<!-- on camera: a cache plus an idempotent ensure-ready. Build on the first call, no-op on the second, rebuild after a wipe. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 9):
```python
# An idempotent "ensure ready" over a module-level cache, standalone (no MedAssist).
_cache = {"obj": None}
_builds = {"n": 0}

def build_object():
    _builds["n"] += 1
    return f"built object #{_builds['n']}"

def ensure_ready():
    # Build only when the cached object is absent; otherwise do nothing (idempotent).
    if _cache["obj"] is None:
        _cache["obj"] = build_object()
    return _cache["obj"]

print(ensure_ready())            # first start: builds
print(ensure_ready())            # warm process: no rebuild (idempotent)
_cache["obj"] = None             # simulate an ephemeral wipe (cache lost)
print(ensure_ready())            # after the wipe: rebuilds
print("total builds:", _builds["n"])   # 2: one initial, one after the wipe. Warm calls did not rebuild.
```

## Cell 10 - Markdown: Concept A Beat 4 - app-build lead-in

```markdown
### Where this lands in MedAssist: deploy/startup.py

In the app, this becomes `medassist/deploy/startup.py` `ensure_index_ready()`. It does NOT reimplement
the index; it delegates to the inherited `medassist.rag.retrieve.get_index()`, which builds the FAISS
index in memory from the corpus on first use (via `medassist.rag.faiss_store.build_index()`) and
caches it. Because the index lives in MEMORY built from the corpus under `assets/medical_textbooks/`,
a wiped filesystem loses no durable file: `ensure_index_ready()` just (re)builds it on a fresh
process, and is a no-op when the index is already cached. We call it on Space start so the first
request has a ready retrieval brain. (If you prefer not to rebuild on every cold start, mount a
Storage Bucket with a prebuilt index and load it; the "index ready" contract is identical.)

<!-- on camera: this IS after/app deploy/startup.py. Delegate to retrieve.get_index; name it exactly. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 11; this IS the after/app medassist/deploy/startup.py):
```python
# medassist/deploy/startup.py: make MedAssist restart-safe on the ephemeral Space filesystem.
# The local FAISS index is built IN MEMORY from the corpus (no on-disk file to lose), so a wiped
# filesystem is harmless - ensure_index_ready just (re)builds it. Idempotent when already cached.
from medassist.rag import retrieve

def ensure_index_ready() -> None:
    """Ensure the local FAISS index is built and cached, rebuilding it on a fresh (wiped) filesystem.

    Called on Space start. Delegates to the inherited retrieve.get_index(), which builds the index in
    memory from the corpus on first use and caches it. A wiped disk loses no durable file: the index
    is simply rebuilt. Idempotent: calling it when the index already exists is a no-op. (Alternative:
    mount a Storage Bucket with a prebuilt index and load it; the index-ready contract is the same.)
    """
    retrieve.get_index()

# Demo the contract the way a Space restart exercises it (using the inherited retrieve cache):
retrieve.set_index(None)         # simulate a fresh process after an ephemeral wipe (cache empty)
ensure_index_ready()             # rebuilds the in-memory index from the corpus
print("index ready after wipe:", retrieve.get_index() is not None)
ensure_index_ready()             # warm process: no rebuild (idempotent)
print("a grounded answer still works:", bool(retrieve.retrieve("normal resting heart rate", k=1)))
```

## Cell 12 - Markdown: Concept A take-home note (rebuild or store durably; PII)

```markdown
A couple of persistence gotchas worth knowing now. First, treat the Space disk as THROWAWAY: never
assume a file written at runtime survives a restart, because it will not (and you get no error at
write time). Rebuild derived state on start, or store it durably (a Storage Bucket / a Hub repo / an
external object store). Second, for a MEDICAL app, ephemeral-by-default is also a safety feature: a
stranger's uploaded document (potential PII) should NOT persist into shared durable storage. Keeping
per-user uploads in-process only (video 6) means they vanish on restart by design. Rebuild the public
corpus index; keep private uploads ephemeral.
```

## Cell 13 - Markdown: Concept B Beat 1 - Problem (which hardware tier?)

```markdown
## Section 2: Choosing a hardware tier

When you configure a Space, you pick a hardware tier, and there is a tempting wrong answer: reach for
a GPU "to be safe". For MedAssist that is wasted money. Ask the only question that matters: where does
inference actually run? MedAssist's LLM is a REMOTE API call (OpenAI via LiteLLM) - the model runs at
the provider, not on your Space. The only model that runs locally is the small all-MiniLM-L6-v2
embedding model used to build the FAISS index on start, which is comfortable on CPU. So MedAssist is
CPU-bound, and a GPU tier would sit idle while you pay for it. Let us see today's README frontmatter
and confirm no hardware tier is set yet.

<!-- on camera: the heavy compute is REMOTE. A GPU here is money for nothing. Size to the real work. -->
```

## Cell 14 - Code: Concept B Beat 1 - runnable naive example (NOT # None, it runs)

```python
# The README frontmatter today (before this video): it configures the Space but sets no hardware tier,
# so the Space falls back to a default. Parse the top YAML block and look for suggested_hardware.
readme_before = """---
title: MedAssist
emoji: stethoscope
sdk: gradio
sdk_version: 6.19.0
app_file: app.py
python_version: "3.12"
pinned: false
---
# MedAssist
"""
fm = yaml.safe_load(readme_before.split("---", 2)[1])
print("frontmatter keys:", list(fm))
print("suggested_hardware set?", "suggested_hardware" in fm)
# No suggested_hardware. We are leaving the tier to chance instead of stating a reasoned, right-sized
# choice. We will set it explicitly, with the reasoning, in Beat 4.
```

## Cell 15 - Markdown: Concept B Beat 2 - Diagram (sizing the tier)

```markdown
<!-- DIAGRAM: hardware_tier_choice -->

The diagram is a decision tree for picking a tier: ask where inference runs. Local model -> a GPU may
be justified (measure first); remote API call -> a CPU tier. MedAssist is the remote-API case, so the
leaf is cpu-upgrade (cpu-basic works; cpu-upgrade adds cold-start headroom for the embedding build).

[View diagram](diagrams/hardware_tier_choice.mmd)

- Diagram slug: `hardware_tier_choice.mmd`
- Diagram path: `plans/module7/video_5/diagrams/hardware_tier_choice.mmd`
- Description: a decision tree rooted at "where does inference run?". Branch A "local model on the
  Space" -> "GPU tier may be justified (t4-small, a10g, ...) - measure first". Branch B "remote API
  call" -> "CPU tier: cpu-basic or cpu-upgrade - a GPU is wasted". A box under branch B: "MedAssist:
  LLM is OpenAI via LiteLLM (remote); only a small all-MiniLM-L6-v2 embedding model runs locally to
  build the index on start" -> leaf "cpu-upgrade". Side note: valid CPU flavors (cpu-basic,
  cpu-upgrade) vs GPU flavors (t4-small, t4-medium, l4x1, a10g-small, a100-large, ...); set via README
  suggested_hardware or in Settings. Point: size the tier to the work the app actually does.
```

## Cell 16 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: pick a tier from where inference runs

Let us encode the decision in miniature, no MedAssist: a tiny function that maps "where does inference
run?" to a tier - "remote" -> a CPU tier, "local-model" -> a GPU tier (measure first). This is the
exact reasoning we will apply to MedAssist.

<!-- on camera: the decision is one question. Map remote -> CPU, local model -> GPU. -->
```

## Cell 17 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 17):
```python
# Map "where does inference run?" to a Space hardware tier, standalone (no MedAssist).
CPU_FLAVORS = ("cpu-basic", "cpu-upgrade")
GPU_FLAVORS = ("t4-small", "t4-medium", "l4x1", "a10g-small", "a100-large")

def choose_tier(inference_location: str) -> str:
    # Remote API inference is CPU-bound on the Space; a local model may justify a GPU (measure first).
    if inference_location == "remote":
        return "cpu-upgrade"   # cpu-basic works; cpu-upgrade adds cold-start headroom
    if inference_location == "local-model":
        return "t4-small"      # a starting GPU tier; right-size by measuring real load
    raise ValueError("inference_location must be 'remote' or 'local-model'")

print("remote API     ->", choose_tier("remote"))       # cpu-upgrade
print("local model    ->", choose_tier("local-model"))  # a GPU tier
print("cpu-upgrade is a CPU flavor?", choose_tier("remote") in CPU_FLAVORS)
```

## Cell 18 - Markdown: Concept B Beat 4 - app-build lead-in

```markdown
### Where this lands in MedAssist: README suggested_hardware

In the app, the decision is one frontmatter line plus the reasoning. MedAssist's inference is remote,
so we set `suggested_hardware: cpu-upgrade` in the Space `README.md` YAML block and write a "Hardware
and persistence" section explaining the choice (cpu-basic works; cpu-upgrade gives the embedding model
headroom on cold start; a GPU is wasted money) and the ephemeral-vs-durable boundary from Section 1
(disk wiped on restart, Persistent Storage gone, the index rebuilt on start via `ensure_index_ready`).
Below is the after/app `README.md` frontmatter with the line added; a test asserts the tier is a
CPU-class flavor.

<!-- on camera: one line in the frontmatter, plus the WHY. The test guards against a wasteful GPU tier. -->
```

## Cell 19 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 19; this IS the after/app README.md frontmatter delta):
```python
# The after/app Space README.md YAML frontmatter, now with the reasoned hardware tier (and the
# "Hardware and persistence" prose follows it in the real README). suggested_hardware is CPU-class
# because MedAssist's inference is a remote API call.
readme_after = """---
title: MedAssist
emoji: stethoscope
sdk: gradio
sdk_version: 6.19.0
app_file: app.py
python_version: "3.12"
suggested_hardware: cpu-upgrade
pinned: false
---
# MedAssist
"""
fm = yaml.safe_load(readme_after.split("---", 2)[1])
print("suggested_hardware:", fm["suggested_hardware"])
# The same assert the unit test makes: the tier is CPU-class (no wasted GPU for a remote-inference app).
assert fm["suggested_hardware"] in ("cpu-basic", "cpu-upgrade")
print("CPU-class tier set; a GPU would be wasted because inference is a remote call.")
```

## Cell 20 - Markdown: Concept B take-home note (right-size; measure)

```markdown
A hardware take-home: size to the work the app actually does, not to a worst-case guess. Apps whose
heavy compute is a remote API (most LLM chatbots) are CPU-bound on the host and should run on a CPU
tier; a GPU only earns its cost when a model runs ON the host (embedding or generation at scale), and
even then you should measure before upgrading. For MedAssist, cpu-upgrade over cpu-basic buys
cold-start headroom for the embedding build, nothing more. Treat the tier as a setting you revisit
with real traffic data, the same way you treat the persistence strategy.
```

## Cell 21 - Markdown: Wrap-up and bridge

```markdown
## Wrap-up: MedAssist is restart-safe and right-sized

We handled two deploy realities without touching the bot's brain. For persistence, we added
`medassist/deploy/startup.py` `ensure_index_ready()`, called on start, which rebuilds the in-memory
FAISS index from the corpus on a wiped (fresh) filesystem and is a no-op when it is already cached -
so a Space restart never leaves MedAssist without a retrieval brain (and a Storage Bucket is the
durable alternative with the same contract). For hardware, we set `suggested_hardware: cpu-upgrade`
in the Space `README.md` with the reasoning, because MedAssist's inference is a remote API call and a
GPU would be wasted money.

Production take-homes:
- The Space filesystem is ephemeral; rebuild derived state on start or store it durably (Storage
  Bucket / Hub repo / object store). Never assume a runtime file persists.
- For a medical app, ephemeral-by-default protects PII: keep stranger uploads in-process only so they
  never persist into shared durable storage.
- Size hardware to where inference runs (remote API -> CPU), and right-size with real traffic data.

Next video: the app is restart-safe and right-sized, but it is not yet safe for MANY simultaneous
users. Video 6 adds per-session `gr.State` (medassist/deploy/session.py), sensible
`Blocks.queue(...)` concurrency, and stranger-upload isolation so a stranger's upload never enters the
shared FAISS index that `ensure_index_ready()` rebuilds.
```

# VERIFICATION CHECKLIST

- [x] Video title and learning objectives clear (Cell 0)
- [x] App Delta states before/app contents and the after/app additions, by exact artifact name
      (medassist/deploy/startup.py ensure_index_ready; README.md suggested_hardware: cpu-upgrade +
      the "Hardware and persistence" section)
- [x] Colab setup: install (Cell 2) + imports + key + yaml (Cell 3), all runnable; no new library
- [x] Every concept has all 4 beats (A persistence: Cells 4-11; B hardware: Cells 13-19)
- [x] Every concept has a diagram placeholder (Concept A: ephemeral_wipe_pain +
      rebuild_on_start_contract; Concept B: hardware_tier_choice), each indexed in Context with slug,
      path, and description
- [x] Every teaching code cell is a bare `# None` in the before copy (Cells 9, 11, 17, 19); after-fill
      references provided for the solved copy
- [x] Beat 3 is an isolated demo (Cells 9, 17); Beat 4 advances MedAssist (Cells 11, 19)
- [x] Beat 4 references the prior app artifact by exact name (medassist.rag.retrieve.get_index /
      set_index / retrieve, medassist.rag.faiss_store.build_index, the Space README.md frontmatter)
- [x] app_artifact_in / app_artifact_out stated (App Delta section)
- [x] Slides outline present (6 slides, before/slides only)
- [x] Corpus referenced from repo-root assets/medical_textbooks/ by the inherited index, never copied;
      a tiny fixture corpus is used in the rebuild test
- [x] Library versions pinned to web-verified current stable (faiss-cpu>=1.9,
      sentence-transformers>=3.3, pyyaml>=6.0, litellm>=1.89); no new runtime library this video
- [x] Recording timing reasonable for one video (~31 min)
- [x] Bridges to next video in wrap-up (Video 6 per-session gr.State + queue + upload isolation)
- [x] before/app of video 5 equals after/app of video 4, byte-for-byte (recorded in Context and App
      Delta); app_artifact_in of video 5 equals app_artifact_out of video 4

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/docs/hub/en/spaces-storage - official Disk usage on Spaces: "Every Space
   comes with a small amount of disk storage. This disk space is ephemeral, meaning its content will
   be lost if your Space restarts or is stopped." Durable data is persisted by attaching Storage
   Buckets as volumes (mounted at a chosen path, read-write by default). Confirms the ephemeral-fs
   pain and the Storage Bucket alternative behind ensure_index_ready.
2. https://huggingface.co/docs/hub/en/spaces-config-reference - Spaces Configuration Reference:
   suggested_hardware is a frontmatter field whose value must be a valid hardware flavor; current CPU
   flavors are "cpu-basic" and "cpu-upgrade"; GPU flavors include t4-small, t4-medium, l4x1,
   l40sx1, a10g-small, a10g-large, a100-large, a100x4 (and more). suggested_storage still exists as a
   field but "Setting this value will not automatically assign a permanent storage to this Space".
   app_port is the Docker-only port field. Validates suggested_hardware: cpu-upgrade and the tier list.
3. https://huggingface.co/changelog/storage-buckets-for-spaces - Storage Buckets are the current
   durable-data mechanism for Spaces (the old Persistent Storage feature is retired); buckets mount
   into the container as local files at runtime. Validates "rebuild on start OR load from a Storage
   Bucket" as the two restart-safe options, and that suggested_storage is effectively ignored.
4. https://sbert.net/examples/applications/computing-embeddings/README.html - Sentence Transformers
   speeding-up-inference guidance: the PyTorch backend defaults to CPU when no device is specified;
   small models like all-MiniLM-L6-v2 run comfortably on CPU (ONNX/quantization are optional further
   speedups). Supports that MedAssist's only local model (the embedding model that builds the index on
   start) is fine on a CPU tier, so a GPU is unnecessary.
5. https://huggingface.co/pricing - Hugging Face pricing: Spaces hardware is billed per minute by
   flavor, with CPU flavors the cheapest and GPU flavors substantially more expensive (pay-as-you-go
   for the running compute). Validates the "a GPU tier is wasted money for a remote-inference app"
   framing and right-sizing to CPU.
6. https://discuss.huggingface.co/t/using-persistent-storage-on-hf-spaces - community confirmation
   that on the free tier Space storage is ephemeral and that the old persistent-storage upgrade is no
   longer accessible for new Spaces; data is wiped on restart. Reinforces the felt-pain framing and
   why derived state must be rebuilt or stored in a bucket.
7. https://www.redhat.com/en/topics/cloud-native-apps/stateful-vs-stateless - stateless-application
   discipline: stateless apps do not store state on local/persistent disk, which is what makes them
   easy to restart and scale; durable state belongs in an external store. Validates the general
   "rebuild on start / externalize durable state" pattern applied to the ephemeral Space filesystem.
