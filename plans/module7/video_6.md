# Module 7 Video 6: Handle Multiple Users and File Uploads - Build Plan

> Title (recording): "Handle Multiple Users and File Uploads"
> Slug: multiple-users-and-uploads
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

By the end of Module 7 video 5, MedAssist is a public Hugging Face Space that survives restarts. As
code, the inherited finished video-5 app exposes the Space entry point at the repo root `app.py`
(`demo = build_demo()`, `launch()`), the deploy package `medassist/deploy/` with `space_app.py`
`build_demo()` (the Gradio Blocks served on the Space), `startup.py` `ensure_index_ready()` (the
ephemeral-filesystem index rebuild from video 5), the Space `README.md` frontmatter
(`sdk: gradio`, `app_file: app.py`, `suggested_hardware: cpu-upgrade`), and the env-only key reads
in `config.get_settings()` (video 4). The bot's brain is the inherited Modules 1-6.5 package: the
two-agent chatbot reached through `medassist/app.py` `respond(message, history)`, the local upload
indexer `medassist/rag/local_upload.py` `index_upload(file_paths)` / `has_uploads()` (the
module-level `_upload_index` global from Module 3), the shared corpus retriever
`medassist/rag/retrieve.py` `get_index()` (with the cached `_index`), and the FAISS recipe
`medassist/rag/faiss_store.py` `build_index` / `search` / `_chunk`.

Module 7 deploys what Modules 1-6.5 built; it does NOT change the bot's reasoning. Video 6 is the one
deploy step that confronts a problem the laptop never had: a public Space is MANY people at once, in
ONE process. Up to now the user's uploaded file was indexed into a module-level global,
`local_upload._upload_index`. On one laptop that is fine. On a public, multi-user Space that single
global is SHARED across every visitor: one stranger's uploaded document (potential PII) would become
visible to every other user through the same retrieval tool, and a second visitor's chat could collide
with a first visitor's because nothing is scoped to a session. That is unacceptable for a medical app.

Video 6 fixes both halves WITHOUT touching the bot's brain. Per-user data moves into a `gr.State`
(session-scoped, never a module global), uploads are embedded into a PER-SESSION FAISS index held
inside that state object so a stranger's file never enters the shared corpus, and the queue is
configured with an explicit concurrency limit suited to MedAssist's I/O-bound, CPU-tier workload.

The key insight the learner leaves with: in a hosted Gradio app a module-level global is SHARED
across all users, while a `gr.State` value is private to one browser session. Anything per-user
(conversation, uploads, anything that could be PII) must live in `gr.State`, and uploads must be kept
out of any shared, durable index. The same Gradio chat window from Module 1 is unchanged; we only made
it multi-user safe.

The learner should FEEL the problem first. On camera, two browser tabs open the SAME Space: tab A
uploads a private note, then tab B (a different "user") asks about it and, with the inherited
single-user code, can SEE tab A's content through the shared upload global. That leak is the felt pain
that motivates per-session state.

**Coordination with Video 5 (hardware-and-persistence)**: Video 5 made the app restart-safe on the
ephemeral filesystem (`deploy/startup.py` `ensure_index_ready`) and set `suggested_hardware`. Module 7's
app dir began as a byte-for-byte copy of the finished Module 6.5 app and grew per video, so `before/app`
of THIS video equals video 5's `after/app` byte-for-byte. The continuity gate holds:
`app_artifact_in` of video 6 equals `app_artifact_out` of video 5 (the deploy package with
`build_demo`, `ensure_index_ready`, the env-only config, the README frontmatter). Matches DoD: video 6
"adds: per-session state + concurrency + upload isolation" on top of the video-5 app.

**Coordination with Video 7 (docker-space)**: This video hands forward a multi-user-safe `build_demo()`
and the new `medassist/deploy/session.py` module (`SessionUploads`, `new_session`,
`index_into_session`, `session_retrieve_local`, `DEFAULT_CONCURRENCY_LIMIT`). Video 7 wraps the SAME
`demo` in a `Dockerfile` (`sdk: docker`, port 7860); it does not change the session isolation. So
`app_artifact_out` of video 6 (the per-session `build_demo` + the `deploy.session` module) is part of
`app_artifact_in` of video 7.

**Key decisions:**
- **Environment**: local laptop + Google Colab for the concept notebook (installs + imports + a tiny
  in-memory Gradio demo, no server launch, no network). The Space itself is the deploy target; Bedrock
  is only the Module 7 epilogue, never here.
- **LLM**: OpenAI gpt-4o-mini, routed through LiteLLM (inherited from Module 2; `medassist.app.respond`
  drives the two-agent brain). The model is NOT called in the notebook teaching cells: the isolated
  demo uses a tiny counter / a one-line text doc, and the app-build beat builds the session store with
  embeddings run locally (no LLM, no remote call), so the concept is taught with zero token spend. The
  real two-browser leak check happens on camera in the live Space (DoD V6.5, MANUAL/LIVE).
- **Library choices**: no NEW dependency this video. It is pure Gradio session/queue wiring plus the
  inherited FAISS recipe. Gradio (web-validated current stable, June 2026; pin matches the video-2
  `requirements.txt` and the README `sdk_version`) for `gr.State` / `Blocks.queue` / `gr.File`;
  `faiss-cpu` and `sentence-transformers` (inherited from Module 3) for the per-session index;
  `dataclasses` (standard library) for `SessionUploads`. Notebook installs: `gradio`, `faiss-cpu`,
  `sentence-transformers` (all inherited).
- **Dataset / source choices**: none loaded this video. The "upload" is a couple of short inline text
  strings written in the notebook (a fake patient note), embedded locally to show the per-session index;
  no medical corpus is loaded here. The shared corpus (MedQA via the HF mirror `MedRAG/textbooks`,
  referenced from repo-root `assets/medical_textbooks/`) is named only as the thing uploads must NOT
  leak into, not loaded.
- **App artifact**: carried IN = the finished video-5 symbols [`app.py` (root) `demo` / `build_demo` /
  `launch`, `medassist/deploy/space_app.py` `build_demo`, `medassist/deploy/startup.py`
  `ensure_index_ready`, `medassist/app.py` `respond` / `handle_upload`, `medassist/rag/local_upload.py`
  `index_upload` / `has_uploads` / `_upload_index`, `medassist/rag/retrieve.py` `get_index` / `_index`,
  `medassist/rag/faiss_store.py` `build_index` / `search` / `_chunk`, `medassist/rag/embeddings.py`
  `embed`, `config.get_settings`]; produced OUT = NEW `medassist/deploy/session.py` (`SessionUploads`
  dataclass, `new_session()`, `index_into_session(session, file_paths)`,
  `session_retrieve_local(session, query, k)`, `DEFAULT_CONCURRENCY_LIMIT = 8`) and the REWRITTEN
  `medassist/deploy/space_app.py` `build_demo()` (now uses `gr.State(new_session)` for per-session
  uploads, an `upload.change` handler that calls `index_into_session`, `gr.ChatInterface(fn=respond,
  concurrency_limit=DEFAULT_CONCURRENCY_LIMIT)`, and `demo.queue(default_concurrency_limit=8)`).
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `global_vs_session_state.mmd`
  - Diagram path: `plans/module7/video_6/diagrams/global_vs_session_state.mmd`
  - Description: The felt-pain core of the video, as two side-by-side panels of the SAME Gradio process
    serving two users. LEFT panel titled "Today: a module global is SHARED" shows one box "Gradio
    process (one Space, many users)" containing a single shared cylinder "local_upload._upload_index
    (module global)"; TWO user lanes "User A (browser tab 1)" and "User B (browser tab 2)" BOTH draw
    arrows into that one cylinder, and a red arrow loops from User A's upload back out to User B labeled
    "B can retrieve A's private file (PII LEAK)". A red caption reads "one global, shared across every
    visitor: a stranger's upload becomes everyone's RAG". RIGHT panel titled "Fixed: gr.State is
    per-session" shows the same process but now User A and User B each own a SEPARATE small cylinder
    "gr.State -> SessionUploads (this session only)"; a shared cylinder "public corpus index
    (get_index)" sits to the side, untouched, with a green note "uploads never enter the shared index".
    A green caption reads "each session has its own private upload index; nothing leaks across users".
    A footnote: "the chat answer (respond) is the SAME two-agent brain in both panels; only WHERE
    uploads live changed". This is the primary teaching device of the video.
  - Diagram slug: `gr_state_lifecycle.mmd`
  - Diagram path: `plans/module7/video_6/diagrams/gr_state_lifecycle.mmd`
  - Description: The lifecycle of one `gr.State` value across a single user's turns, as a left-to-right
    flow inside one browser session. STEP 1 box "session opens -> gr.State(new_session) creates a fresh
    empty SessionUploads (index=None)" -> STEP 2 box "user uploads a file -> upload.change ->
    index_into_session(session, paths) builds a PER-SESSION FAISS index on the SessionUploads object" ->
    STEP 3 box "Gradio writes the updated session back into THIS session's gr.State" -> STEP 4 box "user
    chats -> session_retrieve_local(session, query) reads ONLY this session's index" -> STEP 5 box
    "session ends -> the gr.State and its index are dropped (nothing persisted, nothing shared)". A side
    note on STEP 1 reads "a NEW SessionUploads per browser session, never a module global". A side note
    on STEP 4 reads "the shared corpus index and the module upload global are NEVER touched". This is the
    diagram for the app-build beat: it shows how a per-session object is created, mutated, and read back.
  - Diagram slug: `concurrency_queue.mmd`
  - Diagram path: `plans/module7/video_6/diagrams/concurrency_queue.mmd`
  - Description: The second concept (concurrency), as a queue feeding workers. LEFT: several "incoming
    requests" (User A chat, User B chat, User C upload) arrive at a single box "Gradio queue". CENTER:
    the box "demo.queue(default_concurrency_limit=8)" with EIGHT worker slots drawn; a note reads
    "default is 1 (serial), far too low for a public app". RIGHT: workers run in parallel and stream
    answers back. A caption under the queue reads "MedAssist's per-turn work is dominated by remote API
    calls (LLM via LiteLLM, web search): it is I/O-bound, so a higher concurrency limit is safe and
    keeps users from waiting in line". A side note points at the ChatInterface: "the per-listener
    concurrency_limit=8 lets several chats run at once". This is the diagram for the concurrency concept.

## App Delta

What `before/app/` already contains (== video 5 `after/app/`, byte-for-byte):
- Root `app.py`: `demo = build_demo()`, `launch()` (rebuilds the index via `ensure_index_ready`,
  serves on 0.0.0.0:7860), `main`.
- `medassist/deploy/space_app.py` `build_demo()`: the video-5 Gradio Blocks. At this point its upload
  path still uses the inherited SINGLE-USER `local_upload.index_upload` (the module global), and its
  queue is either default or not yet explicitly sized for multi-user.
- `medassist/deploy/startup.py` `ensure_index_ready()` (video 5, ephemeral-fs index rebuild).
- `medassist/app.py` `respond(message, history)` (the two-agent brain), `handle_upload(file_paths)`
  (single-user, writes the shared `local_upload._upload_index` global).
- `medassist/rag/local_upload.py` `index_upload` / `has_uploads` / `reset_uploads` and the
  module-level `_upload_index` global (Module 3).
- `medassist/rag/retrieve.py` `get_index()` and the cached `_index`; `medassist/rag/faiss_store.py`
  `build_index` / `search` / `_chunk` / `Index`; `medassist/rag/embeddings.py` `embed`.
- `config.get_settings()` (env-only key reads, video 4); `README.md` frontmatter (video 3/4/5).

What `after/app/` must add this video:
- NEW `medassist/deploy/session.py`:
  - `DEFAULT_CONCURRENCY_LIMIT = 8` (module constant; sized for the cpu-upgrade tier from video 5,
    appropriate because MedAssist is I/O-bound on the remote LLM call).
  - `@dataclass SessionUploads` with `index: faiss_store.Index | None = None` and
    `names: list[str] = field(default_factory=list)` - one user's private upload index, lives only in
    that session's `gr.State`.
  - `new_session() -> SessionUploads` - the initial `gr.State` value (a fresh empty holder).
  - `index_into_session(session, file_paths) -> SessionUploads` - chunk + embed the uploaded files
    (reuse `faiss_store._chunk` and `embeddings.embed`) into a PER-SESSION `faiss.IndexFlatIP`, store it
    on the session object; the shared corpus index (`retrieve.get_index`) and the module upload global
    (`local_upload._upload_index`) are NEVER touched.
  - `session_retrieve_local(session, query, k=5) -> list[dict]` - retrieve from THIS session's index
    only (empty if nothing uploaded).
- REWRITTEN `medassist/deploy/space_app.py` `build_demo()` (builds on the video-5 `build_demo`):
  - `session_state = gr.State(session_mod.new_session)` - per-session upload store, NOT a module global.
  - `upload.change(fn=_handle_session_upload, inputs=[session_state, upload], outputs=[session_state,
    upload_status])` where `_handle_session_upload` calls `session_mod.index_into_session` and returns
    the updated session + a "private to your session" status string.
  - `gr.ChatInterface(fn=respond, concurrency_limit=session_mod.DEFAULT_CONCURRENCY_LIMIT)` - the chat is
    still the inherited `respond` (brain unchanged), now with an explicit per-listener concurrency.
  - `demo.queue(default_concurrency_limit=session_mod.DEFAULT_CONCURRENCY_LIMIT)` - explicit global
    queue concurrency for the public, multi-user Space (default of 1 is far too low).
- NEW test `tests/unit/test_deploy_session.py` (no network): two sessions keep separate state; an
  upload does not mutate the shared corpus index nor the upload global; `build_demo` holds a `gr.State`
  and enables the queue; `build_demo` does not launch a server. (DoD V6.4.)

Beat 4 references the inherited artifacts by exact name: it reuses `faiss_store._chunk`,
`embeddings.embed`, `faiss.IndexFlatIP`, and `respond`, and deliberately leaves `local_upload._upload_index`
and `retrieve.get_index` untouched. This matches DoD V6.1 (gr.State, not a module global), V6.2
(explicit `Blocks.queue` concurrency), V6.3 (uploads per session, not indexed into the shared corpus),
and V6.4 (the offline isolation smoke).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept:
- Slide 1 (hook): "Handle Multiple Users and File Uploads" - the Space is now public, so it is many
  people at once, in one process.
- Slide 2 (problem felt): two users, one shared global. A stranger's uploaded note (potential PII)
  leaking into another user's retrieval. Screenshot placeholder of two browser tabs.
- Slide 3 (concept + diagram `global_vs_session_state`): module global = SHARED across all users;
  `gr.State` = private to one session. The rule: anything per-user lives in `gr.State`.
- Slide 4 (the session store + diagram `gr_state_lifecycle`): `SessionUploads` in a `gr.State`, a
  per-session FAISS index, uploads kept out of the shared corpus index.
- Slide 5 (concurrency + diagram `concurrency_queue`): the queue default is 1; raise
  `default_concurrency_limit` because MedAssist is I/O-bound on the remote LLM call.
- Slide 6 (bridge into the build): we rewrite `build_demo` to use `gr.State` + the new
  `deploy.session` module + explicit queue concurrency, leaving `respond` (the brain) untouched.

## Deliverables

- **Before notebook (unsolved)**: `module_7/video_6/before/notebooks/multiple_users_and_uploads.ipynb`
- **After notebook (solved)**:    `module_7/video_6/after/notebooks/multiple_users_and_uploads.ipynb`
- **Before app (full copy)**:     `module_7/video_6/before/app/`  (== video 5 after/app, byte-for-byte)
- **After app (full copy)**:      `module_7/video_6/after/app/`
- **Before slides (HTML deck)**:  `module_7/video_6/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (installs + imports) | 3 min | Code (runnable) |
| Section 1: Concept 1 - Global vs Session State (the leak) | 12 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept 2 - Queue Concurrency for a Public Space | 8 min | Problem + Diagram + 2 live-fill cells |
| Section 3: App build (after/app delta: deploy.session + build_demo) | 10 min | Live app code (the App Delta) |
| Section 4: Wrap-up and bridge to the Docker Space | 2 min | Markdown |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# Handle Multiple Users and File Uploads (Module 7, Video 6)

MedAssist is now a public Hugging Face Space, which means MANY people use it at once, inside ONE
process. This notebook explains the two things that breaks: a module-level global is SHARED across
every visitor (one stranger's uploaded file could leak to everyone), and the queue defaults to serving
one request at a time. We will see the leak, learn the rule (`gr.State` is per session, a global is
shared), and add per-session uploads plus an explicit queue concurrency to MedAssist - without touching
the bot's brain.

Learning objectives:
- Explain why a module-level global is shared across all users in a hosted Gradio app.
- Use `gr.State` to keep per-user data (uploads, conversation) private to one browser session.
- Keep stranger uploads out of the shared corpus index so a public app cannot leak one user's PII.
- Configure `Blocks.queue(default_concurrency_limit=...)` for an I/O-bound, multi-user Space.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment Setup

We only need Gradio (for `gr.State`, `gr.File`, and the queue) and the inherited retrieval pieces
(`faiss-cpu`, `sentence-transformers`) to build a tiny per-session index. No LLM call is made in this
notebook: the chat brain (`respond`) is unchanged and lives in the MedAssist package; here we focus on
WHERE per-user data lives. These cells are fully runnable.
```

## Cell 2 - Code: Installs

```python
!pip install -q gradio faiss-cpu sentence-transformers
```

## Cell 3 - Code: Imports + a tiny local embedder (no network, no key)

```python
# Runnable setup. No OpenAI key is needed in THIS notebook: we are teaching session isolation, not the
# LLM. The chat answer in the real app is the inherited medassist.app.respond (the two-agent brain),
# unchanged. Here we use a small local sentence-transformers model only to build a per-session index.
import gradio as gr
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

_embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed(texts):
    """Local embeddings, L2-normalized so an inner-product FAISS index gives cosine similarity."""
    vecs = _embedder.encode(list(texts), normalize_embeddings=True)
    return np.asarray(vecs, dtype="float32")

print("gradio:", gr.__version__)
```

## Cell 4 - Markdown: Concept 1 (Beat 1) - Problem: a module global is shared across users

```markdown
## Concept 1: A Module-Level Global Is Shared Across ALL Users

On one laptop, keeping the user's uploaded file in a module-level variable is fine - there is only one
user. But a public Space runs ONE Python process for EVERY visitor. A module-level global is created
once and shared by all of them. If MedAssist stored a user's uploaded note (potential PII) in such a
global, the next visitor's retrieval tool would read the SAME global and could surface a stranger's
private file. Let us reproduce that leak in miniature.

<!-- on camera: I will keep an "upload" in a plain module-level variable, then show that a SECOND
"user" sees the first user's data through that same shared variable. That is the bug a public Space
turns from harmless into a privacy incident. -->
```

## Cell 5 - Code (runnable naive): the shared-global leak

```python
# A deliberately BROKEN, single-global "upload store" - the shape the single-user app used. This RUNS
# and shows the leak: two users share one variable, so user B sees user A's private note.
_shared_upload = {"text": None}   # module-level global == shared across all users in one process

def user_uploads(note):
    _shared_upload["text"] = note          # whoever uploads last overwrites the one shared slot

def user_retrieves():
    return _shared_upload["text"]           # ANY user reads the same global

user_uploads("User A private note: BP 120/80, diagnosis X")   # user A uploads
print("User B sees:", user_retrieves())     # user B (different person!) reads A's private note -> LEAK
```

## Cell 6 - Markdown: Concept 1 (Beat 2) - Diagram

```markdown
<!-- DIAGRAM: global_vs_session_state -->

The diagram contrasts one shared module global (every user writes/reads the same store, so uploads
leak across users) with per-session `gr.State` (each browser session owns a private store, and the
shared corpus index is never touched). [View diagram](diagrams/global_vs_session_state.mmd)
```

## Cell 7 - Markdown: Concept 1 (Beat 3) - Isolated demo lead-in

```markdown
### Isolated demo: gr.State is private to one session

`gr.State` is Gradio's per-session store. A function reads the current session's value as an input and
returns the new value as an output; Gradio writes it back into THAT session's state only. Two browser
sessions get two independent values - no global, no leak. Let us build the smallest possible counter
that proves each session counts on its own.

<!-- on camera: fill the gr.State counter. The point is mechanical: state goes IN as a function input
and comes OUT as a function output, scoped per session by Gradio. -->
```

## Cell 8 - Code (isolated demo, bare # None): a per-session counter

```python
# Isolated demo (NOT the app): a per-session counter using gr.State. Each browser session has its own
# count; opening a second tab starts again at 0. Fill the teaching lines.
with gr.Blocks() as counter_demo:
    # None
    # None
    # None
    # None
counter_demo  # (do not launch here; on the Space this would be demo.launch())
```

## Cell 9 - Markdown: Concept 1 (Beat 4) - App-build lead-in

```markdown
### Add it to MedAssist: a per-session upload store

Now we apply the rule to the real app. MedAssist's uploads must live in a `gr.State`, not in
`local_upload._upload_index` (the shared module global). We add `medassist/deploy/session.py` with a
`SessionUploads` dataclass holding a PER-SESSION FAISS index, and `index_into_session` /
`session_retrieve_local` that read and write ONLY that session's object. Crucially, this reuses the
inherited `faiss_store._chunk` and `embeddings.embed` recipe and NEVER touches the shared corpus index
(`retrieve.get_index`) or the upload global (`local_upload._upload_index`).

<!-- on camera: build SessionUploads + index_into_session + session_retrieve_local. Stress that the
shared index is untouched: a stranger's upload can never become part of everyone's RAG. -->
```

## Cell 10 - Code (app build, bare # None): the per-session upload store

```python
# App build: the per-session upload store that medassist/deploy/session.py provides. Uploads go into a
# private per-session FAISS index; the shared corpus index and the upload global are never touched.
from dataclasses import dataclass, field

@dataclass
class SessionUploads:
    # None
    # None

def new_session():
    # None

def index_into_session(session, file_texts):
    # None
    # None
    # None
    # None

def session_retrieve_local(session, query, k=3):
    # None
    # None
```

## Cell 11 - Code (runnable check): two sessions stay isolated

```python
# Quick check (runs): a note indexed in session A is retrievable in A but NOT in session B. This is the
# isolation the offline test (V6.4) asserts in the app.
a = new_session()
b = new_session()
index_into_session(a, ["Alice private note: blood pressure 120 over 80"])
print("A retrieves:", session_retrieve_local(a, "blood pressure"))
print("B retrieves:", session_retrieve_local(b, "blood pressure"))  # expect [] - B cannot see A
```

## Cell 12 - Markdown: Concept 2 (Beat 1) - Problem: the queue serves one at a time

```markdown
## Concept 2: A Public Space Needs Real Concurrency

Per-user state stops data leaks, but a public Space also gets many requests AT THE SAME TIME. Gradio's
built-in queue defaults to a concurrency limit of 1: it serves one request, then the next, then the
next. For MedAssist, whose per-turn work is dominated by a remote LLM call (it is I/O-bound, not
CPU-bound), serving one user at a time means everyone else waits in line for no good reason.

<!-- on camera: show that with the default queue, a second user's request only starts after the first
finishes. For an I/O-bound app this is pure waiting; we can safely run several at once. -->
```

## Cell 13 - Markdown: Concept 2 (Beat 2) - Diagram

```markdown
<!-- DIAGRAM: concurrency_queue -->

The diagram shows incoming requests hitting one Gradio queue, the default limit of 1 forcing them
serial, and an explicit `default_concurrency_limit=8` opening eight worker slots so an I/O-bound app
serves many users at once. [View diagram](diagrams/concurrency_queue.mmd)
```

## Cell 14 - Markdown: Concept 2 (Beat 3) - Isolated demo lead-in

```markdown
### Isolated demo: set the queue concurrency on a tiny Blocks

`Blocks.queue(default_concurrency_limit=N)` sets the global cap on simultaneous event handlers, and
each event listener can override it with its own `concurrency_limit`. We set both on a throwaway demo
so the mechanic is clear before we touch the app.

<!-- on camera: fill demo.queue(...) and a per-listener concurrency_limit. The values matter less than
seeing WHERE they go. -->
```

## Cell 15 - Code (isolated demo, bare # None): queue concurrency

```python
# Isolated demo (NOT the app): configure queue concurrency on a tiny Blocks. Fill the teaching lines.
def _slow_echo(x):
    return x

with gr.Blocks() as queue_demo:
    inp = gr.Textbox()
    out = gr.Textbox()
    # None
    # None
queue_demo  # (no launch here)
```

## Cell 16 - Markdown: Concept 2 (Beat 4) - App-build lead-in

```markdown
### Add it to MedAssist: rewrite build_demo for multi-user safety

Finally we rewrite `medassist/deploy/space_app.py` `build_demo()` so the deployed app is multi-user
safe. It (1) creates a `gr.State(new_session)` per session, (2) wires the file upload through a handler
that calls `index_into_session` (per session only), (3) keeps the chat as the inherited
`respond` (the brain is unchanged) with an explicit `concurrency_limit`, and (4) calls
`demo.queue(default_concurrency_limit=DEFAULT_CONCURRENCY_LIMIT)`. Nothing in the bot's reasoning
changes; only WHERE per-user data lives and HOW many requests run at once.

<!-- on camera: build the multi-user build_demo. Point at gr.State(new_session), the upload.change
handler, the inherited respond in ChatInterface, and demo.queue(...). Stress: respond is reused by
exact name, the brain is untouched. -->
```

## Cell 17 - Code (app build, bare # None): the multi-user build_demo

```python
# App build: the multi-user-safe build_demo from medassist/deploy/space_app.py. Per-session gr.State,
# per-session upload handler, inherited respond for the chat, explicit queue concurrency. Fill the
# teaching lines (respond and the session functions are imported from the package in the real app).
DEFAULT_CONCURRENCY_LIMIT = 8

def _handle_session_upload(session, file_texts):
    # None
    # None
    # None

def build_demo():
    with gr.Blocks(title="MedAssist") as demo:
        # None
        # None
        # None
        # None
        # None
    # None
    return demo
```

## Cell 18 - Markdown: Wrap-up and bridge to the next video

```markdown
## Wrap-up

We made the hosted MedAssist multi-user safe without changing its brain:
- per-user uploads now live in a `gr.State` (`SessionUploads`), private to one browser session;
- a stranger's upload is indexed into a PER-SESSION FAISS index and never enters the shared corpus
  index (`retrieve.get_index`) or the module upload global (`local_upload._upload_index`);
- the queue has an explicit `default_concurrency_limit=8`, sized for this I/O-bound, CPU-tier app.

The chat answer is still the inherited `respond` - the same two-agent brain behind the same Gradio
window from Module 1.

Next video: when the managed Gradio runtime is too limiting (custom system packages, a specific server
setup), we wrap this SAME app in a `Dockerfile` and run it as a Docker Space on port 7860 - the
escape hatch for full control.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`deploy/session.py` SessionUploads/new_session/index_into_session/session_retrieve_local,
      rewritten `space_app.build_demo`, reusing `faiss_store._chunk`, `embeddings.embed`, `respond`)
- [ ] Colab setup: install + imports + local embedder, all runnable (Cells 2-3; no OpenAI key needed)
- [ ] Concept 1 (global vs session state) has all 4 beats (problem Cell 4-5, diagram Cell 6, isolated
      `# None` Cell 8, app-build `# None` Cell 10)
- [ ] Concept 2 (queue concurrency) has all 4 beats (problem Cell 12, diagram Cell 13, isolated
      `# None` Cell 15, app-build `# None` Cell 17)
- [ ] Every concept has a diagram placeholder (global_vs_session_state, concurrency_queue;
      gr_state_lifecycle indexed for the app-build beat)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 15, 17); the naive leak (Cell 5) and
      the isolation check (Cell 11) are runnable, not `# None`
- [ ] Beat 3 cells are isolated demos (counter, queue) that do not depend on the MedAssist package
- [ ] Beat 4 cells advance MedAssist and reference prior artifacts by exact name (respond,
      faiss_store._chunk, embeddings.embed, and deliberately NOT touching local_upload._upload_index /
      retrieve.get_index)
- [ ] app_artifact_in / app_artifact_out stated in the App Delta section
- [ ] before/app == video 5 after/app recorded (byte-for-byte continuity)
- [ ] Slides outline present (6 slides, one group per concept + bridge)
- [ ] No dataset loaded; the "upload" is inline text (no external URL needed this video)
- [ ] Gradio / faiss-cpu / sentence-transformers pins match the inherited stack (web-verified current)
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to video 7 (Docker Space) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://www.gradio.app/guides/state-in-blocks - Gradio Blocks has two kinds of state: GLOBAL state
   (a variable outside the function, SHARED across all users and all sessions) and SESSION state
   (`gr.State`, scoped to one user session). This is the exact distinction the video teaches: a module
   global leaks across Space users; `gr.State` does not.
2. https://www.gradio.app/guides/interface-state - confirms the two approaches (global vs session
   state) and that a `gr.State` value is read as a function input and returned as an output, written
   back per session by Gradio - the mechanic in the isolated counter demo (Beat 3, Cell 8).
3. https://www.gradio.app/guides/queuing - every Gradio app has a built-in queue that scales to many
   concurrent users; `default_concurrency_limit` sets the global cap and each event listener may
   override with its own `concurrency_limit`. Justifies `demo.queue(default_concurrency_limit=8)` plus
   the per-listener `concurrency_limit=8` in build_demo.
4. https://www.gradio.app/guides/setting-up-a-demo-for-maximum-performance - for an app whose work is
   dominated by external/API calls (I/O-bound), a higher concurrency limit is appropriate because the
   process spends most of its time waiting; this is why MedAssist (LLM via LiteLLM, web search) safely
   raises the limit above the default of 1.
5. https://www.gradio.app/guides/environment-variables - Gradio saves uploaded files into a temporary
   cache directory (configurable via GRADIO_TEMP_DIR) and supports cache cleanup (delete_cache); this
   grounds the take-home that an upload is transient and must be handled per session, not written into
   any shared, durable index.
6. https://github.com/gradio-app/gradio/issues/5349 - community confirmation that GLOBAL state is just
   a module-level variable shared by all users while SESSION state requires `gr.State`, reinforcing the
   felt-pain framing that the inherited single-global upload store leaks on a multi-user Space.
