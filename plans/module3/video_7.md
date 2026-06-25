# Module 3 Video 7: Compare Local RAG vs Remote RAG - Build Plan

sub_folders: [app, notebooks, slides]
slug: local-vs-remote

## Context

At the start of this video MedAssist already has TWO retrieval homes. From video 4 the agent grounds
its answers in a local FAISS index over the public corpus through `medassist/rag/retrieve.py`
`retrieve(query, k)`. From video 5 the same public corpus can also live in a managed remote store,
reached through `medassist/rag/remote.py` `remote_retrieve(query, k)` (Pinecone + Haystack), with
`config` (`MEDASSIST_RETRIEVAL`) selecting which one answers public-corpus questions via
`retrieve.public_retrieve`. From video 6 a third path exists for private files: `rag/local_upload.py`
`retrieve_local(query, k)` indexes a patient's uploaded files in a LOCAL-only FAISS index that never
leaves the machine. So the learner now has both a local retriever and a remote retriever wired into
the same app, but no clear sense of WHEN to reach for each.

This video adds the comparison harness that makes the trade-off explicit. The key insight the learner
leaves with: local and remote retrieval return the SAME kind of answer (same embedding model, same
result shape), so the choice is not about quality, it is about latency, cost, scale, and above all
data privacy. The rule of thumb falls out of the table: private, small, or offline data stays LOCAL
(FAISS); a large, shared, always-on PUBLIC corpus belongs REMOTE (Pinecone). Uploaded patient files
are always local. This is the moment the public-vs-PII line drawn back in video 5 becomes a decision
the learner can defend.

**Coordination with Video 6**: `before/app/` of this video is byte-for-byte equal to video 6's
`after/app/`. That state is: `medassist/rag/retrieve.py` `retrieve`/`public_retrieve` (local FAISS,
cached, with `set_index`); `medassist/rag/remote.py` `remote_retrieve` (Pinecone + Haystack query
pipeline); `medassist/rag/local_upload.py` `index_upload`/`retrieve_local`/`has_uploads`;
`medassist/rag/faiss_store.py` `build_index`/`search`; `medassist/rag/embeddings.py` `embed`/
`EMBED_MODEL_ID`; the agent in `medassist/agent/graph.py` carrying both retrieve tools; `app.py` with
the upload widget. This video ADDS a new comparison module that CALLS the two existing retrievers; it
changes none of them. `app_artifact_in` of this video equals `app_artifact_out` of video 6.

**Coordination with Video 8**: this video hands forward `medassist/rag/compare.py` with
`compare_sources(query, k)`, `COMPARISON_AXES`, and `RULE_OF_THUMB`. Video 8 (deepeval-eval) is the
first AUTOMATED-test video: it scores the RAG with DeepEval metrics over a fixture question set. It
does not touch `compare.py`; it adds `rag/eval.py` `run_eval`. The comparison harness from this video
is a manual/teaching tool, not part of the eval pipeline.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` via LiteLLM (inherited; not exercised in this video's notebook, which
  is about retrieval latency, not generation).
- **Library choices**: this video adds NO new library. It uses Python's `time.perf_counter` (stdlib)
  to measure per-call latency, wrapping the two existing retrievers. The notebook MOCKS both
  retrievers with tiny fakes so the comparison is deterministic and needs no live Pinecone, no
  network, and no model download. The real retrievers it stands in for are sentence-transformers
  `all-MiniLM-L6-v2` (384-dim) + FAISS `IndexFlatIP` (local) and pinecone-haystack 6.2.0 /
  haystack-ai 2.30.2 (remote), both validated in the Module 3 DoD.
- **Dataset / source choices**: none new. The notebook uses a couple of hand-written fixture passages
  so the focus stays on the timing and the trade-off table, not the corpus.
- **App artifact**: carried IN = `rag/retrieve.py` `retrieve`, `rag/remote.py` `remote_retrieve`,
  `rag/local_upload.py` `retrieve_local` (the two retrieval homes plus the private-upload path).
  Produced OUT = `rag/compare.py` `compare_sources(query, k) -> dict` plus `COMPARISON_AXES` and
  `RULE_OF_THUMB` (the trade-off table and the one-line guidance).
- **Diagram index**:
  - Concept A (local vs remote: same answer, different trade-offs, and the decision rule):
    - Diagram slug: `local-vs-remote.mmd`
    - Diagram path: `plans/module3/video_7/diagrams/local-vs-remote.mmd`
    - Description: A side-by-side decision diagram. CENTER: one query, `compare_sources(query)`. LEFT
      lane LOCAL (FAISS `retrieve`): in-process, no network, free compute, limited to one machine's
      RAM, rebuilt each start, data never leaves the machine. RIGHT lane REMOTE (Pinecone
      `remote_retrieve`): network round trip per query, managed serverless billing per query and
      storage, scales to a large shared always-on corpus, data lives in the managed store. Both lanes
      use the SAME 384-dim `all-MiniLM-L6-v2` model so quality matches; the differing axes are
      latency, cost, scale, privacy. BOTTOM: a decision gate (the rule of thumb) - "Private / small /
      offline / PII -> LOCAL; large / shared / always-on / public -> REMOTE", with a callout that
      uploaded patient files are always local.
  - Concept B (privacy is the deciding axis: route by data type, PII stays local):
    - Diagram slug: `privacy-gate.mmd`
    - Diagram path: `plans/module3/video_7/diagrams/privacy-gate.mmd`
    - Description: A routing decision gate. INPUT splits on data type. PUBLIC corpus query -> a
      sub-gate choosing LOCAL (FAISS `retrieve`) or REMOTE (Pinecone `remote_retrieve`) on
      latency/cost/scale. PRIVATE upload (PII) -> exactly ONE path, the LOCAL upload index
      (`retrieve_local`), with the remote branch blocked. A callout: the comparison axes from Concept A
      only apply to the public branch; for private data the privacy axis is absolute.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/rag/retrieve.py`: `retrieve(query, k)` over the cached local FAISS index, plus
  `public_retrieve` (config-routed) and `set_index`/`get_index`.
- `medassist/rag/remote.py`: `remote_retrieve(query, k)` via the Pinecone + Haystack query pipeline,
  plus the store/pipeline builders.
- `medassist/rag/local_upload.py`: `index_upload`, `retrieve_local(query, k)`, `has_uploads`,
  `reset_uploads` (the private, local-only upload index).
- `medassist/rag/faiss_store.py` (`build_index`/`search`), `medassist/rag/embeddings.py`
  (`embed`/`cosine_sim`/`EMBED_MODEL_ID`).
- `medassist/agent/graph.py` carrying both the public `retrieve` tool and the private `retrieve_local`
  tool; `app.py` with the Gradio upload widget; `medassist/config.py` selecting the retrieval source.

What `after/app/` must add this video (the delta over `before/app/`):
- A new file `medassist/rag/compare.py` exposing:
  - `_timed(fn, query, k) -> (results, elapsed_ms)`: runs a retriever inside a `time.perf_counter`
    window and returns its results alongside the measured latency in milliseconds
    (`(time.perf_counter() - start) * 1000.0`).
  - `compare_sources(query, k=5) -> dict`: calls `retrieve_mod.retrieve` (LOCAL) and
    `remote.remote_retrieve` (REMOTE) on the SAME query through `_timed`, and returns a dict with
    `"query"`, `"local"` ({"passages", "latency_ms"}), `"remote"` ({"passages", "latency_ms"}),
    `"axes"` (the fixed trade-off table), and `"rule_of_thumb"`.
  - `COMPARISON_AXES`: the fixed teaching table mapping each of `latency`, `cost`, `scale`, `privacy`,
    `quality` to a `{"local": ..., "remote": ...}` description.
  - `RULE_OF_THUMB`: the one-line guidance ("Private, small, or offline data stays LOCAL (FAISS); a
    large, shared, always-on public corpus belongs REMOTE (Pinecone). Uploaded patient files are
    always local.").
- `compare.py` imports `from medassist.rag import remote` and `from medassist.rag import retrieve as
  retrieve_mod` and CALLS them; it does not reimplement retrieval. None of the prior modules change.
  `after/app/` stays a FULL runnable copy.

These map to the DoD V-rows for video 7:
- V7.1: `rag/compare.py` `compare_sources(query) -> dict` returns both answers (each with a measured
  `latency_ms`) plus the per-axis comparison (latency, cost, scale, privacy, quality) and a rule of
  thumb.
- V7.2: test (both retrievers mocked) confirms the comparison dict has both sources and all axes
  (`tests/unit/test_rag_compare.py`).
- V7.3: manual Gradio check (on camera): a compare view shows the same question answered from local vs
  remote side by side. (Wiring is the `compare_sources` surface; the side-by-side view is presented
  on camera.)

before/app == video 6 after/app byte-for-byte; `app_artifact_in` (this video) == `app_artifact_out`
(video 6). The new `compare.py` builds strictly on top of the existing `retrieve`, `remote_retrieve`,
and `retrieve_local`.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Local RAG vs Remote RAG (the trade-off table):
- Slide 1: "We built two retrieval homes. Which one do we use?" - the hook. The agent has a local
  FAISS retriever and a remote Pinecone retriever, but no rule for choosing.
- Slide 2: The problem felt - both return good answers from the SAME embedding model, so "which is
  better" is the wrong question. Picking by gut leads to either a laptop index that cannot scale or a
  cloud store holding data that should never have left the machine.
- Slide 3: The concept + diagram - run the SAME query through both, measure each, and lay the
  trade-offs side by side across latency, cost, scale, privacy, quality. Presents `local-vs-remote.mmd`.
- Slide 4: Bridge into the build - we add `rag/compare.py` `compare_sources` to run the head-to-head
  and emit the rule of thumb.

Group 2 - Privacy is the deciding axis (data residency):
- Slide 5: "One axis you cannot trade away" - the hook. Latency, cost, and scale are knobs; privacy is
  not.
- Slide 6: The problem felt - a patient's uploaded file is PII; routing it remote to "scale better"
  copies it off the machine. No latency win is worth a PII leak.
- Slide 7: The concept + diagram - route by what the data IS. Public material may go local or remote;
  private uploads have one home, the local index. Presents `privacy-gate.mmd`.
- Slide 8: Bridge into the build - `compare_sources` compares only the public retrievers and never
  touches `retrieve_local`, so the harness cannot send a private upload remote; then we see the same
  question answered both ways in Gradio.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_7/before/notebooks/local-vs-remote.ipynb`
- **After notebook (solved)**:    `module_3/video_7/after/notebooks/local-vs-remote.ipynb`
- **Before app (full copy)**:     `module_3/video_7/before/app/`  (== video 6 after/app)
- **After app (full copy)**:      `module_3/video_7/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_7/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (imports, fake retrievers) | 3 min | Code (runnable) |
| Section 1: Concept A - local vs remote trade-off (problem + diagram + 2 live-fill cells) | 14 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - privacy is the deciding axis (problem + diagram + 2 live-fill cells) | 13 min | Problem + Diagram + 2 `# None` |
| Section 3: Wrap-up, rule of thumb, take-homes | 4 min | Bridge |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The notebook is `local-vs-remote.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the before
and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills
each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is
preceded by a short markdown lead-in and an HTML-comment narration cue. To teach the trade-off without
a live Pinecone or a model download, the notebook uses two tiny fake retrievers (one fast/local, one
with an artificial network delay/remote) so the timing and the decision table are the focus.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Compare Local RAG vs Remote RAG 🩺

We now have two retrieval homes for the public corpus: a LOCAL FAISS index (fast, in-process, private)
and a REMOTE Pinecone store (managed, scalable, shared). Both use the same embedding model, so both
return good answers. The real question is not "which is better" but "which do I reach for, and when".

What we cover:
1. Run the SAME query through both retrievers, time each, and lay the trade-offs side by side across
   latency, cost, scale, privacy, and quality.
2. Build `rag/compare.py` `compare_sources`, which returns both answers with measured latency plus the
   per-axis table and a one-line rule of thumb. Private and PII stays local; large shared public goes
   remote.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

This notebook is about CHOOSING between retrievers, not about running a live store, so we mock both
retrievers with tiny fakes: a fast local one and a remote one with a small artificial network delay.
In MedAssist the local fake stands in for `rag/retrieve.py` `retrieve` (FAISS) and the remote fake
stands in for `rag/remote.py` `remote_retrieve` (Pinecone + Haystack). We only need the standard
library here, `time`, to measure latency.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
# Nothing to install for this notebook: the comparison uses only the standard library (time).
# In the real app the retrievers it compares need faiss-cpu, sentence-transformers, and
# pinecone-haystack, all installed in earlier videos.
print("No extra installs needed for the comparison notebook.")
```

## Cell 3 - Code: Imports (RUNNABLE in before and after)

```python
import time

# We compare retrieval SPEED and trade-offs, so the only tool we need is a high-resolution timer.
# time.perf_counter is the right choice for short, millisecond-scale measurements.
print("Ready. Using time.perf_counter for latency.")
```

## Cell 4 - Code: Fake local and remote retrievers (RUNNABLE in before and after)

```python
# Two tiny fakes so the comparison is deterministic with no live store and no model download.
# Each returns the same result shape MedAssist uses everywhere: {"source", "text", "score"}.

def fake_local_retrieve(query, k=5):
    # Local FAISS: in-process, no network. Returns instantly.
    return [{"source": "Cardiology_Tiny", "text": "Normal resting heart rate is 60 to 100 bpm.", "score": 0.91}][:k]

def fake_remote_retrieve(query, k=5):
    # Remote Pinecone: a network round trip. We simulate a small delay so the latency gap is visible.
    time.sleep(0.05)
    return [{"source": "public", "text": "Tachycardia is a heart rate above 100 bpm.", "score": 0.88}][:k]
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (two homes, no rule)

```markdown
## Section 1 - Local vs Remote: which do we reach for?

MedAssist can answer a public-corpus question from a LOCAL FAISS index or from a REMOTE Pinecone
store. Both use the same 384-dim embedding model, so both come back with a sensible passage. That is
exactly the trap: because the answers look equally good, it is tempting to pick by gut. Watch both
retrievers answer the same question and notice the answers are comparable, so quality is not the axis
that decides.

<!-- on camera: call both fakes on the same query, show both return a reasonable passage, and say out loud that "which is better" is the wrong question. -->
```

## Cell 6 - Code: Concept A Beat 1 - both answer, both look fine (RUNNABLE, not # None)

```python
query = "what is a normal heart rate"
print("LOCAL  ->", fake_local_retrieve(query))
print("REMOTE ->", fake_remote_retrieve(query))
print("\nBoth return a sensible passage. Quality is not what separates them.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (the trade-off and the decision rule)

```markdown
So if not quality, what separates them? Run the same query through both and the differences show up on
four axes: latency (local is in-process, remote pays a network round trip), cost (local is free
compute, remote bills per query and storage), scale (local is capped by one machine's RAM and rebuilt
each start, remote scales to a large shared always-on corpus), and privacy (local data never leaves
the machine, remote data lives in the managed store). The decision rule falls out of the table.

<!-- DIAGRAM: see local-vs-remote.mmd. Walk the LOCAL lane and the REMOTE lane across the axes, then land on the decision gate (private/PII -> local; large/shared/public -> remote). -->

[View diagram](video_7/diagrams/local-vs-remote.mmd)
```

- Diagram slug: `local-vs-remote.mmd`
- Diagram path: `plans/module3/video_7/diagrams/local-vs-remote.mmd`
- Description: A side-by-side decision diagram. CENTER: one query, `compare_sources(query)`. LEFT lane
  LOCAL (FAISS `retrieve`): in-process, no network, free compute, limited to one machine's RAM,
  rebuilt each start, data never leaves the machine. RIGHT lane REMOTE (Pinecone `remote_retrieve`):
  network round trip per query, managed serverless billing per query and storage, scales to a large
  shared always-on corpus, data lives in the managed store. Both lanes use the SAME 384-dim
  all-MiniLM-L6-v2 model so quality matches; the differing axes are latency, cost, scale, privacy.
  BOTTOM: a decision gate (the rule of thumb) - "Private / small / offline / PII -> LOCAL; large /
  shared / always-on / public -> REMOTE", with a callout that uploaded patient files are always local.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in (time one query through both)

```markdown
Let us measure the latency axis directly. We write a tiny helper that runs a retriever inside a timer
and returns both its results and the elapsed milliseconds, then run the SAME query through the local
and the remote fake and compare. This is the isolated mechanic, no MedAssist app yet.

<!-- on camera: fill this live. Wrap each call in time.perf_counter, convert the delta to ms, and print both latencies so the gap is obvious. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def timed(fn, query, k=5):
    start = time.perf_counter()
    results = fn(query, k=k)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return results, elapsed_ms

local_results, local_ms = timed(fake_local_retrieve, query)
remote_results, remote_ms = timed(fake_remote_retrieve, query)
print(f"LOCAL  latency: {local_ms:.1f} ms")
print(f"REMOTE latency: {remote_ms:.1f} ms")
print("Same query, same answer shape, very different latency.")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (rag/compare.py compare_sources)

```markdown
Now the real thing in MedAssist. We add `medassist/rag/compare.py`. It reuses the two retrievers we
already built, `rag/retrieve.py` `retrieve` (LOCAL) and `rag/remote.py` `remote_retrieve` (REMOTE),
times each on the same query, and returns a single dict: both answers with their measured latency, the
fixed trade-off table (`COMPARISON_AXES`), and the one-line `RULE_OF_THUMB`. It calls the existing
retrievers; it does not reimplement retrieval.

<!-- on camera: this is the after/app compare.py. Point out it imports retrieve and remote, reuses the timed helper, and that the axes table and rule of thumb are fixed teaching constants. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app rag/compare.py core):

```python
from medassist.rag import remote
from medassist.rag import retrieve as retrieve_mod

COMPARISON_AXES = {
    "latency": {"local": "fast, in-process, no network round trip",
                "remote": "network round trip per query (region-dependent)"},
    "cost":    {"local": "free compute on the user's machine",
                "remote": "managed serverless billing per query and storage"},
    "scale":   {"local": "limited by one machine's RAM; rebuilt each start",
                "remote": "scales to large shared corpora, always on"},
    "privacy": {"local": "data never leaves the machine (fits PII / uploads)",
                "remote": "data lives in the managed store (public corpus only)"},
    "quality": {"local": "same embedding model; quality matches for the indexed set",
                "remote": "same embedding model; quality matches at larger scale"},
}

RULE_OF_THUMB = (
    "Private, small, or offline data stays LOCAL (FAISS); a large, shared, always-on public corpus "
    "belongs REMOTE (Pinecone). Uploaded patient files are always local."
)

def _timed(fn, query, k):
    start = time.perf_counter()
    results = fn(query, k=k)
    return results, (time.perf_counter() - start) * 1000.0

def compare_sources(query, k=5):
    local_passages, local_ms = _timed(retrieve_mod.retrieve, query, k)
    remote_passages, remote_ms = _timed(remote.remote_retrieve, query, k)
    return {
        "query": query,
        "local": {"passages": local_passages, "latency_ms": local_ms},
        "remote": {"passages": remote_passages, "latency_ms": remote_ms},
        "axes": COMPARISON_AXES,
        "rule_of_thumb": RULE_OF_THUMB,
    }
```

## Cell 12 - Markdown: See the comparison dict (lead-in)

```markdown
With `compare_sources` written, calling it on a question gives the whole picture in one object: both
answers, both latencies, the per-axis table, and the rule of thumb. In the notebook we run it against
the two FAKE retrievers so it returns deterministically; in the app it runs against the real `retrieve`
and `remote_retrieve`.
```

## Cell 13 - Code: Run compare_sources with the fakes (RUNNABLE, not # None)

```python
# Mirror compare_sources here with the fakes so the notebook runs with no live store.
def compare_sources_demo(query, k=5):
    lp, lms = timed(fake_local_retrieve, query, k)
    rp, rms = timed(fake_remote_retrieve, query, k)
    axes = {
        "latency": {"local": "in-process, no network", "remote": "network round trip per query"},
        "cost":    {"local": "free local compute", "remote": "billed per query and storage"},
        "scale":   {"local": "one machine's RAM, rebuilt each start", "remote": "large shared, always on"},
        "privacy": {"local": "never leaves the machine (PII)", "remote": "lives in the managed store (public)"},
        "quality": {"local": "same model, matches", "remote": "same model, matches at scale"},
    }
    rule = ("Private, small, or offline data stays LOCAL; a large, shared, always-on public corpus "
            "belongs REMOTE. Uploaded patient files are always local.")
    return {"query": query, "local": {"passages": lp, "latency_ms": lms},
            "remote": {"passages": rp, "latency_ms": rms}, "axes": axes, "rule_of_thumb": rule}

out = compare_sources_demo(query)
print(f"LOCAL  {out['local']['latency_ms']:.1f} ms ->", out["local"]["passages"][0]["text"])
print(f"REMOTE {out['remote']['latency_ms']:.1f} ms ->", out["remote"]["passages"][0]["text"])
for axis, vals in out["axes"].items():
    print(f"  {axis:8} | local: {vals['local']:36} | remote: {vals['remote']}")
print("\nRule of thumb:", out["rule_of_thumb"])
```

## Cell 14 - Markdown: Concept B Beat 1 - The problem (the privacy axis is not optional)

```markdown
## Section 2 - Privacy is the deciding axis

Latency, cost, and scale are knobs you can trade off. Privacy is not. For medical data the documents
most worth searching are often exactly the ones that must never leave the building: a patient's
uploaded file. If we route that file to the remote Pinecone store to "scale better", we have sent PII
off the machine, and no latency win is worth that. Watch what goes wrong if a private upload is treated
like just another corpus and pushed to the remote retriever.

<!-- on camera: show that sending an uploaded patient note to the remote retriever would put PII in the managed store; say plainly that this is the mistake the privacy axis exists to prevent. -->
```

## Cell 15 - Code: Concept B Beat 1 - the wrong routing leaks PII (RUNNABLE, not # None)

```python
# A patient's uploaded note is PII. Routing it to the REMOTE store would copy it off the machine.
patient_note = "Patient reports penicillin allergy and is on metformin."
print("If we indexed this remotely:")
print("  -> the note's text leaves the machine and lives in the managed store. That is a PII leak.")
print("Private uploads must stay LOCAL. The remote store is for the PUBLIC corpus only.")
```

## Cell 16 - Markdown: Concept B Beat 2 - Diagram (the data-residency gate)

```markdown
The fix is a routing gate keyed on what the data IS, not on which store is faster. PUBLIC reference
material can go either way (local or remote, decided on latency/cost/scale). PRIVATE uploads have
exactly one home: the local index. The same diagram's decision gate from Section 1 makes this explicit:
the privacy lane has no remote branch for PII.

<!-- DIAGRAM: see privacy-gate.mmd. Trace a public query (may go local or remote) and a private upload (local only, never remote). -->

[View diagram](video_7/diagrams/privacy-gate.mmd)
```

- Diagram slug: `privacy-gate.mmd`
- Diagram path: `plans/module3/video_7/diagrams/privacy-gate.mmd`
- Description: A routing decision gate. INPUT splits on data type. PUBLIC corpus query -> a sub-gate
  choosing LOCAL (FAISS `retrieve`) or REMOTE (Pinecone `remote_retrieve`) on latency/cost/scale.
  PRIVATE upload (PII) -> exactly ONE path, the LOCAL upload index (`retrieve_local`), with the remote
  branch crossed out / blocked. A callout: the comparison axes from Section 1 only apply to the public
  branch; for private data the privacy axis is absolute and the choice is already made.

## Cell 17 - Markdown: Concept B Beat 3 - isolated demo lead-in (route by data type)

```markdown
Let us write the routing rule in isolation: a tiny function that, given a data type, returns which
retriever is allowed. Public data may use either; private data may use only local. We prove that a
private upload can never resolve to the remote retriever.

<!-- on camera: fill this live. Map "public" to {local, remote} and "private" to {local} only, then assert private never returns remote. -->
```

## Cell 18 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def allowed_retrievers(data_type):
    # Public material can live either side; private uploads (PII) are local-only.
    if data_type == "private":
        return ["local"]
    return ["local", "remote"]

print("public  ->", allowed_retrievers("public"))
print("private ->", allowed_retrievers("private"))
assert "remote" not in allowed_retrievers("private"), "PII must never route remote"
print("Private data never resolves to the remote store. Privacy axis holds.")
```

## Cell 19 - Markdown: Concept B Beat 4 - app build lead-in (the rule already holds in MedAssist)

```markdown
In MedAssist this rule is already enforced by the way video 6 wired things. `rag/local_upload.py`
`retrieve_local` is the ONLY path uploaded files take, and it indexes them in a local-only FAISS index;
`compare_sources` from this video only ever compares the PUBLIC retrievers (`rag/retrieve.py`
`retrieve` and `rag/remote.py` `remote_retrieve`), never `retrieve_local`. So the comparison harness
cannot accidentally send a private upload remote. We make that guarantee explicit and testable.

<!-- on camera: this is the after/app guarantee. compare_sources never touches retrieve_local; uploads only flow through index_upload -> retrieve_local, which is local-only. -->
```

## Cell 20 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference: the guarantee compare.py upholds against video 6's retrieve_local):

```python
# compare_sources only compares the PUBLIC retrievers; private uploads stay on their own local path.
import inspect
from medassist.rag import compare

src = inspect.getsource(compare.compare_sources)
assert "retrieve_local" not in src, "compare must never touch the private upload retriever"
assert "retrieve_mod.retrieve" in src and "remote.remote_retrieve" in src
print("compare_sources compares only the public local vs remote retrievers.")
print("Private uploads flow only through index_upload -> retrieve_local (local-only). PII stays put.")
```

## Cell 21 - Markdown: Wrap-up and bridge to Video 8

```markdown
## Wrap-up

MedAssist now has a comparison harness. We added `medassist/rag/compare.py` with `compare_sources`,
which runs the same query through `rag/retrieve.py` `retrieve` (LOCAL FAISS) and `rag/remote.py`
`remote_retrieve` (REMOTE Pinecone), times each, and returns both answers plus the per-axis trade-off
table (`COMPARISON_AXES`) and a one-line `RULE_OF_THUMB`. The decision rule: private, small, or offline
data stays local; a large, shared, always-on public corpus belongs remote; uploaded patient files are
always local.

A few things worth keeping in mind:
- A single timed call is illustrative, not a benchmark. Real latency is a distribution: measure many
  samples and report p50 and p99, not one number. The first remote call also pays a cold start, and
  network jitter inflates the tail, so the gap you see live understates the variance in production.
- Remote cost scales with query VOLUME, not just storage. A managed serverless store bills per query
  (read units, plus a monthly minimum), so a chatty bot at high volume can cost real money where a
  local index is free compute. Factor expected QPS into the choice.
- Privacy is the decisive axis for medical data. The documents most worth searching are often exactly
  the ones that cannot leave the building. Public references can live remote; a patient's uploaded file
  is PII and stays in the local index (the line we drew in video 5, now a rule).
- Quality is NOT a differentiator here: both sides use the same 384-dim all-MiniLM-L6-v2 model, so the
  retrieved passages are comparable. Decide on latency, cost, scale, and privacy.

Next video: we stop judging answers by eye. We bring in DeepEval to SCORE the RAG on faithfulness,
answer relevancy, and context precision and recall over a fixture medical question set, turning "looks
good" into real numbers.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (compare local vs remote across latency, cost, scale, privacy, quality; arrive at a rule of thumb)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`rag/compare.py`, `compare_sources`, `_timed`, `COMPARISON_AXES`, `RULE_OF_THUMB`; reuses `retrieve`, `remote_retrieve`)
- [ ] Colab setup: imports + fake local/remote retrievers, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 14-20
- [ ] Every concept has a diagram placeholder (`local-vs-remote.mmd`, `privacy-gate.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 18, 20); felt-pain and proof demos (cells 6, 13, 15) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (fake retrievers + a timed helper / a routing rule, no MedAssist app); Beat 4 advances MedAssist (rag/compare.py compare_sources; the public-only guarantee against retrieve_local)
- [ ] Beat 4 references the prior app artifact by exact name (`rag/retrieve.py` `retrieve`, `rag/remote.py` `remote_retrieve`, `rag/local_upload.py` `retrieve_local`)
- [ ] app_artifact_in / app_artifact_out stated (in = retrieve + remote_retrieve + retrieve_local; out = compare.py compare_sources + COMPARISON_AXES + RULE_OF_THUMB)
- [ ] Slides outline present (two groups: local-vs-remote trade-off; privacy is the deciding axis)
- [ ] No new library; uses stdlib time.perf_counter; notebook mocks both retrievers so it needs no live store/key
- [ ] Library versions for the real retrievers pinned/validated upstream (faiss-cpu + sentence-transformers all-MiniLM-L6-v2; pinecone-haystack 6.2.0 / haystack-ai 2.30.2)
- [ ] Recording timing reasonable for one video (~34 min, within 20-40)
- [ ] Bridges to next video in wrap-up (deepeval-eval)
- [ ] before/app == video 6 after/app, byte-for-byte (both retrievers + upload widget present)
- [ ] after/app is a FULL runnable copy with rag/compare.py added and the prior modules unchanged

# RESEARCH VALIDATED (June 2026)

1. https://innovativeais.com/blog/faiss-vs-pinecone-vs-weaviate-choosing-the-right-vector-search-for-your-ai-stack - FAISS is an in-process index (lowest latency, no network, no persistence/filtering/API) while Pinecone serverless trades a network round trip for managed scaling, filtering, and uptime. Basis for the latency and scale axes and "use FAISS for single-machine in-memory queries, Pinecone for variable workloads".
2. https://www.pinecone.io/blog/serverless-architecture/ - Pinecone serverless scales to zero when idle and auto-scales under load; the architecture targets cost-effective search over billions of vectors. Basis for the scale axis (large, shared, always-on) and the cost framing.
3. https://superfastpython.com/benchmark-time-perf-counter/ - time.perf_counter is the high-resolution timer intended for short-duration benchmarking; latency_ms = (end - start) * 1000. Basis for the _timed helper and the latency measurement recipe used in compare.py.
4. https://docs.pinecone.io/guides/manage-cost/understanding-cost - Pinecone bills read units per query (a minimum per query, plus a monthly minimum commitment), so cost scales with query VOLUME, not just storage. Basis for the cost axis and the "factor expected QPS into the choice" take-home.
5. https://sreschool.com/blog/p99-latency/ - a single timed call is not a benchmark: latency is a distribution; report p50/p99, track cold start separately, and account for network jitter inflating the tail. Basis for the "single call is illustrative, measure many samples" take-home.
6. https://www.promptquorum.com/power-local-llm/local-rag-for-private-business-data - the documents most worth searching with AI are often exactly the ones that cannot leave the building; self-hosted/local RAG keeps sensitive data in place. Basis for the privacy axis being the decisive one and the rule of thumb (PII / private stays local).
