# Module 3 Video 7: Compare Local RAG vs Remote RAG - Build Plan

sub_folders: [app, notebooks, slides]
slug: local-vs-remote

## Context

MedAssist is a LangGraph react agent (built in Module 2) that answers medical questions through a
Gradio chat window. Through Video 6 it can retrieve the PUBLIC medical corpus two ways, a local FAISS
index and a remote Pinecone + Haystack store, and it also indexes a learner's UPLOADED files in a
private local index. Concretely the app already has `medassist/rag/retrieve.py` `retrieve(query, k)`
(local FAISS over the public corpus, index built once and cached) and `medassist/rag/remote.py`
`remote_retrieve(query, k)` (the Haystack query pipeline over Pinecone). Both return the same shape:
a list of `{"source", "text", "score"}` dicts.

The learner has two retrieval sources but no clear sense of WHEN to reach for each. The key insight
this video leaves them with: local and remote are not better-or-worse, they are a trade-off across
five axes, latency, cost, scale, privacy, and answer quality, and the privacy axis is the one that
decides the medical case. We run the SAME question through both retrievers, time each, lay the
trade-offs side by side, and end with a rule of thumb: private, small, or offline data stays LOCAL
(FAISS); a large, shared, always-on public corpus belongs REMOTE (Pinecone); uploaded patient files
are always local. This closes the public-vs-PII line drawn in Videos 5 and 6 and sets up the Bedrock
Knowledge Base epilogue (the managed, in-account HIPAA path).

The app delta is a single small, standalone module, `medassist/rag/compare.py`, with
`compare_sources(query)`. It does not touch the agent, the tools, or the Gradio chat path; it is a
comparison harness the instructor calls to show the head-to-head. On camera the manual Gradio check
(V7.3) renders that dict as a side-by-side view; the committed app delta is the harness itself.

**Coordination with Video 6**: `before/app` of Video 7 equals `after/app` of Video 6 byte-for-byte.
Carried in: `rag/retrieve.py` `retrieve` (local FAISS over the public corpus), `rag/remote.py`
`remote_retrieve` (Pinecone + Haystack query pipeline), `rag/local_upload.py`
`retrieve_local`/`index_upload`, `agent/graph.DEFAULT_TOOLS` (now with `retrieve` and
`retrieve_local`), `build_agent`, the Gradio `demo` Blocks and `respond` in `app.py`.
`app_artifact_in` of Video 7 equals `app_artifact_out` of Video 6.

**Coordination with Video 8**: this video hands forward a comparison harness over both retrievers but
no measured quality score yet (the quality axis is a qualitative "same embedding model" note). Video 8
builds `rag/eval.py` `run_eval` with DeepEval to put real numbers (faithfulness, relevancy, context
precision/recall) on retrieval quality, turning the eyeballed quality axis into measured metrics.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work)
- **LLM**: OpenAI `gpt-4o-mini` per manifest, via LiteLLM, behind LangGraph `create_react_agent`
  (not exercised directly this video; the harness compares retrievers, not generations)
- **Library choices**: faiss-cpu (IndexFlatIP, 384-dim), sentence-transformers (all-MiniLM-L6-v2),
  Pinecone + Haystack (haystack-ai, pinecone-haystack), plus the Python standard `time` module
  (`time.perf_counter`) for high-resolution latency measurement
- **Dataset / source choices**: same public corpus referenced from repo-root
  `assets/medical_textbooks/`; no new dataset this video
- **App artifact**: carried IN = `retrieve`, `remote_retrieve`, `retrieve_local`, `DEFAULT_TOOLS`,
  `build_agent`, `demo`, `respond`; produced OUT = `rag/compare.py` (`compare_sources`, `_timed`,
  `COMPARISON_AXES`, `RULE_OF_THUMB`)
- **Diagram index**:
  - Diagram slug: `compare_harness.mmd`
    Diagram path: `plans/module3/video_7/diagrams/compare_harness.mmd`
    Description: a fan-out / fan-in flowchart for `compare_sources(query)`. One query node fans to two
    timed branches: the LEFT branch is "local: retrieve() -> FAISS (in-process)" wrapped by a
    "start timer / stop timer -> latency_ms" box; the RIGHT branch is "remote: remote_retrieve() ->
    network -> Pinecone" wrapped by its own "start timer / stop timer -> latency_ms" box. Both
    branches fan back into a single result dict node holding {local: passages+latency_ms, remote:
    passages+latency_ms, axes, rule_of_thumb}. The remote branch's network hop is drawn longer to
    show why its latency is higher. This is the harness shape the learner builds.
  - Diagram slug: `tradeoff_axes.mmd`
    Diagram path: `plans/module3/video_7/diagrams/tradeoff_axes.mmd`
    Description: a two-column comparison table rendered as a diagram, LOCAL (FAISS) vs REMOTE
    (Pinecone), one row per axis: latency (fast in-process vs network round trip), cost (free local
    compute vs managed serverless billing per query + storage), scale (one machine's RAM, rebuilt
    each start vs scales to large shared corpora, always on), privacy (data never leaves the machine,
    fits PII / uploads vs data lives in the managed store, public corpus only), quality (same
    embedding model both sides, quality matches). A footer band states the rule of thumb and
    highlights the privacy row as the deciding axis for the medical case.

## App Delta

What `before/app/` already contains (== Video 6 `after/app/`, byte-for-byte):
- `medassist/rag/embeddings.py` -> `embed`, `EMBED_MODEL_ID`
- `medassist/rag/faiss_store.py` -> `build_index`, `search`, `_chunk`, `Index`
- `medassist/rag/retrieve.py` -> `retrieve`, `public_retrieve`, `get_index`, `set_index`
- `medassist/rag/remote.py` -> `build_document_store`, `build_query_pipeline`, `remote_retrieve`
- `medassist/rag/local_upload.py` -> `index_upload`, `retrieve_local`, `has_uploads`, `reset_uploads`
- `medassist/agent/graph.py` -> `retrieve`, `retrieve_local`, `build_agent`, `run_agent`,
  `DEFAULT_TOOLS = [web_search, retrieve, retrieve_local, calculator, now, bmi]`
- `medassist/app.py` -> `respond`, `handle_upload`, the `gr.Blocks` `demo`, `main`
- `medassist/config.py` -> `get_settings`, `retrieval_source`, `model_id`, pinecone settings

What `after/app/` must add this video:
- NEW `medassist/rag/compare.py`:
  - `COMPARISON_AXES`: a fixed dict of the five trade-off axes (latency, cost, scale, privacy,
    quality), each mapping `"local"` and `"remote"` to a one-line description. This is the static
    teaching table; per-query measured latency is added on top.
  - `RULE_OF_THUMB`: the one-line guidance string (private/small/offline -> local; large/shared/
    always-on public corpus -> remote; uploaded patient files always local).
  - `_timed(fn, query, k) -> (results, elapsed_ms)`: run a retriever and return its results plus the
    elapsed wall-clock time in milliseconds, measured with `time.perf_counter()` around the call.
  - `compare_sources(query, k=5) -> dict`: call `_timed(retrieve_mod.retrieve, query, k)` and
    `_timed(remote.remote_retrieve, query, k)` by exact name, returning
    `{"query", "local": {"passages", "latency_ms"}, "remote": {"passages", "latency_ms"},
    "axes": COMPARISON_AXES, "rule_of_thumb": RULE_OF_THUMB}`.
- It imports `from medassist.rag import remote` and `from medassist.rag import retrieve as
  retrieve_mod` (the Video 4 and Video 5 retrievers) by exact name. It registers no tool and touches
  no Gradio code; the agent, `DEFAULT_TOOLS`, and `respond` are unchanged.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per concept.

Group 1 - Two sources, no sense of which to use:
- Slide 1: Title - "Local vs remote retrieval: which one, and when?"
- Slide 2: The problem felt - MedAssist now has a local FAISS retriever and a remote Pinecone
  retriever, but we have been picking by habit, not by reason; the same question runs through either
  and we have no measured basis to choose
- Slide 3: The concept - run the SAME query through both and TIME each; show `compare_harness.mmd`
  (one query fans to two timed branches, fans back to one result dict with a latency per source)
- Slide 4: Bridge into the build - one small module, `rag/compare.py` `compare_sources(query)`, that
  reuses `retrieve` and `remote_retrieve` and times them

Group 2 - The trade-off table and the rule of thumb:
- Slide 5: Title - "Five axes: latency, cost, scale, privacy, quality"
- Slide 6: The problem felt - latency alone does not decide it; a cloud store is faster to scale but
  costs per query and holds your data; for a medical bot the privacy axis can outweigh raw speed
- Slide 7: The concept - lay local vs remote across all five axes; show `tradeoff_axes.mmd` (two
  columns, one row per axis, privacy highlighted as the deciding axis for PII)
- Slide 8: Bridge - the rule of thumb falls out of the table (private/small/offline -> local;
  large/shared/always-on public -> remote; uploads always local); next video MEASURES the quality
  axis with DeepEval

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_7/before/notebooks/local_vs_remote.ipynb`
- **After notebook (solved)**:    `module_3/video_7/after/notebooks/local_vs_remote.ipynb`
- **Before app (full copy)**:     `module_3/video_7/before/app/`  (== Video 6 after/app)
- **After app (full copy)**:      `module_3/video_7/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_7/before/slides/`

sub_folders = [app, notebooks, slides]

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: Time the two retrievers head to head (Concept A) | 13 min | Problem + Diagram + isolated # None + app-build # None |
| Section 2: The trade-off table and the rule of thumb (Concept B) | 12 min | Problem + Diagram + isolated # None + app-build # None |
| Section 3: Wrap-up and bridge to Video 8 | 2 min | Markdown |
| **Total** | **~30 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# 7. MedAssist Video 7: Compare Local RAG vs Remote RAG

MedAssist can now retrieve the public corpus two ways: a LOCAL FAISS index and a REMOTE Pinecone
store. We have both, but we have been choosing between them by habit, not by reason.

In this notebook we:
1. Run the SAME question through both retrievers and TIME each one, so we can see latency head to head
   instead of guessing.
2. Lay local vs remote across five trade-off axes (latency, cost, scale, privacy, quality) and pull
   out a rule of thumb for when to reach for each.

By the end, MedAssist has a small comparison harness, `rag/compare.py` `compare_sources(query)`, and
the learner can reason about local vs remote, with the privacy axis as the deciding one for a medical
bot: public references can live remote, but anything carrying PII stays local.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the same RAG stack from Module 3 (FAISS, sentence-transformers, Haystack + Pinecone). The
comparison itself only needs Python's standard `time` module. These setup cells are fully runnable. If
Colab asks, use Runtime > Restart session after the install, then run the imports cell.
```

## Cell 2 - Code: Installs

```python
!pip install -q faiss-cpu sentence-transformers haystack-ai pinecone-haystack langgraph langchain langchain-openai litellm openai
# faiss-cpu 1.13+/1.14+ (IndexFlatIP, 384-dim), sentence-transformers (all-MiniLM-L6-v2),
# haystack-ai 2.30+ with pinecone-haystack 6.2+ for the remote store. The comparison harness uses
# only the standard-library time module. If Colab reports a numpy/typing_extensions conflict,
# Runtime > Restart session, then continue from the imports cell.
```

## Cell 3 - Code: Imports + LiteLLM/OpenAI key (getpass)

```python
import os, getpass, time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# The OpenAI key is loaded for parity with the rest of Module 3 (the agent uses it); the comparison
# harness this video compares retrievers, not generations.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

# Shared embedding model: the SAME one both retrievers use, so a quality comparison is apples to apples.
_EMB = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed(texts, normalize=True):
    """Encode texts to a (n, 384) float32 array; normalize for cosine via inner product."""
    return _EMB.encode(list(texts), normalize_embeddings=normalize).astype("float32")
```

# Concept A: Time the two retrievers head to head

## Cell 4 - Markdown: Beat 1 Problem - we choose by habit, not by measurement

```markdown
## The problem: two retrievers, no measured basis to choose

MedAssist has a local FAISS retriever (`retrieve`) and a remote Pinecone retriever (`remote_retrieve`).
Both answer the same kind of public-corpus question and return the same shape. But which is faster?
Which should the bot prefer for a given question? Right now we are guessing. "Local feels fast, remote
feels scalable" is a vibe, not a number. To reason about it we have to MEASURE: run the same query
through both and time each.

<!-- on camera: point out we have been picking local or remote by feel; we have no latency number to back it up -->
```

## Cell 5 - Code: Beat 1 (runnable naive) - eyeballing latency does not work

```python
# A naive attempt: just call each retriever and "see" which felt faster. There is no number here.
def fake_local(q, k=3):   # stands in for retrieve (in-process FAISS)
    return [{"source": "Cardiology", "text": "Normal heart rate is 60 to 100 bpm.", "score": 0.9}]
def fake_remote(q, k=3):  # stands in for remote_retrieve (network round trip)
    time.sleep(0.05)      # a remote call pays a network cost a local call does not
    return [{"source": "public", "text": "Tachycardia is a fast heart rate.", "score": 0.8}]

local_out = fake_local("what is a normal heart rate")
remote_out = fake_remote("what is a normal heart rate")
print("got local:", bool(local_out), "got remote:", bool(remote_out))
# Both returned passages, but which was faster? We cannot tell from this. We need to time them.
```

## Cell 6 - Markdown: Beat 2 Diagram - the comparison harness

```markdown
## The picture: one query, two timed branches, one result

`compare_sources(query)` sends the SAME query down two branches. Each branch wraps its retriever in a
start-timer / stop-timer so we get a latency in milliseconds, then both fan back into one result dict
that carries each source's passages and its measured latency.

<!-- DIAGRAM: fan-out/fan-in flowchart for compare_sources; one query fans to a local branch (retrieve -> FAISS in-process, timed) and a remote branch (remote_retrieve -> network -> Pinecone, timed), both fan back into one result dict with per-source passages + latency_ms plus axes and rule_of_thumb; remote network hop drawn longer -->

[View diagram](diagrams/compare_harness.mmd)

This shows why the harness times each branch separately and returns both latencies side by side.
```

## Cell 7 - Markdown: Beat 3 lead-in - isolated demo of timing a call

```markdown
## Isolated demo: time any function call in milliseconds

Forget the app for a moment. The whole timing mechanic is `time.perf_counter()` before and after a
call, and the difference times 1000 for milliseconds. `perf_counter` is the high-resolution wall-clock
timer meant for exactly this (not `time.time`, which can jump). Write a tiny `timed()` helper and use
it on a trivial function.

<!-- on camera: fill a timed() helper live with perf_counter, call it on a sleep, show the elapsed_ms is real -->
```

## Cell 8 - Code: Beat 3 isolated demo (bare # None)

```python
# Write a tiny helper: run any function and return (result, elapsed_ms) using time.perf_counter().
# Then call it on a trivial function so you can see a real millisecond number. (isolated, no app)
# None
```

## Cell 9 - Markdown: Beat 4 lead-in - add this to MedAssist as the timed comparison

```markdown
## Now we add this to MedAssist: rag/compare.py timing both retrievers

We turn that mechanic into the real harness. In `medassist/rag/compare.py` we import the two existing
retrievers by exact name, `from medassist.rag import retrieve as retrieve_mod` (Video 4) and
`from medassist.rag import remote` (Video 5). We write `_timed(fn, query, k)` that wraps a retriever
in `time.perf_counter()` and returns `(results, elapsed_ms)`, then `compare_sources(query, k=5)` that
calls `_timed(retrieve_mod.retrieve, ...)` and `_timed(remote.remote_retrieve, ...)` and returns a
dict with each source's passages and measured latency_ms. We add the static axes and rule of thumb in
Concept B.

<!-- on camera: fill _timed and compare_sources live, calling retrieve_mod.retrieve and remote.remote_retrieve by exact name and timing each with perf_counter -->
```

## Cell 10 - Code: Beat 4 app build - _timed + compare_sources (bare # None)

```python
# medassist/rag/compare.py : _timed(fn, query, k) -> (results, elapsed_ms) via time.perf_counter,
# and compare_sources(query, k=5) that runs retrieve_mod.retrieve and remote.remote_retrieve (by exact
# name), each through _timed, returning {query, local:{passages,latency_ms}, remote:{passages,latency_ms}}.
# (axes and rule_of_thumb are added in Concept B.)
# None
```

## Cell 11 - Markdown: Beat 4 check - run the same question through both, see two latencies

```markdown
## Quick check: one question, two measured latencies

We call `compare_sources("what is a normal heart rate")` and print the latency_ms for local and for
remote side by side. The local in-process FAISS branch is fast; the remote branch pays a network
round trip. Now the choice is backed by a number, not a feeling.

<!-- on camera: call compare_sources, print local vs remote latency_ms; note remote is higher because of the network hop -->
```

## Cell 12 - Code: Beat 4 check (bare # None)

```python
# Call compare_sources on one medical question and print the local vs remote latency_ms side by side.
# None
```

# Concept B: The trade-off table and the rule of thumb

## Cell 13 - Markdown: Beat 1 Problem - latency alone does not decide it

```markdown
## The problem: latency is only one axis

The number we just measured says local is faster, but speed is not the whole story. A remote store
scales to a corpus far bigger than one machine's RAM and is always on for many users; it also costs
money per query and per gigabyte stored, and, crucially, it HOLDS your data. For a medical bot,
sending a patient's uploaded file to a third-party cloud store is exactly what we must not do. So we
need to weigh local vs remote across several axes at once, not just latency.

<!-- on camera: stress that picking on speed alone would push everything remote, which is wrong for PII; we need the full table -->
```

## Cell 14 - Markdown: Beat 2 Diagram - the five-axis trade-off table

```markdown
## The picture: local vs remote across five axes

We compare on latency, cost, scale, privacy, and quality. The privacy row is the deciding one for the
medical case: public references can live remote, but PII stays local.

<!-- DIAGRAM: two-column table (LOCAL FAISS vs REMOTE Pinecone), one row per axis (latency, cost, scale, privacy, quality), privacy row highlighted as the deciding axis, footer band stating the rule of thumb -->

[View diagram](diagrams/tradeoff_axes.mmd)

This shows why the choice is multi-axis and why privacy can outweigh raw latency for MedAssist.
```

## Cell 15 - Markdown: Beat 3 lead-in - isolated demo of an axes table

```markdown
## Isolated demo: a tiny trade-off table as data

Outside the app, build a small dict that maps each axis name to a one-line local description and a
one-line remote description, then print it as a readable two-column table. This is the shape of the
static comparison table we will ship, with no app dependency.

<!-- on camera: fill a small axes dict and a loop that prints axis | local | remote as a table -->
```

## Cell 16 - Code: Beat 3 isolated demo (bare # None)

```python
# Build a small dict {axis: {"local": "...", "remote": "..."}} for two or three axes and print it as a
# readable axis | local | remote table. (isolated, no app)
# None
```

## Cell 17 - Markdown: Beat 4 lead-in - add the axes and rule of thumb to compare.py

```markdown
## Now we add this to MedAssist: COMPARISON_AXES + RULE_OF_THUMB

Back in `medassist/rag/compare.py` we add the full static table, `COMPARISON_AXES`, with all five axes
(latency, cost, scale, privacy, quality), each carrying a one-line `local` and `remote` description,
and `RULE_OF_THUMB`, the one-line guidance string. Then we extend `compare_sources` to attach
`"axes": COMPARISON_AXES` and `"rule_of_thumb": RULE_OF_THUMB` to the dict it already returns, so one
call gives both the measured latencies AND the qualitative trade-offs.

<!-- on camera: fill COMPARISON_AXES (all five axes) and RULE_OF_THUMB, then add them to the compare_sources return dict -->
```

## Cell 18 - Code: Beat 4 app build - COMPARISON_AXES + RULE_OF_THUMB in compare_sources (bare # None)

```python
# medassist/rag/compare.py : define COMPARISON_AXES (latency, cost, scale, privacy, quality; each with
# local + remote one-liners) and RULE_OF_THUMB, then add "axes" and "rule_of_thumb" to the dict
# compare_sources returns.
# None
```

## Cell 19 - Markdown: Beat 4 check - the full comparison dict

```markdown
## Quick check: the full head-to-head in one call

We call `compare_sources` again and print the whole picture: each source's latency_ms, the five-axis
table, and the rule of thumb. This is exactly what the on-camera Gradio compare view renders side by
side.

<!-- on camera: call compare_sources, print latencies + each axis row + the rule of thumb; tie privacy back to the PII line -->
```

## Cell 20 - Code: Beat 4 check (bare # None)

```python
# Call compare_sources and print the full result: both latencies, every axis (local vs remote), and
# the rule of thumb.
# None
```

## Cell 21 - Markdown: Wrap-up, take-homes, and bridge to Video 8

```markdown
## Wrap-up: MedAssist can now reason about local vs remote

We added `rag/compare.py` `compare_sources(query)`: it runs the same question through `retrieve`
(local FAISS) and `remote_retrieve` (remote Pinecone), times each with `time.perf_counter`, and
returns both answers with measured latencies, the five-axis trade-off table (`COMPARISON_AXES`), and a
rule of thumb (`RULE_OF_THUMB`). The deciding axis for MedAssist is privacy: public references can
live remote, but PII stays local, which is why uploaded patient files are always local.

Production take-homes (the teaching harness is deliberately simple):
- Warm vs cold latency: our harness times a single call. A cold index or a cold network connection is
  slower than a warm one; for a real number, warm the retriever first, then average several runs and
  report a percentile (p50/p95), not one sample.
- Measure each stage: end-to-end latency hides where the time goes (embedding the query vs the index
  lookup vs the network hop). Production RAG benchmarks instrument each stage separately.
- Test on YOUR data: vector-store comparisons only transfer if you benchmark on your own corpus size
  and query mix; published numbers from other corpora do not predict yours.
- Cost is multi-part: a managed store like Pinecone serverless bills per read unit per query plus
  storage per gigabyte per month, often with a monthly minimum; local FAISS trades that for the cost
  of the machine it runs on.
- Privacy is a compliance line, not a preference: for PHI, data residency and a signed BAA decide
  where data may live; the privacy axis can override latency and cost. The Bedrock KB epilogue is the
  in-account, HIPAA-aligned way to get remote-scale retrieval without leaving the account.

Next (Video 8): we stop eyeballing the quality axis. `rag/eval.py` `run_eval` brings in DeepEval to
score retrieval and answers on faithfulness, answer relevancy, and context precision/recall, turning
the qualitative quality row into measured numbers.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`rag/compare.py` compare_sources/_timed/COMPARISON_AXES/RULE_OF_THUMB; reuses retrieve,
      remote_retrieve)
- [ ] Colab setup: install + imports + embed helper + getpass, all runnable (Cells 2, 3)
- [ ] Concept A has all 4 beats (problem 4/5, diagram 6, isolated # None 8, app-build # None 10)
- [ ] Concept B has all 4 beats (problem 13, diagram 14, isolated # None 16, app-build # None 18)
- [ ] Every concept has a diagram placeholder (compare_harness, tradeoff_axes)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 12, 16, 18, 20)
- [ ] Beat 3 is an isolated demo (timed() helper / a tiny axes dict); Beat 4 advances MedAssist
- [ ] Beat 4 references prior app artifacts by exact name (retrieve_mod.retrieve, remote.remote_retrieve)
- [ ] app_artifact_in / app_artifact_out stated; before/app == Video 6 after/app recorded
- [ ] Slides outline present (two groups, one per concept)
- [ ] Public corpus referenced from assets/ (not copied); no new dataset this video
- [ ] All library versions pinned to web-verified current stable (faiss-cpu 1.13+,
      sentence-transformers all-MiniLM-L6-v2, haystack-ai 2.30+, pinecone-haystack 6.2+)
- [ ] Recording timing reasonable for one video (~30 min)
- [ ] Bridges to Video 8 (eval.py run_eval, DeepEval) in wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://www.scoutos.com/blog/faiss-vs-pinecone-comparing-vector-search-databases - FAISS gives
   local, in-process vector search with full control but you manage scaling/persistence; Pinecone is
   managed with lower-latency scaling at higher cost. Confirms the latency/cost/scale axes in the
   built COMPARISON_AXES (local = in-process fast/free-compute/one-machine; remote = network/managed/
   scales).
2. https://superfastpython.com/benchmark-time-perf-counter/ - time.perf_counter() is the
   high-resolution timer for benchmarking sub-second/millisecond code; subtract start from end for
   elapsed. Confirms the built _timed() uses perf_counter and multiplies by 1000 for latency_ms (not
   time.time, which can jump with NTP).
3. https://www.actian.com/blog/databases/when-to-choose-on-premises-vs-cloud-for-vector-databases/ -
   choose local/on-prem vector storage for strict privacy and data-residency over PII; choose managed
   cloud for scale and ease. Confirms the privacy axis and the rule of thumb (PII stays local, public
   corpus can go remote) as the deciding line for MedAssist.
4. https://docs.pinecone.io/guides/manage-cost/understanding-cost - Pinecone serverless bills read
   units (RUs) per query plus storage per GB-month, with a monthly minimum. Confirms the "cost" axis
   wording (managed serverless billing per query and storage) and the take-home that cost is
   multi-part.
5. https://unstructured.io/blog/retrieval-latency-and-performance-optimization-techniques - production
   RAG benchmarking should measure each pipeline stage, warm caches to avoid cold-start skew, and test
   on your own data for a fair comparison. Justifies the warm-vs-cold and per-stage latency take-homes
   on top of the single-sample harness.
6. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 - the model maps text to 384-dim
   vectors; using the SAME model on both sides makes the quality axis apples-to-apples, which is why
   the built quality axis says "same embedding model, quality matches".
