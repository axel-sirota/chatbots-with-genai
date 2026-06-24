# MedAssist Module 1 app - Definition of Done (by video)

Status: Planning
Owner: Axel Sirota
Last updated: 2026-06-23

This document is the single source of truth for the MedAssist app AS IT IS BUILT ACROSS MODULE 1.
It is organized BY VIDEO: each video section states exactly what that video adds to the app (the
code delta) and the Definition-of-Done items it must satisfy. The app after video K is the sum of
what videos 1..K added. This is the manifestation of the videos as code.

## The model (read first)

- The app is built ONE MODULE AT A TIME, in its own dir. This is `reference_app/module1/`. Module 1
  has NO LangGraph, no agent loop, no RAG infra: a plain OpenAI script grows into a Gradio chat with
  two standalone helper functions. Later-module architecture is not anticipated here.
- The build is SEQUENTIAL and follows the video order. Each video's delta is written and its DoD
  items verified before the next video. No parallel wave/worktree swarm for this.
- BUILD THEN SLICE: we build this one app, video delta by video delta, here in
  `reference_app/module1/`. The course videos are then sliced FROM it - each course video's
  `before/app` is the app after the previous video's deltas, and its `after/app` is the app after
  this video's deltas. The last video's `after/app` equals the finished Module 1 app. Videos are
  slices of real working code, never re-invented. (Slicing into the course repo `module_1/video_<K>/`
  is a later step, not part of this DoD.)
- Module 2 starts as a copy of the finished `module1/` app and extends it against its own
  `DEFINITION_OF_DONE_module2.md`.

Paths are relative to `reference_app/module1/`. "test" items live under `tests/`. External APIs
(OpenAI, serper) are mocked in the unit layer; no live calls in tests.

## Stack (web-validated 2026-06-23)

- OpenAI Python SDK 2.x: `from openai import OpenAI` -> `client.chat.completions.create(...)`,
  model `gpt-4o-mini` (course manifest).
- Gradio for the chat UI. httpx for serper.dev. sentence-transformers `all-MiniLM-L6-v2` (384-dim)
  + FAISS `IndexFlatIP` with `faiss.normalize_L2` (cosine) over the MedQA corpus in the course repo
  `assets/medical_textbooks/` (gitignored; learner load path is the HF mirror MedRAG/textbooks).
- pytest for the unit layer.

---

## Video 1 - finished-demo  (NO APP DELTA)

What it adds to the app: nothing. This is the slides-only "see the finished product" tour. It has
no app code, no notebook code.
- App after this video: empty (no medassist package code yet).
- Course slice: `before/slides` only; `before/app` and `after/app` are empty.
- DoD items: none (no app code is produced by this video).

---

## Video 2 - first-call-automation  (adds: the OpenAI call layer + package skeleton)

What it adds to the app: the first real code. The installable package, config, and the OpenAI
chat-completions call layer that turns one question into one answer and can be driven from code.
This is `medassist_script` in course terms.

Files added:
- `pyproject.toml`, `medassist/__init__.py`, `medassist/config.py`, `medassist/llm/__init__.py`,
  `medassist/llm/client.py`.

DoD items:
- V2.1 `pyproject.toml` declares the `medassist` package with pinned deps (openai, httpx, pytest;
       gradio/sentence-transformers/faiss-cpu may be declared now or added by the video that needs
       them). method=file
- V2.2 `medassist/__init__.py` exposes `__version__`. method=file
- V2.3 `medassist/config.py` exposes `get_settings()` returning the model id (`gpt-4o-mini`) and
       reading OPENAI_API_KEY from env. method=test
- V2.4 `medassist/llm/client.py` exposes `chat(messages: list[dict]) -> str` calling
       `client.chat.completions.create(model=..., messages=...)` and returning the reply text.
       method=test (OpenAI mocked)
- V2.5 `chat()` uses the model id from `config.get_settings()`, not a hardcoded literal. method=test
- V2.6 `tests/unit/test_llm_client.py` passes with OpenAI mocked. method=test

App after video 2: an importable script/package that gets a single model answer from code.

---

## Video 3 - gradio-chat  (adds: the Gradio chat app wrapping the call layer)

What it adds to the app: a Gradio chat UI in front of the call layer, turning one-shot calls into a
browser back-and-forth. This is `medassist_app` in course terms. No memory yet (each turn is still
independent) - that gap is felt and fixed in video 4.

Files added:
- `medassist/app.py`.

DoD items:
- V3.1 `medassist/app.py` exposes `respond(message, history) -> str` that calls
       `medassist.llm.client.chat`. method=test (llm mocked)
- V3.2 `medassist/app.py` exposes a `demo` Gradio object and a `main()` that launches it; importing
       app.py does NOT auto-launch (launch only under `__main__`). method=test
- V3.3 `tests/unit/test_app.py` passes with llm mocked (no launch, no network). method=test

App after video 3: a browser chat where the user converses with the model turn by turn.

---

## Video 4 - simple-memory  (adds: messages-list memory + the persona system prompt)

What it adds to the app: conversation memory as a growing messages list that is resent each call,
plus a SYSTEM_PROMPT constant that sets the MedAssist persona (informational, not diagnostic). The
Gradio `respond` is updated to thread the messages list and prepend the system prompt.

Files added / changed:
- added `medassist/memory/__init__.py`, `medassist/memory/conversation.py`;
- changed `medassist/app.py` (respond now threads the messages list + SYSTEM_PROMPT).

DoD items:
- V4.1 `medassist/memory/conversation.py` exposes `SYSTEM_PROMPT` (a string) stating MedAssist is
       informational, not diagnostic, and gives no personalized diagnosis or dosing. method=test
- V4.2 `conversation.py` exposes `new_conversation() -> list[dict]` seeding the messages list with
       the system prompt, plus `add_user(messages, text)` / `add_assistant(messages, text)` that
       append and return the list. method=test
- V4.3 A turn appended via the helpers preserves order (system, user, assistant, ...). method=test
- V4.4 `app.respond` threads the messages list through `memory` so the conversation is remembered
       across turns. method=test (llm mocked)
- V4.5 `tests/unit/test_memory_conversation.py` passes. method=test

App after video 4: a chatbot that remembers the conversation and stays in the MedAssist persona.

---

## Video 5 - web-search-serper  (adds: the web_search function)

What it adds to the app: a plain Python `web_search` function that queries serper.dev and returns
the top results. It is called directly in Module 1 (the agent that chooses to call it arrives in a
later module). The chat loop is unchanged this video.

Files added:
- `medassist/tools/__init__.py`, `medassist/tools/web_search.py`.

DoD items:
- V5.1 `medassist/tools/web_search.py` exposes `web_search(query: str) -> list[dict]` that POSTs to
       serper.dev and returns result dicts (title, link, snippet). method=test (serper mocked)
- V5.2 `web_search` raises a clear error if SERPER_API_KEY is missing. method=test
- V5.3 `config.get_settings()` now also reads SERPER_API_KEY from env. method=test
- V5.4 `tests/unit/test_web_search.py` passes with serper mocked. method=test

App after video 5: the chatbot from video 4 plus a runnable web_search function.

---

## Video 6 - file-search  (adds: the FAISS file_search function over the corpus)

What it adds to the app: a `file_search` function that builds a local FAISS index over the MedQA
medical-textbook corpus and returns the best-matching passages. Keyword-meaning search, the seed
for RAG in Module 3. Called directly this module.

Files added:
- `medassist/tools/file_search.py`.

DoD items:
- V6.1 `medassist/tools/file_search.py` exposes `build_index(corpus_dir) -> Index` and
       `file_search(query: str, k: int = 5) -> list[dict]` using sentence-transformers
       all-MiniLM-L6-v2 + FAISS IndexFlatIP with faiss.normalize_L2 (cosine). method=test
- V6.2 `file_search` returns at most k passages, each with its source textbook id/title and the
       text. method=test (tiny fixture corpus, not the full 85MB set)
- V6.3 file_search references the corpus from the course repo `assets/medical_textbooks/` and never
       copies the raw .txt into reference_app/. method=test
- V6.4 `tests/unit/test_file_search.py` passes against a tiny fixture corpus. method=test

App after video 6: the FINISHED Module 1 app - Gradio chat with memory and persona, plus standalone
web_search and file_search functions.

---

## Module-wide gates (verified once the last video's delta is in)

- VM.1 the package imports cleanly: `python -c "import medassist"` succeeds with no side effects
       (no network, no launch). method=test
- VM.2 All Module 1 unit tests pass: `pytest tests/unit -q`. method=test
- VM.3 AI-tells clean across the module1 source + this DoD: no em/en dash, no Unicode multiplication
       sign, no bare --- separators in authored prose. method=test
- VM.4 No live external calls in the unit test layer (OpenAI + serper mocked; file_search uses a
       tiny local fixture corpus). method=test

---

## Module-level Definition of Done (Module 1 rollup)

This DoD is checked at TWO granularities: per video (each video section above, ticked as that slice
lands) AND per module (this rollup, the whole Module 1 app). The module is done when EVERY per-video
box above is ticked and ALL of the following hold over the finished Module 1 app. Enforcement is
CHECKLIST ONLY: human-checkable boxes, no dod-gate script, no markers.

- [x] M1-A  every per-video V-row (v2 through v6) is satisfied; v1 is "no app delta".
- [x] M1-B  `python -c "import medassist"` succeeds with no side effects (VM.1).
- [x] M1-C  `pytest reference_app/module1/tests/unit -q` is all green (VM.2). (9 light smoke tests)
- [x] M1-D  the app runs: the Gradio chat answers a turn, with persona + messages-list memory.
       (Verified live: multi-turn memory recalls prior turns; Gradio server launches at :7860.)
- [x] M1-E  `web_search` and `file_search` are real, runnable functions, called directly (no agent
       chooses them yet - that is Module 2). (Verified live: serper returns results; file_search
       indexed 103,609 passages from the real corpus and retrieved relevant, sourced passages.)
- [x] M1-F  the medical corpus is referenced from `assets/medical_textbooks/`, never copied into the
       app (V6.3).
- [x] M1-G  no live external calls in the unit test layer (VM.4): OpenAI + serper mocked; file_search
       runs on a tiny local fixture corpus.
- [x] M1-H  AI-tells clean across the Module 1 source + this DoD (VM.3).
- [ ] M1-I  the finished Module 1 app is the `after/app` of the last Module 1 course video, and the
       starting point Module 2's app dir copies from. (Deferred: this is the course-slice /
       Module 2 inherit step, done later - not part of building the reference app.)

---

## Epilogue - bedrock-same-calls  (SEPARATE, OPTIONAL: the AWS variant)

Clearly optional and distinct from the OpenAI main track above. The epilogue takes the finished
Module 1 app and points the call layer at AWS Bedrock (Claude via Bedrock Converse / boto3) instead
of OpenAI, with no abstraction layer yet. It is the same app, different model backend.

What it adds: a Bedrock-backed variant of the call layer (e.g. `medassist/llm/bedrock_client.py`
exposing the same `chat(messages) -> str` contract via Bedrock Converse), selected by config.

DoD items (epilogue, optional):
- VE.1 a Bedrock call layer exposes the same `chat(messages: list[dict]) -> str` contract using the
       AWS SDK (boto3) Bedrock Converse API. method=test (boto3 mocked)
- VE.2 the Gradio app can be pointed at the Bedrock call layer by config, with no other change to
       the chat loop. method=test
- VE.3 needs AWS credentials + region + model access to run live; the unit layer mocks boto3.

(The epilogue may instead get its own `DEFINITION_OF_DONE_epilogue.md` if it grows; for now it is
recorded here as the optional AWS tail of Module 1.)

---

## Sequential build order

Follow the video order: v1 (nothing) -> v2 (package + config + llm) -> v3 (gradio app) ->
v4 (memory + persona) -> v5 (web_search) -> v6 (file_search) -> module-wide gates -> (optional)
epilogue. Each step: write the delta + its unit test, run the test, confirm green, then proceed.

## Not in this pass

- No code built yet (this is the DoD; the sequential build follows approval).
- No DoD for Modules 2-8 yet (each gets its own by-video file when its turn comes).
- No course notebooks/slides (sliced from the finished Module 1 app later).
- The course repo's committed plans/module1/video_*.md research + GATE 2 cards are untouched history.
