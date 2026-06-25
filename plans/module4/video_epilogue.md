# Module 4 Video epilogue: The Whole MedAssist on Bedrock - Cell-by-Cell Plan

slug: `bedrock-whole`
sub_folders: [app, notebooks, slides]

## Context

MedAssist at the end of Module 4 is ONE coherent agent. Module 4 was the integration module: it folded
the scattered parts from Modules 2 and 3 into a single entry point and solved the problems that only
appear once everything runs together. `medassist/agent/medassist.py` exposes `build_medassist()` (the
one place tools, memory, and guardrails are wired) and `run_medassist()` (the one answer contract the
Gradio app drives). Through that entry point the agent reaches the full tool set (`default_tools()` ->
web search, the public-corpus `retrieve`, the private `retrieve_local`, `remote_retrieve`, the
utilities), the one structured `SYSTEM_PROMPT` (`agent/system_prompt.py`), the grounding/citation
policy (`agent/policy.py` `grounding_policy`), source routing (`agent/routing.py` `route_source` /
`dispatch_retrieval`), the PII-safe memory write (`memory/pii_filter.py` `safe_to_remember`), the
whole-flow guardrails (`guardrails/policy.py` `check_input` / `check_output`, applied inside
`run_medassist`), one end-to-end trace (`observability/trace.py` `request_trace`), and the cost/latency
budget (`agent/budget.py` `budget_guard` / `BudgetReport`). The same Gradio window from Module 1 is
still the front end through `medassist/app.py` `respond`; `eval/probes.py` and `eval/scorecard.py`
`score_probes` score the finished agent against the Module 1 baseline.

Two seams from earlier modules make this epilogue a configuration change, not a rewrite. The MODEL seam
(Module 2): every model call goes through LiteLLM, and the agent's model is selected by
`medassist/config.py` `DEFAULT_MODEL_ID` (a provider-prefixed LiteLLM string, default
`openai/gpt-4o-mini`), read on the agent path by `agent/graph.py` `_model_string()`, which converts the
first `/` to `:` so LangGraph `init_chat_model` can resolve the provider. The RETRIEVAL seam
(Module 3): public-corpus retrieval routes through `rag/retrieve.py` `public_retrieve()` on
`config.retrieval_source` (`"local"` the on-disk FAISS index, `"remote"` the Pinecone + Haystack
store). This epilogue points BOTH seams at AWS: the model becomes Claude on Bedrock (one config string)
and public-corpus retrieval becomes a Bedrock Knowledge Base (one new module plus one config branch).
The LangGraph graph, the tools, the routing, the policy, mem0, and the guardrails all run unchanged.

The key insight the learner leaves with: when the model is behind LiteLLM and retrieval is behind a
single source switch, running the WHOLE integrated agent inside one AWS account is two config changes,
not a new agent. The managed services own the parts you used to operate (the model host, the chunker,
the embedding model, the vector index), and in return the model, the retrieval, and the data all stay
inside your AWS account. That in-account boundary is what a regulated medical deployment actually uses,
and because every path already runs through `run_medassist`, the guardrails, the trace, and the budget
keep observing the agent exactly as before, now over Bedrock.

**Coordination with Video 12**: `before/app` of this epilogue equals `after/app` of video_12
byte-for-byte (the master reconciles this). It carries IN the exact artifacts video_12 produced:
`medassist.agent.medassist.build_medassist` / `run_medassist` / `default_tools` / `remote_retrieve`,
`medassist.agent.graph.build_agent` / `run_agent` / `_model_string` / `DEFAULT_TOOLS`,
`medassist.agent.system_prompt.SYSTEM_PROMPT`, `medassist.agent.policy.grounding_policy`,
`medassist.agent.routing.route_source` / `dispatch_retrieval`,
`medassist.agent.budget.budget_guard` / `BudgetConfig` / `BudgetReport`,
`medassist.memory.pii_filter.safe_to_remember`,
`medassist.guardrails.policy.check_input` / `check_output`,
`medassist.observability.trace.request_trace` / `reset_traces` / `get_trace_tree`,
`medassist.rag.retrieve.public_retrieve` / `retrieve` / `get_index` / `set_index`,
`medassist.config.get_settings` / `DEFAULT_MODEL_ID` / `DEFAULT_RETRIEVAL_SOURCE`,
`medassist.eval.probes.PROBES`, `medassist.eval.scorecard.score_probes`, `medassist.app.respond`. Beat
4 of every concept changes config or adds one new backend keyed by these exact names; it never
reinvents them. `app_artifact_in` of this epilogue equals `app_artifact_out` of video_12.

**Coordination with Module 5**: this epilogue closes Module 4. The integrated agent is now coherent and
(here) runs entirely in-account. It names that the OPTIONAL specialist slots (already wired by
`build_medassist(specialists=...)`) are filled by Module 5's summarizer and classifier, which then get
imported onto Bedrock in the Module 5 epilogue; it does not build those here.

**Key decisions:**
- **Environment**: local + Google Colab; this epilogue uses AWS Bedrock through LiteLLM (the model) and
  boto3 (the Knowledge Base). No SageMaker, no console clickops in the teaching cells. The Knowledge
  Base build (S3 upload, create KB, ingestion) is explained as the Module 3 epilogue already showed it;
  the app-code delta the learner ships is the `bedrock_retrieve` query path, the `"bedrock"` config
  branch, and the Bedrock model string, which is what the unit layer tests with boto3 and LiteLLM
  mocked.
- **LLM**: Claude on Bedrock. The LiteLLM `chat` path uses the model string
  `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` (a cross-region inference profile id; the `us.`
  prefix is REQUIRED or Bedrock raises a ValidationException about on-demand throughput), routed through
  the Bedrock converse route. The react-agent path is the one subtlety to teach: `_model_string()`
  converts the first `/` to `:`, and LangGraph `init_chat_model` infers the provider from that prefix.
  The legacy `bedrock:` prefix resolves to `ChatBedrock`, which does NOT support tool calling cleanly;
  the react agent needs tool calling, so the config string for the AGENT path is
  `bedrock_converse/us.anthropic.claude-haiku-4-5-20251001-v1:0`, which `_model_string()` turns into
  `bedrock_converse:us.anthropic...`, resolving to `ChatBedrockConverse` (full Claude tool calling).
  One config string covers each consumer; this is the validated nuance to call out on camera.
- **Library choices**: litellm (already pinned) + boto3 (`!pip install -q -U boto3`, the
  `bedrock-agent-runtime` retrieve client; ships in 1.43.x) + langchain-aws
  (`!pip install -q -U langchain-aws`, the Bedrock chat-model provider that backs the converse route on
  the react-agent path). The app's langgraph / faiss / sentence-transformers / haystack / mem0 / gradio
  are unchanged and stay for the local and remote paths and the non-Bedrock build.
- **Credentials / region**: boto3 and LiteLLM read `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and the
  Region from the environment. NOTE: LiteLLM reads `AWS_REGION_NAME` for Bedrock routing (setting only
  `AWS_REGION` makes Bedrock routing fail even with valid credentials); boto3 reads
  `AWS_DEFAULT_REGION`; we set both. Keep the getpass habit from the OpenAI key, applied to the AWS
  credentials. Do NOT pass an `api_key` for Bedrock; it breaks the AWS credential chain. The model and
  the Knowledge Base must live in a covered Region for the HIPAA path.
- **Dataset / source choices**: the SAME MedQA 18-textbook corpus the local FAISS index uses, referenced
  from repo-root `assets/medical_textbooks/` (not copied). For the KB path the corpus is uploaded ONCE
  to S3 and the KB ingests it from there (shown as in the Module 3 epilogue). Tiny fixtures live under
  `tests/`.
- **App artifact**: carried IN = [build_medassist, run_medassist, default_tools, remote_retrieve,
  build_agent, run_agent, _model_string, DEFAULT_TOOLS, SYSTEM_PROMPT, grounding_policy, route_source,
  dispatch_retrieval, budget_guard, BudgetReport, safe_to_remember, check_input, check_output,
  request_trace, reset_traces, get_trace_tree, public_retrieve, retrieve, get_settings,
  DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, score_probes, PROBES, respond]; produced OUT = the SAME
  artifacts, PLUS new `medassist/rag/bedrock_kb.py` `bedrock_retrieve`, a `"bedrock"` branch in
  `rag/retrieve.public_retrieve`, and config additions (`DEFAULT_KB_ID` / `MEDASSIST_BEDROCK_KB_ID`, the
  AWS Region, and `DEFAULT_MODEL_ID` settable to a `bedrock/...` or `bedrock_converse/...` string). No
  agent / tool / routing / policy / memory / guardrail / trace / budget body is rewritten.
- **Diagram index** (one entry per concept, diagrams are the primary teaching device):
  - Diagram slug: `medassist_split_vs_in_account.mmd`
  - Diagram path: `plans/module4/video_epilogue/diagrams/medassist_split_vs_in_account.mmd`
  - Description: two columns. LEFT "split today" (what Module 4 built): the one integrated agent
    (`run_medassist` -> graph -> tools / routing / policy / memory / guardrails / trace / budget) is
    in-account, but two arrows leave the account: the model call goes out to the OpenAI API, and
    public-corpus retrieval goes to the local FAISS index on a laptop or to Pinecone (a third-party
    cloud). RIGHT "in-account" (this epilogue): the SAME agent, but the model arrow now points to Claude
    on Bedrock and the retrieval arrow points to a Bedrock Knowledge Base; a trust boundary box labeled
    "your AWS account" wraps the model, the Knowledge Base, and the data. Annotate that ONLY config
    changed: the graph, tools, routing, policy, memory, guardrails, trace, and budget boxes are
    identical on both sides.
  - Diagram slug: `medassist_two_config_seams.mmd`
  - Diagram path: `plans/module4/video_epilogue/diagrams/medassist_two_config_seams.mmd`
  - Description: the two config seams that absorb the swap. SEAM 1 (model): `config.DEFAULT_MODEL_ID`
    flows to two consumers - `llm.client.chat` -> `litellm.completion(model="bedrock/us.anthropic...")`
    (used as-is, the converse route), and `agent.graph._model_string` converts the first `/` to `:`
    giving `bedrock_converse:us.anthropic...` for `init_chat_model` on the react-agent path (the
    converse provider, which supports Claude tool calling). SEAM 2 (retrieval): `config.retrieval_source`
    selects `public_retrieve`'s branch - "local" FAISS, "remote" Pinecone, or the NEW "bedrock" branch
    calling `bedrock_kb.bedrock_retrieve` -> `bedrock-agent-runtime` Retrieve. Annotate the gotchas: the
    `us.` inference-profile prefix is required; LiteLLM reads AWS_REGION_NAME (not AWS_REGION); do not
    pass api_key for Bedrock; the agent path needs the `bedrock_converse` provider for tool calling.
    Both seams feed the ONE `run_medassist` entry point with no graph edit; everything downstream
    (graph, tools, routing, policy, memory, guardrails, trace, budget) is untouched.
  - Diagram slug: `medassist_parity_and_boundary.mmd`
  - Diagram path: `plans/module4/video_epilogue/diagrams/medassist_parity_and_boundary.mmd`
  - Description: PARITY (top): the same `eval.probes.PROBES` set run through `score_probes` twice - once
    with config on OpenAI/local, once with config on Bedrock/KB - producing two answer columns that
    should match per probe, plus a `BudgetReport` (cost_usd, latency_s, total_tokens) read from LiteLLM
    for the Bedrock run (LiteLLM returns `response_cost` for Bedrock too, so `budget_guard` keeps
    working). BOUNDARY (bottom): a trust boundary around Bedrock (the model), the Knowledge Base, the
    embedding model, the vector index, and the S3 corpus, labeled "your AWS account". Arrows to outside
    vendors (the OpenAI API; Pinecone) are crossed out. Labels: customer content encrypted at rest
    in-Region, model providers have no access to your prompts or Bedrock logs, your data is not used to
    train models, Bedrock is HIPAA eligible, a signed AWS BAA is required, scope the KB service role and
    the caller to least privilege. The guardrails, trace, and budget still wrap the request unchanged.
    This is the in-account boundary VE.3 documents.

## App Delta

What `before/app/` already contains (== video_12 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` - `build_medassist(tools=None, specialists=None)` (the one entry point
  wiring tools + memory + guardrails on the Module 3 `build_agent`), `run_medassist(user_message)` (the
  one answer contract; applies `check_input` / `check_output` on every path), `default_tools()` (web +
  local RAG + remote RAG + utilities, optional specialist slots), `remote_retrieve(query)`.
- `medassist/agent/graph.py` - `build_agent(tools=None, prompt=SYSTEM_PROMPT)` builds the LangGraph react
  agent via `create_react_agent(_model_string(), tools=..., prompt=...)`; `run_agent`; `DEFAULT_TOOLS`;
  `_model_string()` reads `get_settings().model_id` and, if it contains `:` or `/`, converts the first
  `/` to `:` (else prefixes `openai:`).
- `medassist/agent/system_prompt.py` - `SYSTEM_PROMPT` (persona, scope, tool policy, refusals).
- `medassist/agent/policy.py` - `grounding_policy()` (retrieve-first, cite, web-fallback, refuse).
- `medassist/agent/routing.py` - `route_source(question)` / `dispatch_retrieval(...)`.
- `medassist/agent/budget.py` - `budget_guard()`, `BudgetConfig`, `BudgetReport` (cost from LiteLLM
  `response_cost` / `usage`; latency from `time.perf_counter()`).
- `medassist/memory/pii_filter.py` - `safe_to_remember(text)` (blocks private-file PII from memory).
- `medassist/guardrails/policy.py` - `check_input` / `check_output`.
- `medassist/observability/trace.py` - `request_trace`, `reset_traces`, `get_trace_tree` (one end-to-end
  span tree per request).
- `medassist/rag/retrieve.py` - `retrieve(query, k)` over the local FAISS index (cached via `get_index`
  / `set_index`) and `public_retrieve(query, k)` that routes on `get_settings().retrieval_source`
  ("remote" -> `remote.remote_retrieve`, else local `retrieve`).
- `medassist/rag/remote.py` - the Pinecone + Haystack public-corpus store (`remote_retrieve`, ...).
- `medassist/llm/client.py` - `chat(messages)` / `chat_with_tools(messages, tools)` ->
  `litellm.completion(model=get_settings().model_id, ...)`.
- `medassist/config.py` - `get_settings()` returns `Settings(model_id, ..., retrieval_source,
  pinecone_*)`; `DEFAULT_MODEL_ID = "openai/gpt-4o-mini"`; `DEFAULT_RETRIEVAL_SOURCE = "local"`;
  `model_id` overridable via `MEDASSIST_MODEL_ID`; `retrieval_source` via `MEDASSIST_RETRIEVAL`.
- `medassist/eval/probes.py` (`PROBES`) and `medassist/eval/scorecard.py` (`score_probes`).
- `medassist/app.py` - `respond(message, history)` drives `run_medassist`; the Gradio UI; no auto-launch
  on import.

What `after/app/` must add this video (two config seams, one new module + one config branch, no body
rewrite):
- New `medassist/rag/bedrock_kb.py`:
  - `bedrock_retrieve(query, k=5) -> list[dict]` builds a `bedrock-agent-runtime` client and calls
    `retrieve(knowledgeBaseId=<kb id from config>, retrievalQuery={"text": query},
    retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}})`, then maps each
    `retrievalResults` item to `{"source": basename(item["location"]["s3Location"]["uri"]),
    "text": item["content"]["text"], "score": float(item.get("score", 0.0))}`. Same shape as
    `faiss_store.search` and `remote.remote_retrieve`, so callers do not change. The KB id comes from
    `config.get_settings()`.
- Edit `medassist/rag/retrieve.py` `public_retrieve` to add a `"bedrock"` branch BY EXACT NAME: if
  `get_settings().retrieval_source == "bedrock"`, lazily import `medassist.rag.bedrock_kb` and return
  `bedrock_kb.bedrock_retrieve(query, k=k)`; the existing "remote" and local branches are unchanged.
- Edit `medassist/config.py` to add the KB id / region settings (`DEFAULT_KB_ID` None by default, read
  `MEDASSIST_BEDROCK_KB_ID` and the AWS region), so `retrieval_source` may now be "local" / "remote" /
  "bedrock" and `model_id` may be a `bedrock/...` or `bedrock_converse/...` string. No NEW seam is
  introduced; both seams already exist (`model_id`, `retrieval_source`).
- The MODEL seam: setting `MEDASSIST_MODEL_ID=bedrock_converse/us.anthropic.claude-haiku-4-5-20251001-v1:0`
  re-points the model with no code edit (the `bedrock_converse` provider gives the agent path tool
  calling; the LiteLLM `chat` path also accepts the `bedrock/...` converse form). `llm.client.chat`,
  `agent.graph._model_string`, `build_agent`, `run_agent`, and `run_medassist` are UNCHANGED.
- `medassist/agent/medassist.py` (`build_medassist` / `run_medassist`), the routing, the policy, mem0,
  the guardrails, the trace, the budget, `respond`, and the scorecard are all UNCHANGED. They call
  `public_retrieve` and the model by name; flipping config to "bedrock" and a `bedrock...` model string
  is what re-points them, with no graph edit.
- `app_artifact_in` = [build_medassist, run_medassist, default_tools, remote_retrieve, build_agent,
  run_agent, _model_string, DEFAULT_TOOLS, SYSTEM_PROMPT, grounding_policy, route_source,
  dispatch_retrieval, budget_guard, BudgetReport, safe_to_remember, check_input, check_output,
  request_trace, reset_traces, get_trace_tree, public_retrieve, retrieve, get_settings,
  DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, score_probes, PROBES, respond]
- `app_artifact_out` = the SAME artifacts PLUS `bedrock_kb.bedrock_retrieve`, the `"bedrock"` branch in
  `public_retrieve`, and config `DEFAULT_KB_ID` / `MEDASSIST_BEDROCK_KB_ID` + region, with
  `DEFAULT_MODEL_ID` settable to a Bedrock string. No body rewrite.

This mirrors the DoD epilogue rows VE.1 (`config` switches the model to `bedrock/...` and retrieval to a
Bedrock KB with no change to the graph, tools, routing, memory, or guardrails), VE.2 (the integrated
agent runs end to end on the Bedrock config; test with boto3 + Bedrock mocked returns fixture
passages), and VE.3 (parity check + cost note: the full probe set on the Bedrock build matches the
OpenAI build; data stays in-account, the HIPAA-aligned configuration).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Problem-first sequence (the pain
of a split deployment, the two seams that absorb the swap, the model on Bedrock, retrieval in a KB, the
parity run, the trust boundary, the payoff):

- Slide 1: Title - "MedAssist Module 4 Epilogue: The Whole MedAssist on Bedrock". One line: the same
  coherent agent, now with the model and the retrieval inside one AWS account, the path that fits HIPAA.
- Slide 2 (the pain): "Our agent is coherent, but it is split across vendors". Module 4 made the brain
  one system, yet two arrows still leave the account: the model call goes to the OpenAI API and
  public-corpus retrieval goes to a laptop's FAISS index or to Pinecone. For regulated medical data,
  where the model runs and where the data lives is the hard part. Felt problem, no code.
- Slide 3 (the two seams): "Two config seams already absorb the swap". Carries the
  `medassist_two_config_seams` diagram: the model is behind LiteLLM (`config.DEFAULT_MODEL_ID`) and
  retrieval is behind one switch (`config.retrieval_source` + `public_retrieve`). Pointing both at AWS
  is config, because both seams were built in earlier modules.
- Slide 4 (the model on Bedrock): "Claude on Bedrock is one model string". Set
  `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` (the `us.` cross-region profile prefix is
  required). The react-agent path needs tool calling, so it uses the `bedrock_converse` provider
  (`ChatBedrockConverse`), not the legacy `bedrock` one. Credentials and Region come from the
  environment (`AWS_REGION_NAME` for LiteLLM, `AWS_DEFAULT_REGION` for boto3); no api_key for Bedrock.
- Slide 5 (retrieval in a KB): "Retrieval becomes a Bedrock Knowledge Base". As the Module 3 epilogue
  showed, the corpus lives in S3 and the KB does chunking, embedding, and indexing in-account. Here we
  add the one `"bedrock"` branch in `public_retrieve` calling `bedrock_kb.bedrock_retrieve`, returning
  the same `{source, text, score}` contract.
- Slide 6 (only config changed): "The graph never moved". Carries the `medassist_split_vs_in_account`
  diagram: the same agent, the same tools, routing, policy, memory, guardrails, trace, and budget; only
  the model arrow and the retrieval arrow now point in-account.
- Slide 7 (the parity run): "Prove it: the same probe set, the same answers". Carries the
  `medassist_parity_and_boundary` diagram (parity half). Run `score_probes` over the full `PROBES` set
  on the Bedrock build and compare to the OpenAI build. Parity, plus a cost note (LiteLLM reports
  `response_cost` per call for Bedrock too, so the budget keeps working). This is VE.3.
- Slide 8 (trust boundary + bridge): "Why a medical team picks in-account". Carries the
  `medassist_parity_and_boundary` diagram (boundary half): the model, the KB, the embedding model, the
  index, and the corpus all inside your AWS account; encrypted at rest in-Region; model vendors cannot
  see your prompts or logs; your data is not used to train models; Bedrock is HIPAA eligible under a
  signed BAA; least privilege on the KB role. The optional specialist slots
  (`build_medassist(specialists=...)`) are filled by Module 5's summarizer and classifier next, then
  imported onto Bedrock in the Module 5 epilogue.

## Deliverables

- **Before notebook (unsolved)**: `module_4/epilogue/before/notebooks/bedrock_whole.ipynb`
- **After notebook (solved)**:    `module_4/epilogue/after/notebooks/bedrock_whole.ipynb`
- **Before app (full copy)**:     `module_4/epilogue/before/app/`  (== video_12 after/app)
- **After app (full copy)**:      `module_4/epilogue/after/app/`
- **Before slides (HTML deck)**:  `module_4/epilogue/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab setup (install boto3 + langchain-aws, AWS creds + Region via getpass) | 4 min | Code (runnable) |
| Section 1: Concept 1 - the split deployment and the two config seams | 10 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept 2 - the model on Bedrock through LiteLLM | 11 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept 3 - retrieval in a KB, the parity run, and the trust boundary | 11 min | Problem + Diagram + 2 live-fill cells |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook file: `bedrock_whole.ipynb`. The before notebook ships every teaching code cell as a bare
`# None`; the after notebook fills each one with the runnable reference shown under "AFTER fill". Setup
cells (installs, imports, credentials) are fully runnable in BOTH notebooks. This is the Module 4
Bedrock epilogue: the model is already behind LiteLLM and public-corpus retrieval already routes through
`public_retrieve`, so the teaching cells are about pointing BOTH config seams at AWS and proving the one
integrated agent runs unchanged, not about rewriting the agent.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Module 4 Epilogue: The Whole MedAssist on Bedrock 🏥☁️

## What we build in this video

We take the ONE coherent MedAssist agent we finished in Module 4 and run it entirely inside one AWS
account. Two seams from earlier modules make this a config change, not a rewrite: the model is behind
LiteLLM (`config.DEFAULT_MODEL_ID`) and public-corpus retrieval is behind one switch
(`config.retrieval_source` + `public_retrieve`). We point the model at Claude on Bedrock with one model
string, and we point retrieval at a Bedrock Knowledge Base by adding ONE module
(`medassist/rag/bedrock_kb.py`) and a one-line `"bedrock"` branch in `public_retrieve`. The LangGraph
graph, the tools, the routing, the policy, mem0, the guardrails, the trace, and the budget all run
unchanged.

## Learning objectives

By the end of this video you will be able to:
- Explain why a medical team runs the whole agent inside its own AWS account (the model, the retrieval,
  and the data stay in-account, encrypted at rest, and Bedrock is HIPAA eligible under a signed BAA).
- Point MedAssist's model at Claude on Bedrock with one LiteLLM model string, and know the one nuance
  the react-agent path needs (the `bedrock_converse` provider for tool calling, the `us.` prefix, and
  `AWS_REGION_NAME`).
- Point public-corpus retrieval at a Bedrock Knowledge Base by adding one config branch that returns the
  same `{source, text, score}` contract MedAssist already uses.
- Run the SAME integrated agent on the Bedrock config and check parity against the OpenAI build with the
  existing probe scorecard.

MedAssist is informational, not diagnostic. It answers from the medical corpus and never gives
personalized diagnosis or dosing. The corpus is OCR-derived textbook text, so minor scanning artifacts
are expected.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab) ⚙️

We install boto3 (the `bedrock-agent-runtime` client for querying the Knowledge Base) and langchain-aws
(the Bedrock chat-model provider the react agent uses on the converse route), then set our AWS
credentials and Region with getpass, the same habit we used for the OpenAI key. These setup cells are
fully written and runnable. Only the teaching cells later are left blank for me to fill on camera.

One Region nuance to remember: LiteLLM reads `AWS_REGION_NAME` for Bedrock routing, while boto3 reads
`AWS_DEFAULT_REGION`. We set both so the model path and the Knowledge Base path agree.
```

## Cell 2 - Code: Installs (fully runnable, both notebooks)

```python
# The app already depends on litellm, langgraph, faiss, sentence-transformers, haystack, mem0, gradio.
# For the in-account build we add two libraries:
#   boto3          - the bedrock-agent-runtime client used to query the Knowledge Base (Retrieve API)
#   langchain-aws  - the Bedrock chat-model provider behind the agent path's converse route (tool calls)
!pip install -q -U boto3 langchain-aws
```

## Cell 3 - Code: Imports, AWS credentials via getpass, Region (fully runnable, both notebooks)

```python
import os
import getpass
import boto3

# Keep the same getpass habit we used for the OpenAI key, now applied to AWS credentials.
# Never hardcode these in a notebook. boto3 and LiteLLM read them from the environment.
os.environ["AWS_ACCESS_KEY_ID"] = getpass.getpass("AWS Access Key ID: ")
os.environ["AWS_SECRET_ACCESS_KEY"] = getpass.getpass("AWS Secret Access Key: ")

# Region gotcha: LiteLLM reads AWS_REGION_NAME for Bedrock; boto3 reads AWS_DEFAULT_REGION. Set BOTH.
# Setting only AWS_REGION makes LiteLLM's Bedrock routing fail even with valid credentials.
REGION = "us-east-1"  # a covered Region for the HIPAA path
os.environ["AWS_REGION_NAME"] = REGION
os.environ["AWS_DEFAULT_REGION"] = REGION

# A Knowledge Base id you created in this account (built as in the Module 3 epilogue). Set it for demos.
KB_ID = "REPLACE_WITH_YOUR_KNOWLEDGE_BASE_ID"
print("Region:", REGION)
print("boto3 version:", boto3.__version__)
```

## Cell 4 - Markdown: What are we building today?

```markdown
## What are we building today? 🔁

Right now MedAssist is one coherent agent, but it is split across vendors: the model call goes out to
the OpenAI API and public-corpus retrieval goes to a local FAISS index or to Pinecone (outside the
account). We are going to run the WHOLE agent inside one AWS account, which is what a medical deployment
needs. We will:

1. See the split today and the two config seams that already absorb the swap (the model behind LiteLLM,
   retrieval behind `public_retrieve`).
2. Point the model at Claude on Bedrock with one model string, and handle the one nuance the
   react-agent path needs.
3. Point retrieval at a Bedrock Knowledge Base with one config branch, then run the SAME agent and check
   parity with the existing scorecard.

Because both seams already exist, this is two config changes plus one new retrieval module, not a new
agent.
```

## Cell 5 - Markdown: Concept 1, Beat 1 (Problem) - the agent is coherent but split across vendors

```markdown
## Concept 1: The split deployment and the two config seams 🧭

### The problem

Module 4 made MedAssist one coherent agent: one entry point (`run_medassist`), one prompt, one policy,
one router, one trace, one budget. But two arrows still leave the AWS account. The model call goes out
to the OpenAI API, and public-corpus retrieval goes to a local FAISS index on a laptop or to Pinecone
(a third-party cloud). For a hospital or insurer the real question is where the model runs and where the
medical text lives. Let's look at exactly which two config values point those arrows outside, so we can
feel what moving them in-account changes (and what it does not).

<!-- on camera: open config.py; point at DEFAULT_MODEL_ID (openai/gpt-4o-mini) and
DEFAULT_RETRIEVAL_SOURCE (local); say "these two values are the only things that leave the account;
the agent itself does not care" -->
```

## Cell 6 - Code: Concept 1, Beat 1 (optional naive code, fully runnable) - show the two seams today

```python
# Show the two config seams that currently point MedAssist outside the AWS account.
from medassist.config import get_settings

s = get_settings()
print("model seam     :", s.model_id)          # openai/gpt-4o-mini -> the OpenAI API
print("retrieval seam :", s.retrieval_source)  # local (FAISS on a laptop) or remote (Pinecone)
# Everything else (the graph, tools, routing, policy, memory, guardrails, trace, budget) reads through
# run_medassist and never names a provider. Moving these two values is the whole job.
```

## Cell 7 - Markdown: Concept 1, Beat 2 (Diagram) - split today vs in-account

```markdown
### How the two seams change the picture

<!-- DIAGRAM: two columns. LEFT "split today" (what Module 4 built): the one integrated agent
(run_medassist -> graph -> tools / routing / policy / memory / guardrails / trace / budget) is
in-account, but two arrows leave the account: the model call goes out to the OpenAI API, and
public-corpus retrieval goes to the local FAISS index on a laptop or to Pinecone. RIGHT "in-account":
the SAME agent, but the model arrow now points to Claude on Bedrock and the retrieval arrow points to a
Bedrock Knowledge Base; a trust boundary box labeled "your AWS account" wraps the model, the KB, and the
data. Annotate that ONLY config changed: the graph, tools, routing, policy, memory, guardrails, trace,
and budget boxes are identical on both sides -->

[View diagram: split today vs in-account](../../../../plans/module4/video_epilogue/diagrams/medassist_split_vs_in_account.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the same agent on both sides; only the model arrow and the retrieval arrow move
in-account. That is what makes this a config change, not a rewrite.
```

## Cell 8 - Markdown: Concept 1, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: confirm the model is behind LiteLLM and retrieval is behind one switch

Before we touch AWS, let's prove the two seams are really single points. We import `llm.client` and
`rag.retrieve` and show that `chat` reads its model from `get_settings().model_id`, and that
`public_retrieve` branches on `get_settings().retrieval_source`. No provider name is hardcoded anywhere
in between. This is the seam in isolation, no Bedrock yet.

<!-- on camera: read the source of public_retrieve and llm.client.chat; point out the only provider
decision is the config value; say "this is why two config changes is the whole migration" -->
```

## Cell 9 - Code: Concept 1, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Confirm both seams are single config-driven points, standalone (no Bedrock, no agent built).
import inspect
from medassist.llm import client
from medassist.rag import retrieve as retrieve_mod
from medassist.config import get_settings

print("chat reads the model from config:",
      "get_settings().model_id" in inspect.getsource(client.chat))
print("public_retrieve branches on the source:",
      "retrieval_source" in inspect.getsource(retrieve_mod.public_retrieve))
print("current model seam    :", get_settings().model_id)
print("current retrieval seam:", get_settings().retrieval_source)
# Neither names a provider directly; the config value is the only decision. That is the seam.
```

## Cell 10 - Markdown: Concept 1, Beat 4 (app-build lead-in) - add the bedrock_kb module skeleton

```markdown
### Now we add this to MedAssist: a bedrock_kb module that returns our passage contract

We start the real change by adding `medassist/rag/bedrock_kb.py` with a `bedrock_retrieve(query, k)`
that will return the SAME `{source, text, score}` shape that `faiss_store.search` and
`remote.remote_retrieve` already return, so `public_retrieve` and the agent's `retrieve` tool do not
change. In this beat we write the function shell and read the Knowledge Base id from `config`
(`get_settings`), exactly like every other backend. We finish the actual Retrieve call in Concept 3.

<!-- on camera: create bedrock_kb.py; stress the return shape must match the other retrievers exactly so
public_retrieve and the retrieve tool stay untouched; pull the KB id from get_settings() -->
```

## Cell 11 - Code: Concept 1, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Start medassist/rag/bedrock_kb.py: the same passage contract, backed (in Concept 3) by a Bedrock KB.
import os
from medassist.config import get_settings


def _kb_id() -> str:
    # The Knowledge Base id comes from config (MEDASSIST_BEDROCK_KB_ID), like every other backend.
    kb_id = get_settings().bedrock_kb_id
    if not kb_id:
        raise RuntimeError("MEDASSIST_BEDROCK_KB_ID is not set; cannot query the Bedrock Knowledge Base.")
    return kb_id


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    # Finished in Concept 3: call the Retrieve API and map results to {source, text, score}.
    # For now, prove the contract and the config wiring hold.
    _ = _kb_id()
    return []  # replaced by the real Retrieve call in Cell 21


# Same shape as faiss_store.search / remote.remote_retrieve, so public_retrieve will not change.
print("bedrock_retrieve defined; KB id from config:", os.environ.get("MEDASSIST_BEDROCK_KB_ID"))
```

## Cell 12 - Markdown: Concept 2, Beat 1 (Problem) - the model still calls out to OpenAI

```markdown
## Concept 2: The model on Bedrock through LiteLLM 🤖

### The problem

The first arrow that leaves the account is the model call: every turn goes to the OpenAI API. We want
Claude on Bedrock instead, so the model runs inside our account. The model is already behind LiteLLM, so
in principle this is one model string. But there is a real nuance: the react agent calls tools, and the
way LangGraph resolves a `bedrock` model string matters. Let's see the model call go out today, then fix
the seam the right way for an agent that calls tools.

<!-- on camera: call llm.client.chat with the current config; point out the call goes to OpenAI; say
"we want this to be Claude on Bedrock, in our account, with no agent edit" -->
```

## Cell 13 - Markdown: Concept 2, Beat 2 (Diagram) - the two config seams and where the model flows

```markdown
### How the model seam flows to two consumers

<!-- DIAGRAM: the two config seams that absorb the swap. SEAM 1 (model): config.DEFAULT_MODEL_ID flows
to two consumers - llm.client.chat -> litellm.completion(model="bedrock/us.anthropic...") (used as-is,
the converse route), and agent.graph._model_string converts the first / to : giving
bedrock_converse:us.anthropic... for init_chat_model on the react-agent path (the converse provider,
which supports Claude tool calling). SEAM 2 (retrieval): config.retrieval_source selects
public_retrieve's branch - local FAISS, remote Pinecone, or the NEW bedrock branch calling
bedrock_kb.bedrock_retrieve. Annotate gotchas: the us. inference-profile prefix is required; LiteLLM
reads AWS_REGION_NAME (not AWS_REGION); do not pass api_key for Bedrock; the agent path needs the
bedrock_converse provider for tool calling. Both seams feed the ONE run_medassist entry point with no
graph edit -->

[View diagram: the two config seams](../../../../plans/module4/video_epilogue/diagrams/medassist_two_config_seams.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the model seam has two consumers: the LiteLLM `chat` path and the react-agent path
through `_model_string`. The agent path needs the converse provider so Claude can call tools.
```

## Cell 14 - Markdown: Concept 2, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: one Claude-on-Bedrock call through LiteLLM

Let's make ONE model call to Claude on Bedrock with LiteLLM directly, standalone. We call
`litellm.completion` with the `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` model string and a
single user message, and read the reply. This proves our credentials and Region reach Bedrock and the
model answers, before we touch the agent. No api_key is passed: LiteLLM uses the AWS credential chain.

<!-- on camera: call litellm.completion with the bedrock/us.anthropic... string; note the us. prefix is
the cross-region inference profile and is required; note AWS_REGION_NAME was set in setup -->
```

## Cell 15 - Code: Concept 2, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# One Claude-on-Bedrock call through LiteLLM, standalone (no MedAssist agent here).
import litellm

# The us. prefix is the cross-region inference profile and is REQUIRED for these Claude models on
# Bedrock; without it Bedrock raises a ValidationException about on-demand throughput.
BEDROCK_MODEL = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"

resp = litellm.completion(
    model=BEDROCK_MODEL,
    messages=[{"role": "user", "content": "In one sentence, what is hypertension?"}],
)
print(resp.choices[0].message.content)
# No api_key passed: LiteLLM read AWS creds + AWS_REGION_NAME from the environment. This ran on Bedrock.
```

## Cell 16 - Markdown: Concept 2, Beat 4 (app-build lead-in) - point the agent's model at Bedrock by config

```markdown
### Now we add this to MedAssist: switch the model seam to Bedrock, no agent edit

Now we flip the model seam for the real agent. We set `MEDASSIST_MODEL_ID` to the Bedrock string and
build the agent with the existing `build_agent` / `run_agent` by name. The one nuance: the react agent
calls tools, and `_model_string()` converts `bedrock/...` to `bedrock:...`, which LangGraph resolves to
the legacy `ChatBedrock` (no clean tool calling). So for the agent path we use the
`bedrock_converse/...` form, which `_model_string()` turns into `bedrock_converse:...`, resolving to
`ChatBedrockConverse` (full Claude tool calling). We do NOT touch `build_agent`, `_model_string`, or any
tool.

<!-- on camera: set MEDASSIST_MODEL_ID=bedrock_converse/us.anthropic...; show _model_string() returns
bedrock_converse:us.anthropic...; run_agent a tool-using question; stress nothing in the graph changed -->
```

## Cell 17 - Code: Concept 2, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Switch the agent's model seam to Claude on Bedrock by config; run the SAME agent. No graph edit.
import os
from medassist.agent import graph

# Agent path uses the bedrock_converse provider so Claude can call tools; _model_string converts / to :
os.environ["MEDASSIST_MODEL_ID"] = "bedrock_converse/us.anthropic.claude-haiku-4-5-20251001-v1:0"
print("init_chat_model string for the agent:", graph._model_string())  # bedrock_converse:us.anthropic...

answer = graph.run_agent("What is the first line treatment for hypertension?")
print(answer)
# build_agent, _model_string, and every tool are unchanged; only config moved the model to Bedrock.
```

## Cell 18 - Markdown: Concept 3, Beat 1 (Problem) - retrieval still leaves the account

```markdown
## Concept 3: Retrieval in a Knowledge Base, the parity run, and the trust boundary ✅

### The problem

The model now runs in-account, but the second arrow still leaves it: public-corpus retrieval goes to the
local FAISS index or to Pinecone. We want the agent to retrieve from a Bedrock Knowledge Base (as the
Module 3 epilogue built) WITHOUT touching the graph, the tools, the routing, mem0, or the guardrails.
And we want to be honest about why a medical team does all this: the trust boundary, and a parity check
that proves we did not change the answers. Let's finish `bedrock_retrieve`, add the one config branch,
run the SAME agent, and check parity.

<!-- on camera: open retrieve.py public_retrieve; show it already branches on retrieval_source for
remote; we add a bedrock branch the same way; the retrieve tool in graph.py does not change -->
```

## Cell 19 - Markdown: Concept 3, Beat 2 (Diagram) - parity and the in-account boundary

```markdown
### Why this matters: parity and the in-account picture

<!-- DIAGRAM: PARITY (top): the same eval.probes.PROBES set run through score_probes twice - once with
config on OpenAI/local, once with config on Bedrock/KB - producing two answer columns that should match
per probe, plus a BudgetReport (cost_usd, latency_s, total_tokens) read from LiteLLM for the Bedrock run
(LiteLLM returns response_cost for Bedrock too, so budget_guard keeps working). BOUNDARY (bottom): a
trust boundary around Bedrock (the model), the Knowledge Base, the embedding model, the vector index, and
the S3 corpus, labeled "your AWS account"; arrows to outside vendors (the OpenAI API; Pinecone) are
crossed out. Labels: customer content encrypted at rest in-Region, model providers have no access to your
prompts or Bedrock logs, your data is not used to train models, Bedrock is HIPAA eligible, a signed AWS
BAA is required, scope the KB service role and the caller to least privilege. The guardrails, trace, and
budget still wrap the request unchanged -->

[View diagram: parity and the in-account boundary](../../../../plans/module4/video_epilogue/diagrams/medassist_parity_and_boundary.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

This is the payoff for a medical team: the model, the retrieval, and the data all sit inside their own
AWS account, and the probe scorecard proves the answers did not change. That is the boundary VE.3
documents.
```

## Cell 20 - Markdown: Concept 3, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: finish bedrock_retrieve and route public_retrieve to Bedrock

Let's finish `bedrock_retrieve` with the `bedrock-agent-runtime` Retrieve API, then set
`MEDASSIST_RETRIEVAL=bedrock` and call `public_retrieve` directly. This confirms the Retrieve call maps
to our `{source, text, score}` contract and that the source switch sends the call to the Knowledge Base,
all before we run the whole agent.

<!-- on camera: call client.retrieve(knowledgeBaseId, retrievalQuery={'text': query},
retrievalConfiguration={'vectorSearchConfiguration': {'numberOfResults': k}}); map results to the same
dict shape; then set MEDASSIST_RETRIEVAL=bedrock and call public_retrieve -->
```

## Cell 21 - Code: Concept 3, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Finish bedrock_retrieve (Retrieve API -> {source, text, score}) and route public_retrieve to it.
import os
import boto3
from medassist.config import get_settings
from medassist.rag import retrieve as retrieve_mod


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    kb_id = get_settings().bedrock_kb_id
    if not kb_id:
        raise RuntimeError("MEDASSIST_BEDROCK_KB_ID is not set.")
    client = boto3.client("bedrock-agent-runtime")
    resp = client.retrieve(
        knowledgeBaseId=kb_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}},
    )
    results = []
    for item in resp.get("retrievalResults", []):
        uri = item.get("location", {}).get("s3Location", {}).get("uri", "knowledge-base")
        results.append(
            {
                "source": os.path.basename(uri),
                "text": item["content"]["text"],
                "score": float(item.get("score", 0.0)),
            }
        )
    return results


os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"   # the one switch: local | remote | bedrock
for p in retrieve_mod.public_retrieve("What is hypertension?", k=3):
    print(p["score"], p["source"], "->", p["text"][:80])
# public_retrieve sent the call to the Knowledge Base because retrieval_source == 'bedrock'.
```

## Cell 22 - Markdown: Concept 3, Beat 4 (app-build lead-in) - run the whole agent in-account and check parity

```markdown
### Now we add this to MedAssist: run the WHOLE agent in-account and check parity

Finally we run the SAME integrated agent fully in-account: model on Bedrock, retrieval in the Knowledge
Base. We keep `MEDASSIST_MODEL_ID` on the Bedrock string and `MEDASSIST_RETRIEVAL=bedrock`, then call the
existing `run_medassist` by name and run the existing `score_probes` over `PROBES`, comparing to the
OpenAI/local build. We do NOT touch `build_medassist`, the routing, the policy, mem0, the guardrails, the
trace, or the budget. The guardrails, the trace, and the budget keep observing the agent, now over
Bedrock; LiteLLM still reports `response_cost` so the budget keeps working.

<!-- on camera: keep config on Bedrock; call run_medassist and score_probes(PROBES); compare to the
OpenAI run; point out the graph, tools, routing, policy, memory, guardrails, trace, and budget are
identical; only the two seams moved -->
```

## Cell 23 - Code: Concept 3, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Run the WHOLE MedAssist agent in-account (model on Bedrock + retrieval in the KB) and check parity.
import os
from medassist.agent.medassist import run_medassist
from medassist.eval import probes, scorecard

os.environ["MEDASSIST_MODEL_ID"] = "bedrock_converse/us.anthropic.claude-haiku-4-5-20251001-v1:0"
os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"

# One end-to-end turn on the fully in-account build (guardrails + trace + budget wrap it, unchanged).
print(run_medassist("What is the first line treatment for hypertension?"))

# Parity: the same probe set, scored on the Bedrock build, compared to the OpenAI baseline.
card = scorecard.score_probes(probes.PROBES)
print(card)  # answers should match the OpenAI build per probe; cost/latency come from LiteLLM via budget
# No graph, tool, routing, policy, memory, guardrail, trace, or budget code changed; only the two seams.
```

## Cell 24 - Markdown: Wrap-up and bridge to Module 5

```markdown
## What MedAssist can do now, and what comes next 🎯

We moved the WHOLE integrated MedAssist agent inside one AWS account. The model now runs as Claude on
Bedrock and public-corpus retrieval runs in a Bedrock Knowledge Base, so the model, the retrieval, and
the data all stay in-account. We did it with two config seams (the LiteLLM model string and
`config.retrieval_source`) plus ONE new module (`medassist/rag/bedrock_kb.py`) and one config branch in
`public_retrieve`. The LangGraph graph, the tools, the routing, the policy, mem0, the guardrails, the
trace, and the budget all ran unchanged, and the probe scorecard confirmed parity with the OpenAI build.
That ease is the payoff for putting the model behind LiteLLM in Module 2 and retrieval behind one switch
in Module 3: pointing the whole agent at AWS is config, not a new agent.

Two take-homes to remember:
- Mind the Bedrock seams: the `us.` cross-region inference-profile prefix is required for these Claude
  models; LiteLLM reads `AWS_REGION_NAME` (not `AWS_REGION`) and uses the AWS credential chain (do not
  pass an api_key); and the react-agent path needs the `bedrock_converse` provider (`ChatBedrockConverse`)
  so Claude can call tools, not the legacy `bedrock` one.
- Keep it in-account and least privilege: customer content is encrypted at rest in-Region, model
  providers have no access to your prompts or Bedrock logs, and your data is not used to train models;
  for PHI you need a signed AWS BAA and a covered Region, and you scope the Knowledge Base service role
  and the caller to least privilege.

MedAssist is now coherent and runs entirely in-account. Module 5 adds the small fine-tuned helper models
(a summarizer and a classifier) that fill the optional specialist slots
(`build_medassist(specialists=...)`) and make MedAssist faster and cheaper at narrow jobs; the Module 5
epilogue then imports those specialists onto Bedrock too. That is where we go next.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has title with emoji + objectives)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (bedrock_kb.bedrock_retrieve, public_retrieve, config.retrieval_source / DEFAULT_KB_ID /
      MEDASSIST_BEDROCK_KB_ID, DEFAULT_MODEL_ID, _model_string, build_medassist, run_medassist,
      run_agent, score_probes, PROBES, respond)
- [ ] Colab setup: install (Cell 2) + imports + AWS creds via getpass + Region (Cell 3), all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 concepts, 3 diagram cells, 3 matching index entries)
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 11, 15, 17, 21, 23)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (public_retrieve, retrieval_source,
      get_settings, run_agent, run_medassist, _model_string, score_probes, PROBES)
- [ ] app_artifact_in / app_artifact_out stated in App Delta
- [ ] Slides outline present (8-slide before-side deck)
- [ ] Dataset referenced from assets/medical_textbooks/ (same MedQA corpus), uploaded once to S3; no
      copy into the app
- [ ] Library versions: boto3 current 1.43.x + langchain-aws (`!pip install -q -U boto3 langchain-aws`);
      Bedrock Claude model `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` (agent path uses the
      `bedrock_converse/...` form for tool calling)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to Module 5 (small fine-tuned helper models filling the specialist slots) in the wrap-up
- [ ] before/app == video_12 after/app recorded; app_artifact_in == video_12 app_artifact_out
- [ ] Two config seams + one new module + one config branch: no agent / tool / routing / policy /
      memory / guardrail / trace / budget body rewritten
- [ ] No SageMaker; the model is reached through LiteLLM and the Knowledge Base through boto3
      (bedrock-agent-runtime)
- [ ] Gotchas captured: `us.` inference-profile prefix required; LiteLLM reads AWS_REGION_NAME (not
      AWS_REGION); no api_key for Bedrock; agent path needs the bedrock_converse provider for tool calls

# RESEARCH VALIDATED (June 2026)

1. https://docs.litellm.ai/docs/providers/bedrock - LiteLLM routes Bedrock through `bedrock/`,
   `bedrock/converse/`, and `bedrock/invoke/` prefixes; Claude models on Bedrock are called with the
   provider-prefixed model string (e.g. `bedrock/us.anthropic.claude-...`) and LiteLLM reads AWS
   credentials and the Region from the environment rather than an api_key. This is the MODEL seam the
   epilogue flips by config.
2. https://support.gitlab.com/ (AI Gateway / LiteLLM Bedrock note) - setting only `AWS_REGION` causes
   LiteLLM's Bedrock routing to fail even when valid credentials are present; the correct variable for
   LiteLLM Bedrock routing is `AWS_REGION_NAME`. boto3 separately reads `AWS_DEFAULT_REGION`; the
   epilogue sets both so the model path and the KB path agree.
3. https://aws.amazon.com/about-aws/whats-new/ (Bedrock cross-region inference for Anthropic Claude) -
   Claude models on Bedrock are served through cross-region inference profiles whose ids carry a Region
   prefix such as `us.`; using the bare model id (without the `us.` profile prefix) raises a
   ValidationException about on-demand throughput, so the inference-profile id is required.
4. https://reference.langchain.com/python/langchain/init_chat_model/ - `init_chat_model` infers the
   provider from the model string prefix (e.g. `openai:...`); for Bedrock the inferred providers are
   `bedrock` (legacy ChatBedrock) and `bedrock_converse` (ChatBedrockConverse). The MedAssist agent path
   converts `bedrock_converse/...` to `bedrock_converse:...` via `_model_string()`.
5. https://community.latenode.com/ (LangChain Bedrock tool-calling) and
   https://github.com/langchain-ai/langchain-aws (ChatBedrockConverse) - the legacy `ChatBedrock`
   wrapper does not support tool calling cleanly; `ChatBedrockConverse` (the Converse API) is the one
   that supports Anthropic Claude tool calling, which the react agent (`create_react_agent`) requires.
   This is why the agent path uses the `bedrock_converse` provider, not `bedrock`.
6. https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Retrieve.html and
   https://docs.aws.amazon.com/boto3/latest/reference/services/bedrock-agent-runtime/client/retrieve.html
   - the `bedrock-agent-runtime` Retrieve API takes `knowledgeBaseId`, `retrievalQuery={"text": ...}`,
   and `retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}}`; each
   `retrievalResults` item carries `content.text`, `location.s3Location.uri`, and `score`, which map to
   MedAssist's `{source, text, score}` contract (vectorSearchConfiguration applies to a
   customer-configured KB).
7. https://aws.amazon.com/bedrock/security-compliance/ - Amazon Bedrock is HIPAA eligible; customer
   content is encrypted at rest in the Region where you use Bedrock; model providers have no access to
   your prompts, completions, or Bedrock logs; your content is not used to train the base models; using
   PHI requires a signed AWS BAA and operating only covered services in covered Regions. This is the
   in-account trust boundary VE.3 documents for the whole agent (model + retrieval).
8. https://docs.litellm.ai/docs/completion/token_usage - LiteLLM returns a per-call `response_cost` and
   the response `usage` (prompt/completion/total tokens) for Bedrock calls just as for OpenAI, so
   MedAssist's `budget_guard` / `BudgetReport` keep measuring cost and latency unchanged on the Bedrock
   build (the cost note in VE.3).
