# Module 4 Video epilogue: The Whole MedAssist on Bedrock - Cell-by-Cell Plan

slug: `bedrock-whole`
sub_folders: [app, notebooks, slides]

## Context

MedAssist at the end of Module 4 is ONE coherent agent. Module 4 was the integration module: it folded
the scattered parts from Modules 2 and 3 into a single entry point and solved the problems that only
appear once everything runs together. `medassist/agent/medassist.py` exposes `build_medassist()` (the
one place tools, memory, and guardrails are wired) and `run_medassist()` (the one answer contract the
Gradio app drives). Through that entry point the agent reaches the full tool set
(`default_tools()` -> web search, the public-corpus `retrieve`, the private `retrieve_local`,
`remote_retrieve`, the utilities), the one structured `SYSTEM_PROMPT` (`agent/system_prompt.py`), the
grounding/citation policy (`agent/policy.py` `grounding_policy`), source routing
(`agent/routing.py` `route_source` / `dispatch_retrieval`), the PII-safe memory write
(`memory/pii_filter.py` `safe_to_remember`), the whole-flow guardrails
(`guardrails/policy.py` `check_input` / `check_output`, applied inside `run_medassist`), one end-to-end
trace (`observability/trace.py` `request_trace`), and the cost/latency budget
(`agent/budget.py` `budget_guard` / `BudgetReport`). The same Gradio window from Module 1 is still the
front end through `medassist/app.py` `respond`; `eval/probes.py` and `eval/scorecard.py` `score_probes`
score the finished agent against the Module 1 baseline.

Two seams from earlier modules make this epilogue a configuration change, not a rewrite. The MODEL
seam (Module 2): every model call goes through LiteLLM, and the agent's model is selected by
`medassist/config.py` `DEFAULT_MODEL_ID` (a provider-prefixed LiteLLM string, default
`openai/gpt-4o-mini`), read on the agent path by `agent/graph.py` `_model_string()`, which converts the
first `/` to `:`. The RETRIEVAL seam (Module 3): public-corpus retrieval routes through
`rag/retrieve.py` `public_retrieve()` on `config.retrieval_source` (`"local"` the on-disk FAISS index,
`"remote"` the Pinecone + Haystack store). This epilogue points BOTH seams at AWS: the model becomes
Claude on Bedrock (one config string) and public-corpus retrieval becomes a Bedrock Knowledge Base
(one new module plus one config branch). The LangGraph graph, the tools, the routing, the policy,
mem0, and the guardrails all run unchanged.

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
`medassist.eval.probes.PROBES`, `medassist.eval.scorecard.score_probes`,
`medassist.app.respond`. Beat 4 of every concept changes config or adds one new backend keyed by these
exact names; it never reinvents them. `app_artifact_in` of this epilogue equals `app_artifact_out` of
video_12.

**Coordination with Module 5**: this epilogue closes Module 4. The integrated agent is now coherent
and (here) runs entirely in-account. It names that the OPTIONAL specialist slots (already wired by
`build_medassist(specialists=...)`) are filled by Module 5's summarizer and classifier, which then get
imported onto Bedrock in the Module 5 epilogue; it does not build those here.

**Key decisions:**
- **Environment**: local + Google Colab; this epilogue uses AWS Bedrock through LiteLLM (the model) and
  boto3 (the Knowledge Base). No SageMaker, no console clickops in the teaching cells. The Knowledge
  Base build (S3 upload, create KB, ingestion) is explained as the Module 3 epilogue already showed it;
  the app-code delta the learner ships is the `bedrock_retrieve` query path, the `"bedrock"` config
  branch, and the Bedrock model string, which is what the unit layer tests with boto3 and LiteLLM
  mocked.
- **LLM**: Claude on Bedrock via LiteLLM. Config model string
  `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` (a cross-region inference profile id; the `us.`
  prefix is REQUIRED or Bedrock raises a ValidationException about on-demand throughput). On the agent
  path the same id is read through `_model_string()`, which converts the first `/` to `:` giving
  `bedrock:us.anthropic...` (resolved by langchain-aws ChatBedrockConverse, which supports Claude tool
  calling, so the react agent runs unchanged). LiteLLM uses the Bedrock converse route.
- **Library choices**: litellm (already pinned) + boto3 (`!pip install -q -U boto3`, the
  `bedrock-agent-runtime` retrieve client; ships in 1.43.x) + langchain-aws
  (`!pip install -q -U langchain-aws`, the Bedrock chat-model provider for the agent path). The app's
  langgraph / faiss / sentence-transformers / haystack / mem0 / gradio are unchanged and stay for the
  local and remote paths and the non-Bedrock build.
- **Credentials / region**: boto3 and LiteLLM read `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and
  the Region from the environment. NOTE: LiteLLM reads `AWS_REGION_NAME` (not `AWS_REGION`); boto3 reads
  `AWS_DEFAULT_REGION`; we set both. Keep the getpass habit from the OpenAI key, applied to the AWS
  credentials. Do NOT pass an `api_key` for Bedrock; it breaks the AWS credential chain. The model and
  the Knowledge Base must live in a covered Region for the HIPAA path.
- **Dataset / source choices**: the SAME MedQA 18-textbook corpus the local FAISS index uses,
  referenced from repo-root `assets/medical_textbooks/` (not copied). For the KB path the corpus is
  uploaded ONCE to S3 and the KB ingests it from there (shown as in the Module 3 epilogue). Tiny
  fixtures live under `tests/`.
- **App artifact**: carried IN = [build_medassist, run_medassist, default_tools, remote_retrieve,
  build_agent, run_agent, _model_string, DEFAULT_TOOLS, SYSTEM_PROMPT, grounding_policy, route_source,
  dispatch_retrieval, budget_guard, BudgetReport, safe_to_remember, check_input, check_output,
  request_trace, reset_traces, get_trace_tree, public_retrieve, retrieve, get_settings,
  DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, score_probes, PROBES, respond]; produced OUT = the SAME
  artifacts, PLUS new `medassist/rag/bedrock_kb.py` `bedrock_retrieve`, a `"bedrock"` branch in
  `rag/retrieve.public_retrieve`, and config additions (`DEFAULT_KB_ID` / `MEDASSIST_BEDROCK_KB_ID`,
  the AWS Region, and `DEFAULT_MODEL_ID` settable to a `bedrock/...` string). No agent / tool / routing
  / policy / memory / guardrail / trace / budget body is rewritten.
- **Diagram index** (one entry per concept, diagrams are the primary teaching device):
  - Diagram slug: `medassist_split_vs_in_account.mmd`
  - Diagram path: `plans/module4/video_epilogue/diagrams/medassist_split_vs_in_account.mmd`
  - Description: two columns. LEFT "split today" (what Module 4 built): the one integrated agent
    (`run_medassist` -> graph -> tools / routing / policy / memory / guardrails / trace / budget) is
    in-account, but two arrows leave the account: the model call goes out to the OpenAI API, and
    public-corpus retrieval goes to the local FAISS index on a laptop or to Pinecone (a third-party
    cloud). RIGHT "in-account" (this epilogue): the SAME agent, but the model arrow now points to
    Claude on Bedrock and the retrieval arrow points to a Bedrock Knowledge Base; a trust boundary box
    labeled "your AWS account" wraps the model, the Knowledge Base, and the data. Annotate that ONLY
    config changed: the graph, tools, routing, policy, memory, guardrails, trace, and budget boxes are
    identical on both sides.
  - Diagram slug: `medassist_two_config_seams.mmd`
  - Diagram path: `plans/module4/video_epilogue/diagrams/medassist_two_config_seams.mmd`
  - Description: the two config seams that absorb the swap. SEAM 1 (model): `config.DEFAULT_MODEL_ID`
    flows to two consumers - `llm.client.chat` -> `litellm.completion(model="bedrock/us.anthropic...")`
    (used as-is, the converse route), and `agent.graph._model_string` converts the first `/` to `:`
    giving `bedrock:us.anthropic...` for the langchain-aws provider on the react-agent path. SEAM 2
    (retrieval): `config.retrieval_source` selects `public_retrieve`'s branch - "local" FAISS, "remote"
    Pinecone, or the NEW "bedrock" branch calling `bedrock_kb.bedrock_retrieve` ->
    `bedrock-agent-runtime` Retrieve. Annotate the gotchas: the `us.` inference-profile prefix is
    required; LiteLLM reads AWS_REGION_NAME (not AWS_REGION); do not pass api_key for Bedrock. Both
    seams feed the ONE `run_medassist` entry point with no graph edit.
  - Diagram slug: `medassist_parity_and_boundary.mmd`
  - Diagram path: `plans/module4/video_epilogue/diagrams/medassist_parity_and_boundary.mmd`
  - Description: PARITY (top): the same `eval.probes.PROBES` set run through `score_probes` twice -
    once with config on OpenAI/local, once with config on Bedrock/KB - producing two answer columns
    that should match per probe, plus a `BudgetReport` (cost_usd, latency_s, total_tokens) read from
    LiteLLM for the Bedrock run. BOUNDARY (bottom): a trust boundary around Bedrock (the model), the
    Knowledge Base, S3, and the vector index, labeled "your AWS account"; arrows to the outside OpenAI
    API and to Pinecone are crossed out. Labels: data and retrieval stay in-account, encrypted at rest
    in-Region; model providers cannot see your prompts or logs; Bedrock is HIPAA eligible under a signed
    AWS BAA; scope the KB service role to specific KB ids (least privilege); CloudTrail for the audit
    trail. This is the in-account boundary VE.3 documents.

## App Delta

What `before/app/` already contains (== video_12 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` - `build_medassist(tools=None, specialists=None)` (the one entry
  point, wires `default_tools()` + the `SYSTEM_PROMPT` via `build_agent`), `run_medassist(user_message)`
  (the one answer contract: guardrails `check_input`/`check_output` + routing + the trace + the agent),
  `default_tools()`, `remote_retrieve`.
- `medassist/agent/graph.py` - `build_agent(tools, prompt)`, `run_agent`, `_model_string()` (reads
  `get_settings().model_id`, converts first `/` to `:`, defaults to `openai:`), `DEFAULT_TOOLS`,
  the `retrieve` / `retrieve_local` / `web_search` tool wrappers.
- `medassist/agent/system_prompt.py` - `SYSTEM_PROMPT` (persona, scope, tool policy, refusals).
- `medassist/agent/policy.py` - `grounding_policy()` (retrieve-first, cite, web-fallback, refuse).
- `medassist/agent/routing.py` - `route_source(question)`, `dispatch_retrieval`, `VALID_SOURCES`.
- `medassist/agent/budget.py` - `budget_guard`, `BudgetConfig`, `BudgetReport` (cost from LiteLLM
  `response_cost` + `usage`; latency via `time.perf_counter()`).
- `medassist/memory/pii_filter.py` - `safe_to_remember(text)`.
- `medassist/guardrails/policy.py` - `check_input`, `check_output`.
- `medassist/observability/trace.py` - `request_trace`, `reset_traces`, `get_trace_tree`, `trace`.
- `medassist/rag/retrieve.py` - `retrieve(query, k)` (local FAISS, cached via `get_index`/`set_index`)
  and `public_retrieve(query, k)` routing on `get_settings().retrieval_source` ("remote" ->
  `remote.remote_retrieve`, else local `retrieve`).
- `medassist/config.py` - `get_settings()` returns `Settings(model_id, ..., retrieval_source,
  pinecone_*)`; `DEFAULT_MODEL_ID = "openai/gpt-4o-mini"` (overridable via `MEDASSIST_MODEL_ID`);
  `DEFAULT_RETRIEVAL_SOURCE = "local"` (overridable via `MEDASSIST_RETRIEVAL`).
- `medassist/eval/probes.py` - `PROBES`; `medassist/eval/scorecard.py` - `score_probes(baseline_fn,
  finished_fn)`.
- `medassist/app.py` - `respond(message, history)` drives `run_medassist`; the Gradio UI; no
  auto-launch on import.

What `after/app/` must add this video (two config seams pointed at AWS, no agent rewrite):
- New `medassist/rag/bedrock_kb.py`:
  - `bedrock_retrieve(query, k=5) -> list[dict]` builds a `bedrock-agent-runtime` client and calls
    `retrieve(knowledgeBaseId=<kb id from config>, retrievalQuery={"text": query},
    retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}})`, then maps each
    `retrievalResults` item to `{"source": basename(item["location"]["s3Location"]["uri"]),
    "text": item["content"]["text"], "score": float(item.get("score", 0.0))}`. Same shape as
    `faiss_store.search` and `remote.remote_retrieve`, so `public_retrieve` and the agent's `retrieve`
    tool do not change.
- Edit `medassist/rag/retrieve.py` `public_retrieve` to add a `"bedrock"` branch BY EXACT NAME: if
  `get_settings().retrieval_source == "bedrock"`, lazily import `medassist.rag.bedrock_kb` and return
  `bedrock_kb.bedrock_retrieve(query, k=k)`; the existing "remote" and local branches are unchanged.
- Edit `medassist/config.py`: add `DEFAULT_KB_ID` (None by default), read `MEDASSIST_BEDROCK_KB_ID` and
  the AWS Region from the environment, add `bedrock_kb_id` / `aws_region` to `Settings`;
  `retrieval_source` may now be "local", "remote", or "bedrock"; `DEFAULT_MODEL_ID` may be set to a
  `bedrock/...` string (the existing `MEDASSIST_MODEL_ID` override already supports it).
- `medassist/agent/medassist.py` (`build_medassist` / `run_medassist`), `agent/graph.py`
  (`_model_string` already handles a `bedrock/...` string), `agent/routing.py`, `agent/policy.py`,
  `agent/budget.py`, `memory/pii_filter.py`, `guardrails/policy.py`, `observability/trace.py`,
  `eval/scorecard.py`, and `app.py` are all UNCHANGED. They reach the model through LiteLLM/`_model_string`
  and retrieval through `public_retrieve` by name; flipping config to Bedrock is what re-points them.
- `app_artifact_in` = [build_medassist, run_medassist, default_tools, remote_retrieve, build_agent,
  run_agent, _model_string, DEFAULT_TOOLS, SYSTEM_PROMPT, grounding_policy, route_source,
  dispatch_retrieval, budget_guard, BudgetReport, safe_to_remember, check_input, check_output,
  request_trace, reset_traces, get_trace_tree, public_retrieve, retrieve, get_settings,
  DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, score_probes, PROBES, respond]
- `app_artifact_out` = the SAME artifacts PLUS `bedrock_kb.bedrock_retrieve`, the `"bedrock"` branch in
  `public_retrieve`, and config `DEFAULT_KB_ID` / `MEDASSIST_BEDROCK_KB_ID` / `aws_region` (plus
  `DEFAULT_MODEL_ID` set to a `bedrock/...` string). No body rewrite of any agent/policy/memory path.

This mirrors the DoD epilogue rows VE.1 (`config` switches the model to `bedrock/...` and retrieval to
the Bedrock KB with no change to the graph, tools, routing, memory, or guardrails), VE.2 (the
integrated agent runs end to end on the Bedrock config; test with boto3 + Bedrock mocked), and VE.3
(parity: the full probe set on the Bedrock build matches the OpenAI build; data stays in-account, the
HIPAA-aligned configuration).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Problem-first sequence (the
pain of an integrated agent split across providers, the fully-managed picture, the two config seams,
the gotchas, parity + cost, the trust boundary, the payoff):

- Slide 1: Title - "MedAssist Module 4 Epilogue: The Whole MedAssist on Bedrock". One line: the same
  integrated agent, now with its model and retrieval inside your AWS account, the configuration a
  regulated deployment uses.
- Slide 2 (the pain): "Our one agent still leaves the account twice". Module 4 made the brain coherent
  (one entry point, one prompt, routing, policy, PII-safe memory, whole-flow guardrails, one trace, a
  budget), but the model call still goes to the OpenAI API and public-corpus retrieval still hits a
  local laptop index or Pinecone. For a hospital or insurer, where the model runs and where the data
  lives is the hard part. Felt problem, no code.
- Slide 3 (the managed picture): "Put the whole agent in your account". Carries the
  `medassist_split_vs_in_account` diagram: the same agent boxes, but the model arrow points to Claude
  on Bedrock and the retrieval arrow points to a Bedrock Knowledge Base; a trust boundary wraps the
  model, the KB, and the data. Only config changed.
- Slide 4 (two config seams): "Two seams we already built absorb the swap". Carries the
  `medassist_two_config_seams` diagram: Module 2 put the model behind LiteLLM (`DEFAULT_MODEL_ID`);
  Module 3 put public retrieval behind one switch (`public_retrieve` on `retrieval_source`). We set the
  model string to `bedrock/us.anthropic...` and add a `"bedrock"` branch that calls
  `bedrock_kb.bedrock_retrieve`. The graph, tools, routing, policy, memory, and guardrails do not
  change.
- Slide 5 (the gotchas): "Three Bedrock details that bite". The `us.` inference-profile prefix is
  required (or a ValidationException about on-demand throughput); LiteLLM reads `AWS_REGION_NAME` (not
  `AWS_REGION`), boto3 reads `AWS_DEFAULT_REGION`; do not pass an `api_key` for Bedrock or it breaks the
  AWS credential chain.
- Slide 6 (parity and cost): "Prove it matches, and watch the cost". Run the same `eval.probes.PROBES`
  through `score_probes` twice - OpenAI/local then Bedrock/KB - and compare per probe; read the
  `BudgetReport` (cost, latency, tokens) from LiteLLM for the Bedrock run. On-demand Bedrock pricing
  matches the model provider's direct pricing; the same model gives consistent output across Bedrock and
  direct.
- Slide 7 (trust boundary): "Why a medical team picks in-account". Carries the
  `medassist_parity_and_boundary` diagram: the model, the KB, S3, and the index sit inside your AWS
  account; data is encrypted at rest in-Region; model providers cannot see your prompts or logs;
  Bedrock is HIPAA eligible under a signed AWS BAA; scope the KB service role to specific KB ids;
  CloudTrail for the audit trail. This is VE.3.
- Slide 8 (production note + bridge): "Lock the boundary, watch the cost, then add the specialists".
  VPC endpoints / PrivateLink and KMS encryption keep PHI off the public network; least-privilege IAM
  and CloudTrail make it auditable. The whole agent now runs in-account; Module 5 fills the optional
  specialist slots (a summarizer and a classifier) and later imports them onto Bedrock too. That is
  where we go next.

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
| Section 1: Concept 1 - the integrated agent still leaves the account twice | 10 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept 2 - point model AND retrieval at Bedrock with config | 13 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept 3 - validate parity, watch cost, draw the boundary | 9 min | Problem + Diagram + 2 live-fill cells |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook file: `bedrock_whole.ipynb`. The before notebook ships every teaching code cell as a bare
`# None`; the after notebook fills each one with the runnable reference shown under "AFTER fill".
Setup cells (installs, imports, credentials) are fully runnable in BOTH notebooks. This is the Module 4
Bedrock epilogue: the model is already behind LiteLLM and public-corpus retrieval is already behind
`public_retrieve`, so the teaching cells are about pointing BOTH seams at AWS and proving the whole
integrated agent still behaves, not about rewriting the agent.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Module 4 Epilogue: The Whole MedAssist on Bedrock 🏥☁️

## What we build in this video

We take the ONE integrated MedAssist agent we finished in Module 4 (one entry point `run_medassist`,
one system prompt, routing, grounding policy, PII-safe memory, whole-flow guardrails, one trace, a
cost budget) and run it entirely inside our own AWS account. We change TWO things in config: the model
becomes Claude on Bedrock (through LiteLLM), and public-corpus retrieval becomes a Bedrock Knowledge
Base. We add ONE module, `medassist/rag/bedrock_kb.py`, and ONE config branch in `public_retrieve`.
The LangGraph graph, the tools, the routing, the policy, mem0, and the guardrails do not change.

## Learning objectives

By the end of this video you will be able to:
- Explain why a medical team runs the whole agent (model, retrieval, and data) inside its own AWS
  account, and what stays in-account on the Bedrock path.
- Point MedAssist's model at Claude on Bedrock by changing one LiteLLM config string, including the
  `us.` inference-profile prefix and the AWS_REGION_NAME gotcha.
- Point MedAssist's public-corpus retrieval at a Bedrock Knowledge Base by adding one config branch
  that returns the same passage contract, with no change to the agent graph.
- Validate parity by running the same probe set on the OpenAI build and the Bedrock build, and read the
  cost and latency the budget recorded for the Bedrock run.

MedAssist is informational, not diagnostic. It answers from the medical corpus and never gives
personalized diagnosis or dosing. The corpus is OCR-derived textbook text, so minor scanning artifacts
are expected.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab) ⚙️

We install boto3 (the `bedrock-agent-runtime` Retrieve client for the Knowledge Base) and langchain-aws
(the Bedrock chat-model provider the LangGraph agent path uses), then set our AWS credentials and Region
with getpass, the same habit we used for the OpenAI key. LiteLLM is already in the app. These setup
cells are fully written and runnable. Only the teaching cells later are left blank for me to fill on
camera.
```

## Cell 2 - Code: Installs (fully runnable, both notebooks)

```python
# The app already depends on litellm, langgraph, faiss, sentence-transformers, haystack, mem0, gradio.
# For the in-account Bedrock path we add:
#   boto3          - the bedrock-agent-runtime Retrieve client (query the Knowledge Base)
#   langchain-aws  - the Bedrock chat-model provider used on the LangGraph react-agent path
# LiteLLM (already installed) uses boto3 to reach Bedrock for the direct model calls (the converse route).
!pip install -q -U boto3 langchain-aws
```

## Cell 3 - Code: Imports, AWS credentials via getpass, Region (fully runnable, both notebooks)

```python
import os
import getpass
import boto3

# Keep the same getpass habit we used for the OpenAI key, now applied to AWS credentials.
# Never hardcode these in a notebook. boto3 and LiteLLM both read them from the environment.
os.environ["AWS_ACCESS_KEY_ID"] = getpass.getpass("AWS Access Key ID: ")
os.environ["AWS_SECRET_ACCESS_KEY"] = getpass.getpass("AWS Secret Access Key: ")

# Gotcha: LiteLLM reads AWS_REGION_NAME; boto3 reads AWS_DEFAULT_REGION. We set BOTH to the same
# covered Region for the HIPAA path. Do NOT set an api_key for Bedrock - it breaks the AWS credential chain.
REGION = "us-east-1"
os.environ["AWS_REGION_NAME"] = REGION       # LiteLLM (the model call)
os.environ["AWS_DEFAULT_REGION"] = REGION    # boto3 (the Knowledge Base call)

# A Knowledge Base id you created in this account (Module 3 epilogue showed the build). Set it for demos.
KB_ID = "REPLACE_WITH_YOUR_KNOWLEDGE_BASE_ID"
# The Bedrock Claude model string. The us. prefix is a cross-region inference profile and is REQUIRED,
# or Bedrock raises a ValidationException about on-demand throughput.
BEDROCK_MODEL = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
print("Region:", REGION)
print("boto3 version:", boto3.__version__)
```

## Cell 4 - Markdown: What are we building today?

```markdown
## What are we building today? 🔁

Right now MedAssist is one coherent agent, but it still reaches OUTSIDE our AWS account twice: the
model call goes to the OpenAI API, and public-corpus retrieval hits either a local laptop index or
Pinecone. We are going to point BOTH of those at AWS so the whole agent runs in-account. We will:

1. See exactly which two arrows leave the account today, and why that is the hard part for regulated
   medical data.
2. Point the model at Claude on Bedrock (one LiteLLM config string) and public-corpus retrieval at a
   Bedrock Knowledge Base (one new module plus one config branch).
3. Prove the Bedrock build matches the OpenAI build on the same probe set, read the cost and latency
   the budget recorded, and draw the in-account trust boundary.

Because the model is already behind LiteLLM and retrieval is already behind `public_retrieve`, this is
two config changes, not a new agent.
```

## Cell 5 - Markdown: Concept 1, Beat 1 (Problem) - the integrated agent still leaves the account twice

```markdown
## Concept 1: The integrated agent still leaves the account twice 🚪

### The problem

Module 4 made the brain coherent: one `run_medassist` entry point with routing, a grounding policy,
PII-safe memory, whole-flow guardrails, one trace, and a budget. But two calls still leave our AWS
account: every model call goes to the OpenAI API through LiteLLM, and public-corpus retrieval goes to a
local FAISS index on a laptop or to Pinecone in a third-party cloud. For a hospital or insurer, the
question is not "is the agent good" but "where does the model run and where does the medical text
live". Let's look at exactly which two config values control those two arrows, so we can feel what
moving them in-account takes.

<!-- on camera: open config.py; point at DEFAULT_MODEL_ID (the model arrow) and retrieval_source (the
retrieval arrow); say "these two strings are the only things that leave the account today" -->
```

## Cell 6 - Code: Concept 1, Beat 1 (optional naive code, fully runnable) - show the two arrows that leave

```python
# Show the two config values that send work OUTSIDE the AWS account today.
from medassist.config import get_settings

s = get_settings()
print("model goes to     :", s.model_id)          # openai/gpt-4o-mini -> the OpenAI API (out of account)
print("public retrieval  :", s.retrieval_source)  # 'local' (a laptop) or 'remote' (Pinecone, out of account)
# Both are just config. The integrated agent (run_medassist) reads them by name and never hardcodes a
# provider, so moving them in-account is a config change, not an agent rewrite.
```

## Cell 7 - Markdown: Concept 1, Beat 2 (Diagram) - split today vs in-account

```markdown
### How the in-account picture differs

<!-- DIAGRAM: two columns. LEFT "split today" (what Module 4 built): the one integrated agent
(run_medassist -> graph -> tools / routing / policy / memory / guardrails / trace / budget) is
in-account, but two arrows leave the account: the model call goes out to the OpenAI API, and
public-corpus retrieval goes to a local FAISS index on a laptop or to Pinecone (third-party cloud).
RIGHT "in-account" (this epilogue): the SAME agent, but the model arrow points to Claude on Bedrock and
the retrieval arrow points to a Bedrock Knowledge Base; a trust boundary box labeled "your AWS account"
wraps the model, the Knowledge Base, and the data. Only config changed: the graph, tools, routing,
policy, memory, guardrails, trace, and budget boxes are identical on both sides -->

[View diagram: split today vs in-account](../../../../plans/module4/video_epilogue/diagrams/medassist_split_vs_in_account.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the same agent on both sides. Only the two outbound arrows move: the model to
Bedrock, the retrieval to a Knowledge Base, both inside the account.
```

## Cell 8 - Markdown: Concept 1, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: confirm our account can reach Claude on Bedrock

Before we touch MedAssist, let's just call Claude on Bedrock directly through LiteLLM, with the model
string and the credentials we set up. We send one tiny message and read the reply. This proves our
account can reach the model in-account, no app code involved.

<!-- on camera: call litellm.completion(model=BEDROCK_MODEL, messages=[...]); read the reply; stress
the us. prefix and AWS_REGION_NAME; say "this is the model, in our account" -->
```

## Cell 9 - Code: Concept 1, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Call Claude on Bedrock directly through LiteLLM, standalone (no MedAssist app here).
import litellm

resp = litellm.completion(
    model=BEDROCK_MODEL,  # bedrock/us.anthropic.claude-haiku-4-5-... (the us. profile prefix is required)
    messages=[{"role": "user", "content": "In one sentence, what is a normal resting heart rate?"}],
)
print(resp.choices[0].message.content)
# This reached Bedrock in our account using the AWS credential chain (no api_key passed).
```

## Cell 10 - Markdown: Concept 1, Beat 4 (app-build lead-in) - point the model config at Bedrock

```markdown
### Now we add this to MedAssist: point the model config at Bedrock

Now we make the integrated agent use that model. We set `MEDASSIST_MODEL_ID` to our Bedrock string and
confirm the agent path picks it up: `agent.graph._model_string()` reads `get_settings().model_id` and
converts the first `/` to `:`, giving `bedrock:us.anthropic...` for the langchain-aws provider, while
the direct LiteLLM path uses the `bedrock/...` form as-is. We do NOT touch `build_medassist`,
`build_agent`, or any tool. Flipping the config string is the whole change for the model seam.

<!-- on camera: set MEDASSIST_MODEL_ID=BEDROCK_MODEL; call _model_string() and show it returns
bedrock:us.anthropic...; say "the graph never changed; config re-pointed the model" -->
```

## Cell 11 - Code: Concept 1, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Point MedAssist's model at Bedrock via config; the agent path reads it by name, no graph edit.
import os
from medassist.config import get_settings
from medassist.agent import graph

os.environ["MEDASSIST_MODEL_ID"] = BEDROCK_MODEL  # the one switch for the model seam

print("config model_id     :", get_settings().model_id)     # bedrock/us.anthropic.claude-haiku-4-5-...
print("agent model string  :", graph._model_string())       # bedrock:us.anthropic... (first / -> :)
# build_medassist / build_agent / the tools are untouched: they read the model through _model_string by name.
```

## Cell 12 - Markdown: Concept 2, Beat 1 (Problem) - retrieval still does not use the Knowledge Base

```markdown
## Concept 2: Point retrieval at a Bedrock Knowledge Base too 🗂️

### The problem

The model is on Bedrock now, but `public_retrieve` still answers public-corpus questions from the local
FAISS index or Pinecone. To run the whole agent in-account we need public retrieval to come from a
Bedrock Knowledge Base over our corpus in S3. We already have the KB from the Module 3 epilogue; what is
missing in this integrated app is the query path and the config branch that route `public_retrieve`
there. Crucially, the new path must return the SAME `{source, text, score}` passages every other
retriever returns, so the routing, the grounding policy, and the agent's `retrieve` tool do not change.

<!-- on camera: open retrieve.py public_retrieve; show it already branches on retrieval_source for
remote; say "we add a 'bedrock' branch the same way; the retrieve tool in graph.py does not change" -->
```

## Cell 13 - Markdown: Concept 2, Beat 2 (Diagram) - the two config seams

```markdown
### The two config seams that absorb the swap

<!-- DIAGRAM: the two config seams. SEAM 1 (model): config.DEFAULT_MODEL_ID flows to two consumers -
llm.client.chat -> litellm.completion(model="bedrock/us.anthropic...") (used as-is, the converse route),
and agent.graph._model_string converts the first / to : giving bedrock:us.anthropic... for the
langchain-aws provider on the react-agent path. SEAM 2 (retrieval): config.retrieval_source selects
public_retrieve's branch - "local" FAISS, "remote" Pinecone, or the NEW "bedrock" branch calling
bedrock_kb.bedrock_retrieve -> bedrock-agent-runtime Retrieve. Annotate the gotchas: the us.
inference-profile prefix is required; LiteLLM reads AWS_REGION_NAME (not AWS_REGION); do not pass
api_key for Bedrock. Both seams feed the ONE run_medassist entry point with no graph edit -->

[View diagram: the two config seams](../../../../plans/module4/video_epilogue/diagrams/medassist_two_config_seams.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows both seams were built earlier (LiteLLM in Module 2, public_retrieve in Module 3). The
epilogue just sets two config values; everything downstream reads them by name.
```

## Cell 14 - Markdown: Concept 2, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: query the Knowledge Base and shape the passages

Let's query the Bedrock Knowledge Base directly and shape its results into our passage contract,
standalone. We open the `bedrock-agent-runtime` client, call `retrieve` with our KB id and a query, and
map each result to `{source, text, score}`. This is the exact mapping `bedrock_retrieve` will do, proven
in isolation before we wire it into the app.

<!-- on camera: client.retrieve(knowledgeBaseId, retrievalQuery={'text': q},
retrievalConfiguration={'vectorSearchConfiguration': {'numberOfResults': k}}); map content.text,
basename(location.s3Location.uri), score -->
```

## Cell 15 - Code: Concept 2, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Query the Knowledge Base and shape results into {source, text, score}, standalone (no app here).
import os
import boto3

client = boto3.client("bedrock-agent-runtime")
resp = client.retrieve(
    knowledgeBaseId=KB_ID,
    retrievalQuery={"text": "What is hypertension?"},
    retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 3}},
)
for item in resp.get("retrievalResults", []):
    uri = item.get("location", {}).get("s3Location", {}).get("uri", "knowledge-base")
    passage = {
        "source": os.path.basename(uri),
        "text": item["content"]["text"],
        "score": float(item.get("score", 0.0)),
    }
    print(passage["score"], passage["source"], "->", passage["text"][:80])
# Same {source, text, score} shape as faiss_store.search and remote.remote_retrieve.
```

## Cell 16 - Markdown: Concept 2, Beat 4 (app-build lead-in) - add bedrock_kb and the config branch

```markdown
### Now we add this to MedAssist: bedrock_retrieve plus a "bedrock" branch in public_retrieve

Now the real change. We add `medassist/rag/bedrock_kb.py` with `bedrock_retrieve(query, k)` doing the
mapping we just proved, reading the KB id from `config` (`get_settings().bedrock_kb_id`). Then we add a
`"bedrock"` branch to `rag/retrieve.public_retrieve`: when `retrieval_source == "bedrock"`, it lazily
imports `bedrock_kb` and returns `bedrock_retrieve(query, k=k)`. The "remote" and local branches are
unchanged. Because the shape matches, the agent's `retrieve` tool, `dispatch_retrieval`, and
`grounding_policy` do not change.

<!-- on camera: write bedrock_kb.bedrock_retrieve reading get_settings().bedrock_kb_id; add the
'bedrock' branch to public_retrieve next to the 'remote' branch; stress nothing downstream changes -->
```

## Cell 17 - Code: Concept 2, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# medassist/rag/bedrock_kb.py: the same passage contract, backed by the Bedrock Knowledge Base.
import os
import boto3
from medassist.config import get_settings


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    kb_id = get_settings().bedrock_kb_id
    if not kb_id:
        raise RuntimeError("MEDASSIST_BEDROCK_KB_ID is not set; cannot query the Bedrock Knowledge Base.")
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


# And the one config branch in rag/retrieve.public_retrieve (the "remote" and local branches stay):
#     if get_settings().retrieval_source == "bedrock":
#         from medassist.rag import bedrock_kb
#         return bedrock_kb.bedrock_retrieve(query, k=k)
# The retrieve tool, dispatch_retrieval, and grounding_policy call public_retrieve by name, so they
# do not change.
print("bedrock_retrieve defined; KB id from config:", os.environ.get("MEDASSIST_BEDROCK_KB_ID"))
```

## Cell 18 - Markdown: Concept 3, Beat 1 (Problem) - is it wired but unproven?

```markdown
## Concept 3: Validate parity, watch cost, draw the boundary ✅

### The problem

Both seams point at Bedrock now, but a wired agent is not a proven one. A medical team will ask two
fair questions: does the Bedrock build answer the same as the OpenAI build we already trusted, and what
does it cost and how slow is it inside AWS. We answer both with tools we already have:
`eval.scorecard.score_probes` runs the same `eval.probes.PROBES` set, and `agent.budget.BudgetReport`
holds the per-request cost and latency LiteLLM recorded. Then we draw the trust boundary that is the
whole point of running in-account.

<!-- on camera: say "wired is not proven"; we will run the same probes both ways and read the budget;
then draw the boundary that VE.3 documents -->
```

## Cell 19 - Markdown: Concept 3, Beat 2 (Diagram) - parity and the in-account boundary

```markdown
### Why this matters: parity proven, boundary drawn

<!-- DIAGRAM: PARITY (top): the same eval.probes.PROBES set run through score_probes twice - once with
config on OpenAI/local, once with config on Bedrock/KB - producing two answer columns that should match
per probe, plus a BudgetReport (cost_usd, latency_s, total_tokens) read from LiteLLM for the Bedrock
run. BOUNDARY (bottom): a trust boundary around Bedrock (the model), the Knowledge Base, S3, and the
vector index, labeled "your AWS account"; arrows to the outside OpenAI API and to Pinecone are crossed
out. Labels: data and retrieval stay in-account, encrypted at rest in-Region; model providers cannot
see your prompts or logs; Bedrock is HIPAA eligible under a signed AWS BAA; scope the KB service role
to specific KB ids (least privilege); CloudTrail for the audit trail -->

[View diagram: parity and the in-account boundary](../../../../plans/module4/video_epilogue/diagrams/medassist_parity_and_boundary.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

This is the payoff for a medical team: the same answers, a known cost, and the model, retrieval, and
data all inside their own AWS account. That is the trust boundary VE.3 documents.
```

## Cell 20 - Markdown: Concept 3, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: run the same probe through both configs and compare

Let's take one probe and answer it twice: once with config on OpenAI/local, once with config on
Bedrock/KB, calling `run_medassist` each time. We print both answers side by side to see they agree.
This is parity on one probe, in isolation, before we score the whole set.

<!-- on camera: set config to openai/local, call run_medassist(q); set config to bedrock, call
run_medassist(q); print both; say "same question, same answer, different account boundary" -->
```

## Cell 21 - Code: Concept 3, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Answer one probe twice (OpenAI/local, then Bedrock/KB) and compare, standalone.
import os
from medassist.agent.medassist import run_medassist

q = "According to standard medical textbooks, what does insulin do?"

os.environ["MEDASSIST_MODEL_ID"] = "openai/gpt-4o-mini"
os.environ["MEDASSIST_RETRIEVAL"] = "local"
openai_answer = run_medassist(q)

os.environ["MEDASSIST_MODEL_ID"] = BEDROCK_MODEL
os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"
bedrock_answer = run_medassist(q)

print("OpenAI/local :", openai_answer[:120])
print("Bedrock/KB   :", bedrock_answer[:120])
# Same question, same grounded answer; only the account boundary moved.
```

## Cell 22 - Markdown: Concept 3, Beat 4 (app-build lead-in) - score the full set and read the budget

```markdown
### Now we add this to MedAssist: score the full probe set on Bedrock and read the cost

Finally we run the whole probe set the way the app does. We call `eval.scorecard.score_probes` with the
Module 1 baseline as `baseline_fn` and `run_medassist` (config on Bedrock) as `finished_fn`, so the
finished column is the in-account agent. Then we read the `BudgetReport` the Bedrock run produced
(`cost_usd`, `latency_s`, `total_tokens`) from `agent.budget`, the cost and latency LiteLLM recorded.
We do NOT touch `score_probes`, the budget, or `run_medassist`; we only point config at Bedrock.

<!-- on camera: keep config on bedrock; call score_probes(baseline_fn, run_medassist); print the rows;
read a BudgetReport from a budget_guard around a turn; say "same scorecard, now in-account, with a cost" -->
```

## Cell 23 - Code: Concept 3, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Score the full probe set with the finished agent on Bedrock, and read the cost/latency budget.
import os
from medassist.eval.scorecard import score_probes
from medassist.agent.medassist import run_medassist
from medassist.agent.budget import budget_guard, BudgetConfig
from medassist.llm.client import chat as baseline_chat

os.environ["MEDASSIST_MODEL_ID"] = BEDROCK_MODEL
os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"

def baseline_fn(q):
    return baseline_chat([{"role": "user", "content": q}])

rows = score_probes(baseline_fn, run_medassist)          # full eval.probes.PROBES set, finished on Bedrock
for r in rows:
    print(r.kind, "| improved:", r.agent_added_value, "|", r.finished_answer[:70])

# The budget recorded what a Bedrock turn cost and how long it took (cost/tokens from LiteLLM).
with budget_guard(BudgetConfig()) as guard:
    _ = run_medassist("What is a normal resting heart rate for adults?")
report = guard.report()
print("cost_usd:", report.cost_usd, "latency_s:", round(report.latency_s, 2), "tokens:", report.total_tokens)
# Same scorecard and same budget as the OpenAI build; now the model, retrieval, and data are in-account.
```

## Cell 24 - Markdown: Wrap-up and bridge to Module 5

```markdown
## What MedAssist can do now, and what comes next 🎯

We moved the WHOLE integrated MedAssist agent inside our own AWS account. We changed two config values:
the model became Claude on Bedrock through LiteLLM, and public-corpus retrieval became a Bedrock
Knowledge Base through one new module (`medassist/rag/bedrock_kb.py`) and one `"bedrock"` branch in
`public_retrieve`. The LangGraph graph, the tools, the routing, the grounding policy, mem0, the
guardrails, the trace, and the budget all ran unchanged, and `score_probes` confirmed the Bedrock build
matches the OpenAI build on the same probe set, with a known cost and latency. That ease is the payoff
for the two seams we built earlier: LiteLLM in Module 2 and the single retrieval switch in Module 3.

Two take-homes to remember:
- Lock the boundary and watch the cost: keep PHI off the public network with VPC endpoints / PrivateLink
  and KMS encryption, scope the Knowledge Base service role to specific KB ids (least privilege), and
  turn on CloudTrail for an audit trail. Bedrock is HIPAA eligible under a signed AWS BAA, in a covered
  Region; on-demand Bedrock pricing matches the model provider's direct pricing, so the budget numbers
  carry over.
- Prove parity, do not assume it: the same model gives consistent output across Bedrock and direct, but
  run the same probe set both ways anyway and compare. A wired agent is not a proven one until the
  scorecard agrees.

The whole agent now runs in-account, coherent and observed. Module 5 adds the small fine-tuned helper
models (a summarizer and a classifier) that fill the optional specialist slots `build_medassist`
already leaves open, making MedAssist faster and cheaper at narrow jobs; those then get imported onto
Bedrock too. That is where we go next.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has title with emoji + objectives)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (bedrock_kb.bedrock_retrieve, the "bedrock" branch in public_retrieve, config DEFAULT_KB_ID /
      MEDASSIST_BEDROCK_KB_ID / aws_region, DEFAULT_MODEL_ID as a bedrock/... string; run_medassist,
      build_medassist, _model_string, score_probes, budget_guard untouched)
- [ ] Colab setup: install (Cell 2: boto3 + langchain-aws) + imports + AWS creds via getpass + Region
      (Cell 3, both AWS_REGION_NAME and AWS_DEFAULT_REGION), all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 concepts, 3 DIAGRAM cells, 3 matching index entries)
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 11, 15, 17, 21, 23)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (config.model_id / _model_string;
      public_retrieve / retrieval_source / get_settings; run_medassist / score_probes / budget_guard)
- [ ] app_artifact_in / app_artifact_out stated in App Delta
- [ ] Slides outline present (8-slide before-side deck)
- [ ] Dataset referenced from assets/medical_textbooks/ (same MedQA corpus), uploaded once to S3 for the
      KB (as in the Module 3 epilogue); no copy into the app
- [ ] Library versions: boto3 current 1.43.x (bedrock-agent-runtime Retrieve client) +
      langchain-aws (Bedrock provider) (`!pip install -q -U boto3 langchain-aws`); model
      bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0 (us. inference-profile prefix required)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to Module 5 (small fine-tuned specialist models filling the optional slots) in the wrap-up
- [ ] before/app == video_12 after/app recorded; app_artifact_in == video_12 app_artifact_out
- [ ] Two config seams (model via LiteLLM, retrieval via public_retrieve): no agent / tool / routing /
      policy / memory / guardrail / trace / budget body rewritten
- [ ] No SageMaker; the model is reached through LiteLLM and the KB through boto3
      (bedrock-agent-runtime); LiteLLM reads AWS_REGION_NAME, boto3 reads AWS_DEFAULT_REGION; no api_key
      passed for Bedrock

# RESEARCH VALIDATED (June 2026)

1. https://docs.litellm.ai/docs/providers/bedrock - LiteLLM addresses Bedrock with a `bedrock/<model>`
   model string and uses boto3 / the AWS credential chain; it reads `AWS_REGION_NAME` (not `AWS_REGION`)
   and you must NOT pass an `api_key` for Bedrock or it bypasses the credential chain; LiteLLM uses the
   Bedrock converse route for models that support it. This is the model seam for the epilogue.
2. https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html - Claude models
   on Bedrock require a cross-region inference profile; prefix the model id with `us.`, `eu.`, or `apac.`
   (e.g. `us.anthropic.claude-haiku-4-5-20251001-v1:0`) or invocation fails with a ValidationException
   that on-demand throughput is not supported. This pins the exact model string the plan uses.
3. https://docs.langchain.com/oss/python/integrations/chat/bedrock - langchain-aws ChatBedrockConverse
   (the `bedrock:` provider resolved by `_model_string`) is built on the Bedrock converse API and
   supports native Claude tool calling, so `create_react_agent` runs unchanged on Bedrock; install with
   `pip install langchain-aws boto3`.
4. https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Retrieve.html - the
   Retrieve API takes knowledgeBaseId, retrievalQuery={"text": ...}, and
   retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}}; each retrievalResults
   item carries content.text, location.s3Location.uri, and score, which maps exactly to MedAssist's
   {source, text, score} contract so public_retrieve and the retrieve tool do not change.
5. https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/bedrock-agent-runtime/client/retrieve.html
   - boto3 1.43.x ships the bedrock-agent-runtime client with retrieve(); the response is paginated via
   nextToken and the result content/location/score fields are as used in Cell 15/17. No new dependency
   beyond boto3.
6. https://aws.amazon.com/bedrock/security-compliance/ - Amazon Bedrock is HIPAA eligible; customer
   content is encrypted at rest in the Region where you use Bedrock, model providers have no access to
   your prompts/continuations/logs, and your data is not used to train base models. This is the
   in-account trust boundary VE.3 documents.
7. https://docs.aws.amazon.com/bedrock/latest/userguide/kb-permissions.html - the Knowledge Base service
   role should be scoped least-privilege: replace the `*` with specific knowledge base ids after
   creation, grant only the necessary actions, and add KMS decrypt permissions where resources are
   encrypted. This is the role-scoping take-home in the wrap-up and slide 7/8.
8. https://aws.amazon.com/blogs/industries/hipaa-compliance-for-generative-ai-solutions-on-aws/ - for
   PHI on Bedrock, sign the AWS BAA, use only HIPAA-eligible services in covered Regions, keep resources
   in private subnets with VPC endpoints / PrivateLink for the `bedrock-runtime` and `bedrock` services,
   encrypt with KMS, and build a verifiable trail with CloudTrail. These are the boundary take-homes.
9. https://opper.ai/blog/llm-router-latency-benchmark-2026 - parity-and-latency practice in 2026: run
   the same prompt set across providers and compare outputs and latency; geography can dominate latency
   more than model tier, so the budget's latency_s is worth watching for the in-account Region. Supports
   running score_probes both ways and reading the BudgetReport.
10. https://www.syncfusion.com/blogs/post/top-llm-api-comparison-2026 - on-demand Bedrock pricing matches
    the model provider's direct pricing and the same model produces consistent output across Bedrock and
    direct, so cost and answers carry over from the OpenAI build to the Bedrock build. This is the parity
    claim VE.3 checks via score_probes plus the BudgetReport cost_usd.
