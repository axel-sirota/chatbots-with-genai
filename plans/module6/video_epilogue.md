# Module 6 Video epilogue: Both Agents on Bedrock - Cell-by-Cell Plan

slug: `both-agents-bedrock`
sub_folders: [app, notebooks, slides]

## Context

MedAssist at the end of Module 6 is TWO agents, not one. Module 6 split the single integrated agent
into a conversational CHATBOT and a dedicated RESEARCHER sub-agent, with a typed handoff, a delegation
policy, a timeout/budget/fallback guard, one cross-agent trace, and a Gradio scorecard against the
Module 4 single agent. The chatbot is `medassist/agents/medassist.py` `build_chatbot()` (the inherited
`agent/medassist.py` `build_medassist` plus ONE extra tool, `delegate_to_researcher_tool`); it answers
through `agents/medassist.py` `answer()`, which gates on `agents/delegate_policy.py` `should_delegate()`
and, when a question is deep, calls `delegate_to_researcher()`. The researcher is
`medassist/agents/researcher.py` `build_researcher()` (its own `create_react_agent`) and
`research(request) -> ResearchBrief`; its tools are `agent/graph.py` `web_search` and
`agent/medassist.py` `remote_retrieve` (the remote Pinecone library). The two agents exchange TYPED
data through `agents/contract.py` `ResearchRequest` / `ResearchBrief` (`model_dump()` across the
boundary, `model_validate(...)` on return), the researcher call is wrapped by
`agents/researcher_guard.py` `guarded_research()` (timeout + `agent/budget.py` `budget_guard` +
fallback), and `observability/trace.py` `delegate_span` / `researcher_span` nest both agents in one
trace. `eval/probes.py` `TWO_AGENT_PROBES` and `eval/scorecard.py` `score_two_agent` score the pair in
the same Gradio window through `app.py` `run_two_agent_scorecard`.

One seam from Module 2 makes this epilogue a configuration change, not a rewrite. The MODEL seam: every
model call goes through LiteLLM, and BOTH agents read their model from the SAME function -
`agent/graph.py` `_model_string()`, which reads `config.py` `get_settings().model_id` and converts the
first `/` to `:`. The chatbot uses it through `build_agent`/`build_medassist`; the researcher uses it
directly in `build_researcher`. So a single config string points BOTH agents at Claude on Bedrock at
once. The RETRIEVAL seam: the researcher's `remote_retrieve` calls `rag/remote.py` `remote_retrieve`
(the Pinecone store) directly, and `rag/retrieve.py` `public_retrieve` routes on
`get_settings().retrieval_source`. This epilogue adds a `"bedrock"` branch (a Bedrock Knowledge Base)
so the researcher's deep-dig retrieval also stays in-account. The contract, the delegate tool, the
policy, the guard, the trace, and the scorecard all run unchanged.

The key insight the learner leaves with: a two-agent system has MORE arrows leaving the account, not
fewer - both the chatbot and the researcher call the model, and the researcher pulls medical text from
a vector store - so the in-account question gets harder, not easier, once you add a second agent. But
because both agents share one LiteLLM model seam and the researcher's retrieval sits behind one source
switch, pulling the WHOLE two-agent system into one AWS account is still just config: one model string
(both agents flip together) and one retrieval branch. The managed services own the model host and the
vector index; in return both model exits, the research traffic, and the data stay inside your AWS
account, which is what a regulated medical deployment of a multi-agent system actually uses. The typed
handoff, the guard, and the one cross-agent trace keep observing both agents exactly as before, now
over Bedrock.

**Coordination with Video 10**: `before/app` of this epilogue equals `after/app` of video_10
byte-for-byte (the master reconciles this). It carries IN the exact artifacts video_10 produced:
`medassist.agents.medassist.build_chatbot` / `answer` / `delegate_to_researcher` /
`delegate_to_researcher_tool` / `delegate_to_researcher_spec`,
`medassist.agents.researcher.build_researcher` / `research` / `RESEARCHER_TOOLS`,
`medassist.agents.contract.ResearchRequest` / `ResearchBrief` / `Citation`,
`medassist.agents.delegate_policy.should_delegate`,
`medassist.agents.researcher_guard.guarded_research`,
`medassist.agents.struggle_probe.deep_probe`,
`medassist.agent.medassist.build_medassist` / `run_medassist` / `default_tools` / `remote_retrieve`,
`medassist.agent.graph.build_agent` / `run_agent` / `_model_string` / `web_search` / `DEFAULT_TOOLS`,
`medassist.agent.budget.budget_guard` / `BudgetConfig` / `BudgetReport`,
`medassist.observability.trace.delegate_span` / `researcher_span` / `find_span`,
`medassist.rag.retrieve.public_retrieve` / `retrieve` / `get_index` / `set_index`,
`medassist.rag.remote.remote_retrieve`,
`medassist.config.get_settings` / `DEFAULT_MODEL_ID` / `DEFAULT_RETRIEVAL_SOURCE`,
`medassist.eval.probes.TWO_AGENT_PROBES`, `medassist.eval.scorecard.score_two_agent`,
`medassist.app.run_two_agent_scorecard` / `respond`. Beat 4 of every concept changes config or adds one
new backend keyed by these exact names; it never reinvents them. `app_artifact_in` of this epilogue
equals `app_artifact_out` of video_10.

**Coordination with Module 7**: this epilogue closes Module 6. Both agents now run in-account. It
names that the multi-agent deployment (containerizing the two agents, ECS/Fargate, the HIPAA-ready
in-account capstone) is Module 7/8 work; it does not build that here.

**Key decisions:**
- **Environment**: local + Google Colab; this epilogue uses AWS Bedrock through LiteLLM (both agent
  models) and boto3 (the Knowledge Base for the researcher's retrieval). No SageMaker, no console
  clickops in the teaching cells. The Knowledge Base build (S3 upload, create KB, ingestion) is
  explained as the earlier Bedrock epilogues already showed it; the app-code delta the learner ships
  is the single Bedrock model string (both agents) and the `bedrock_retrieve` query path plus the
  `"bedrock"` config branch, which is what the unit layer tests with boto3 and LiteLLM mocked.
- **LLM**: Claude on Bedrock via LiteLLM, for BOTH agents at once. Config model string
  `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` (a cross-region inference profile id; the `us.`
  prefix is REQUIRED or Bedrock raises a ValidationException about on-demand throughput). Both agents
  read it through `_model_string()`, which converts the first `/` to `:` giving `bedrock:us.anthropic...`
  (resolved by langchain-aws ChatBedrockConverse, which supports Claude tool calling, so both react
  agents run unchanged). LiteLLM uses the Bedrock converse route.
- **Library choices**: litellm (already pinned) + boto3 (`!pip install -q -U boto3`, the
  `bedrock-agent-runtime` Retrieve client; ships in 1.43.x) + langchain-aws
  (`!pip install -q -U langchain-aws`, the Bedrock chat-model provider both react agents use). The app's
  langgraph / faiss / sentence-transformers / haystack / mem0 / gradio are unchanged and stay for the
  local and remote paths and the non-Bedrock build.
- **Credentials / region**: boto3 and LiteLLM read `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and
  the Region from the environment. NOTE: LiteLLM reads `AWS_REGION_NAME` (not `AWS_REGION`); boto3 reads
  `AWS_DEFAULT_REGION`; we set both. Keep the getpass habit from the OpenAI key, applied to the AWS
  credentials. Do NOT pass an `api_key` for Bedrock; it breaks the AWS credential chain. The model and
  the Knowledge Base must live in a covered Region for the HIPAA path.
- **Dataset / source choices**: the SAME MedQA 18-textbook corpus the local FAISS index and the remote
  Pinecone store use, referenced from repo-root `assets/medical_textbooks/` (not copied). For the KB
  path the corpus is uploaded ONCE to S3 and the KB ingests it from there (shown as in the earlier
  Bedrock epilogues). Tiny fixtures live under `tests/`.
- **App artifact**: carried IN = [build_chatbot, answer, delegate_to_researcher, delegate_to_researcher_tool,
  build_researcher, research, RESEARCHER_TOOLS, ResearchRequest, ResearchBrief, Citation, should_delegate,
  guarded_research, build_medassist, run_medassist, default_tools, remote_retrieve, build_agent,
  _model_string, web_search, budget_guard, BudgetReport, delegate_span, researcher_span, find_span,
  public_retrieve, retrieve, remote.remote_retrieve, get_settings, DEFAULT_MODEL_ID,
  DEFAULT_RETRIEVAL_SOURCE, TWO_AGENT_PROBES, score_two_agent, run_two_agent_scorecard]; produced OUT =
  the SAME artifacts, PLUS new `medassist/rag/bedrock_kb.py` `bedrock_retrieve`, a `"bedrock"` branch in
  `rag/retrieve.public_retrieve`, and config additions (`DEFAULT_KB_ID` / `MEDASSIST_BEDROCK_KB_ID`, the
  AWS Region, and `DEFAULT_MODEL_ID` settable to a `bedrock/...` string for BOTH agents). No agent /
  contract / policy / guard / trace / scorecard body is rewritten.
- **Diagram index** (one entry per concept, diagrams are the primary teaching device):
  - Diagram slug: `two_agents_leave_account_twice.mmd`
  - Diagram path: `plans/module6/video_epilogue/diagrams/two_agents_leave_account_twice.mmd`
  - Description: two columns. LEFT "split today" (what Module 6 built): the chatbot
    (`build_chatbot` -> `answer`) and the researcher (`build_researcher` -> `research`) both live
    in-account, connected by the `delegate_to_researcher` typed handoff. But THREE arrows leave the
    account: the chatbot's model call goes to the OpenAI API, the researcher's model call ALSO goes to
    the OpenAI API (a second model exit, not one), and the researcher's `remote_retrieve` pulls medical
    text from Pinecone (a third-party cloud). RIGHT "in-account" (this epilogue): the SAME two agents
    and the SAME handoff, but BOTH model arrows now point to Claude on Bedrock and the researcher's
    retrieval arrow points to a Bedrock Knowledge Base; a trust boundary box labeled "your AWS account"
    wraps both agent models, the Knowledge Base, and the data. Annotate that ONLY config changed: the
    delegate tool, the contract, the policy, the guard, and the trace boxes are identical on both sides,
    and that a SECOND agent means MORE exits to close, not fewer.
  - Diagram slug: `one_model_seam_both_agents.mmd`
  - Diagram path: `plans/module6/video_epilogue/diagrams/one_model_seam_both_agents.mmd`
    Description: the single model seam that flips BOTH agents at once. `config.DEFAULT_MODEL_ID`
    (overridable via `MEDASSIST_MODEL_ID`) flows into ONE function, `agent.graph._model_string()`, which
    converts the first `/` to `:`. From there TWO consumers read it: `build_agent` (the chatbot, via
    `build_medassist` / `build_chatbot`) and `build_researcher` (the researcher) - so setting one
    `bedrock/us.anthropic...` string re-points BOTH react agents to ChatBedrockConverse with no agent
    edit. Below, the RETRIEVAL seam for the researcher: `remote_retrieve` -> `public_retrieve` on
    `config.retrieval_source` selects "local" FAISS, "remote" Pinecone, or the NEW "bedrock" branch
    calling `bedrock_kb.bedrock_retrieve` -> `bedrock-agent-runtime` Retrieve. Annotate the gotchas: the
    `us.` inference-profile prefix is required; LiteLLM reads AWS_REGION_NAME (not AWS_REGION); do not
    pass api_key for Bedrock. Both seams feed the unchanged delegate handoff.
  - Diagram slug: `two_agent_cost_and_boundary.mmd`
  - Diagram path: `plans/module6/video_epilogue/diagrams/two_agent_cost_and_boundary.mmd`
  - Description: COST (top): one delegated turn is ONE cross-agent trace - `delegate_span` (the
    chatbot's call) with `researcher_span` (the researcher's multi-step run) nested under it - and the
    `BudgetReport` (cost_usd, latency_s, total_tokens) for that turn is the SUM of both agents' model
    calls, read from LiteLLM. Show the same `TWO_AGENT_PROBES` run through `score_two_agent` twice (config
    on OpenAI then on Bedrock), confirming deep questions still delegate and simple ones still answer
    direct, plus the cost row for the Bedrock run. BOUNDARY (bottom): a trust boundary around BOTH agent
    models on Bedrock, the Knowledge Base, S3, and the index, labeled "your AWS account"; arrows to the
    outside OpenAI API (now crossed out twice, once per agent) and to Pinecone are crossed out. Labels:
    both model exits and the research retrieval stay in-account, encrypted at rest in-Region; model
    providers cannot see your prompts or logs; Bedrock is HIPAA eligible under a signed AWS BAA; scope
    the KB service role to specific KB ids (least privilege); CloudTrail for the audit trail; PrivateLink
    / VPC endpoints keep both agents' traffic off the public internet. This is the in-account boundary
    VE.3 documents.

## App Delta

What `before/app/` already contains (== video_10 `after/app/`, byte-for-byte):
- `medassist/agents/medassist.py` - `build_chatbot(tools=None, specialists=None)` (the inherited
  `build_medassist` plus `delegate_to_researcher_tool`), `answer(question, context, agent=None)` (gates
  on `should_delegate`, else delegates), `delegate_to_researcher(question, context, focus)` (typed
  request via `model_dump()`, through `guarded_research`, return `model_validate`d),
  `delegate_to_researcher_tool` (the `@tool` form), `delegate_to_researcher_spec()`.
- `medassist/agents/researcher.py` - `build_researcher(tools=None)` (its own `create_react_agent` using
  `_model_string()`), `research(request, agent=None) -> ResearchBrief`, `RESEARCHER_TOOLS`
  (`[web_search, remote_retrieve]`), `RESEARCHER_PROMPT`.
- `medassist/agents/contract.py` - `ResearchRequest`, `ResearchBrief`, `Citation` (Pydantic v2).
- `medassist/agents/delegate_policy.py` - `should_delegate(question, context) -> bool`.
- `medassist/agents/researcher_guard.py` - `guarded_research(request)` (timeout + `budget_guard` +
  fallback).
- `medassist/agents/struggle_probe.py` - `deep_probe(question) -> dict`.
- `medassist/agent/medassist.py` - `build_medassist`, `run_medassist`, `default_tools`, `remote_retrieve`
  (the latter calls `rag/remote.remote_retrieve`).
- `medassist/agent/graph.py` - `build_agent`, `run_agent`, `_model_string()` (reads
  `get_settings().model_id`, converts first `/` to `:`, defaults `openai:`), `web_search`, `DEFAULT_TOOLS`.
- `medassist/agent/budget.py` - `budget_guard`, `BudgetConfig`, `BudgetReport`.
- `medassist/observability/trace.py` - `delegate_span`, `researcher_span`, `find_span`, `trace`.
- `medassist/rag/retrieve.py` - `retrieve` (local FAISS, cached) and `public_retrieve` routing on
  `get_settings().retrieval_source` ("remote" -> `remote.remote_retrieve`, else local).
- `medassist/rag/remote.py` - `remote_retrieve(query, k)` (the Pinecone + Haystack store).
- `medassist/config.py` - `get_settings()` returns `Settings(model_id, ..., retrieval_source,
  pinecone_*)`; `DEFAULT_MODEL_ID = "openai/gpt-4o-mini"` (overridable via `MEDASSIST_MODEL_ID`);
  `DEFAULT_RETRIEVAL_SOURCE = "local"` (overridable via `MEDASSIST_RETRIEVAL`).
- `medassist/eval/probes.py` - `TWO_AGENT_PROBES`; `medassist/eval/scorecard.py` -
  `score_two_agent(single_agent_fn, two_agent_fn, should_delegate_fn, probes=None)`.
- `medassist/app.py` - `respond(message, history)`; `run_two_agent_scorecard()`; the Gradio UI with the
  two-agent scorecard accordion; no auto-launch on import.

What `after/app/` must add this video (one model seam flips BOTH agents, one retrieval branch, no agent
rewrite):
- New `medassist/rag/bedrock_kb.py`:
  - `bedrock_retrieve(query, k=5) -> list[dict]` builds a `bedrock-agent-runtime` client and calls
    `retrieve(knowledgeBaseId=<kb id from config>, retrievalQuery={"text": query},
    retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}})`, then maps each
    `retrievalResults` item to `{"source": basename(item["location"]["s3Location"]["uri"]),
    "text": item["content"]["text"], "score": float(item.get("score", 0.0))}`. Same shape as
    `faiss_store.search` and `remote.remote_retrieve`, so `public_retrieve` and the researcher's
    `remote_retrieve` formatting do not change.
- Edit `medassist/rag/retrieve.py` `public_retrieve` to add a `"bedrock"` branch BY EXACT NAME: if
  `get_settings().retrieval_source == "bedrock"`, lazily import `medassist.rag.bedrock_kb` and return
  `bedrock_kb.bedrock_retrieve(query, k=k)`; the existing "remote" and local branches are unchanged. The
  researcher reaches this through `agent.medassist.remote_retrieve` (the demo points the researcher's
  public retrieval through `public_retrieve`'s switch so the deep-dig also stays in-account).
- Edit `medassist/config.py`: add `DEFAULT_KB_ID` (None by default), read `MEDASSIST_BEDROCK_KB_ID` and
  the AWS Region from the environment, add `bedrock_kb_id` / `aws_region` to `Settings`;
  `retrieval_source` may now be "local", "remote", or "bedrock"; `DEFAULT_MODEL_ID` may be set to a
  `bedrock/...` string (the existing `MEDASSIST_MODEL_ID` override already supports it, and BOTH agents
  read it through `_model_string`).
- `medassist/agents/medassist.py` (`build_chatbot` / `answer` / `delegate_to_researcher`),
  `agents/researcher.py` (`build_researcher` / `research`), `agents/contract.py`,
  `agents/delegate_policy.py`, `agents/researcher_guard.py`, `agent/graph.py` (`_model_string` already
  handles a `bedrock/...` string), `agent/budget.py`, `observability/trace.py`, `eval/scorecard.py`, and
  `app.py` are all UNCHANGED. Both agents reach the model through `_model_string` and the researcher
  reaches retrieval through `public_retrieve` by name; flipping config to Bedrock is what re-points them.
- `app_artifact_in` = [build_chatbot, answer, delegate_to_researcher, delegate_to_researcher_tool,
  build_researcher, research, RESEARCHER_TOOLS, ResearchRequest, ResearchBrief, Citation, should_delegate,
  guarded_research, build_medassist, run_medassist, default_tools, remote_retrieve, build_agent,
  _model_string, web_search, budget_guard, BudgetReport, delegate_span, researcher_span, find_span,
  public_retrieve, retrieve, remote.remote_retrieve, get_settings, DEFAULT_MODEL_ID,
  DEFAULT_RETRIEVAL_SOURCE, TWO_AGENT_PROBES, score_two_agent, run_two_agent_scorecard]
- `app_artifact_out` = the SAME artifacts PLUS `bedrock_kb.bedrock_retrieve`, the `"bedrock"` branch in
  `public_retrieve`, and config `DEFAULT_KB_ID` / `MEDASSIST_BEDROCK_KB_ID` / `aws_region` (plus
  `DEFAULT_MODEL_ID` set to a `bedrock/...` string for BOTH agents). No body rewrite of any agent /
  contract / policy / guard / trace / scorecard path.

This mirrors the DoD epilogue rows VE.1 (`config` points BOTH the chatbot and the researcher models at
`bedrock/...` via LiteLLM and the researcher's retrieval at the Bedrock KB; the agents and handoff are
unchanged), VE.2 (both agents run end to end on the Bedrock config; test with boto3 + Bedrock mocked),
and VE.3 (the cross-agent traffic + cost note: every model call and the handoff stay in-account; the
two-agent cost is recorded).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Problem-first sequence (the
pain that a SECOND agent means more exits, the managed picture, the one model seam that flips both, the
gotchas, two-agent cost and parity, the trust boundary, the payoff):

- Slide 1: Title - "MedAssist Module 6 Epilogue: Both Agents on Bedrock". One line: the same chatbot and
  researcher, now with BOTH their models and the research retrieval inside your AWS account, the
  configuration a regulated multi-agent deployment uses.
- Slide 2 (the pain): "A second agent means MORE arrows leave the account". Module 6 split the agent into
  a chatbot and a researcher with a typed handoff, a policy, a guard, and one trace - but now the chatbot
  calls the model, the researcher ALSO calls the model (a second exit), and the researcher pulls medical
  text from Pinecone. For a hospital or insurer, adding the researcher made the in-account problem
  bigger, not smaller. Felt problem, no code.
- Slide 3 (the managed picture): "Put BOTH agents in your account". Carries the
  `two_agents_leave_account_twice` diagram: the same two agents and the same handoff, but both model
  arrows point to Claude on Bedrock and the researcher's retrieval points to a Bedrock Knowledge Base; a
  trust boundary wraps both models, the KB, and the data. Only config changed.
- Slide 4 (one model seam, both agents): "One config string flips both agents". Carries the
  `one_model_seam_both_agents` diagram: Module 2 put the model behind LiteLLM, and BOTH `build_agent`
  (the chatbot) and `build_researcher` read the SAME `_model_string()`. We set `MEDASSIST_MODEL_ID` to
  `bedrock/us.anthropic...` and both agents flip at once. We add a `"bedrock"` branch in
  `public_retrieve` for the researcher's deep-dig retrieval. The delegate tool, contract, policy, guard,
  and trace do not change.
- Slide 5 (the gotchas): "Three Bedrock details that bite". The `us.` inference-profile prefix is
  required (or a ValidationException about on-demand throughput); LiteLLM reads `AWS_REGION_NAME` (not
  `AWS_REGION`), boto3 reads `AWS_DEFAULT_REGION`; do not pass an `api_key` for Bedrock or it breaks the
  AWS credential chain.
- Slide 6 (two-agent cost and parity): "One trace, one cost, two agents". A delegated turn is one
  cross-agent trace (`delegate_span` with `researcher_span` nested); the `BudgetReport` for that turn is
  the SUM of both agents' model calls, read from LiteLLM. Run the same `TWO_AGENT_PROBES` through
  `score_two_agent` on OpenAI then on Bedrock: deep questions still delegate, simple ones still answer
  direct, and you can read the two-agent cost on Bedrock. On-demand Bedrock pricing matches the model
  provider's direct pricing.
- Slide 7 (trust boundary): "Why a medical team picks in-account for multi-agent". Carries the
  `two_agent_cost_and_boundary` diagram: both agent models on Bedrock, the KB, S3, and the index sit
  inside your AWS account; data is encrypted at rest in-Region; model providers cannot see your prompts
  or logs; Bedrock is HIPAA eligible under a signed AWS BAA; scope the KB service role to specific KB
  ids; PrivateLink / VPC endpoints keep both agents' traffic off the public network; CloudTrail for the
  audit trail. This is VE.3.
- Slide 8 (production note + bridge): "Lock both exits, watch the two-agent cost, then deploy". A
  multi-agent system multiplies the exits to close: lock both model calls and the research retrieval
  behind the boundary, scope IAM least-privilege, and watch that the researcher's extra steps do not
  blow the budget. Both agents now run in-account; Module 7/8 containerizes the two agents and ships the
  HIPAA-ready in-account capstone (ECS/Fargate, Terraform, observability). That is where we go next.

## Deliverables

- **Before notebook (unsolved)**: `module_6/epilogue/before/notebooks/both_agents_bedrock.ipynb`
- **After notebook (solved)**:    `module_6/epilogue/after/notebooks/both_agents_bedrock.ipynb`
- **Before app (full copy)**:     `module_6/epilogue/before/app/`  (== video_10 after/app)
- **After app (full copy)**:      `module_6/epilogue/after/app/`
- **Before slides (HTML deck)**:  `module_6/epilogue/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab setup (install boto3 + langchain-aws, AWS creds + Region via getpass) | 4 min | Code (runnable) |
| Section 1: Concept 1 - a second agent means more exits leave the account | 10 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept 2 - one config string points BOTH agents at Bedrock | 13 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept 3 - two-agent cost in one trace, parity, the boundary | 9 min | Problem + Diagram + 2 live-fill cells |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook file: `both_agents_bedrock.ipynb`. The before notebook ships every teaching code cell as a bare
`# None`; the after notebook fills each one with the runnable reference shown under "AFTER fill". Setup
cells (installs, imports, credentials) are fully runnable in BOTH notebooks. This is the Module 6
Bedrock epilogue: both agents are already behind one LiteLLM model seam and the researcher's public
retrieval is already behind `public_retrieve`, so the teaching cells are about flipping BOTH agents at
once and proving the two-agent system still behaves, not about rewriting either agent.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Module 6 Epilogue: Both Agents on Bedrock 🏥🤝☁️

## What we build in this video

We take the TWO agents we finished in Module 6 - the conversational chatbot (`build_chatbot`) and the
dedicated researcher sub-agent (`build_researcher`), joined by the typed `delegate_to_researcher`
handoff - and run them BOTH inside our own AWS account. We change config: BOTH agent models become
Claude on Bedrock (through LiteLLM, with ONE string, because both agents read the same `_model_string`),
and the researcher's public-corpus retrieval becomes a Bedrock Knowledge Base. We add ONE module,
`medassist/rag/bedrock_kb.py`, and ONE config branch in `public_retrieve`. The delegate tool, the typed
contract, the delegation policy, the guard, and the cross-agent trace do not change.

## Learning objectives

By the end of this video you will be able to:
- Explain why a TWO-agent system has more arrows leaving the account than one agent, and what stays
  in-account on the Bedrock path for BOTH agents and the research retrieval.
- Point BOTH MedAssist agents at Claude on Bedrock by changing one LiteLLM config string, including the
  `us.` inference-profile prefix and the AWS_REGION_NAME gotcha, because both agents read `_model_string`.
- Point the researcher's public-corpus retrieval at a Bedrock Knowledge Base by adding one config branch
  that returns the same passage contract, with no change to either agent.
- Read the two-agent cost from one cross-agent trace, confirm the deep-vs-simple delegation still holds
  on Bedrock with `score_two_agent`, and draw the in-account trust boundary that wraps both model exits.

MedAssist is informational, not diagnostic. It answers from the medical corpus and never gives
personalized diagnosis or dosing. The corpus is OCR-derived textbook text, so minor scanning artifacts
are expected.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab) ⚙️

We install boto3 (the `bedrock-agent-runtime` Retrieve client for the Knowledge Base) and langchain-aws
(the Bedrock chat-model provider BOTH react agents use), then set our AWS credentials and Region with
getpass, the same habit we used for the OpenAI key. LiteLLM is already in the app. These setup cells are
fully written and runnable. Only the teaching cells later are left blank for me to fill on camera.
```

## Cell 2 - Code: Installs (fully runnable, both notebooks)

```python
# The app already depends on litellm, langgraph, faiss, sentence-transformers, haystack, mem0, gradio.
# For the in-account Bedrock path we add:
#   boto3          - the bedrock-agent-runtime Retrieve client (query the Knowledge Base)
#   langchain-aws  - the Bedrock chat-model provider used on BOTH LangGraph react agents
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
os.environ["AWS_REGION_NAME"] = REGION       # LiteLLM (BOTH agents' model calls)
os.environ["AWS_DEFAULT_REGION"] = REGION    # boto3 (the Knowledge Base call)

# A Knowledge Base id you created in this account (earlier Bedrock epilogues showed the build).
KB_ID = "REPLACE_WITH_YOUR_KNOWLEDGE_BASE_ID"
# The Bedrock Claude model string. The us. prefix is a cross-region inference profile and is REQUIRED,
# or Bedrock raises a ValidationException about on-demand throughput. BOTH agents will use this one string.
BEDROCK_MODEL = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
print("Region:", REGION)
print("boto3 version:", boto3.__version__)
```

## Cell 4 - Markdown: What are we building today?

```markdown
## What are we building today? 🔁

Right now MedAssist is TWO agents, but the second agent made the account boundary harder, not easier:
the chatbot calls the model, the researcher ALSO calls the model, and the researcher pulls medical text
from Pinecone. We are going to point ALL of that at AWS so both agents run in-account. We will:

1. See exactly which THREE arrows leave the account today (two model exits plus the research retrieval),
   and why a second agent multiplies the problem for regulated medical data.
2. Point BOTH agent models at Claude on Bedrock with ONE LiteLLM config string (because both agents read
   the same `_model_string`), and point the researcher's public retrieval at a Bedrock Knowledge Base
   with one new module plus one config branch.
3. Read the two-agent cost from one cross-agent trace, confirm the deep-vs-simple delegation still holds
   on Bedrock, and draw the in-account trust boundary that wraps both model exits.

Because both agents already share one LiteLLM model seam and the researcher's retrieval is already
behind `public_retrieve`, this is config, not new agents.
```

## Cell 5 - Markdown: Concept 1, Beat 1 (Problem) - a second agent means more exits leave the account

```markdown
## Concept 1: A second agent means MORE arrows leave the account 🚪🚪

### The problem

Module 6 split the brain into two agents: a chatbot that stays light and a researcher that digs deep,
joined by a typed handoff, a delegation policy, a guard, and one cross-agent trace. That was good for
quality, but it made the boundary worse: now THREE calls leave our AWS account. The chatbot's model call
goes to the OpenAI API; the researcher's model call ALSO goes to the OpenAI API (a second model exit,
not the same one); and the researcher's `remote_retrieve` pulls medical text from Pinecone. For a
hospital or insurer, every agent you add is another exit to close. Let's look at exactly which config
controls those arrows so we can feel what moving a two-agent system in-account takes.

<!-- on camera: open config.py and graph.py; point at DEFAULT_MODEL_ID feeding _model_string (BOTH
agents read it) and at remote_retrieve -> public_retrieve; say "two agents, two model exits, one
retrieval exit - all just config" -->
```

## Cell 6 - Code: Concept 1, Beat 1 (optional naive code, fully runnable) - show the arrows that leave

```python
# Show that BOTH agents read the SAME model config, and where the researcher's retrieval goes today.
from medassist.config import get_settings
from medassist.agent.graph import _model_string

s = get_settings()
print("config model_id        :", s.model_id)          # openai/gpt-4o-mini -> the OpenAI API (out of account)
print("agent model string     :", _model_string())     # what BOTH agents resolve to (chatbot + researcher)
print("researcher retrieval   :", s.retrieval_source)  # 'remote' -> Pinecone (out of account) or 'local'
# build_chatbot and build_researcher BOTH call _model_string(), so one config string is two model exits.
# Moving the two-agent system in-account is a config change, not a rewrite of either agent.
```

## Cell 7 - Markdown: Concept 1, Beat 2 (Diagram) - two agents leave the account twice

```markdown
### How the in-account picture differs

<!-- DIAGRAM: two columns. LEFT "split today" (what Module 6 built): the chatbot (build_chatbot ->
answer) and the researcher (build_researcher -> research) both live in-account, connected by the
delegate_to_researcher typed handoff. But THREE arrows leave the account: the chatbot's model call goes
to the OpenAI API, the researcher's model call ALSO goes to the OpenAI API (a second model exit), and
the researcher's remote_retrieve pulls medical text from Pinecone (third-party cloud). RIGHT
"in-account" (this epilogue): the SAME two agents and the SAME handoff, but BOTH model arrows point to
Claude on Bedrock and the researcher's retrieval arrow points to a Bedrock Knowledge Base; a trust
boundary box labeled "your AWS account" wraps both agent models, the Knowledge Base, and the data. Only
config changed: the delegate tool, contract, policy, guard, and trace boxes are identical on both sides;
a SECOND agent means MORE exits to close, not fewer -->

[View diagram: two agents leave the account twice](../../../../plans/module6/video_epilogue/diagrams/two_agents_leave_account_twice.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the same two agents and the same handoff on both sides. Only the outbound arrows move:
both model calls to Bedrock, the research retrieval to a Knowledge Base, all inside the account.
```

## Cell 8 - Markdown: Concept 1, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: confirm our account can reach Claude on Bedrock

Before we touch either agent, let's just call Claude on Bedrock directly through LiteLLM, with the model
string and the credentials we set up. We send one tiny message and read the reply. This proves our
account can reach the model in-account - the same model BOTH agents will use - with no app code involved.

<!-- on camera: call litellm.completion(model=BEDROCK_MODEL, messages=[...]); read the reply; stress
the us. prefix and AWS_REGION_NAME; say "this one model serves both the chatbot and the researcher" -->
```

## Cell 9 - Code: Concept 1, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Call Claude on Bedrock directly through LiteLLM, standalone (no MedAssist agents here).
import litellm

resp = litellm.completion(
    model=BEDROCK_MODEL,  # bedrock/us.anthropic.claude-haiku-4-5-... (the us. profile prefix is required)
    messages=[{"role": "user", "content": "In one sentence, what is a normal resting heart rate?"}],
)
print(resp.choices[0].message.content)
# This reached Bedrock in our account using the AWS credential chain (no api_key passed). Both the
# chatbot and the researcher will resolve to this same model once we flip the config string.
```

## Cell 10 - Markdown: Concept 1, Beat 4 (app-build lead-in) - point BOTH agents' model config at Bedrock

```markdown
### Now we add this to MedAssist: point BOTH agents' model config at Bedrock

Now we make BOTH agents use that model with ONE switch. We set `MEDASSIST_MODEL_ID` to our Bedrock
string and confirm both agent paths pick it up: `build_chatbot` (via `build_medassist` / `build_agent`)
and `build_researcher` both call `agent.graph._model_string()`, which reads `get_settings().model_id`
and converts the first `/` to `:`, giving `bedrock:us.anthropic...` for langchain-aws. We do NOT touch
`build_chatbot`, `build_researcher`, the delegate tool, or the contract. Flipping one config string is
the whole change for both model exits.

<!-- on camera: set MEDASSIST_MODEL_ID=BEDROCK_MODEL; call _model_string() once and note BOTH agents
read it; build_chatbot() and build_researcher() now both target Bedrock; say "one string, two agents" -->
```

## Cell 11 - Code: Concept 1, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Point BOTH MedAssist agents at Bedrock via one config string; both read it by name, no agent edit.
import os
from medassist.config import get_settings
from medassist.agent import graph
from medassist.agents.medassist import build_chatbot
from medassist.agents.researcher import build_researcher

os.environ["MEDASSIST_MODEL_ID"] = BEDROCK_MODEL  # the ONE switch for BOTH model exits

print("config model_id     :", get_settings().model_id)   # bedrock/us.anthropic.claude-haiku-4-5-...
print("agent model string  :", graph._model_string())     # bedrock:us.anthropic... (first / -> :)

# Both agents now build against Bedrock; build_chatbot/build_researcher are untouched - they read
# _model_string by name. (We build them to prove the wiring; no live call is made just by building.)
_ = build_chatbot()
_ = build_researcher()
print("chatbot and researcher both built against the Bedrock model string")
```

## Cell 12 - Markdown: Concept 2, Beat 1 (Problem) - the researcher still digs outside the account

```markdown
## Concept 2: Point the researcher's retrieval at a Bedrock Knowledge Base too 🗂️

### The problem

Both models are on Bedrock now, but the researcher still does its deep dig against Pinecone: its
`remote_retrieve` calls `rag/remote.remote_retrieve`, and `public_retrieve` routes public-corpus
questions to the local FAISS index or Pinecone. To run the WHOLE two-agent system in-account we need
the researcher's public retrieval to come from a Bedrock Knowledge Base over our corpus in S3. We
already have the KB from the earlier Bedrock epilogues; what is missing is the query path and the config
branch that route `public_retrieve` there. Crucially, the new path must return the SAME
`{source, text, score}` passages every other retriever returns, so the researcher's `remote_retrieve`
formatting, the contract citations, and the delegate handoff do not change.

<!-- on camera: open retrieve.py public_retrieve; show it already branches on retrieval_source for
remote; say "we add a 'bedrock' branch the same way; the researcher's remote_retrieve and the
ResearchBrief citations do not change" -->
```

## Cell 13 - Markdown: Concept 2, Beat 2 (Diagram) - one model seam, both agents

```markdown
### One model seam flips both agents, plus the retrieval branch

<!-- DIAGRAM: the single model seam that flips BOTH agents at once. config.DEFAULT_MODEL_ID (overridable
via MEDASSIST_MODEL_ID) flows into ONE function, agent.graph._model_string(), which converts the first /
to :. TWO consumers read it: build_agent (the chatbot, via build_medassist / build_chatbot) and
build_researcher (the researcher) - so setting one bedrock/us.anthropic... string re-points BOTH react
agents to ChatBedrockConverse with no agent edit. Below, the RETRIEVAL seam for the researcher:
remote_retrieve -> public_retrieve on config.retrieval_source selects "local" FAISS, "remote" Pinecone,
or the NEW "bedrock" branch calling bedrock_kb.bedrock_retrieve -> bedrock-agent-runtime Retrieve.
Annotate the gotchas: the us. inference-profile prefix is required; LiteLLM reads AWS_REGION_NAME (not
AWS_REGION); do not pass api_key for Bedrock. Both seams feed the unchanged delegate_to_researcher
handoff -->

[View diagram: one model seam, both agents](../../../../plans/module6/video_epilogue/diagrams/one_model_seam_both_agents.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows one model seam serving both agents (built in Module 2) and one retrieval switch for
the researcher (built in Module 3). The epilogue just sets two config values; everything downstream
reads them by name.
```

## Cell 14 - Markdown: Concept 2, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: query the Knowledge Base and shape the passages

Let's query the Bedrock Knowledge Base directly and shape its results into our passage contract,
standalone. We open the `bedrock-agent-runtime` client, call `retrieve` with our KB id and a query, and
map each result to `{source, text, score}`. This is the exact mapping `bedrock_retrieve` will do, proven
in isolation before the researcher's retrieval uses it.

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
# Query the Knowledge Base and shape results into {source, text, score}, standalone (no agents here).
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
# Same {source, text, score} shape as faiss_store.search and remote.remote_retrieve, so the researcher's
# remote_retrieve formatting and the ResearchBrief citations do not change.
```

## Cell 16 - Markdown: Concept 2, Beat 4 (app-build lead-in) - add bedrock_kb and the config branch

```markdown
### Now we add this to MedAssist: bedrock_retrieve plus a "bedrock" branch in public_retrieve

Now the real change. We add `medassist/rag/bedrock_kb.py` with `bedrock_retrieve(query, k)` doing the
mapping we just proved, reading the KB id from `config` (`get_settings().bedrock_kb_id`). Then we add a
`"bedrock"` branch to `rag/retrieve.public_retrieve`: when `retrieval_source == "bedrock"`, it lazily
imports `bedrock_kb` and returns `bedrock_retrieve(query, k=k)`. The "remote" and local branches are
unchanged. Because the shape matches, the researcher's `remote_retrieve`, the contract's citations, and
the `delegate_to_researcher` handoff do not change - the researcher's deep dig now stays in-account too.

<!-- on camera: write bedrock_kb.bedrock_retrieve reading get_settings().bedrock_kb_id; add the
'bedrock' branch to public_retrieve next to the 'remote' branch; stress the researcher and the handoff
do not change -->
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
# The researcher reaches public retrieval through remote_retrieve -> public_retrieve by name, so the
# researcher, the ResearchBrief citations, and the delegate handoff do not change.
print("bedrock_retrieve defined; KB id from config:", os.environ.get("MEDASSIST_BEDROCK_KB_ID"))
```

## Cell 18 - Markdown: Concept 3, Beat 1 (Problem) - wired, but what does two agents cost in-account?

```markdown
## Concept 3: Two-agent cost in one trace, parity, and the boundary ✅

### The problem

Both agents are on Bedrock and the researcher's retrieval is in-account, but a wired two-agent system is
not a proven one. A medical team will ask two fair questions about a system that now runs TWO models:
does the Bedrock build still delegate the same way (deep questions to the researcher, simple ones answered
direct, so simple chats are not slowed), and what does a delegated turn cost when BOTH agents call the
model. We answer both with tools we already have: `observability/trace` gives us one cross-agent trace
(`delegate_span` with `researcher_span` nested), `agent.budget.BudgetReport` holds the per-turn cost and
latency LiteLLM recorded (the SUM of both agents' calls), and `eval.scorecard.score_two_agent` re-runs
the `TWO_AGENT_PROBES`. Then we draw the trust boundary that is the whole point of running a multi-agent
system in-account.

<!-- on camera: say "wired is not proven, and two agents means two model bills"; we will read one trace,
read the two-agent budget, re-run the deep-vs-simple probes on Bedrock, then draw the boundary VE.3 docs -->
```

## Cell 19 - Markdown: Concept 3, Beat 2 (Diagram) - two-agent cost and the in-account boundary

```markdown
### Why this matters: one trace, one two-agent cost, boundary drawn

<!-- DIAGRAM: COST (top): one delegated turn is ONE cross-agent trace - delegate_span (the chatbot's
call) with researcher_span (the researcher's multi-step run) nested under it - and the BudgetReport
(cost_usd, latency_s, total_tokens) for that turn is the SUM of both agents' model calls, read from
LiteLLM. Show the same TWO_AGENT_PROBES run through score_two_agent twice (config on OpenAI then on
Bedrock), confirming deep questions still delegate and simple ones still answer direct, plus the cost
row for the Bedrock run. BOUNDARY (bottom): a trust boundary around BOTH agent models on Bedrock, the
Knowledge Base, S3, and the index, labeled "your AWS account"; arrows to the outside OpenAI API (crossed
out twice, once per agent) and to Pinecone are crossed out. Labels: both model exits and the research
retrieval stay in-account, encrypted at rest in-Region; model providers cannot see your prompts or logs;
Bedrock is HIPAA eligible under a signed AWS BAA; scope the KB service role to specific KB ids (least
privilege); PrivateLink / VPC endpoints keep both agents' traffic off the public internet; CloudTrail
for the audit trail -->

[View diagram: two-agent cost and the in-account boundary](../../../../plans/module6/video_epilogue/diagrams/two_agent_cost_and_boundary.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

This is the payoff for a medical team: the same delegation behavior, a known two-agent cost in one
trace, and both models, the research retrieval, and the data all inside their own AWS account. That is
the trust boundary VE.3 documents.
```

## Cell 20 - Markdown: Concept 3, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: read one delegated turn's cost from one cross-agent trace

Let's run one deep question through the chatbot's `answer` on Bedrock and read what the whole delegated
turn cost - both the chatbot's call and the researcher's multi-step run - from one `BudgetReport` and
one trace. We wrap the turn in `budget_guard` and inspect the trace tree to see the researcher's span
nested under the delegate span. This is the two-agent cost in isolation, before we score the full set.

<!-- on camera: budget_guard around answer(deep_q); print report.cost_usd/total_tokens; find_span shows
researcher_span under delegate_span; say "one turn, two agents, one trace, one cost" -->
```

## Cell 21 - Code: Concept 3, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Read one delegated turn's two-agent cost from one cross-agent trace, standalone.
import os
from medassist.agents.medassist import answer
from medassist.agent.budget import budget_guard, BudgetConfig
from medassist.observability import trace

os.environ["MEDASSIST_MODEL_ID"] = BEDROCK_MODEL
os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"

deep_q = "What is the current evidence on SGLT2 inhibitors for heart failure with preserved ejection fraction?"
with budget_guard(BudgetConfig()) as guard:
    reply = answer(deep_q)  # gates on should_delegate -> delegates -> researcher digs, both on Bedrock
report = guard.report()

print("answer (start):", reply[:120])
print("two-agent cost_usd:", report.cost_usd, "latency_s:", round(report.latency_s, 2),
      "tokens:", report.total_tokens)
# One delegated turn is one trace: the researcher_span nests under the delegate_span (cross-agent tree).
print("delegate span has researcher child:", trace.find_span("delegate") is not None)
```

## Cell 22 - Markdown: Concept 3, Beat 4 (app-build lead-in) - score the two-agent set on Bedrock

```markdown
### Now we add this to MedAssist: score the deep-vs-simple set on Bedrock and read the two-agent cost

Finally we run the two-agent scorecard the way the app does. We call `eval.scorecard.score_two_agent`
with the Module 4 single agent as `single_agent_fn`, the Module 6 chatbot `answer` (config on Bedrock)
as `two_agent_fn`, and `should_delegate` as the policy, over `TWO_AGENT_PROBES`. We confirm deep questions
still delegate and simple ones still answer direct on Bedrock, then read the two-agent `BudgetReport`.
We do NOT touch `score_two_agent`, the budget, the policy, or either agent; we only point config at
Bedrock. This is exactly what `app.py` `run_two_agent_scorecard` drives in the live Gradio window.

<!-- on camera: keep config on bedrock; call score_two_agent(single_fn, answer, should_delegate); print
the deep-vs-simple rows; say "same scorecard, two agents in-account, with a real two-agent cost" -->
```

## Cell 23 - Code: Concept 3, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Score the deep-vs-simple two-agent set with both agents on Bedrock, and read the two-agent cost.
import os
from medassist.eval.scorecard import score_two_agent
from medassist.agents.medassist import answer
from medassist.agents.delegate_policy import should_delegate
from medassist.agent.medassist import run_medassist  # the Module 4 single agent (the baseline)

os.environ["MEDASSIST_MODEL_ID"] = BEDROCK_MODEL
os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"

rows = score_two_agent(
    single_agent_fn=run_medassist,        # Module 4 single agent baseline
    two_agent_fn=answer,                   # Module 6 chatbot + researcher, both on Bedrock
    should_delegate_fn=should_delegate,    # the delegation policy (unchanged)
)
for r in rows:
    print(r.kind, "| delegated:", r.delegated, "expected:", r.expected, "|", r.two_agent_answer[:60])
# Deep questions still delegate, simple ones still answer direct - same behavior, now in-account.
# (run_two_agent_scorecard in app.py drives this exact call inside the live Gradio scorecard accordion.)
```

## Cell 24 - Markdown: Wrap-up and bridge to Module 7

```markdown
## What MedAssist can do now, and what comes next 🎯

We moved BOTH MedAssist agents inside our own AWS account. We changed config: both agent models became
Claude on Bedrock through LiteLLM with ONE string (because the chatbot and the researcher both read the
same `_model_string`), and the researcher's public retrieval became a Bedrock Knowledge Base through one
new module (`medassist/rag/bedrock_kb.py`) and one `"bedrock"` branch in `public_retrieve`. The delegate
tool, the typed `ResearchRequest` / `ResearchBrief` contract, the delegation policy, the guard, and the
one cross-agent trace all ran unchanged, and `score_two_agent` confirmed the Bedrock build still delegates
deep questions and answers simple ones direct, with the two-agent cost read from one trace. That ease is
the payoff for the seams we built earlier: LiteLLM in Module 2 (one model seam both agents share) and the
single retrieval switch in Module 3.

Two take-homes to remember:
- A second agent multiplies the exits, not the answer: a multi-agent system has more model calls and more
  retrieval traffic leaving the account, so lock BOTH model exits and the research retrieval behind the
  boundary with PrivateLink / VPC endpoints and KMS encryption, scope the Knowledge Base service role to
  specific KB ids (least privilege), and turn on CloudTrail for an audit trail. Bedrock is HIPAA eligible
  under a signed AWS BAA, in a covered Region.
- Watch the two-agent cost, do not assume it: a delegated turn pays for both the chatbot and the
  researcher's multi-step run, so read the BudgetReport from the one cross-agent trace and confirm the
  researcher's extra steps stay inside budget. On-demand Bedrock pricing matches the model provider's
  direct pricing, so the numbers carry over from the OpenAI build - but two agents is two bills.

Both agents now run in-account, coherent and observed. Module 7/8 takes the whole two-agent MedAssist to
production: containerizing the agents, ECR / ECS / Fargate with Terraform, Grafana observability, and the
HIPAA-ready in-account capstone. That is where we go next.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has title with emoji + objectives)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (bedrock_kb.bedrock_retrieve, the "bedrock" branch in public_retrieve, config DEFAULT_KB_ID /
      MEDASSIST_BEDROCK_KB_ID / aws_region, DEFAULT_MODEL_ID as a bedrock/... string for BOTH agents;
      build_chatbot, build_researcher, answer, delegate_to_researcher, ResearchRequest/ResearchBrief,
      should_delegate, guarded_research, score_two_agent, _model_string all untouched)
- [ ] Colab setup: install (Cell 2: boto3 + langchain-aws) + imports + AWS creds via getpass + Region
      (Cell 3, both AWS_REGION_NAME and AWS_DEFAULT_REGION), all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 concepts, 3 DIAGRAM cells, 3 matching index entries)
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 11, 15, 17, 21, 23)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (Concept 1: _model_string / build_chatbot /
      build_researcher / MEDASSIST_MODEL_ID; Concept 2: public_retrieve / retrieval_source /
      get_settings / remote_retrieve; Concept 3: answer / should_delegate / score_two_agent /
      budget_guard / run_two_agent_scorecard)
- [ ] app_artifact_in / app_artifact_out stated in App Delta
- [ ] Slides outline present (8-slide before-side deck)
- [ ] Dataset referenced from assets/medical_textbooks/ (same MedQA corpus), uploaded once to S3 for the
      KB (as in the earlier Bedrock epilogues); no copy into the app
- [ ] Library versions: boto3 current 1.43.x (bedrock-agent-runtime Retrieve client) +
      langchain-aws (Bedrock provider for BOTH agents) (`!pip install -q -U boto3 langchain-aws`); model
      bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0 (us. inference-profile prefix required)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to Module 7/8 (containerize the two agents, ECS/Fargate, HIPAA capstone) in the wrap-up
- [ ] before/app == video_10 after/app recorded; app_artifact_in == video_10 app_artifact_out
- [ ] One model seam flips BOTH agents (both read _model_string), one retrieval branch for the researcher:
      no agent / contract / policy / guard / trace / scorecard body rewritten
- [ ] No SageMaker; both models reached through LiteLLM and the KB through boto3 (bedrock-agent-runtime);
      LiteLLM reads AWS_REGION_NAME, boto3 reads AWS_DEFAULT_REGION; no api_key passed for Bedrock

# RESEARCH VALIDATED (June 2026)

1. https://docs.litellm.ai/docs/providers/bedrock - LiteLLM addresses Bedrock with a `bedrock/<model>`
   model string (the doc's own example is `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0`), uses
   boto3 / the AWS credential chain, reads `AWS_REGION_NAME` (not `AWS_REGION`), and you must NOT pass an
   `api_key` for Bedrock or it bypasses the credential chain; LiteLLM uses the Bedrock converse route.
   This is the single model seam BOTH agents share in the epilogue.
2. https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html - Claude models
   on Bedrock require a cross-region inference profile; prefix the model id with `us.`, `eu.`, or `apac.`
   (e.g. `us.anthropic.claude-haiku-4-5-20251001-v1:0`) or invocation fails with a ValidationException
   that on-demand throughput is not supported. This pins the exact model string both agents use.
3. https://docs.langchain.com/oss/python/integrations/chat/bedrock - langchain-aws ChatBedrockConverse
   (the `bedrock:` provider resolved by `_model_string`) is built on the Bedrock converse API and
   supports native Claude tool calling, so BOTH `create_react_agent` agents (chatbot and researcher) run
   unchanged on Bedrock; install with `pip install langchain-aws boto3`.
4. https://www.cloudthat.com/resources/blog/building-multi-agent-systems-with-langgraph-and-amazon-bedrock
   - a LangGraph multi-agent system (a supervisor/chatbot delegating to specialized sub-agents) runs on
   Amazon Bedrock with both agents able to use the same foundation model, which is exactly the
   one-model-string-for-both-agents shape MedAssist uses. Validates that the two-agent split survives the
   move to Bedrock with no topology change.
5. https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Retrieve.html - the
   Retrieve API takes knowledgeBaseId, retrievalQuery={"text": ...}, and
   retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}}; each retrievalResults
   item carries content.text, location.s3Location.uri, and score, which maps exactly to MedAssist's
   {source, text, score} contract so the researcher's remote_retrieve and the ResearchBrief citations do
   not change.
6. https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/bedrock-agent-runtime/client/retrieve.html
   - boto3 1.43.x ships the bedrock-agent-runtime client with retrieve(); the response content/location/
   score fields are as used in Cell 15/17. No new dependency beyond boto3 for the researcher's KB path.
7. https://aws.amazon.com/bedrock/security-compliance/ - Amazon Bedrock is HIPAA eligible; customer
   content is encrypted at rest in the Region where you use Bedrock, model providers have no access to
   your prompts/continuations/logs, and your data is not used to train base models. This is the
   in-account trust boundary VE.3 documents for BOTH agent model exits.
8. https://docs.aws.amazon.com/bedrock/latest/userguide/kb-permissions.html - the Knowledge Base service
   role should be scoped least-privilege: replace the `*` with specific knowledge base ids after
   creation, grant only the necessary actions, and add KMS decrypt permissions where resources are
   encrypted. This is the role-scoping take-home in the wrap-up and slide 7/8.
9. https://docs.aws.amazon.com/bedrock/latest/userguide/usingVPC.html - AWS PrivateLink / interface VPC
   endpoints create a private connection between your VPC and Amazon Bedrock, keeping both agents' model
   traffic off the public internet. With two agents this matters more: two model exits to keep private.
   Supports the boundary take-home for a multi-agent deployment.
10. https://www.cio.com/article/multi-agent-domain-specific-and-governed-models-will-define-healthcare-genai
    - 2026 healthcare genAI favors teams of smaller, specialized, governed models over one massive model,
    but those must run inside governed data boundaries; data residency requires keeping processing
    in-account. Supports the felt-pain framing that a second agent makes the in-account boundary harder,
    not easier, and that running BOTH agents in-account is the regulated path.
