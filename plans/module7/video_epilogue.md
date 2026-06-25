# Module 7 Video epilogue: A Public Space Backed by Bedrock - Cell-by-Cell Plan

slug: `public-space-backed-by-bedrock`
sub_folders: [app, notebooks, slides]

## Context

At the end of Module 7 MedAssist is no longer trapped on a laptop. The finished two-agent, RAG-backed,
audited bot now runs as a PUBLIC Hugging Face Gradio Space: a hosted app built from a git repo,
reachable at a shareable URL anyone can open. Module 7 added only DEPLOY artifacts and DEPLOY
discipline, never touching the bot's brain. The Space entry point is `app.py` at the repo root, which
imports `medassist.app.main` and builds the served app with `medassist.deploy.space_app.build_demo`
(reusing the inherited `medassist.app.respond` by exact name). The Space configuration is the YAML
frontmatter in `README.md` (`sdk: gradio`, `sdk_version`, `app_file: app.py`, `python_version`,
`suggested_hardware: cpu-upgrade`). Secrets arrive as environment variables and are read through
`medassist.config.require_secret` and `medassist.config.get_settings` (env-only, never hardcoded;
`REQUIRED_SECRET_ENV_VARS` / `OPTIONAL_SECRET_ENV_VARS` document the set). The ephemeral filesystem is
handled by `medassist.deploy.startup.ensure_index_ready` (the FAISS index is rebuilt in memory on
start). Per-user isolation lives in `medassist.deploy.session` (`SessionUploads`, `new_session`,
`index_into_session`) wired into `build_demo` through `gr.State`. The model still flows through LiteLLM
(`medassist.llm.client.chat`, selected by `config.DEFAULT_MODEL_ID` / `MEDASSIST_MODEL_ID`) and
public-corpus retrieval still flows through one switch (`medassist.rag.retrieve.public_retrieve` on
`config.retrieval_source`, "local" FAISS or "remote" Pinecone).

The felt problem this epilogue opens with: the public Space is wonderful for REACH, but it is the wrong
place for REGULATED data. Right now the bot it serves still calls the OpenAI API and retrieves from a
laptop FAISS index or Pinecone - the model and the medical text both live OUTSIDE your AWS account, on
a box anyone on the internet can hit. For a hospital or insurer that is the dealbreaker, not the chat
quality. This epilogue keeps the convenient public front end but moves the model and retrieval INTO
your AWS account: the Space becomes a THIN CLIENT that renders the chat while Claude on Bedrock and a
Bedrock Knowledge Base do the sensitive work in-account, reached with TIGHTLY SCOPED, least-privilege
AWS keys set as Space Secrets.

The key insight the learner leaves with: because Module 2 put the model behind LiteLLM and Module 3 put
public retrieval behind one switch, pointing a DEPLOYED public Space at Bedrock is two config values
plus one new retrieval backend, not a redeploy of a new app. The same `app.py`, the same README
frontmatter, the same `require_secret` path, the same multi-user `build_demo` keep serving the chat;
only `MEDASSIST_MODEL_ID` becomes a `bedrock/...` string and `MEDASSIST_RETRIEVAL` becomes `bedrock`,
backed by a new `medassist/rag/bedrock_kb.py`. And the honest take-home: a public Space front end is
NOT a HIPAA boundary even when the model and KB are in-account. It is great for a demo or an internal
tool with non-sensitive prompts; anything truly sensitive belongs in the AWS-native, in-account
deployment of Module 8, not on a Space anyone can open.

**Coordination with Video 8**: `before/app` of this epilogue equals `after/app` of video_8
byte-for-byte (the master reconciles this). It carries IN the exact artifacts video_8 produced (the
full deployable Space repo): `app.py` (`demo`, `main`, `launch`),
`medassist.deploy.space_app.build_demo`, `medassist.deploy.session.SessionUploads` / `new_session` /
`index_into_session` / `DEFAULT_CONCURRENCY_LIMIT`, `medassist.deploy.startup.ensure_index_ready`,
`medassist.deploy.probe_runner.run_probes_against` / `scoreboard_markdown`,
`medassist.config.get_settings` / `require_secret` / `DEFAULT_MODEL_ID` / `DEFAULT_RETRIEVAL_SOURCE` /
`REQUIRED_SECRET_ENV_VARS` / `OPTIONAL_SECRET_ENV_VARS`, `medassist.llm.client.chat`,
`medassist.rag.retrieve.public_retrieve` / `retrieve` / `get_index` / `set_index`,
`medassist.app.respond`, `medassist.eval.probes.PROBES`, plus the `README.md` frontmatter,
`requirements.txt`, `.env.example`, and `Dockerfile`. Beat 4 of every concept changes config or adds
one new backend keyed by these exact names; it never reinvents them and never rebuilds the deploy
shell. `app_artifact_in` of this epilogue equals `app_artifact_out` of video_8.

**Coordination with Module 8**: this epilogue closes Module 7 and bridges straight into Module 8. It
names that the public Space, even backed by Bedrock, is a thin front end and NOT a compliance boundary;
the AWS-native, in-account, HIPAA-ready deployment (Docker + ECR + ECS/Fargate + Terraform + Grafana,
in a VPC with PrivateLink) is Module 8. This epilogue does not build any of that AWS-native stack; it
only changes config and adds the Bedrock retrieval backend on the existing Space.

**Key decisions:**
- **Environment**: local + Google Colab; this epilogue uses AWS Bedrock through LiteLLM (the model) and
  boto3 (the Knowledge Base). No SageMaker, no console clickops in the teaching cells. The Knowledge
  Base build (S3 upload, create KB, ingestion) is explained as the earlier Bedrock epilogues already
  showed it; the app-code delta the learner ships is the `bedrock_retrieve` query path, the `"bedrock"`
  config branch, the Bedrock model string, and the SCOPED AWS keys as Space Secrets, which is what the
  unit layer tests with boto3 and LiteLLM mocked.
- **LLM**: Claude on Bedrock via LiteLLM. Config model string
  `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` (a cross-region inference profile id; the `us.`
  prefix is REQUIRED or Bedrock raises a ValidationException that on-demand throughput is not supported
  for the model). LiteLLM uses the Bedrock converse route. The `respond` -> two-agent brain reaches the
  model through `llm.client.chat` by name, so nothing in the agents changes.
- **Library choices**: litellm (already pinned in `requirements.txt`) + boto3 (`!pip install -q -U
  boto3`, the `bedrock-agent-runtime` Retrieve client; ships in 1.43.x). The app's gradio / langgraph /
  faiss / sentence-transformers / haystack / mem0 are unchanged and stay for the local and remote paths
  and the non-Bedrock build. No new runtime dependency beyond boto3 (already needed for the AWS path).
- **Credentials / region**: on a public Space the AWS credentials are SCOPED, least-privilege keys set
  as Space Secrets (Settings -> Secrets, never Variables, never committed); at runtime they are plain
  env vars read by boto3 and LiteLLM. NOTE: LiteLLM reads `AWS_REGION_NAME` (not `AWS_REGION`); boto3
  reads `AWS_DEFAULT_REGION`; we set both. Do NOT pass an `api_key` for Bedrock or it breaks the AWS
  credential chain. The same `require_secret` env-only gate already in `config` is reused.
- **Dataset / source choices**: the SAME MedQA 18-textbook corpus the local FAISS index uses,
  referenced from repo-root `assets/medical_textbooks/` (never copied, never committed to the public
  Space repo). For the KB path the corpus is uploaded ONCE to S3 and the KB ingests it from there (as
  the earlier Bedrock epilogues showed). Tiny fixtures live under `tests/`.
- **App artifact**: carried IN = [app.py demo/main/launch, build_demo, SessionUploads, new_session,
  index_into_session, DEFAULT_CONCURRENCY_LIMIT, ensure_index_ready, run_probes_against,
  scoreboard_markdown, get_settings, require_secret, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE,
  REQUIRED_SECRET_ENV_VARS, OPTIONAL_SECRET_ENV_VARS, llm.client.chat, public_retrieve, retrieve,
  get_index, set_index, respond, PROBES, README frontmatter, requirements.txt, .env.example,
  Dockerfile]; produced OUT = the SAME artifacts, PLUS new `medassist/rag/bedrock_kb.py`
  `bedrock_retrieve`, a `"bedrock"` branch in `rag/retrieve.public_retrieve`, config additions
  (`DEFAULT_KB_ID` / `MEDASSIST_BEDROCK_KB_ID`, `aws_region`, AWS keys added to the documented secret
  set, `DEFAULT_MODEL_ID` settable to a `bedrock/...` string). No agent / tool / routing / memory /
  guardrail / trace / audit body, and no deploy shell (`app.py`, `build_demo`, README frontmatter), is
  rewritten.
- **Diagram index** (one entry per concept, diagrams are the primary teaching device):
  - Diagram slug: `space_thin_client_vs_in_account.mmd`
  - Diagram path: `plans/module7/video_epilogue/diagrams/space_thin_client_vs_in_account.mmd`
  - Description: two columns sharing the SAME public Space front end at the top (a visitor's browser ->
    huggingface.co/spaces/<owner>/medassist -> the Gradio app from `app.py` / `build_demo` /
    `respond`). LEFT "today" (what Module 7 deployed): from the Space, two arrows leave to the public
    internet AND outside any AWS account - the model call goes to the OpenAI API, and public-corpus
    retrieval goes to a laptop FAISS index or to Pinecone (third-party cloud). RIGHT "backed by
    Bedrock" (this epilogue): the SAME Space, but the model arrow now points to Claude on Bedrock and
    the retrieval arrow to a Bedrock Knowledge Base; a trust boundary box labeled "your AWS account"
    wraps the model, the KB, S3, and the medical data. Annotate: the public Space (front end) is OUTSIDE
    that boundary on both sides - it only renders chat; only config changed; the Space is a THIN CLIENT.
  - Diagram slug: `space_two_config_seams_to_bedrock.mmd`
  - Diagram path: `plans/module7/video_epilogue/diagrams/space_two_config_seams_to_bedrock.mmd`
  - Description: the two config seams that absorb the swap on the deployed Space. SEAM 1 (model):
    `config.DEFAULT_MODEL_ID` / the `MEDASSIST_MODEL_ID` Space Secret flows to `llm.client.chat` ->
    `litellm.completion(model="bedrock/us.anthropic...")` (the converse route), reached by `respond` ->
    the two-agent brain. SEAM 2 (retrieval): `config.retrieval_source` / the `MEDASSIST_RETRIEVAL` Space
    Secret selects `public_retrieve`'s branch - "local" FAISS, "remote" Pinecone, or the NEW "bedrock"
    branch calling `bedrock_kb.bedrock_retrieve` -> `bedrock-agent-runtime` Retrieve. Annotate the
    gotchas: the `us.` inference-profile prefix is required; LiteLLM reads AWS_REGION_NAME (not
    AWS_REGION); do not pass api_key for Bedrock. Both seams feed the SAME served `respond` with no
    change to `app.py`, `build_demo`, or the README frontmatter; the Space build is identical.
  - Diagram slug: `space_data_boundary_and_scoped_keys.mmd`
  - Diagram path: `plans/module7/video_epilogue/diagrams/space_data_boundary_and_scoped_keys.mmd`
  - Description: SCOPED KEYS (top): the Space holds only a least-privilege IAM credential set as Space
    Secrets (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / region), whose IAM policy allows ONLY
    `bedrock:InvokeModel` on the one Claude inference-profile ARN and `bedrock:Retrieve` on the one KB
    ARN - nothing else in the account. BOUNDARY (bottom): a trust boundary around Bedrock (the model),
    the Knowledge Base, S3, and the vector index labeled "your AWS account, HIPAA-eligible under a BAA,
    encrypted at rest in-Region"; the public Space sits OUTSIDE that boundary, drawn as a thin client
    that can ONLY invoke the model and retrieve from the KB. A bold caveat label: a public Space is NOT
    a HIPAA boundary - eligible is not compliant - truly sensitive PHI belongs in the AWS-native VPC
    deployment (Module 8), not on a Space anyone can open. This is what VE.4 documents.

## App Delta

What `before/app/` already contains (== video_8 `after/app/`, byte-for-byte):
- `app.py` (repo root) - the Space entry point: `demo = build_demo()` (side-effect-free import, no
  launch / no network), `main()` (the inherited UI launch), `launch()` (rebuilds the index via
  `ensure_index_ready` then serves on 0.0.0.0:7860), the `__main__` local run check.
- `medassist/deploy/space_app.py` - `build_demo()` (the multi-user-safe Blocks: per-session `gr.State`
  uploads + `demo.queue(default_concurrency_limit=...)`, reusing the inherited `respond`).
- `medassist/deploy/session.py` - `SessionUploads`, `new_session`, `index_into_session`,
  `DEFAULT_CONCURRENCY_LIMIT` (per-session private index; the shared index is never touched).
- `medassist/deploy/startup.py` - `ensure_index_ready()` (rebuild the FAISS index in memory on a wiped
  filesystem; delegates to `retrieve.get_index`).
- `medassist/deploy/probe_runner.py` - `run_probes_against(base_url, ...)`, `scoreboard_markdown(...)`
  (target a configurable base URL, network injected/mocked in tests).
- `medassist/config.py` - `get_settings()` returns `Settings(model_id, ..., retrieval_source,
  pinecone_*)`; `DEFAULT_MODEL_ID = "openai/gpt-4o-mini"` (overridable via `MEDASSIST_MODEL_ID`);
  `DEFAULT_RETRIEVAL_SOURCE = "local"` (overridable via `MEDASSIST_RETRIEVAL`); `require_secret(name)`
  (env-only gate, clear error on missing); `REQUIRED_SECRET_ENV_VARS`, `OPTIONAL_SECRET_ENV_VARS`.
- `medassist/llm/client.py` - `chat(messages)` -> `litellm.completion(model=settings.model_id, ...)`
  (the model seam; a `bedrock/...` string works as-is).
- `medassist/rag/retrieve.py` - `retrieve(query, k)` (local FAISS, cached via `get_index`/`set_index`)
  and `public_retrieve(query, k)` routing on `get_settings().retrieval_source` ("remote" ->
  `remote.remote_retrieve`, else local `retrieve`).
- `medassist/app.py` - `respond(message, history)` drives the two-agent chatbot with guardrails; the
  Gradio UI; no auto-launch on import.
- `medassist/eval/probes.py` - `PROBES`.
- Space config files: `README.md` (YAML frontmatter `sdk: gradio` / `app_file: app.py` /
  `suggested_hardware: cpu-upgrade`), `requirements.txt` (exact pins), `.env.example` (secret names),
  `Dockerfile` + `README-docker.md` (the Docker Space variant).

What `after/app/` must add this video (point the deployed Space at Bedrock; no deploy-shell rewrite):
- New `medassist/rag/bedrock_kb.py`:
  - `bedrock_retrieve(query, k=5) -> list[dict]` builds a `bedrock-agent-runtime` client and calls
    `retrieve(knowledgeBaseId=<kb id from config>, retrievalQuery={"text": query},
    retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}})`, then maps each
    `retrievalResults` item to `{"source": basename(item["location"]["s3Location"]["uri"]),
    "text": item["content"]["text"], "score": float(item.get("score", 0.0))}`. Same shape as
    `faiss_store.search` and `remote.remote_retrieve`, so `public_retrieve` and the served `respond` do
    not change.
- Edit `medassist/rag/retrieve.py` `public_retrieve` to add a `"bedrock"` branch BY EXACT NAME: if
  `get_settings().retrieval_source == "bedrock"`, lazily import `medassist.rag.bedrock_kb` and return
  `bedrock_kb.bedrock_retrieve(query, k=k)`; the existing "remote" and local branches are unchanged.
- Edit `medassist/config.py`: add `DEFAULT_KB_ID` (None by default), read `MEDASSIST_BEDROCK_KB_ID` and
  the AWS Region from the environment, add `bedrock_kb_id` / `aws_region` to `Settings`;
  `retrieval_source` may now be "local", "remote", or "bedrock"; `DEFAULT_MODEL_ID` may be set to a
  `bedrock/...` string (the existing `MEDASSIST_MODEL_ID` override already supports it); add the AWS
  secret names (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `MEDASSIST_BEDROCK_KB_ID`) to the
  documented optional secret set so the Space-Secrets checklist stays in sync.
- `app.py` (`demo` / `build_demo`), `medassist/deploy/space_app.py`, `medassist/deploy/session.py`,
  `medassist/deploy/startup.py`, `medassist/app.py` (`respond`), the agents, routing, memory,
  guardrails, trace, audit, the `README.md` frontmatter, `requirements.txt` (beyond pinning boto3), and
  the `Dockerfile` are all UNCHANGED. They reach the model through `llm.client.chat` and retrieval
  through `public_retrieve` by name; flipping config to Bedrock (set on the Space as Secrets) is what
  re-points them. The public Space builds and serves exactly as before.
- `app_artifact_in` = [app.py demo/main/launch, build_demo, SessionUploads, new_session,
  index_into_session, DEFAULT_CONCURRENCY_LIMIT, ensure_index_ready, run_probes_against,
  scoreboard_markdown, get_settings, require_secret, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE,
  REQUIRED_SECRET_ENV_VARS, OPTIONAL_SECRET_ENV_VARS, llm.client.chat, public_retrieve, retrieve,
  get_index, set_index, respond, PROBES]
- `app_artifact_out` = the SAME artifacts PLUS `bedrock_kb.bedrock_retrieve`, the `"bedrock"` branch in
  `public_retrieve`, and config `DEFAULT_KB_ID` / `MEDASSIST_BEDROCK_KB_ID` / `aws_region` (plus
  `DEFAULT_MODEL_ID` settable to a `bedrock/...` string and the AWS secret names documented). No deploy
  shell and no agent/policy/memory/audit body rewritten.

This mirrors the DoD epilogue rows VE.1 (the concept: a public Space is great for reach but is not where
regulated data should live; the pattern is a public front end calling Claude on Bedrock and a Knowledge
Base in your account), VE.2 (`config` routes the model through LiteLLM to `bedrock/...` and points
retrieval at the Bedrock KB; scoped AWS credentials are added as Space Secrets; the Space renders the
chat while the model and data work run inside AWS - the public app becomes a thin client), VE.3 (test
with boto3 + Bedrock mocked: the app runs end to end on the Bedrock config; no live AWS call in the unit
layer), and VE.4 (the Space uses tightly scoped, least-privilege AWS keys; a checklist documents what
the Space may and may not reach, and is honest that anything truly sensitive belongs in the AWS-native
deployment of Module 8, not a public Space).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Problem-first sequence (the pain
of a public Space holding regulated data, the thin-client picture, the two config seams, the gotchas,
the scoped keys and the honest boundary, the bridge to Module 8):

- Slide 1: Title - "MedAssist Module 7 Epilogue: A Public Space Backed by Bedrock". One line: keep the
  convenient public front end, but move the model and the medical data into your own AWS account, so the
  Space is just a thin client.
- Slide 2 (the pain): "Our public Space is the wrong place for regulated data". Module 7 put MedAssist
  on a URL anyone can open - great for reach - but the bot it serves still calls the OpenAI API and
  retrieves from a laptop index or Pinecone. The model and the medical text live OUTSIDE your AWS
  account, reachable from a public box. For a hospital or insurer that is the dealbreaker, not the chat
  quality. Felt problem, no code.
- Slide 3 (the thin-client picture): "Keep the front end, move the brain in-account". Carries the
  `space_thin_client_vs_in_account` diagram: the SAME public Space on both sides, but the model arrow
  points to Claude on Bedrock and the retrieval arrow to a Bedrock Knowledge Base; a trust boundary
  wraps the model, the KB, S3, and the data, and the Space sits OUTSIDE it as a thin client. Only config
  changed.
- Slide 4 (two config seams): "Two seams we already built absorb the swap". Carries the
  `space_two_config_seams_to_bedrock` diagram: Module 2 put the model behind LiteLLM
  (`DEFAULT_MODEL_ID`); Module 3 put public retrieval behind one switch (`public_retrieve` on
  `retrieval_source`). On the Space we set the `MEDASSIST_MODEL_ID` Secret to `bedrock/us.anthropic...`
  and the `MEDASSIST_RETRIEVAL` Secret to `bedrock`, backed by a new `bedrock_kb.bedrock_retrieve`.
  `app.py`, `build_demo`, and the README frontmatter do not change; the Space build is identical.
- Slide 5 (the gotchas): "Three Bedrock details that bite on a Space". The `us.` inference-profile
  prefix is required (or a ValidationException that on-demand throughput is not supported); LiteLLM
  reads `AWS_REGION_NAME` (not `AWS_REGION`), boto3 reads `AWS_DEFAULT_REGION` - set both as Space
  Secrets; do NOT add an `api_key` Secret for Bedrock or it breaks the AWS credential chain.
- Slide 6 (scoped keys): "Give the Space the smallest possible key". Carries the top half of the
  `space_data_boundary_and_scoped_keys` diagram: the Space holds only a least-privilege IAM credential
  set as Space Secrets, allowed ONLY `bedrock:InvokeModel` on the one Claude inference-profile ARN and
  `bedrock:Retrieve` on the one KB ARN - nothing else in the account. A leaked Space key can do only
  those two things, not roam your account.
- Slide 7 (the honest boundary): "A public Space is NOT a HIPAA boundary". Carries the bottom half of
  the `space_data_boundary_and_scoped_keys` diagram: the model, KB, S3, and index sit inside your AWS
  account (Bedrock is HIPAA eligible under a signed BAA, encrypted at rest in-Region, providers cannot
  see your prompts); but the public Space front end sits OUTSIDE that boundary. Eligible is not
  compliant. This is great for a demo or an internal non-sensitive tool; truly sensitive PHI does not
  belong on a Space anyone can open. This is VE.4.
- Slide 8 (production note + bridge): "Scope the key, then graduate to the VPC". Keep PHI off the public
  network with VPC endpoints / PrivateLink for `bedrock-runtime`, KMS encryption, and CloudTrail; scope
  the IAM policy to the specific model and KB ARNs (least privilege). The public Space backed by Bedrock
  is the convenient demo boundary; Module 8 is the real one: the AWS-native, in-account, HIPAA-ready
  deployment (Docker + ECR + ECS/Fargate + Terraform + Grafana, inside a VPC). That is where we go next.

## Deliverables

- **Before notebook (unsolved)**: `module_7/epilogue/before/notebooks/public_space_backed_by_bedrock.ipynb`
- **After notebook (solved)**:    `module_7/epilogue/after/notebooks/public_space_backed_by_bedrock.ipynb`
- **Before app (full copy)**:     `module_7/epilogue/before/app/`  (== video_8 after/app)
- **After app (full copy)**:      `module_7/epilogue/after/app/`
- **Before slides (HTML deck)**:  `module_7/epilogue/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab setup (install boto3, AWS creds + Region via getpass, KB id + Bedrock model string) | 4 min | Code (runnable) |
| Section 1: Concept 1 - the public Space still sends the model and data out of the account | 10 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept 2 - point the deployed Space at Bedrock with config | 13 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept 3 - scope the key, draw the boundary, be honest about HIPAA | 9 min | Problem + Diagram + 2 live-fill cells |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook file: `public_space_backed_by_bedrock.ipynb`. The before notebook ships every teaching code
cell as a bare `# None`; the after notebook fills each one with the runnable reference shown under
"AFTER fill". Setup cells (installs, imports, credentials) are fully runnable in BOTH notebooks. This is
the Module 7 Bedrock epilogue: MedAssist already runs as a PUBLIC Hugging Face Space, the model is
already behind LiteLLM, and public-corpus retrieval is already behind `public_retrieve`. The teaching
cells are about pointing the DEPLOYED Space at Bedrock with config and scoped keys, and being honest
about the data boundary - not about rewriting the bot or the deploy shell.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Module 7 Epilogue: A Public Space Backed by Bedrock 🩺☁️

## What we build in this video

MedAssist already runs as a PUBLIC Hugging Face Space (the entry point `app.py`, the README
frontmatter, env-based secrets, the multi-user `build_demo`, the ephemeral-fs rebuild). In this video we
keep that convenient public front end but move the brain into our own AWS account: the model becomes
Claude on Bedrock (through LiteLLM) and public-corpus retrieval becomes a Bedrock Knowledge Base. We
change TWO config values (set as Space Secrets) and add ONE module, `medassist/rag/bedrock_kb.py`, plus
ONE `"bedrock"` branch in `public_retrieve`. The Space build, `app.py`, `build_demo`, `respond`, and the
two-agent brain do not change - the Space becomes a THIN CLIENT. We give it a tightly scoped,
least-privilege AWS key and we are honest about the limit: a public Space is NOT a HIPAA boundary.

## Learning objectives

By the end of this video you will be able to:
- Explain why a public Space is great for reach but the wrong place for regulated data, and what a
  thin-client-plus-in-account-backend pattern fixes.
- Point a deployed Space's model at Claude on Bedrock by setting one LiteLLM config Secret, including
  the `us.` inference-profile prefix and the AWS_REGION_NAME gotcha.
- Point the Space's public-corpus retrieval at a Bedrock Knowledge Base by adding one config branch that
  returns the same passage contract, with no change to `app.py`, `build_demo`, or the README.
- Scope the Space's AWS key to least privilege (only InvokeModel on the model and Retrieve on the KB),
  draw the in-account trust boundary, and say honestly that anything truly sensitive belongs in the
  AWS-native deployment of Module 8.

MedAssist is informational, not diagnostic. It answers from the medical corpus and never gives
personalized diagnosis or dosing. The corpus is OCR-derived textbook text, so minor scanning artifacts
are expected.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab) ⚙️

We install boto3 (the `bedrock-agent-runtime` Retrieve client for the Knowledge Base), then set our AWS
credentials and Region with getpass, the same habit we used for the OpenAI key, plus the Knowledge Base
id and the Bedrock Claude model string. LiteLLM is already in the app and reaches Bedrock through boto3.
These setup cells are fully written and runnable. Only the teaching cells later are left blank for me to
fill on camera.
```

## Cell 2 - Code: Installs (fully runnable, both notebooks)

```python
# The deployed Space already depends on gradio, litellm, langgraph, faiss, sentence-transformers,
# haystack, mem0. For the in-account Bedrock path we add:
#   boto3 - the bedrock-agent-runtime Retrieve client (query the Knowledge Base)
# LiteLLM (already installed) uses boto3 to reach Bedrock for the direct model calls (the converse route).
!pip install -q -U boto3
```

## Cell 3 - Code: Imports, AWS credentials via getpass, Region, KB id, model string (fully runnable, both notebooks)

```python
import os
import getpass
import boto3

# Keep the same getpass habit we used for the OpenAI key, now applied to AWS credentials. On the real
# Space these are SCOPED, least-privilege keys set as Space Secrets, never hardcoded. boto3 and LiteLLM
# both read them from the environment.
os.environ["AWS_ACCESS_KEY_ID"] = getpass.getpass("AWS Access Key ID (scoped, least-privilege): ")
os.environ["AWS_SECRET_ACCESS_KEY"] = getpass.getpass("AWS Secret Access Key: ")

# Gotcha: LiteLLM reads AWS_REGION_NAME; boto3 reads AWS_DEFAULT_REGION. We set BOTH to the same
# covered Region. Do NOT set an api_key for Bedrock - it breaks the AWS credential chain.
REGION = "us-east-1"
os.environ["AWS_REGION_NAME"] = REGION       # LiteLLM (the model call)
os.environ["AWS_DEFAULT_REGION"] = REGION    # boto3 (the Knowledge Base call)

# A Knowledge Base id you created in this account (an earlier Bedrock epilogue showed the build).
KB_ID = "REPLACE_WITH_YOUR_KNOWLEDGE_BASE_ID"
# The Bedrock Claude model string. The us. prefix is a cross-region inference profile and is REQUIRED,
# or Bedrock raises a ValidationException that on-demand throughput is not supported for the model.
BEDROCK_MODEL = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
print("Region:", REGION)
print("boto3 version:", boto3.__version__)
```

## Cell 4 - Markdown: What are we building today?

```markdown
## What are we building today? 🔁

MedAssist is already live as a public Space anyone can open - that is the win from Module 7. But the bot
it serves still reaches OUTSIDE our AWS account twice: the model call goes to the OpenAI API, and
public-corpus retrieval hits a laptop index or Pinecone. We are going to keep the public front end and
move both of those into AWS so the Space becomes a thin client over an in-account brain. We will:

1. See exactly which two arrows leave the account from the deployed Space, and why that is the hard part
   for regulated medical data on a public URL.
2. Point the model at Claude on Bedrock (one LiteLLM config Secret) and public-corpus retrieval at a
   Bedrock Knowledge Base (one new module plus one config branch), with `app.py` and `build_demo`
   untouched.
3. Scope the Space's AWS key to least privilege, draw the in-account trust boundary, and be honest that
   a public Space is NOT a HIPAA boundary - that is Module 8.

Because the model is already behind LiteLLM and retrieval is already behind `public_retrieve`, this is
two config values plus one retrieval backend, not a redeploy.
```

## Cell 5 - Markdown: Concept 1, Beat 1 (Problem) - the public Space still sends the model and data out of the account

```markdown
## Concept 1: The public Space still sends the model and data out of the account 🚪

### The problem

Module 7 deployed MedAssist to a URL anyone can open - great for reach. But two calls still leave our
AWS account from that public box: every model call goes to the OpenAI API through LiteLLM, and
public-corpus retrieval goes to a local FAISS index or to Pinecone in a third-party cloud. For a
hospital or insurer the question is not "is the bot good" but "from a public app, where does the model
run and where does the medical text live". Let's look at exactly which two config values control those
two arrows on the deployed app, so we can feel what moving them in-account takes.

<!-- on camera: open config.py; point at DEFAULT_MODEL_ID (the model arrow) and retrieval_source (the
retrieval arrow); say "the Space serves respond(), but these two strings are what leave the account" -->
```

## Cell 6 - Code: Concept 1, Beat 1 (optional naive code, fully runnable) - show the two arrows that leave

```python
# Show the two config values that send work OUTSIDE the AWS account from the deployed Space today.
from medassist.config import get_settings

s = get_settings()
print("model goes to     :", s.model_id)          # openai/gpt-4o-mini -> the OpenAI API (out of account)
print("public retrieval  :", s.retrieval_source)  # 'local' (a laptop) or 'remote' (Pinecone, out of account)
# The Space serves the inherited respond() (build_demo reuses it by name). respond() reaches the model
# through llm.client.chat and retrieval through public_retrieve, both reading config by name - so moving
# them in-account is a config change on the Space, not a new app or a new deploy.
```

## Cell 7 - Markdown: Concept 1, Beat 2 (Diagram) - thin client today vs in-account backend

```markdown
### How the in-account picture differs

<!-- DIAGRAM: two columns sharing the SAME public Space front end at the top (a visitor's browser ->
huggingface.co/spaces/<owner>/medassist -> the Gradio app from app.py / build_demo / respond). LEFT
"today" (what Module 7 deployed): from the Space, two arrows leave to the public internet AND outside
any AWS account - the model call goes to the OpenAI API, and public-corpus retrieval goes to a laptop
FAISS index or to Pinecone (third-party cloud). RIGHT "backed by Bedrock" (this epilogue): the SAME
Space, but the model arrow now points to Claude on Bedrock and the retrieval arrow to a Bedrock
Knowledge Base; a trust boundary box labeled "your AWS account" wraps the model, the KB, S3, and the
medical data. Annotate: the public Space (front end) is OUTSIDE that boundary on both sides - it only
renders chat; only config changed; the Space is a THIN CLIENT -->

[View diagram: thin client today vs in-account backend](../../../../plans/module7/video_epilogue/diagrams/space_thin_client_vs_in_account.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the same public Space on both sides. Only the two outbound arrows move: the model to
Bedrock, the retrieval to a Knowledge Base, both inside the account. The Space stays a thin client.
```

## Cell 8 - Markdown: Concept 1, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: confirm the Space's scoped key can reach Claude on Bedrock

Before we touch MedAssist, let's just call Claude on Bedrock directly through LiteLLM, with the model
string and the scoped credentials we set up. We send one tiny message and read the reply. This proves
the Space's key can reach the model in-account, no app code involved.

<!-- on camera: call litellm.completion(model=BEDROCK_MODEL, messages=[...]); read the reply; stress the
us. prefix and AWS_REGION_NAME; say "this is the model, in our account, reached with the scoped key" -->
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
# This reached Bedrock in our account using the AWS credential chain (no api_key passed). The same key
# the Space will hold as a Secret.
```

## Cell 10 - Markdown: Concept 1, Beat 4 (app-build lead-in) - point the Space's model config at Bedrock

```markdown
### Now we add this to MedAssist: point the Space's model config at Bedrock

Now we make the deployed app use that model. We set `MEDASSIST_MODEL_ID` to our Bedrock string (on the
real Space this is a Space Secret) and confirm the served `respond` picks it up: `respond` ->
`medassist.app` -> the two-agent brain -> `llm.client.chat`, which reads `get_settings().model_id` and
passes it straight to `litellm.completion`. We do NOT touch `app.py`, `build_demo`, `respond`, or any
agent. Setting the config value is the whole change for the model seam on the Space.

<!-- on camera: set MEDASSIST_MODEL_ID=BEDROCK_MODEL; call get_settings().model_id; run respond(...) and
show it answered through Bedrock; say "the Space and the brain never changed; config re-pointed the model" -->
```

## Cell 11 - Code: Concept 1, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Point the deployed Space's model at Bedrock via config; the served respond() reads it by name.
import os
from medassist.config import get_settings
from medassist.app import respond

os.environ["MEDASSIST_MODEL_ID"] = BEDROCK_MODEL  # the one switch for the model seam (a Space Secret)

print("config model_id :", get_settings().model_id)   # bedrock/us.anthropic.claude-haiku-4-5-...
answer = respond("What is a normal resting heart rate for adults?", history=[])
print("Space answer    :", answer[:160])
# app.py, build_demo, respond, and the two-agent brain are untouched: respond reaches the model through
# llm.client.chat, which reads model_id from config by name. The Space build is identical.
```

## Cell 12 - Markdown: Concept 2, Beat 1 (Problem) - retrieval still does not use the Knowledge Base

```markdown
## Concept 2: Point the Space's retrieval at a Bedrock Knowledge Base too 🗂️

### The problem

The model the Space serves is on Bedrock now, but `public_retrieve` still answers public-corpus
questions from the local FAISS index or Pinecone - still outside the account. To run the whole brain
in-account behind the thin-client Space we need public retrieval to come from a Bedrock Knowledge Base
over our corpus in S3. We already have the KB from an earlier epilogue; what is missing in this deployed
app is the query path and the config branch that route `public_retrieve` there. Crucially, the new path
must return the SAME `{source, text, score}` passages every other retriever returns, so the served
`respond`, the routing, and the grounding policy do not change.

<!-- on camera: open retrieve.py public_retrieve; show it already branches on retrieval_source for
remote; say "we add a 'bedrock' branch the same way; respond() and build_demo do not change" -->
```

## Cell 13 - Markdown: Concept 2, Beat 2 (Diagram) - the two config seams to Bedrock

```markdown
### The two config seams that absorb the swap on the Space

<!-- DIAGRAM: the two config seams that absorb the swap on the deployed Space. SEAM 1 (model):
config.DEFAULT_MODEL_ID / the MEDASSIST_MODEL_ID Space Secret flows to llm.client.chat ->
litellm.completion(model="bedrock/us.anthropic...") (the converse route), reached by respond() -> the
two-agent brain. SEAM 2 (retrieval): config.retrieval_source / the MEDASSIST_RETRIEVAL Space Secret
selects public_retrieve's branch - "local" FAISS, "remote" Pinecone, or the NEW "bedrock" branch calling
bedrock_kb.bedrock_retrieve -> bedrock-agent-runtime Retrieve. Annotate the gotchas: the us.
inference-profile prefix is required; LiteLLM reads AWS_REGION_NAME (not AWS_REGION); do not pass api_key
for Bedrock. Both seams feed the SAME served respond() with no change to app.py, build_demo, or the
README frontmatter; the Space build is identical -->

[View diagram: the two config seams to Bedrock](../../../../plans/module7/video_epilogue/diagrams/space_two_config_seams_to_bedrock.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows both seams were built earlier (LiteLLM in Module 2, public_retrieve in Module 3). The
epilogue just sets two config values as Space Secrets; everything downstream reads them by name.
```

## Cell 14 - Markdown: Concept 2, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: query the Knowledge Base and shape the passages

Let's query the Bedrock Knowledge Base directly and shape its results into our passage contract,
standalone. We open the `bedrock-agent-runtime` client, call `retrieve` with our KB id and a query, and
map each result to `{source, text, score}`. This is the exact mapping `bedrock_retrieve` will do, proven
in isolation before we wire it into the deployed app.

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
# Same {source, text, score} shape as faiss_store.search and remote.remote_retrieve, so nothing
# downstream of public_retrieve has to change.
```

## Cell 16 - Markdown: Concept 2, Beat 4 (app-build lead-in) - add bedrock_kb and the config branch

```markdown
### Now we add this to MedAssist: bedrock_retrieve plus a "bedrock" branch in public_retrieve

Now the real change. We add `medassist/rag/bedrock_kb.py` with `bedrock_retrieve(query, k)` doing the
mapping we just proved, reading the KB id from `config` (`get_settings().bedrock_kb_id`). Then we add a
`"bedrock"` branch to `rag/retrieve.public_retrieve`: when `retrieval_source == "bedrock"`, it lazily
imports `bedrock_kb` and returns `bedrock_retrieve(query, k=k)`. The "remote" and local branches are
unchanged. Because the shape matches, the served `respond`, the routing, and the grounding policy do not
change, and `app.py` / `build_demo` / the README frontmatter are untouched.

<!-- on camera: write bedrock_kb.bedrock_retrieve reading get_settings().bedrock_kb_id; add the
'bedrock' branch to public_retrieve next to the 'remote' branch; set MEDASSIST_RETRIEVAL=bedrock; call
respond() and show it answered grounded in the KB; stress the Space build is identical -->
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
# The served respond(), routing, and grounding_policy call public_retrieve by name, so they do not
# change. app.py, build_demo, and the README frontmatter are untouched - the Space build is identical.
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"
os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID
print("retrieval source now:", get_settings().retrieval_source if False else os.environ["MEDASSIST_RETRIEVAL"])
```

## Cell 18 - Markdown: Concept 3, Beat 1 (Problem) - the Space key is too powerful and the boundary is unstated

```markdown
## Concept 3: Scope the key, draw the boundary, be honest about HIPAA 🔐

### The problem

Both seams point at Bedrock now and the Space is a thin client over an in-account brain. But two things
are still wrong for a public app. First, the AWS key we handed the Space probably lets it do far more
than call one model and one KB - a leaked Space Secret could roam the whole account. Second, it is
tempting to call this "HIPAA-ready" because Bedrock is HIPAA-eligible, which is dangerously wrong: the
front end is a public Space anyone can open. We fix the first with a least-privilege IAM policy scoped
to exactly two actions, and we are honest about the second: a public Space is not a compliance boundary.

<!-- on camera: say "two things left: the key is too powerful, and the boundary is unstated"; we scope
the key to InvokeModel + Retrieve only, then draw the boundary that VE.4 documents -->
```

## Cell 19 - Markdown: Concept 3, Beat 2 (Diagram) - scoped keys and the honest boundary

```markdown
### Why this matters: scoped key, in-account data, public front end outside the boundary

<!-- DIAGRAM: SCOPED KEYS (top): the Space holds only a least-privilege IAM credential set as Space
Secrets (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / region), whose IAM policy allows ONLY
bedrock:InvokeModel on the one Claude inference-profile ARN and bedrock:Retrieve on the one KB ARN -
nothing else in the account. BOUNDARY (bottom): a trust boundary around Bedrock (the model), the
Knowledge Base, S3, and the vector index labeled "your AWS account, HIPAA-eligible under a BAA,
encrypted at rest in-Region"; the public Space sits OUTSIDE that boundary, drawn as a thin client that
can ONLY invoke the model and retrieve from the KB. A bold caveat label: a public Space is NOT a HIPAA
boundary - eligible is not compliant - truly sensitive PHI belongs in the AWS-native VPC deployment
(Module 8), not on a Space anyone can open -->

[View diagram: scoped keys and the honest boundary](../../../../plans/module7/video_epilogue/diagrams/space_data_boundary_and_scoped_keys.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

This is the payoff and the honesty for a medical team: the model and data are in-account behind a tiny
key, and the public Space is clearly labeled as a convenient front end, not a compliance boundary. That
is what VE.4 documents and what Module 8 then does properly.
```

## Cell 20 - Markdown: Concept 3, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: write the least-privilege IAM policy for the Space key

Let's write the exact IAM policy the Space's key should carry, standalone. It allows only two actions -
`bedrock:InvokeModel` on the one Claude inference-profile ARN, and `bedrock:Retrieve` on the one KB ARN
- and nothing else. We print it so we can paste it into the IAM policy for the access key we set as a
Space Secret. A leaked key with this policy can do only those two things.

<!-- on camera: build the policy dict with two statements; fill the model and KB ARNs; print json; say
"this is the whole blast radius of a leaked Space key" -->
```

## Cell 21 - Code: Concept 3, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# The least-privilege IAM policy the Space's AWS key should carry (standalone, no app here).
import json

REGION = os.environ["AWS_REGION_NAME"]
ACCOUNT_ID = "REPLACE_WITH_YOUR_AWS_ACCOUNT_ID"
MODEL_ARN = f"arn:aws:bedrock:{REGION}::inference-profile/us.anthropic.claude-haiku-4-5-20251001-v1:0"
KB_ARN = f"arn:aws:bedrock:{REGION}:{ACCOUNT_ID}:knowledge-base/{KB_ID}"

policy = {
    "Version": "2012-10-17",
    "Statement": [
        {"Sid": "InvokeOneModel", "Effect": "Allow", "Action": ["bedrock:InvokeModel"], "Resource": [MODEL_ARN]},
        {"Sid": "RetrieveOneKB", "Effect": "Allow", "Action": ["bedrock:Retrieve"], "Resource": [KB_ARN]},
    ],
}
print(json.dumps(policy, indent=2))
# Two actions, two ARNs, nothing else. This is the entire blast radius of the key the Space holds as a Secret.
```

## Cell 22 - Markdown: Concept 3, Beat 4 (app-build lead-in) - document the boundary and run end to end on Bedrock

```markdown
### Now we add this to MedAssist: run the Space end to end on Bedrock and document the boundary

Finally we prove the thin-client Space works end to end on the Bedrock config and we write the boundary
checklist into the app. We set the three Space Secrets in the environment (`MEDASSIST_MODEL_ID` ->
Bedrock, `MEDASSIST_BEDROCK_KB_ID`, `MEDASSIST_RETRIEVAL=bedrock`), build the SAME served app with
`build_demo`, and answer one question through the inherited `respond` to confirm it routes to Bedrock and
the KB. Then we print the boundary checklist (what the Space may and may not reach, and the honest "not a
HIPAA boundary" line) that VE.4 requires. We do NOT touch `app.py`, `build_demo`, or `respond`.

<!-- on camera: set the three Bedrock secrets; build_demo() (same Space app); call respond(q) and show
the Bedrock-grounded answer; print the may/may-not checklist; say "thin client on Bedrock; Module 8 is
the real boundary" -->
```

## Cell 23 - Code: Concept 3, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Run the SAME deployed Space app end to end on the Bedrock config, then document the boundary.
import os
from medassist.deploy.space_app import build_demo
from medassist.app import respond

# The three Space Secrets that put the brain in-account (set in Settings -> Secrets on the real Space):
os.environ["MEDASSIST_MODEL_ID"] = BEDROCK_MODEL          # Claude on Bedrock via LiteLLM
os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID             # the Bedrock Knowledge Base id
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"             # route public_retrieve to the KB

demo = build_demo()  # the SAME multi-user Space app; build is identical, no launch, no network on import
print("served app built:", type(demo).__name__)

answer = respond("According to standard medical textbooks, what does insulin do?", history=[])
print("Bedrock-backed Space answer:", answer[:160])

# VE.4: the boundary checklist - what the public Space may and may not reach, stated honestly.
print("\nSpace boundary checklist:")
print(" MAY     : InvokeModel on the one Claude inference profile; Retrieve on the one KB (scoped key)")
print(" MAY NOT : anything else in the AWS account (no broad Bedrock, no S3, no IAM, no other services)")
print(" HONEST  : a public Space is NOT a HIPAA boundary - eligible is not compliant. Great for a demo")
print("           or an internal non-sensitive tool; truly sensitive PHI belongs in the AWS-native VPC")
print("           deployment (Module 8), not on a Space anyone can open.")
```

## Cell 24 - Markdown: Wrap-up and bridge to Module 8

```markdown
## What MedAssist can do now, and what comes next 🎯

We kept the convenient PUBLIC Space and moved the brain into our own AWS account. We changed two config
values (set as Space Secrets): the model became Claude on Bedrock through LiteLLM, and public-corpus
retrieval became a Bedrock Knowledge Base through one new module (`medassist/rag/bedrock_kb.py`) and one
`"bedrock"` branch in `public_retrieve`. `app.py`, `build_demo`, the served `respond`, the two-agent
brain, the README frontmatter, and the whole Space build did not change - the Space is now a THIN CLIENT.
We gave it a tightly scoped, least-privilege AWS key (InvokeModel on one model, Retrieve on one KB) and
we documented the boundary honestly. That ease is the payoff for the two seams we built earlier: LiteLLM
in Module 2 and the single retrieval switch in Module 3.

Two take-homes to remember:
- Scope the key and watch the boundary: a public Space's AWS key should allow ONLY InvokeModel on the
  model ARN and Retrieve on the KB ARN, nothing else. Keep PHI off the public network with VPC endpoints
  / PrivateLink for bedrock-runtime, KMS encryption, and CloudTrail. Bedrock is HIPAA eligible under a
  signed BAA in a covered Region, and on-demand Bedrock pricing matches the model provider's direct
  pricing, so cost carries over from the OpenAI build.
- Eligible is not compliant: a public Space is NOT a HIPAA boundary even when the model and KB are
  in-account. It is great for a demo or an internal non-sensitive tool; truly sensitive PHI does not
  belong on a Space anyone can open. Do not let "Bedrock is HIPAA eligible" become "our public Space is
  HIPAA compliant".

The public Space backed by Bedrock is the convenient demo boundary. Module 8 builds the real one: the
AWS-native, in-account, HIPAA-ready deployment - Docker + ECR + ECS/Fargate + Terraform + Grafana,
inside a VPC with PrivateLink - so MedAssist runs entirely on infrastructure you control. That is where
we go next.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has title with emoji + objectives)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (bedrock_kb.bedrock_retrieve, the "bedrock" branch in public_retrieve, config DEFAULT_KB_ID /
      MEDASSIST_BEDROCK_KB_ID / aws_region, DEFAULT_MODEL_ID as a bedrock/... string; app.py / demo /
      build_demo / respond / the README frontmatter untouched)
- [ ] Colab setup: install (Cell 2: boto3) + imports + AWS creds via getpass + Region (Cell 3, both
      AWS_REGION_NAME and AWS_DEFAULT_REGION) + KB id + Bedrock model string, all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 concepts, 3 DIAGRAM cells, 3 matching index entries)
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 11, 15, 17, 21, 23)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist (the deployed Space)
- [ ] Beat 4 references the prior app artifact by exact name (config.model_id / llm.client.chat /
      respond; public_retrieve / retrieval_source / get_settings; build_demo / bedrock_kb.bedrock_retrieve)
- [ ] app_artifact_in / app_artifact_out stated in App Delta
- [ ] Slides outline present (8-slide before-side deck)
- [ ] Dataset referenced from assets/medical_textbooks/ (same MedQA corpus), uploaded once to S3 for the
      KB (as in the earlier Bedrock epilogues); no copy into the app or the public Space repo
- [ ] Library versions: boto3 current 1.43.x (bedrock-agent-runtime Retrieve client)
      (`!pip install -q -U boto3`); litellm already pinned; model
      bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0 (us. inference-profile prefix required)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to Module 8 (the AWS-native, in-account, HIPAA-ready VPC deployment) in the wrap-up
- [ ] before/app == video_8 after/app recorded; app_artifact_in == video_8 app_artifact_out
- [ ] Deploy shell unchanged: app.py, build_demo, the served respond, the README frontmatter,
      requirements.txt (beyond pinning boto3), and the Dockerfile are not rewritten; the Space build is
      identical, only config (set as Space Secrets) re-points the model and retrieval
- [ ] Scoped-key + honest-boundary content present (VE.4): least-privilege IAM (InvokeModel on the model
      ARN, Retrieve on the KB ARN) and the explicit "a public Space is NOT a HIPAA boundary" caveat
- [ ] No SageMaker; the model is reached through LiteLLM and the KB through boto3
      (bedrock-agent-runtime); LiteLLM reads AWS_REGION_NAME, boto3 reads AWS_DEFAULT_REGION; no api_key
      passed for Bedrock

# RESEARCH VALIDATED (June 2026)

1. https://docs.litellm.ai/docs/providers/bedrock - LiteLLM addresses Bedrock with a `bedrock/<model>`
   model string and uses boto3 / the AWS credential chain; it reads `AWS_REGION_NAME` (not `AWS_REGION`)
   and you must NOT pass an `api_key` for Bedrock or it bypasses the credential chain; LiteLLM uses the
   Bedrock converse route for models that support it. This is the model seam for the epilogue (the Space
   sets MEDASSIST_MODEL_ID and the AWS keys as Secrets).
2. https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html - Anthropic
   Claude models on Bedrock require a cross-region inference profile; prefix the model id with `us.`,
   `eu.`, or `apac.` (e.g. `us.anthropic.claude-haiku-4-5-20251001-v1:0`) or invocation fails with a
   ValidationException that on-demand throughput is not supported. This pins the exact model string the
   plan uses (Cell 3, BEDROCK_MODEL).
3. https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Retrieve.html - the
   Retrieve API takes knowledgeBaseId, retrievalQuery={"text": ...}, and
   retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}}; each retrievalResults
   item carries content.text, location.s3Location.uri, and score, which maps exactly to MedAssist's
   {source, text, score} contract so public_retrieve and the served respond do not change (Cells 15, 17).
4. https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/bedrock-agent-runtime/client/retrieve.html
   - boto3 1.43.x ships the bedrock-agent-runtime client with retrieve(); the response content/location/
   score fields are as used in Cell 15/17. No new runtime dependency beyond boto3 (`!pip install -q -U
   boto3`, Cell 2).
5. https://huggingface.co/docs/hub/en/spaces-overview - on a Hugging Face Space, secrets are set under
   Settings -> Secrets (private, not readable after set, not copied to duplicated Spaces) and arrive at
   runtime as plain environment variables read with os.environ. This is where the scoped AWS keys
   (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / region) and MEDASSIST_MODEL_ID / MEDASSIST_RETRIEVAL /
   MEDASSIST_BEDROCK_KB_ID live for VE.2 - the same env-only read path config.require_secret already uses.
6. https://huggingface.co/docs/huggingface_hub/en/guides/manage-spaces - the huggingface_hub library can
   set Space secrets programmatically with api.add_space_secret(repo_id=..., key=..., value=...), so the
   Bedrock config and AWS keys can be applied to the deployed Space without committing anything. Supports
   the VE.2 "scoped AWS credentials added as Space Secrets" step.
7. https://aws.amazon.com/blogs/security/implementing-least-privilege-access-for-amazon-bedrock/ -
   least-privilege for Bedrock: scope the IAM policy to specific actions (bedrock:InvokeModel) and
   specific model/inference-profile resources, and use condition logic / SCPs to restrict model access.
   This grounds the scoped-key policy in Cell 21 (InvokeModel on the one model ARN, Retrieve on the one
   KB ARN) and slide 6, VE.4.
8. https://aws.amazon.com/bedrock/security-compliance/ - Amazon Bedrock is HIPAA eligible; customer
   content is encrypted at rest in the Region where you use Bedrock, model providers have no access to
   your prompts/continuations/logs, and your data is not used to train base models. This is the
   in-account trust boundary the diagram and slide 7 draw - while making clear the public Space front end
   is OUTSIDE it.
9. https://www.braincuber.com/aws-bedrock-hipaa-compliant-ai-agents/ - "Bedrock and Bedrock AgentCore
   are now HIPAA-eligible, but eligible is not the same as compliant"; a HIPAA workload needs the BAA,
   guardrails, and an architecture that keeps PHI controlled. This is the honest VE.4 caveat: a public
   Space is NOT a HIPAA boundary even with Bedrock behind it; truly sensitive PHI belongs in the
   AWS-native VPC deployment (Module 8).
10. https://docs.aws.amazon.com/bedrock/latest/userguide/usingVPC.html - use interface VPC endpoints
    (AWS PrivateLink) to create a private connection between your VPC and Amazon Bedrock
    (bedrock-runtime), keeping traffic off the public internet; combine with KMS encryption and
    CloudTrail. These are the production take-homes in slide 8 and the wrap-up, and the reason Module 8
    (the in-account VPC deployment) is the real boundary, not a public Space.
