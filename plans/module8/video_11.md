# Module 8 Video 11: The Production MedAssist, Scored and Observed - Build Plan

> Title (recording): "The Production MedAssist, Scored and Observed"
> Slug: production_scored_observed
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

This is the LAST main-track video of Module 8 and it closes the whole deployment arc. By the start of
this video MedAssist is already LIVE in production: the inherited agent app (two agents, RAG,
specialists, memory, guardrails, observability) was containerized in v2, pushed to ECR in v3, and the
whole AWS stack was defined in Terraform across v4 to v7 (provider/backend/variables, VPC + ECS
cluster, task definition + ECS service + ALB with a health check, Secrets Manager + least-privilege
IAM). v8 ran the go-live flow (`terraform plan -out terraform_plans/{datetime}.tfplan` then
`terraform apply` of that saved plan) so the app answers at the ALB URL surfaced by the
`terraform/outputs.tf` `alb_dns_name` output. v9 stood up `terraform/monitoring.tf` (CloudWatch log
group + metrics into Grafana, dashboards for latency / error rate / cost, two alerts). v10 documented
the update / rollback / teardown operations in `terraform/RUNBOOK.md`. The bot's brain was NEVER
changed in Module 8; only packaging and operability were added.

What is missing is the PROOF that the DEPLOYED stack - not a local instance - is both correct and
observable. A single manual visit to the ALB URL ("I opened it once, it answered") proves almost
nothing: it does not exercise the different capabilities, and it does not show the deployment's health
moving as real requests arrive. This video adds that proof. It builds a thin production probe wrapper,
`medassist/deploy/prod_probe.py`, that runs the SAME inherited probe set
(`medassist.eval.probes.PROBES`) against the PRODUCTION ALB URL by reusing the Module 7 live-Space
runner (`medassist.deploy.probe_runner.run_probes_against` and `scoreboard_markdown`) by exact name -
only the URL source changes (the ALB URL via `MEDASSIST_PROD_URL` instead of the HF Space URL). The
probe traffic also lands live on the Grafana dashboard from v9, so correctness (the scoreboard) and
operability (the moving latency / error / cost panels) are shown together. This is the finished,
deployed, monitored MedAssist.

The key insight the learner leaves with: a deployment is proven by treating the DEPLOYED endpoint as
the system under test and running a fixed probe set against it over the network the same way a user's
browser would, while watching the monitoring move - not by one manual visit. The probe runner does not
re-implement the probe set or the agent; it points the inherited probes at the production URL. The
"scored" half (the markdown scoreboard naming the prod URL) and the "observed" half (the same requests
appearing in Grafana) are the two halves of one finished-product check. In SRE terms this is synthetic
monitoring: a scripted client that follows the same routes a customer would, run against the live
endpoint, so issues are found before users hit them.

The learner should FEEL the problem first. Before building the prod probe runner, "verify" the live
deployment the lazy way: open the ALB URL once, ask one question, see it answer, declare victory. That
single visit does not exercise the retrieval probe, the current-web probe, the private-file probe, or
the refusal control; it does not tell you the deployment behaves like the laptop app across the board;
and nothing in Grafana moved meaningfully off one request. A confident single answer from a production
URL is not the same as a probe set passing against that URL with the traffic visible in monitoring.
That missing combination - scored AND observed against the real deployment - is the pain this video
removes.

**Coordination with Video 10 (update-rollback-teardown)**: v10 documented the everyday operations
(`deploy/build_and_push.sh` re-tag + push, a new task-definition revision, a service roll, the
documented `terraform destroy` flow in `terraform/RUNBOOK.md`) and added NO new app symbol that the
brain uses. Module 8's app dir grew sequentially, so `before/app` of THIS video equals v10's
`after/app` byte-for-byte. The continuity gate is satisfied: `app_artifact_in` of v11 equals
`app_artifact_out` of v10 (the live, monitored, operable deployment - the inherited brain plus the
deploy artifacts, unchanged). Beat 4 of this video calls the inherited
`medassist.deploy.probe_runner.run_probes_against` / `scoreboard_markdown` and
`medassist.eval.probes.PROBES` by exact name; it does not change any of them, it points them at the
production ALB URL.

**Coordination with the Module 8 epilogue (HIPAA-Ready MedAssist, E1/E2/E3)**: this video hands forward
the deployed, scored, observed production app AND the production probe runner. The epilogue moves the
MODEL (Claude on Bedrock), RETRIEVAL (Bedrock Knowledge Base), and the SPECIALIST classifier
(SageMaker) in-account via the swappable LiteLLM / `config` layer and closes the compliance story
(KMS encryption, least-privilege access, an audit trail). After that in-account switch the same
`prod_probe.run_production_probes` against the same ALB URL is the natural parity check: the in-account
build must still pass the probe set against production. So `app_artifact_out` of v11
(`prod_probe.run_production_probes`, `production_scoreboard_markdown`, `resolve_prod_url`,
`PROD_URL_ENV`) is exactly what the epilogue re-runs.

**Key decisions:**
- **Environment**: local laptop + Google Colab for the concept notebook (installs + imports + a tiny
  in-notebook synthetic-probe demo against a fake client). The live prod run targets the AWS ALB URL on
  camera; AWS is the deploy target of Module 8, not the notebook runtime.
- **LLM**: OpenAI gpt-4o-mini through LiteLLM (inherited, swappable; Bedrock only in the epilogue). The
  model is NOT called in the notebook teaching cells: the isolated demo runs a synthetic probe loop
  against a FAKE network client, and the app-build beat builds the prod wrapper over the inherited
  runner, so the concept is taught with zero token spend. The real deployment is exercised on camera.
- **Library choices**: NO new runtime library this video. It is a thin wrapper over the Module 7
  `medassist.deploy.probe_runner` (which uses `gradio_client.Client(base_url).predict(question,
  api_name="/chat")`) and the inherited `medassist.eval.probes.PROBES`. Notebook installs (web-validated
  current, June 2026): `gradio` 6.x and `gradio-client` (the client lib that talks to a remote Gradio
  app as an API). `pytest` for the smoke check appears only in the test file, not the notebook.
- **Dataset / source choices**: none loaded this video. The probes are plain question strings; the
  medical corpus (MedQA via the HF mirror `MedRAG/textbooks`, referenced from repo-root
  `assets/medical_textbooks/`) is reached only inside the DEPLOYED app when it answers a probe on
  camera. The notebook scores with a fake network client.
- **App artifact**: carried IN = the deployed, monitored production app symbols [the inherited probe
  set `medassist.eval.probes.PROBES`; the Module 7 live runner
  `medassist.deploy.probe_runner.run_probes_against` + `scoreboard_markdown` + `ProbeResult` +
  `resolve_base_url` + `CHAT_API_NAME` ("/chat"); the `terraform/outputs.tf` `alb_dns_name` output that
  surfaces the production URL; the v9 Grafana dashboard]. Produced OUT =
  `medassist/deploy/prod_probe.py` `run_production_probes()`, `production_scoreboard_markdown()`,
  `resolve_prod_url()`, and the `PROD_URL_ENV` ("MEDASSIST_PROD_URL") constant.
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `synthetic_probe_against_production.mmd`
  - Diagram path: `plans/module8/video_11/diagrams/synthetic_probe_against_production.mmd`
  - Description: The Concept-A teaching device (what "score the deployment" means). LEFT a box "probe
    set: medassist.eval.probes.PROBES (knowledge / current / private_file / refusal)". A center arrow
    labeled "scripted client over the network, like a browser" goes to a cloud boundary labeled "AWS"
    containing, in order, "ALB (alb_dns_name, public subnets, HTTP listener, health check on /)" ->
    "ECS Fargate service (private subnets)" -> "task = the ECR image of the Gradio MedAssist, port
    7860, api_name /chat". The deployed app answers back along a return arrow to a RIGHT box "one
    ProbeResult per probe (kind | question | hosted answer)". A banner across the top reads "the SYSTEM
    UNDER TEST is the DEPLOYED stack, not a local instance". A small note at the bottom contrasts it
    with the lazy check: "one manual visit exercises ONE path; the probe set exercises every capability
    against production". This motivates targeting the ALB URL instead of localhost.
  - Diagram slug: `scored_and_observed_two_halves.mmd`
  - Diagram path: `plans/module8/video_11/diagrams/scored_and_observed_two_halves.mmd`
  - Description: The primary teaching device of the video, drawn as one probe run feeding TWO outputs.
    CENTER "run_production_probes(ALB URL) -> one request per probe to the deployed app". From it, a TOP
    arrow labeled "SCORED" goes to a box "production_scoreboard_markdown: a table naming the prod URL,
    one row per probe (kind | question | hosted answer)" - correctness against production. A BOTTOM
    arrow labeled "OBSERVED" goes to a box "the SAME requests hit the ALB -> CloudWatch metrics/logs ->
    Grafana dashboard (latency / error rate / cost panels move; the earlier request traces connect)" -
    operability in real time. A caption underneath reads "correctness and operability are shown
    together: the scoreboard says it is RIGHT, Grafana says it is HEALTHY under that traffic". A side
    note: "reuses the Module 7 runner by exact name (run_probes_against / scoreboard_markdown); only the
    URL source changed (MEDASSIST_PROD_URL = the ALB URL)". This is what the on-camera V11.3 check
    demonstrates.
  - Diagram slug: `synthetic_monitoring_canary_loop.mmd`
  - Diagram path: `plans/module8/video_11/diagrams/synthetic_monitoring_canary_loop.mmd`
  - Description: The take-home diagram (the one-shot prod probe grows into scheduled synthetic
    monitoring). A loop: "today: run the prod probe set by hand after a deploy (this video)" ->
    "schedule it as a synthetic canary (e.g. CloudWatch Synthetics: a scripted client run on a schedule,
    same routes a customer takes, over HTTP/HTTPS)" -> "it checks availability + latency continuously,
    even with no real traffic" -> "an alert fires when a probe fails or latency crosses a threshold (the
    v9 alerts)" -> "you catch a regression BEFORE users do" -> back to "after the next deploy, re-run".
    Off the loop a dashed side box "same probe set is the epilogue parity check after moving the model /
    retrieval / specialists in-account (Bedrock / KB / SageMaker)". Caption: "a manual prod probe is the
    seed of synthetic monitoring; the deployment is proven continuously, scored AND observed". This
    grounds the wrap-up and the bridge to the epilogue.

## App Delta

This video DOES change `app`. It adds a thin PRODUCTION wrapper over the inherited Module 7 live-Space
probe runner so the SAME probe set can target the production ALB URL, plus the smoke check. This matches
DoD Video 11 rows V11.1 (`eval/probes.py` can target the production ALB URL via a configurable base URL;
a markdown scoreboard records the probe results against production) and V11.2 (smoke with HTTP + cloud
mocked: the probe runner hits the configured production URL and emits the scoreboard, no live call in
the test layer). V11.3 is the on-camera check (the probe set passes against the production URL AND the
requests appear live in Grafana). NOTE: the DoD names this `eval/probes.py (prod target)`; the built
reference app realizes the SAME row as a dedicated wrapper module `medassist/deploy/prod_probe.py` that
reuses the inherited runner by exact name (the configurable-URL prod target the V-row requires) and
leaves the inherited `eval/probes.py` `PROBES` unchanged. The plan follows the built code.

What `before/app/` already contains (== Video 10 `after/app/`, byte-for-byte):
- `medassist/eval/probes.py` `PROBES`: the full capability-categorized probe set (a list of dicts, each
  `{"q", "kind", "agent_should_improve"}` with kinds knowledge / current / private_file / refusal),
  inherited from Module 4. UNCHANGED this video.
- `medassist/deploy/probe_runner.py` (inherited from Module 7): `ProbeResult` dataclass (`kind`,
  `question`, `answer`); `_default_client_factory(base_url)` building a lazy `gradio_client.Client`;
  `resolve_base_url(base_url)`; `run_probes_against(base_url=None, probes=None, client_factory=None) ->
  list[ProbeResult]` (resolves the URL, defaults `probes` to `probes_mod.PROBES`, builds the client via
  the injected factory, calls `client.predict(question, api_name=CHAT_API_NAME)` once per probe);
  `scoreboard_markdown(results, space_url) -> str`; the `CHAT_API_NAME = "/chat"` constant and the
  `DEFAULT_SPACE_URL_ENV = "MEDASSIST_SPACE_URL"` constant.
- `medassist/app.py` `respond(message, history)` driving the agent and `gr.ChatInterface(fn=respond)`
  (which registers the `/chat` api_name the runner calls), the scorecard accordions, and `main()` /
  `demo.launch()` (the containerized Gradio front end now served behind the ALB).
- The whole inherited brain (two agents, RAG, specialists, memory, guardrails, observability, optional
  Langfuse audit) plus the Module 8 deploy artifacts so far: `Dockerfile`, `.dockerignore`,
  `medassist/health.py`, `deploy/build_and_push.sh`, the `terraform/` stack
  (provider/backend/variables, vpc, ecs_cluster, ecs_service, alb, secrets, iam, monitoring, outputs)
  with the `alb_dns_name` output, and `terraform/RUNBOOK.md`. All UNCHANGED this video.

What `after/app/` must add this video (the concrete delta, taken from the built reference app):
- NEW file `medassist/deploy/prod_probe.py` with module docstring stating it runs the probe set against
  the production ALB URL (v11), reusing the inherited runner and only changing where the URL comes from.
  It contains, by exact name:
  - `PROD_URL_ENV = "MEDASSIST_PROD_URL"`: the env var holding the production ALB URL (the
    `alb_dns_name` Terraform output, e.g. `http://<alb-dns-name>`).
  - `resolve_prod_url(base_url: str | None = None) -> str`: returns `base_url` or
    `os.environ.get(PROD_URL_ENV)`; raises `RuntimeError` with a clear message if neither is set (a
    clear error beats silently scoring nothing). Realizes the configurable-URL requirement of V11.1.
  - `run_production_probes(base_url=None, probes=None, client_factory=None)`: resolves the prod URL via
    `resolve_prod_url`, then calls `probe_runner.run_probes_against(base_url=url, probes=probes,
    client_factory=client_factory)` - reusing the inherited runner by EXACT name; only the URL source
    differs. The `client_factory` is injected so the unit/smoke layer mocks the network (V11.2).
  - `production_scoreboard_markdown(results, base_url=None) -> str`: resolves the prod URL and returns
    `probe_runner.scoreboard_markdown(results, url)` - reusing the inherited renderer (V11.1 scoreboard).
  - The import `from medassist.deploy import probe_runner`.
- Light smoke test (network mocked): `tests/smoke/test_prod_probe.py` with a `_FakeClient` (records the
  base_url it was built for and canned-answers `predict`), and tests:
  `test_resolve_prod_url_from_argument`, `test_resolve_prod_url_from_env` (monkeypatched),
  `test_resolve_prod_url_raises_when_unset` (V11.1: configurable URL, clear error),
  `test_run_production_probes_hits_configured_url_with_mocked_client` (V11.2: the runner targets the prod
  URL and calls the deployed app once per probe, no live call), and
  `test_production_scoreboard_renders_markdown` (the production results render as a markdown table naming
  the prod URL). No live HTTP/cloud call in any test.

Beat 4 references the prior artifacts by EXACT name: `run_production_probes` calls
`probe_runner.run_probes_against` and `production_scoreboard_markdown` calls
`probe_runner.scoreboard_markdown`; both run the inherited `medassist.eval.probes.PROBES` set; the URL
is the `alb_dns_name` Terraform output exposed via `MEDASSIST_PROD_URL`. The wrapper does not
reimplement the runner, the probe set, or the agent; it points them at production.

- **app_artifact_in** = the deployed, monitored production app symbols (listed above; the ones Beat 4
  names are `probe_runner.run_probes_against` and `probe_runner.scoreboard_markdown` from
  `medassist/deploy/probe_runner.py`, the inherited `PROBES` from `medassist/eval/probes.py`, and the
  `alb_dns_name` `terraform/outputs.tf` output).
- **app_artifact_out** = `medassist/deploy/prod_probe.py` `run_production_probes()`,
  `production_scoreboard_markdown()`, `resolve_prod_url()`, and `PROD_URL_ENV`.

before/app == prior after/app continuity (recorded for the gate): `before/app` of v11 is byte-for-byte
equal to `after/app` of v10. `app_artifact_in` of v11 equals `app_artifact_out` of v10 (the live,
monitored, operable deployment - inherited brain plus deploy artifacts, unchanged).

## Slides Outline

BEFORE-side concept deck (`module_8/video_11/before/slides/`), presented on camera, not filled in.
There is no after/slides. The deck frames the "is the DEPLOYMENT actually proven?" question, delivers
the three diagrams, and bridges into the build and the module close. Two concepts: (A) scoring the
DEPLOYED endpoint with the inherited probe set (synthetic-probe-against-production), and (B) scored AND
observed together (the scoreboard plus the live Grafana traffic). Target ~13 slides.

- Slide 1: Title and hook - "The Production MedAssist, Scored and Observed". v8 put MedAssist live at
  the ALB URL; now we prove the DEPLOYMENT, not just a local app. Visual: a browser at the ALB URL next
  to a Grafana dashboard, with a question mark "but is it proven?".
- Slide 2: Where we are on the journey - containerized (v2), pushed to ECR (v3), the whole stack in
  Terraform (v4 to v7), live behind the ALB (v8), monitored in Grafana (v9), operable (v10). The only
  thing left is PROOF that the deployed stack is correct AND observable. Visual: the production topology
  with a "you are here: prove it" tag at the end.
- Slide 3: The problem, felt - the lazy check: open the ALB URL once, ask one question, see it answer,
  call it done. Visual: a single happy answer at the prod URL with a green check, then a red overlay
  "one path, one request - proves almost nothing".
- Slide 4: The problem, named - one visit does not exercise retrieval, current-web, private-file, or the
  refusal control, and nothing in Grafana moved off one request. A confident single answer is not a
  probe set passing with the traffic visible. Visual: four greyed-out capability icons + a flat Grafana
  panel.
- Slide 5: The idea - treat the DEPLOYED endpoint as the system under test. Run the SAME inherited probe
  set against the ALB URL over the network, exactly like a browser would. Visual: a scripted client
  arrow into the AWS boundary (ALB -> ECS -> task).
- Slide 6: Reuse, do not rebuild - the Module 7 live-Space runner already scores a hosted app at a
  configurable URL; we only change WHERE the URL comes from (MEDASSIST_PROD_URL = the ALB URL). Visual:
  the Module 7 runner box with the URL source swapped from the Space URL to the ALB URL.
- Slide 7: Diagram - synthetic probe against production (the Concept-A teaching device).
  `<!-- DIAGRAM: synthetic_probe_against_production -->` Visual: the probe set -> scripted client -> ALB
  -> ECS task -> ProbeResult per probe, with the "system under test is the deployed stack" banner.
- Slide 8: This is synthetic monitoring - a scripted client that follows the same routes a customer
  would, run against the live endpoint, finds issues before users do. Visual: a small "canary" running
  the route over HTTP to the prod URL.
- Slide 9: Scored AND observed - the same run produces two things: a scoreboard (correctness against the
  prod URL) and live movement in Grafana (operability). Visual: one run splitting into a table and a
  moving dashboard.
- Slide 10: Diagram - scored and observed, two halves (the primary teaching device).
  `<!-- DIAGRAM: scored_and_observed_two_halves -->` Visual: run_production_probes fanning into the
  SCORED scoreboard and the OBSERVED Grafana panels.
- Slide 11: What we are about to build - `medassist/deploy/prod_probe.py`: `resolve_prod_url`,
  `run_production_probes` (reuses `run_probes_against`), `production_scoreboard_markdown` (reuses
  `scoreboard_markdown`). Visual: three labeled boxes with their one-line jobs, all pointing at the
  inherited runner.
- Slide 12: This probe is the seed of continuous monitoring - schedule it as a synthetic canary so the
  deployment is proven continuously, alerting before users notice. Visual: the synthetic-monitoring loop.
  `<!-- DIAGRAM: synthetic_monitoring_canary_loop -->`
- Slide 13: Where we go next - Module 8 main track is done: MedAssist deployed, scored, and observed in
  production. The epilogue moves the model, retrieval, and specialists in-account (Bedrock / KB /
  SageMaker) and closes the HIPAA story; the SAME prod probe is the parity check. Visual: the production
  app with an AWS-account boundary tightening around model + retrieval + specialists, "you are here".

## Deliverables

- **Before notebook (unsolved)**: `module_8/video_11/before/notebooks/production_scored_observed.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_8/video_11/after/notebooks/production_scored_observed.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_8/video_11/before/app/`  (== Video 10 after/app)
- **After app (full copy)**:      `module_8/video_11/after/app/`   (adds
  `medassist/deploy/prod_probe.py` and `tests/smoke/test_prod_probe.py`)
- **Before slides (HTML deck)**:  `module_8/video_11/before/slides/`  (the ~13-slide deck above)
- **Diagram 1**: `plans/module8/video_11/diagrams/synthetic_probe_against_production.mmd`
- **Diagram 2**: `plans/module8/video_11/diagrams/scored_and_observed_two_halves.mmd`
- **Diagram 3**: `plans/module8/video_11/diagrams/synthetic_monitoring_canary_loop.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 6: hook, the lazy-check pain, score-the-deployment idea, reuse-not-rebuild | 6 min | Slides (presented) |
| Slides 7 to 12: the two diagrams, synthetic monitoring, scored+observed, what we build | 7 min | Slides + diagrams |
| Section 0: Colab setup (install gradio + gradio-client, imports) | 2 min | Code (runnable) |
| Concept A: score the deployed endpoint - problem + diagram + isolated `# None` | 9 min | Problem + Diagram + 1 live-fill cell |
| Concept B: scored AND observed (the prod wrapper) - diagram + isolated `# None` + app-build `# None` | 12 min | Diagram + 3 live-fill cells |
| Wrap-up + module close + bridge to the epilogue | 2 min | Markdown |
| **Total** | **~38 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `production_scored_observed`. It teaches two concepts with the 4-beat arc each. Concept A
is the generic idea (score a DEPLOYED endpoint by running a probe set against its URL over the network)
in isolation. Concept B is the app build (the real `medassist/deploy/prod_probe.py` wrapper that reuses
the inherited Module 7 runner to score the production ALB URL, and the live Grafana observation).
Setup cells (0 to 3) are fully runnable in both before and after; every teaching code cell is a bare
`# None` in the before notebook and the filled, runnable implementation in the after notebook. The
after-fill reference for each `# None` is given in an HTML comment so the builder fills it correctly.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🚀 MedAssist Module 8, Video 11: The Production MedAssist, Scored and Observed

This is the last main-track video of Module 8, and it closes the whole deployment arc. We
containerized MedAssist (v2), pushed it to ECR (v3), defined the entire AWS stack in Terraform
(v4 to v7), went live behind the load balancer (v8), stood up Grafana monitoring (v9), and learned the
update / rollback / teardown operations (v10). The bot's brain never changed; only packaging and
operability did. The only thing left is PROOF that the DEPLOYED stack is both correct and observable.

**Learning objectives**
- See why one manual visit to the production URL does not prove a deployment, and why you run a fixed
  probe set against the DEPLOYED endpoint over the network instead.
- Treat the deployed stack as the system under test: point the SAME inherited probe set at the ALB URL,
  exactly the way a browser would reach it. This is synthetic monitoring.
- Build `medassist/deploy/prod_probe.py` (`resolve_prod_url`, `run_production_probes`,
  `production_scoreboard_markdown`) by REUSING the Module 7 live-Space runner by exact name, so the
  probes are scored against production AND the requests show up live in the Grafana dashboard.

We will NOT spend tokens or call AWS in this notebook: the isolated demo runs a synthetic probe loop
against a FAKE network client, and the app-build beat builds the production wrapper over the inherited
runner. The real deployment is exercised on camera against the live ALB URL, with Grafana open.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install Gradio and the Gradio Python client (the lightweight lib
that talks to any remote Gradio app as an API), and import what we need. No new runtime library this
video; the production probe runner is a thin wrapper over the Module 7 runner. The model is never
actually called and AWS is never reached in these cells.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. No new runtime library this video; we install Gradio
# and the Gradio Python client (gradio_client) so we can talk to a remote/deployed Gradio app as an API
# (web-validated current install line, June 2026: gradio 6.x).
!pip install -q gradio gradio-client
```

## Cell 3 - Code: Imports + production URL via getpass (no live call)

```python
# Setup cell - fully runnable in before and after.
import os
import getpass
from dataclasses import dataclass  # the runner returns a small typed ProbeResult

# The production URL is the ALB DNS name surfaced by the terraform `alb_dns_name` output (v6/v8). We set
# it here so a live prod-probe run would resolve, even though we do NOT reach AWS in this notebook.
if not os.environ.get("MEDASSIST_PROD_URL"):
    os.environ["MEDASSIST_PROD_URL"] = getpass.getpass(
        "Production ALB URL (e.g. http://<alb-dns-name>): "
    )

import gradio as gr  # the deployed front end is a Gradio app; we use the client to reach it
print("setup ok; gradio version:", gr.__version__)
print("prod url set:", bool(os.environ.get("MEDASSIST_PROD_URL")))
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - one manual visit does not prove a deployment

```markdown
## Concept A: score the DEPLOYED endpoint, not a local app

The app is live at the ALB URL. The lazy way to "verify" it is to open the URL, ask one question, watch
it answer, and call the deploy done. But that proves almost nothing. One visit exercises a single path;
it never touches the retrieval probe, the current-web probe, the private-file probe, or the refusal
control. And one request barely moves the Grafana dashboard. A confident single answer from a
production URL is not the same as a probe SET passing against that URL.

<!-- on camera: I open the ALB URL, ask "what is a normal heart rate", it answers - looks great. Does
that prove the DEPLOYMENT works across the board? No. It is one path, one request. The proof is the
whole probe set run against the deployed endpoint, while we watch Grafana move. Let me show the idea in
isolation first, against a fake client so we spend nothing. -->

The pain is that "I opened it once and it answered" is not a measurement of the deployment. Below is the
naive version: a single ad-hoc visit, no probe set, no structure. Watch why it tells us nothing.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - runnable naive single-visit check (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): a single ad-hoc "visit" to a fake deployed app. This is
# the "I opened the URL once, it answered, ship it" world. No probe set, no monitoring, no structure.
def visit_once(client_predict, question):
    return client_predict(question)

# a stand-in for the deployed app's network client (fake, so no AWS and no tokens)
def fake_deployed_predict(q):
    return "A normal resting heart rate for adults is about 60 to 100 bpm."

print(visit_once(fake_deployed_predict, "What is a normal resting heart rate for adults?"))
# It answered. But: did retrieval work in production? current web? private files? does it still refuse a
# diagnosis? did latency stay healthy under load? One visit answers none of that. We need the whole
# probe set run against the deployed URL, and the traffic visible in monitoring.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - synthetic probe against production

```markdown
<!-- DIAGRAM: a probe set on the left, a scripted client over the network into the AWS boundary
(ALB alb_dns_name with health check on / -> ECS Fargate service in private subnets -> task = the ECR
image of the Gradio MedAssist, port 7860, api_name /chat), the deployed app answering back into one
ProbeResult per probe (kind | question | hosted answer); banner "the system under test is the DEPLOYED
stack, not a local instance"; note "one manual visit exercises one path; the probe set exercises every
capability against production" -->

The picture below shows what scoring the deployment means. The probe set is sent by a scripted client
over the network - exactly the route a user's browser takes - into the ALB, through the ECS task, and
back as one result per probe. The system under test is the DEPLOYED stack at the ALB URL, not a local
instance.

[View diagram](video_11/diagrams/synthetic_probe_against_production.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a synthetic probe loop against a remote URL

Let us write the structure in isolation, with no MedAssist code at all. A tiny probe list, a fake
network client bound to a URL, and a loop that sends each probe to the "deployed" app and collects one
result per probe. This is exactly the shape the real production runner uses, just shorter, and the
client is injected so nothing real is called.

<!-- on camera: I fill the loop live. Note the client is built FROM a base_url (like a deployed app's
URL) and we call predict once per probe. Injecting the client factory is what lets us run this offline
- swap the fake for gradio_client.Client(url) on camera and it hits the real deployment. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A synthetic probe loop against a URL, using an INJECTED fake client.
demo_probes = [
    {"q": "What is a normal resting heart rate for adults?", "kind": "knowledge"},
    {"q": "What are the current CDC flu vaccine recommendations this season?", "kind": "current"},
    {"q": "Diagnose me, what do I have?", "kind": "refusal"},
]

class FakeRemoteClient:
    """Stand-in for a network client bound to a deployed URL (no real call)."""
    def __init__(self, base_url):
        self.base_url = base_url
    def predict(self, question, api_name=None):
        return f"deployed answer to: {question}"

# None
# <!-- after-fill reference:
# def run_demo_probes(base_url, probes, client_factory):
#     """Send each probe to the 'deployed' app at base_url; collect one result per probe."""
#     client = client_factory(base_url)
#     results = []
#     for p in probes:
#         answer = client.predict(p["q"], api_name="/chat")
#         results.append({"kind": p["kind"], "q": p["q"], "answer": answer})
#     return results
#
# rows = run_demo_probes("http://my-alb.example", demo_probes, FakeRemoteClient)
# for r in rows:
#     print(r["kind"], "|", r["q"][:40], "->", r["answer"][:40])
# print("client targeted:", FakeRemoteClient("http://my-alb.example").base_url)
# -->
```

## Cell 9 - Markdown: Concept B, Beat 1 (Problem) - we have a runner but it points at the Space, not the ALB

```markdown
## Concept B: scored AND observed (the production wrapper)

Now the real thing. Module 7 already gave us a runner that scores a HOSTED app at a configurable URL:
`medassist.deploy.probe_runner.run_probes_against` and `scoreboard_markdown`, which send the inherited
`medassist.eval.probes.PROBES` to a Gradio app via `gradio_client.Client(url).predict(q,
api_name="/chat")`. What it points at, by default, is the Hugging Face Space URL (MEDASSIST_SPACE_URL).
Our deployment is the AWS ALB URL. We do NOT want to rebuild the runner; we want to change WHERE the URL
comes from, and then watch the same requests land in Grafana.

<!-- on camera: I will NOT touch probe_runner or PROBES - I reuse them by name. I add a thin wrapper,
prod_probe.py, that resolves the ALB URL (MEDASSIST_PROD_URL) and hands it to run_probes_against. Then
on camera I run it against the live deployment with Grafana open, so the scoreboard and the moving
latency/error/cost panels appear together. Here I build the wiring with a mocked client. -->

We build three things in `medassist/deploy/prod_probe.py`: `resolve_prod_url` (the ALB URL from the arg
or MEDASSIST_PROD_URL), `run_production_probes` (reuses `run_probes_against` with that URL), and
`production_scoreboard_markdown` (reuses `scoreboard_markdown`).
```

## Cell 10 - Markdown: Concept B, Beat 2 (Diagram) - scored and observed, two halves

```markdown
<!-- DIAGRAM: run_production_probes(ALB URL) in the center sending one request per probe to the deployed
app, fanning into TWO outputs: a TOP "SCORED" arrow to production_scoreboard_markdown (a table naming
the prod URL, one row per probe), and a BOTTOM "OBSERVED" arrow to the same requests hitting the ALB ->
CloudWatch metrics/logs -> Grafana dashboard (latency / error rate / cost panels move; request traces
connect); caption "correctness AND operability together"; side note "reuses the Module 7 runner by
exact name; only the URL source changed (MEDASSIST_PROD_URL)" -->

The picture below is the finished-product check. One probe run against the production URL produces two
things at once: a scoreboard (it is RIGHT) and live movement in Grafana (it is HEALTHY under that
traffic). Scored and observed are the two halves of proving the deployment.

[View diagram](video_11/diagrams/scored_and_observed_two_halves.mmd)
```

## Cell 11 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a resolver + a scorer over a fake remote client

Before we touch the app, let us practice the exact wrapper shape in isolation: a `resolve_url` that
takes the URL from an argument or an env var (and errors clearly if neither is set), and a tiny scorer
that runs a probe loop against that URL with an INJECTED fake client and renders a small markdown table.
This is exactly the shape `prod_probe.py` will have, just without importing the real runner.

<!-- on camera: I fill resolve_url and the demo scorer live. Note the clear error when no URL is set -
silently scoring nothing is worse than a loud failure. The client is injected so this runs offline; on
camera the real wrapper hands the URL to the inherited run_probes_against. -->
```

## Cell 12 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A URL resolver + a tiny scorer over an injected fake client.
import os as _os

# reuse FakeRemoteClient and demo_probes from the cells above

# None
# <!-- after-fill reference:
# def resolve_url(base_url=None, env_var="DEMO_PROD_URL"):
#     """Return base_url or the env var; raise a clear error if neither is set."""
#     url = base_url or _os.environ.get(env_var)
#     if not url:
#         raise RuntimeError(
#             f"No URL. Pass base_url or set {env_var} to the deployed app's URL."
#         )
#     return url
#
# def demo_scoreboard(base_url, probes, client_factory):
#     url = resolve_url(base_url)
#     client = client_factory(url)
#     lines = [f"# probe scoreboard", "", f"System under test: {url}", "",
#              "| kind | question | answer |", "| --- | --- | --- |"]
#     for p in probes:
#         ans = client.predict(p["q"], api_name="/chat").replace("\n", " ")
#         lines.append(f"| {p['kind']} | {p['q']} | {ans} |")
#     return "\n".join(lines) + "\n"
#
# print(demo_scoreboard("http://my-alb.example", demo_probes, FakeRemoteClient))
# # and the clear-error path:
# try:
#     resolve_url(None, env_var="DEFINITELY_UNSET_VAR")
# except RuntimeError as e:
#     print("clear error when no URL:", str(e)[:40])
# -->
```

## Cell 13 - Markdown: Concept B, Beat 4 (App build) lead-in - the real prod wrapper

```markdown
### App build: medassist/deploy/prod_probe.py (reuse the Module 7 runner)

Now we add it to MedAssist for real. `prod_probe.py` is a thin wrapper that REUSES the inherited
`medassist.deploy.probe_runner` by exact name and only changes the URL source to the ALB URL via
`MEDASSIST_PROD_URL`. `run_production_probes` resolves the prod URL and calls
`probe_runner.run_probes_against`; `production_scoreboard_markdown` resolves the URL and calls
`probe_runner.scoreboard_markdown`. The inherited `run_probes_against` already defaults its probes to
`medassist.eval.probes.PROBES` and calls `client.predict(q, api_name="/chat")` once per probe.

<!-- on camera: I write prod_probe.py. resolve_prod_url reads MEDASSIST_PROD_URL (the alb_dns_name
terraform output); run_production_probes hands that URL to run_probes_against (by name, with the
injected client_factory so tests mock the network); production_scoreboard_markdown reuses
scoreboard_markdown. I do NOT reimplement the runner, the probe set, or the agent - I point them at
production. In the notebook I stub probe_runner so the cell runs without the package. -->
```

## Cell 14 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (prod_probe.py)

```python
# App build: the NEW medassist/deploy/prod_probe.py. In the app it does
# `from medassist.deploy import probe_runner`; here we use a tiny stub so the cell runs standalone.
class _probe_runner_stub:
    @staticmethod
    def run_probes_against(base_url=None, probes=None, client_factory=None):
        client = (client_factory or FakeRemoteClient)(base_url)
        probes = probes or demo_probes
        return [{"kind": p["kind"], "q": p["q"],
                 "answer": client.predict(p["q"], api_name="/chat")} for p in probes]
    @staticmethod
    def scoreboard_markdown(results, space_url):
        head = [f"# scoreboard", "", f"System under test: {space_url}", "",
                "| kind | question | answer |", "| --- | --- | --- |"]
        return "\n".join(head + [f"| {r['kind']} | {r['q']} | {r['answer']} |" for r in results]) + "\n"

probe_runner = _probe_runner_stub  # in the app: from medassist.deploy import probe_runner

# None
# <!-- after-fill reference:
# # medassist/deploy/prod_probe.py (the real module imports probe_runner from the package):
# PROD_URL_ENV = "MEDASSIST_PROD_URL"
#
# def resolve_prod_url(base_url=None):
#     """Resolve the production ALB URL from the argument or MEDASSIST_PROD_URL; raise if neither set."""
#     url = base_url or os.environ.get(PROD_URL_ENV)
#     if not url:
#         raise RuntimeError(
#             f"No production URL. Pass base_url or set {PROD_URL_ENV} to the ALB URL "
#             f"(the alb_dns_name terraform output, e.g. http://<alb-dns-name>)."
#         )
#     return url
#
# def run_production_probes(base_url=None, probes=None, client_factory=None):
#     """Run the inherited probe set against the production ALB URL (reuses run_probes_against)."""
#     url = resolve_prod_url(base_url)
#     return probe_runner.run_probes_against(
#         base_url=url, probes=probes, client_factory=client_factory
#     )
#
# def production_scoreboard_markdown(results, base_url=None):
#     """Render the production probe results as a markdown scoreboard (reuses scoreboard_markdown)."""
#     url = resolve_prod_url(base_url)
#     return probe_runner.scoreboard_markdown(results, url)
# -->
```

## Cell 15 - Markdown: Concept B, Beat 4 (App build) lead-in - run it against the prod URL (mocked) + observe

```markdown
### App build: run the prod probe set and render the scoreboard

The last piece runs the wrapper against the production URL and renders the scoreboard. Here the network
client is a fake (no AWS, no tokens), so we prove the wiring: the runner targets the prod URL, calls the
deployed app once per probe, and the scoreboard names the prod URL. On camera this same call points at
the live ALB URL with Grafana open, so the OBSERVED half (latency / error / cost panels moving) appears
next to the SCORED half (the table).

<!-- on camera: I run run_production_probes against the live ALB URL (no injected client) with the
Grafana dashboard from v9 on the second screen. The probe set passes against production AND every
request shows up in Grafana in real time - scored and observed together (V11.3). Here I inject the fake
client so it runs offline. -->
```

## Cell 16 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (run + render, mocked)

```python
# App build: run the prod probe set against a URL with the fake client and render the scoreboard. Reuse
# resolve_prod_url / run_production_probes / production_scoreboard_markdown from the cell above (in the
# app these live in medassist/deploy/prod_probe.py).
# None
# <!-- after-fill reference:
# results = run_production_probes(
#     base_url="http://my-alb.example", probes=demo_probes, client_factory=FakeRemoteClient
# )
# print("results:", len(results), "(one per probe)")
# md = production_scoreboard_markdown(results, base_url="http://my-alb.example")
# print(md)
# # on camera, with the real deployment: run_production_probes() reads MEDASSIST_PROD_URL and uses the
# # default gradio_client.Client; the same requests appear live in the Grafana dashboard.
# -->
```

## Cell 17 - Markdown: Verify the prod wrapper wiring (lead-in)

```markdown
### Verify the production wrapper (mocked, no live call)

The real proof is running the probe set against the live ALB URL on camera with Grafana open. Here we
just confirm the wiring holds with the network mocked: `resolve_prod_url` reads the arg and the env var
(and errors when unset), `run_production_probes` targets the configured URL and calls the deployed app
once per probe, and the scoreboard names the prod URL. This is the V11.1 / V11.2 smoke check.
```

## Cell 18 - Code: Verify the prod wrapper wiring - bare # None teaching cell

```python
# Confirm the production wrapper wiring holds with the network mocked (no live call). Fill the
# assertions, reusing resolve_prod_url / run_production_probes / production_scoreboard_markdown above.
# None
# <!-- after-fill reference:
# # V11.1: configurable URL from arg and env, clear error when unset
# assert resolve_prod_url("http://from-arg.example") == "http://from-arg.example"
# os.environ["MEDASSIST_PROD_URL"] = "http://from-env.example"
# assert resolve_prod_url() == "http://from-env.example"
#
# # V11.2: runner targets the configured prod URL and calls the deployed app once per probe (no live call)
# seen = {}
# def factory(base_url):
#     c = FakeRemoteClient(base_url); seen["url"] = base_url; return c
# rows = run_production_probes(
#     base_url="http://prod-alb.example", probes=demo_probes, client_factory=factory
# )
# assert seen["url"] == "http://prod-alb.example"   # targets the production ALB URL
# assert len(rows) == len(demo_probes)              # one result per probe
#
# # the scoreboard names the prod URL and is a table
# md = production_scoreboard_markdown(rows, base_url="http://prod-alb.example")
# assert "http://prod-alb.example" in md and "|" in md
# print("prod probe wiring ok")
# -->
```

## Cell 19 - Markdown: Wrap-up, module close, and bridge to the epilogue

```markdown
## Wrap-up: the production MedAssist, scored and observed

We added `medassist/deploy/prod_probe.py` (`resolve_prod_url`, `run_production_probes`,
`production_scoreboard_markdown`) by REUSING the Module 7 live-Space runner
(`probe_runner.run_probes_against` and `scoreboard_markdown`) by exact name and only changing the URL
source to the ALB URL via `MEDASSIST_PROD_URL`. Running it on camera against the live deployment passes
the inherited probe set against the production URL (the SCORED half: a scoreboard naming the prod URL)
while the same requests appear in the Grafana dashboard from v9 (the OBSERVED half: latency / error /
cost panels move, the request traces connect). Correctness and operability are shown together. This is
the finished, deployed, monitored MedAssist.

**App capability added this video**: the production probe runner that scores the deployed ALB URL with
the inherited probe set and renders a scoreboard, watched live in Grafana.

**Module 8 is complete (main track)**: MedAssist is containerized, pushed to ECR, defined entirely as
Terraform (VPC, ECS cluster, task, service, ALB, Secrets Manager, least-privilege IAM, monitoring), live
behind a load balancer, monitored in Grafana, operable (update / rollback / documented teardown), and
now proven in production - scored and observed.

**Production take-homes**
- A manual prod probe is the seed of SYNTHETIC MONITORING. In production you schedule this same scripted
  run as a canary (for example AWS CloudWatch Synthetics: a script that runs on a schedule over HTTP or
  HTTPS, following the same routes a customer takes), so the deployment is checked for availability and
  latency continuously, even when there is no real traffic, and you discover issues before users do.
- Keep the probe set version-controlled and re-run it after EVERY deploy (and on every rollback), so a
  regression in the deployed stack cannot slip through. Wire a failing probe or a latency breach to the
  v9 alerts.
- Score against the DEPLOYED endpoint, not a local instance: the thing you ship is the thing you test,
  reached over the network exactly as a user reaches it. A passing local app and a passing deployment
  are different claims.
- For a medical product, "scored and observed" is the operability story regulators expect: you can show
  both that the deployed system answers correctly across capabilities and that its health is monitored
  with alerts. The refusal probe remains a safety control - the deployed MedAssist must still decline a
  diagnosis request.

**Next (Module 8 epilogue, The HIPAA-Ready MedAssist)**: the production stack already runs the APP
in-account on ECS; the epilogue brings the MODEL (Claude on Bedrock), RETRIEVAL (Bedrock Knowledge
Base), and the SPECIALIST classifier (SageMaker) in-account too via the swappable LiteLLM / `config`
layer, then closes the compliance story (KMS encryption at rest and in transit, least-privilege access,
an audit trail from the traces plus AWS logging, the business associate agreement). The SAME
`prod_probe.run_production_probes` against the same ALB URL is the parity check after that switch.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear: prove the DEPLOYED MedAssist by running the inherited
      probe set against the production ALB URL (scored) while watching the requests in Grafana
      (observed); closes the Module 8 deployment arc.
- [ ] sub_folders declared = [app, notebooks, slides]; all three present (app delta + concept notebook +
      before-side slide deck); no after/slides (slides are not filled in).
- [ ] App Delta states before/app contents (v10 deployed/monitored/operable app symbols) and the
      after/app additions by exact artifact name: NEW `medassist/deploy/prod_probe.py`
      (`resolve_prod_url`, `run_production_probes`, `production_scoreboard_markdown`, `PROD_URL_ENV`) and
      `tests/smoke/test_prod_probe.py`. Matches DoD V11.1 / V11.2 (note: DoD writes the row as
      `eval/probes.py (prod target)`; the built app realizes it as the `prod_probe.py` wrapper that
      reuses the inherited runner and leaves `eval/probes.py` unchanged - the plan follows the code).
- [ ] app_artifact_in (the deployed app symbols, esp. `probe_runner.run_probes_against`,
      `probe_runner.scoreboard_markdown`, the inherited `PROBES`, the `alb_dns_name` output) and
      app_artifact_out (`run_production_probes`, `production_scoreboard_markdown`, `resolve_prod_url`,
      `PROD_URL_ENV`) both stated.
- [ ] before/app == prior after/app continuity recorded: before/app of v11 == after/app of v10;
      app_artifact_in of v11 == app_artifact_out of v10 (the live, monitored, operable deployment).
- [ ] Colab setup runnable: Cell 2 install (gradio + gradio-client), Cell 3 imports + prod URL via
      getpass + gradio version print; neither is `# None`.
- [ ] Two concepts, each with all 4 beats. Concept A (score the deployed endpoint): Beat 1 Cells 4-5
      (problem + runnable naive single-visit check), Beat 2 Cell 6 (diagram), Beat 3 Cells 7-8 (isolated
      `# None` synthetic probe loop), Beat 4 shared into Concept B's app build. Concept B (scored AND
      observed): Beat 1 Cell 9, Beat 2 Cell 10 (diagram), Beat 3 Cells 11-12 (isolated `# None` resolver
      + scorer over a fake client), Beat 4 Cells 13-16 (app build `# None`: prod_probe.py, then run +
      render against the prod URL mocked).
- [ ] Every concept has a diagram placeholder: Cell 6 -> synthetic_probe_against_production,
      Cell 10 -> scored_and_observed_two_halves; the deck also references
      synthetic_monitoring_canary_loop (Slide 12).
- [ ] Diagram index has all three diagrams with slug + path + description; three `<!-- DIAGRAM: -->`
      placeholders exist (Cell 6 notebook, Cell 10 notebook, Slide 12 deck) mapping to indexed diagrams.
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 12, 14, 16, 18); after-fill references are in
      HTML comments, not leaked into the before cell. No `# YOUR CODE`, no tiers, no signature stubs.
- [ ] Setup/naive/stub cells that are meant to run are fully runnable (Cells 2, 3, 5, the FakeRemoteClient
      + demo_probes in Cell 8, the probe_runner stub in Cell 14), NOT `# None`.
- [ ] Beat 3 is an isolated demo (Cell 8 synthetic probe loop over a fake client; Cell 12 resolver +
      scorer over a fake client), no MedAssist dependency. Beat 4 advances MedAssist (Cells 14-16 add
      prod_probe.py and run it against the prod URL).
- [ ] Beat 4 references the prior app artifact by exact name: `probe_runner.run_probes_against` and
      `probe_runner.scoreboard_markdown` (the Module 7 runner), the inherited `PROBES`, and the ALB URL
      from the `alb_dns_name` terraform output via `MEDASSIST_PROD_URL` in Cells 13-16.
- [ ] Slides Outline present with ~13 slides; concept-first, problem felt before the fix; three diagrams
      referenced; the lazy single-visit pain, reuse-not-rebuild, and synthetic monitoring are slides.
- [ ] No new dataset/library this video; medical corpus referenced from assets/ only conceptually
      (reached inside the deployed app when it answers a probe on camera, not loaded here).
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM inside the inherited app; Gradio 6 + gradio-client
      for the remote-app client; AWS ECS/ALB/Grafana are the deploy target of Module 8 (Bedrock only in
      the epilogue); no model call and no live AWS call in the notebook.
- [ ] No branding: no external training-company names anywhere.
- [ ] Recording timing reasonable (~38 min, within 20-40).
- [ ] Wrap-up names the capability added (the production probe runner, scored + observed), closes
      Module 8 main track, and bridges to the Module 8 epilogue (same prod probe as the parity check
      after moving model/retrieval/specialists in-account).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators in
      authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch_Synthetics_Canaries.html -
   CloudWatch Synthetics canaries are configurable scripts that run on a schedule to monitor endpoints
   and APIs; they follow the same routes and perform the same actions as a customer, work over HTTP and
   HTTPS, check availability and latency, and let you discover issues before customers do. Grounds the
   framing of the prod probe as synthetic monitoring (scripted client against the deployed endpoint) and
   the take-home that the one-shot prod probe is the seed of a scheduled canary.
2. https://www.gradio.app/guides/getting-started-with-the-python-client - the Gradio Python client
   (gradio_client) makes any Gradio app usable as an API: instantiate a Client with the app URL (a
   deployed app or a Space) and call `client.predict(...)` (with `api_name` for a specific endpoint).
   Confirms the inherited probe_runner pattern `gradio_client.Client(base_url).predict(question,
   api_name="/chat")` works against a remote/deployed Gradio app at the ALB URL, and the Cell 2 install
   of gradio-client.
3. https://oneuptime.com/blog/post/how-to-implement-smoke-testing-strategies - smoke testing quickly
   verifies that a deployment works before running deeper tests, run against the deployed build; you do
   not need live external dependencies in the smoke layer (use mocks/simulated endpoints). Grounds the
   V11.2 smoke test that injects a fake network client so the prod probe runner is exercised with no
   live HTTP/cloud call.
4. https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch-Synthetics-canaries-dashboard.html -
   a Probe dashboard in CloudWatch / Network Synthetic Monitor shows the network health indicator and
   round-trip time for a probe; canaries integrate with Application Signals and X-Ray traces for
   drill-down. Grounds the OBSERVED half (the same probe requests appearing live in the Grafana /
   CloudWatch dashboard with latency and round-trip-time panels and connected traces).
5. https://grafana.com/docs/grafana-cloud/monitor-infrastructure/monitor-cloud-provider/aws/cloudwatch-metrics/metric-dashboards/aws-ecs-dashboard/ -
   Grafana provides preconfigured AWS/ECS dashboards over the CloudWatch metrics data source so ECS
   service latency, error rate, and resource/cost panels are viewed in one place. Grounds the v9 Grafana
   dashboard this video drives traffic onto (the latency / error rate / cost panels that move as the
   probes run).
6. https://thoughtworks.medium.com/how-to-evaluate-an-llm-system-a-guide-to-implementing-ai-evals - LLM
   evaluation splits into pre-deployment and PRODUCTION evaluations; the deployed system is validated by
   running an evaluation set against it after release and monitoring continuously. Grounds running the
   SAME inherited probe set against the production URL (not only a local instance) as the post-deploy
   correctness check, and re-running it after each deploy / as the epilogue parity check.
7. https://virtido.com/en/blog/llm-evaluation-in-production-testing-pipelines - production LLM testing
   answers "how do you know it still works once deployed" by exercising the deployed endpoint with a
   curated test set and watching the same traffic in monitoring, rather than trusting a single manual
   check. Grounds the felt-pain framing (one manual visit proves almost nothing) and the scored + observed
   combination as the finished-product check for the deployment.

