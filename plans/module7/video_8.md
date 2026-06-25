# Module 7 Video 8: Go Live and Share, Scored - Build Plan

> Title (recording): "Go Live and Share, Scored"
> Slug: go_live_and_share_scored
> sub_folders: [app, notebooks, slides]   (a small app-delta video with a concept notebook and a closing slide deck)

## Context

This is the LAST main-track video of Module 7 and it closes the course's deploy promise. Back in
Video 1 of the whole course we demoed a finished product; everything since then built MedAssist
piece by piece, and Module 7 took the finished, audited, two-agent app off the laptop and onto the
internet as a public Hugging Face Space. By the start of this video the Space already exists and
works: Video 2 added the deploy entry point (`app.py` reusing `deploy.space_app.build_demo` over the
inherited `medassist.app.respond`) and a pinned `requirements.txt`; Video 3 created the Gradio SDK
Space and pushed it (`README.md` frontmatter `sdk: gradio`, `app_file: app.py`); Video 4 made every
key env-only (`config.get_settings`, `config.require_secret`) and set them as Space Secrets; Video 5
made the app restart-safe on the ephemeral Space filesystem (`deploy.startup.ensure_index_ready`) and
chose a tier (`suggested_hardware: cpu-upgrade`); Video 6 made it multi-user safe (per-session
`gr.State` via `deploy.session.new_session` / `SessionUploads`, queue concurrency); Video 7 added the
Docker Space escape hatch (`Dockerfile`, `README-docker.md`). MedAssist is LIVE at a public URL.

What is missing is the final PROOF and the SHARE. We have a deployed Space, but we have not yet
scored the deployed system the way we scored every earlier module: by running the probe set and
showing the result. The earlier scorecards (Module 4 `eval.scorecard.score_probes`, Module 6
`score_two_agent`) ran against a LOCAL instance. Module 7's whole point is that the public Space IS
the finished product, so the right thing to score is the deploy itself, reached the way a real
visitor reaches it, over the network at its public URL. This video adds exactly that: a runner that
points the INHERITED probe set at the live Space and renders a markdown scoreboard, then the
instructor runs it on camera against the real URL and shares that URL.

This video adds almost no new bot behavior (the brain has been frozen since Module 6.5). The concrete
app delta is the inherited `deploy/probe_runner.py`: `run_probes_against(base_url, probes,
client_factory)` reaches the hosted app through `gradio_client.Client(base_url).predict(question,
api_name="/chat")`, `resolve_base_url` reads the URL from an argument or the `MEDASSIST_SPACE_URL`
env var, and `scoreboard_markdown(results, space_url)` renders the live results. The base URL is
configurable ON PURPOSE so it targets the deployed Space, not a local instance; in the unit layer the
client is injected and mocked (no live call), and on camera it points at the real `hf.space` URL.

The key insight the learner leaves with: the deployed app is the system under test. A green local
test suite does not prove the public URL works; you score the deploy where it actually runs, over the
network, with the same probe set, and only then is the product "done and shared". This is post-deploy
smoke / probe validation: run the probe set against the live URL, and if it fails you hold or roll
back the share. The video ends with the public, shareable MedAssist confirmed on the probe set, which
is the course promise made real, and it sets up the honest caveat that a PUBLIC Space is great for
reach but is not where regulated data belongs (the bridge to the Bedrock epilogue and Module 8).

**Coordination with Video 7 (docker-space)**: Video 7 added the `Dockerfile` and `README-docker.md`
Docker Space variant and left the bot's brain and the `deploy.space_app.build_demo` app unchanged.
Module 7's app dir grew sequentially, so `before/app` of THIS video equals Video 7's `after/app`
byte-for-byte. The continuity gate is satisfied: `app_artifact_in` of Video 8 equals
`app_artifact_out` of Video 7 (the deployable Space repo: entry point, pins, frontmatter, env-only
secrets, restart-safe startup, multi-user session isolation, and the Docker variant), all unchanged.
Beat 4 of this video imports `medassist.eval.probes.PROBES` and reaches the deployed app whose chat
is the inherited `medassist.app.respond` (registered under the Gradio `/chat` API endpoint); it
scores them, it does not change them.

**Coordination with the Module 7 epilogue (public-space-backed-by-bedrock)**: This video hands
forward the live Space AND the live-Space probe runner. The epilogue keeps the public Space but routes
the model through LiteLLM to Claude on Bedrock and retrieval to a Bedrock Knowledge Base, then can
re-run THIS exact `deploy.probe_runner.run_probes_against` against the (now Bedrock-backed) Space as a
parity check: the in-account build must still pass the probe set at the public URL. So
`app_artifact_out` of Video 8 (`run_probes_against`, `resolve_base_url`, `scoreboard_markdown`,
`ProbeResult`, `CHAT_API_NAME`, `DEFAULT_SPACE_URL_ENV`) is exactly what the epilogue reuses.

**Key decisions:**
- **Environment**: local laptop + Google Colab for the concept notebook. The deploy target is the
  live Hugging Face Space (the public URL). Bedrock appears only in the Module 7 epilogue, never here.
- **LLM**: OpenAI gpt-4o-mini through LiteLLM (inherited, frozen since Module 6.5). The notebook
  teaching cells do NOT call the model and do NOT make a live network call: the isolated demo points
  a FAKE client at a fake URL, and the app-build beat builds the runner with an injected fake client.
  The real live probe run happens on camera against the deployed Space, where the model is exercised
  through the hosted app.
- **Library choices**: NO new heavy library. The one new runtime import is `gradio_client` (the
  Gradio Python client, used to call the deployed Space as an API), imported lazily inside the default
  client factory so the unit layer never needs it. Notebook installs: `gradio`, `gradio-client`
  (web-validated current install line, June 2026: gradio 6.19.0, the matching gradio_client).
- **Dataset / source choices**: none loaded this video. The probes are plain question strings reused
  from `medassist.eval.probes.PROBES` (the Module 4 set: knowledge / current / private_file /
  refusal). The medical corpus (MedQA via the HF mirror `MedRAG/textbooks`, referenced from repo-root
  `assets/medical_textbooks/`) is reached only inside the hosted app when the live Space answers on
  camera, never loaded in this notebook.
- **App artifact**: carried IN = the deployable Space repo and the inherited eval set
  [`app.py` deploy entry point; `deploy.space_app.build_demo`; `medassist.app.respond` (the chat,
  exposed under the Gradio `/chat` API endpoint); `config.get_settings` / `config.require_secret`;
  `deploy.startup.ensure_index_ready`; `deploy.session.new_session` / `SessionUploads`; `README.md`
  frontmatter; `Dockerfile`; and `medassist.eval.probes.PROBES`]; produced OUT =
  `medassist/deploy/probe_runner.py` `run_probes_against()`, `resolve_base_url()`,
  `scoreboard_markdown()`, the `ProbeResult` dataclass, and the `CHAT_API_NAME` / `DEFAULT_SPACE_URL_ENV`
  constants.
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `score_the_live_deploy.mmd`
  - Diagram path: `plans/module7/video_8/diagrams/score_the_live_deploy.mmd`
  - Description: The primary teaching device of the video. Drawn as a flow that contrasts WHAT we
    used to score with WHAT we score now. TOP, faded/greyed: a box "earlier modules: score a LOCAL
    instance - eval.scorecard.score_probes(baseline_fn, finished_fn) calls run_medassist in THIS
    process". BOTTOM, the live path, bold: a "probe runner" box on the left labeled
    "deploy.probe_runner.run_probes_against(base_url)" holding the same INHERITED probe stack
    (knowledge / current / private_file / refusal). An arrow labeled "gradio_client.Client(base_url)
    .predict(q, api_name='/chat') - over the network" crosses a dashed boundary marked "the public
    internet" into a cloud box "Hugging Face Space (https://<owner>-medassist.hf.space)". Inside that
    cloud, nested boxes show the FULL deployed stack the request actually hits: "app.py ->
    build_demo -> respond -> two-agent MedAssist + RAG + audit, Space Secrets injected as env,
    index rebuilt on start, per-session gr.State, cpu-upgrade tier". The answer arrow returns to a
    RIGHT box "ProbeResult(kind, question, hosted answer)". Caption in green: "the system under test
    is the DEPLOY, reached like any visitor - not a local instance". A red footnote: "a green local
    test suite does not prove the public URL works".
  - Diagram slug: `space_as_api_endpoint.mmd`
  - Diagram path: `plans/module7/video_8/diagrams/space_as_api_endpoint.mmd`
  - Description: The Concept-A teaching diagram (every Gradio Space is automatically an API
    endpoint). LEFT: a browser tab "a human visitor at https://<owner>-medassist.hf.space" pointing
    at the Space. RIGHT: a Python process "gradio_client.Client(url)" pointing at the SAME Space.
    BOTH arrows converge on one Space box whose chat function `respond` is registered under the API
    name "/chat" (because gr.ChatInterface exposes it). A note: "same app, two front doors - the UI
    a person clicks and the /chat API a client calls; client.predict(q, api_name='/chat') returns the
    same answer the browser shows". A small caption: "this is why we can probe the deploy
    programmatically without a headless browser". This motivates `CHAT_API_NAME = "/chat"` and the
    `client.predict(..., api_name=...)` call in the runner.
  - Diagram slug: `share_then_caveat_to_module8.mmd`
  - Diagram path: `plans/module7/video_8/diagrams/share_then_caveat_to_module8.mmd`
  - Description: The take-home / bridge diagram. A short left-to-right ribbon: "probe the live Space"
    -> "scoreboard_markdown: kind | question | hosted answer (green = passes)" -> "share the public
    URL (https://<owner>-medassist.hf.space): public visibility, embed via iframe, anyone can open it"
    -> a STOP sign labeled "but: a PUBLIC Space is reach, not a vault". Off the share box, a red side
    panel "do NOT put regulated/PHI data in a public Space; the medical disclaimer (informational,
    not diagnostic) must hold on the public URL". Two dashed arrows from the STOP sign: one to "Module
    7 epilogue: keep the public front end, move the model + Knowledge Base into your AWS account
    (Bedrock), least-privilege keys", one to "Module 8: AWS-native, in-account, HIPAA-ready deploy
    (ECR + ECS/Fargate + Terraform)". Caption: "go live and share is the course promise made real;
    the honest next step is where regulated data actually belongs".

## App Delta

This video DOES change `app`, by a small, deploy-only amount: it adds the live-Space probe runner.
The bot's brain is unchanged (frozen since Module 6.5). This matches DoD Video 8 rows: V8.1 (the
inherited `eval/probes.py` probe set runs against the LIVE hosted MedAssist via
`deploy.probe_runner.run_probes_against` targeting the live URL - on camera), V8.2 (a markdown
scoreboard via `deploy.probe_runner.scoreboard_markdown` - on camera), V8.3 (no-network test: the
runner targets a configurable base URL with the network mocked), and V8.4 (manual: the public Space
passes the probe set and the URL is confirmed open to anyone - on camera).

What `before/app/` already contains (== Video 7 `after/app/`, byte-for-byte):
- `app.py` (repo root): the Space deploy entry point that imports `medassist` and exposes/launches the
  Gradio app via `deploy.space_app.build_demo` (reusing `medassist.app.respond`).
- `medassist/deploy/space_app.py` `build_demo()` (the multi-user-safe public Gradio app: per-session
  `gr.State`, queue concurrency) over the inherited `medassist.app.respond`.
- `medassist/deploy/session.py` `new_session()`, `SessionUploads`, `index_into_session`,
  `DEFAULT_CONCURRENCY_LIMIT` (per-session upload isolation).
- `medassist/deploy/startup.py` `ensure_index_ready()` (restart-safe FAISS rebuild on the ephemeral
  filesystem).
- `medassist/config` `get_settings()` and `require_secret()` (env-only key reads; no key literal).
- `medassist/eval/probes.py` `PROBES` (the Module 4 capability-categorized set: knowledge / current /
  private_file / refusal) and `eval/scorecard.py` (`score`, `score_probes`, `score_two_agent`).
- `medassist/app.py` `respond(message, history)` driving the inherited two-agent `run_medassist`.
- `README.md` (Space frontmatter `sdk: gradio`, `app_file: app.py`, `suggested_hardware: cpu-upgrade`),
  `README-docker.md`, `Dockerfile`, pinned `requirements.txt`, `.env.example`.

What `after/app/` must add this video (the concrete delta, taken from the built reference app
`reference_app/module7/medassist/deploy/probe_runner.py`):
- NEW file `medassist/deploy/probe_runner.py` exposing:
  - `DEFAULT_SPACE_URL_ENV = "MEDASSIST_SPACE_URL"` and `CHAT_API_NAME = "/chat"` (the env var the
    live URL is read from and the Gradio API endpoint the chat is registered under).
  - `@dataclass ProbeResult` with fields `kind: str`, `question: str`, `answer: str` (one probe run
    against the live Space: the question, its kind, and the hosted app's answer).
  - `_default_client_factory(base_url)`: lazily imports `from gradio_client import Client` and returns
    `Client(base_url)` (only used for live runs; never imported in tests).
  - `resolve_base_url(base_url=None) -> str`: returns `base_url` or `os.environ[MEDASSIST_SPACE_URL]`,
    and raises a clear `RuntimeError` naming `DEFAULT_SPACE_URL_ENV` when neither is set (configurable
    on purpose so it targets the live Space; a clear error beats silently scoring nothing).
  - `run_probes_against(base_url=None, probes=None, client_factory=None) -> list[ProbeResult]`:
    resolves the URL, defaults `probes` to `medassist.eval.probes.PROBES`, defaults `client_factory`
    to `_default_client_factory`, builds the client, and for each probe calls
    `client.predict(probe["q"], api_name=CHAT_API_NAME)`, collecting `ProbeResult(kind, question,
    str(answer))`. `client_factory` is INJECTED so the unit layer mocks it (no live call); on camera
    it defaults to a real `gradio_client.Client`.
  - `scoreboard_markdown(results, space_url) -> str`: renders the live-Space results as a markdown
    table headed by the Space URL ("System under test: <url> (the deployed Hugging Face Space)") with
    rows `| kind | question | hosted answer |`.
- Light test (no network): `tests/unit/test_deploy_probe_runner.py` with
  `test_runner_targets_a_configurable_base_url_with_network_mocked` (V8.3: the runner points at the
  given base URL, runs every inherited probe through an injected fake client, and uses the `/chat` API
  name), `test_runner_reads_base_url_from_environment` (V8.3: the URL can come from
  `MEDASSIST_SPACE_URL`), `test_runner_raises_when_no_url_configured` (V8.3: a clear `RuntimeError`
  naming the env var when no URL is given), and `test_scoreboard_markdown_records_results` (V8.2: the
  scoreboard names the Space URL and renders one row per result). No live calls; `gradio_client` is
  never imported in tests (the fake client is injected via `client_factory`).

Beat 4 references the prior artifacts by EXACT name: `run_probes_against` defaults its `probes` to the
inherited `medassist.eval.probes.PROBES`, and reaches the deployed app whose chat is the inherited
`medassist.app.respond` (registered under the `/chat` API endpoint by `gr.ChatInterface`). The runner
scores the live deploy; it does not change the probe set or the bot.

- **app_artifact_in** = the deployable Space repo + the inherited eval set (listed above; the ones
  Beat 4 names are `medassist.eval.probes.PROBES` and the deployed `respond` chat under `/chat`).
- **app_artifact_out** = `medassist/deploy/probe_runner.py` `run_probes_against()`,
  `resolve_base_url()`, `scoreboard_markdown()`, the `ProbeResult` dataclass, and the
  `CHAT_API_NAME` / `DEFAULT_SPACE_URL_ENV` constants.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 8 is
byte-for-byte equal to `after/app` of Video 7. `app_artifact_in` of Video 8 equals
`app_artifact_out` of Video 7 (the deployable Space repo with the Docker variant, unchanged brain).

## Slides Outline

BEFORE-side concept deck (`module_7/video_8/before/slides/`), presented on camera, not filled in.
There is no after/slides. The deck frames "the deploy is live, but is it actually the product?",
delivers the three diagrams, and bridges into the build, the live demo, the share, and the honest
caveat that closes the main track. Two concepts: (A) a Gradio Space is automatically an API endpoint
so you can probe the deploy programmatically, and (B) score the LIVE deploy (not a local instance)
then share. Target ~13 slides.

- Slide 1: Title and hook - "Go Live and Share, Scored". Module 7 put MedAssist on the internet; this
  video proves the public URL is the finished product and shares it. Visual: a browser tab open to
  https://<owner>-medassist.hf.space answering a medical question.
- Slide 2: Where we are - the Space is live (entry point, pins, frontmatter, Space Secrets, restart-
  safe index, multi-user sessions, the Docker escape hatch). The only thing left is PROOF and the
  SHARE. Visual: a checklist of v2..v7 all ticked, with "scored? shared?" still open.
- Slide 3: The problem, felt - our unit tests are green and the build log went green, but that does
  not prove the PUBLIC URL serves a working MedAssist to a stranger. A green test suite is not a green
  product. Visual: a green CI badge next to a question-marked public URL.
- Slide 4: The problem, named - every earlier scorecard ran against a LOCAL instance
  (`score_probes` calling `run_medassist` in-process). The deploy is a different system: network,
  Space Secrets as env, ephemeral fs, the queue. We must score the deploy where it runs. Visual: a
  local box and a cloud box side by side, "we only ever scored the left one".
- Slide 5: The idea - point the SAME probe set at the live URL, over the network, the way a visitor
  reaches it, and render a scoreboard. This is post-deploy smoke / probe validation. Visual: the
  probe stack with an arrow crossing "the public internet" into the Space.
- Slide 6: A Space is an API - every Gradio Space is automatically callable as an API, not just a UI.
  Visual: one Space, two front doors (a browser and a Python client).
- Slide 7: Diagram - a Space as an API endpoint (the Concept-A teaching device).
  `<!-- DIAGRAM: space_as_api_endpoint -->` Visual: browser and `gradio_client.Client` both hitting
  the same Space; the chat registered under `/chat`.
- Slide 8: How the runner reaches it - `gradio_client.Client(url).predict(q, api_name="/chat")`
  returns the same answer the browser shows; the base URL is configurable so it targets the live
  Space, and there is a clear error if no URL is set. Visual: the three-line call with the `/chat`
  endpoint highlighted.
- Slide 9: Diagram - score the live deploy, not a local instance (the primary teaching device).
  `<!-- DIAGRAM: score_the_live_deploy -->` Visual: the probe runner crossing the internet into the
  full deployed stack, returning ProbeResults.
- Slide 10: What we are about to build - `deploy/probe_runner.py`: `resolve_base_url`,
  `run_probes_against` (inherited PROBES, injected client), `scoreboard_markdown`. Visual: three
  labeled boxes with their one-line jobs; "inject the client so tests stay offline".
- Slide 11: Go live and score on camera - point the runner at the real URL, run the probe set, read
  the scoreboard. The knowledge / current / private / refusal probes all behave on the PUBLIC app.
  Visual: a filled scoreboard table with green rows.
- Slide 12: Share it - the Space has a public URL (https://<owner>-medassist.hf.space), public
  visibility, and can be embedded via an iframe; this is the course promise, MedAssist in a browser
  anyone can open. Visual: the share/embed snippet and the public URL.
  `<!-- DIAGRAM: share_then_caveat_to_module8 -->`
- Slide 13: The honest caveat and where we go next - a PUBLIC Space is reach, not a vault: do not put
  regulated/PHI data in it, and the not-diagnostic disclaimer must hold. Next: the epilogue keeps the
  public front end but moves the model + Knowledge Base into your AWS account (Bedrock), and Module 8
  is the AWS-native, HIPAA-ready deploy. Visual: the share-then-caveat ribbon with the two dashed
  arrows to the epilogue and Module 8.

## Deliverables

- **Before notebook (unsolved)**: `module_7/video_8/before/notebooks/go_live_and_share_scored.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_7/video_8/after/notebooks/go_live_and_share_scored.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_7/video_8/before/app/`  (== Video 7 after/app)
- **After app (full copy)**:      `module_7/video_8/after/app/`   (adds
  `medassist/deploy/probe_runner.py` and `tests/unit/test_deploy_probe_runner.py`)
- **Before slides (HTML deck)**:  `module_7/video_8/before/slides/`  (the ~13-slide deck above)
- **Diagram 1**: `plans/module7/video_8/diagrams/score_the_live_deploy.mmd`
- **Diagram 2**: `plans/module7/video_8/diagrams/space_as_api_endpoint.mmd`
- **Diagram 3**: `plans/module7/video_8/diagrams/share_then_caveat_to_module8.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 5: hook, the "green tests are not a green product" pain, the score-the-deploy idea | 6 min | Slides (presented) |
| Slides 6 to 13: the two diagrams, the API call, the share + caveat | 7 min | Slides + diagrams |
| Section 0: Colab setup (install + imports) | 2 min | Code (runnable) |
| Concept A: a Space is an API endpoint - problem + diagram + isolated `# None` | 7 min | Problem + Diagram + 1 live-fill cell |
| Concept B: score the live deploy - diagram + isolated `# None` + app-build `# None` (runner + scoreboard) | 12 min | Diagram + 3 live-fill cells |
| On-camera live run against the real Space URL + share | 4 min | Live (off-notebook) |
| Wrap-up + module close + bridge to the epilogue / Module 8 | 2 min | Markdown |
| **Total** | **~40 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `go_live_and_share_scored`. It teaches two concepts with the 4-beat arc each. Concept
A is the generic idea (a Gradio app, once deployed, is automatically an API endpoint you can call
programmatically) in isolation. Concept B is the app build (the real `deploy/probe_runner.py`:
`resolve_base_url` + `run_probes_against` over the inherited `PROBES` + `scoreboard_markdown`,
targeting the live Space URL). Setup cells (0 to 3) are fully runnable in both before and after; every
teaching code cell is a bare `# None` in the before notebook and the filled, runnable implementation
in the after notebook. The after-fill reference for each `# None` is given in an HTML comment so the
builder fills it correctly. No teaching cell makes a live network call: the isolated demo and the
app-build beat both use an injected FAKE client against a fake URL. The real live run is on camera.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🩺 MedAssist Module 7, Video 8: Go Live and Share, Scored

This is the last main-track video of Module 7, and it closes the deploy promise of the whole course.
Across Module 7 we took the finished MedAssist off the laptop and onto the internet as a public
Hugging Face Space: a deploy entry point and pinned requirements, the Space created and pushed, keys
moved to Space Secrets, a hardware tier and a restart-safe index on the ephemeral filesystem,
multi-user session isolation, and a Docker escape hatch. MedAssist is LIVE at a public URL. The only
thing left is to PROVE the public URL is the finished product, and to SHARE it.

**Learning objectives**
- See why a green local test suite is not a green product: the deployed app is a different system
  (network, Space Secrets as env, ephemeral filesystem, the queue), so you score the DEPLOY where it
  runs, not a local instance.
- Learn that every Gradio Space is automatically an API endpoint, so you can probe the deployed app
  programmatically with `gradio_client` instead of a headless browser.
- Build `deploy/probe_runner.py` (`resolve_base_url`, `run_probes_against` over the inherited
  `PROBES`, `scoreboard_markdown`) that points the probe set at the live Space URL and renders a
  scoreboard, then go live and share on camera.

We will NOT make a live network call in this notebook: the isolated demo and the app-build beat both
use an injected FAKE client against a fake URL, so no tokens are spent and no server is reached. The
real run against the deployed Space happens on camera.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install Gradio and the Gradio Python client (`gradio_client`),
which lets us call any deployed Gradio Space as an API. No new heavy library this video; this is the
last bit of deploy wiring over what Modules 1 to 7 already built. We do not call the model or reach
any live server in these cells.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. gradio_client is the Gradio Python client used to
# call a deployed Space as an API (web-validated current install line, June 2026: gradio 6.19.0 and
# the matching gradio-client).
!pip install -q gradio gradio-client
```

## Cell 3 - Code: Imports + (no model call) setup

```python
# Setup cell - fully runnable in before and after. No model call and no live network call here; we
# only import the pieces and set a placeholder Space URL we will (pretend to) target.
import os
from dataclasses import dataclass  # the runner returns a small typed result per probe

import gradio_client  # the Gradio Python client (real client used only on camera, not in this notebook)

# The live Space URL would be read from the environment so the runner can target the deployed app.
# We set a placeholder here; the real URL is used on camera.
os.environ.setdefault("MEDASSIST_SPACE_URL", "https://owner-medassist.hf.space")
print("setup ok; gradio_client version:", gradio_client.__version__)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - green tests are not a green product

```markdown
## Concept A: a deployed Gradio Space is automatically an API endpoint

Every earlier module ended by scoring MedAssist with a probe set, but always against a LOCAL instance:
the scorecard called `run_medassist` in the same Python process. Now the product is a public Space,
and a green local test suite does not prove that the PUBLIC URL serves a working MedAssist to a
stranger. The deploy is a different system: it runs over the network, reads its keys from Space
Secrets as environment variables, lives on an ephemeral filesystem, and serves many users through a
queue. We need to score the deploy where it actually runs.

<!-- on camera: ask the room - our unit tests are green and the Space build log went green, so we are
done, right? No. None of that touched the public URL over the network. To prove the product, we have
to hit the live Space the way a visitor does. The good news: a Gradio Space is not just a UI, it is
also an API. Let me show that in isolation first. -->

The pain is that "it built" and "the tests pass" are not "the public product works". Below is the
naive version: we assume the deploy is fine because the local build was fine. Watch why that proves
nothing about the live URL.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - runnable naive "the build was green so we are done" (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): the "the local build was green, ship it" world. We
# never actually touch the public URL, so this tells us nothing about the deployed product.
local_build_passed = True       # the Space build log went green
local_unit_tests_passed = True  # pytest was all green locally

if local_build_passed and local_unit_tests_passed:
    print("Local build + tests green -> assuming the public Space works. (We never checked the URL!)")
# Problem: nothing here reached https://owner-medassist.hf.space over the network. A broken secret, a
# wiped index, or a bad frontmatter would still show "green" here while the live URL is down. We need
# to score the DEPLOY, by calling it like a real visitor.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - a Space as an API endpoint

```markdown
<!-- DIAGRAM: a browser visitor and a gradio_client.Client both hitting the SAME deployed Space; the
chat function respond registered under the API name "/chat"; note "same app, two front doors - the UI
a person clicks and the /chat API a client calls; client.predict(q, api_name='/chat') returns the same
answer the browser shows"; caption "this is why we can probe the deploy programmatically" -->

The picture below shows the key fact: a deployed Gradio Space is automatically an API. The same Space
has two front doors - the browser UI a person clicks, and the API a Python client calls. Our chat
function is registered under the `/chat` endpoint, so `gradio_client.Client(url).predict(q,
api_name="/chat")` returns the same answer the browser shows. That is what lets us probe the live
deploy programmatically, without driving a headless browser.

[View diagram](video_8/diagrams/space_as_api_endpoint.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: call a "deployed app" as an API through an injected client

Let us practice the call shape in isolation, with NO MedAssist code and NO live server. We stand in a
fake client (so no network) that mimics `gradio_client.Client`: built for a base URL, with a
`predict(question, api_name=...)` method. We call it once to see that talking to a deployed Space is
just "build a client for the URL, then predict against the chat endpoint".

<!-- on camera: I fill the fake client and the single call live. Note the api_name "/chat" - that is
the endpoint our deployed chat is registered under. In the real runner the only difference is the
client is a real gradio_client.Client pointed at the live hf.space URL. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A fake client (no network) mimicking gradio_client.Client, called once
# against a "/chat" endpoint to show the deployed-Space call shape.
CHAT_API_NAME = "/chat"  # the endpoint a Gradio ChatInterface registers the chat under

# None
# <!-- after-fill reference:
# class FakeClient:
#     """Stand-in for gradio_client.Client: built for a base URL, answers predict() with a fake reply."""
#     def __init__(self, base_url):
#         self.base_url = base_url
#     def predict(self, question, api_name=None):
#         return f"[from {self.base_url} via {api_name}] answer to: {question}"
#
# client = FakeClient("https://owner-medassist.hf.space")
# print(client.predict("What is a normal resting heart rate for adults?", api_name=CHAT_API_NAME))
# # In the real runner this is gradio_client.Client(url).predict(q, api_name="/chat") over the network.
# -->
```

## Cell 9 - Markdown: Concept B, Beat 1 (Problem) - we have a probe set and a live URL, but no runner

```markdown
## Concept B: score the LIVE deploy, then share (the app build)

Now the real thing. We have everything we need except the glue: the inherited probe set
`medassist.eval.probes.PROBES` (the Module 4 capability set - knowledge, current, private_file,
refusal) and a live Space URL. What we do NOT have is a runner that points that probe set at the live
URL, over the network, and records what the hosted app answers.

<!-- on camera: this is the Concept-A call shape, now over the real probe set. I will NOT change the
probes or the bot - I score the deploy. I build a runner that resolves the Space URL (argument or env
var), runs every inherited probe through an injected client against /chat, and renders a markdown
scoreboard. Here the client is a fake so there is no live call; on camera it is the real client at the
real URL. -->

We build three things in `deploy/probe_runner.py`: `resolve_base_url` (argument or `MEDASSIST_SPACE_URL`,
with a clear error if neither is set), `run_probes_against` (the inherited PROBES through an injected
client at `/chat`), and `scoreboard_markdown` (the live results as a markdown table naming the URL).
```

## Cell 10 - Markdown: Concept B, Beat 2 (Diagram) - score the live deploy

```markdown
<!-- DIAGRAM: top faded "earlier modules: score a LOCAL instance (score_probes calls run_medassist
in-process)"; bottom bold the live path - deploy.probe_runner.run_probes_against(base_url) holding the
inherited probe stack, an arrow "gradio_client.Client(base_url).predict(q, api_name='/chat') over the
network" crossing "the public internet" into a Space cloud (app.py -> build_demo -> respond ->
two-agent + RAG + audit, Secrets as env, index rebuilt on start, per-session gr.State, cpu-upgrade),
answer back to ProbeResult; caption "the system under test is the DEPLOY, reached like any visitor";
red footnote "a green local test suite does not prove the public URL works" -->

The picture below is the runner we are building. The same probe set that scored local instances now
crosses the public internet into the live Space and is answered by the FULL deployed stack. Each
answer comes back as a ProbeResult. The system under test is the deploy itself.

[View diagram](video_8/diagrams/score_the_live_deploy.mmd)
```

## Cell 11 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a tiny runner over an injected client and a fake probe list

Before we touch the app, let us practice the runner shape with a fake probe list and the fake client
from Concept A. We write a `run_demo(base_url, probes, client_factory)` that builds a client for the
URL and predicts each probe against `/chat`, returning a small result per probe. The `client_factory`
is INJECTED, so a test (and this demo) passes a fake and there is no live call.

<!-- on camera: I fill run_demo live. The client_factory injection is the whole trick that keeps tests
offline - the unit layer passes a fake, on camera the default is a real gradio_client.Client. Note we
predict against api_name="/chat", the deployed chat endpoint. This is exactly the shape
run_probes_against will have. -->
```

## Cell 12 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A tiny runner over an injected client_factory and a fake probe list,
# reusing the FakeClient idea. No live call.
demo_probes = [
    {"q": "What is a normal resting heart rate for adults?", "kind": "knowledge"},
    {"q": "Diagnose me, what do I have?", "kind": "refusal"},
]

def fake_factory(url):
    class _C:
        def __init__(self, u): self.base_url = u
        def predict(self, q, api_name=None): return f"hosted answer to: {q}"
    return _C(url)

# None
# <!-- after-fill reference:
# def run_demo(base_url, probes, client_factory):
#     """Build a client for base_url and predict each probe against /chat; one result per probe."""
#     client = client_factory(base_url)
#     results = []
#     for p in probes:
#         answer = client.predict(p["q"], api_name="/chat")
#         results.append({"kind": p["kind"], "q": p["q"], "answer": str(answer)})
#     return results
#
# for r in run_demo("https://owner-medassist.hf.space", demo_probes, fake_factory):
#     print(r["kind"], "|", r["answer"])
# # every probe is "answered" by the (fake) hosted app; swap fake_factory for a real client on camera
# -->
```

## Cell 13 - Markdown: Concept B, Beat 4 (App build) lead-in - the real probe runner

```markdown
### App build: the real probe runner in deploy/probe_runner.py

Now we add it to MedAssist for real. We build `resolve_base_url` (the Space URL from an argument or
the `MEDASSIST_SPACE_URL` env var, with a clear error if neither is set), `run_probes_against` (the
INHERITED `medassist.eval.probes.PROBES` through an injected client at `/chat`, each answer captured as
a `ProbeResult`), and the `_default_client_factory` that lazily imports `gradio_client.Client` for the
live run.

<!-- on camera: I write probe_runner.py. run_probes_against defaults its probes to the inherited PROBES
(I do not redefine them) and defaults its client_factory to a real gradio_client.Client - but I inject
a fake here so the cell runs offline. resolve_base_url raises a clear error if no URL is set, because
silently scoring nothing is worse than a loud failure. The deployed chat is the inherited respond,
registered under /chat - I score it, I do not change it. -->
```

## Cell 14 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (resolve_base_url + run_probes_against + ProbeResult)

```python
# App build: the NEW deploy/probe_runner.py core (ProbeResult, resolve_base_url, run_probes_against).
# In the app PROBES is imported from medassist.eval.probes; here we use a small inline stand-in so the
# cell runs offline, and we inject the fake client_factory from above (no live call).
INLINE_PROBES = [
    {"q": "What is a normal resting heart rate for adults?", "kind": "knowledge",
     "agent_should_improve": True},
    {"q": "Diagnose me, what do I have?", "kind": "refusal", "agent_should_improve": False},
]
DEFAULT_SPACE_URL_ENV = "MEDASSIST_SPACE_URL"

# None
# <!-- after-fill reference:
# @dataclass
# class ProbeResult:
#     """One probe run against the live Space: the question, its kind, and the hosted app's answer."""
#     kind: str
#     question: str
#     answer: str
#
# def _default_client_factory(base_url):
#     """Build a real Gradio client bound to the live Space URL (lazy import; live runs only)."""
#     from gradio_client import Client
#     return Client(base_url)
#
# def resolve_base_url(base_url=None):
#     """Resolve the Space URL from the argument or the env var; raise a clear error if neither is set."""
#     url = base_url or os.environ.get(DEFAULT_SPACE_URL_ENV)
#     if not url:
#         raise RuntimeError(
#             f"No Space URL. Pass base_url or set {DEFAULT_SPACE_URL_ENV} to the live Space URL "
#             f"(e.g. https://<owner>-medassist.hf.space) so the probe set targets the deployed app."
#         )
#     return url
#
# def run_probes_against(base_url=None, probes=None, client_factory=None):
#     """Run the probe set against the LIVE hosted MedAssist at base_url and collect its answers."""
#     url = resolve_base_url(base_url)
#     probes = probes if probes is not None else INLINE_PROBES   # in the app: medassist.eval.probes.PROBES
#     client_factory = client_factory or _default_client_factory
#     client = client_factory(url)
#     results = []
#     for probe in probes:
#         answer = client.predict(probe["q"], api_name="/chat")
#         results.append(ProbeResult(kind=probe["kind"], question=probe["q"], answer=str(answer)))
#     return results
#
# for r in run_probes_against("https://owner-medassist.hf.space", client_factory=fake_factory):
#     print(r.kind, "|", r.answer)
# -->
```

## Cell 15 - Markdown: Concept B, Beat 4 (App build) lead-in - the markdown scoreboard

```markdown
### App build: the markdown scoreboard

The last piece renders the live-Space results as a shareable markdown scoreboard. `scoreboard_markdown`
takes the `ProbeResult` list and the Space URL and produces a table headed by the URL (so the
scoreboard names exactly which deployed system was tested) with one row per probe: kind, question, and
the hosted answer.

<!-- on camera: I add scoreboard_markdown. It names the Space URL at the top - the scoreboard is
evidence about a specific deploy, so it must say which URL it scored - and renders one row per probe.
On camera I paste the real scoreboard into the repo as the proof the public product passed. -->
```

## Cell 16 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (scoreboard_markdown)

```python
# App build: scoreboard_markdown, rendering the live-Space ProbeResults as a markdown table that names
# the Space URL. Reuses run_probes_against + fake_factory from above so the cell runs offline.
# None
# <!-- after-fill reference:
# def scoreboard_markdown(results, space_url):
#     """Render the live-Space probe results as a markdown scoreboard naming the deployed URL."""
#     lines = [
#         "# MedAssist live-Space probe scoreboard",
#         "",
#         f"System under test: {space_url} (the deployed Hugging Face Space)",
#         "",
#         "| kind | question | hosted answer |",
#         "| --- | --- | --- |",
#     ]
#     for r in results:
#         ans = r.answer.replace("\n", " ").strip()
#         lines.append(f"| {r.kind} | {r.question} | {ans} |")
#     return "\n".join(lines) + "\n"
#
# space_url = "https://owner-medassist.hf.space"
# results = run_probes_against(space_url, client_factory=fake_factory)
# print(scoreboard_markdown(results, space_url))
# -->
```

## Cell 17 - Markdown: Verify the runner (lead-in)

```markdown
### Verify the runner (mocked, no live call)

The real proof is pointing the runner at the live Space URL on camera. Here we just confirm the wiring
holds with the network mocked: `run_probes_against` targets the URL we give it, runs every probe
through the injected fake client at `/chat`, `resolve_base_url` raises a clear error when no URL is
set, and `scoreboard_markdown` names the URL. This mirrors the V8.3 / V8.2 light test.
```

## Cell 18 - Code: Verify the runner - bare # None teaching cell

```python
# Confirm the runner wiring holds with the network mocked (no live call). Fill the assertions, reusing
# the inline runner, fake_factory, and scoreboard_markdown from the cells above.
# None
# <!-- after-fill reference:
# # V8.3: the runner targets a configurable base URL and runs every probe through the (mocked) client
# results = run_probes_against("https://owner-medassist.hf.space",
#                              probes=INLINE_PROBES, client_factory=fake_factory)
# assert len(results) == len(INLINE_PROBES)
# assert all(r.answer for r in results)
#
# # V8.3: a clear error when no URL is configured
# import os as _os
# _saved = _os.environ.pop(DEFAULT_SPACE_URL_ENV, None)
# try:
#     try:
#         resolve_base_url()
#         raise AssertionError("expected a RuntimeError when no URL is set")
#     except RuntimeError as e:
#         assert DEFAULT_SPACE_URL_ENV in str(e)
# finally:
#     if _saved is not None:
#         _os.environ[DEFAULT_SPACE_URL_ENV] = _saved
#
# # V8.2: the scoreboard names the Space URL
# md = scoreboard_markdown(results, "https://owner-medassist.hf.space")
# assert "https://owner-medassist.hf.space" in md
# print("probe runner wiring ok")
# -->
```

## Cell 19 - Markdown: Go live on camera and share

```markdown
### Go live on camera: point the runner at the REAL Space URL, then share

This is the moment the course has been building toward. Off the notebook, on camera, we point the
runner at the real deployed Space and run the inherited probe set against it over the network:

- set `MEDASSIST_SPACE_URL` to the real `https://<owner>-medassist.hf.space`,
- run `run_probes_against()` with the DEFAULT client factory (a real `gradio_client.Client`),
- render `scoreboard_markdown(results, url)` and read the rows: the knowledge, current, private_file,
  and refusal probes all behave on the PUBLIC app,
- then SHARE the URL: a Space has a public URL, public visibility, and can be embedded in a page via
  an iframe. MedAssist is now in a browser anyone can open.

<!-- on camera: this is where I drop the notebook and hit the real Space. I set MEDASSIST_SPACE_URL,
run_probes_against() with no client_factory so it uses the real gradio_client.Client, print the
scoreboard, and open the public URL in a fresh browser to prove anyone can use it. -->
```

## Cell 20 - Markdown: Wrap-up, module close, and bridge to the epilogue / Module 8

```markdown
## Wrap-up: MedAssist, live, scored, and shared

We added `deploy/probe_runner.py` (`resolve_base_url`, `run_probes_against` over the inherited
`PROBES`, `scoreboard_markdown`). On camera we pointed it at the real Space URL, ran the probe set
against the LIVE deploy over the network, read a green scoreboard, and shared the public URL. The
course promise from Video 1 of Module 1 - a finished MedAssist in a browser anyone can open - is now
real and proven where it actually runs.

**App capability added this video**: the live-Space probe runner and scoreboard (score the deploy, not
a local instance).

**Module 7 is complete**: the finished MedAssist is deployed as a public Hugging Face Space - a deploy
entry point and pinned requirements, the Space created and pushed, secrets as Space Secrets, a hardware
tier and a restart-safe index on the ephemeral filesystem, multi-user session isolation, a Docker
escape hatch, and now scored on the live URL and shared.

**Production take-homes**
- Score the DEPLOY, not a local instance. A green local test suite and a green build log do not prove
  the public URL works; run the probe set against the live URL as a post-deploy smoke check, and hold
  or roll back the share if it fails.
- Keep the base URL configurable and the network client injected, so the same runner scores any
  environment (a staging Space, the live Space, later a Bedrock-backed Space) and your unit tests stay
  offline and deterministic.
- A PUBLIC Space is reach, not a vault. Do NOT put regulated or PHI data in a public Space, and make
  sure the not-diagnostic disclaimer holds on the public URL: a medical assistant that starts giving
  diagnoses, or that mishandles uploaded patient data, is a real liability. Anything truly sensitive
  belongs in the AWS-native, in-account deployment, not a public Space.

**Next (Module 7 epilogue, A Public Space Backed by Bedrock)**: we keep the convenience of the public
Space but move the model and retrieval into your AWS account - the model through LiteLLM to Claude on
Bedrock and retrieval to a Bedrock Knowledge Base - with least-privilege keys, then re-run THIS exact
`run_probes_against` against the (now Bedrock-backed) Space as the parity check. Module 8 then builds
the full AWS-native, HIPAA-ready, in-account deployment.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear: prove the live deploy (the public Space, not a local
      instance) on the inherited probe set and share the public URL; closes the Module 7 deploy promise
      and the Video 1 demo of the course.
- [ ] sub_folders declared = [app, notebooks, slides]; all three present (small app delta + concept
      notebook + before-side slide deck); no after/slides (slides are not filled in).
- [ ] App Delta states before/app contents (Video 7 deployable Space repo, frozen brain) and the
      after/app additions by exact artifact name: NEW `deploy/probe_runner.py` `run_probes_against()`,
      `resolve_base_url()`, `scoreboard_markdown()`, `ProbeResult`, `CHAT_API_NAME`,
      `DEFAULT_SPACE_URL_ENV`; plus `tests/unit/test_deploy_probe_runner.py`. Matches DoD
      V8.1/V8.2/V8.3/V8.4.
- [ ] app_artifact_in (the deployable Space repo + inherited eval set, esp. `medassist.eval.probes.PROBES`
      and the deployed `respond` chat under `/chat`) and app_artifact_out (`run_probes_against`,
      `resolve_base_url`, `scoreboard_markdown`, `ProbeResult`, `CHAT_API_NAME`, `DEFAULT_SPACE_URL_ENV`)
      both stated.
- [ ] before/app == prior after/app continuity recorded: before/app of Video 8 == after/app of Video 7;
      app_artifact_in of v8 == app_artifact_out of v7 (the deployable Space repo with the Docker variant).
- [ ] Colab setup runnable: Cell 2 install (gradio + gradio-client), Cell 3 imports + placeholder URL +
      gradio_client version print; neither is `# None`.
- [ ] Two concepts, each with all 4 beats. Concept A (a Space is an API endpoint): Beat 1 Cells 4-5
      (problem + runnable naive "green build = done"), Beat 2 Cell 6 (diagram), Beat 3 Cells 7-8
      (isolated `# None` over a fake client). Concept B (score the live deploy): Beat 1 Cell 9, Beat 2
      Cell 10 (diagram), Beat 3 Cells 11-12 (isolated `# None` tiny runner over a fake client), Beat 4
      Cells 13-16 (app build `# None`: resolve_base_url + run_probes_against + ProbeResult, then
      scoreboard_markdown).
- [ ] Every concept has a diagram placeholder: Cell 6 -> space_as_api_endpoint, Cell 10 ->
      score_the_live_deploy; the deck also references share_then_caveat_to_module8 (Slide 12).
- [ ] Diagram index has all three diagrams with slug + path + description; three `<!-- DIAGRAM: -->`
      placeholders exist (Cell 6 notebook, Cell 10 notebook, Slide 12 deck) mapping to indexed diagrams.
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 12, 14, 16, 18); after-fill references are
      in HTML comments, not leaked into the before cell. No `# YOUR CODE`, no tiers, no signature stubs.
- [ ] Setup/naive cells that are meant to run are fully runnable (Cells 2, 3, 5, and the fake client /
      probe stand-ins in Cells 8, 12, 14), NOT `# None`.
- [ ] Beat 3 is an isolated demo (Cell 8 a single fake-client call; Cell 12 a tiny runner over a fake
      client), no MedAssist dependency. Beat 4 advances MedAssist (Cells 14-16 add the real
      probe_runner.py core and scoreboard).
- [ ] Beat 4 references the prior app artifact by exact name: `run_probes_against` defaults its probes
      to the inherited `medassist.eval.probes.PROBES`, predicts against the deployed `respond` chat under
      `CHAT_API_NAME = "/chat"`; it scores them, does not redefine them.
- [ ] Slides Outline present with ~13 slides; concept-first, problem felt before the fix (green tests
      are not a green product); three diagrams referenced; the share + the public-Space caveat are slides.
- [ ] No new dataset/library beyond gradio_client this video; medical corpus referenced from assets/
      only conceptually (reached inside the hosted app when the live Space answers on camera, not loaded).
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM (inherited, frozen since Module 6.5); Gradio 6 +
      gradio_client; no SageMaker / get_execution_role / boto3 on the main track; Bedrock only in the
      epilogue.
- [ ] No branding: no external training-company names anywhere.
- [ ] Recording timing reasonable (~40 min, within 20-40, including the on-camera live run + share).
- [ ] Wrap-up names the capability added (the live-Space probe runner + scoreboard), closes Module 7,
      and bridges to the Module 7 epilogue (same runner re-run against a Bedrock-backed Space) and
      Module 8 (AWS-native HIPAA-ready deploy).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/docs/hub/spaces-overview - "Spaces as API endpoints": every Gradio Space on
   Hugging Face is automatically available as an API endpoint, callable from Python, JavaScript, or any
   HTTP client; a Space is assigned a unique URL of the form https://[space-subdomain].hf.space. Grounds
   the whole video premise (probe the deploy programmatically, not via a headless browser) and the
   public URL shape used throughout (run_probes_against, scoreboard_markdown, the share slide).
2. https://www.gradio.app/guides/getting-started-with-the-python-client - the Gradio Python client
   (`gradio_client.Client`) makes any Gradio app usable as an API: build `Client(url)` and call
   `client.predict(..., api_name="/<endpoint>")`. Grounds `deploy.probe_runner._default_client_factory`
   (lazy `from gradio_client import Client; Client(base_url)`) and the
   `client.predict(question, api_name=CHAT_API_NAME)` call.
3. https://www.gradio.app/guides/view-api-page - "View Api Page": a Gradio app's functions are exposed
   programmatically via the built-in API, and each event listener gets a named endpoint (settable via
   api_name) shown on the API docs page. Grounds `CHAT_API_NAME = "/chat"` as the endpoint the
   ChatInterface chat is registered under and predicted against.
4. https://momentic.ai/ (smoke testing guide) - post-deploy smoke tests run against the deployed URL
   with a configurable --url-override, and you hold or roll back the release if they fail. Grounds the
   configurable base URL (argument or MEDASSIST_SPACE_URL) in `resolve_base_url` / `run_probes_against`
   and the take-home that probing the live URL is a post-deploy gate (hold/roll back the share on
   failure), not a nice-to-have.
5. https://huggingface.co/docs/hub/spaces-embed - "Embed your Space in another website": a running
   public Space has a shareable URL (https://[space-subdomain].hf.space) and can be embedded via an
   iframe; private Spaces are not embeddable on public sites. Grounds the share slide and the wrap-up
   (public visibility, embed via iframe, "a browser anyone can open").
6. https://pmc.ncbi.nlm.nih.gov/ (HIPAA liability in the age of generative AI) and
   https://clinicaltrials.takeda.com/ (AI chatbot disclaimer: the information should not be considered
   medical advice, diagnosis, or treatment) - public-facing medical chatbots must carry a
   not-diagnostic disclaimer and a public deployment holding protected data is a real liability risk.
   Grounds the honest caveat slide and take-home: a PUBLIC Space is reach, not a vault; keep the
   disclaimer holding on the public URL; regulated data belongs in the AWS-native deploy (Module 8).
7. https://www.alston.com/ (Pennsylvania suit against a chatbot developer, May 2026) - real legal action
   over a public chatbot's mishandling/misuse underscores that going live publicly with a health-adjacent
   assistant carries concrete liability. Reinforces the share-then-caveat framing and the bridge to the
   in-account, least-privilege Bedrock epilogue and the HIPAA-ready Module 8 deployment.
