# Module 8 Video 1: Production on AWS, the Moving Parts - Build Plan

> Title (recording): "Production on AWS, the Moving Parts"
> Slug: production-moving-parts
> sub_folders: [slides]   (slides only; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Module 7 (and the optional Module 6.5 audit layer), MedAssist is a finished, fully
built agent product. As code, the inherited app exposes the two-agent brain and its whole supporting
stack: `medassist/agents/medassist.py` `build_medassist()` (the conversational chatbot agent) with
`agents/medassist.answer()`, `medassist/agents/researcher.py` `build_researcher()` and `research()`
(the researcher sub-agent), `medassist/agents/delegate_policy.py` `should_delegate()` (the handoff
policy), `medassist/agent/graph.py` `build_agent()` (the LangGraph react agent the model drives),
the retrieval brain (`rag/retrieve.py` `retrieve()`, `rag/remote.py` `remote_retrieve()`,
`rag/local_upload.py` `retrieve_local()` / `index_upload()`), the memory layer
(`memory/conversation.py` `SYSTEM_PROMPT`, `memory/mem0_store.py`), the safety layer
(`guardrails/policy.py` `check_input()` / `check_output()`), observability
(`observability/trace.py` `trace`, and if Module 6.5 is included
`observability/langfuse_audit.py` `audit_handler()`), the LLM seam `llm/client.py` `chat()` routed
through LiteLLM, the eval layer (`eval/probes.py` `PROBES`, `eval/scorecard.py`), the runtime
`config.py`, and `app.py` `respond()` driving the same Gradio window the course has used since
Module 1. The whole brain runs behind one chat window.

But it runs only on a laptop. The honest end-of-Module-7 truth: MedAssist is "run this script on my
machine." A regulated medical product cannot ship that way. It needs a reproducible, monitored,
least-privilege CLOUD deployment that anyone on the team can stand up the same way every time. That
gap is what Module 8 closes, and this video is its opening concept slide.

This video writes NO code. Its single job is to install one mental model before the build begins:
shipping a container app to production is not one thing, it is a small system of cooperating AWS
pieces, and each piece exists to solve a specific problem that "run the script" never had to answer.
The moving parts, each mapped to the Module 8 video that builds it:

- a CONTAINER (Docker image) so the app runs the same anywhere, not just on the laptop that has the
  right Python (built in v2);
- a REGISTRY (Amazon ECR) so the cloud has a versioned image to pull, not a file on your disk (v3);
- a place to RUN the container (Amazon ECS on Fargate) so something keeps it alive without a server
  to patch (v5, v6);
- a NETWORK (a VPC with public and private subnets, security groups) so the task is reachable but not
  exposed, the ALB sits in public subnets, the tasks hide in private ones (v5);
- a LOAD BALANCER (an Application Load Balancer with a health check) so there is one stable public URL
  in front of the task and unhealthy tasks are replaced (v6);
- SECRETS (AWS Secrets Manager) so the OpenAI and serper keys leave the image and are injected at run
  time, not baked into a layer anyone can pull (v7);
- LEAST PRIVILEGE (two scoped IAM roles, a task execution role and a task role) so the deployment can
  only do exactly what it needs and nothing more (v7);
- MONITORING (CloudWatch metrics and logs into Grafana, with dashboards and alerts) so a running
  service has eyes on its latency, error rate, and cost (v9);
- and the thread that ties them together: INFRASTRUCTURE AS CODE (Terraform) so the entire stack is
  defined in files and stood up reproducibly with plan then apply, instead of clicked together in the
  console where it cannot be reviewed, repeated, or safely changed (v4 through v8).

The key insight the learner leaves with: production is a system of moving parts, and the discipline
that makes it shippable is defining those parts AS CODE. Clicking the stack together in the console
("ClickOps") works once, on one screen, and then drifts: the next person builds it slightly
differently, a manual fix in production never makes it back into any source of truth, and nobody can
reproduce or review what is actually running. Terraform turns the whole stack into a reviewable,
repeatable artifact: `terraform plan` shows the diff before anything changes, `terraform apply` makes
exactly that diff real, and the next person gets the identical stack from the same files.

The learner should FEEL the gap first. They have a finished, impressive agent that answers grounded,
cited medical questions, delegates deep research, refuses unsafe asks, and remembers preferences, and
it runs on exactly one machine, behind a `demo.launch()` that dies when the laptop sleeps. Ask "how
does a colleague, or a hospital, actually use this?" and the Module 7 answer is "they cannot, unless
they clone your repo and run your script." Module 8 gives the real answer: it runs as a container, on
ECS, behind a load balancer URL, defined entirely in Terraform, with its secrets locked down and its
health on a dashboard.

**Coordination with the prior module (continuity)**: This is the first video of Module 8. Module 8's
app dir began as a byte-for-byte copy of the finished prior-module app (Module 7, or Module 6.5/6 if
Module 7 is not yet written), so `before/app` of this video equals that finished `after/app`. This
video adds no code, so `after/app` equals `before/app` equals the finished prior-module app. The
continuity gate is satisfied: `app_artifact_in` equals the finished prior-module symbols and
`app_artifact_out` is identical (no delta). This matches DoD row V1.0 ("No app delta. before/app ==
after/app == the finished prior-module app. No code, no test.").

**Coordination with Video 2 (dockerize-medassist)**: This video hands forward only the mental model
and the moving-parts vocabulary, not code. Video 2 writes the first real Module 8 artifact, the
`Dockerfile` (plus `.dockerignore` and a small health endpoint), which packages the inherited
`app.py` / `medassist` package into a container image that runs anywhere Docker runs. Nothing here is
a dependency Video 2 imports; the two diagrams authored here (the laptop-versus-production before/after,
and the production-topology map of the moving parts) are the reference images the instructor calls back
to as each later video builds one piece of the stack (v2 the image, v3 the registry, v4 to v8 the
Terraform stack, v9 the monitoring).

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs nothing. It
  is a presented slide deck. No Colab, no installs, no keys, no live coding. Module 8 is the AWS
  production module; the moving parts NAMED here (ECR, ECS Fargate, VPC, ALB, Secrets Manager, IAM,
  CloudWatch, Grafana, Terraform) are built in the later videos, not demonstrated in this one.
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM (inherited). Not called
  in this video. Named only when explaining that the same finished brain is what gets packaged and
  served, unchanged: Module 8 does not touch the model, the agents, or the retrieval, it only ships
  them.
- **Library / service choices**: NO new application library this video, and none ever installed by the
  slide deck. Module 8 adds INFRASTRUCTURE, not bot capability. The deck NAMES the AWS service set
  (Docker, Amazon ECR, Amazon ECS on Fargate, a VPC, an Application Load Balancer, AWS Secrets
  Manager, AWS IAM, Amazon CloudWatch, Grafana) and the tool that defines them all as code
  (Terraform, with the `hashicorp/aws` provider), so the learner hears the whole shape of the module
  before any single piece is built.
- **Dataset / source choices**: none loaded. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is named only as the data
  the deployed app still grounds on, and as a reason the image stays small: the corpus is NOT copied
  into the container image, it is referenced from `assets/` (the `.dockerignore` excludes it).
- **App artifact**: carried IN = the finished prior-module symbols [`build_medassist`, `answer`,
  `build_researcher`, `research`, `should_delegate`, `build_agent`, `retrieve`, `remote_retrieve`,
  `retrieve_local`, `index_upload`, `SYSTEM_PROMPT`, `mem0_store`, `check_input`, `check_output`,
  `trace`, `audit_handler` (if Module 6.5 included), `chat`, `PROBES`, `config`, `app.py` `respond`,
  the Gradio `demo`]; produced OUT = IDENTICAL (no app delta; this is a concept slide). The
  destination this module builds toward, named on the closing slide so the learner has the target in
  mind, is the deployed stack: a `Dockerfile`, `deploy/build_and_push.sh`, and the `terraform/`
  project that stands MedAssist up on ECS Fargate behind an ALB URL.
- **Diagram index** (one concept, taught with two diagrams):
  - Diagram slug: `laptop_to_production.mmd`
  - Diagram path: `plans/module8/video_1/diagrams/laptop_to_production.mmd`
  - Description: The ship-for-real move, as a BEFORE / AFTER split panel. LEFT panel titled
    "Module 7: a finished agent, on one laptop": a single laptop box containing the whole inherited
    brain as one stacked unit, labelled with its real symbols (`app.py respond()` driving the Gradio
    `demo`; behind it `build_medassist()` / `answer`, `build_researcher()` / `research`,
    `should_delegate`, the RAG sources `retrieve` / `remote_retrieve` / `retrieve_local`, memory
    `mem0_store` + `SYSTEM_PROMPT`, guardrails `check_input` / `check_output`, `trace`, `chat` via
    LiteLLM), with a small `demo.launch()` arrow going only to "localhost:7860 (this machine only)".
    A faded caption hovers over the panel: "how does anyone else use this? they cannot, unless they
    clone the repo and run the script." RIGHT panel titled "Module 8: the same brain, in production":
    the IDENTICAL brain box, now drawn INSIDE a container, the container pulled from a registry and
    run by ECS behind a load balancer, with one arrow IN from "any browser -> ALB public URL". A
    caption reads "same app, unchanged; new is everything around it." A dashed note marks "the brain
    does not change; Module 8 only packages and serves it." This is the first teaching device of the
    video, the felt before/after.
  - Diagram slug: `production_moving_parts.mmd`
  - Diagram path: `plans/module8/video_1/diagrams/production_moving_parts.mmd`
  - Description: The production topology as a labelled flow, the MAP of the whole module, each piece
    tagged with the problem it solves AND the Module 8 video that builds it. Top to bottom / left to
    right: "any browser" -> an "Application Load Balancer (ALB)" box sitting in a shaded "PUBLIC
    subnets" band of a larger "VPC" boundary, labelled "one stable public URL + health check (v6)";
    a downward arrow labelled "forwards to healthy tasks only" into a shaded "PRIVATE subnets" band
    holding an "ECS Service on Fargate" box, labelled "keeps the task alive, no server to patch (v5,
    v6)"; inside it a "Task = the container" box labelled "the ECR image of the Gradio MedAssist app,
    port 7860 (v2)". To the side, an "Amazon ECR" registry box feeds the task with an arrow "pulls the
    versioned image (v3)". Two small side feeds into the task: "AWS Secrets Manager" with an arrow
    "OpenAI + serper keys injected at run time, never in the image (v7)", and a pair of IAM badges
    "execution role: pull image, read secrets, write logs" and "task role: only the AWS actions the
    app needs", labelled "least privilege, two scoped roles (v7)". A downward arrow from the task to
    an "Amazon CloudWatch (metrics + logs)" box, then into a "Grafana (dashboards + alerts)" box,
    labelled "latency, error rate, cost; alerts on the failure modes that matter (v9)". Wrapping the
    WHOLE picture is a dashed outer frame labelled "all of it defined as code in terraform/ : plan ->
    apply, reviewable and reproducible (v4 to v8)". A small legend distinguishes "public" from
    "private" subnets and notes "the brain inside the container is the finished Module 7 app,
    unchanged." This is the second teaching device of the video, the module map.

## App Delta

This video has NO `app` sub-folder change. It is the slides-only concept opener for the module. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an
omission. This matches DoD Video 1 (V1.0): "No app delta. before/app == after/app == the finished
prior-module app. No code, no test."

What `before/app/` already contains (== finished prior-module `after/app/`, byte-for-byte):
- `medassist/agents/medassist.py` `build_medassist()` and `answer()` (the conversational chatbot
  agent), `medassist/agents/researcher.py` `build_researcher()` / `research()` (the researcher
  sub-agent), `medassist/agents/delegate_policy.py` `should_delegate()` (the handoff policy) - the
  two-agent brain Module 8 containerizes and serves unchanged.
- `medassist/agent/graph.py` `build_agent()` (the LangGraph react agent the model drives).
- `medassist/rag/retrieve.py` `retrieve()` (local public index), `medassist/rag/remote.py`
  `remote_retrieve()` (remote store), `medassist/rag/local_upload.py` `retrieve_local()` /
  `index_upload()` (private uploaded files) - the retrieval brain, still grounding on the `assets/`
  corpus after deployment.
- `medassist/memory/conversation.py` `SYSTEM_PROMPT` plus the messages-list memory and
  `medassist/memory/mem0_store.py`.
- `medassist/guardrails/policy.py` `check_input()` / `check_output()` (the guardrails on both sides of
  `respond`).
- `medassist/observability/trace.py` `trace` (and `observability/langfuse_audit.py` `audit_handler()`
  if Module 6.5 is included) - the observability the production monitoring connects to.
- `medassist/llm/client.py` `chat()` routed through LiteLLM (the model seam the deployed app still
  uses; its keys move into Secrets Manager in v7).
- `medassist/eval/probes.py` `PROBES` and `medassist/eval/scorecard.py` (the probe set re-run against
  the production URL in v11).
- `medassist/config.py` (the runtime config that, after v7, reads keys from the environment / Secrets
  Manager).
- `medassist/app.py` `respond(message, history)`, `baseline_answer`, `run_scorecard`, and the Gradio
  `demo` with its `main()` / `demo.launch()` (the running UI that v2 packages into the image
  unchanged).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished prior-module app. The Module 8
  artifact chain begins in Video 2 with the `Dockerfile` (the container image of the inherited
  `app.py` / `medassist` package), and continues with `deploy/build_and_push.sh` (v3) and the
  `terraform/` stack (v4 to v9). None of those touch the bot's brain.

- **app_artifact_in** = [`build_medassist`, `answer`, `build_researcher`, `research`,
  `should_delegate`, `build_agent`, `retrieve`, `remote_retrieve`, `retrieve_local`, `index_upload`,
  `SYSTEM_PROMPT`, `mem0_store`, `check_input`, `check_output`, `trace`, `audit_handler` (if Module
  6.5 included), `chat`, `PROBES`, `config`, `app.py` `respond`, the Gradio `demo`] (the finished
  prior-module app, copied in).
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; concept slide only). The named
  TARGET the module builds toward is the deployed stack: the `Dockerfile` (first written in Video 2),
  `deploy/build_and_push.sh` (Video 3), and the `terraform/` project (Videos 4 to 9), stated on the
  deck so the learner carries the destination forward.

(This is the demo/slide-only case named in CLAUDE.md: a slides-only concept video has only
`before/slides/`. sub_folders = [slides]. No notebook, so the 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_8/video_1/before/slides/`), presented on camera, not filled in.
There is no after/slides. One concept ("shipping for real is a small system of cooperating AWS pieces,
each solving a problem the laptop never had, and the discipline that makes it shippable is defining
the whole stack as code with Terraform"), taught with the two diagrams above. The deck is short
(~14 slides) because it is a concept opener and the module map: it frames the felt problem, delivers
the two diagrams, names each moving part with the problem it solves and the video that builds it, and
makes the case for infrastructure as code over clicking the console. Full slide content, slide by
slide, is below (this is the descriptive content `/build-video` turns into the HTML deck; do not
re-outline, build these slides).

### Slide 1 - Title and hook
- Title: "Production on AWS, the Moving Parts"
- Body: "We have a finished MedAssist. Two agents that cooperate, a real retrieval brain over a
  medical library, memory, guardrails, observability, all behind the same chat window we have used
  since the first module. And it runs on exactly one laptop, behind a launch command that stops the
  moment the machine sleeps. In this module we ship it the way a real, regulated product ships: as a
  container, on AWS, behind a load balancer, defined entirely in code. Before we build any of that,
  this video maps the moving parts, so when we add each piece you already know what it is for."
- Visual: the MedAssist Gradio window the course has used since Module 1, sitting alone on a laptop
  icon with a small "localhost:7860" tag, and a row of greyed-out AWS service icons (a registry, a
  container, a load balancer, a lock, a dashboard) waiting beside it. No diagram (the diagrams are
  Slides 8 and 9).

### Slide 2 - Where we are on the journey
- Title: "Seven modules of brain, now a place to run it"
- Body (three short lines):
  - "Modules 1 to 4: the agent, tools, RAG, memory, guardrails, folded into one integrated MedAssist."
  - "Modules 5 to 7: tuned retrieval, fine-tuned helpers, a researcher sub-agent, an audit trail."
  - "Module 8: take that finished app and deploy it to production on AWS, defined as code with
    Terraform."
- Visual: a journey strip (a "Modules 1 to 7: the finished brain" box -> a "Module 8: ship it" box),
  the Module 8 box highlighted and labelled "deployment, infrastructure as code." No new diagram
  (callback only).

### Slide 3 - The problem, felt: a finished app nobody else can run
- Title: "It works on my machine. Only on my machine."
- Body: "Here is the uncomfortable question at the end of Module 7. We have a genuinely good medical
  assistant. How does a colleague use it? How does a clinic use it? Today the honest answer is: they
  clone the repo, install the right Python, set the keys, and run the script, and even then it is up
  only while that one laptop is awake. That is not a product anyone can rely on. A real deployment has
  a stable address, stays up on its own, and can be stood up by someone who has never seen your
  machine."
- Visual: a single laptop running the Gradio app with `demo.launch()` pointing only at
  "localhost:7860", surrounded by faded people icons (a colleague, a clinic) with question marks and
  no arrow reaching the app. No diagram yet (the diagrams are Slides 8 and 9).
- On-camera note: keep this concrete and felt. The learner has built this whole app; the point is
  that "finished" and "shippable" are not the same thing.

### Slide 4 - The problem, felt: clicking it together does not scale
- Title: "And clicking it together in the console does not scale"
- Body: "The instinct is to open the AWS console and click the pieces together: make a registry, make
  a cluster, make a load balancer, paste in the keys. It works once, on your screen, and then it
  drifts. Nobody can reproduce exactly what you built. The next person does it slightly differently. A
  quick manual fix in production never makes it back into any source of truth. Six months later nobody
  is sure what is actually running. The industry has a name for this, ClickOps, and a name for what it
  causes, configuration drift."
- Visual: a "console clicks" panel (a mouse cursor over a pile of half-connected AWS icons) with a red
  "drift" arrow showing the real running stack diverging from any written record. No diagram (the
  diagrams are Slides 8 and 9).
- On-camera note: this is the felt pain that motivates infrastructure as code; name "ClickOps" and
  "drift" out loud, they return on Slide 11.

### Slide 5 - Naming the problem
- Title: "Production is a system, and it should be code"
- Body: "So there are two problems, not one. First, a single laptop is not a place to run a product,
  we need a real place in the cloud. Second, however we build that place, clicking it together by hand
  is not repeatable or reviewable. The answer to both is the theme of this module: production is a
  small system of cooperating pieces, and we define every one of those pieces as code. That is
  infrastructure as code, and Terraform is the tool we use for it. The whole stack becomes files you
  can review, repeat, and change safely."
- Visual: a single clean definition card "infrastructure as code: the whole production stack defined
  in files, stood up reproducibly with plan then apply, instead of clicked together in the console."
  No diagram.
- On-camera note: this is the hinge of the video; say "production is a system, and it should be code"
  clearly, it is the thesis of the module.

### Slide 6 - The idea: the same brain, just packaged and served
- Title: "We do not change the bot. We package it and serve it."
- Body: "One reassurance before the parts. Module 8 does not touch the brain at all. The two-agent
  chatbot, the researcher, the retrieval, the memory, the guardrails, the same app.py respond and the
  same Gradio window, all of it stays exactly as Module 7 left it. What changes is everything AROUND
  it: we wrap the app in a container, give the cloud a copy to run, put a network and a load balancer
  in front of it, lock down its secrets, and watch it. The app you finished is the app that ships."
- Visual: the finished MedAssist brain drawn as one unchanged box, with a dashed container outline
  being drawn around it and AWS scaffolding (registry, load balancer, lock, dashboard) assembling
  around the outside, the inner box untouched. The full picture is Slide 8. No new diagram yet.
- On-camera note: stress "the brain does not change, only the packaging and the place it runs"; this
  is why Module 8 is INFRA, not a new capability.

### Slide 7 - Meet the moving parts (the cast list)
- Title: "The cast: the pieces a real deployment needs"
- Body: "Here is the cast before we see them on one diagram. A CONTAINER, so the app runs the same
  anywhere. A REGISTRY, Amazon ECR, so the cloud has a versioned copy to pull. A place to RUN it,
  Amazon ECS on Fargate, so it stays alive with no server for us to patch. A NETWORK, a VPC with
  public and private subnets, so the app is reachable but not exposed. A LOAD BALANCER, an ALB with a
  health check, so there is one stable URL and bad tasks get replaced. SECRETS, in Secrets Manager,
  so keys leave the image. LEAST PRIVILEGE, two scoped IAM roles, so the deployment can do only what
  it needs. And MONITORING, CloudWatch into Grafana, so we can see its health."
- Visual: a simple 8-card grid, one card per moving part, each card an icon + name + a one-line "so
  that ..." purpose. No new diagram (a labelled grid; the diagrams are Slides 8 and 9).
- On-camera note: read the cast quickly; the goal is that every name on the next diagram is already
  familiar.

### Slide 8 - The first diagram: laptop to production, same brain
- Title: "Before and after: one laptop to a production URL"
- Body: "Here is the move in one picture. On the left, Module 7 as it really is: a finished agent, the
  whole brain, running behind a launch command on a single laptop, reachable only at localhost. On the
  right, where Module 8 takes us: the exact same brain, unchanged, now packaged in a container, pulled
  from a registry, run by ECS, and reachable by anyone at a load balancer URL. Notice what does NOT
  change, the box in the middle is identical. We are not rebuilding MedAssist. We are giving it a place
  to live."
- Visual: THE first diagram of this video.
  - `<!-- DIAGRAM: laptop_to_production -->`
  - [View diagram](video_1/diagrams/laptop_to_production.mmd)
  - This is the first primary teaching device. A before/after split: LEFT, the finished brain
    (`app.py respond()` / Gradio `demo`, `build_medassist` / `answer`, `build_researcher` / `research`,
    `should_delegate`, the RAG sources, memory, guardrails, `trace`, `chat` via LiteLLM) on one laptop
    with `demo.launch()` -> localhost only; RIGHT, the IDENTICAL brain inside a container, pulled from
    a registry and run by ECS behind an ALB URL reachable by any browser. Full description in the
    Diagram index above.
- On-camera note: point at the LEFT panel first and let "only on my machine" land before revealing the
  RIGHT; stress "the brain does not change, the surroundings do."

### Slide 9 - The second diagram: the production topology and the module map
- Title: "The moving parts on one map, each with its video"
- Body: "Now the whole production stack on one map, and this is also the map of the whole module. A
  browser hits the load balancer, which lives in the public part of our network. It forwards only to
  healthy copies of our task, which run in the private part where nothing can reach them directly. Each
  task is the container, pulled from the registry. Its secrets are injected at run time, never baked
  in. Two tight IAM roles say exactly what it may do. Its metrics and logs flow into a dashboard with
  alerts. And the dashed frame around everything says the part that ties it together: all of it is
  defined as code in Terraform. Every piece on this map is one of the videos ahead."
- Visual: THE second diagram of this video.
  - `<!-- DIAGRAM: production_moving_parts -->`
  - [View diagram](video_1/diagrams/production_moving_parts.mmd)
  - This is the second primary teaching device. The production topology as a labelled flow inside a VPC
    boundary: browser -> ALB (public subnets, health check, v6) -> ECS service on Fargate (private
    subnets, v5/v6) -> Task = the container (the ECR image, port 7860, v2), with ECR feeding the image
    (v3), Secrets Manager and two IAM roles feeding the task (v7), CloudWatch + Grafana receiving
    metrics/logs (v9), and a dashed "all defined as code in terraform/ (v4 to v8)" frame around the
    whole picture. Full description in the Diagram index above.
- On-camera note: walk the flow once, top to bottom, then tap the dashed Terraform frame last; the
  point is that the learner sees the WHOLE module mapped to one picture and knows every later video is
  building one piece of it.

### Slide 10 - The moving parts mapped to the videos (part 1)
- Title: "Image, registry, network, cluster"
- Body: "Look closer at the first four pieces. We CONTAINERIZE the app with a Dockerfile and run it
  locally to prove the image behaves exactly like the laptop version. We PUSH that image to Amazon ECR,
  versioned so we can pin and roll back, never just latest. We set up the TERRAFORM project, the
  provider, remote state, and variables, and the plan-then-apply discipline, before we define any
  resource. Then we define the NETWORK and the CLUSTER, a VPC with public and private subnets and
  security groups, and an ECS Fargate cluster, each resource explained as we add it."
- Visual: a four-row mini table (the piece -> what it does -> video), rows for container / Dockerfile
  (v2), ECR push (v3), Terraform basics (v4), VPC + ECS cluster (v5). No new diagram (a labelled list;
  the diagram is Slide 9).

### Slide 11 - The moving parts mapped to the videos (part 2)
- Title: "Service and load balancer, secrets and least privilege, go live, monitoring"
- Body: "Now the rest. We define the SERVICE, TASK, and LOAD BALANCER, the task definition that runs
  our image, the service that keeps it alive, and an ALB with a health check in front. We wire SECRETS
  into Secrets Manager and give the task LEAST PRIVILEGE with two scoped roles. We GO LIVE, plan to a
  saved file, apply that saved plan, and hit the load balancer URL to see production MedAssist answer.
  Then we add MONITORING, CloudWatch metrics and logs into Grafana with dashboards for latency, error
  rate, and cost, and alerts. Finally we run the probe set against the live URL and watch it on the
  dashboard."
- Visual: a five-row mini table (the piece -> what it does -> video), rows for service/task/ALB (v6),
  secrets + IAM (v7), terraform apply / go live (v8), Grafana monitoring (v9), and a combined row for
  operations + scored-in-production (v10, v11). No new diagram (a labelled list).
- On-camera note: stress that secrets and least privilege (v7) and monitoring (v9) are not optional
  extras for a medical product, they are part of what makes a deployment defensible.

### Slide 12 - Why code, not clicks
- Title: "Why Terraform, not the console"
- Body: "Why define all of this as code instead of clicking it in the console? Three reasons we will
  feel through the whole module. Reproducible: anyone can stand up the identical stack from the same
  files, in a new region or a new account, with no tribal knowledge. Reviewable: terraform plan shows
  exactly what will change before anything happens, so a risky diff is caught in review, not in
  production. And drift-resistant: the code is the source of truth, and plan tells you when reality has
  wandered away from it. Clicking gives you a stack once. Code gives you a stack you can trust,
  repeat, and change safely."
- Visual: a small three-row table, "reproducible -> same files, same stack, any account", "reviewable
  -> plan shows the diff before apply", "drift-resistant -> code is the source of truth", with a
  "ClickOps vs infrastructure as code" tag. No new diagram.
- On-camera note: tie back to Slide 4's "ClickOps" and "drift"; this slide is the payoff of naming
  them earlier.

### Slide 13 - An honest note: production is not free
- Title: "What production costs you"
- Body: "One honest caveat so nobody thinks deployment is just a checkbox. A real stack has its own
  bill and its own work. Fargate tasks, a load balancer, and stored secrets all cost money while they
  run, and CloudWatch metrics are billed per custom metric, so monitoring is a line item too. It is
  also more to operate, more pieces that can fail, more to keep patched and secured. That is exactly
  why this module ends with monitoring, with operations for update, rollback, and a documented
  teardown so an experiment does not keep billing, and with the house rule that we always tear down
  what we are done with. Production buys you a real, reliable product, and it asks you to run it
  responsibly."
- Visual: a small two-row table, "you gain -> a reproducible, monitored, reachable product" and "you
  owe -> a running bill, more to operate, and a clean teardown when done", with a "deploy
  deliberately" tag. No new diagram.
- On-camera note: keep the teaching honest and set up exactly why v9 (monitoring) and v10 (update /
  rollback / teardown) exist; mention the house rule that we document teardown and never leave a stack
  billing.

### Slide 14 - Where we go next
- Title: "Next: containerize MedAssist with Docker"
- Body: "Enough mapping. In the next video we make the first move real: we write a Dockerfile that
  packages the finished MedAssist, the same app.py and the same medassist package, into a container
  image, and we run it locally to confirm it behaves exactly like the laptop version. That image is
  the unit everything else on this map pulls and runs. We prove it locally first, with no cloud
  involved, then we push it and build the stack around it."
- Visual: the laptop-to-production diagram with a "you are here" marker on the LEFT panel and an arrow
  pointing at the container in the RIGHT panel, labelled "Video 2: containerize MedAssist (the
  Dockerfile)". No new diagram (callback to the Slide 8 diagram).

## Deliverables

- **Before slides (HTML deck)**: `module_8/video_1/before/slides/` (the ~14-slide concept deck above;
  before side only, no after/slides)
- **Diagram 1**: `plans/module8/video_1/diagrams/laptop_to_production.mmd` (built by `/build-diagrams`
  from the Diagram index, rendered to PNG for the deck)
- **Diagram 2**: `plans/module8/video_1/diagrams/production_moving_parts.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-only concept video; the app is unchanged from the finished
prior module.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 2: hook, where we are on the journey | 3 min | Slides (presented) |
| Slides 3 to 5: the problem felt (a finished app nobody can run; ClickOps) and naming it | 5 min | Slides (presented) |
| Slides 6 to 9: the same brain, the cast, the two diagrams | 9 min | Slides + 2 diagrams |
| Slides 10 to 11: the moving parts mapped to the videos | 5 min | Slides (presented) |
| Slides 12 to 14: why code not clicks, honest cost note, bridge to Video 2 | 4 min | Slides (presented) |
| **Total** | **~26 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only concept video: sub_folders = [slides]. There is no concept
notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no cells, no `# None`
teaching cells, and no 4-beat concept arc in notebook form. The two teaching devices are the
laptop-to-production before/after diagram (Slide 8) and the production-moving-parts topology diagram
(Slide 9), both indexed in the Context section. The 4-beat arc, the bare `# None` rule, and Beat 4
app-continuity all apply only when `notebooks` is a declared sub-folder, which it is not here. The
next Module 8 video that ships code is Video 2 (dockerize-medassist); the first deploy artifact
arrives with that build (the `Dockerfile`, `.dockerignore`, and the health endpoint that packages the
inherited `app.py` / `medassist` package).

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: frame the production problem (a finished app runs only
      on one laptop; clicking the stack together is not reproducible) and map the whole module to the
      moving parts built across videos 2 to 11 (slides-only concept video).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (slides-only concept video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out == the finished
      prior-module symbols (no delta), with the reason (concept slide; Module 8 deploy artifacts start
      in Video 2 with the Dockerfile); matches DoD V1.0.
- [ ] before/app == prior after/app continuity recorded: Module 8 app dir is a byte-for-byte copy of
      the finished prior-module app; this video changes nothing, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (14 slides), not just an outline.
- [ ] Exactly two diagrams, each indexed in Context with all three fields (slug, path, description):
      laptop_to_production.mmd and production_moving_parts.mmd, both under
      plans/module8/video_1/diagrams/.
- [ ] The two `<!-- DIAGRAM: -->` placeholders (Slides 8 and 9) match the two diagram-index entries
      (2 placeholders, 2 indexed diagrams).
- [ ] Diagram 1 shows the before (finished brain on one laptop, localhost only) and after (the SAME
      unchanged brain in a container, pulled from a registry, run by ECS behind an ALB URL); Diagram 2
      shows the production topology (browser -> ALB in public subnets -> ECS service in private subnets
      -> task = the container; ECR feeds the image; Secrets Manager + two IAM roles feed the task;
      CloudWatch + Grafana receive metrics/logs) wrapped in a dashed "all defined as code in
      terraform/" frame, each piece tagged with its video.
- [ ] Problem-first framing present: a finished agent runs only on one laptop behind demo.launch
      (Slide 3) and clicking the stack together (ClickOps) drifts and is not reproducible (Slide 4);
      the gap is felt before infrastructure as code is introduced.
- [ ] "Production is a system, and it should be code" named explicitly (Slide 5) and the
      infrastructure-as-code / Terraform fix introduced (Slides 5 to 9), naming Terraform plan then
      apply as the discipline.
- [ ] The moving parts are mapped to the Module 8 videos (Slides 10 to 11: container/Dockerfile v2,
      ECR push v3, Terraform basics v4, VPC + cluster v5, service/task/ALB v6, secrets + IAM v7,
      apply/go-live v8, Grafana monitoring v9, operations v10, scored-in-production v11).
- [ ] The "we do not change the bot, we package and serve it" reassurance is present (Slide 6) and the
      diagram keeps the brain box identical before/after (Slide 8).
- [ ] Why-code-not-clicks payoff present: reproducible, reviewable, drift-resistant (Slide 12), tying
      back to the ClickOps/drift naming on Slide 4.
- [ ] Honest cost caveat present: a running stack has a real bill (Fargate, ALB, secrets, per-metric
      CloudWatch) and more to operate, which is why v9 (monitoring) and v10 (update/rollback/teardown,
      house rule: document teardown, never leave a stack billing) exist (Slide 13).
- [ ] Inherited prior-module symbols named by exact name where referenced (build_medassist, answer,
      build_researcher, research, should_delegate, build_agent, retrieve, remote_retrieve,
      retrieve_local, index_upload, SYSTEM_PROMPT, mem0_store, check_input, check_output, trace, chat,
      PROBES, config, app.py respond, the Gradio demo), and the deploy TARGET (Dockerfile,
      deploy/build_and_push.sh, the terraform/ stack) named in App Delta as produced from Video 2 on.
- [ ] Medical scope framed as informational, not diagnostic; the felt-pain framing uses the finished
      medical assistant that a colleague or clinic cannot yet run, not a diagnosis claim.
- [ ] Stack named matches the DoD / manifest: NO new application library; the AWS service set is Docker,
      Amazon ECR, Amazon ECS on Fargate, a VPC, an ALB, AWS Secrets Manager, AWS IAM, Amazon
      CloudWatch, Grafana, defined with Terraform (hashicorp/aws provider); the inherited brain (OpenAI
      gpt-4o-mini via LiteLLM, the two agents, RAG, memory, guardrails, observability) is unchanged.
- [ ] No branding: no external training-company names appear anywhere in the slide content.
- [ ] Recording timing reasonable for one video (~26 min, within 20 to 40 for a concept opener).
- [ ] Wrap-up bridges to Video 2 (containerize MedAssist: write the Dockerfile and run the image
      locally).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/best-practices.html
   - the Amazon ECS best-practices guide treats networking across VPCs/subnets, security groups, and
   operational concerns as the core of a production ECS deployment; a Fargate web app is split into the
   load balancer, the network, and the running tasks rather than one monolith. Grounds the Slide 7
   "cast" and the Slide 9 production-topology diagram (ALB / VPC subnets / ECS service / task as
   distinct cooperating pieces).
2. https://www.firefly.ai/blog/managing-clickops-and-configuration-drift-in-aws
   - "ClickOps" (building infrastructure by clicking the AWS console) is the source of configuration
   drift that slips through IaC workflows: a manual fix in production never makes it back into code, so
   the running stack diverges from any source of truth. Grounds the Slide 4 felt pain (clicking the
   stack together does not scale) and the Slide 12 reproducible/drift-resistant payoff.
3. https://medium.com/@dewasheeshrana/terraform-hcl-explained-deeply-2026
   - Terraform detects drift only when it runs: if someone edits the AWS console, Terraform will not
   auto-correct, but the next `terraform plan` shows the diff, so plan is the review gate before apply.
   Grounds the Slide 5 / Slide 12 framing of plan-then-apply as the reviewable, drift-surfacing
   discipline.
4. https://repost.aws/knowledge-center/ecs-fargate-alb-health-check-failures
   - for ECS Fargate behind an ALB, the task security group must allow the load balancer to make health
   check requests; the ALB sits in front and forwards only to healthy tasks. Grounds the Slide 9
   diagram (ALB health check, ALB SG to task SG, public ALB / private tasks) and the v6 mapping
   (service + task + ALB with a health check).
5. https://medium.com/@thecloudtechie/a-quick-refresher-on-ecs-task-role-vs-task-execution-role
   - the task EXECUTION role is the behind-the-scenes permission ECS uses to pull the image, read
   secrets, and write logs before the container starts; the task ROLE is the front-facing permission
   the application uses for its own AWS API calls; they are two distinct roles. Grounds the Slide 9 / 11
   least-privilege framing (two scoped roles) and the v7 mapping (secrets + IAM).
6. https://grafana.com/docs/grafana-cloud/monitor-infrastructure/monitor-cloud-provider/aws/cloudwatch-metrics/metric-dashboards/
   - Grafana provides preconfigured AWS/ECS dashboards and alerts over CloudWatch metrics, covering
   service health signals such as latency and error rate. Grounds the Slide 11 monitoring row and the
   Slide 9 CloudWatch -> Grafana flow (v9: dashboards + alerts for latency, error rate, cost).
7. https://www.reddit.com/r/aws/comments/observability_cloudwatch_metrics_expensive
   - AWS charges roughly 0.30 USD per month per custom CloudWatch metric (a metric being a unique
   combination of dimensions), so monitoring is a real recurring cost, not free. Grounds the Slide 13
   honest-cost caveat (a running stack has a bill: Fargate, ALB, secrets, and per-metric CloudWatch).
8. https://gradio.app/main/guides/deploying-gradio-with-docker
   - deploying a Gradio app with Docker uses a slim Python base, installs pinned requirements, sets
   GRADIO_SERVER_NAME=0.0.0.0 so the app binds outside the container, exposes the Gradio port, and runs
   the app entry point; this is the same app, just packaged. Grounds the Slide 6 / 8 "same brain,
   packaged and served" claim and the Video 2 bridge (the Dockerfile that wraps the inherited app.py).
