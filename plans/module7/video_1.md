# Module 7 Video 1: What a Hugging Face Space Is - Build Plan

> Title (recording): "What a Hugging Face Space Is"
> Slug: what-a-space-is
> sub_folders: [slides]   (slides only; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Module 6.5, MedAssist is a finished, audited, two-agent medical chatbot. As code, the
inherited finished Module 6.5 app exposes the full brain behind one Gradio window: the conversational
agent `agents/medassist.py` `build_medassist()`, the researcher sub-agent `agents/researcher.py`
`build_researcher()` / `research()`, the LangGraph wiring `agent/graph.py` `build_agent()`, the
retrieval brain (local FAISS plus Pinecone remote and the user's private uploads), mem0 memory, the
guardrails, the lightweight `observability/trace.py` `trace`, the Langfuse audit `observability/
langfuse_audit.py` `audit_handler()`, and the Gradio front end `app.py` `respond()` / `demo` / `main`
plus `config` `get_settings()`. Everything works. The bot reasons, retrieves, cites, remembers, and
keeps an audit trail.

And it lives on exactly one machine: the instructor's laptop. That is the felt problem this module
opens on. The product is finished, but nobody else can open it. There is no URL to send a colleague,
no browser tab a patient could reach, no way to show the thing off without screen-sharing the laptop.
A working app that only one person can run is not yet a shipped product.

This video is the opening concept slide of Module 7, the DEPLOY module. It writes no code. Its single
job is to install one mental model: a Hugging Face Space is the simplest way the ecosystem offers to
take this exact Gradio app off the laptop and put it on the internet as a public URL, WITHOUT you
renting a server, configuring nginx, or running an ops rotation. A Space is a hosted app built from a
git repository, that the platform builds and runs for you on hardware you pick, with secrets you set,
reachable at a public address. The deck teaches what a Space IS, the two kinds (a managed Gradio SDK
Space versus a Docker Space), the hardware tiers, and the realities a hosted app forces you to confront
(secrets, an ephemeral filesystem, many simultaneous users) which the rest of the module solves.

The key insight the learner leaves with: deployment here is not rewriting the app, it is PACKAGING the
app you already have so a platform can build and serve it. The bot's brain does not change in Module 7
at all. You add a handful of deploy artifacts (an `app.py` entry point, a pinned `requirements.txt`, a
`README.md` with a YAML frontmatter block, env-based secret reads, optionally a `Dockerfile`) and the
platform turns that git repo into a live, multi-user, internet-hosted MedAssist. The mental shift is
from "an app I run" to "a repo a platform runs for me."

The learner should FEEL the gap first: every capability is built and proven, the Gradio window opens
on the laptop, and yet "send me the link" has no answer. Ask "how does anyone else use MedAssist?" and
the honest Module 6.5 answer is "they cannot, unless they have my machine and my keys." Module 7 gives
one answer: push the repo to a Space and share the URL.

**Coordination with Module 6.5 (continuity)**: This is the first video of Module 7. Module 7's app dir
began as a byte-for-byte copy of the finished Module 6.5 app, so `before/app` of this video equals the
finished Module 6.5 `after/app`. This video adds no code, so `after/app` equals `before/app` equals the
finished Module 6.5 app. The continuity gate is satisfied: `app_artifact_in` equals the finished
Module 6.5 symbols and `app_artifact_out` is identical (no delta). This matches DoD row V1.0 ("No app
delta. before/app == after/app == the finished Module 6.5 app. No code, no test.").

**Coordination with Video 2 (prepare-the-app)**: This video hands forward only the mental model and the
deploy vocabulary (Space, SDK type, frontmatter, hardware tier, ephemeral filesystem, Space secrets),
not code. Video 2 writes the first real Module 7 deploy artifacts: the Space entry point `app.py` at the
repo root that imports the inherited Gradio app from the `medassist` package (reusing `medassist.app.
main` and `respond` via `deploy.space_app.build_demo`) and exposes `demo`, plus a pinned
`requirements.txt` so the Space build is reproducible. Nothing here is a dependency Video 2 imports; the
two diagrams authored here (the laptop-versus-public-Space before/after, and the Space-repo anatomy with
the two SDK types) are the reference images the instructor calls back to as the module builds the deploy
layer up across videos 2 to 8.

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs nothing. It
  is a presented slide deck. No Colab, no installs, no keys, no live coding. Module 7 as a whole is the
  point where MedAssist leaves the laptop for a hosted Hugging Face Space (the deeper AWS-native move is
  Module 8; the Bedrock-backed Space is the Module 7 epilogue).
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM (inherited from Module 2
  on). Not called in this video. Named only when explaining that on a public Space the same model is now
  reached through a Space SECRET (an env var the platform injects), not a key typed into a notebook.
- **Library choices**: none installed or imported this video. Module 7 adds NO new runtime library to the
  bot; it adds deploy artifacts and discipline over the Module 1 to 6.5 stack (LangGraph, LiteLLM, mem0,
  FAISS, Pinecone + Haystack, the tracing hooks, the guardrails, Gradio). The platform side names the
  Hugging Face Spaces concepts (the Gradio SDK, the Docker SDK, hardware flavors, the ephemeral disk,
  Storage Buckets, Space Secrets) but installs nothing in this slide.
- **Dataset / source choices**: none loaded. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is named only as the thing
  the deployed app must still reach: it is gitignored and NOT pushed into the public Space repo, which is
  exactly why v5 has to rebuild the FAISS index on the ephemeral Space filesystem.
- **App artifact**: carried IN = the finished Module 6.5 symbols [`build_medassist`, `build_researcher`,
  `research`, `build_agent`, `trace`, `audit_handler`, `respond`, `demo`, `main`, `get_settings`];
  produced OUT = IDENTICAL (no app delta; this is a concept slide). The destination this module builds
  toward, named on the closing slide so the learner has the target in mind, is the deploy layer that
  Video 2 begins: the repo-root `app.py` Space entry point plus a pinned `requirements.txt`.
- **Diagram index** (one concept, taught with two diagrams):
  - Diagram slug: `laptop_to_public_space.mmd`
  - Diagram path: `plans/module7/video_1/diagrams/laptop_to_public_space.mmd`
  - Description: The deploy move, as a BEFORE / AFTER split panel. LEFT panel titled "Module 6.5: a
    finished app, one machine": the laptop, with the Gradio MedAssist window on it (labelled `app.py`
    `respond()` / `demo`), the whole inherited brain in a single box behind it (`build_medassist`,
    `build_researcher` / `research`, `build_agent`, RAG: local FAISS + Pinecone + private uploads, mem0
    memory, guardrails, `trace`, `audit_handler`), and the keys typed in locally via getpass. A small
    figure of a colleague stands OUTSIDE the laptop with a speech bubble "send me the link?" and a red x
    "no URL, no access." Caption: "works, but only here." RIGHT panel titled "Module 7: the same app, a
    public Space": a cloud labelled "Hugging Face Space (built from a git repo)" containing the SAME
    Gradio window and the SAME unchanged brain box, fed by a `git push` arrow from the repo and reached
    by MANY visitor browser tabs over one public URL (`huggingface.co/spaces/<owner>/medassist`); the
    keys now enter as "Space Secrets (env vars)" and the corpus is marked "rebuilt on start (ephemeral
    fs)." A green check reads "anyone with the URL." Caption: "we package, we do not rebuild." This is
    the first teaching device of the video.
  - Diagram slug: `space_anatomy_two_sdks.mmd`
  - Diagram path: `plans/module7/video_1/diagrams/space_anatomy_two_sdks.mmd`
  - Description: The anatomy of a Space and the two SDK types, so the deck previews the whole module. A
    central box titled "a Space is a git repo" lists the deploy files with a one-line role and the video
    that adds each: `app.py` ("entry point the build runs; default app_file", v2), `requirements.txt`
    ("exact pins so the build is reproducible", v2), `README.md` ("YAML frontmatter configures the
    Space", v3), `.env` reads / Space Secrets ("keys from os.environ, never in the repo", v4),
    `Dockerfile` ("only for the Docker SDK", v7). From that box, an arrow goes to the platform, which
    BRANCHES into the two SDK types: a "Gradio SDK Space (managed)" branch (frontmatter `sdk: gradio`,
    `sdk_version`, `app_file: app.py`, `python_version`, `suggested_hardware`; platform builds and runs
    it; the simple default the module uses for v2 to v6) and a "Docker SDK Space (full control)" branch
    (frontmatter `sdk: docker`, `app_port: 7860`, a `Dockerfile` you write; custom system packages /
    server setup; the escape hatch in v7). Around the platform sit three labelled "hosting realities"
    cards each tagged with the video that handles it: "Hardware tier: pick CPU vs GPU (cpu-upgrade for
    MedAssist) (v5)", "Ephemeral filesystem: disk resets on restart, rebuild the index or use a Storage
    Bucket (v5)", and "Many users at once: per-session gr.State + queue concurrency, isolate uploads
    (v6)". A footnote reads "the bot's brain is unchanged in Module 7; we package the same app and let
    the platform run it", and a small banner at the bottom reads "v8: MedAssist live at a public URL,
    scored on the probe set and shared." This is the second teaching device of the video.

## App Delta

This video has NO `app` sub-folder change. It is the slides-only concept opener for the module. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an omission.
This matches DoD Video 1 (V1.0): "No app delta. before/app == after/app == the finished Module 6.5 app.
No code, no test."

What `before/app/` already contains (== finished Module 6.5 `after/app/`, byte-for-byte):
- `medassist/agents/medassist.py` `build_medassist()` (the conversational two-agent chatbot the Space
  will serve unchanged).
- `medassist/agents/researcher.py` `build_researcher()` / `research()` (the researcher sub-agent reached
  by typed handoff; unchanged by deploy).
- `medassist/agent/graph.py` `build_agent()` (the LangGraph wiring; unchanged).
- the retrieval brain inherited from Module 3 (local FAISS index plus the Pinecone remote store and the
  user's private uploaded files) that the deployed app must still reach (the corpus stays in gitignored
  `assets/`, NOT pushed to the Space, so v5 rebuilds the index on start).
- the mem0 memory and the guardrails layers (unchanged by deploy).
- `medassist/observability/trace.py` `trace` and `medassist/observability/langfuse_audit.py`
  `audit_handler()` (the tracing + Langfuse audit trail; unchanged).
- `medassist/app.py` `respond(message, history)`, `demo`, and `main` plus `config` `get_settings()`
  (the running Gradio UI and settings the Module 7 deploy layer wraps a public shell around, beginning
  in Video 2).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished Module 6.5 app. The Module 7 deploy
  artifact chain begins in Video 2 with the repo-root `app.py` Space entry point (imports `medassist.app.
  main` and reuses `respond` via `deploy.space_app.build_demo`, exposes `demo`) and a pinned
  `requirements.txt`, which the rest of the module grows (README frontmatter, env-only secrets, hardware
  + index rebuild, per-session state, the Dockerfile, the live scored share).

- **app_artifact_in** = [`build_medassist`, `build_researcher`, `research`, `build_agent`, `trace`,
  `audit_handler`, `respond`, `demo`, `main`, `get_settings`] (the finished Module 6.5 app, copied in).
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; concept slide only). The named TARGET
  the module builds toward is the repo-root deploy layer (`app.py` entry point + pinned
  `requirements.txt`, first written in Video 2), stated on the deck so the learner carries the
  destination forward.

(This is the demo/slide-only case named in CLAUDE.md: a slides-only concept video has only
`before/slides/`. sub_folders = [slides]. No notebook, so the 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_7/video_1/before/slides/`), presented on camera, not filled in. There
is no after/slides. One concept ("a finished app that only runs on your laptop is not yet a shipped
product; a Hugging Face Space packages the same Gradio app into a public, hosted URL without you
managing servers, and that hosting forces a few new realities the module then solves"), taught with the
two diagrams above. The deck is short (~13 slides) because it is a concept opener and the module map: it
frames the felt problem, delivers the two diagrams, and previews the deploy artifacts and hosting
realities mapped to videos. Full slide content, slide by slide, is below (this is the descriptive
content `/build-video` turns into the HTML deck; do not re-outline, build these slides).

### Slide 1 - Title and hook
- Title: "What a Hugging Face Space Is"
- Body: "MedAssist is finished. Over six modules we built a two-agent medical chatbot that reasons,
  retrieves from a medical library, remembers, stays within guardrails, and keeps a full audit trail,
  all behind one Gradio window. There is just one problem: it runs on my laptop, and only my laptop. If
  a colleague asks for the link, I have nothing to send. In this module we fix that the simplest way the
  ecosystem offers, a Hugging Face Space, and put the exact same app on the internet at a URL anyone can
  open. This first video answers one question: what is a Space?"
- Visual: the MedAssist Gradio window on a single laptop, with a colleague figure outside it holding a
  phone and a speech bubble "send me the link?" and a small red x. No diagram (the diagram is Slide 7).

### Slide 2 - Where we are on the journey
- Title: "Six modules of building, now one module of shipping"
- Body (three short lines):
  - "Modules 1 to 3: the chat app, the agent and tools, the retrieval brain."
  - "Modules 4 to 6.5: one integrated agent, fine-tuned helpers, a researcher sub-agent, observability
    and the audit trail."
  - "Module 7: take that finished app off the laptop and put it on the internet as a public Hugging Face
    Space."
- Visual: a journey strip (M1 to M3 box -> M4 to M6.5 box -> M7 box), the M7 box highlighted and
  labelled "deploy." No new diagram (callback only).

### Slide 3 - The problem, felt: a finished app nobody else can open
- Title: "It works. Nobody else can use it."
- Body: "Here is the uncomfortable truth at the end of Module 6.5. Everything works. The bot answers, it
  cites the corpus, it remembers, it stays in scope, every test is green. And the only way anyone other
  than me can use it is to clone the repo, install the dependencies, set my keys, and run it on their own
  machine. That is not a product anyone can use. A real product has a URL. You send someone a link and
  they are using it ten seconds later, on their phone, with nothing installed."
- Visual: split image. LEFT, the laptop running MedAssist with a green "works" tag. RIGHT, three people
  with empty browser tabs and a big "?" because there is no address to type. No diagram yet (the diagrams
  are Slides 7 and 8).
- On-camera note: keep this concrete and felt. The learner just spent six modules building this; the
  point that lands is "and still, no one else can open it."

### Slide 4 - The problem, felt: the old way of shipping is a lot of work
- Title: "Shipping it yourself is a second job"
- Body: "You could do it the traditional way. Rent a virtual machine. Install Python and the system
  packages. Configure a web server and a reverse proxy. Open a port, get a domain, add HTTPS. Keep it
  patched, keep it up, restart it when it falls over. None of that is building MedAssist; it is running a
  little ops team. For a course, for a demo, for most real apps, that is the wrong amount of work just to
  get a URL. We want the URL without the ops."
- Visual: a cluttered diagram-free vignette of server chores (a VM icon, nginx, a lock for HTTPS, a
  wrench for patching) with a tired figure, captioned "all of this, just to share a link." No diagram
  (the diagrams are Slides 7 and 8).
- On-camera note: this is the felt pain that motivates the Space; name it as "the URL without the ops",
  the phrase the Space pays off on Slide 5.

### Slide 5 - Naming the thing: what a Hugging Face Space is
- Title: "A Space: a hosted app built from a git repo"
- Body: "A Hugging Face Space is exactly the URL without the ops. It is a hosted application that the
  platform builds and runs FROM a git repository. You push your repo, the platform reads a small
  configuration block, installs your dependencies, runs your app, and gives it a public address on
  hardware you choose. You do not rent a server, configure a web server, or manage HTTPS. The platform
  does the running; you do the pushing. And critically, the app you push is the SAME Gradio MedAssist,
  we package it, we do not rewrite it."
- Visual: a single clean definition card "a Space: a hosted app the platform builds and runs from your
  git repo, on hardware you pick, at a public URL, no server to manage." No diagram.
- On-camera note: this is the hinge of the video; say "a Space is a hosted app built from a git repo"
  clearly, it is the thesis of the whole module.

### Slide 6 - The idea: we package the app, the platform runs it
- Title: "The shift: from an app I run to a repo a platform runs"
- Body: "Here is the mental move. We stop thinking of MedAssist as an app I launch on my machine and
  start thinking of it as a repository a platform launches for me. To make that work I add a few deploy
  files: an entry point app.py the build runs, a pinned requirements.txt so the build is reproducible, a
  README.md whose YAML header configures the Space, and env-based secret reading so my keys come from the
  environment instead of the code. The bot's brain does not change at all. We add a wrapper, not a
  rewrite, and we start in the very next video."
- Visual: a single repo icon with the deploy files listed (app.py, requirements.txt, README.md, env
  secrets) and an arrow "git push" into a cloud labelled "Space (platform builds and runs it)." The full
  picture is the next two slides. No new diagram yet.
- On-camera note: name the deploy files here so the learner hears the targets before the anatomy diagram.

### Slide 7 - The first diagram: laptop to a public Space
- Title: "Before and after: laptop to a public URL"
- Body: "Here is the whole move in one picture. On the left, Module 6.5 as it really is: the finished
  MedAssist, the Gradio window and the full brain behind it, running on one laptop, keys typed in
  locally, and a colleague outside with no way in. On the right, where Module 7 takes us: the exact same
  window and the exact same brain, now inside a Hugging Face Space built from a git push, reached by many
  browser tabs over one public URL, with the keys supplied as Space Secrets and the corpus rebuilt on
  start. We do not change the bot. We package it and let the platform serve it."
- Visual: THE first diagram of this video.
  - `<!-- DIAGRAM: laptop_to_public_space -->`
  - [View diagram](video_1/diagrams/laptop_to_public_space.mmd)
  - This is the first primary teaching device. A before/after split: LEFT, the laptop with the Gradio
    window (`app.py respond()` / `demo`) and the unchanged inherited brain (`build_medassist`,
    `build_researcher` / `research`, `build_agent`, RAG, mem0, guardrails, `trace`, `audit_handler`),
    keys via getpass, a colleague locked out; RIGHT, the SAME window and brain inside a "Hugging Face
    Space (built from a git repo)" cloud fed by `git push`, many visitor tabs over one public URL, keys
    as Space Secrets, corpus rebuilt on the ephemeral fs. Full description in the Diagram index above.
- On-camera note: point at the LEFT panel first and let the lock-out land before revealing the RIGHT;
  stress "same window, same brain, we only change where it runs."

### Slide 8 - The second diagram: the anatomy of a Space and the two SDK types
- Title: "A Space is a git repo, in one of two flavors"
- Body: "So what is actually in a Space? It is a git repo with a few deploy files: app.py the platform
  runs, a pinned requirements.txt, and a README.md whose YAML header configures everything. That header
  picks one of two flavors. The simple one is the managed Gradio SDK Space: you say sdk: gradio and the
  platform builds and runs your Gradio app for you. The powerful one is a Docker SDK Space: you write a
  Dockerfile and the platform runs your container on port 7860, for when you need custom system packages
  or a specific setup. Same app either way; one is hands-off, one is full control."
- Visual: THE second diagram of this video.
  - `<!-- DIAGRAM: space_anatomy_two_sdks -->`
  - [View diagram](video_1/diagrams/space_anatomy_two_sdks.mmd)
  - This is the second primary teaching device. A central "a Space is a git repo" box listing the deploy
    files with the video that adds each, branching into the two SDK types (managed Gradio SDK with its
    frontmatter fields; Docker SDK with a Dockerfile and app_port 7860), surrounded by three "hosting
    realities" cards (hardware tier v5, ephemeral filesystem v5, many users v6) and a v8 live-URL banner.
    Full description in the Diagram index above.
- On-camera note: walk the two branches once, slowly; the point is the learner sees that "a Space" is
  not magic, it is a repo plus a tiny config that names which runtime the platform should use.

### Slide 9 - The deploy files: what each one is for
- Title: "The files that make a repo a Space"
- Body: "Look closer at the deploy files, because each is a video in this module. app.py is the entry
  point the build runs by default, and ours just imports the finished Gradio app and exposes it. The
  requirements.txt pins every dependency to an exact version so the build is reproducible, no surprise
  upgrades. The README.md carries a YAML frontmatter block at the very top, the configuration the build
  reads: which SDK, the Gradio version, which file is the entry point, the Python version, the hardware
  tier. And env-based secret reading means the app pulls its keys from the environment, never from the
  code that lives in a public repo."
- Visual: a four-row mini table (file -> what it does -> video), rows for app.py entry point (v2),
  requirements.txt pins (v2), README.md YAML frontmatter (v3), env secrets (v4). No new diagram (a
  labelled list; the anatomy diagram is Slide 8).

### Slide 10 - The hosting realities: what changes when many strangers can open it
- Title: "Hosting is not free of new problems"
- Body: "Putting the app on the internet creates problems that simply do not exist on your laptop, and
  the rest of the module is solving them. You pick a hardware tier, and since MedAssist's heavy lifting
  is a remote API call, a CPU tier like cpu-upgrade is the right, cheap choice. The Space filesystem is
  ephemeral: it resets every time the Space restarts, so the local FAISS index does not survive and has
  to be rebuilt on start or kept in durable storage. And many strangers use it at once, so each session
  must stay separate and a stranger's upload, which could be private medical information, must never land
  in the shared index. None of these existed when only I ran the app."
- Visual: a three-row mini table (reality -> what to do -> video), rows for hardware tier (cpu-upgrade,
  v5), ephemeral filesystem (rebuild the index on start, v5), many users (per-session gr.State + isolate
  uploads, v6). No new diagram (a labelled list).
- On-camera note: stress that these are HOSTING problems, not bot problems; the bot is finished, the work
  left is making it safe to host.

### Slide 11 - The payoff: MedAssist live at a public URL, scored
- Title: "Where this lands: a link anyone can open"
- Body: "And then we close the loop. In the last video of the module the public Space is the finished
  product: we run the same probe set inside the live hosted app and we share the URL. That is the moment
  the laptop-only app becomes the thing the very first demo of the course promised, MedAssist working in
  a browser anyone can open, on their phone, with nothing installed. The same Gradio window you have seen
  since Module 1, now at an address you can send to anyone."
- Visual: a compact strip, "laptop app (M6.5) -> package as a Space (v2 to v7) -> live at a public URL,
  scored and shared (v8)", with a small note "the Gradio window has been the front end since Module 1
  and is exactly what gets deployed." No new diagram (a labelled strip).

### Slide 12 - Honest note: a public Space is not for regulated data
- Title: "What a public Space is and is not for"
- Body: "One honest caveat so nobody over-trusts a public Space. A Space is excellent for reach: a URL
  anyone can open, almost no ops. But it is a public, third-party-hosted environment, and that is not
  where genuinely regulated medical data should live. For real privacy and control you keep the model and
  retrieval inside your own AWS account, which is the Module 7 epilogue (a public Space front end calling
  Bedrock) and, fully, the in-account HIPAA-ready deployment in Module 8. A Space gets MedAssist in front
  of people quickly; it does not make it compliant."
- Visual: a small two-row table, "a Space gives you -> reach, a public URL, almost no ops" and "a Space
  is not -> where regulated data should live (that is the Bedrock epilogue and Module 8)", with a "ship
  to share, not to handle PHI" tag. No new diagram.
- On-camera note: this keeps the teaching honest and sets up exactly why the epilogue and Module 8 exist.

### Slide 13 - Where we go next
- Title: "Next: prepare the app for a Space"
- Body: "Enough framing. In the next video we make the first move real: we prepare MedAssist for a Space.
  We add the entry point app.py that imports the finished Gradio app and exposes it, and a pinned
  requirements.txt so the build is reproducible, then we prove it launches locally under the Gradio SDK.
  Nothing about the bot changes, that is the point, we are packaging the app we already have so a platform
  can build and run it."
- Visual: the laptop-to-public-Space diagram with a "you are here" marker on the LEFT panel and an arrow
  toward the RIGHT panel labelled "Video 2: prepare the app (app.py entry point + pinned
  requirements.txt)." No new diagram (callback to the Slide 7 diagram).

## Deliverables

- **Before slides (HTML deck)**: `module_7/video_1/before/slides/` (the ~13-slide concept deck above;
  before side only, no after/slides)
- **Diagram 1**: `plans/module7/video_1/diagrams/laptop_to_public_space.mmd` (built by `/build-diagrams`
  from the Diagram index, rendered to PNG for the deck)
- **Diagram 2**: `plans/module7/video_1/diagrams/space_anatomy_two_sdks.mmd` (built by `/build-diagrams`
  from the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-only concept video; the app is unchanged from finished Module 6.5.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 2: hook, where we are on the journey | 3 min | Slides (presented) |
| Slides 3 to 5: the problem felt (app nobody else can open, the ops cost) and naming a Space | 6 min | Slides (presented) |
| Slides 6 to 8: package not rewrite, the two diagrams (laptop to Space, Space anatomy + two SDKs) | 8 min | Slides + 2 diagrams |
| Slides 9 to 11: the deploy files and hosting realities mapped to videos, the payoff | 5 min | Slides (presented) |
| Slides 12 to 13: honest data-boundary caveat, bridge to Video 2 | 3 min | Slides (presented) |
| **Total** | **~25 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only concept video: sub_folders = [slides]. There is no concept
notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no cells, no `# None`
teaching cells, and no 4-beat concept arc in notebook form. The two teaching devices are the
laptop-to-public-Space before/after diagram (Slide 7) and the Space-anatomy-with-two-SDKs diagram
(Slide 8), both indexed in the Context section. The 4-beat arc, the bare `# None` rule, and Beat 4
app-continuity all apply only when `notebooks` is a declared sub-folder, which it is not here. The next
Module 7 video that ships code is Video 2 (prepare-the-app); the first deploy code arrives with that
build (the repo-root `app.py` Space entry point and a pinned `requirements.txt`).

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: frame the deploy problem (a finished app that only runs
      on the laptop is not yet a shipped product) and define what a Hugging Face Space is (a hosted app
      the platform builds and runs from a git repo), previewing the two SDK types, the hardware tiers,
      and the hosting realities solved across videos 2 to 8 (slides-only concept video).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (slides-only concept video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out == the finished
      Module 6.5 symbols (no delta), with the reason (concept slide; Module 7 deploy code starts in
      Video 2 with the repo-root app.py entry point + pinned requirements.txt); matches DoD V1.0.
- [ ] before/app == prior after/app continuity recorded: Module 7 app dir is a byte-for-byte copy of the
      finished Module 6.5 app; this video changes nothing, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (13 slides), not just an outline.
- [ ] Exactly two diagrams, each indexed in Context with all three fields (slug, path, description):
      laptop_to_public_space.mmd and space_anatomy_two_sdks.mmd, both under
      plans/module7/video_1/diagrams/.
- [ ] The two `<!-- DIAGRAM: -->` placeholders (Slides 7 and 8) match the two diagram-index entries
      (2 placeholders, 2 indexed diagrams).
- [ ] Diagram 1 shows the before (the finished MedAssist on one laptop, colleague locked out, keys via
      getpass) and after (the same window and unchanged brain inside a Space built from git push, many
      tabs over one public URL, keys as Space Secrets, corpus rebuilt on the ephemeral fs); Diagram 2
      shows the Space-as-git-repo anatomy branching into the Gradio SDK and Docker SDK types with the
      three hosting realities (hardware v5, ephemeral fs v5, many users v6) and a v8 live-URL banner.
- [ ] Problem-first framing present: the app works yet nobody else can open it (Slide 3) and the
      traditional self-hosting path is a second job (Slide 4); the gap is felt before the Space is
      introduced as "the URL without the ops" (Slide 5).
- [ ] "A Space is a hosted app built from a git repo" named explicitly (Slide 5) and the
      package-not-rewrite shift introduced (Slides 6 to 8), naming the deploy files (app.py,
      requirements.txt, README.md frontmatter, env secrets) and the two SDK types.
- [ ] The deploy files and hosting realities are mapped to the Module 7 videos (Slides 9 to 10: app.py +
      pins v2, README frontmatter v3, secrets v4, hardware + ephemeral fs v5, many users + uploads v6,
      Docker SDK v7) and the v8 live-and-scored payoff is stated (Slide 11).
- [ ] Honest data-boundary caveat present: a public Space is for reach, not for regulated data, which is
      why the Bedrock epilogue and the in-account Module 8 deployment exist (Slide 12).
- [ ] Module 6.5 symbols named by exact name where referenced (build_medassist, build_researcher /
      research, build_agent, trace, audit_handler, respond, demo, main, get_settings), and the deploy
      target named in App Delta as produced from Video 2 on (repo-root app.py entry point + pinned
      requirements.txt).
- [ ] Medical scope framed as informational, not diagnostic; the felt-pain example is sharing access to
      the finished medical chatbot, and the data-boundary slide stresses a public Space is not where
      regulated/PHI medical data should live.
- [ ] Stack named matches the manifest (no NEW runtime library for the bot; LangGraph, LiteLLM, mem0,
      FAISS, Pinecone + Haystack, the tracing hooks, the guardrails, Gradio inherited; OpenAI gpt-4o-mini
      via LiteLLM reached as a Space Secret); the platform concepts are Hugging Face Spaces (Gradio SDK,
      Docker SDK, hardware flavors, ephemeral disk / Storage Buckets, Space Secrets); no SageMaker /
      get_execution_role on the main track; Bedrock named only for the epilogue road, AWS-native for
      Module 8, neither used here.
- [ ] No branding: no external training-company names appear anywhere in the slide content.
- [ ] Recording timing reasonable for one video (~25 min, within 20 to 40 for a concept opener).
- [ ] Wrap-up bridges to Video 2 (prepare the app for a Space: the app.py entry point + pinned
      requirements.txt, proven to launch locally).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators in
      authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/docs/hub/spaces-config-reference
   - a Space is configured through the YAML block at the top of the README.md at the repo root; `sdk`
   can be `gradio`, `docker`, or `static`, with `sdk_version`, `app_file`, and `python_version` fields.
   Grounds the Slide 5 definition (a Space is a hosted app built from a git repo, configured by a README
   YAML header), the Slide 8 anatomy diagram (the frontmatter fields), and the two-SDK-type framing. The
   built reference_app/module7/README.md frontmatter matches this (sdk: gradio, sdk_version: 6.19.0,
   app_file: app.py, python_version: "3.12", suggested_hardware: cpu-upgrade).
2. https://huggingface.co/docs/hub/spaces-sdks-docker
   - Docker Spaces let users go beyond the limits of the standard managed SDKs (FastAPI, Go endpoints,
   custom ML Ops tools), running a container the platform serves. Grounds the Slide 8 second SDK branch
   (Docker SDK Space = full control, a Dockerfile on app_port 7860) and the v7 escape-hatch preview.
3. https://www.tanishq.ai/ (Gradio + HuggingFace Spaces tutorial)
   - HuggingFace Spaces is a free-to-use platform for hosting machine-learning demos and apps, with a
   default CPU environment, deployed directly from a repo. Grounds the Slide 1 to 5 framing that a Space
   hosts the same Gradio app from a git repo without you managing a server, and the Slide 10 note that a
   CPU tier is the realistic default.
4. https://huggingface.co/docs/hub/en/spaces-storage
   - Space disk is ephemeral: its content is lost when the Space restarts or is stopped; to persist data
   beyond the Space lifetime you attach durable storage (Storage Buckets). Grounds the Slide 7 "corpus
   rebuilt on start" note and the Slide 10 ephemeral-filesystem reality mapped to v5 (rebuild the FAISS
   index on start, since the gitignored corpus is not pushed to the public repo).
5. https://huggingface.co/docs/hub/spaces-gpus
   - a Space can be upgraded to CPU or GPU hardware tiers via Settings (or the README frontmatter), with
   free upgrades available for community demos. Grounds the Slide 10 hardware-tier reality (pick a tier;
   MedAssist is CPU-bound because inference is a remote API call, so cpu-upgrade) mapped to v5 and the
   suggested_hardware field in the Slide 8 anatomy diagram.
6. https://www.gradio.app/guides/queuing
   - every Gradio app has a built-in queuing system that scales to many concurrent users; you control
   concurrency with queue settings. Grounds the Slide 10 many-users hosting reality (per-session state +
   queue concurrency) mapped to v6, and the Slide 8 "many users at once" card.
7. https://www.gradio.app/guides/state-in-blocks
   - in Gradio Blocks, values can be shared across all users (module-level) or held per user; per-user
   data must live in session state so one user's data does not leak to another. Grounds the Slide 10
   upload-isolation reality (per-session gr.State, a stranger's upload must not enter the shared index)
   mapped to v6 and the data-safety framing of the medical scope.
