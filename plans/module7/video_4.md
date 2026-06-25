# Module 7 Video 4: Manage Secrets and API Keys - Build Plan

sub_folders: [app, notebooks, slides]
slug: manage-secrets

## Context

Module 7 takes the finished MedAssist (the two-agent, RAG-backed, audited chatbot behind the Gradio
window) off the instructor's laptop and onto the public internet as a Hugging Face Space. Video 2
prepared the app (a clean `app.py` entry point that reuses `medassist.app.respond` and a pinned
`requirements.txt`). Video 3 added the Space `README.md` YAML frontmatter (`sdk: gradio`,
`app_file: app.py`, `sdk_version`, `python_version`, `title`, `emoji`, `colorFrom`, `colorTo`,
`pinned`), then created the Space and pushed the repo with git so MedAssist comes live at a public
URL. The bot's brain is unchanged; Module 7 only wraps a hosted, multi-user shell around the same
window.

But there is a problem the moment the repo goes public. MedAssist needs an OpenAI key (and a serper
key, a Pinecone key, Langfuse keys) to do anything. On the laptop those keys lived in a local `.env`
or were typed into `getpass`. A public Space is a PUBLIC git repo: anyone can read every file. If a
key is written anywhere in the source, it is now published to the entire internet, and OpenAI keys
are among the most frequently leaked and most aggressively exploited credentials on GitHub. The
felt pain: the deployed app either has no keys and cannot answer, or it has a key hardcoded and that
key is now compromised. Neither is acceptable.

This video fixes that the way the ecosystem intends: every API key is read from the ENVIRONMENT at
runtime (never written in the repo), and on the Space those keys are set as Space SECRETS in the
Settings page (private, unreadable after set, not copied to duplicated Spaces). The app already reads
keys from `os.environ` via the inherited `medassist.config.get_settings`. This video makes that
discipline explicit and deploy-safe: it adds a single named list of the secrets the deployed app
needs (`REQUIRED_SECRET_ENV_VARS`, `OPTIONAL_SECRET_ENV_VARS`), an explicit fail-fast gate
`require_secret(name)` that turns "the OPENAI_API_KEY Secret was not set on the Space" into one
obvious error instead of a deep provider failure, and a `.env.example` that documents every secret
name (with empty placeholders) so the secret set is discoverable and the real `.env` can stay
gitignored and uncommitted.

The key insight the learner leaves with: a secret is data, not code. It belongs in the environment,
injected at runtime, never in the repo. On a public host you split the world into the public code
(committed, readable by all) and the private secrets (set out-of-band in the host's secret store,
delivered to the process as environment variables). `.env.example` is the contract that lists WHICH
secrets are needed without ever holding their values; a fail-fast gate makes a missing secret a clear
error instead of a confusing crash.

**Coordination with Video 3**: Video 3 hands forward the live Space: `app.py` (the entry point from
v2, serving `demo = build_demo()`), the pinned `requirements.txt`, and the `README.md` with the
`sdk: gradio` + `app_file: app.py` frontmatter, plus the inherited `medassist` package whose
`config.get_settings()` already reads `OPENAI_API_KEY` / `SERPER_API_KEY` / `PINECONE_API_KEY` from
`os.environ`. So `before/app` of this video equals Video 3 `after/app` byte-for-byte.
`app_artifact_in` of this video equals `app_artifact_out` of Video 3: `app.py` (the Space entry
point), `requirements.txt` (pinned), `README.md` (Space frontmatter), and the inherited
`medassist.config.get_settings` / `medassist.config.Settings` / `medassist.app.respond`.

**Coordination with Video 5**: This video hands forward an app whose secrets are env-only and
documented (`config.require_secret`, `config.REQUIRED_SECRET_ENV_VARS`,
`config.OPTIONAL_SECRET_ENV_VARS`, `.env.example`). Video 5 (hardware-and-persistence) builds on the
same `config` and the same `app.py launch()` path: it picks a hardware tier in the `README.md`
(`suggested_hardware`) and makes the FAISS index restart-safe on the ephemeral Space filesystem
(`medassist.deploy.startup.ensure_index_ready`). Secrets-before-persistence is the build order: the
app must be able to authenticate before we worry about where its data lives.

**Key decisions:**
- **Environment**: local + Google Colab for the concept notebook; the deploy target is a public
  Hugging Face Space (Bedrock only in the epilogue). The notebook teaches the env/secret pattern with
  no live key and no live deploy; the actual Space-Secrets setup is the on-camera step against the
  live Space (the manual V-rows).
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (from Module 2 on). The model is reached through the
  inherited `config.get_settings().model_id`; this video does NOT make a live model call to teach
  secret loading. It reads and validates env vars.
- **Library choices**: NO new runtime library this video. Standard-library `os` is the whole
  mechanism (`os.environ.get`). The notebook optionally shows `python-dotenv` (`dotenv` 1.0+) ONLY
  to illustrate loading a local `.env`, but the app does not depend on it on the Space (the Space
  injects secrets as env vars directly). Web-verified June 2026: secrets are plain environment
  variables on Gradio/Docker Spaces, read with `os.environ` / `os.getenv`.
- **Dataset / source choices**: none loaded this video (a config/secrets video). The MedQA corpus
  stays referenced from repo-root `assets/medical_textbooks/` by the retrieval code, untouched here.
- **App artifact**: carried IN = `app.py` (Space entry), `requirements.txt` (pinned), `README.md`
  (Space frontmatter), `medassist.config.get_settings`, `medassist.config.Settings`,
  `medassist.app.respond`. Produced OUT = `medassist.config.require_secret`,
  `medassist.config.REQUIRED_SECRET_ENV_VARS`, `medassist.config.OPTIONAL_SECRET_ENV_VARS`, and a
  `.env.example` documenting every secret name.
- **Diagram index**:
  - Diagram slug: `key-in-repo-leaks.mmd`
  - Diagram path: `plans/module7/video_4/diagrams/key-in-repo-leaks.mmd`
  - Description: the felt-pain picture. TOP row, the laptop world (safe): a box "your laptop" holding
    "config reads key" with a small private "local .env (gitignored)" feeding the key in; an arrow to
    "OpenAI API" labeled "authenticated, works". MIDDLE row, the broken move to a public Space:
    a developer hardcodes `OPENAI_API_KEY = "sk-..."` into a source file, then `git push` to the
    PUBLIC Space repo (draw a globe/"anyone can read every file" badge over the repo). RED arrows
    fan out from the published file to three actors: "scrapers / secret scanners", "strangers", "bots"
    each labeled "read the key in seconds". A red box: "key compromised -> revoke and rotate, bill
    runs up". BOTTOM, the takeaway banner: "a secret committed to a public repo is published to the
    whole internet. OpenAI keys are among the most leaked and exploited credentials on GitHub." Caption:
    the key must NEVER be in the code.
  - Diagram slug: `secrets-as-env-on-space.mmd`
  - Diagram path: `plans/module7/video_4/diagrams/secrets-as-env-on-space.mmd`
  - Description: the fix, the public-code / private-secret split. LEFT, the PUBLIC git repo (committed,
    readable by all): boxes for `app.py`, `requirements.txt`, `README.md`, `medassist/config.py`
    (label "reads os.environ, holds NO key"), and `.env.example` (label "lists secret NAMES, empty
    values - a contract, not the keys"). A small "real .env" box drawn OUTSIDE the repo with a
    gitignore badge, "never committed". RIGHT, the Hugging Face Space: a "Settings -> Secrets" panel
    where the operator pastes OPENAI_API_KEY (label "private, unreadable after set, not copied to
    duplicated Spaces"). A solid arrow from Settings-Secrets to the running container labeled
    "injected as environment variables at runtime". Inside the container: `config.get_settings()` and
    `config.require_secret("OPENAI_API_KEY")` reading from `os.environ`, then an arrow to "OpenAI API"
    labeled "authenticated". A side note contrasts "Secrets (private, sensitive)" vs "Variables
    (public, non-sensitive, copied to duplicates)". Caption: code is public, secrets live in the
    Space's secret store and arrive as env vars; the repo never holds a key.

## App Delta

What `before/app/` already contains (== Video 3 `after/app/`, byte-for-byte):
- `app.py` (repo root): the Space entry point from v2, `demo = build_demo()` and a `launch()` path;
  imports must not launch a server or hit the network.
- `requirements.txt`: every runtime dependency pinned to an exact version (v2).
- `README.md`: the Space YAML frontmatter (`sdk: gradio`, `app_file: app.py`, `sdk_version`,
  `python_version`, `title`, `emoji`, `colorFrom`, `colorTo`, `pinned`) added in v3.
- `medassist/config.py`: `DEFAULT_MODEL_ID`, the `Settings` dataclass, and `get_settings()` which
  ALREADY reads `OPENAI_API_KEY`, `SERPER_API_KEY`, `PINECONE_API_KEY`, and the model id from
  `os.environ` (Module 1 / 3 inherited). `get_settings()` tolerates a missing key on import so the
  package imports cleanly with no environment set; each caller raises when it actually needs the key.
- `medassist/app.py` -> `respond()` (the inherited two-agent brain the Space serves), and the rest of
  the inherited `medassist` package (agents, RAG, memory, guardrails, tracing/audit), all unchanged.

What `after/app/` must add this video (all in `medassist/config.py` plus a repo-root `.env.example`):
- NEW module-level constants in `medassist/config.py`:
  - `REQUIRED_SECRET_ENV_VARS = ("OPENAI_API_KEY",)` - the secrets the deployed Space MUST have to
    function (the chat brain cannot answer without the OpenAI key).
  - `OPTIONAL_SECRET_ENV_VARS = ("SERPER_API_KEY", "PINECONE_API_KEY", "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY")` - secrets that enable extra capabilities (web search, remote RAG, the
    audit trail) but are not required to start. Keeping the names in one place lets a startup check
    confirm injection and keeps `.env.example` in sync.
- NEW function `require_secret(name) -> str` in `medassist/config.py`: returns `os.environ.get(name)`
  when present; raises a clear, actionable `RuntimeError` when missing, pointing the operator at the
  Space Settings -> Secrets page (not Variables) and at the local `.env`, and stating that no key is
  ever hardcoded in the repo. This is the explicit fail-fast "I need this secret NOW" gate the deploy
  uses; `get_settings()` still tolerates a missing key on import.
- NEW repo-root `.env.example`: a committed template documenting EVERY secret name
  (`OPENAI_API_KEY`, `SERPER_API_KEY`, `PINECONE_API_KEY`, `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY`, plus the non-secret overrides like `MEDASSIST_MODEL_ID`,
  `MEDASSIST_RETRIEVAL`) with EMPTY placeholder values, plus a header note "Copy to .env and fill in.
  Never commit .env." The real `.env` stays gitignored.
- No change to `app.py`, `requirements.txt`, `README.md`, `medassist/app.py respond()`, or any agent
  / RAG / memory / audit code. The bot's brain is unchanged; the secrets are read from the
  environment exactly as before, now with explicit names, a fail-fast gate, and a documented contract.

Beat 4 builds on the Video 3 / inherited artifacts by exact name: it grows the SAME
`medassist/config.py` that holds `get_settings()` and the `Settings` dataclass; `require_secret`
reads `os.environ` exactly as `get_settings()` does; the deployed `app.py` (v2/v3) and `respond` are
referenced but unchanged. The new `.env.example` mirrors the secret names `get_settings()` reads.

app_artifact_in: `app.py` (Space entry, v2/v3), `requirements.txt` (pinned, v2), `README.md` (Space
frontmatter, v3), `medassist.config.get_settings`, `medassist.config.Settings`, `medassist.app.respond`
app_artifact_out: `medassist.config.require_secret`, `medassist.config.REQUIRED_SECRET_ENV_VARS`,
`medassist.config.OPTIONAL_SECRET_ENV_VARS`, and a repo-root `.env.example` documenting every secret name

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(read every key from the environment, set them as Space Secrets, never put a key in the repo):
- Slide 1: Title hook - "Manage Secrets and API Keys." Subtitle: the deployed app needs keys, but the
  repo is now public.
- Slide 2: The problem felt - on the laptop the key was in a local `.env` or typed into getpass. A
  public Space is a PUBLIC git repo: anyone can read every file. A key written anywhere in the source
  is published to the whole internet, and OpenAI keys are among the most leaked and exploited
  credentials on GitHub. Present `key-in-repo-leaks.mmd`.
- Slide 3: The rule - a secret is DATA, not code. Code is public (committed); secrets are private,
  injected at runtime as environment variables. Never hardcode a key.
- Slide 4: The fix on a Space - set each key in Settings -> Secrets (private, unreadable after set,
  not copied to duplicated Spaces); the Space injects them as env vars; the app reads them with
  `os.environ.get(...)`. Contrast Secrets (private, sensitive) vs Variables (public, non-sensitive).
  Present `secrets-as-env-on-space.mmd`.
- Slide 5: The contract and the bridge - `.env.example` lists WHICH secrets are needed (names only,
  empty values), the real `.env` stays gitignored, and a fail-fast `require_secret` gate turns a
  missing secret into one clear error. Next video: now that the app can authenticate, we pick
  hardware and make its data survive the ephemeral Space filesystem.

## Deliverables

- **Before notebook (unsolved)**: `module_7/video_4/before/notebooks/manage_secrets.ipynb`
- **After notebook (solved)**:    `module_7/video_4/after/notebooks/manage_secrets.ipynb`
- **Before app (full copy)**:     `module_7/video_4/before/app/`  (== Video 3 after/app, byte-for-byte)
- **After app (full copy)**:      `module_7/video_4/after/app/`   (adds require_secret + secret-name constants in medassist/config.py + a repo-root .env.example)
- **Before slides (HTML deck)**:  `module_7/video_4/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - a key in a public repo is published to the world | 6 min | Problem markdown + naive "hardcoded key" demo (runnable, shows the danger) |
| Section 2: The secrets diagrams (the leak; public code / private secret split) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - read a secret from os.environ and fail fast when missing | 8 min | Beat 3, live-fill # None |
| Section 4: App build - require_secret + secret-name constants in config.py + .env.example | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 5 | 3 min | Markdown |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (read every API key from the environment, set them as Space Secrets, never put
a key in the repo), taught with the full 4-beat arc. Setup cells are fully runnable in both before and
after. Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Manage Secrets and API Keys 🔑

In the last video MedAssist went live as a public Hugging Face Space: a hosted app built from a git
repo, answering at a public URL. But a public Space is a PUBLIC git repo, and MedAssist needs API keys
(OpenAI for the chat, serper for web search, Pinecone for remote retrieval, Langfuse for the audit
trail). On the laptop those keys lived in a local `.env` or were typed into getpass. The moment the
repo is public, anyone can read every file in it.

In this video you will:
- Feel why a key written anywhere in the source is a disaster once the repo is public.
- Learn the rule: a secret is DATA, not code. It belongs in the environment, injected at runtime,
  never in the repo.
- Read keys from `os.environ` and fail FAST with a clear error when a required secret is missing.
- Add MedAssist's secret contract: a named list of required and optional secrets, a `require_secret`
  gate, and a `.env.example` that documents WHICH secrets are needed without ever holding their values.

The big idea: split the world into public code (committed, readable by all) and private secrets (set
in the Space's Secrets store, delivered to the process as environment variables). The repo never holds
a key.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This is a config/secrets video, so we need almost nothing: the whole mechanism is the standard-library
`os` module reading environment variables. We optionally install `python-dotenv` only to show how a
local `.env` is loaded on a laptop; on the Space the secrets are injected as env vars directly, so the
app does not depend on dotenv there. We set a throwaway OPENAI_API_KEY with getpass so the demos have
something to read, but no live model call is made in this notebook. These setup cells are fully
runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q python-dotenv==1.0.1
```

## Cell 3 - Code: Imports + a throwaway key via getpass (runnable setup)

```python
import os
import getpass

# Set a THROWAWAY value so the demos below have a key to read. No live OpenAI call is made in this
# notebook - we are teaching how secrets are loaded and validated, not calling the model.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key (a throwaway is fine here): ")

print("environment ready; OPENAI_API_KEY is set:", bool(os.environ.get("OPENAI_API_KEY")))
```

## Cell 4 - Markdown: Beat 1 - the problem (a key in a public repo)

```markdown
## Section 1: The problem - a key in a public repo is published to the world

On the laptop it was tempting to just paste the key into the code to "make it work". That was already
bad practice, but it was your machine. Now the Space is a PUBLIC git repo: every file is readable by
anyone on the internet. A key written anywhere in the source is no longer hidden - it is published.
OpenAI keys are among the most frequently leaked and most aggressively exploited credentials on
GitHub; scanners find them within seconds of a push, and the bill runs up on your account.

<!-- on camera: make this visceral. Show a hardcoded key in a string. Point out that pushing this to a
public Space repo means anyone can copy it. Stress that even deleting it later does not help - it is
in the git history. The only fix after a leak is to REVOKE and rotate the key. So we never write it in
the first place. -->
```

## Cell 5 - Code: Beat 1 naive demo (runnable, shows the danger)

```python
# The dangerous pattern: a key literal sitting in the source. If this file is in a PUBLIC repo, the key
# is published to the whole internet. (This is a fake placeholder, never a real key.)
LEAKED_STYLE_KEY = "sk-THIS-WOULD-BE-A-REAL-KEY-IF-YOU-HARDCODED-IT"

# A quick scan like the bots run against public repos: does this look like a committed secret?
import re
looks_like_key = bool(re.search(r"sk-[A-Za-z0-9]", LEAKED_STYLE_KEY))
print("a scanner would flag this file as containing a key:", looks_like_key)
print("if this were a real key in a public Space repo, it is now compromised - revoke and rotate.")
# The lesson: never let a key literal exist in the source at all.
```

## Cell 6 - Markdown: Beat 2 - the leak diagram

```markdown
## Section 2: Secrets, in two diagrams (diagram first)

Before any code, picture what actually goes wrong. The first diagram shows the leak: a key hardcoded
in a file, pushed to a public Space repo, read by scanners and strangers within seconds.

<!-- DIAGRAM: key-in-repo-leaks -->

The diagram shows the safe laptop world up top, then the broken move: a hardcoded key pushed to a
public repo, read by scanners, strangers, and bots, ending in a compromised key. The takeaway: the key
must never be in the code.
```

## Cell 7 - Markdown: Beat 2 - the public-code / private-secret split diagram

```markdown
The second diagram shows the fix: split the world into PUBLIC code and PRIVATE secrets. The repo holds
only code (and a `.env.example` that lists secret NAMES, never values). The keys live in the Space's
Settings -> Secrets store and are injected into the running container as environment variables.

<!-- DIAGRAM: secrets-as-env-on-space -->

The diagram shows the public git repo (code + an empty .env.example) on the left, the Space's
Settings -> Secrets panel on the right, and an arrow injecting the secrets into the container as env
vars, where `config.require_secret(...)` reads them from `os.environ`. Code is public; secrets arrive
at runtime; the repo never holds a key.
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (read from env, fail fast)

```markdown
## Section 3: Isolated demo - read a secret from the environment and fail fast

Let's build the core mechanic in isolation, with no MedAssist app involved. Reading a secret is just
`os.environ.get(name)`. The important addition is FAILING FAST: if a required secret is missing, we
want one clear, actionable error ("set this Secret in the Space Settings") instead of a confusing
crash deep inside a provider call ten function calls later. We also show the laptop side: a `.env`
file loaded with `python-dotenv` becomes the same environment variables, so the app reads keys the
same way locally and on the Space.

<!-- on camera: read a present var with os.environ.get; show it returns None when absent (no crash, but
silent); then write a tiny require helper that raises a clear RuntimeError naming the missing var.
Optionally load a throwaway .env with dotenv to show local and Space behaviour are identical (env vars
either way). -->
```

## Cell 9 - Code: Beat 3 - read a secret from the environment (bare # None)

```python
# Read a secret from the environment - the whole mechanism. Nothing MedAssist-specific here.
# 1. present = os.environ.get("OPENAI_API_KEY")         # returns the value, or None if unset
# 2. missing = os.environ.get("DEFINITELY_NOT_SET")     # returns None silently - no crash, but no key
# 3. print("present is set:", bool(present), "| missing is:", missing)
# 4. # silent None is the trap: the app limps on and fails later, far from the real cause
# None
```

## Cell 10 - Code: Beat 3 - a fail-fast require helper (bare # None)

```python
# Turn a missing secret into ONE clear error at the moment we need it (fail fast).
# 1. def require(name):
#        value = os.environ.get(name)
#        if not value:
#            raise RuntimeError(f"Required secret {name} is not set. On a Hugging Face Space, add it "
#                               f"under Settings -> Secrets (not Variables); locally set it in .env.")
#        return value
# 2. print("OPENAI_API_KEY present, length:", len(require("OPENAI_API_KEY")))
# 3. try:
#        require("DEFINITELY_NOT_SET")          # should raise the clear error
#    except RuntimeError as e:
#        print("clear error:", e)
# None
```

## Cell 11 - Markdown: Beat 3 - the local .env mirrors Space secrets (optional)

```markdown
On a Space the operator sets Secrets in the Settings page and the platform injects them as environment
variables. On a laptop you get the same environment variables from a local `.env` file loaded with
`python-dotenv`. Either way the app just reads `os.environ`. Let's prove a `.env` becomes env vars, so
the app code is identical locally and on the Space.

<!-- on camera: write a throwaway .env, load it with load_dotenv, show the value is now in os.environ.
Stress: this .env is NEVER committed; only .env.example (names, empty values) is committed. -->
```

## Cell 12 - Code: Beat 3 - load a local .env into the environment (bare # None)

```python
# Show that a local .env becomes the same environment variables the Space injects (never commit .env).
# 1. with open(".env", "w") as f:
#        f.write("DEMO_SECRET=from-a-local-dotenv-file\n")   # a throwaway local secret file
# 2. from dotenv import load_dotenv
#    load_dotenv(".env")                                      # loads the file into os.environ
# 3. print("DEMO_SECRET now in env:", os.environ.get("DEMO_SECRET"))
# 4. # On the Space we skip this step entirely: the Secret IS already an env var. Same os.environ read.
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Give MedAssist a real secret contract

Now we add this to MedAssist for real, in the SAME `medassist/config.py` that already holds
`get_settings()` and the `Settings` dataclass. `get_settings()` ALREADY reads every key from
`os.environ` - that part is correct and inherited. What deploy needs is to make the secret set
EXPLICIT and the failure mode CLEAR. Three additions, all in `config.py` plus one new file:
1. `REQUIRED_SECRET_ENV_VARS` and `OPTIONAL_SECRET_ENV_VARS`: name the secrets the deployed Space
   needs, in one place, so a startup check can confirm injection and `.env.example` stays in sync.
2. `require_secret(name)`: the explicit fail-fast gate the deploy calls when it actually needs a
   secret, raising a clear error that points at the Space Settings -> Secrets page.
3. a repo-root `.env.example`: the committed contract listing every secret name with empty values, so
   the real `.env` can stay gitignored and uncommitted.

<!-- on camera: emphasize we reuse the inherited get_settings/os.environ reads by exact name and do
NOT touch the bot's brain or app.py. require_secret is the explicit "I need it now" gate;
get_settings still tolerates a missing key on import so the package imports cleanly with no env. -->
```

## Cell 14 - Code: Beat 4 - the secret-name constants (bare # None)

```python
# Name the secrets the deployed Space needs, in one place (added to medassist/config.py).
# 1. REQUIRED_SECRET_ENV_VARS = ("OPENAI_API_KEY",)       # the chat brain cannot answer without this
# 2. OPTIONAL_SECRET_ENV_VARS = (                          # enable extras; not required to start
#        "SERPER_API_KEY",        # web search
#        "PINECONE_API_KEY",      # remote RAG
#        "LANGFUSE_PUBLIC_KEY",   # audit trail
#        "LANGFUSE_SECRET_KEY",
#    )
# 3. print("required:", REQUIRED_SECRET_ENV_VARS); print("optional:", OPTIONAL_SECRET_ENV_VARS)
# None
```

## Cell 15 - Code: Beat 4 - the require_secret gate in config.py (bare # None)

```python
# The explicit fail-fast gate the deploy uses (added to medassist/config.py, next to get_settings).
# def require_secret(name: str) -> str:
#     """Return the value of a secret env var, raising a clear error if it is missing."""
#     value = os.environ.get(name)                          # read from the environment, never a literal
#     if not value:
#         raise RuntimeError(
#             f"Required secret {name} is not set. On a Hugging Face Space, add it under "
#             f"Settings -> Secrets (not Variables); locally, set it in your .env. "
#             f"No API key is ever hardcoded in the repo."
#         )
#     return value
# None
```

## Cell 16 - Code: Beat 4 - the .env.example contract (bare # None)

```python
# Write the committed .env.example: secret NAMES with empty values, never any real key.
# (In the app this is a static repo-root file; here we write it to show its shape.)
# 1. env_example = "\n".join([
#        "# MedAssist - environment template. Copy to .env and fill in. Never commit .env.",
#        "OPENAI_API_KEY=",
#        "SERPER_API_KEY=",
#        "PINECONE_API_KEY=",
#        "LANGFUSE_PUBLIC_KEY=",
#        "LANGFUSE_SECRET_KEY=",
#        "MEDASSIST_MODEL_ID=gpt-4o-mini",   # a non-secret override, fine to show
#    ])
# 2. with open(".env.example", "w") as f: f.write(env_example + "\n")
# 3. print(open(".env.example").read())     # every name documented, every secret value empty
# None
```

## Cell 17 - Markdown: Beat 4 - confirm the contract holds

```markdown
Confirm the deploy contract without any live model call: every required and optional secret name in
the constants must appear in `.env.example` (so the documented set never drifts from what the code
reads), and `require_secret` must raise a clear error when a required secret is absent and return the
value when present. This is exactly what the unit test for this video checks
(`tests/unit/test_deploy_secrets.py`): a no-hardcoded-key scan of the source, an env-read check, the
require_secret error/value behaviour, and the `.env.example` documents-every-secret check.

<!-- on camera: print the names from the constants; assert each appears in .env.example; call
require_secret with the key set and unset to show the two outcomes; note the test also scans the whole
source for any sk- literal or hardcoded secret assignment. -->
```

## Cell 18 - Code: Beat 4 - assert the contract (bare # None)

```python
# Prove the contract: names documented, fail-fast works, no hardcoded key (no live model call).
# 1. names = REQUIRED_SECRET_ENV_VARS + OPTIONAL_SECRET_ENV_VARS
#    text = open(".env.example").read()
#    assert all(n in text for n in names), "every secret name must be documented in .env.example"
# 2. assert require_secret("OPENAI_API_KEY")          # present -> returns the value (set in setup)
# 3. os.environ.pop("OPENAI_API_KEY", None)
#    try:
#        require_secret("OPENAI_API_KEY"); print("FAIL: should have raised")
#    except RuntimeError as e:
#        assert "OPENAI_API_KEY" in str(e) and "Secret" in str(e); print("fail-fast OK:", e)
# 4. print("contract holds: names documented, fail-fast works, no key literal in the repo")
# None
```

## Cell 19 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: secrets are data, not code

You gave MedAssist a real secret contract for the public Space. A secret is DATA, not code: it lives
in the environment, injected at runtime, never in the repo. On a Hugging Face Space you set each key in
Settings -> Secrets (private, unreadable after set, not copied to duplicated Spaces); the platform
injects them as environment variables; the app reads them with `os.environ.get(...)`. The inherited
`get_settings()` already did the reading; this video added the EXPLICIT names
(`REQUIRED_SECRET_ENV_VARS`, `OPTIONAL_SECRET_ENV_VARS`), the fail-fast `require_secret` gate, and the
committed `.env.example` contract, while the real `.env` stays gitignored.

Production take-homes:
- Never hardcode a secret. Hardcoded keys and leaked environment variables are among the most common
  causes of data breaches (OWASP). A key in a public repo is published to the world the instant you
  push, and it stays in the git history even after you delete the line.
- If a key leaks, REVOKE and rotate it immediately - you cannot un-publish it. The only safe state is
  that it was never committed.
- Use Secrets, not Variables, for anything sensitive. Variables on a Space are public and are copied
  into Spaces duplicated from yours; Secrets are private and are not copied.
- Fail fast and loud on a missing required secret. A clear "set OPENAI_API_KEY in Settings -> Secrets"
  beats a confusing provider error ten calls deep. Keep the failure close to the cause.
- Document the secret set, not the secrets. `.env.example` lists WHICH secrets are needed (names,
  empty values) so a new operator knows what to set, while the real values never touch version control.
- Rotate keys on a schedule and grant least privilege - give each key only the scope it needs. This
  matters even more in the epilogue, where scoped AWS keys back the Space with Bedrock.

Next video: now that the deployed app can authenticate, we choose a hardware tier and confront the
EPHEMERAL Space filesystem - the local FAISS index and any uploads do not survive a restart, so we
make the index rebuild on start (or load from durable storage) and pick a realistic CPU tier.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (read every key from the environment, set them as Space Secrets, never put a key in the repo)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 3 after/app recorded (byte-for-byte); app_artifact_in == Video 3 app_artifact_out
- [ ] Colab setup: install (python-dotenv 1.0.1) + imports + getpass throwaway key, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Two diagram placeholders present (key-in-repo-leaks, secrets-as-env-on-space), both indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (os.environ read + a fail-fast require helper + local .env load), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds require_secret + REQUIRED/OPTIONAL secret-name constants in medassist/config.py + a repo-root .env.example
- [ ] Beat 4 references the prior app artifact by exact name (config.get_settings, the Settings dataclass, os.environ reads, app.py / respond unchanged)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] No new runtime library on the Space (os is the mechanism); python-dotenv shown only for the local .env demo
- [ ] Library version pinned to web-verified current stable (python-dotenv 1.0.1)
- [ ] Secrets vs Variables taught (private/unreadable/not-copied vs public/copied-to-duplicates)
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to Video 5 (hardware tier + ephemeral filesystem persistence) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/docs/hub/en/spaces-overview - "Managing secrets and environment variables":
   "If your app requires environment variables (for instance, secret keys or tokens), do not hard-code
   them inside your app! Instead, go to the Settings page of your Space repository and add a new
   variable or secret." Variables are publicly accessible/viewable and are automatically added to
   Spaces duplicated from yours; Secrets are private, their value cannot be read from the Settings page
   once set, and they are NOT added to duplicated Spaces. Justifies the Secrets-vs-Variables slide, the
   "never hardcode" rule, and the require_secret error pointing at Settings -> Secrets (not Variables).
2. https://discuss.huggingface.co/ (Public Space - Credentials, Gradio forum) - on a Gradio/Docker
   Space you "store the credentials as environment variables in the space and then read them with
   os.environ." Confirms that on the running Space secrets arrive as plain environment variables read
   with os.environ.get, so config.get_settings / require_secret read keys identically locally and on
   the Space.
3. https://huggingface.co/docs/huggingface_hub/en/guides/manage-spaces - the huggingface_hub library
   manages a Space runtime, hardware, and secrets programmatically: add_space_secret() and
   delete_space_secret() set/remove Space secrets via HfApi. Supports the on-camera note that secrets
   can be set in the UI (the taught path) or via the API, and that they become runtime env vars.
4. https://blog.gitguardian.com/secrets-api-management/ (API Keys Security and Secrets Management Best
   Practices) and https://aquilax.ai (OWASP secrets management and environment variable best practices)
   - hardcoded API keys and leaked environment variables are among the most common causes of data
   breaches; keep secrets out of source, use a secrets store, and rotate. Justifies the felt-pain
   framing and the "never hardcode / rotate / least privilege" take-homes.
5. https://rafter.so (OpenAI API Key Exposure: Risks, Recovery, and Prevention) and the GitGuardian
   State of Secrets Sprawl data - OpenAI API keys are among the most frequently leaked and most
   aggressively exploited credentials; scanners find keys pushed to public repos within seconds, and a
   leaked key must be revoked and rotated because it persists in git history. Justifies the
   key-in-repo-leaks diagram, the "revoke and rotate, you cannot un-publish" take-home, and the
   urgency of never committing a key to the public Space repo.
6. https://stackoverflow.com/questions/ (Why do people put .env into gitignore) and python-dotenv
   guidance - never commit a .env to version control; commit a .env.example template (names, no
   values) for reference and keep the real .env gitignored; python-dotenv loads a local .env into
   os.environ so the app reads keys the same way locally and in production. Justifies the .env.example
   contract, the gitignored real .env, and the local-.env-mirrors-Space-secrets demo.
7. https://www.jumpserver.com (Secrets Management Best Practices 2026) - secrets management is the
   discipline of securely storing, rotating, auditing, and revoking credentials; fail fast on missing
   required secrets and enforce least privilege. Supports the fail-fast require_secret gate and the
   rotation/least-privilege take-homes (and the epilogue's scoped AWS keys).
