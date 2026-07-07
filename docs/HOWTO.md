# HOWTO - Proceeding With the Next Module

A practical, current-state entry point for building any module after Module 2. Modules 1 and 2 are
both fully built and proved out; this doc distills what actually worked, what to watch for, and
exactly where things live, so the next module (3 onward) does not have to rediscover any of it.

For the theoretical pipeline (why each phase exists), read
[00-OVERVIEW.md](00-OVERVIEW.md) and [10-REFERENCE-APP-MODEL.md](10-REFERENCE-APP-MODEL.md) first.
This doc is the "just tell me what to run and what to watch for" companion to those.

## Current state (as of this writing)

- **Module 1**: fully built, all 7 units (6 videos + epilogue), gate-clean, on worktree branch
  `wf/module_1`. Not pushed/merged.
- **Module 2**: fully built, all 13 units (12 videos + epilogue), gate-clean, on worktree branch
  `wf/module_2`. Not pushed/merged. This is the module the lessons below come from.
- Worktrees exist for `wf/module_1` through `wf/module_8` and `wf/module_6_5` (laid down by
  `/workflow-plan` ahead of time), but only module_1 and module_2 have actual video content built.
- Neither module has been merged to `main` or pushed - that is the user's call, not something to do
  proactively.

## The pipeline, in the order you actually run it

```
/iterative-app-building <N>   ->  reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md
        (writes the DoD - the spine everything else is pinned to; HUMAN GATE: approve the DoD)
              |
              v
/build-reference-app <N>      ->  reference_app/module<N>/medassist/  (the REAL, working app)
        (builds the actual Python app the DoD describes; must be green: pytest passes)
              |
              v
/run-research-module <N>      ->  plans/module<N>/video_<K>.md  (one per video; HUMAN GATE 1: video list)
        (per-video research plans: Context, App Delta, Cell-by-Cell notebook content, Slides,
        Verification Checklist, Research Validated citations - reads the DoD, does NOT invent app code)
              |
              v
/workflow-plan <N>            ->  plans/module<N>/tasks/video_<K>.card.yaml  (HUMAN GATE 2: cards)
        (also lays down the wf/module_<N> worktree - the ONLY thing that creates it)
              |
              v
/build-module <N>             ->  module_<N>/video_<K>/{before,after}/{app,notebooks,slides}
        (THIS is the long one - foreground, sequential, resumable; see below)
              |
              v
Step 3 + 4 of /build-module   ->  module-level audit, DoD-increment reconcile, INDEX.md, final report
```

Full detail on each phase: [03-HOW-A-MODULE-IS-MADE.md](03-HOW-A-MODULE-IS-MADE.md),
[04-WORKFLOW-RESEARCH.md](04-WORKFLOW-RESEARCH.md), [09-NEW-MODULE-FROM-SCRATCH.md](09-NEW-MODULE-FROM-SCRATCH.md)
(note: doc 09 predates Module 2 and still says "the build half is UNPROVEN" - that caveat is now
stale; Module 2 proved the whole pipeline end to end, including two epilogue-style videos with no
reference-app source at all - see Lesson 17 below).

## Before you start: hard prerequisites (refuse if missing)

`/build-module <N>` itself refuses to run without all of these - do not try to route around the
refusal:

1. The DoD: `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`
2. The built, green reference app: `reference_app/module<N>/medassist/` has real modules, and
   `~/.venv/ai-global/bin/python3 -m pytest reference_app/module<N>/tests/unit -q` passes
3. The cards: `plans/module<N>/tasks/video_<K>.card.yaml` for every video
4. The worktree: `wf/module_<N>` exists (`git worktree list`)
5. **A clean base** - `module_<N>/` on `main` must be bare `.gitkeep` scaffold, zero real code
   files. Check: `git -C wf/module_<N> ls-tree -r --name-only main -- module_<N>/ | grep -E
   '\.(py|ipynb|html)$'` must return nothing. A prior drifted build baked into `main` poisons
   every worktree branched from it - this happened once on Module 2 (commit `6cb3d8f` scrubbed it)
   and cost real time to detect and undo.

## Running `/build-module <N>`: what actually happens

It is a **foreground, sequential, resumable loop in the current session** - not a background
Workflow script (those died repeatedly on `subagent completed without calling StructuredOutput`;
the deprecated `.claude/workflows/build-module*-sequential.js` runners should not be used). Git
commits on `wf/module_<N>` are the durable state; resume detection reads `git log`, never a
subagent's return value.

Per video, in order:

```
carve before/app = prior video's after/app (byte-for-byte copy)
  -> carve after/app = before/app + THIS video's DoD delta, sliced from reference_app/module<N>
  -> build notebook (before: bare # None teaching cells; after: filled + runnable), diagrams, slides
  -> COMMIT (durable checkpoint, before any audit)
  -> GATE 1: slice_gate.py (deterministic - checkpoint equality, delta-scope AST diff, continuity,
     tests). Must be clean before Gate 2 runs.
  -> GATE 2: codex adversarial review (teaching narrative, 4-beat arc, AI-tells). Verify every
     finding independently before acting - many are false positives, but several are real (see
     lessons below).
  -> fix real findings, fixup commit, re-gate if needed
  -> advance to next video
```

**Within a module: strictly sequential** (video K's `before/app` needs video K-1's finished
`after/app`). **Between modules: parallel is fine** - run `/build-module 3` and `/build-module 4`
as separate invocations in separate worktrees; they share nothing.

**Never batch parallel tool calls within a single response block** (the repo's #1 rule, from
CLAUDE.md) - this applies throughout the whole build, including inside `/build-module`. Spawning a
background agent (e.g., for a module-level audit once the diff gets too large to review directly)
is fine and expected; batching raw tool calls in one block is not.

## What to actually check after every video (don't skip these)

1. **Byte-identity**: `diff -rq --exclude=__pycache__ --exclude=.pytest_cache
   module_<N>/video_<K-1>/after/app module_<N>/video_<K>/before/app` must be empty.
2. **Notebook validity, THREE checks, not two:**
   - `nbformat.validate()` - schema only, gives false confidence alone.
   - `ast.parse()` on every code cell's source (skip `!pip` lines) - ALSO gives false confidence
     alone; a cell whose corrupted source starts with `#` parses as one valid comment line.
   - **The corruption-signature check** (the one that actually catches the bug the other two miss):
     ```python
     import json
     nb = json.load(open("<path>.ipynb"))
     corrupted = [i for i, c in enumerate(nb["cells"])
                  if "\\n" in c["source"] and "\n" not in c["source"]]
     ```
     Run over every cell, both notebooks (before and after), every video. See Lesson 5 in
     [11-BUILD-LESSONS-LEARNED.md](11-BUILD-LESSONS-LEARNED.md) - this hit 18 of 25 cells in one
     video this session and slipped through the weaker checks undetected.
3. **AI-tells scan**: no em/en dash, no Unicode multiplication sign, no bare `---` separators, in
   every `.py`, `.md`, `.ipynb` (cell sources), and slide `.html` file touched.
4. **Cell-for-cell parity**: before and after notebooks must have identical cell ids, identical
   markdown, and identical non-`# None` code cells - only the teaching `# None` cells may differ.
5. **Dependencies tracked**: any newly-installed package goes into both the video's
   `requirements.txt`/`pyproject.toml` AND `reference_app/module<N>/requirements.txt` (house rule -
   "every time you install a package you add it to requirements.txt" applies here too, even though
   this is a course-content repo, not a software product).

## What to do at the end of a module (Step 3 + 4)

Once every video's build+commit+Gate1+Gate2 cycle is done:

1. **DoD-increment reconcile** (deterministic, cheap, do this yourself, no agent needed): for every
   adjacent video pair, confirm `after/app[K-1]` == `before/app[K]` byte-for-byte (see check 1
   above, run across the whole module in a loop), and confirm the LAST video's `after/app` matches
   `reference_app/module<N>/medassist/` except for known, individually-verified intentional
   divergences (see Lesson 17/18 pattern below - a hand-built feature or an early-wired symbol will
   show up here as a real diff; that is expected, not drift, as long as you already verified it
   earlier).
2. **Module-level codex audit** - the full `git diff main..HEAD` on the worktree branch is often too
   large (Module 2's was ~984 files, ~36k insertions) for one codex pass. Delegate this to a
   background general-purpose agent instead of running it inline: give it the specific checks
   (diagram-first discipline, 4-beat arc, the notebook-corruption sweep across ALL notebooks in the
   module - not just the newest one, AI-tells, byte-identity spot-checks, slides quality) and any
   known-exception list so it doesn't re-litigate settled scope decisions. Continue other work while
   it runs; you'll get a completion notification.
3. **Verify `plans/module<N>/INDEX.md`'s build column against git, not the file itself** - it can go
   stale if a build is resumed mid-session and Step 4 isn't re-run explicitly. Cross-check
   `git log --oneline --grep '^build(m<N> ' main..HEAD` against the number of videos before trusting
   the `[x]`/`[ ]` column.
4. **Update `HANDOFF.md`** (repo root) with the module's outcome - this is the de facto save-state
   document a fresh session reads first when resuming. Keep its structure (TL;DR, per-module
   section, environment setup, key lessons, key files, next action, how to resume) rather than
   inventing a new shape each time.
5. **Report to the user; never merge or push.** The worktree branch is the deliverable; merging to
   `main` and pushing are the user's explicit calls, not something to do proactively even after a
   fully clean audit.

## The lessons that will actually save you time

Full detail lives in [11-BUILD-LESSONS-LEARNED.md](11-BUILD-LESSONS-LEARNED.md) (18 lessons as of
Module 2). The ones most likely to bite again on a fresh module, summarized:

- **A worktree branched before a shared-artifact fix lands on `main` does not get that fix.**
  Check `git merge-base --is-ancestor <fix-commit> <worktree-HEAD>` after any cross-cutting fix to
  cards/DoDs/INDEX files, especially when resuming a long build across sessions.
- **Codex Gate 2 findings must be individually verified before acting.** Many are false positives
  once checked against the actual plan/DoD/reference-app text; several this session were genuinely
  real bugs (a crash on edge-case input, a memory-search stub ignoring its query, a missing
  regression test, a Markdown table that broke on realistic LLM output). Don't rubber-stamp either
  direction - don't dismiss findings reflexively, and don't fix things that turn out correct on
  inspection.
- **When fixing "overclaiming" language Gate 2 catches, grep the WHOLE tree for the same phrase**
  before considering the fix done - notebooks (before AND after), the slides outline JSON, the
  rebuilt slide HTML, and app docstrings can all repeat the same stale claim. A partial fix wastes
  a full second Gate 2 round-trip.
- **The DoD is authoritative over a looser plan reading when they disagree - but check WHY they
  disagree first.** Sometimes the plan is simply wrong (act on the DoD). Sometimes a later DoD
  section confirms an earlier, seemingly-early scope decision was correct (read ahead before
  deciding). Sometimes a fix commit deliberately left detailed content stale pending the actual
  build (Lesson 18) - read that commit's own message before assuming it's an oversight.
  Sometimes the DoD requires something the reference app never got built (Lesson 17) - in that
  case there is no carve source at all; stop looking for one and build it by hand from the text.
- **Never use mermaid-reserved words** (`call`, `click`, `end`, etc.) as bare node ids - breaks the
  parser in a way that single-line tests don't catch; only shows up on a full-diagram render.
- **A framework's own internal resolution can silently bypass a hand-rolled abstraction layer.**
  LangGraph's `create_react_agent` accepting a bare model string resolves it via its own machinery,
  completely bypassing this course's `llm/client.py` call layer - confirmed only by directly
  patching the suspected real call site and observing whether it actually intercepts. Don't trust
  a plan's or a docstring's claim about which code path something goes through; verify by
  provoking the actual call.

## Where things live (the paths you'll actually touch)

```
docs/                                                     - this doc + the full process handbook
  HOWTO.md                                                - you are here
  09-NEW-MODULE-FROM-SCRATCH.md                           - the theoretical copy-paste runbook
  10-REFERENCE-APP-MODEL.md                                - the DoD-spine pipeline model
  11-BUILD-LESSONS-LEARNED.md                              - full lesson detail, read before building

new_version/plans/MedAssist_Module_<N>.md                 - the SOURCE design for module N
reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md   - the DoD (the spine)
reference_app/module<N>/medassist/                         - the REAL built app, source of truth for carving
reference_app/module<N>/requirements.txt                   - keep this updated when you install anything

plans/module<N>/video_<K>.md                                - per-video research plan (Context, App
                                                                Delta, Cell-by-Cell, Slides, Checklist)
plans/module<N>/tasks/video_<K>.card.yaml                   - the machine contract /build-module reads
plans/module<N>/INDEX.md                                    - module status index (research/verified/
                                                                card/build columns)
plans/module<N>/video_<K>/diagrams/*.mmd                    - the Mermaid diagrams for that video

wf/module_<N>/                                              - the worktree the actual build happens in
wf/module_<N>/progress.txt                                  - granular per-video save-state, rewritten
                                                                after every video during an active build

module_<N>/video_<K>/{before,after}/{app,notebooks,slides}  - the finished course content (canonical)
module_<N>/epilogue/{before,after}/...                       - the per-module Bedrock epilogue

HANDOFF.md (repo root)                                       - the cross-session save-state document;
                                                                update this at the end of every module

.claude/skills/workflow-execute/scripts/slice_gate.py       - Gate 1, the deterministic drift check
.claude/commands/build-module.md                            - the module orchestrator's own instructions
.claude/commands/build-video.md                             - the per-video builder's own instructions
.claude/skills/build-slides/skill.md                         - the slides builder (always delegate here,
                                                                never hand-author deck HTML)
```

## The one thing to remember above all else

Every phase of this pipeline is pinned to something upstream as a hard, checkable gate - the DoD
pins research, research pins cards, cards pin the build, and the build pins each video to a byte-
identity check against the video before it. When something feels ambiguous or inconsistent, the
fix is almost always to go one level UP that chain and re-read the thing this phase is supposed to
be pinned to, rather than guessing from the current phase's own text. This is what "the DoD is
authoritative" and "verify byte-identity, don't trust a summary" both reduce to in practice.
