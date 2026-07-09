# Session Handoff - MedAssist Module 1 + Module 2 build

Last updated: 2026-07-06
Branch: main (Module 1 + Module 2 work lives on worktree branches wf/module_1, wf/module_2; NOT
pushed - user pushes)

================================================================================
## TL;DR
================================================================================
Module 1 is FULLY BUILT (all 7 videos, gate-clean, committed on wf/module_1). Module 2 is FULLY
BUILT: all 13 units (v1-v12 + epilogue) built, gate-clean, committed on wf/module_2. Per-video
build is COMPLETE. A module-level audit (codex, background agent) + the DoD-increment reconcile
were run at the end; the reconcile passed cleanly (all 4 known intentional reference-app
divergences accounted for, no new drift). A separate drift-audit agent earlier in the session also
verified v1-v10 clean against DoD/plans/cards/continuity/tests with no findings.

================================================================================
## WHAT THIS PROJECT IS
================================================================================
Materials repo for the Dometrain course "MedAssist" (Let's Build It: Chatbots with Generative AI).
NOT SDD/kryla. Work on main is fine (course content itself lives on per-module worktree branches).
Worktrees exist for wf/module_1 through wf/module_8 and wf/module_6_5 (laid down by
/workflow-plan); only module_1 and module_2 have actual video content built so far.

================================================================================
## MODULE 1 - DONE
================================================================================
All 7 videos (v1-v6 + epilogue) built, gate-clean, committed on wf/module_1. Byte-for-byte
continuity chain verified end to end. plans/module1/INDEX.md build column: all [x]. Epilogue used
a DoD-scoped app (call_model swap only) with the Bedrock Knowledge Base idea taught as a notebook
reference pattern, not built into the app (see docs/11-BUILD-LESSONS-LEARNED.md lesson 6).

================================================================================
## MODULE 2 - DONE (13 of 13 units)
================================================================================
Active worktree: wf/module_2 (branch wf/module_2), currently at commit 11d34f0.

BEFORE THE BUILD STARTED, fixed a systemic issue: 11 of 13 Module 2 cards had non-cumulative
app_artifact_in/out (commit 43fc3a8 on main), and a worktree-vs-main staleness gap where
wf/module_2 was branched before that fix landed (re-synced during a mid-build drift audit,
commit 9604df1 on wf/module_2).

Videos built so far, all gate-clean (slice_gate.py Gate 1 + codex Gate 2), all committed on
wf/module_2 (build commit + fixup commit per video where Gate 2 found something real):
- v1 what-makes-an-agent (slides-only)
- v2 pure-python-loop - Gate 2 caught a real missing DoD test + a notebook/app namespace mismatch
- v3 web-search-tool (first tool wired into the loop)
- v4 multi-tool-routing - Gate 2 findings verified as false positives (docs/11 lesson 14)
- v5 langgraph-react-agent - found a real bug in the plan's own isolated-demo code (FakeModel
  doesn't satisfy create_react_agent's bind_tools requirement); replaced with a real model call
- v6 litellm-provider-swap - Gate 2 fixed a missing litellm dependency + stale .env default; also
  fixed a real mermaid parser bug (a node id literally named "call" collides with mermaid's own
  click-callback grammar - never use call/click/end etc as bare node ids)
- v7 mem0-memory - carved the memory slice from a commit that bundled v7+v8 together; Gate 2 found
  a real bug where the teaching FakeMemory class ignored the search query entirely
- v8 small-tools - carved the remaining slice of the same v7+v8 commit; Gate 2 fixed a real
  calculator() crash on huge exponents / deep recursion
- v9 guardrails - MAJOR SCOPE DECISION: the reference app deferred wiring guardrails into
  app.respond() until v12, but the plan/DoD wanted it in v9 (later CONFIRMED correct by v12's own
  DoD text: "the agent has ALREADY been behind Gradio since video 9"). Wired it one video early
  using v12's own reference commit content. Gate 2 fixed a missing output-guardrail regression test.
- v10 error-handling - found with_retries/GraphRecursionError are defined but never call-sited
  anywhere in the reference app's history; matched that reality rather than the plan's more
  ambitious framing. Gate 2 caught (over 2 rounds) several notebook cells still overclaiming this
  as wired; all fixed and swept for stragglers.
- v11 observability - IMPORTANT FINDING: LangGraph's create_react_agent resolves its own model
  internally and NEVER calls medassist.llm.client.chat()/chat_with_tools(), so run_agent's turn
  records tool-call spans but NOT a model_call span (confirmed live: patching litellm.completion
  did not intercept the real call at all). This is a real, pre-existing gap in the reference app
  itself. Fixed every notebook/slide/docstring overclaim to state the honest scope; strengthened
  test coverage to prove exactly what is and isn't wired. get_traces() after a real run_agent call
  is tool-span-only today (the epilogue's Concept 3 does not touch cost/latency scoring, so this
  did not resurface there).
- v12 gradio-scorecard - TWO DISCOVERIES: (1) an earlier session's own fix commit (3bd1c9b)
  corrected the DoD/plan's Context+App Delta+Slides to say "the agent is already behind Gradio
  since v9" but deliberately left the notebook's cell-by-cell content stale, per its own commit
  message ("re-cut on the build resume") - adapted Concept 1 into an explicit recap (problem +
  diagram only, no wiring cells) rather than re-teaching the v9 wiring as new. (2) that same fix
  commit ALSO added a new DoD requirement (V12.2: a Gradio scorecard view/accordion) 12 days after
  the reference app's original v12 build, which never implemented it - no reference source exists;
  hand-built a gr.Blocks + gr.Accordion scorecard UI over the unchanged respond()/ChatInterface.
  Gate 2 caught a real bug in the hand-built UI: the Markdown comparison table broke on answers
  containing a newline or a literal "|" - fixed with a _table_cell() sanitizer, verified live.
- epilogue bedrock-agent - genuinely simple: NO reference-app commit exists at all (DoD marks it
  "SEPARATE, OPTIONAL", legitimately never built there). Built by hand from the 701-line plan + DoD
  (VE.1-VE.3), a real config-only change (medassist/config.py's DEFAULT_MODEL_ID deliberately left
  as openai/gpt-4o-mini - the plan's own conservative option, since Module 3 continues on OpenAI;
  the operator opts into Bedrock via MEDASSIST_MODEL_ID, never by editing the default). Added
  boto3 + langchain-aws as an optional `bedrock` extras group (neither imported directly by
  medassist/ - both resolved dynamically by LiteLLM/LangGraph from the model string).
  GATE 2 CAUGHT A SERIOUS, WIDESPREAD BUG here: 18 of 25 notebook cells (both before AND after) had
  literal "\n" text instead of real newlines - the known NotebookEdit double-escape bug, but far
  more widespread than any single-cell occurrence earlier in the session. The per-cell ast.parse()
  check had been MISSING this class of corruption whenever a corrupted cell starts with "#" (it
  silently parses as one giant valid comment line - syntactically fine, semantically dead code).
  Fixed via a scripted repair, then SWEPT every other Module 2 notebook for the same pattern and
  found video_12's notebook also had it (12 of 14 cells) - fixed identically. v1-v11 are clean.
  See docs/11-BUILD-LESSONS-LEARNED.md (should get a new lesson entry for this - not yet added).

plans/module2/INDEX.md build column: v1-v12 + epilogue, ALL [x].

Drift audit: a separate general-purpose agent audit (launched twice mid-session, once for v1-v7
and once for v8-v10) found ZERO real drift across all 8 checks (DoD compliance, plan compliance,
card continuity, byte-equality, test health, notebook integrity, dependency hygiene, plus deep
verification of the v9 and v10 scope decisions specifically) for every video checked. v11, v12, and
the epilogue were each Gate-2-cleaned individually (not separately drift-audited), plus a final
whole-module codex audit + DoD-increment reconcile at the end of the build (see NEXT ACTION).

================================================================================
ENVIRONMENT SETUP (already done, do not redo)
================================================================================
- Shared venv is ~/.venv/ai-global (asdf-managed Python 3.12). Use it (or a worktree's
  .venv/bin/python3 symlink, same target) for everything. This repo has NO per-module venv.
- Installed into ~/.venv/ai-global across this build: mem0ai==2.0.8, litellm==1.89.3, langgraph
  1.2.7, langchain==1.3.11, langchain-openai==1.3.3, boto3==1.43.19 (already present),
  langchain-aws==1.6.1 (newly installed for the epilogue). All current stable versions, matching
  reference_app/module2/requirements.txt.
- reference_app/module2 unit tests: 35/35 pass under ai-global.
- Final built video (epilogue) after/app test suite: 40/40 pass under ai-global.
- export PUPPETEER_EXECUTABLE_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
  is required before any local `mmdc` (mermaid) invocation in this sandbox.

================================================================================
KEY LESSONS THIS SESSION (docs/11-BUILD-LESSONS-LEARNED.md, now 16+ lessons)
================================================================================
- Card continuity must be verified manually (load_wave.py does not enforce it itself).
- A worktree branched BEFORE a shared-card fix lands on main does not automatically get that fix -
  always check `git merge-base --is-ancestor <fix-commit> <worktree-HEAD>` after any cross-cutting
  planning-artifact fix (this bit wf/module_2 mid-build; caught and fixed via a drift audit).
- Codex Gate 2 findings must be individually verified against the plan/reference-app/house-rules
  before acting - many are false positives once checked, but several this session were GENUINE and
  important (calculator crash, FakeMemory ignoring query, output-guardrail test gap, the
  with_retries/GraphRecursionError overclaiming, and the LangGraph model-call-tracing gap).
- Never use mermaid-reserved words (call, click, end, etc) as bare node ids in a diagram - breaks
  the parser in a way that's hard to spot without full-file rendering (single-line tests don't
  catch it; found once in v6, proactively avoided since).
- When a reference commit bundles two videos' work together, carve ONLY the current video's
  file-level slice - verify via `git show <commit> --stat` + per-file diff content, never assume a
  shared commit's whole diff belongs to one video.
- When the DoD/plan and the reference app's ACTUAL commit timing disagree on when something should
  be wired (v9's guardrails, almost v11's model tracing), the DoD's own later-video framing is the
  tiebreaker - check ahead in the DoD text for confirming language before deciding.
- A framework's own internal resolution (LangGraph's create_react_agent accepting a bare model
  string) can silently bypass a hand-rolled abstraction layer - verify by actually patching the
  suspected real call site and confirming interception, never just trust the plan's prose.
- When fixing "overclaiming" language found by Gate 2, ALWAYS grep the WHOLE tree (notebook cells
  both before/after, slides outline.json AND the rebuilt HTML, app docstrings) for the same phrase
  before considering the fix complete - a partial fix wastes a full Gate 2 round-trip (learned
  the hard way on v10, applied proactively and cleanly on v11).
- A later "fix" commit that only partially corrects a plan/DoD (context + summary but not the
  cell-by-cell notebook content) is often DELIBERATE - check its own commit message for language
  like "re-cut on the build resume" before assuming it's an incomplete oversight (v12).
- A DoD requirement can be added by a later commit with NO corresponding reference-app
  implementation ever built for it - when this happens, there's no carve source; build it from
  scratch following the DoD/plan text, verify byte-identity of everything meant to stay unchanged,
  and be extra careful about realistic-input edge cases in hand-written code (v12's scorecard UI
  and its Markdown-table-breaking bug).
- **`ast.parse()` + AI-tells alone is NOT sufficient to catch NotebookEdit's `\n` escape-corruption
  bug.** A corrupted cell that starts with `#` parses as one giant valid comment line - syntactically
  fine, semantically dead. The correct per-cell check is: does the cell's source contain a literal
  backslash-n sequence WITHOUT also containing a real newline character? One-liner to sweep a whole
  notebook: `python3 -c "import json; nb=json.load(open('<path>')); print([i for i,c in
  enumerate(nb['cells']) if '\\n' in c['source'] and chr(10) not in c['source']])"`. This bug hit
  18 of 25 cells in the epilogue's notebook (both before/after) and 12 of 14 cells in v12's -
  something the previous, weaker check had been missing all session. Sweep ALL of a module's
  notebooks with this check as part of the final module-level audit, not just newly-built cells.
- docs/11 is wired into /build-module and /build-video's Step 0/1 read lists. (Should get a new
  lesson entry for the `\n`-corruption-survives-ast.parse finding above - not yet added as of this
  handoff; worth doing before the next module build.)

================================================================================
KEY FILES
================================================================================
CLAUDE.md (repo root)                                        - artifact model, teaching philosophy
docs/11-BUILD-LESSONS-LEARNED.md                              - build-phase scar tissue, READ FIRST
docs/README.md                                                - full docs read-order index
reference_app/module2/plans/DEFINITION_OF_DONE_module2.md     - Module 2 spine, per-video V-rows
plans/module2/tasks/video_<K>.card.yaml                       - per-video cards (fixed, cumulative)
plans/module2/video_<K>.md                                    - per-video research plans
plans/module2/INDEX.md                                        - Module 2 status index (all 13 [x])
.claude/commands/build-module.md                              - the module orchestrator
.claude/commands/build-video.md                               - the per-video builder
.claude/skills/workflow-execute/scripts/slice_gate.py          - Gate 1 deterministic drift check
wf/module_1/, wf/module_2/                                    - active worktrees (built)
wf/module_2/progress.txt                                      - granular per-video build detail,
                                                                  updated after every video

================================================================================
NEXT ACTION
================================================================================
Module 2's per-video build is COMPLETE (13/13 units). Step 3 (module-level codex audit, run as a
background general-purpose agent given the diff size - ~984 files, ~36k insertions vs main) is
IN PROGRESS as of this handoff; check for its completion notification. The deterministic half of
Step 3 (the DoD-increment reconcile across all 11 internal adjacent-video pairs) is DONE and
clean: every pair is byte-identical, and the only 3 differences between the final built app
(video_12/after/app) and reference_app/module2 are all previously-verified, intentional (the
calculator bugfix from v8, v9's early guardrails wiring, v11's honest docstring fix) - no new
drift. Once the background audit agent reports back, address any real findings, then do Step 4:
verify plans/module2/INDEX.md's build column against git log (do not just trust it), and report
to the user: 13/13 videos built, gate results, the wf/module_2 branch for review (NOT pushed/
merged - that is the user's call). Consider also adding the `\n`-corruption lesson (see KEY LESSONS
above) to docs/11-BUILD-LESSONS-LEARNED.md before starting the next module.

Module 1 and Module 2 are now BOTH fully built. The next module in sequence is Module 3 (per
new_version/plans/MedAssist_Module_3.md), which would need its own /iterative-app-building ->
/build-reference-app -> /workflow-plan -> /build-module pipeline run from scratch, in its own
worktree (wf/module_3, if laid down) - not started this session.

================================================================================
HOW TO RESUME
================================================================================
1. Open this repo: /Users/axelsirota/repos/chatbots-with-genai
2. Read docs/11-BUILD-LESSONS-LEARNED.md first (build-phase gotchas)
3. cd wf/module_2 (the active worktree); read wf/module_2/progress.txt for granular state
   (it has full detail on the v9-v12/epilogue scope decisions and exact next steps)
4. Continue at NEXT ACTION above
