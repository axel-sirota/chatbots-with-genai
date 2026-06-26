# Transition - Module 6 Video 8: Errors, Timeouts, and Cost Across Two Agents

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v8
- slug: errors-timeouts-cost-two-agents
- title: Errors, Timeouts, and Cost Across Two Agents
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_8.md

## Continuity (app artifacts)
- app_artifact_in:  [research, ResearchRequest, ResearchBrief, Citation, delegate_to_researcher, budget_guard, BudgetConfig]
  (carried forward from Video 7 after/app: the standalone researcher research() and the typed
  ResearchRequest / ResearchBrief / Citation contract, the chatbot's delegate_to_researcher() body
  that builds a ResearchRequest, serializes it with model_dump() across the boundary, and parses the
  returned brief with ResearchBrief.model_validate(); plus the inherited agent/budget.py budget_guard
  and BudgetConfig from Module 4. In Video 7 delegate_to_researcher calls research directly.)
- app_artifact_out: [guarded_research, _fallback_brief, DEFAULT_TIMEOUT_S, DEFAULT_RESEARCH_BUDGET]
  (NEW medassist/agents/researcher_guard.py exposing guarded_research(request, research_fn=None,
  timeout_s=DEFAULT_TIMEOUT_S, budget=None): it wraps the researcher with a hard wall-clock TIMEOUT
  (stdlib concurrent.futures ThreadPoolExecutor + future.result(timeout=...) catching TimeoutError),
  a research BUDGET (the inherited budget_guard with the larger-but-bounded DEFAULT_RESEARCH_BUDGET,
  over_budget() checked before start and cap() on a trip), and a FALLBACK (on timeout, any exception,
  over-budget, or a malformed brief it returns _fallback_brief instead of raising). PLUS the helper
  _fallback_brief(request, reason) returning a degraded ResearchBrief (confidence 0.0, no citations,
  a "researcher unavailable: <reason>" summary) and the module defaults DEFAULT_TIMEOUT_S = 20.0 and
  DEFAULT_RESEARCH_BUDGET = BudgetConfig(max_cost_usd=0.20, max_calls=8, max_latency_s=20.0). PLUS the
  one-line re-point in medassist/agents/medassist.py delegate_to_researcher(): its inner researcher
  call goes from research(typed_request) to guarded_research(typed_request). delegate_to_researcher is
  carried IN and is changed in place, not produced as a new symbol; the surrounding contract
  (ResearchRequest, model_dump across the boundary, model_validate of the brief, _format_brief) is
  unchanged. No new library; researcher_guard.py imports only stdlib concurrent.futures plus the
  inherited budget_guard / BudgetConfig, the ResearchRequest / ResearchBrief contract, and research.
  No prior module changes behavior.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/video_8/before/
- module_6/video_8/after/
- plans/module6/video_8/diagrams/

## What to do
1. Read plans/module6/video_8.md fully.
2. Run /build-video 8 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 7 after/app byte-for-byte (the typed two-agent setup: agents/researcher.py
   research, agents/contract.py ResearchRequest / ResearchBrief / Citation, agents/medassist.py
   delegate_to_researcher whose inner call is research(typed_request), agents/delegate_policy.py
   should_delegate, and the inherited agent/budget.py budget_guard / BudgetConfig; NO researcher_guard
   yet). after/app adds medassist/agents/researcher_guard.py exposing guarded_research, _fallback_brief,
   DEFAULT_TIMEOUT_S, and DEFAULT_RESEARCH_BUDGET, and re-points agents/medassist.py
   delegate_to_researcher from research(typed_request) to guarded_research(typed_request). Build the
   concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan (two concept groups: a second agent is a new failure
   surface; then the researcher guard - timeout, budget, fallback). Fill both diagram placeholders as
   Mermaid .mmd files under plans/module6/video_8/diagrams/ (two-agent-failure-surface.mmd,
   researcher-guard.mmd).

## Self-verify before reporting done
- before/app == Video 7 after/app byte-for-byte (no researcher_guard.py in before/app; delegate_to_
  researcher still calls research, not guarded_research).
- after/app imports and smoke-runs: python -c "import medassist" succeeds with no side effects;
  agents/researcher_guard.py exposes guarded_research / _fallback_brief / DEFAULT_TIMEOUT_S /
  DEFAULT_RESEARCH_BUDGET by exact name; agents/medassist.py delegate_to_researcher now calls
  guarded_research(typed_request). guarded_research NEVER raises (timeout, error, over-budget, and
  malformed all return a _fallback_brief).
- Beat 4 references the app_artifact_in symbols by exact name: agents/researcher.py research, the
  ResearchRequest / ResearchBrief / Citation contract, agents/medassist.py delegate_to_researcher, and
  agent/budget.py budget_guard / BudgetConfig (the guard reuses budget_guard / BudgetConfig and
  research; it reimplements nothing).
- The notebook mocks the researcher with tiny fake functions (good / slow / failing / malformed) and
  uses only stdlib (time, concurrent.futures): it needs no live key, no network, and no spend.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None (cells 9, 11, 16, 18); setup cells (installs, imports,
  the contract types, the four fake researchers) and the felt-pain / proof demos (cells 6, 13, 20) are
  runnable, not # None.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- No dataset this video; the shared corpus is referenced from assets/ only when the real researcher runs.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6/video_8 plans/module6/video_8 && git commit.
