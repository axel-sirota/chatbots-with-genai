# Plan: two-gate per-video build review (deterministic first, codex second)

Date: 2026-06-25
Owner: Axel Sirota
Status: approved (Axel said yes). Research: plans/2026-06-25 (4 cycles, wsk serper + native web).

## Why (the defect)

The M2 module reconcile caught real slice drift: after/app != reference app, deltas with leakage +
missing tests. Root cause (validated by research): we asked the codex/LLM Critic to judge EQUALITY and
NEGATION constraints ("after == reference", "delta is ONLY the declared content, nothing else"). LLMs
have NEGATION BLINDNESS - they underweight exactly those - so the Critic passed drifted slices.

Industry pattern (asdlc.io, arXiv 2602.16741): Quality Gate (DETERMINISTIC) FIRST, then Review Gate
(adversarial LLM) SECOND. Equality/scope = deterministic (git + AST + tests), never the Critic alone.

## The two-gate model to enforce (per video K, in the sequential build)

GATE 1 - QUALITY (deterministic, the new hard gate; any fail => STOP, no codex needed):
  1a. CHECKPOINT-EQUALITY: extract reference_app/module<N>/medassist at video K's reference commit
      (git show / git archive of the reference build), then `diff -rq` (exclude __pycache__/.deepeval/
      .pytest_cache/.ipynb_checkpoints) MUST be empty. For the LAST video, after/app == the full
      reference_app/module<N> (source AND test tree). NOTE: when the reference build does not have a
      1:1 per-video commit (e.g. M2 v7+v8 shared a commit), fall back to: after[K] == reference HEAD
      tree for the files this video's DoD declares, and the rest == after[K-1].
  1b. DELTA-SCOPE (AST): compute the file set changed between after[K-1] and after[K], and for each
      changed .py the added/removed top-level + class-method symbols via Python `ast`. That set MUST
      equal the DoD video-K declared file/symbol set: no undeclared file or symbol (leakage), none
      missing (omission). This is the check that catches the v3 client.py leak and the absent
      V2.3/V5.3/V7.3 tests.
  1c. CONTINUITY: before/app[K] == after/app[K-1] byte-for-byte (already enforced; keep).
  1d. TESTS: after/app[K] unit suite green under the module venv.
GATE 2 - REVIEW (codex adversarial, SECOND, only if Gate 1 passed):
  teaching narrative vs the verified code, 4-beat arc, bare # None discipline, slides present,
  AI-tells. Codex NEVER owns the equality/scope verdict (Gate 1 does).

## Files to change

1. NEW deterministic checker script:
   `.claude/skills/workflow-execute/scripts/slice_gate.py`
   - `slice_gate.py <repo> <module> <K> <prevK> [--ref-commit SHA]` -> JSON
     {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...]}.
   - checkpoint: diff after/app[K] vs the reference snapshot (git show of reference_app/module<N> at
     the video-K commit, or HEAD-for-declared-files fallback).
   - delta-scope: git/file diff after[K-1] vs after[K] -> changed files; Python `ast` over changed .py
     to list added/changed defs/classes; compare to the DoD video-K declared set (parsed from the
     DoD video section + the card app_artifact_out).
   - continuity + tests: as today.
   - stdlib-only (ast, subprocess/git, difflib); runs under ~/.venv/ai-global/bin/python3.

2. `.claude/skills/workflow-execute/skill.md` - rewrite the per-video REVIEW step to the TWO-GATE
   model: Gate 1 deterministic (slice_gate.py) MUST pass before Gate 2 codex runs; codex demoted to
   second layer for narrative/teaching only. Add a hard rule: equality/scope/negation checks are
   deterministic, never the Critic. Note the final DoD-increment reconcile already exists; this makes
   the same guarantees PER VIDEO so drift is caught at the source, not only at module end.

3. `.claude/workflows/m2-build-sequential.js` + `m3-build-sequential.js` - the review step calls
   slice_gate.py FIRST (parse its JSON; FAIL the video on any deterministic problem with those exact
   findings), then runs the codex review only if Gate 1 passed. Repair loop unchanged.

4. `.claude/commands/build-video.md` + `build-module.md` - note the two-gate acceptance: a video is
   done only when slice_gate.py (deterministic) AND the codex review both pass; the slicer must CARVE
   from the reference app (git), not rebuild, so checkpoint-equality holds by construction.

5. docs/06-WORKFLOW-BUILD.md + docs/07-ENFORCED-RULES.md - document the two-gate model + the
   negation-blindness rationale (equality/scope = deterministic).

## Hard rules added
- A per-video build is ACCEPTED only if GATE 1 (deterministic: checkpoint==, delta-scope AST,
  continuity, tests) passes AND GATE 2 (codex narrative) passes. Gate 1 first.
- Equality / "exactly the declared delta" / "nothing else" are DETERMINISTIC checks (negation
  blindness: never trust the LLM Critic for these).
- Prefer carving slices via git from the reference app so checkpoint-equality holds by construction.

## Verify this change
- slice_gate.py runs on an already-built M2 video and correctly REPORTS the known drift (e.g. v3
  client.py leak, the missing tests) - proving the deterministic gate catches what codex missed.
- AI-tells clean on all edited files. No live calls. stdlib-only checker.

## NOT in this pass
- Do NOT re-build/re-carve M2/M3 slices yet (separate remediation, after the gate exists).
- Do NOT change research/DoD/reference apps.
- Web research for any NEW lib via wsk (serper+tavily ladder); none expected (stdlib checker).
