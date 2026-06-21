# Plan: Set up `.claude/` for chatbots-with-genai (Dometrain class)

Date: 2026-06-20
Target repo: `/Users/axelsirota/repos/chatbots-with-genai`

## Decisions (confirmed by Axel)
- Skills: `workflow-execute` + `workflow-plan` + 4 `codex-*` skills (with scripts). **NO kryla.\*** (confirmed twice).
- Commands: union of `genai_for_developers` + `prompt_enginerring`, dedup overlaps.
- SDD infra: **NONE**. No `pipeline.yaml`, no `markers/`, no `branch_guard`/`pipeline_gate`. Plain teaching repo.

## Sources (resolved actual paths)
- Commands A: `~/repos/genai_for_developers/.claude/commands/` (latest course, 8 cmds) — wins overlaps.
- Commands B: `~/repos/prompt_enginerring/.claude/commands/` (20 cmds).
- Skills: `~/repos/pocs/ticket-ocr/.claude/skills/` (has the REAL scripts; genai's workflow-* are empty stubs).

## Command union (22 total)
From genai (8): audit, audit-notebook, build-diagrams, build-topic-notebook, run-research-topic,
  validate-notebooks, verify-research, verify
From prompt_enginerring (14 unique): build-week-notebook, claude-desktop, dissect-topics, fixes,
  init-course, next-phase, phase-plan, read, resume, run_research_week, save-state, start-session,
  tdd_plan, upload
Overlap resolution: verify + verify-research IDENTICAL; build-diagrams/build-topic-notebook/
  run-research-topic/validate-notebooks DIFFER -> genai (newer) wins.

## Skills (6, from ticket-ocr, scripts included, __pycache__ stripped)
- workflow-execute (scripts: gen_transition.py, load_wave.py, migration_reconcile.py, worktree.sh; templates/wave.workflow.js; skill.md)
- workflow-plan (scripts: ddl_plan.py; skill.md)
- codex-adversarial (scripts: run.py, skip_counter.py; SKILL.md)
- codex-consult (scripts: run.py; SKILL.md)
- codex-review-vs-request (scripts: run.py, skip_counter.py; SKILL.md)
- codex-review-vs-spec (scripts: run.py, skip_counter.py; SKILL.md)

## Hooks (safe, repo-agnostic only)
- secret_guard.py + secret-guard.sh
- precompact.sh + .claude-precompact.md
- NOT: branch_guard, pipeline_gate, pipeline_suggest (SDD enforcement — excluded)

## settings.json
- Write a fresh minimal settings.json wiring ONLY secret-guard + precompact hooks.
- Do NOT copy genai's settings (references pipeline/branch guard).

## Execution order (sequential, one tool call per block)
1. mkdir .claude/{commands,skills,hooks}
2. Copy 14 prompt_enginerring-unique commands
3. Copy 8 genai commands (overwrites any overlap with genai's newer version)
4. Copy 6 skills from ticket-ocr
5. Strip all __pycache__ from copied skills
6. Copy safe hooks
7. Write minimal settings.json
8. Verify final tree + confirm no kryla/pipeline/markers leaked

## Verification
- `find .claude -not -path '*__pycache__*'` shows 22 commands, 6 skills, hooks, settings.json
- `grep -ri kryla .claude` returns nothing
- No pipeline.yaml, no markers/ in .claude
