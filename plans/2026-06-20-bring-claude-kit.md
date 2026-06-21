# Plan: Bring `.claude` kit into chatbots-with-genai (Dometrain notebook course)

Date: 2026-06-20
Status: APPROVED by Axel ("go and bring them ... just bring all for now", "but no kryla")

## Goal
Stand up `/Users/axelsirota/repos/chatbots-with-genai/.claude/` by collecting commands + custom
workflow skills (with scripts) from prior repos. Content adapted LATER — this pass just brings
everything in, verbatim. This is a notebook course to be recorded, NOT an SDD repo.

## Decisions (locked, from Axel)
- Skills: workflow-execute, workflow-plan, codex-adversarial, codex-consult,
  codex-review-vs-request, codex-review-vs-spec (WITH their scripts). **NO kryla.* namespace.**
- Commands: UNION of genai_for_developers (8) + prompt_enginerring (20), dedup overlaps
  (prefer genai_for_developers = latest course for the 6 overlapping names).
- SDD infra: NONE. No pipeline.yaml, no markers/, no branch_guard/pipeline_gate.
- Strip all __pycache__.

## Sources
- Commands A: ~/repos/genai_for_developers/.claude/commands/  (8 .md)
- Commands B: ~/repos/prompt_enginerring/.claude/commands/    (20 .md)
- Skills:     ~/repos/pocs/ticket-ocr/.claude/skills/<name>/  (6 skills)
- settings.json base: ~/repos/genai_for_developers/.claude/settings.json (content-repo config)

## Command union (overlaps -> take from genai_for_developers)
Overlap (6): build-diagrams, build-topic-notebook, run-research-topic, validate-notebooks,
             verify-research, verify  -> from genai_for_developers
GFD-only (2): audit-notebook, audit
PE-only (14): build-week-notebook, claude-desktop, dissect-topics, fixes, init-course,
              next-phase, phase-plan, read, resume, run_research_week, save-state,
              start-session, tdd_plan, upload
=> total 22 command files.

## Steps (sequential)
1. mkdir -p .claude/commands .claude/skills .claude/hooks
2. Copy the 8 GFD commands.
3. Copy the 14 PE-only commands (skip the 6 overlaps already taken from GFD).
4. Copy the 6 skill folders verbatim (then delete any __pycache__).
5. Copy hooks: secret_guard.py + precompact.sh + .claude-precompact.md ONLY.
   (These are global-symlinks in GFD; copy the REAL target files so the repo is self-contained.
    Do NOT copy branch_guard/pipeline_gate/pipeline_suggest.)
6. Copy settings.json from GFD as the base (content-repo config, ALLOW_DIRECT_MAIN, no SDD).
7. Delete all __pycache__ under .claude.
8. Verify: list tree, count commands (=22), count skills (=6), confirm no kryla, no pipeline.yaml,
   no markers/, no branch_guard.

## Verification commands
- /usr/bin/find .claude -type d -name __pycache__   (expect none)
- ls .claude/commands | wc -l                        (expect 22)
- ls .claude/skills                                  (expect 6, no kryla*)
- test ! -e .claude/pipeline.yaml && test ! -e .claude/markers && echo OK-NO-SDD

## Adapt later (NOT this pass)
Course content is notebooks-to-be-recorded; command/skill internals reference notebook/topic/week
workflows from other courses and must be retargeted to chatbots-with-genai specifics.
