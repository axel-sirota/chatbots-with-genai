---
name: codex-review-vs-spec
description: Codex requirements traceability audit (default model: gpt-5.5) — does the implementation satisfy every requirement in the PRD/spec? Generates git diff main...HEAD, feeds it alongside the spec file to Codex. SDD gate: writes codex-review-vs-spec-<slug>.done on SHIP. Usage: /codex-review-vs-spec <slug> [--model MODEL]
argument-hint: "<slug> [--model MODEL]  (e.g. my-feature  or  my-feature --model o3)"
disable-model-invocation: true
user-invocable: true
---

# Codex Review vs Spec

Runs an independent Codex requirements traceability audit: does the feature branch diff satisfy every requirement, acceptance criterion, test minimum, and implementation detail in the spec?

Spec file resolution order (first match wins):
1. `docs/<SLUG_UPPER>.md`
2. `docs/specs/<slug>/spec.md`
3. `docs/specs/<slug>/<SLUG_UPPER>.md`
4. `docs/<slug>.md`

---

Slug: $0

## Step 1 — Run the review

```bash
~/venvs/global/bin/python3 ${CLAUDE_SKILL_DIR}/scripts/run.py $0
```

```bash
~/venvs/global/bin/python3 ${CLAUDE_SKILL_DIR}/scripts/run.py $0 $1 $2 $3
```

Options:
- `--model MODEL` — Codex model (default: `gpt-5.5`). API key: any model. ChatGPT OAuth: gpt-5.x family only.

Exit codes:
- `0`  — SHIP verdict — `.claude/markers/codex-review-vs-spec-$0.done` written
- `1`  — Spec file not found in any candidate path → run `/specify $0` first
- `2`  — Empty git diff → make sure you are on `feat/$0` with commits
- `3`  — `codex` CLI not found → run `npm install -g @openai/codex`
- `4`  — DO NOT SHIP verdict
- `99` — Codex unavailable AND Claude Opus fallback also failed → `.skipped` marker written, `/finish-feature` will warn but not block

## Step 2 — Act on the verdict

**SHIP**: the script automatically writes `.claude/markers/codex-review-vs-spec-$0.done`. `/finish-feature $0` will pass exit 16.

**DO NOT SHIP**: address every NOT IMPLEMENTED / PARTIALLY SATISFIED / TEST COVERAGE GAP item, then re-run. Marker is NOT written until Codex returns SHIP.

Surface the full Codex output to the user verbatim — do not summarise or filter it.

## Step 3 — Summary and next step

After the script completes, output to the user:

**If SHIP (exit 0)**:
> Codex review-vs-spec: SHIP — marker `.claude/markers/codex-review-vs-spec-{slug}.done` written.
> Next step: `/finish-feature {slug}`

**If skipped (exit 99)**:
> Codex unavailable and Opus fallback failed — spec review skipped. `.skipped` marker written. `/finish-feature` will proceed with a warning.
> Next step: `/finish-feature {slug}` (or re-run this skill when Codex is available)

**If DO NOT SHIP (exit 4)**:
> Codex found spec gaps. Address every NOT IMPLEMENTED / PARTIALLY SATISFIED / TEST COVERAGE GAP item above, then re-run `/codex-review-vs-spec {slug}`.
