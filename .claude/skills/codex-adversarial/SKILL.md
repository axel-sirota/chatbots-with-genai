---
name: codex-adversarial
description: Adversarial Codex review (default model: gpt-5.5, reasoning_effort=high) — break confidence in the implementation. Finds every reason the feature branch should NOT ship: correctness errors, security issues, failure modes, design problems, test gaps, spec drift. Usage: /codex-adversarial <slug> [--model MODEL] [--reasoning-effort EFFORT] [focus text]
argument-hint: "<slug> [--model MODEL] [--reasoning-effort high|xhigh] [focus]"
disable-model-invocation: true
user-invocable: true
---

# Codex Adversarial Review

Runs Codex as a devil's advocate: its only job is to find reasons this should NOT ship.
Not a second opinion — a directed attack on the implementation.

Optional `focus` text steers Codex toward a specific concern (auth, concurrency, data retention, etc.)
while still covering all standard adversarial angles.

---

Slug: $0
Focus (optional): $1 $2 $3 $4 $5 $6 $7 $8 $9

## Step 1 — Run the adversarial review

```bash
~/venvs/global/bin/python3 ${CLAUDE_SKILL_DIR}/scripts/run.py $0 $1 $2 $3 $4 $5 $6 $7 $8 $9
```

Options:
- `--model MODEL` — Codex model (default: `gpt-5.5`). API key: any model. ChatGPT OAuth: gpt-5.x family only.
- `--reasoning-effort EFFORT` — `low`, `medium`, `high` (default), `xhigh`. Use `xhigh` for maximum depth on complex features.

Exit codes:
- `0`  — SHIP verdict — `.claude/markers/codex-adversarial-$0.done` written
- `2`  — Empty git diff → make sure you are on `feat/$0` with commits
- `3`  — `codex` CLI not found → run `npm install -g @openai/codex`
- `4`  — DO NOT SHIP verdict
- `99` — Codex unavailable AND Claude Opus fallback also failed → `.skipped` marker written, `/finish-feature` will warn but not block

## Step 2 — Act on the verdict

**SHIP**: the script automatically writes `.claude/markers/codex-adversarial-$0.done`. `/finish-feature $0` will pass exit 15.

**DO NOT SHIP**: address every HIGH and MEDIUM severity finding before re-running. Marker is NOT written until Codex returns SHIP.
LOW severity findings are advisory — use judgment.

Surface the full Codex output to the user verbatim — do not summarise or filter it.

## Step 3 — Summary and next step

After the script completes, output to the user:

**If SHIP (exit 0)**:
> Codex adversarial review: SHIP — marker `.claude/markers/codex-adversarial-{slug}.done` written.
> Next step: `/codex-review-vs-spec {slug}`

**If skipped (exit 99)**:
> Codex unavailable and Opus fallback failed — adversarial review skipped. `.skipped` marker written. `/finish-feature` will proceed with a warning.
> Next step: `/codex-review-vs-spec {slug}` (or re-run this skill when Codex is available)

**If DO NOT SHIP (exit 4)**:
> Codex found issues. Address every HIGH and MEDIUM severity finding above, then re-run `/codex-adversarial {slug}`.
> LOW severity findings are advisory — use judgment.
