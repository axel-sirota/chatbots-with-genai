---
name: codex-consult
description: Free-form Codex second opinion (model: gpt-5.5, ChatGPT account auth). Ask Codex anything about the current repo — does this plan make sense? is this architecture sound? what are the edge cases here? Codex gets fresh eyes with full repo context. Usage: /codex-consult <your question>
argument-hint: "<free prompt>  (e.g. \"does this plan make sense given the codebase?\")"
disable-model-invocation: true
user-invocable: true
---

# Codex Consult

Sends a free-form question to Codex with the current repo as context.
Codex starts fresh — no prior conversation, different model than Claude.

Use for:
- Plan sanity checks: "does this plan make sense?"
- Architecture questions: "is this the right abstraction?"
- Edge case hunting: "what could go wrong with this approach?"
- Design validation: "is there a simpler way to do this?"
- Any second opinion where fresh eyes matter

---

Prompt: $ARGUMENTS

## Step 1 — Run the consultation

```bash
~/venvs/global/bin/python3 ${CLAUDE_SKILL_DIR}/scripts/run.py $ARGUMENTS
```

Exit codes:
- `0` — Codex responded
- `1` — No prompt provided → pass a question as argument
- `3` — `codex` CLI not found → run `npm install -g @openai/codex`
- `4` — `codex exec` failed → check Codex auth with `codex login`

## Step 2 — Use the response

Surface the full Codex output to the user verbatim — do not summarise or filter it.

## Step 3 — Summary

After the script completes, output to the user:

**If successful (exit 0)**:
> Codex consulted. Full response above.
> This skill does not write any pipeline markers — it is a free-form side-channel tool.

**If failed (exit 4)**:
> Codex exec failed. Check auth with `codex login` or verify `~/.codex/auth.json` exists.
