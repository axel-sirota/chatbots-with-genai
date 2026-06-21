"""
Secret-string guard for UserPromptSubmit + PreToolUse.

Refuses any prompt or tool input that contains an Anthropic API key. The
detection is a regex on the canonical prefix (`sk-ant-` followed by alphanum
chars long enough to be a real key). If matched, emits decision:block with a
reason that does NOT echo the matched key back (only its prefix + length).

Allowed patterns:
  - References that resolve via keychain at runtime, e.g.
    `security find-generic-password -s anthropic-api-key -w`
  - Variable references like `$ANTHROPIC_API_KEY` or `${ANTHROPIC_API_KEY}`

Detection rule:
  Match regex `sk-ant-[A-Za-z0-9_\\-]{20,}` anywhere in the relevant text.
  20+ chars after the prefix is well beyond random noise but well below a
  full key (real keys are 100+ chars), so false positives are minimal.

Always exits 0. Fail-open on internal errors.
"""

from __future__ import annotations

import json
import re
import sys

# Real Anthropic keys start with `sk-ant-` and are 100+ chars total. We use
# a conservative threshold to balance recall vs. false positives.
KEY_RE = re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")


def _read_payload() -> dict:
    return json.loads(sys.stdin.read())


def _extract_text(payload: dict) -> str:
    """Concatenate everything we should scan into a single string."""
    parts: list[str] = []

    # UserPromptSubmit
    p = payload.get("prompt")
    if isinstance(p, str):
        parts.append(p)

    # PreToolUse
    ti = payload.get("tool_input")
    if isinstance(ti, dict):
        # Common content-bearing fields
        for key in ("command", "content", "new_string", "old_string", "text",
                    "input", "prompt", "args", "url"):
            v = ti.get(key)
            if isinstance(v, str):
                parts.append(v)
            elif isinstance(v, list):
                parts.extend(str(x) for x in v if isinstance(x, str))

        # Catch-all: stringify the whole tool_input dict so we don't miss
        # tool-specific fields. Any sk-ant- in there will trip the regex.
        try:
            parts.append(json.dumps(ti))
        except Exception:
            pass

    return "\n".join(parts)


def _build_block_reason(matched_prefix: str, length: int) -> str:
    return (
        "🛑 Secret-guard BLOCKED — input contains a string that looks like an "
        "Anthropic API key.\n\n"
        f"Detected: `{matched_prefix}…` (length ~{length})\n\n"
        "Do NOT pass API keys through prompts or tool inputs. Use one of:\n"
        "  • macOS Keychain:\n"
        "      ANTHROPIC_API_KEY=$(security find-generic-password -s anthropic-api-key -w)\n"
        "  • A .env file outside git, sourced by the script that needs the key.\n\n"
        "If this string is NOT a real key (test fixture, doc example), rephrase "
        "it (e.g. `sk-ant-api03-EXAMPLE-not-a-real-key`) so the guard doesn't "
        "match. The detection regex is `sk-ant-[A-Za-z0-9_-]{20,}`.\n\n"
        "REMINDER: if a real key was just pasted, ROTATE IT NOW at "
        "https://console.anthropic.com/settings/keys — it is already in the "
        "transcript and cannot be unsent."
    )


def main() -> int:
    try:
        payload = _read_payload()
    except Exception:
        return 0

    text = _extract_text(payload)
    if not text:
        return 0

    m = KEY_RE.search(text)
    if not m:
        return 0  # clean

    full = m.group(0)
    # Show only the first 14 chars in feedback (sk-ant-api03- is 13)
    matched_prefix = full[:14]
    out = {
        "decision": "block",
        "reason": _build_block_reason(matched_prefix, len(full)),
    }
    sys.stdout.write(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
