"""codex_consult.py — free-form Codex second opinion.

Pass any question to Codex with the current repo as context.

Usage: run.py [--model MODEL] <free prompt text...>
Exit codes:
  0  Codex responded
  1  No prompt provided
  3  codex CLI not found
  4  codex exec failed
  99 Codex unavailable (usage limit / auth error) — skipped with warning
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

SKIP_PATTERNS = [
    "usage_limit_exceeded",
    "plan limit reached",
    "you've hit your usage limit",
    "try again at",
    "rate limit reached",
    "authentication failed",
    "401",
    "model not supported",
    "not available for your plan",
    "fetch failed",
    "econnrefused",
]

CHATGPT_AUTH_MODES = {"chatgpt", "chatgptdevicecode"}
CHATGPT_MODELS = {
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.3-codex",
    "gpt-5.2",
    "codex-auto-review",
}


def _detect_auth_mode() -> str | None:
    auth_file = Path.home() / ".codex" / "auth.json"
    if not auth_file.exists():
        return None
    try:
        return json.loads(auth_file.read_text()).get("auth_mode", "").lower()
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Free-form Codex consultation — plan review, sanity check, architecture question"
    )
    parser.add_argument("--model", default="gpt-5.5", help="Codex model (default: gpt-5.5)")
    parser.add_argument("prompt", nargs="+", help="The question or prompt to send to Codex")
    args = parser.parse_args(argv)

    model = args.model
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print("ERROR: No prompt provided. Usage: /codex-consult <your question>", file=sys.stderr)
        return 1

    auth_mode = _detect_auth_mode()
    if auth_mode in CHATGPT_AUTH_MODES and model not in CHATGPT_MODELS:
        print(
            f"WARNING: model '{model}' may not be available with ChatGPT OAuth auth. "
            f"Supported: {', '.join(sorted(CHATGPT_MODELS))}. Proceeding anyway.",
            file=sys.stderr,
        )

    if not shutil.which("codex"):
        print("ERROR: codex CLI not found. Run: npm install -g @openai/codex", file=sys.stderr)
        return 3

    cwd = Path.cwd()
    print(f"Model: {model} | Sending to Codex (cwd: {cwd})...", file=sys.stderr)

    cmd = ["codex", "exec", "-s", "read-only", "--json", "-m", model, prompt]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        cwd=cwd,
    )

    text_parts: list[str] = []
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
            if event.get("type") == "item.completed":
                item_text = event.get("item", {}).get("text", "")
                if item_text:
                    text_parts.append(item_text)
        except json.JSONDecodeError:
            pass

    if text_parts:
        print("\n".join(text_parts))

    combined = (proc.stderr + proc.stdout).lower()
    for pattern in SKIP_PATTERNS:
        if pattern in combined:
            print(
                f"\n\033[33mWARNING: Codex unavailable ({pattern}) — consult skipped.\033[0m",
                file=sys.stderr,
            )
            return 99

    if proc.returncode != 0 and not text_parts:
        print(
            "\n\033[31mERROR: Codex returned no output. Check auth with: codex login\033[0m",
            file=sys.stderr,
        )
        return 4

    return 0


if __name__ == "__main__":
    sys.exit(main())
