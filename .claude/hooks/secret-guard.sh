#!/usr/bin/env bash
# Autopilot: this hook respects .claude/markers/autopilot.on per project
# convention. When the sentinel exists, the .py helper called by this hook
# may relax interactive pauses or soft-warns. See STATUS.md "Autopilot mode".
# secret-guard.sh — UserPromptSubmit + PreToolUse hook.
#
# Refuses prompts or tool inputs that contain an Anthropic API key (sk-ant-…).
# This is a best-effort guard against accidentally propagating a pasted key
# further into the system. It does NOT undo the original paste — that is in
# the transcript already and the key must be rotated.
#
# Always exits 0. Block decisions go through JSON output.
set -uo pipefail

HOOK_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(pwd)"
if [[ -x "$PROJECT_ROOT/.venv/bin/python3" ]]; then
  VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python3"
elif [[ -x "$HOME/.venv/ai-global/bin/python3" ]]; then
  VENV_PYTHON="$HOME/.venv/ai-global/bin/python3"
else
  VENV_PYTHON="$(command -v python3)"
fi
HELPER="$HOOK_DIR/secret_guard.py"

[[ -x "$VENV_PYTHON" ]] || exit 0
[[ -f "$HELPER" ]] || exit 0

INPUT="$(cat)" || exit 0
echo "$INPUT" | "$VENV_PYTHON" "$HELPER" 2>/dev/null || true
exit 0
