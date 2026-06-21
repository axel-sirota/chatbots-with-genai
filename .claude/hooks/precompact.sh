#!/usr/bin/env bash
# Autopilot: this hook respects .claude/markers/autopilot.on per project
# convention. When the sentinel exists, the .py helper called by this hook
# may relax interactive pauses or soft-warns. See STATUS.md "Autopilot mode".
# precompact.sh — Write a structured session summary before context compaction.
#
# PreCompact hook: Claude Code passes on stdin:
#   {"session_id":"...","transcript_path":"/path/to/session.jsonl","cwd":"...","hook_event_name":"PreCompact","trigger":"auto"|"manual"}
#
# We parse the JSONL, build a summary, write it to .claude-precompact.md,
# and output {"additionalContext": "..."} to stdout so Claude gets it injected
# into the fresh context after compaction.

set -euo pipefail

REPO="$(pwd)"
cd "$REPO" || exit 0

STDIN_JSON=$(cat)
TRANSCRIPT_PATH=$(echo "$STDIN_JSON" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('transcript_path',''))" 2>/dev/null || true)
TRIGGER=$(echo "$STDIN_JSON" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('trigger','auto'))" 2>/dev/null || true)

[ -z "$TRANSCRIPT_PATH" ] && exit 0
[ ! -f "$TRANSCRIPT_PATH" ] && exit 0

SUMMARY=$(python3 - "$TRANSCRIPT_PATH" "$REPO" <<'PYEOF'
import sys, json, subprocess
from datetime import datetime, timezone
from collections import Counter

transcript_path = sys.argv[1]
repo = sys.argv[2]

lines = []
with open(transcript_path) as f:
    for line in f:
        line = line.strip()
        if line:
            lines.append(line)

user_messages = []
assistant_texts = []
files_written = Counter()
test_results = []
last_assistant_text = ""

for raw in lines:
    try:
        obj = json.loads(raw)
    except Exception:
        continue

    obj_type = obj.get("type", "")
    msg = obj.get("message", {})

    if obj_type == "user":
        if isinstance(msg, dict):
            content = msg.get("content", "")
            if isinstance(content, str) and content.strip():
                user_messages.append(content.strip())
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        t = block.get("text", "").strip()
                        if t:
                            user_messages.append(t)

    elif obj_type == "assistant":
        if not isinstance(msg, dict):
            continue
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type", "")
            if btype == "text":
                text = block.get("text", "").strip()
                if text:
                    last_assistant_text = text
                    assistant_texts.append(text)
            elif btype == "tool_use":
                name = block.get("name", "")
                inp = block.get("input", {})
                if name in ("Write", "Edit"):
                    fp = inp.get("file_path", "")
                    if fp:
                        rel = fp.replace(repo + "/", "")
                        files_written[rel] += 1
                elif name == "Bash":
                    cmd = inp.get("command", "")
                    if "pytest" in cmd:
                        pass  # results come via tool_result

    # Capture pytest results from tool_result content
    if obj_type == "user" and isinstance(msg, dict):
        content = msg.get("content", [])
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    result_content = block.get("content", [])
                    if isinstance(result_content, list):
                        for rc in result_content:
                            if isinstance(rc, dict) and rc.get("type") == "text":
                                t = rc.get("text", "")
                                if "passed" in t or "failed" in t or "error" in t:
                                    # Extract last relevant line
                                    for rline in reversed(t.split("\n")):
                                        if "passed" in rline or "failed" in rline:
                                            test_results.append(rline.strip()[:120])
                                            break

# Git state
try:
    branch = subprocess.check_output(["git", "-C", repo, "branch", "--show-current"], text=True).strip()
    commits = subprocess.check_output(["git", "-C", repo, "log", "--oneline", "-5"], text=True).strip()
except Exception:
    branch = "unknown"
    commits = ""

# Build markdown summary
now = datetime.now().strftime("%Y-%m-%d %H:%M")

lines_out = [
    f"# Pre-Compact Session Summary",
    f"Generated: {now}  |  Trigger: auto",
    "",
    "## Files Modified This Session",
]
if files_written:
    for fp, count in sorted(files_written.items(), key=lambda x: -x[1])[:20]:
        lines_out.append(f"- `{fp}` (×{count})")
else:
    lines_out.append("- (none detected)")

lines_out += ["", "## Last 5 User Messages"]
for i, m in enumerate(user_messages[-5:], 1):
    lines_out.append(f"{i}. {m[:200]}")

lines_out += ["", "## Last 3 Assistant Summaries"]
# Take last 200+ char blocks as meaningful summaries
meaningful = [t for t in assistant_texts if len(t) > 150]
for i, t in enumerate(meaningful[-3:], 1):
    # Last non-empty line of each block
    last_line = next((l.strip() for l in reversed(t.split("\n")) if l.strip()), t[:150])
    lines_out.append(f"{i}. {last_line[:200]}")

if test_results:
    lines_out += ["", "## Test Results"]
    for r in test_results[-3:]:
        lines_out.append(f"- {r}")

lines_out += [
    "",
    "## Git State",
    f"Branch: {branch}",
    "Recent commits:",
]
for cl in commits.split("\n")[:5]:
    lines_out.append(f"- {cl}")

lines_out += [
    "",
    "## What We Were Working On",
    last_assistant_text[-500:] if last_assistant_text else "(unknown)",
]

full_md = "\n".join(lines_out)

# Write to file
out_path = repo + "/.claude-precompact.md"
with open(out_path, "w") as f:
    f.write(full_md)

# Output for additionalContext (cap at 9800 chars)
print(full_md[:9800])
PYEOF
)

if [ -z "$SUMMARY" ]; then
    exit 0
fi

# Output additionalContext JSON so Claude gets it post-compaction
python3 -c "
import json, sys
summary = sys.stdin.read()
print(json.dumps({'additionalContext': summary}))
" <<< "$SUMMARY"
