"""codex_review_vs_spec.py — does the implementation satisfy every requirement in the PRD/spec?

Feeds docs/<SLUG_UPPER>.md (or docs/specs/<slug>/spec.md) + git diff main...HEAD to Codex
and checks full requirements traceability.

Usage: run.py <slug> [--model MODEL]
Exit codes:
  0   Codex SHIP verdict — marker written
  1   Spec file not found (tried all candidate paths)
  2   Empty git diff (no commits on feature branch)
  3   codex CLI not found
  4   codex exec failed / DO NOT SHIP
  99  Codex unavailable (usage limit / auth error) — skipped, marker written as .skipped
"""

from __future__ import annotations

import argparse
from datetime import UTC
import json
from pathlib import Path
import re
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
REVIEW_NAME = "codex-review-vs-spec"
FINDINGS_NAME = "review-vs-spec"


def _detect_auth_mode() -> str | None:
    auth_file = Path.home() / ".codex" / "auth.json"
    if not auth_file.exists():
        return None
    try:
        return json.loads(auth_file.read_text()).get("auth_mode", "").lower()
    except Exception:
        return None


def _find_spec(slug: str, cwd: Path) -> Path | None:
    slug_upper = slug.upper().replace("-", "_")
    candidates = [
        cwd / f"docs/{slug_upper}.md",
        cwd / f"docs/specs/{slug}/spec.md",
        cwd / f"docs/specs/{slug}/{slug_upper}.md",
        cwd / f"docs/{slug}.md",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


RERUN_MODEL = "gpt-5.5"  # always use fast model for incremental re-reviews


def _get_diff(slug: str, cwd: Path, since_sha: str | None = None) -> tuple[Path, str]:
    diff_path = cwd / f"docs/specs/{slug}/current.py.diff"
    diff_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "diff", since_sha, "HEAD"] if since_sha else ["git", "diff", "main...HEAD"]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    content = result.stdout
    diff_path.write_text(content, encoding="utf-8")
    return diff_path, content


def _load_previous_findings(slug: str, cwd: Path) -> str:
    findings_path = cwd / f"docs/specs/{slug}/findings/{FINDINGS_NAME}.md"
    if not findings_path.exists():
        return ""
    text = findings_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "---":
            return "\n".join(lines[i + 1 :]).strip()
    return text.strip()


def _load_fixed_findings(slug: str, cwd: Path) -> str:
    fixed_path = cwd / f"docs/specs/{slug}/findings/adversarial-fixed.md"
    if not fixed_path.exists():
        return ""
    return fixed_path.read_text(encoding="utf-8").strip()


def _last_review_sha(slug: str, cwd: Path) -> str | None:
    state_path = cwd / ".claude" / "markers" / f"skip-counter-{REVIEW_NAME}-{slug}.json"
    if not state_path.exists():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return (data.get("last_full_run") or {}).get("head_sha") or None
    except Exception:
        return None


def _run_codex(
    prompt: str, model: str, cwd: Path, reasoning_effort: str | None = None
) -> tuple[int, str, str]:
    """Run codex exec --json with live streaming.

    Streams JSONL stdout line-by-line, extracting agent text and printing it
    in real time. Stderr is drained by a background thread so it never blocks.
    Returns (returncode, extracted_text, stderr).
    """
    import threading

    cmd = ["codex", "exec", "-s", "read-only", "--json", "-m", model]
    if reasoning_effort:
        cmd += ["-c", f'reasoning_effort="{reasoning_effort}"']
    cmd.append(prompt)

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
    )

    stderr_lines: list[str] = []

    def _drain_stderr() -> None:
        for line in proc.stderr:
            stderr_lines.append(line)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    text_parts: list[str] = []
    for raw_line in proc.stdout:
        raw_line = raw_line.rstrip("\n")
        try:
            event = json.loads(raw_line)
            if event.get("type") == "item.completed":
                item_text = event.get("item", {}).get("text", "")
                if item_text:
                    text_parts.append(item_text)
                    print(item_text, flush=True)
        except json.JSONDecodeError:
            pass

    proc.wait()
    stderr_thread.join()
    return proc.returncode, "\n".join(text_parts), "".join(stderr_lines)


def _is_skip_error(stderr: str, stdout: str, returncode: int) -> str | None:
    stderr_lower = stderr.lower()
    for pattern in SKIP_PATTERNS:
        if pattern in stderr_lower:
            return pattern
    if not stdout.strip() and not stderr.strip():
        return "empty output (possible silent crash — known Codex bug #19945)"
    if returncode != 0 and not stdout.strip():
        return "empty output with non-zero exit (possible silent crash)"
    return None


def _run_opus_fallback(prompt: str, cwd: Path) -> tuple[int, str]:
    """Call Claude Opus via the claude CLI (subscription auth) as a Codex fallback.

    Returns (0, text) on success, (1, "") if claude not found or empty output,
    (2, "") on exception.
    """
    if not shutil.which("claude"):
        print("WARNING: claude CLI not found — cannot run Opus fallback.", file=sys.stderr)
        return (1, "")
    try:
        print(
            "\n\033[33mCodex unavailable — launching Claude Opus fallback review...\033[0m",
            file=sys.stderr,
        )
        result = subprocess.run(
            [
                "claude",
                "-p",
                "--model",
                "opus",
                "--output-format",
                "text",
                "--no-session-persistence",
                prompt,
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(cwd),
        )
        text = result.stdout.strip()
        return (0, text) if text else (1, "")
    except Exception as e:
        print(f"WARNING: Opus fallback failed: {e}", file=sys.stderr)
        return (2, "")


def _is_ship(output: str) -> bool:
    normalized = " ".join(output.upper().split())
    return "VERDICT" in normalized and "DO NOT SHIP" not in normalized and "SHIP" in normalized


def _clear_old_markers(markers: Path, slug: str, name: str) -> None:
    for ext in (".done", ".skipped"):
        p = markers / f"{name}-{slug}{ext}"
        if p.exists():
            p.unlink()


def _save_findings(slug: str, review_name: str, stdout: str, verdict: str, cwd: Path) -> None:
    from datetime import datetime

    findings_dir = cwd / f"docs/specs/{slug}/findings"
    findings_dir.mkdir(parents=True, exist_ok=True)
    # kryla convention: <FINDINGS_NAME>.md with YAML frontmatter so /kryla.iterate reads it.
    findings_path = findings_dir / f"{FINDINGS_NAME}.md"
    saved_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"---\nslug: {slug}\nreview: {FINDINGS_NAME}\nverdict: {verdict}\n"
        f"reviewed_at: {saved_at}\nreview_agent: codex (run.py)\n---\n\n"
        f"# {REVIEW_NAME} findings ({slug})\n\n"
    )
    findings_path.write_text(header + stdout, encoding="utf-8")
    print(f"Findings saved → {findings_path}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Codex review vs spec/PRD")
    parser.add_argument("slug", help="Feature slug (e.g. my-feature)")
    parser.add_argument("--model", default="gpt-5.5", help="Codex model (default: gpt-5.5)")
    parser.add_argument(
        "--reasoning-effort",
        default="high",
        choices=["low", "medium", "high", "xhigh"],
        help="Reasoning effort level (default: high)",
    )
    parser.add_argument(
        "--force", action="store_true", help="Force a full run, ignoring skip counter"
    )
    args = parser.parse_args(argv)

    slug = args.slug
    if not re.match(r"^[a-zA-Z0-9_-]+$", slug):
        print(
            f"ERROR: invalid slug '{slug}' — only alphanumeric, hyphens, underscores allowed",
            file=sys.stderr,
        )
        return 1
    model = args.model
    reasoning_effort = args.reasoning_effort
    cwd = Path.cwd()

    # Skip-counter gate — may short-circuit before any expensive work
    from skip_counter import check_and_record

    _sc_decision = check_and_record(REVIEW_NAME, slug, cwd=cwd, force=args.force)
    if _sc_decision.action == "skip":
        markers = cwd / ".claude" / "markers"
        markers.mkdir(parents=True, exist_ok=True)
        _clear_old_markers(markers, slug, REVIEW_NAME)
        (markers / f"{REVIEW_NAME}-{slug}.done").write_text(
            f"{REVIEW_NAME} SKIPPED ({_sc_decision.reason}, last verdict: {_sc_decision.last_verdict})\n",
            encoding="utf-8",
        )
        print(
            f"\033[33m⏭  {REVIEW_NAME} skipped ({_sc_decision.reason}). "
            f"Last verdict: {_sc_decision.last_verdict}. Use --force to override.\033[0m",
            file=sys.stderr,
        )
        return 0

    auth_mode = _detect_auth_mode()
    if auth_mode in CHATGPT_AUTH_MODES and model not in CHATGPT_MODELS:
        print(
            f"WARNING: model '{model}' may not be available with ChatGPT OAuth auth. "
            f"Supported: {', '.join(sorted(CHATGPT_MODELS))}. Proceeding anyway.",
            file=sys.stderr,
        )

    spec_file = _find_spec(slug, cwd)
    if spec_file is None:
        slug_upper = slug.upper().replace("-", "_")
        print("ERROR: Could not find spec file. Tried:", file=sys.stderr)
        print(f"  docs/{slug_upper}.md", file=sys.stderr)
        print(f"  docs/specs/{slug}/spec.md", file=sys.stderr)
        print(f"  docs/specs/{slug}/{slug_upper}.md", file=sys.stderr)
        print(f"  docs/{slug}.md", file=sys.stderr)
        return 1

    if not shutil.which("codex"):
        print("ERROR: codex CLI not found. Run: npm install -g @openai/codex", file=sys.stderr)
        return 3

    previous_findings = _load_previous_findings(slug, cwd)
    fixed_findings = _load_fixed_findings(slug, cwd)
    last_sha = _last_review_sha(slug, cwd)
    is_rerun = bool(previous_findings or fixed_findings)

    if is_rerun:
        model = RERUN_MODEL
        if last_sha:
            print(
                f"Re-review mode (model: {model}): incremental diff since {last_sha[:8]}",
                file=sys.stderr,
            )
            diff_path, diff_content = _get_diff(slug, cwd, since_sha=last_sha)
        else:
            print(f"Re-review mode (model: {model}): full diff (no prior SHA)", file=sys.stderr)
            diff_path, diff_content = _get_diff(slug, cwd)
    else:
        print(f"First-run mode (model: {model}): full diff main...HEAD", file=sys.stderr)
        diff_path, diff_content = _get_diff(slug, cwd)

    if not diff_content.strip():
        print(
            f"ERROR: git diff produced no output. Are you on feat/{slug} with commits?",
            file=sys.stderr,
        )
        return 2

    spec_content = spec_file.read_text(encoding="utf-8")[:6000]  # trim very large specs
    diff_lines_list = diff_content.splitlines()
    MAX_LINES = 8000
    if len(diff_lines_list) > MAX_LINES:
        half = MAX_LINES // 2
        diff_display = (
            "\n".join(diff_lines_list[:half])
            + f"\n\n... [{len(diff_lines_list) - MAX_LINES} lines omitted] ...\n\n"
            + "\n".join(diff_lines_list[-half:])
        )
    else:
        diff_display = diff_content

    print(
        f"Model: {model} | {'re-review' if is_rerun else 'first run'} | {len(diff_lines_list)} diff lines | Spec: {spec_file} → sending to Codex...",
        file=sys.stderr,
    )

    SCOPE_RULES = """## Critical reading rules — apply BEFORE flagging any gap

1. **Scope decision column is binding.** Any row marked OUT_OF_SCOPE is excluded — do NOT flag it.

2. **Skill files outside git are by design.** `~/.claude/skills/` files never appear in diffs.
   If the repo-local equivalent (`.claude/skills/<name>/`) is in the diff, requirement is satisfied.

3. **A slug's own skeleton file is correct.** xfail stubs in `tests/skeletons/test_<slug>_skeleton.py`
   are the SbE sentinel pattern — NOT a gap.

4. **Coverage artifacts count as evidence.** `coverage_result.txt` with exit 0 proves coverage passed."""

    if is_rerun and (previous_findings or fixed_findings):
        resolved_block = f"""<resolved_issues>
PRIOR REVIEW OUTPUT (what was flagged last time):
{previous_findings or "(none recorded)"}

FIXES APPLIED SINCE THEN:
{fixed_findings or "(none recorded)"}

Do NOT re-report resolved items. Only flag requirements still missing after the fixes.
</resolved_issues>

"""
        prompt = f"""You are a requirements traceability auditor performing an INCREMENTAL RE-REVIEW.

A prior review was conducted. The author applied fixes. Your job:
1. Acknowledge which prior gaps are now resolved
2. Identify any spec requirements still not delivered in the incremental changes

{resolved_block}<spec>
{spec_content}
</spec>

<incremental_diff>
{diff_display}
</incremental_diff>

{SCOPE_RULES}

### FULLY SATISFIED ✅ (confirmed in delta or prior runs)
### PARTIALLY SATISFIED ⚠️ (still incomplete after fixes)
### NOT IMPLEMENTED ❌ (zero evidence after fixes — cite spec section)
### TEST COVERAGE GAPS ❌
### VERDICT
SHIP / DO NOT SHIP — one line."""
    else:
        prompt = f"""You are a requirements traceability auditor with fresh eyes — you have never seen this codebase before.

Your job: verify the implementation satisfies EVERY requirement in the spec.

<spec>
{spec_content}
</spec>

<diff>
{diff_display}
</diff>

{SCOPE_RULES}

### FULLY SATISFIED ✅
- Requirement → evidence in diff (file:line)

### PARTIALLY SATISFIED ⚠️
### NOT IMPLEMENTED ❌
- Cite spec section. Do NOT list OUT_OF_SCOPE items.

### TEST COVERAGE GAPS ❌
### VERDICT
SHIP / DO NOT SHIP — one line, no hedging. Be meticulous on real gaps."""

    returncode, stdout, stderr = _run_codex(prompt, model, cwd, reasoning_effort=reasoning_effort)

    markers = cwd / ".claude" / "markers"
    markers.mkdir(parents=True, exist_ok=True)

    _clear_old_markers(markers, slug, "codex-review-vs-spec")

    skip_reason = _is_skip_error(stderr, stdout, returncode)
    if skip_reason:
        print(f"\n\033[33mWARNING: Codex unavailable ({skip_reason}).\033[0m", file=sys.stderr)
        opus_rc, opus_text = _run_opus_fallback(prompt, cwd)
        if opus_rc == 0 and opus_text:
            verdict = (
                "SHIP (opus-fallback)" if _is_ship(opus_text) else "DO NOT SHIP (opus-fallback)"
            )
            _save_findings(slug, REVIEW_NAME, opus_text, verdict, cwd)
            if _is_ship(opus_text):
                done = markers / f"{REVIEW_NAME}-{slug}.done"
                done.write_text(f"{REVIEW_NAME} SHIP verdict (opus-fallback)\n", encoding="utf-8")
                print(
                    f"\n\033[32m✅ Opus fallback SHIP verdict — marker written: {done}\033[0m",
                    file=sys.stderr,
                )
                return 0
            print(
                "\n\033[31m⛔ Opus fallback DO NOT SHIP — marker NOT written. Address findings and re-run.\033[0m",
                file=sys.stderr,
            )
            return 4
        skipped = markers / f"{REVIEW_NAME}-{slug}.skipped"
        skipped.write_text(
            f"skipped: {skip_reason} (opus-fallback also failed: rc={opus_rc})\n",
            encoding="utf-8",
        )
        print(
            f"\033[33mOpus fallback also unavailable — skip marker written: {skipped}\033[0m",
            file=sys.stderr,
        )
        print("\033[33m/finish-feature will proceed with a warning.\033[0m", file=sys.stderr)
        return 99

    if _is_ship(stdout):
        _save_findings(slug, "codex-review-vs-spec", stdout, "SHIP", cwd)
        done = markers / f"codex-review-vs-spec-{slug}.done"
        done.write_text("codex-review-vs-spec SHIP verdict\n", encoding="utf-8")
        check_and_record(REVIEW_NAME, slug, cwd=cwd, action="run", verdict="SHIP")
        print(f"\n\033[32m✅ SHIP verdict — marker written: {done}\033[0m", file=sys.stderr)
        print(f"\n→ Next step: /finish-feature {slug}", file=sys.stderr)
        return 0
    _save_findings(slug, "codex-review-vs-spec", stdout, "DO NOT SHIP", cwd)
    check_and_record(REVIEW_NAME, slug, cwd=cwd, action="run", verdict="DO_NOT_SHIP")
    print(
        "\n\033[31m⛔ DO NOT SHIP — marker NOT written. Address findings and re-run.\033[0m",
        file=sys.stderr,
    )
    return returncode if returncode != 0 else 4


if __name__ == "__main__":
    sys.exit(main())
