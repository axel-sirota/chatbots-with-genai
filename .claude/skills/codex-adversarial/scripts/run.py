"""codex_adversarial.py — break confidence in the implementation.

Feeds git diff main...HEAD (+ optional spec) to Codex with adversarial framing.
Uses reasoning_effort=high by default for maximum depth.

Usage: run.py <slug> [--model MODEL] [--reasoning-effort EFFORT] [focus text...]
Exit codes:
  0   Codex SHIP verdict — marker written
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
REVIEW_NAME = "codex-adversarial"
FINDINGS_NAME = "adversarial"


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


def _get_diff(slug: str, cwd: Path, since_sha: str | None = None) -> tuple[Path, str]:
    """Write diff to file and return (path, content).

    If since_sha is provided, compute diff since that commit (incremental re-review).
    Otherwise compute full diff from main...HEAD (first review).
    """
    diff_path = cwd / f"docs/specs/{slug}/current.py.diff"
    diff_path.parent.mkdir(parents=True, exist_ok=True)
    if since_sha:
        cmd = ["git", "diff", since_sha, "HEAD"]
    else:
        cmd = ["git", "diff", "main...HEAD"]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    content = result.stdout
    diff_path.write_text(content, encoding="utf-8")
    return diff_path, content


def _load_previous_findings(slug: str, cwd: Path) -> str:
    """Load the last saved findings body (strips frontmatter header)."""
    findings_path = cwd / f"docs/specs/{slug}/findings/{FINDINGS_NAME}.md"
    if not findings_path.exists():
        return ""
    text = findings_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    body_start = 0
    for i, line in enumerate(lines):
        if line.strip() == "---":
            body_start = i + 1
            break
    return "\n".join(lines[body_start:]).strip()


def _load_fixed_findings(slug: str, cwd: Path) -> str:
    """Load adversarial-fixed.md listing issues already addressed."""
    fixed_path = cwd / f"docs/specs/{slug}/findings/adversarial-fixed.md"
    if not fixed_path.exists():
        return ""
    return fixed_path.read_text(encoding="utf-8").strip()


def _last_review_sha(slug: str, cwd: Path) -> str | None:
    """Return the HEAD SHA recorded in the last skip-counter state, if any."""
    state_path = cwd / ".claude" / "markers" / f"skip-counter-{REVIEW_NAME}-{slug}.json"
    if not state_path.exists():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return (data.get("last_full_run") or {}).get("head_sha") or None
    except Exception:
        return None


def _build_prompt(
    diff_content: str,
    spec_file: Path | None,
    previous_findings: str,
    fixed_findings: str,
    focus: str,
    is_rerun: bool,
) -> str:
    """Build the full review prompt using two-tier architecture.

    First run:  semi-formal full review with premises→paths→findings schema.
    Re-run:     RESOLVED_ISSUES block + incremental diff + "what's new" framing.
    Both:       inline diff content (not file path), line-number anchoring required.
    """
    spec_block = (
        f"<spec>\n{spec_file.read_text(encoding='utf-8')[:4000]}\n</spec>\n\n" if spec_file else ""
    )
    focus_block = f"<extra_focus>\n{focus}\n</extra_focus>\n\n" if focus else ""

    # Truncate very large diffs to avoid losing the tail — keep first 6000 + last 2000 lines
    diff_lines = diff_content.splitlines()
    MAX_LINES = 8000
    if len(diff_lines) > MAX_LINES:
        half = MAX_LINES // 2
        diff_display = (
            "\n".join(diff_lines[:half])
            + f"\n\n... [{len(diff_lines) - MAX_LINES} lines omitted for brevity] ...\n\n"
            + "\n".join(diff_lines[-half:])
        )
    else:
        diff_display = diff_content

    if is_rerun and (previous_findings or fixed_findings):
        resolved_block = ""
        if previous_findings or fixed_findings:
            resolved_block = f"""<resolved_issues>
You ran a prior adversarial review on this branch. The author has applied fixes.

PRIOR FINDINGS (what you flagged last time):
{previous_findings or "(none recorded)"}

FIXES APPLIED BY AUTHOR (what was done in response):
{fixed_findings or "(none recorded)"}

INSTRUCTIONS FOR RESOLVED ISSUES:
- Do NOT re-report any finding already addressed above
- If a fix is incomplete or introduced a new defect, report it as a NEW finding with a NEW ID
- You MUST acknowledge each resolved issue explicitly in your output
</resolved_issues>

"""
        return f"""You are an adversarial code critic performing an INCREMENTAL RE-REVIEW.

A prior full review was conducted. The author has applied fixes. Your job is to:
1. Acknowledge which prior issues are now fixed (or still broken)
2. Find NEW issues in the incremental changes — things not flagged before

{spec_block}{resolved_block}{focus_block}<incremental_diff>
{diff_display}
</incremental_diff>

REVIEW AXES (strict priority order):
1. correctness — logic errors, wrong conditions, inverted logic
2. security — injection, auth bypass, path traversal, insecure defaults
3. error_handling — uncaught exceptions, silent failures, fail-open
4. performance — unbounded loops, unnecessary I/O
5. maintainability — missing tests, unclear invariants
6. style — only if no higher-priority issues exist

HARD CONSTRAINT: Only flag issues anchored to a specific file:line in the incremental diff above.
Do NOT flag issues in code that did not change since the last review.
Do NOT flag anything listed in <resolved_issues> unless you have evidence the fix is absent or broken.

End your response with:
### VERDICT
SHIP — [one sentence reason] OR DO NOT SHIP — [one sentence reason]

Only say DO NOT SHIP if there are HIGH or MEDIUM severity NEW findings not in the resolved list."""

    # First run — full semi-formal review
    return f"""You are an adversarial code critic. Your job is to find real defects — not to be helpful to the author.
You are the last line of defence before this ships. Be brutal. Be specific.

{spec_block}{focus_block}Complete these three sections IN ORDER before writing any findings:

SECTION 1 — PREMISES: List every concrete fact you can establish directly from the diff (data flows, API calls, file paths written, error paths, etc.)

SECTION 2 — EXECUTION PATHS: Trace 3-5 concrete execution paths through the changed code, including error paths.

SECTION 3 — FINDINGS: For each defect found:
  **[SEVERITY: HIGH/MEDIUM/LOW]** — description — file:line
  Evidence: [exact quoted code from diff]
  Reasoning: [why this is a defect]
  Fix: [concrete recommendation]

REVIEW AXES (strict priority order):
1. correctness — logic errors, wrong conditions, inverted logic
2. security — injection, auth bypass, path traversal, insecure defaults
3. error_handling — uncaught exceptions, silent failures, fail-open
4. performance — unbounded loops, unnecessary I/O
5. maintainability — missing tests, unclear invariants
6. style — only if no higher-priority issues exist

HARD CONSTRAINT: Only flag issues you can anchor to a specific file:line in the diff below.
Quote the exact offending code. Any finding without a quoted line will be disregarded.

<diff>
{diff_display}
</diff>

End with:
### VERDICT
SHIP — [one sentence reason] OR DO NOT SHIP — [one sentence reason]"""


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
    parser = argparse.ArgumentParser(
        description="Adversarial Codex review — find reasons not to ship"
    )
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
    parser.add_argument("focus", nargs="*", help="Optional focus area for the review")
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
    focus = " ".join(args.focus) if args.focus else ""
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

    if not shutil.which("codex"):
        print("ERROR: codex CLI not found. Run: npm install -g @openai/codex", file=sys.stderr)
        return 3

    # Determine if this is a re-run (prior findings + fixed list exist)
    previous_findings = _load_previous_findings(slug, cwd)
    fixed_findings = _load_fixed_findings(slug, cwd)
    last_sha = _last_review_sha(slug, cwd)
    is_rerun = bool(previous_findings or fixed_findings)

    if is_rerun and last_sha:
        print(
            f"Re-review mode: incremental diff since {last_sha[:8]} → docs/specs/{slug}/current.py.diff",
            file=sys.stderr,
        )
        diff_path, diff_content = _get_diff(slug, cwd, since_sha=last_sha)
    else:
        print(
            f"First-run mode: full diff main...HEAD → docs/specs/{slug}/current.py.diff",
            file=sys.stderr,
        )
        diff_path, diff_content = _get_diff(slug, cwd)

    if not diff_content.strip():
        print(
            f"ERROR: git diff produced no output. Are you on feat/{slug} with commits?",
            file=sys.stderr,
        )
        return 2

    spec_file = _find_spec(slug, cwd)
    diff_lines = diff_content.count("\n")
    mode_label = "re-review (incremental)" if is_rerun else "first run (full diff)"
    spec_note = f"Spec: {spec_file} | " if spec_file else ""
    print(
        f"Model: {model} (reasoning={reasoning_effort}) | {mode_label} | {spec_note}{diff_lines} lines → adversarial review...",
        file=sys.stderr,
    )

    prompt = _build_prompt(
        diff_content=diff_content,
        spec_file=spec_file,
        previous_findings=previous_findings,
        fixed_findings=fixed_findings,
        focus=focus,
        is_rerun=is_rerun,
    )

    returncode, stdout, stderr = _run_codex(prompt, model, cwd, reasoning_effort=reasoning_effort)

    markers = cwd / ".claude" / "markers"
    markers.mkdir(parents=True, exist_ok=True)

    _clear_old_markers(markers, slug, "codex-adversarial")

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
        _save_findings(slug, "codex-adversarial", stdout, "SHIP", cwd)
        done = markers / f"codex-adversarial-{slug}.done"
        done.write_text("codex-adversarial SHIP verdict\n", encoding="utf-8")
        check_and_record(REVIEW_NAME, slug, cwd=cwd, action="run", verdict="SHIP")
        print(f"\n\033[32m✅ SHIP verdict — marker written: {done}\033[0m", file=sys.stderr)
        print(f"\n→ Next step: /codex-review-vs-spec {slug}", file=sys.stderr)
        return 0
    _save_findings(slug, "codex-adversarial", stdout, "DO NOT SHIP", cwd)
    check_and_record(REVIEW_NAME, slug, cwd=cwd, action="run", verdict="DO_NOT_SHIP")
    print(
        "\n\033[31m⛔ DO NOT SHIP — marker NOT written. Address findings and re-run.\033[0m",
        file=sys.stderr,
    )
    return returncode if returncode != 0 else 4


if __name__ == "__main__":
    sys.exit(main())
