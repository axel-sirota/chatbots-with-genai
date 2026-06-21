"""skip_counter.py — review skip counter for SDD pipeline liveness fix.

Vendored into each codex-review-* skill. Exposes check_and_record() which:
  - At entry: decides skip vs run based on counter + content-aware overrides
  - At exit: records the verdict and resets/updates state

State file: <cwd>/.claude/markers/skip-counter-<review_name>-<slug>.json
Atomic writes: tempfile + os.fsync + os.replace, guarded by filelock.FileLock.
Fail-safe: any error → fall through to RUN (never silently skip on error).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

try:
    from filelock import FileLock
except ImportError:
    # Fail-safe: if filelock not installed, skip locking (writes are still atomic via os.replace)
    class FileLock:  # type: ignore[no-redef]
        def __init__(self, path: str, timeout: int = 5) -> None:
            pass

        def __enter__(self) -> "FileLock":
            return self

        def __exit__(self, *_: object) -> None:
            pass


DEFAULT_THRESHOLDS: dict[str, int] = {
    "codex-review-vs-spec": 3,
    "codex-adversarial": 5,
    "codex-review-vs-request": 4,
}
FORCE_RUN_DIFF_LOC = 500
HISTORY_MAX = 10
STATE_VERSION = 1


@dataclass
class Decision:
    action: Literal["skip", "run"]
    count: int
    threshold: int
    last_verdict: str | None
    reason: str


def check_and_record(
    review_name: str,
    slug: str,
    *,
    cwd: Path,
    force: bool = False,
    # Outcome-recording mode (called after a real run completes):
    action: Literal["run"] | None = None,
    verdict: Literal["SHIP", "DO_NOT_SHIP"] | None = None,
) -> Decision:
    """Gate mode (action=None): decide skip vs run, increment counter if skipping.
    Record mode (action='run'): persist verdict, reset counter, set force_next on DO_NOT_SHIP.
    Always fails safe to RUN on any error.
    """
    state_path = _state_path(cwd, review_name, slug)
    threshold = DEFAULT_THRESHOLDS.get(review_name, 5)

    try:
        state = _load(state_path) or _empty_state(review_name, slug, threshold)
        _migrate(state, threshold)

        if action == "run" and verdict is not None:
            # Record mode — called after a real run finishes
            return _record_outcome(state, state_path, review_name, slug, verdict, threshold)

        # Gate mode — decide skip or run
        return _gate(state, state_path, review_name, slug, cwd, force, threshold)

    except Exception as exc:
        print(f"WARNING: skip_counter error ({exc}) — defaulting to RUN", file=sys.stderr)
        return Decision(
            action="run", count=0, threshold=threshold, last_verdict=None, reason=f"error: {exc}"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _state_path(cwd: Path, review_name: str, slug: str) -> Path:
    return cwd / ".claude" / "markers" / f"skip-counter-{review_name}-{slug}.json"


def _empty_state(review_name: str, slug: str, threshold: int) -> dict:
    return {
        "version": STATE_VERSION,
        "review_name": review_name,
        "slug": slug,
        "count": 0,
        "threshold": threshold,
        "force_next": False,
        "last_full_run": None,
        "history": [],
    }


def _migrate(state: dict, threshold: int) -> None:
    if state.get("version", 0) != STATE_VERSION:
        # Unknown version — reset to safe defaults (keep review_name/slug)
        name = state.get("review_name", "")
        slug = state.get("slug", "")
        state.clear()
        state.update(_empty_state(name, slug, threshold))
    state.setdefault("force_next", False)
    state.setdefault("threshold", threshold)


def _gate(
    state: dict,
    state_path: Path,
    review_name: str,
    slug: str,
    cwd: Path,
    force: bool,
    threshold: int,
) -> Decision:
    count = state.get("count", 0)
    last_verdict = (state.get("last_full_run") or {}).get("verdict")

    # Priority order: first matching condition wins → RUN
    should_run, reason = _should_force_run(state, cwd, force, threshold)
    if should_run:
        # Don't increment counter — the caller will call record_outcome after the real run
        return Decision(
            action="run", count=count, threshold=threshold, last_verdict=last_verdict, reason=reason
        )

    # Skip path — increment counter and write state
    new_count = count + 1
    state["count"] = new_count
    _append_history(state, "skip", None)
    _save(state_path, state)
    return Decision(
        action="skip",
        count=new_count,
        threshold=threshold,
        last_verdict=last_verdict,
        reason=f"counter {new_count}/{threshold}",
    )


def _record_outcome(
    state: dict,
    state_path: Path,
    review_name: str,
    slug: str,
    verdict: str,
    threshold: int,
) -> Decision:
    last_verdict = verdict
    state["count"] = 0
    state["force_next"] = verdict == "DO_NOT_SHIP"
    state["last_full_run"] = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "head_sha": _git_head_sha(state_path.parent.parent.parent) or "",
        "spec_sha256": _spec_sha256(slug, state_path.parent.parent.parent) or "",
        "diff_loc": 0,  # not meaningful at record time
    }
    _append_history(state, "run", verdict)
    _save(state_path, state)
    return Decision(
        action="run",
        count=0,
        threshold=threshold,
        last_verdict=last_verdict,
        reason=f"recorded {verdict}",
    )


def _should_force_run(state: dict, cwd: Path, force: bool, threshold: int) -> tuple[bool, str]:
    """Return (True, reason) if a full run is required, (False, '') to skip."""
    count = state.get("count", 0)

    # 1. Explicit --force flag
    if force:
        return True, "--force flag"

    # 2. Sticky force_next (set after DO NOT SHIP)
    if state.get("force_next"):
        return True, "previous verdict was DO NOT SHIP"

    # 3. Counter at or above threshold
    if count >= threshold:
        return True, f"counter {count} reached threshold {threshold}"

    # 4. No prior run — always run on first invocation
    last_run = state.get("last_full_run")
    if not last_run:
        return True, "first run (no prior state)"

    last_sha = last_run.get("head_sha", "")
    last_spec_sha = last_run.get("spec_sha256", "")

    # 5. Spec file changed since last full run
    current_spec_sha = _spec_sha256(state.get("slug", ""), cwd)
    if current_spec_sha and last_spec_sha and current_spec_sha != last_spec_sha:
        return True, "spec file changed since last full run"

    # 6. Diff too large since last full run
    if last_sha:
        loc = _git_diff_loc(cwd, last_sha)
        if loc >= FORCE_RUN_DIFF_LOC:
            return True, f"diff since last run is {loc} LoC (≥ {FORCE_RUN_DIFF_LOC})"

    return False, ""


def _append_history(state: dict, action: str, verdict: str | None) -> None:
    entry: dict = {"ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "action": action}
    if verdict:
        entry["verdict"] = verdict
    history = state.setdefault("history", [])
    history.append(entry)
    # Cap history at HISTORY_MAX entries
    if len(history) > HISTORY_MAX:
        state["history"] = history[-HISTORY_MAX:]


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        return data
    except (json.JSONDecodeError, OSError):
        return None


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = str(path) + ".lock"
    with FileLock(lock_path, timeout=5):
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            delete=False,
            suffix=".tmp",
            encoding="utf-8",
        )
        try:
            json.dump(data, tmp, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        except Exception:
            tmp.close()
            try:
                os.unlink(tmp.name)
            except OSError:
                pass
            raise


def _git_head_sha(cwd: Path) -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=cwd,
        )
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _git_diff_loc(cwd: Path, base_sha: str) -> int:
    try:
        r = subprocess.run(
            ["git", "diff", "--shortstat", base_sha, "HEAD"],
            capture_output=True,
            text=True,
            cwd=cwd,
        )
        if r.returncode != 0:
            return 0
        # "3 files changed, 120 insertions(+), 45 deletions(-)"
        total = 0
        for part in r.stdout.split(","):
            part = part.strip()
            if "insertion" in part or "deletion" in part:
                try:
                    total += int(part.split()[0])
                except ValueError:
                    pass
        return total
    except Exception:
        return 0


def _spec_sha256(slug: str, cwd: Path) -> str | None:
    slug_upper = slug.upper().replace("-", "_")
    candidates = [
        cwd / f"docs/{slug_upper}.md",
        cwd / f"docs/specs/{slug}/spec.md",
        cwd / f"docs/specs/{slug}/{slug_upper}.md",
        cwd / f"docs/{slug}.md",
    ]
    for c in candidates:
        if c.exists():
            try:
                return hashlib.sha256(c.read_bytes()).hexdigest()
            except OSError:
                return None
    return None
