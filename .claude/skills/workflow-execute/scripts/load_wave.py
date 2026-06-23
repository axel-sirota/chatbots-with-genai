#!/usr/bin/env python3
"""load_wave.py - the RUNNER's card reader (the contract with /run-research-module + /build-module).

This is the data-only seam between the planner and the runner for the MODULE -> VIDEO model. It
loads the per-video task cards a module's planner emitted (plans/module<N>/tasks/video_<K>.card.yaml)
and emits the structured execution plan the master (/build-module driving /workflow-execute) drives
from: one video object per card, in continuity-chain order.

The video model is much simpler than the old wave model. Each video owns DISJOINT files
(module_<N>/video_<K>/before|after, plans/module<N>/video_<K>/diagrams), so there are no waves, no
schema/consume phases, no shared DB locks, no DDL ordering, no migrations and no DoD-test arrays to
carry here. Videos run in parallel (the worktree is the isolation); the master merges them in
merge_order (default = video order) and separately checks the cross-video continuity property
(before/app of video K == after/app of video K-1; video K app_artifact_in == video K-1
app_artifact_out). That continuity check lives in the master, not here - this script only surfaces
the per-video facts.

Emits (text by default, --json for machine):
  - module       int                  the module number <N>
  - videos       list[video-object]   one per card, in video order; each object has EXACTLY:
                                       id, slug, research_plan, build_command, files_owned,
                                       app_artifact_in, app_artifact_out
  - merge_order  list[str]            video ids in merge order (default = video order)
  - overlaps     object               shared file path -> [video ids] that both list it in
                                       files_owned. Video folders are disjoint, so this is {} in
                                       practice; the field + computation are kept so a stray shared
                                       path (e.g. a copied asset that should live once under
                                       repo-root assets/) is caught as an invariant violation.

Usage:  load_wave.py <module-plan-dir> [--module N] [--json]
        <module-plan-dir> is plans/module<N>/ (the dir that holds tasks/). Either that dir or its
        parent (which contains module<N>/) is accepted.

Exit:   0 ok . 2 the plan is unsafe to run (problems non-empty: a non-empty overlaps, a missing
        research_plan, or a malformed card) . 3 bad input (no cards dir, no cards for the module).

A non-zero exit means /workflow-execute must NOT start the module - fix the plan in the planner
first. This is the gate that stops a bad plan from reaching worktrees.

SCRIPT PORT PENDING: the sibling helpers this runner once leaned on (worktree.sh, gen_transition.py,
migration_reconcile.py, validate_notebooks.py) are being retargeted to the video model separately;
load_wave.py itself is ported this pass and does not call them.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# Optional fast path: use PyYAML when present, else fall back to the tiny flat-card parser below.
try:  # pragma: no cover - presence depends on the venv
    import yaml as _yaml  # type: ignore
except Exception:  # pragma: no cover
    _yaml = None


class CardParseError(Exception):
    """A card could not be parsed into the frozen flat schema."""


# The frozen per-video card fields this script consumes, in contract order.
_VIDEO_KEYS = (
    "id",
    "slug",
    "research_plan",
    "build_command",
    "files_owned",
    "app_artifact_in",
    "app_artifact_out",
)


def _strip_inline_comment(value: str) -> str:
    """Drop a trailing ' # ...' comment from a scalar that is not inside quotes."""
    out = []
    quote = None
    i = 0
    while i < len(value):
        ch = value[i]
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            out.append(ch)
        elif ch == "#" and (i == 0 or value[i - 1] in (" ", "\t")):
            break
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip()


def _coerce_scalar(raw: str):
    """Turn a YAML-ish scalar string into a Python int/str (quotes removed)."""
    s = _strip_inline_comment(raw).strip()
    if not s:
        return ""
    if (s[0] == s[-1]) and s[0] in ("'", '"') and len(s) >= 2:
        return s[1:-1]
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return s


def _parse_inline_list(raw: str) -> list:
    """Parse a flow list like [a, b, medassist_app] (no nested structures in the frozen schema)."""
    inner = raw.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    inner = inner.strip()
    if not inner:
        return []
    return [_coerce_scalar(part) for part in inner.split(",") if part.strip()]


def _parse_card_text(text: str) -> dict:
    """Minimal YAML reader for the frozen FLAT card schema (scalars + one level of lists).

    Supports: 'key: scalar', 'key: [a, b]', and block lists:
        key:
          - item
          - item
    No nested mappings exist in the frozen card, so this stays deliberately small and stdlib-only.
    """
    card: dict = {}
    lines = text.splitlines()
    n = len(lines)
    idx = 0
    while idx < n:
        line = lines[idx]
        stripped = line.strip()
        idx += 1
        if not stripped or stripped.startswith("#") or stripped == "---":
            continue
        m = re.match(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$", line)
        if not m:
            continue
        key = m.group(1).strip()
        rest = m.group(2)
        rest_nc = _strip_inline_comment(rest).strip()
        if rest_nc.startswith("["):
            card[key] = _parse_inline_list(rest_nc)
            continue
        if rest_nc == "":
            # Possible block list on following indented '-' lines.
            items: list = []
            while idx < n:
                nxt = lines[idx]
                if not nxt.strip():
                    idx += 1
                    continue
                lm = re.match(r"^\s*-\s+(.*)$", nxt)
                if not lm:
                    break
                items.append(_coerce_scalar(lm.group(1)))
                idx += 1
            card[key] = items
            continue
        card[key] = _coerce_scalar(rest_nc)
    return card


def _load_card_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if _yaml is not None:
        try:
            data = _yaml.safe_load(text)
        except Exception as e:  # pragma: no cover - depends on PyYAML internals
            raise CardParseError(f"{path.name}: YAML parse error: {e}") from e
        if not isinstance(data, dict):
            raise CardParseError(f"{path.name}: top-level YAML is not a mapping")
        return data
    return _parse_card_text(text)


def _video_num(card: dict) -> int | None:
    v = card.get("video")
    if v is None:
        cid = str(card.get("id", ""))
        m = re.search(r"v(\d+)", cid)
        v = m.group(1) if m else None
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        m = re.search(r"\d+", str(v))
        return int(m.group()) if m else None


def _module_num(card: dict) -> int | None:
    mod = card.get("module")
    if mod is None:
        cid = str(card.get("id", ""))
        m = re.search(r"m(\d+)", cid)
        mod = m.group(1) if m else None
    if mod is None:
        return None
    try:
        return int(mod)
    except (TypeError, ValueError):
        m = re.search(r"\d+", str(mod))
        return int(m.group()) if m else None


def _as_str_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        v = value.strip()
        return [v] if v else []
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if str(x).strip()]
    return [str(value).strip()]


def _video_object(card: dict) -> dict:
    """Project a card onto the EXACT 7-key video object the contract defines (no extra keys)."""
    return {
        "id": str(card.get("id", "")).strip(),
        "slug": str(card.get("slug", "")).strip(),
        "research_plan": str(card.get("research_plan", "")).strip(),
        "build_command": str(card.get("build_command", "")).strip(),
        "files_owned": _as_str_list(card.get("files_owned")),
        "app_artifact_in": _as_str_list(card.get("app_artifact_in")),
        "app_artifact_out": _as_str_list(card.get("app_artifact_out")),
    }


def _load_cards(tasks_dir: Path) -> list[dict]:
    cards: list[dict] = []
    for path in sorted(tasks_dir.glob("*.card.yaml")):
        try:
            data = _load_card_file(path)
        except CardParseError:
            raise
        except Exception as e:
            raise CardParseError(f"{path.name}: {e}") from e
        if not isinstance(data, dict):
            raise CardParseError(f"{path.name}: top-level is not a mapping")
        cards.append(data)
    return cards


def build_plan(module_dir: Path, module: int | None) -> tuple[dict, list[str]]:
    """Return (plan, problems). problems non-empty => the module is unsafe to run.

    plan has EXACTLY: module, videos, merge_order, overlaps.
    """
    tasks_dir = module_dir / "tasks"
    if not tasks_dir.is_dir():
        return {}, [f"no tasks dir at {tasks_dir}"]
    try:
        all_cards = _load_cards(tasks_dir)
    except CardParseError as e:
        return {}, [f"card parse failed (fail-closed): {e}"]

    if not all_cards:
        return {}, [f"no *.card.yaml cards under {tasks_dir}"]

    # Resolve the module number: explicit flag wins, else infer from the cards (must be uniform).
    card_modules = {m for m in (_module_num(c) for c in all_cards) if m is not None}
    if module is None:
        if len(card_modules) == 1:
            module = next(iter(card_modules))
        elif len(card_modules) > 1:
            return {}, [
                f"cards span multiple modules {sorted(card_modules)}; pass --module N to pick one"
            ]
        else:
            return {}, ["cannot determine module number from cards; pass --module N"]

    cards = [c for c in all_cards if (_module_num(c) == module or _module_num(c) is None)]
    if not cards:
        return {}, [
            f"no cards for module {module} (found modules: {sorted(card_modules)})"
        ]

    problems: list[str] = []

    # Order videos by their video number (the continuity chain). Cards missing a number sort last.
    def _sort_key(c: dict):
        v = _video_num(c)
        return (v is None, v if v is not None else 0, str(c.get("id", "")))

    cards.sort(key=_sort_key)

    videos: list[dict] = []
    seen_ids: set[str] = set()
    for c in cards:
        vobj = _video_object(c)
        vid = vobj["id"]
        if not vid:
            problems.append(f"card with slug {vobj.get('slug') or '?'} has no id")
        elif vid in seen_ids:
            problems.append(f"duplicate video id {vid}")
        else:
            seen_ids.add(vid)
        if not vobj["research_plan"]:
            problems.append(f"video {vid or '?'} has no research_plan (must exist + pass verify)")
        if not vobj["files_owned"]:
            problems.append(f"video {vid or '?'} declares no files_owned")
        videos.append(vobj)

    # overlaps: any file path listed in files_owned by >= 2 videos. Video folders are disjoint, so
    # this is normally {}; a non-empty result is an invariant violation (e.g. a copied asset that
    # should live once under repo-root assets/), and makes the module unsafe to run.
    owners: dict[str, list[str]] = defaultdict(list)
    for v in videos:
        for f in v["files_owned"]:
            owners[f].append(v["id"])
    overlaps = {f: sorted(ts) for f, ts in owners.items() if len(ts) > 1}
    if overlaps:
        problems.append(
            "files_owned overlap across videos (folders must be disjoint - parallel-unsafe): "
            f"{overlaps}"
        )

    merge_order = [v["id"] for v in videos if v["id"]]

    plan = {
        "module": module,
        "videos": videos,
        "merge_order": merge_order,
        "overlaps": overlaps,
    }
    return plan, problems


def _print_text(plan: dict, problems: list[str]) -> None:
    print(f"# Module {plan.get('module')} execution plan (from the per-video cards)\n")
    if problems:
        print("## UNSAFE TO RUN - fix in the planner first")
        for p in problems:
            print(f"- {p}")
        print()
    videos = plan.get("videos", [])
    print(f"videos ({len(videos)}), in continuity-chain order:")
    for v in videos:
        print(f"  {v['id']}  [{v['slug']}]  {v['build_command']}")
        print(f"      research_plan : {v['research_plan']}")
        print(f"      app_artifact  : in={v['app_artifact_in']}  out={v['app_artifact_out']}")
        print(f"      files_owned   : {v['files_owned']}")
    if plan.get("overlaps"):
        print("\nfile overlaps (INVARIANT VIOLATION - video folders must be disjoint):")
        for f, ts in plan["overlaps"].items():
            print(f"  {f}: {ts}")
    print(f"\nmerge order (video order): {plan.get('merge_order')}")


def main(argv: list[str]) -> int:
    as_json = "--json" in argv
    module = None
    if "--module" in argv:
        i = argv.index("--module")
        if i + 1 < len(argv):
            try:
                module = int(argv[i + 1])
            except ValueError:
                module = None
    # Positionals = everything that is not a flag and not the --module value.
    positionals: list[str] = []
    skip_next = False
    for a in argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if a == "--module":
            skip_next = True
            continue
        if a.startswith("--"):
            continue
        positionals.append(a)

    if not positionals:
        print("usage: load_wave.py <module-plan-dir> [--module N] [--json]", file=sys.stderr)
        return 3

    module_dir = Path(positionals[0])
    # Accept either plans/module<N>/ (holds tasks/) or a parent that contains module<N>/.
    if not (module_dir / "tasks").is_dir():
        # If a module number is known, try <dir>/module<N>/.
        if module is not None and (module_dir / f"module{module}" / "tasks").is_dir():
            module_dir = module_dir / f"module{module}"
        else:
            # Try a single module<N> child.
            children = sorted(module_dir.glob("module*")) if module_dir.is_dir() else []
            child_dirs = [c for c in children if (c / "tasks").is_dir()]
            if len(child_dirs) == 1:
                module_dir = child_dirs[0]
    if not module_dir.is_dir():
        print(f"ERROR: {module_dir} is not a module plan directory", file=sys.stderr)
        return 3

    plan, problems = build_plan(module_dir, module)
    if not plan:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
        return 3
    if as_json:
        print(json.dumps({"plan": plan, "problems": problems}, indent=2))
    else:
        _print_text(plan, problems)
    return 2 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
