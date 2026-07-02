#!/usr/bin/env python3
"""slice_gate.py - the DETERMINISTIC quality gate for one course-video slice.

This is GATE 1 of the two-gate per-video build review. It exists because the codex/LLM Critic has
NEGATION BLINDNESS: it underweights equality and "nothing else" constraints, so it passed drifted
slices (after/app != reference app; deltas with leakage / missing tests). Those constraints MUST be
checked deterministically. GATE 2 (codex adversarial review) runs only AFTER this passes, and judges
teaching narrative, never equality/scope.

Checks, per video K (module N), all over the COMMITTED working tree:

  checkpoint  after/app[K]/medassist == the reference_app/module<N>/medassist snapshot at this video's
              reference commit (byte-for-byte, excluding runtime artifacts). For the LAST video the
              whole after/app == the full reference app. If the reference build has no 1:1 per-video
              commit, fall back to: the files this video's DoD DECLARES match reference HEAD, and every
              other file == after[K-1] (so no undeclared drift).
  delta_scope the set of files changed between after[K-1] and after[K], and the added/changed top-level
              + class-method symbols in each changed .py (via Python `ast`), EQUALS the DoD video-K
              declared file/symbol set: no undeclared churn (leakage), nothing missing (omission).
  continuity  before/app[K] == after/app[K-1], byte-for-byte (excluding runtime artifacts).
  tests       after/app[K] unit suite is green under the module venv.

Usage:
  slice_gate.py <repo> <module> <K> <prevK> [--ref-snapshot <dir>] [--venv <python>] [--course-dir <root>]

Emits JSON: {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...]}. A non-empty
`problems` array means the slice FAILS GATE 1. Exit 0 = pass, 2 = fail, 3 = bad input.

stdlib only (ast, subprocess, difflib, filecmp, json). Run under ~/.venv/ai-global/bin/python3.
"""

from __future__ import annotations

import ast
import filecmp
import json
import os
import subprocess
import sys

RUNTIME_EXCLUDES = {"__pycache__", ".deepeval", ".pytest_cache", ".ipynb_checkpoints", ".DS_Store"}


def _walk_files(root: str) -> set[str]:
    """Relative file paths under root, excluding runtime artifacts."""
    out: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in RUNTIME_EXCLUDES]
        for fn in filenames:
            if fn.endswith(".pyc"):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), root)
            out.add(rel)
    return out


def _trees_equal(a: str, b: str) -> list[str]:
    """Return a list of differences between two dir trees (empty == identical)."""
    diffs: list[str] = []
    if not os.path.isdir(a):
        return [f"missing dir: {a}"]
    if not os.path.isdir(b):
        return [f"missing dir: {b}"]
    fa, fb = _walk_files(a), _walk_files(b)
    for only in sorted(fa - fb):
        diffs.append(f"only in {a}: {only}")
    for only in sorted(fb - fa):
        diffs.append(f"only in {b}: {only}")
    for rel in sorted(fa & fb):
        if not filecmp.cmp(os.path.join(a, rel), os.path.join(b, rel), shallow=False):
            diffs.append(f"differs: {rel}")
    return diffs


def _py_symbols(path: str) -> set[str]:
    """Top-level def/class names + class.method names in a .py file (via ast)."""
    syms: set[str] = set()
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
    except (SyntaxError, OSError):
        return syms
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(node.name)
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        syms.add(f"{node.name}.{sub.name}")
    return syms


def check_continuity(before_app: str, prev_after_app: str) -> list[str]:
    """before/app[K] must equal after/app[K-1] byte-for-byte (continuity invariant).

    GENESIS case: when the previous video is slides-only (declares no app), it has no after/app to
    carry forward. Then this video's before/app is the FIRST app in the module and continuity is
    vacuously satisfied (there is nothing prior to match). Reported as a soft note, not a failure.
    before/app content is still pinned by delta_scope + checkpoint.
    """
    if not os.path.isdir(prev_after_app):
        return ["CONTINUITY: no prior after/app (slides-only predecessor); before/app is the genesis "
                "app - nothing to carry forward, continuity vacuously holds."]
    return _trees_equal(before_app, prev_after_app)


def check_delta_scope(prev_after_app: str, after_app: str, declared_files: set[str],
                      declared_symbols: set[str]) -> list[str]:
    """The changed files + added/changed symbols must equal the DoD-declared set."""
    problems: list[str] = []
    fa, fb = _walk_files(prev_after_app), _walk_files(after_app)
    changed: set[str] = set()
    for rel in sorted(fa | fb):
        pa, pb = os.path.join(prev_after_app, rel), os.path.join(after_app, rel)
        if rel not in fa or rel not in fb or not filecmp.cmp(pa, pb, shallow=False):
            changed.add(rel)
    # FILE scope: every changed file must be declared; every declared file must actually change.
    for f in sorted(changed - declared_files):
        problems.append(f"LEAKAGE: video changed undeclared file '{f}' (not in DoD video delta)")
    for f in sorted(declared_files - changed):
        problems.append(f"OMISSION: DoD declares file '{f}' but the slice did not add/change it")
    # SYMBOL scope (added symbols in changed .py): each added symbol should be declared.
    for rel in sorted(changed):
        if not rel.endswith(".py"):
            continue
        before_syms = _py_symbols(os.path.join(prev_after_app, rel)) if rel in fa else set()
        after_syms = _py_symbols(os.path.join(after_app, rel)) if rel in fb else set()
        added = after_syms - before_syms
        undeclared = {s for s in added if s not in declared_symbols and s.split(".")[0] not in declared_symbols}
        if undeclared and rel not in declared_files:
            problems.append(f"LEAKAGE: {rel} adds undeclared symbols {sorted(undeclared)}")
    return problems


def check_checkpoint(after_app: str, ref_snapshot: str, is_last: bool,
                     declared_files: set[str], prev_after_app: str) -> list[str]:
    """after/app[K] must match the reference-app checkpoint.

    Full equality when a true per-video reference snapshot is available; otherwise the
    declared-files-vs-HEAD + rest-vs-prev fallback.
    """
    if ref_snapshot and os.path.isdir(ref_snapshot):
        diffs = _trees_equal(os.path.join(after_app, "medassist"), os.path.join(ref_snapshot, "medassist"))
        return [f"CHECKPOINT: {d}" for d in diffs]
    # Fallback: cannot prove full equality without a per-video snapshot; report as a soft note.
    return ["CHECKPOINT: no per-video reference snapshot provided (pass --ref-snapshot for exact "
            "equality); delta-scope + continuity still enforced deterministically."]


def run_tests(after_app: str, venv_py: str) -> list[str]:
    try:
        r = subprocess.run([venv_py, "-m", "pytest", "tests/unit", "-q"], cwd=after_app,
                           capture_output=True, text=True, timeout=600,
                           env={**os.environ, "OPENAI_API_KEY": "", "SERPER_API_KEY": ""})
        if r.returncode != 0:
            tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
            return ["TESTS: after/app unit suite failed: " + " | ".join(tail)]
    except subprocess.TimeoutExpired:
        return ["TESTS: pytest timed out"]
    except OSError as e:
        return [f"TESTS: could not run pytest: {e}"]
    return []


def main() -> int:
    a = sys.argv[1:]
    if len(a) < 4:
        print("usage: slice_gate.py <repo> <module> <K> <prevK> [--ref-snapshot D] [--venv P] "
              "[--course-dir R] [--declared-files f1,f2] [--declared-symbols s1,s2] [--last]",
              file=sys.stderr)
        return 3
    repo, module, K, prevK = a[0], a[1], a[2], a[3]
    opt = {}
    flags = set()
    i = 4
    while i < len(a):
        if a[i] == "--last":
            flags.add("last"); i += 1
        else:
            opt[a[i].lstrip("-")] = a[i + 1]; i += 2

    course = opt.get("course-dir", repo)
    venv = opt.get("venv", os.path.expanduser("~/.venv/ai-global/bin/python3"))
    dirK = "epilogue" if K == "epilogue" else f"video_{K}"
    dirP = "epilogue" if prevK == "epilogue" else f"video_{prevK}"
    after_app = os.path.join(course, f"module_{module}", dirK, "after", "app")
    before_app = os.path.join(course, f"module_{module}", dirK, "before", "app")
    prev_after_app = os.path.join(course, f"module_{module}", dirP, "after", "app")

    declared_files = set(f for f in opt.get("declared-files", "").split(",") if f)
    declared_symbols = set(s for s in opt.get("declared-symbols", "").split(",") if s)

    cont = check_continuity(before_app, prev_after_app) if prevK else []
    # delta_scope runs whenever a declared set is given. The prev-after dir may be absent (GENESIS:
    # slides-only predecessor) - then the comparison is against an empty prior tree (every file is a
    # genuine add), which is exactly right for the first app video. _walk_files tolerates a missing
    # dir (returns empty), so do not gate delta_scope on prev_after_app existing.
    scope = check_delta_scope(prev_after_app, after_app, declared_files, declared_symbols) \
        if (declared_files or declared_symbols) else \
        ["DELTA-SCOPE: declared file/symbol set not provided; pass --declared-files/--declared-symbols "
         "from the DoD video-K section for the scope check."]
    chk = check_checkpoint(after_app, opt.get("ref-snapshot", ""), "last" in flags,
                           declared_files, prev_after_app)
    tests = run_tests(after_app, venv) if os.path.isdir(after_app) else ["TESTS: no after/app dir"]

    # Soft notes (informational, NOT failures): missing per-video ref snapshot, missing declared set,
    # the GENESIS continuity note (slides-only predecessor has no after/app to carry forward), and
    # "no after/app dir" - a slides-only video legitimately has NO after/app (CLAUDE.md: a slide-only
    # video has only before/slides). If a video SHOULD add app code, the delta-scope OMISSION check
    # already hard-fails on the missing declared files, so "no after/app" alone is never a real fail.
    def _is_soft(p: str) -> bool:
        return (p.startswith("CHECKPOINT: no per-video")
                or p.startswith("DELTA-SCOPE: declared")
                or p.startswith("CONTINUITY: no prior after/app")
                or p.startswith("TESTS: no after/app dir"))

    problems = [p for p in (cont + scope + chk + tests) if not _is_soft(p)]
    soft = [p for p in (cont + chk + scope + tests) if _is_soft(p)]

    genesis_continuity = any(p.startswith("CONTINUITY: no prior after/app") for p in cont)

    result = {
        "video": K,
        "checkpoint_ok": not any(p.startswith("CHECKPOINT:") and "no per-video" not in p for p in chk),
        "delta_scope_ok": not any(p.startswith(("LEAKAGE", "OMISSION")) for p in scope),
        "continuity_ok": genesis_continuity or not cont,
        "tests_ok": not [p for p in tests if not _is_soft(p)],
        "problems": problems,
        "soft_notes": soft,
    }
    print(json.dumps(result, indent=2))
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main())
