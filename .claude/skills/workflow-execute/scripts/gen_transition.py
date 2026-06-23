#!/usr/bin/env python3
"""gen_transition.py - write TRANSITION.md into each video worktree (the VIDEO model).

Each TRANSITION.md is the build agent's complete, autonomous brief for ONE video: the video id and
slug, its branch, pointers to its research plan and card, the build command, the files it owns, the
before/after app continuity note, and the video hard rules + definition of done. This is a recorded
video course: there is no backing database and no spec-driven pipeline ceremony to carry here.

Where the video facts come from
-------------------------------
This script does NOT re-implement card parsing. It shells out to the FROZEN reader load_wave.py
(its sibling) with --json and consumes the exact plan it emits:
    { "plan": { "module", "videos": [ {id, slug, research_plan, build_command, files_owned,
                 app_artifact_in, app_artifact_out}, ... ], "merge_order", "overlaps" },
      "problems": [...] }
That is the same plan wave-execute.js drives from, so the transition briefs and the runner agree by
construction. If load_wave.py reports problems (a non-empty `problems`), the module is unsafe to run
and this script refuses (the plan must be fixed in the planner first).

Worktree path (matches the frozen runner)
------------------------------------------
wave-execute.js places each video worktree at  <repo>/wf/module_<N>/video_<K>  and cd's the build
agent there. We write TRANSITION.md to that same path so the agent finds it where the runner expects.

Usage:
    gen_transition.py <module-plan-dir> [--module N]
        <module-plan-dir> is plans/module<N>/ (the dir load_wave.py reads tasks/ from). Whatever
        load_wave.py accepts here, this script accepts (it passes the args straight through).

Exit:
    0  all transition files written
    2  load_wave.py reported the plan is unsafe to run (problems non-empty), or a worktree is missing
    3  bad input / could not run load_wave.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise SystemExit("ERROR: not inside a git repository (git rev-parse --show-toplevel failed)")
    return Path(out.stdout.strip())


def _load_plan(passthrough_args: list[str]) -> dict:
    """Run the sibling load_wave.py --json and return its parsed {plan, problems} object."""
    cmd = [sys.executable, str(HERE / "load_wave.py"), *passthrough_args, "--json"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 3:
        sys.stderr.write(res.stderr)
        raise SystemExit("ERROR: load_wave.py could not read the module plan (bad input).")
    if not res.stdout.strip():
        sys.stderr.write(res.stderr)
        raise SystemExit("ERROR: load_wave.py produced no JSON output.")
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError as e:
        sys.stderr.write(res.stdout)
        raise SystemExit(f"ERROR: could not parse load_wave.py JSON: {e}")
    # load_wave.py exit 2 means problems non-empty (unsafe to run); surface it.
    if res.returncode == 2:
        data["_unsafe"] = True
    return data


def _video_num(vid: str) -> str | None:
    m = re.search(r"v(\d+)", vid)
    return m.group(1) if m else None


def _module_num(plan: dict, vid: str) -> str | None:
    mod = plan.get("module")
    if mod is not None:
        return str(mod)
    m = re.search(r"m(\d+)", vid)
    return m.group(1) if m else None


RULES = """\
## Hard rules (read first - you are an ATOMIC, AUTONOMOUS video-build agent)
- You own exactly ONE video (this one). This is a recorded video course, NOT a spec-driven
  pipeline. Do NOT run any /request, /specify, /skeleton, /clarify, /implement, /tests, /dod-test or
  /finish-feature step. Do NOT create or touch anything under a markers directory.
- Do NOT ask for human approval. Do NOT pause for confirmation or clarification. Everything you need
  is in THIS file plus the research plan and card it points to (both already passed verification).
  Execute the build end to end and finish.
- Build ONLY the sub-folders this video actually has (before/after x app/notebooks/slides). A video
  OMITS any sub-folder it does not use; never invent one. The card / research plan is authoritative
  for which sub-folders exist.
- Notebooks are a RECORDING SCAFFOLD, not an exercise: before/notebooks teaching cells are a bare
  `# None` the instructor fills live on camera; setup cells (pip install, imports, key load) are
  ALWAYS fully runnable in both before and after. after/notebooks fills EVERY `# None` and stays
  cell-for-cell identical to before/notebooks otherwise. Each `# None` has a short markdown lead-in
  and an on-camera narration cue above it. Concept notebooks are diagram-first (a Mermaid diagram
  before the code).
- Run Python with the worktree venv: `.venv/bin/python3 ...` (symlinked into this worktree, along
  with .env and the shared assets/ corpus).
- COMMIT your work on THIS branch. Do NOT push. Do NOT merge - the master merges your branch into
  the module integration branch.
- Plain ASCII only in all authored content: no em dash, no en dash, no Unicode multiplication sign,
  no bare three-hyphen separators. Emojis in headers are fine.
- If you are hard-blocked, STOP and report the exact blocker. Never fake or stub a deliverable.
"""


def _transition_text(v: dict, mod: str, vk: str, wt: Path) -> str:
    branch = f"wf/module_{mod}/video_{vk}"
    research_plan = v.get("research_plan") or f"plans/module{mod}/video_{vk}.md"
    card = f"plans/module{mod}/tasks/video_{vk}.card.yaml"
    build_command = v.get("build_command") or f"/build-video {vk}"
    files_owned = v.get("files_owned") or []
    a_in = v.get("app_artifact_in") or []
    a_out = v.get("app_artifact_out") or []

    files_block = "\n".join(f"- {f}" for f in files_owned) if files_owned else "- (none listed)"

    if a_in:
        in_note = (
            f"app_artifact_in (carried IN from the prior video after/app, by exact name): "
            f"{', '.join(a_in)}.\n"
            f"before/app MUST equal the prior video after/app byte for byte and contain these."
        )
    else:
        in_note = (
            "app_artifact_in: none (module's first video; before/app may be empty or a bare scaffold)."
        )
    out_note = (
        f"app_artifact_out (this video produces OUT in its after/app, by exact name): "
        f"{', '.join(a_out)}." if a_out else "app_artifact_out: none declared."
    )

    return f"""# TRANSITION - {v.get('id', '')}  ({v.get('slug', '')})

You are the build agent for video **{v.get('id', '')}** ({v.get('slug', '')}).
Work ONLY inside this worktree:
`{wt}` (branch `{branch}`).

{RULES}

## Context to read (paths are repo-relative)
- `{research_plan}` - this video's research / build plan (read it IN FULL before building).
- `{card}` - this video's task card (id, slug, build command, files_owned, app artifacts).
- `CLAUDE.md` - the course model (module -> video, before/after x app/notebooks/slides).

## Build command
Run in blanket-go mode: `{build_command}`  (== /build-video {vk}).

## Files you own (write ONLY these)
{files_block}

## App spine continuity
{in_note}
{out_note}

## Definition of done
- before/app and after/app present and runnable (both import / smoke-run), IF this video has an app.
- before/notebooks teaching cells are bare `# None` with runnable setup cells; after/notebooks fills
  every `# None` and runs; before and after are cell-for-cell identical except the filled cells - IF
  this video has notebooks.
- before/slides present as an HTML concept deck - IF the card lists slides (slides are before-side
  only; there is no after/slides).
- AI-tells clean: plain ASCII throughout the authored content.
- Committed on `{branch}`. Not pushed, not merged. Then report back to the master.
"""


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1].startswith("--") and "--module" not in argv[1]:
        sys.stderr.write("usage: gen_transition.py <module-plan-dir> [--module N]\n")
        return 3

    root = _repo_root()
    passthrough = argv[1:]
    data = _load_plan(passthrough)
    plan = data.get("plan") or {}
    problems = data.get("problems") or []
    videos = plan.get("videos") or []

    if data.get("_unsafe") or problems:
        sys.stderr.write("REFUSING: load_wave.py reports the module is UNSAFE to run:\n")
        for p in problems:
            sys.stderr.write(f"  - {p}\n")
        sys.stderr.write("Fix the plan in the planner, then re-run.\n")
        return 2

    if not videos:
        sys.stderr.write("ERROR: load_wave.py returned no videos.\n")
        return 3

    written = 0
    missing = 0
    for v in videos:
        vid = str(v.get("id", ""))
        vk = _video_num(vid)
        mod = _module_num(plan, vid)
        if vk is None or mod is None:
            sys.stderr.write(f"!! cannot derive module/video number from id '{vid}'; skipping\n")
            missing += 1
            continue
        wt = root / "wf" / f"module_{mod}" / f"video_{vk}"
        if not wt.is_dir():
            sys.stderr.write(
                f"!! worktree missing for {vid}: {wt} (bring it up first: "
                f"worktree.sh up video_{vk} module_{mod})\n"
            )
            missing += 1
            continue
        (wt / "TRANSITION.md").write_text(_transition_text(v, mod, vk, wt), encoding="utf-8")
        written += 1
        print(f"wrote {wt / 'TRANSITION.md'}  ({vid})")

    print(f"\n{written}/{len(videos)} transition files written"
          + (f"; {missing} worktree(s) missing" if missing else ""))
    return 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
