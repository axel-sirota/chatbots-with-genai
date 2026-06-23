#!/usr/bin/env python3
"""migration_reconcile.py - RETIRED in the video model (no-op).

This helper reconciled alembic migration heads in the old database-backed (ticket-ocr / SDD-kryla)
runner. The MedAssist course is a recorded VIDEO course with NO database and NO migrations, so there
is nothing to reconcile. The frozen runner (.claude/workflows/wave-execute.js) does not call this
script; it is retained only as an inert no-op so any stale reference does not break a run.

The cross-video continuity property that replaced it (before/app of video K == after/app of video
K-1; video K app_artifact_in == video K-1 app_artifact_out) is checked by the master in
wave-execute.js, not here.
"""
from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    print(
        "migration_reconcile is not used in the video model (no database); retained as a no-op."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
