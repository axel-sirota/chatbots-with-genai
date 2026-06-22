# 05 - Workflow: AUDIT (runbook)

Status: PROVEN for the per-plan gate (`/verify-research`) and the continuity reconcile. The
adversarial reads (`/audit`, `/audit-notebook`) are available and recommended but optional.

Risk: low (read-only checks; no artifacts changed). Owner: orchestrator.

The audit phase sits between RESEARCH and BUILD. Its job: do not let a weak or inconsistent plan
reach the build. Nothing here writes course content; it gates and indexes.

## The gates, in order

### Gate A - per-plan verification (`/verify-research <K>`)

Each `plans/module<N>/video_<K>.md` must PASS `/verify-research`. It checks roughly 14 things:
required sections present, deliverable paths correct, the 4-beat arc on every concept, a diagram
placeholder per concept, teaching cells are bare `# None`, Beat 4 references the prior app artifact,
setup cells runnable, `app_artifact_in`/`out` stated, the RESEARCH VALIDATED block has sources,
AI-tells clean, stack and branding correct, and the INDEX row.

`/verify-research` itself hard-stops if the manifest is missing, so the manifest must exist before
any audit can run.

On FAIL: re-run `/run-research-video <K>` for that one video with the gate's feedback, then
re-verify. Never hand-patch a plan to make a gate pass, and never fabricate.

### Gate B - continuity reconcile (across all videos)

Read every plan in order and confirm the chain:

> video K `app_artifact_in` == video K-1 `app_artifact_out`

Module 1's verified chain:

```
v1 []  ->  v2 medassist_script  ->  v3 medassist_app  ->  v4 +memory+sysprompt
   ->  v5 +web_search  ->  v6 +file_search  ->  ep same on Bedrock
```

Also confirm each video's `sub_folders` match the confirmed video list.

On a break: re-run only the offending video's research; do not rewrite plans by hand to force the
chain to line up.

### Gate C - AI-tells scan

Scan every plan for em dashes, en dashes, the Unicode multiplication sign, and bare `---`
separators in prose. Plain ASCII only. This is a zero-tolerance house rule.

### Gate D - adversarial reads (optional but recommended)

`/audit <plan-file>` does an adversarial read of a research plan; `/audit-notebook` does the same for
a built notebook pair. Use these for a deeper second opinion, especially on the first module or when
a plan looks thin. They produce a report, not edits.

## After the gates pass: write the index

The orchestrator owns `plans/module<N>/INDEX.md`. One row per video, with columns: research,
verified, card, build. After AUDIT, set research and verified to checked; leave card and build for
later phases.

```
| id    | slug                  | research plan                   | research | verified | card | build |
|-------|-----------------------|---------------------------------|----------|----------|------|-------|
| m1-v1 | finished-demo         | plans/module1/video_1.md        | [x]      | [x]      | [ ]  | [ ]   |
```

## What "done" looks like for AUDIT

- Every plan PASSED `/verify-research`.
- The continuity chain holds end to end.
- AI-tells clean across all plans.
- `INDEX.md` written with research and verified checked.

Then, and only then, proceed to cards (`/workflow-plan`, GATE 2) and BUILD.
