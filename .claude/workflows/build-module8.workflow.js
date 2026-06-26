export const meta = {
  name: 'build-module8',
  description: 'Build all Module 8 MedAssist course videos SEQUENTIALLY in the wf/module_8 worktree: per video build -> commit -> audit-vs-card (slice_gate.py drift gate + teaching review) -> advance. Module 8 is INFRA/DEPLOY: it containerizes, pushes to ECR, and stands the inherited agent app up on ECS Fargate behind an ALB with the whole stack in Terraform, secrets in Secrets Manager, least-privilege IAM, Grafana monitoring, then scores it live in production. before/app[K] carried from after/app[K-1] byte-for-byte (continuity), sliced from the built reference_app/module8. Strictly sequential; module-level parallelism only (this runs in its own worktree). STOP at the first video that drifts from its card.',
  phases: [{ title: 'Build' }],
}

// Exact paths (this module builds in ITS OWN worktree; all paths are under it).
const WT = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_8'
const PY = '/Users/axelsirota/.venv/ai-global/bin/python3'
const GATE = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_8/.claude/skills/workflow-execute/scripts/slice_gate.py'
const REFDIR = 'module8' // the reference-app / DoD dir name (no underscore)

// Module 8 = 11 numbered videos + epilogue. v1 and v8 are slides-only (NO APP DELTA).
// Module 8 is INFRA/DEPLOY: the inherited agent brain is UNCHANGED; each video's delta is a deploy
// artifact (Dockerfile, push script, Terraform HCL, runbook, prod probe runner) added ALONGSIDE the
// inherited medassist/ package. The app already exists from the prior module, so v1 is slides-only
// over an existing app (not a genesis app); v2 carries the inherited app forward as before/app.
// Each entry: { v, slug, sub (sub_folders), prev (prior video number or 0), dodFiles, dodSymbols }.
// dodFiles/dodSymbols come from reference_app/module8/plans/DEFINITION_OF_DONE_module8.md V-rows.
const VIDEOS = [
  {
    v: '1', slug: 'production-moving-parts', sub: ['slides'], prev: '0',
    dodFiles: '', dodSymbols: '',
  },
  {
    v: '2', slug: 'dockerize-medassist', sub: ['app', 'notebooks', 'slides'], prev: '1',
    dodFiles: 'Dockerfile,.dockerignore,medassist/health.py',
    dodSymbols: 'health_status,mount_health,HEALTH_PATH',
  },
  {
    v: '3', slug: 'push-to-ecr', sub: ['app', 'notebooks', 'slides'], prev: '2',
    dodFiles: 'deploy/build_and_push.sh',
    dodSymbols: '',
  },
  {
    v: '4', slug: 'terraform-basics', sub: ['app', 'notebooks', 'slides'], prev: '3',
    dodFiles: 'terraform/provider.tf,terraform/backend.tf,terraform/variables.tf',
    dodSymbols: '',
  },
  {
    v: '5', slug: 'network-and-cluster', sub: ['app', 'notebooks', 'slides'], prev: '4',
    dodFiles: 'terraform/vpc.tf,terraform/ecs_cluster.tf',
    dodSymbols: '',
  },
  {
    v: '6', slug: 'service-task-alb', sub: ['app', 'notebooks', 'slides'], prev: '5',
    dodFiles: 'terraform/ecs_service.tf,terraform/alb.tf,terraform/outputs.tf',
    dodSymbols: '',
  },
  {
    v: '7', slug: 'secrets-and-iam', sub: ['app', 'notebooks', 'slides'], prev: '6',
    dodFiles: 'terraform/secrets.tf,terraform/iam.tf',
    dodSymbols: '',
  },
  {
    v: '8', slug: 'apply-and-go-live', sub: ['slides'], prev: '7',
    dodFiles: '', dodSymbols: '',
  },
  {
    v: '9', slug: 'grafana-monitoring', sub: ['app', 'notebooks', 'slides'], prev: '8',
    dodFiles: 'terraform/monitoring.tf',
    dodSymbols: '',
  },
  {
    v: '10', slug: 'update-rollback-teardown', sub: ['app', 'notebooks', 'slides'], prev: '9',
    dodFiles: 'terraform/RUNBOOK.md,deploy/build_and_push.sh,tests/smoke/test_smoke_ops_flow.py',
    dodSymbols: '',
  },
  {
    v: '11', slug: 'production-scored-observed', sub: ['app', 'notebooks', 'slides'], prev: '10',
    dodFiles: 'deploy/prod_probe.py,tests/smoke/test_smoke_prod_probe.py',
    dodSymbols: 'run_production_probes,production_scoreboard_markdown,resolve_prod_url,PROD_URL_ENV',
  },
  {
    v: 'epilogue', slug: 'hipaa_ready_medassist', sub: ['app', 'notebooks', 'slides'], prev: '11',
    dodFiles: 'terraform/kms.tf,terraform/cloudtrail.tf,terraform/HIPAA_CHECKLIST.md',
    dodSymbols: 'bedrock_retrieve,classify_remote,bedrock_kb_id,classifier_endpoint,aws_region',
  },
]

function dirName(k) { return k === 'epilogue' ? 'epilogue' : `video_${k}` }

const BUILD_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['video', 'built_subfolders', 'committed', 'commit_sha', 'summary'],
  properties: {
    video: { type: 'string' },
    built_subfolders: { type: 'string' },
    committed: { type: 'boolean' },
    commit_sha: { type: 'string' },
    summary: { type: 'string' },
  },
}

const AUDIT_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['video', 'drift_pass', 'codex_pass', 'problems', 'findings'],
  properties: {
    video: { type: 'string' },
    drift_pass: { type: 'boolean' },
    codex_pass: { type: 'boolean' },
    problems: { type: 'string' },
    findings: { type: 'string' },
  },
}

function buildPrompt(v) {
  const dir = dirName(v.v)
  const slidesOnly = v.sub.length === 1 && v.sub[0] === 'slides'
  const slidesIn = v.sub.includes('slides')

  let carry
  if (v.prev === '0') {
    carry = `This is the OPENING unit of the module (prev=0). It is SLIDES-ONLY (NO APP DELTA): build
ONLY before/slides; create NO before/app, NO after/app, NO notebooks, NO after/ side. The inherited
prior-module app already exists; this video does not touch it.`
  } else if (v.v === '2') {
    carry = `before/app[2] is the INHERITED prior-module app carried into Module 8: video 1 is
slides-only so there is no prior after/app in this module to carry. Build before/app[2] as the
inherited finished agent app, sliced from the BUILT reference app
${WT}/reference_app/${REFDIR}/ at video 2's BEFORE state (the medassist/ package with NO deploy
files yet). Do not hand-write app code; carve it from the reference app.`
  } else {
    const pdir = dirName(v.prev)
    const prevSlidesOnly = v.prev === '8' // v8 is slides-only: no after/app to carry from it.
    if (prevSlidesOnly) {
      carry = `before/app[${v.v}] carries from the LAST app-bearing video (v7), because the immediate
predecessor v8 is SLIDES-ONLY and has no after/app:
  cp -R ${WT}/module_8/video_7/after/app/.  ${WT}/module_8/${dir}/before/app/
(v7's after/app already exists this run; do NOT reconstruct; remove any __pycache__ after.)`
    } else {
      carry = `before/app[${v.v}] = after/app of the prior video, carried forward BYTE-FOR-BYTE:
  cp -R ${WT}/module_8/${pdir}/after/app/.  ${WT}/module_8/${dir}/before/app/
(the prior after/app already exists this run; do NOT reconstruct; remove any __pycache__ after.)`
    }
  }

  const appBuild = slidesOnly ? '' : `
APP (slice from the reference app, the source of truth):
- ${carry}
- after/app[${v.v}] = before/app[${v.v}] PLUS exactly this video's DoD delta. Slice the delta files
  verbatim from ${WT}/reference_app/${REFDIR}/ at this video's state (the deploy/infra artifacts live
  OUTSIDE medassist/: Dockerfile + .dockerignore at the app root, deploy/, terraform/, tests/smoke/,
  plus medassist/health.py). The inherited medassist/ brain is UNCHANGED - slice it forward as-is and
  add ONLY this video's declared deploy files. Apply ONLY that delta:
    cp -R ${WT}/module_8/${dir}/before/app/.  ${WT}/module_8/${dir}/after/app/   then add/modify delta files.
- DoD video-${v.v} declared files: ${v.dodFiles || '(none)'}
- DoD video-${v.v} declared symbols: ${v.dodSymbols || '(none)'}
- after/app imports clean under ${PY}; NO live cloud calls (aws/docker/terraform CLIs + boto3 mocked
  in tests). TERRAFORM HOUSE RULES: document init -> plan -out terraform_plans/{datetime}.tfplan ->
  apply the SAVED plan; NEVER run terraform destroy; NEVER delete any .tfstate; keep
  terraform/terraform_plans/ gitignored.`

  const nbBuild = v.sub.includes('notebooks') ? `
NOTEBOOKS (from the per-video research plan cell-by-cell, plans/module8/video_${v.v}.md):
- before/notebooks/${v.slug.replace(/-/g, '_')}.ipynb: teaching cells bare # None; setup fully runnable;
  markdown lead-in + HTML on-camera cue per # None; 4-beat arc per concept; diagram placeholder per concept.
- after/notebooks/<same>.ipynb: every # None filled + runnable; cell-for-cell identical to before.` : ''

  const slidesBuild = slidesIn ? `
SLIDES: build module_8/${dir}/before/slides/ by DELEGATING to /build-slides 8 ${v.v} (Dometrain OFFLINE
Reveal deck: vendored reveal + embedded diagram PNGs, NO CDN, NO live mermaid). before/slides only -
there is NEVER an after/slides.` : ''

  return `You are the BUILD step for ONE MedAssist course video in a SEQUENTIAL build that runs in ITS
OWN worktree (module-level parallelism). Module 8, video ${v.v} (slug: ${v.slug}).
WORK ONLY inside ${WT} on branch module_8. Use git -C ${WT} for git. Absolute paths under ${WT}.
SAFETY: create + edit this video's files only; commit; never delete outside module_8/${dir}; no push/merge.

GROUNDING INPUTS (read first, all under ${WT}):
1. CARD:     plans/module8/tasks/video_${v.v}.card.yaml
2. DoD:      reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_${REFDIR}.md (video ${v.v} section + V-rows)
3. RESEARCH: plans/module8/video_${v.v}.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. REFERENCE APP: reference_app/${REFDIR}/ (the BUILT app + infra = code source of truth)

RUN /build-video ${v.v} in BLANKET-GO mode (autonomous, no human 5-cell checkpoints; validation +
AI-tells scan still run at every batch boundary). sub_folders: [${v.sub.join(', ')}]. Build ONLY these.
Course dir: module_8/${dir}/
${appBuild}${nbBuild}${slidesBuild}
DIAGRAMS: fill the research plan's <!-- DIAGRAM --> placeholders as .mmd under plans/module8/video_${v.v}/diagrams/.

RULES: plain ASCII, zero AI-tells (no em/en dash, no Unicode multiply, no bare --- in prose). Use ${PY}
for import smoke; NO live cloud calls. Never commit __pycache__:
  find ${WT}/module_8/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null

COMMIT on module_8 (the durable checkpoint):
  find ${WT}/module_8/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  git -C ${WT} add module_8/${dir} plans/module8/video_${v.v}/diagrams 2>/dev/null
  git -C ${WT} commit -m "build(m8 ${v.v}): ${v.slug}"
  git -C ${WT} rev-parse HEAD

ALWAYS call StructuredOutput at the end: video, built_subfolders, committed (bool), commit_sha
(from rev-parse, or ""), one-line summary.`
}

function auditPrompt(v) {
  const dir = dirName(v.v)
  const prevDir = dirName(v.prev)
  const slidesOnly = v.sub.length === 1 && v.sub[0] === 'slides'
  const lastFlag = v.v === 'epilogue' ? ' --last' : ''
  const declared = (v.dodFiles || v.dodSymbols)
    ? `--declared-files "${v.dodFiles}" --declared-symbols "${v.dodSymbols}"`
    : '--declared-files "" --declared-symbols ""'
  // v9's immediate predecessor v8 is slides-only (no after/app): continuity for v9 carries from v7.
  const prevSlidesOnly = v.prev === '8'
  const contDir = prevSlidesOnly ? 'video_7' : prevDir

  return `You are the AUDIT step (audit video AGAINST ITS CARD) for Module 8 video ${v.v} (${v.slug}),
built in ${WT} on branch module_8. Judge the COMMITTED tree, do not fix. Two checks, deterministic first.

DRIFT GATE (deterministic - run slice_gate.py, report exactly what it prints):
  ${PY} ${GATE} ${WT} 8 ${v.v} ${v.prev} --course-dir ${WT} --venv ${PY} ${declared}${lastFlag}
It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
and exits 0 (pass) or 2 (fail). Capture the full JSON.
PASS iff exit 0 AND the printed "problems" array is EMPTY. Soft notes are NOT failures (the slides-only
genesis-continuity note${v.prev === '1' || prevSlidesOnly ? ' for this video (predecessor is slides-only)' : ''},
the no-per-video-snapshot checkpoint note, the no-declared-set note for the slides-only videos).
Set drift_pass accordingly; put the joined problems array in "problems" (or "").

TEACHING-LAYER CHECK (vs the card + DoD V-rows; judge git-tracked files only, ignore __pycache__/
.pytest_cache/.ipynb_checkpoints):
- Only the card's sub_folders were built (${v.sub.join(', ')}); no invented sub-folder; never after/slides.
${slidesOnly
  ? '- This is SLIDES-ONLY: ONLY before/slides exists; no app, no notebooks, no after/ side.'
  : `- after/app = before/app + exactly the DoD video-${v.v} delta; imports clean under ${PY}.
- The inherited medassist/ brain is UNCHANGED (Module 8 only adds deploy/infra files alongside it).
- Continuity: ${v.prev === '0' ? 'opener (no prior after/app), continuity vacuous.' : `diff -rq --exclude=__pycache__ ${WT}/module_8/${contDir}/after/app ${WT}/module_8/${dir}/before/app must be empty${prevSlidesOnly ? ' (predecessor v8 is slides-only, so continuity carries from v7).' : '.'}`}
- TERRAFORM HOUSE RULES hold: saved-plan apply documented, no terraform destroy run, no .tfstate deleted,
  terraform/terraform_plans/ gitignored.
${v.sub.includes('notebooks') ? '- before notebook teaching cells are bare # None (committed source == "# None"); after every # None filled + cell-for-cell parity; 4-beat + diagram per concept.' : ''}
${v.sub.includes('slides') ? '- before/slides present, offline Dometrain Reveal deck (vendored reveal, embedded PNGs, no CDN/live-mermaid).' : ''}`}
- AI-tells clean across module_8/${dir} (no em/en dash, no Unicode multiply, no bare --- in prose).
You MAY use codex if available (codex exec --model gpt-5.5 -C ${WT} ...); else do the audit yourself.
Set codex_pass = true iff the teaching-layer check is clean; put real findings in "findings" (or "").

ALWAYS call StructuredOutput at the end: video, drift_pass (bool), codex_pass (bool), problems, findings.`
}

const summary = []
for (const v of VIDEOS) {
  phase('Build')

  // BUILD (commits on module_8). git is the source of truth, not the agent return - so a skipped
  // StructuredOutput must not abort the run: swallow it with .catch(() => null).
  const build = await agent(buildPrompt(v), {
    label: `build:m8-${v.v}`, phase: 'Build', schema: BUILD_SCHEMA,
  }).catch(() => null)

  // AUDIT video K against its card (deterministic drift gate + teaching-layer review).
  const audit = await agent(auditPrompt(v), {
    label: `audit:m8-${v.v}`, phase: 'Build', schema: AUDIT_SCHEMA,
  }).catch(() => null)

  const built = !!(build && build.committed)
  const driftPass = !!(audit && audit.drift_pass)
  const codexPass = !!(audit && audit.codex_pass)
  const ok = driftPass && codexPass
  summary.push({
    video: v.v, slug: v.slug, built,
    commit_sha: build ? (build.commit_sha || '') : '',
    drift_pass: driftPass, codex_pass: codexPass,
  })
  log(`m8 v${v.v} (${v.slug}): built=${built} drift_pass=${driftPass} codex_pass=${codexPass}`)

  // STOP the loop on a real drift or teaching fail. A broken video corrupts every later carry, and
  // the history up to the last good (committed) video stays clean - resume from git, never rebuild.
  if (!ok) {
    log(`STOPPING at v${v.v}: ${audit ? (audit.problems || audit.findings || 'audit failed') : 'no audit result'}.`)
    return { stoppedAt: v.v, summary }
  }
}

return { done: true, total: VIDEOS.length, summary }
