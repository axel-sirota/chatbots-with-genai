export const meta = {
  name: 'build-module8',
  description: 'Build all Module 8 MedAssist course videos SEQUENTIALLY in the wf/module_8 worktree: per video build -> commit -> audit-vs-card (slice_gate.py drift gate + teaching review) -> advance. Module 8 is INFRA/DEPLOY: it containerizes, pushes to ECR, and stands the inherited agent app up on ECS Fargate behind an ALB with the whole stack in Terraform, secrets in Secrets Manager, least-privilege IAM, Grafana monitoring, then scores it live in production. before/app[K] carried from after/app[K-1] byte-for-byte (continuity), sliced from the built reference_app/module8. Strictly sequential; module-level parallelism only (this runs in its own worktree). STOP at the first video that drifts from its card.',
  phases: [{ title: 'Build' }],
}

const WT = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_8'
const PY = '/Users/axelsirota/.venv/ai-global/bin/python3'
const GATE = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_8/.claude/skills/workflow-execute/scripts/slice_gate.py'
const REFDIR = 'module8' // the reference-app / DoD dir name (no underscore)

// VIDEOS: the ordered build units from the DoD summary table + the per-video cards. Per entry:
//   v          video number (or 'epilogue')
//   slug       the card slug (also the commit-message slug + the notebook file stem)
//   sub        the card sub_folders (build ONLY these; v1 + v8 are slides-only, NO APP DELTA)
//   prev       the prior video number for the continuity carry ('0' = genesis, no prior after/app)
//   dodFiles   the files this video adds/changes, RELATIVE TO after/app/ (the tree slice_gate walks).
//              Deploy/infra files (Dockerfile, deploy/, terraform/) live alongside medassist/, not in
//              it; the health helper + prod probe live INSIDE medassist/. Each video's V-row smoke test
//              is declared with the video that introduces it (1:1), matching the v10/v11 pattern.
//   dodSymbols top-level def/class/CONSTANT names added in changed .py files. slice_gate's AST symbol
//              check parses .py ONLY, so pure-HCL terraform videos and the shell-script video carry no
//              symbols (their card app_artifact_out lists Terraform resource ADDRESSES, not Python
//              symbols); symbols are declared only where the delta touches a .py (v2 health, v11 prod
//              probe, the epilogue config/rag).
const VIDEOS = [
  {
    v: '1', slug: 'production-moving-parts', sub: ['slides'], prev: '0',
    dodFiles: '', dodSymbols: '',
  },
  {
    v: '2', slug: 'dockerize-medassist', sub: ['app', 'notebooks', 'slides'], prev: '1',
    // v2 adds the Dockerfile + .dockerignore at app root, the health helper in the package, and the
    // V2.3 docker + health smoke tests. It does NOT change requirements.txt (byte-identical to the
    // inherited Module 7 requirements.txt), so requirements.txt is NOT in the delta.
    dodFiles: 'Dockerfile,.dockerignore,medassist/health.py,tests/smoke/test_docker_image.py,tests/smoke/test_health.py',
    dodSymbols: 'health_status,mount_health,HEALTH_PATH',
  },
  {
    v: '3', slug: 'push-to-ecr', sub: ['app', 'notebooks', 'slides'], prev: '2',
    // v3 adds the build-and-push shell script (no Python symbols) and its V3.3 smoke test.
    dodFiles: 'deploy/build_and_push.sh,tests/smoke/test_build_and_push.py',
    dodSymbols: '',
  },
  {
    v: '4', slug: 'terraform-basics', sub: ['app', 'notebooks', 'slides'], prev: '3',
    // v4 adds the Terraform skeleton (provider/backend/variables) and the V4.4 terraform smoke test.
    // NOTE: tests/smoke/test_terraform_stack.py is the SINGLE smoke file for the whole HCL stack; the
    // later terraform videos (v5 vpc/cluster, v6 service/alb, v7 secrets/iam, v9 monitoring) EXTEND it.
    // If the builder appends new assertions to it in a later video, that video's changed-file set will
    // include it, and the deterministic gate (slice_gate.py delta_scope) will flag it as LEAKAGE unless
    // that file is added to that later video's dodFiles. The auditor MUST reconcile from the gate output:
    // a smoke-file LEAKAGE/OMISSION means add/remove tests/smoke/test_terraform_stack.py from the
    // affected video's declared set so changed-files == declared-files exactly. Declared at v4 (first
    // introduction) here.
    dodFiles: 'terraform/provider.tf,terraform/backend.tf,terraform/variables.tf,tests/smoke/test_terraform_stack.py',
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
    // NO APP DELTA: v8 RUNS the v4-v7 stack (init -> plan -out saved tfplan -> apply saved plan); it
    // adds no HCL file. Slides-only build unit; before/app == after/app of v7 (card in == out).
    dodFiles: '', dodSymbols: '',
  },
  {
    v: '9', slug: 'grafana-monitoring', sub: ['app', 'notebooks', 'slides'], prev: '8',
    // prev=8 is slides-only (no after/app); slice_gate emits a soft "no prior after/app" continuity
    // note (NOT a failure) and before/app[9] carries from after/app[7]. Delta is the monitoring HCL.
    dodFiles: 'terraform/monitoring.tf',
    dodSymbols: '',
  },
  {
    v: '10', slug: 'update-rollback-teardown', sub: ['app', 'notebooks', 'slides'], prev: '9',
    // Ops runbook (documented teardown only; NEVER run terraform destroy, NEVER delete .tfstate) + the
    // V10.4 ops smoke test.
    dodFiles: 'terraform/RUNBOOK.md,tests/smoke/test_ops_flow.py',
    dodSymbols: '',
  },
  {
    v: '11', slug: 'production-scored-observed', sub: ['app', 'notebooks', 'slides'], prev: '10',
    // The v11 delta lives entirely in medassist/deploy/prod_probe.py (it REUSES deploy.probe_runner
    // unchanged and only changes WHERE the URL comes from); it does NOT edit medassist/eval/probes.py.
    // Plus the V11.2 prod-probe smoke test. Paths are relative to after/app/.
    dodFiles: 'medassist/deploy/prod_probe.py,tests/smoke/test_prod_probe.py',
    dodSymbols: 'run_production_probes,production_scoreboard_markdown,resolve_prod_url,PROD_URL_ENV',
  },
  {
    v: 'epilogue', slug: 'hipaa_ready_medassist', sub: ['app', 'notebooks', 'slides'], prev: '11',
    // HIPAA-ready capstone: config/rag routed in-account (bedrock_retrieve / classify_remote +
    // bedrock_kb_id / classifier_endpoint / aws_region settings) plus the compliance HCL (KMS,
    // CloudTrail) and the HIPAA checklist. This is the one UNBUILT tail in the reference app; the CARD
    // is the contract and the builder produces the declared delta. Audited with --last (after/app
    // reconciles against the full reference app + this delta).
    dodFiles: 'medassist/config.py,terraform/kms.tf,terraform/cloudtrail.tf,terraform/HIPAA_CHECKLIST.md',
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
    carry = `This is the GENESIS unit of the module (prev=0). It is SLIDES-ONLY (NO APP DELTA): build
ONLY before/slides; create NO before/app, NO after/app, NO notebooks, NO after/ side.`
  } else if (v.v === '2') {
    carry = `before/app[2] is the GENESIS app of the module: video 1 is slides-only so there is no
prior after/app to carry. Build before/app[2] as the inherited FINISHED prior-module agent app, then
after/app[2] = before/app[2] PLUS video 2's DoD deploy delta (Module 8 ADDS deploy files alongside the
unchanged brain; it never edits the agent). Slice every file from the BUILT reference app
${WT}/reference_app/${REFDIR}/ at video 2's state (do not hand-write app or infra code).`
  } else if (v.v === '9') {
    carry = `before/app[9] carries from the NEAREST prior video that HAS an after/app: video 8 is
slides-only (no after/app), so carry byte-for-byte from after/app of video 7:
  cp -R ${WT}/module_8/video_7/after/app/.  ${WT}/module_8/video_9/before/app/
(the deterministic gate runs with prev=8 and emits a soft "no prior after/app" continuity note for the
slides-only predecessor - NOT a failure; before/app[9] is still pinned by delta-scope + checkpoint.)`
  } else {
    const pdir = dirName(v.prev)
    carry = `before/app[${v.v}] = after/app of the prior video, carried forward BYTE-FOR-BYTE:
  cp -R ${WT}/module_8/${pdir}/after/app/.  ${WT}/module_8/${dir}/before/app/
(the prior after/app already exists this run; do NOT reconstruct; remove any __pycache__ after.)`
  }

  const appBuild = slidesOnly ? '' : `
APP (slice from the reference app, the source of truth):
- ${carry}
- after/app[${v.v}] = before/app[${v.v}] PLUS exactly this video's DoD delta. Slice the delta files
  verbatim from ${WT}/reference_app/${REFDIR}/ at this video's state (deploy/infra files - Dockerfile,
  deploy/, terraform/ - live alongside medassist/, not inside it); if a file is the later form, slice
  it back to THIS video's form per the DoD video-${v.v} delta. Apply ONLY that delta:
    cp -R ${WT}/module_8/${dir}/before/app/.  ${WT}/module_8/${dir}/after/app/   then add/modify delta files.
- DoD video-${v.v} declared files: ${v.dodFiles || '(none)'}
- DoD video-${v.v} declared symbols: ${v.dodSymbols || '(none)'}
- after/app imports clean under ${PY}; NO live API/cloud calls (OpenAI/serper/boto3/aws/docker/
  terraform mocked in tests). Module 8 does NOT change the bot's brain.`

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
WORK ONLY inside ${WT} on branch wf/module_8. Use git -C ${WT} for git. Absolute paths under ${WT}.
SAFETY: create + edit this video's files only; commit; never delete outside module_8/${dir}; no push/merge.

GROUNDING INPUTS (read first, all under ${WT}):
1. CARD:     plans/module8/tasks/video_${v.v}.card.yaml
2. DoD:      reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_${REFDIR}.md (video ${v.v} section + V-rows)
3. RESEARCH: plans/module8/video_${v.v}.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. REFERENCE APP: reference_app/${REFDIR}/ (the BUILT app = app + infra source of truth)

RUN /build-video ${v.v} in BLANKET-GO mode (autonomous, no human 5-cell checkpoints; validation +
AI-tells scan still run at every batch boundary). sub_folders: [${v.sub.join(', ')}]. Build ONLY these.
Course dir: module_8/${dir}/
${appBuild}${nbBuild}${slidesBuild}
DIAGRAMS: fill the research plan's <!-- DIAGRAM --> placeholders as .mmd under plans/module8/video_${v.v}/diagrams/.

TERRAFORM/DEPLOY HOUSE RULES (Module 8): every plan writes a gitignored terraform/terraform_plans/
{datetime}.tfplan; every apply runs a SAVED plan; the build NEVER runs terraform destroy and NEVER
deletes any .tfstate; aws/docker/terraform CLIs are mocked in tests (no live cloud). Do NOT commit any
terraform_plans/*.tfplan or .tfstate.

RULES: plain ASCII, zero AI-tells (no em/en dash, no Unicode multiply, no bare --- in prose). Use ${PY}
for import smoke; NO live API/cloud calls. Never commit __pycache__:
  find ${WT}/module_8/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null

COMMIT on wf/module_8 (the durable checkpoint):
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

  const slidesOnlyPredecessor = v.v === '9'

  return `You are the AUDIT step (audit video AGAINST ITS CARD) for Module 8 video ${v.v} (${v.slug}),
built in ${WT} on branch wf/module_8. Judge the COMMITTED tree, do not fix. Two checks, deterministic first.

DRIFT GATE (deterministic - run slice_gate.py, report exactly what it prints):
  ${PY} ${GATE} ${WT} 8 ${v.v} ${v.prev} --course-dir ${WT} --venv ${PY} ${declared}${lastFlag}
It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
and exits 0 (pass) or 2 (fail). Capture the full JSON.
PASS iff exit 0 AND the printed "problems" array is EMPTY. Soft notes are NOT failures (the slides-only
genesis-continuity note${v.v === '2' ? ' for this genesis app' : ''}${slidesOnly ? ', the slides-only pass-through note for this video' : ''}${slidesOnlyPredecessor ? ', the "no prior after/app" note because the predecessor v8 is slides-only (carry is from after/app[7])' : ''},
the no-per-video-snapshot checkpoint note). Set drift_pass accordingly; put the joined problems array
in "problems" (or "").

TEACHING-LAYER CHECK (vs the card + DoD V-rows; judge git-tracked files only, ignore __pycache__/
.pytest_cache/.ipynb_checkpoints):
- Only the card's sub_folders were built (${v.sub.join(', ')}); no invented sub-folder; never after/slides.
${slidesOnly
  ? '- This is SLIDES-ONLY (no app delta): ONLY before/slides exists; no app, no notebook, no after/ side. before/app == after/app of the prior video (the app chain passes through unchanged).'
  : `- after/app = before/app + exactly the DoD video-${v.v} delta (Module 8 ADDS deploy/infra files - Dockerfile, deploy/, terraform/ - alongside the unchanged brain); imports clean under ${PY}.
- Continuity: ${v.prev === '0' ? 'genesis (no prior after/app), continuity vacuous.' : v.v === '9' ? `predecessor v8 is slides-only (no after/app); before/app[9] carries from after/app[7], so diff -rq --exclude=__pycache__ ${WT}/module_8/video_7/after/app ${WT}/module_8/video_9/before/app must be empty.` : `diff -rq --exclude=__pycache__ ${WT}/module_8/${prevDir}/after/app ${WT}/module_8/${dir}/before/app must be empty.`}
${v.sub.includes('notebooks') ? '- before notebook teaching cells are bare # None (committed source == "# None"); after every # None filled + cell-for-cell parity; 4-beat + diagram per concept.' : ''}
${v.sub.includes('slides') ? '- before/slides present, offline Dometrain Reveal deck (vendored reveal, embedded PNGs, no CDN/live-mermaid).' : ''}`}
- TERRAFORM/DEPLOY HOUSE RULES honored in the authored content: saved-plan apply (never bare apply),
  teardown DOCUMENTED only (no terraform destroy run, no .tfstate deleted), CLIs mocked in tests.
- Module 8 only adds the DEPLOY/INFRA layer; the inherited medassist brain is unchanged (no rewrite).
- AI-tells clean across module_8/${dir} (no em/en dash, no Unicode multiply, no bare --- in prose).
You MAY use codex if available (codex exec --model gpt-5.5 -C ${WT} ...); else do the audit yourself.
Set codex_pass = true iff the teaching-layer check is clean; put real findings in "findings" (or "").

ALWAYS call StructuredOutput at the end: video, drift_pass (bool), codex_pass (bool), problems, findings.`
}

const summary = []
for (const v of VIDEOS) {
  phase('Build')

  const build = await agent(buildPrompt(v), {
    label: `build:m8-${v.v}`, phase: 'Build', schema: BUILD_SCHEMA,
  }).catch(() => null)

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

  if (!ok) {
    log(`STOPPING at v${v.v}: ${audit ? (audit.problems || audit.findings || 'audit failed') : 'no audit result'}.`)
    return { stoppedAt: v.v, summary }
  }
}

return { done: true, total: VIDEOS.length, summary }
