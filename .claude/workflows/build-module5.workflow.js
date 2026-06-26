export const meta = {
  name: 'build-module5',
  description: 'Build all Module 5 MedAssist course videos SEQUENTIALLY in the wf/module_5 worktree: per video build -> commit -> audit-vs-card (slice_gate.py drift gate + teaching review) -> advance. before/app[K] carried from after/app[K-1] byte-for-byte (continuity), sliced from the built reference_app/module5. Module 5 fills the Module 4 specialist slots with a LoRA summarizer + classifier, delegates from the agent, and proves it with DeepEval. Strictly sequential; module-level parallelism only (this runs in its own worktree). STOP at the first video that drifts from its card.',
  phases: [{ title: 'Build' }],
}

// Exact paths (this module builds in ITS OWN worktree; all paths are under it).
const WT = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_5'
const PY = '/Users/axelsirota/.venv/ai-global/bin/python3'
const GATE = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_5/.claude/skills/workflow-execute/scripts/slice_gate.py'
const REFDIR = 'module5' // the reference-app / DoD dir name (no underscore)

// Module 5 = 11 numbered videos + epilogue. v1 slides-only (genesis: prev=0, no before/app).
// v2 is the genesis APP video (v1 had no app), so before/app[2] is the finished Module 4 app.
// Each entry: { v, slug, sub (sub_folders), prev (prior video number or 0), dodFiles, dodSymbols }.
// dodFiles/dodSymbols come from reference_app/module5/plans/DEFINITION_OF_DONE_module5.md V-rows.
// dodFiles are relative to medassist/ inside the sliced app, matching the DoD per-video delta.
const VIDEOS = [
  {
    v: '1', slug: 'finetuning-peft', sub: ['slides'], prev: '0',
    dodFiles: '', dodSymbols: '',
  },
  {
    v: '2', slug: 'generalist-wrong-tool', sub: ['app', 'notebooks', 'slides'], prev: '1',
    dodFiles: 'specialists/__init__.py,specialists/baseline.py,tests/unit/test_baseline.py',
    dodSymbols: 'generalist_baseline,TaskResult',
  },
  {
    v: '3', slug: 'summarization-data', sub: ['app', 'notebooks', 'slides'], prev: '2',
    dodFiles: 'specialists/data_summ.py,tests/unit/test_data_summ.py',
    dodSymbols: 'load_summ_data,SUMM_PREFIX',
  },
  {
    v: '4', slug: 'finetune-summarizer', sub: ['app', 'notebooks', 'slides'], prev: '3',
    dodFiles: 'specialists/train_summarizer.py,tests/unit/test_train_summarizer.py',
    dodSymbols: 'train_summarizer,SummarizerTrainConfig',
  },
  {
    v: '5', slug: 'check-summarizer', sub: ['app', 'notebooks', 'slides'], prev: '4',
    dodFiles: 'specialists/summarizer.py,tests/unit/test_summarizer.py',
    dodSymbols: 'summarize,load_summarizer',
  },
  {
    v: '6', slug: 'classification-data', sub: ['app', 'notebooks', 'slides'], prev: '5',
    dodFiles: 'specialists/data_clf.py,tests/unit/test_data_clf.py',
    dodSymbols: 'load_clf_data,LABELS,ID2LABEL,LABEL2ID',
  },
  {
    v: '7', slug: 'finetune-classifier', sub: ['app', 'notebooks', 'slides'], prev: '6',
    dodFiles: 'specialists/train_classifier.py,tests/unit/test_train_classifier.py',
    dodSymbols: 'train_classifier,ClassifierTrainConfig',
  },
  {
    v: '8', slug: 'check-classifier', sub: ['app', 'notebooks', 'slides'], prev: '7',
    dodFiles: 'specialists/classifier.py,tests/unit/test_classifier.py',
    dodSymbols: 'classify,load_classifier',
  },
  {
    v: '9', slug: 'delegate-specialists', sub: ['app', 'notebooks', 'slides'], prev: '8',
    dodFiles: 'specialists/specialist_tools.py,agent/medassist.py,tests/unit/test_specialist_tools.py',
    dodSymbols: 'specialist_tools',
  },
  {
    v: '10', slug: 'delegation-policy', sub: ['app', 'notebooks', 'slides'], prev: '9',
    dodFiles: 'agent/delegation.py,tests/unit/test_delegation.py',
    dodSymbols: 'delegation_policy,DelegationPlan,_is_trivial,_context_length,_SUMMARIZE_MIN_CHARS,_INLINE_CUES',
  },
  {
    v: '11', slug: 'measure-specialist-vs-generalist', sub: ['app', 'notebooks', 'slides'], prev: '10',
    dodFiles: 'specialists/compare_eval.py,tests/eval/specialist_cases.py,tests/unit/test_compare_eval.py',
    dodSymbols: 'compare_specialists,CompareCase,CompareReport,SPECIALIST_CASES',
  },
  {
    v: 'epilogue', slug: 'specialists-aws', sub: ['app', 'notebooks', 'slides'], prev: '11',
    dodFiles: 'specialists/aws_serving.py,config.py,tests/unit/test_aws_serving.py',
    dodSymbols: 'merge_summarizer_for_bedrock,import_summarizer_to_bedrock,bedrock_summarize,deploy_classifier_to_sagemaker,sagemaker_classify,serving_backend,DEFAULT_SPECIALIST_BACKEND,MEDASSIST_SPECIALIST_BACKEND,bedrock_summarizer_arn,sagemaker_classifier_endpoint,aws_region',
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
prior after/app to carry. Build before/app[2] as the finished Module 4 app (the precondition this
module extends), content pinned by the DoD video-2 delta. Slice every app file from the BUILT
reference app ${WT}/reference_app/${REFDIR}/ at video 2's state (do not hand-write app code).`
  } else {
    const pdir = dirName(v.prev)
    carry = `before/app[${v.v}] = after/app of the prior video, carried forward BYTE-FOR-BYTE:
  cp -R ${WT}/module_5/${pdir}/after/app/.  ${WT}/module_5/${dir}/before/app/
(the prior after/app already exists this run; do NOT reconstruct; remove any __pycache__ after.)`
  }

  const appBuild = slidesOnly ? '' : `
APP (slice from the reference app, the source of truth):
- ${carry}
- after/app[${v.v}] = before/app[${v.v}] PLUS exactly this video's DoD delta. Slice the delta files
  verbatim from ${WT}/reference_app/${REFDIR}/medassist/ at this video's state; if a file is the later
  form, slice it back to THIS video's form per the DoD video-${v.v} delta. Apply ONLY that delta:
    cp -R ${WT}/module_5/${dir}/before/app/.  ${WT}/module_5/${dir}/after/app/   then add/modify delta files.
  Note: video 9 MODIFIES agent/medassist.py (registers specialist_tools) rather than adding a new
  file; slice only that registration delta, not the whole agent.
- DoD video-${v.v} declared files (relative to medassist/): ${v.dodFiles || '(none)'}
- DoD video-${v.v} declared symbols: ${v.dodSymbols || '(none)'}
- after/app imports clean under ${PY}; NO live API calls and NO full training run (OpenAI / HF /
  boto3 / DeepEval mocked or smoke-trained in tests; fine-tune tests are tiny-fixture smoke-trains).`

  const nbBuild = v.sub.includes('notebooks') ? `
NOTEBOOKS (from the per-video research plan cell-by-cell, plans/module5/video_${v.v}.md):
- before/notebooks/${v.slug.replace(/-/g, '_')}.ipynb: teaching cells bare # None; setup fully runnable;
  markdown lead-in + HTML on-camera cue per # None; 4-beat arc per concept; diagram placeholder per concept.
- after/notebooks/<same>.ipynb: every # None filled + runnable; cell-for-cell identical to before.` : ''

  const slidesBuild = slidesIn ? `
SLIDES: build module_5/${dir}/before/slides/ by DELEGATING to /build-slides 5 ${v.v} (Dometrain OFFLINE
Reveal deck: vendored reveal + embedded diagram PNGs, NO CDN, NO live mermaid). before/slides only -
there is NEVER an after/slides.` : ''

  return `You are the BUILD step for ONE MedAssist course video in a SEQUENTIAL build that runs in ITS
OWN worktree (module-level parallelism). Module 5, video ${v.v} (slug: ${v.slug}).
WORK ONLY inside ${WT} on branch module_5. Use git -C ${WT} for git. Absolute paths under ${WT}.
SAFETY: create + edit this video's files only; commit; never delete outside module_5/${dir}; no push/merge.

GROUNDING INPUTS (read first, all under ${WT}):
1. CARD:     plans/module5/tasks/video_${v.v}.card.yaml
2. DoD:      reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_${REFDIR}.md (video ${v.v} section + V-rows)
3. RESEARCH: plans/module5/video_${v.v}.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. TRANSITION BRIEF: plans/module5/TRANSITION.md (this video's row + the build loop)
5. REFERENCE APP: reference_app/${REFDIR}/ (the BUILT app = app-code source of truth)

RUN /build-video ${v.v} in BLANKET-GO mode (autonomous, no human 5-cell checkpoints; validation +
AI-tells scan still run at every batch boundary). sub_folders: [${v.sub.join(', ')}]. Build ONLY these.
Course dir: module_5/${dir}/
${appBuild}${nbBuild}${slidesBuild}
DIAGRAMS: fill the research plan's <!-- DIAGRAM --> placeholders as .mmd under plans/module5/video_${v.v}/diagrams/.

RULES: plain ASCII, zero AI-tells (no em/en dash, no Unicode multiply, no bare --- in prose). Use ${PY}
for import smoke; NO live API calls; NO full GPU training (smoke-train tiny fixtures only). Never commit
__pycache__ / .pytest_cache / .ipynb_checkpoints / adapter artifacts:
  find ${WT}/module_5/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null

COMMIT on module_5 (the durable checkpoint):
  find ${WT}/module_5/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  git -C ${WT} add module_5/${dir} plans/module5/video_${v.v}/diagrams 2>/dev/null
  git -C ${WT} commit -m "build(m5 ${v.v}): ${v.slug}"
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

  return `You are the AUDIT step (audit video AGAINST ITS CARD) for Module 5 video ${v.v} (${v.slug}),
built in ${WT} on branch module_5. Judge the COMMITTED tree, do not fix. Two checks, deterministic first.

DRIFT GATE (deterministic - run slice_gate.py, report exactly what it prints):
  ${PY} ${GATE} ${WT} 5 ${v.v} ${v.prev} --course-dir ${WT} --venv ${PY} ${declared}${lastFlag}
It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
and exits 0 (pass) or 2 (fail). Capture the full JSON.
PASS iff exit 0 AND the printed "problems" array is EMPTY. Soft notes are NOT failures (the slides-only
genesis-continuity note${v.v === '2' ? ' for this genesis app video' : ''}, the no-per-video-snapshot
checkpoint note). Set drift_pass accordingly; put the joined problems array in "problems" (or "").

TEACHING-LAYER CHECK (vs the card + DoD V-rows; judge git-tracked files only, ignore __pycache__/
.pytest_cache/.ipynb_checkpoints/adapter artifacts):
- Only the card's sub_folders were built (${v.sub.join(', ')}); no invented sub-folder; never after/slides.
${slidesOnly
  ? '- This is SLIDES-ONLY: ONLY before/slides exists; no app, no notebooks, no after/ side.'
  : `- after/app = before/app + exactly the DoD video-${v.v} delta; imports clean under ${PY}.
- Continuity: ${v.prev === '1' ? 'genesis app video (video 1 is slides-only, no prior after/app); before/app[2] is the finished Module 4 app, continuity to a prior video is vacuous.' : `diff -rq --exclude=__pycache__ ${WT}/module_5/${prevDir}/after/app ${WT}/module_5/${dir}/before/app must be empty.`}
${v.sub.includes('notebooks') ? '- before notebook teaching cells are bare # None (committed source == "# None"); after every # None filled + cell-for-cell parity; 4-beat + diagram per concept.' : ''}
${v.sub.includes('slides') ? '- before/slides present, offline Dometrain Reveal deck (vendored reveal, embedded PNGs, no CDN/live-mermaid).' : ''}
- No full training run and no live external call committed (fine-tune tests are tiny-fixture smoke-trains; OpenAI/HF/boto3/DeepEval mocked).`}
- AI-tells clean across module_5/${dir} (no em/en dash, no Unicode multiply, no bare --- in prose).
You MAY use codex if available (codex exec --model gpt-5.5 -C ${WT} ...); else do the audit yourself.
Set codex_pass = true iff the teaching-layer check is clean; put real findings in "findings" (or "").

ALWAYS call StructuredOutput at the end: video, drift_pass (bool), codex_pass (bool), problems, findings.`
}

const summary = []
for (const v of VIDEOS) {
  phase('Build')

  // BUILD (commits on module_5). git is the source of truth, not the agent return - so a skipped
  // StructuredOutput must not abort the run: swallow it with .catch(() => null).
  const build = await agent(buildPrompt(v), {
    label: `build:m5-${v.v}`, phase: 'Build', schema: BUILD_SCHEMA,
  }).catch(() => null)

  // AUDIT video K against its card (deterministic drift gate + teaching-layer review).
  const audit = await agent(auditPrompt(v), {
    label: `audit:m5-${v.v}`, phase: 'Build', schema: AUDIT_SCHEMA,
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
  log(`m5 v${v.v} (${v.slug}): built=${built} drift_pass=${driftPass} codex_pass=${codexPass}`)

  // STOP the loop on a real drift or teaching fail. A broken video corrupts every later carry, and
  // the history up to the last good (committed) video stays clean - resume from git, never rebuild.
  if (!ok) {
    log(`STOPPING at v${v.v}: ${audit ? (audit.problems || audit.findings || 'audit failed') : 'no audit result'}.`)
    return { stoppedAt: v.v, summary }
  }
}

return { done: true, total: VIDEOS.length, summary }
