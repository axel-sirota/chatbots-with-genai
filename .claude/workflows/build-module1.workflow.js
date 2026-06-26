export const meta = {
  name: 'build-module1',
  description: 'Build all Module 1 MedAssist course videos SEQUENTIALLY in the wf/module_1 worktree: per video build -> commit -> audit-vs-card (slice_gate.py drift gate + teaching review) -> advance. before/app[K] carried from after/app[K-1] byte-for-byte (continuity), sliced from the built reference_app/module1. Strictly sequential; module-level parallelism only (this runs in its own worktree). STOP at the first video that drifts from its card.',
  phases: [{ title: 'Build' }],
}

// Exact paths (this module builds in ITS OWN worktree; all paths are under it).
const WT = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_1'
const PY = '/Users/axelsirota/.venv/ai-global/bin/python3'
const GATE = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_1/.claude/skills/workflow-execute/scripts/slice_gate.py'
const REFDIR = 'module1' // the reference-app / DoD dir name (no underscore)

// Module 1 = 6 numbered videos + epilogue. v1 slides-only (genesis: prev=0, no before/app).
// Each entry: { v, slug, sub (sub_folders), prev (prior video number or 0), dodFiles, dodSymbols }.
// dodFiles/dodSymbols come from reference_app/module1/plans/DEFINITION_OF_DONE_module1.md V-rows.
const VIDEOS = [
  {
    v: '1', slug: 'finished-demo', sub: ['slides'], prev: '0',
    dodFiles: '', dodSymbols: '',
  },
  {
    v: '2', slug: 'first-call-automation', sub: ['app', 'notebooks', 'slides'], prev: '1',
    dodFiles: 'pyproject.toml,medassist/__init__.py,medassist/config.py,medassist/llm/__init__.py,medassist/llm/client.py,tests/unit/test_llm_client.py',
    dodSymbols: '__version__,get_settings,chat',
  },
  {
    v: '3', slug: 'gradio-chat', sub: ['app', 'notebooks'], prev: '2',
    dodFiles: 'medassist/app.py,tests/unit/test_app.py',
    dodSymbols: 'respond,main,demo',
  },
  {
    v: '4', slug: 'simple-memory', sub: ['app', 'notebooks'], prev: '3',
    dodFiles: 'medassist/memory/__init__.py,medassist/memory/conversation.py,medassist/app.py,tests/unit/test_memory_conversation.py',
    dodSymbols: 'SYSTEM_PROMPT,new_conversation,add_user,add_assistant',
  },
  {
    v: '5', slug: 'web-search-serper', sub: ['app', 'notebooks', 'slides'], prev: '4',
    dodFiles: 'medassist/tools/__init__.py,medassist/tools/web_search.py,medassist/config.py,tests/unit/test_web_search.py',
    dodSymbols: 'web_search',
  },
  {
    v: '6', slug: 'file-search', sub: ['app', 'notebooks', 'slides'], prev: '5',
    dodFiles: 'medassist/tools/file_search.py,tests/unit/test_file_search.py',
    dodSymbols: 'build_index,file_search',
  },
  {
    v: 'epilogue', slug: 'bedrock-same-calls', sub: ['app', 'notebooks', 'slides'], prev: '6',
    dodFiles: 'medassist/llm/bedrock_client.py,medassist/config.py,tests/unit/test_bedrock_client.py',
    dodSymbols: 'chat',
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
prior after/app to carry. Build before/app[2] as the first app, content pinned by the DoD video-2
delta. Slice every app file from the BUILT reference app ${WT}/reference_app/${REFDIR}/ at video 2's
state (do not hand-write app code).`
  } else {
    const pdir = dirName(v.prev)
    carry = `before/app[${v.v}] = after/app of the prior video, carried forward BYTE-FOR-BYTE:
  cp -R ${WT}/module_1/${pdir}/after/app/.  ${WT}/module_1/${dir}/before/app/
(the prior after/app already exists this run; do NOT reconstruct; remove any __pycache__ after.)`
  }

  const appBuild = slidesOnly ? '' : `
APP (slice from the reference app, the source of truth):
- ${carry}
- after/app[${v.v}] = before/app[${v.v}] PLUS exactly this video's DoD delta. Slice the delta files
  verbatim from ${WT}/reference_app/${REFDIR}/medassist/ at this video's state; if a file is the later
  form, slice it back to THIS video's form per the DoD video-${v.v} delta. Apply ONLY that delta:
    cp -R ${WT}/module_1/${dir}/before/app/.  ${WT}/module_1/${dir}/after/app/   then add/modify delta files.
- DoD video-${v.v} declared files: ${v.dodFiles || '(none)'}
- DoD video-${v.v} declared symbols: ${v.dodSymbols || '(none)'}
- after/app imports clean under ${PY}; NO live API calls (OpenAI/serper/boto3 mocked in tests).`

  const nbBuild = v.sub.includes('notebooks') ? `
NOTEBOOKS (from the per-video research plan cell-by-cell, plans/module1/video_${v.v}.md):
- before/notebooks/${v.slug.replace(/-/g, '_')}.ipynb: teaching cells bare # None; setup fully runnable;
  markdown lead-in + HTML on-camera cue per # None; 4-beat arc per concept; diagram placeholder per concept.
- after/notebooks/<same>.ipynb: every # None filled + runnable; cell-for-cell identical to before.` : ''

  const slidesBuild = slidesIn ? `
SLIDES: build module_1/${dir}/before/slides/ by DELEGATING to /build-slides 1 ${v.v} (Dometrain OFFLINE
Reveal deck: vendored reveal + embedded diagram PNGs, NO CDN, NO live mermaid). before/slides only -
there is NEVER an after/slides.` : ''

  return `You are the BUILD step for ONE MedAssist course video in a SEQUENTIAL build that runs in ITS
OWN worktree (module-level parallelism). Module 1, video ${v.v} (slug: ${v.slug}).
WORK ONLY inside ${WT} on branch wf/module_1. Use git -C ${WT} for git. Absolute paths under ${WT}.
SAFETY: create + edit this video's files only; commit; never delete outside module_1/${dir}; no push/merge.

GROUNDING INPUTS (read first, all under ${WT}):
1. CARD:     plans/module1/tasks/video_${v.v}.card.yaml
2. DoD:      reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_${REFDIR}.md (video ${v.v} section + V-rows)
3. RESEARCH: plans/module1/video_${v.v}.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. REFERENCE APP: reference_app/${REFDIR}/ (the BUILT app = app-code source of truth)

RUN /build-video ${v.v} in BLANKET-GO mode (autonomous, no human 5-cell checkpoints; validation +
AI-tells scan still run at every batch boundary). sub_folders: [${v.sub.join(', ')}]. Build ONLY these.
Course dir: module_1/${dir}/
${appBuild}${nbBuild}${slidesBuild}
DIAGRAMS: fill the research plan's <!-- DIAGRAM --> placeholders as .mmd under plans/module1/video_${v.v}/diagrams/.

RULES: plain ASCII, zero AI-tells (no em/en dash, no Unicode multiply, no bare --- in prose). Use ${PY}
for import smoke; NO live API calls. Never commit __pycache__:
  find ${WT}/module_1/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null

COMMIT on wf/module_1 (the durable checkpoint):
  find ${WT}/module_1/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  git -C ${WT} add module_1/${dir} plans/module1/video_${v.v}/diagrams 2>/dev/null
  git -C ${WT} commit -m "build(m1 ${v.v}): ${v.slug}"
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

  return `You are the AUDIT step (audit video AGAINST ITS CARD) for Module 1 video ${v.v} (${v.slug}),
built in ${WT} on branch wf/module_1. Judge the COMMITTED tree, do not fix. Two checks, deterministic first.

DRIFT GATE (deterministic - run slice_gate.py, report exactly what it prints):
  ${PY} ${GATE} ${WT} 1 ${v.v} ${v.prev} --course-dir ${WT} --venv ${PY} ${declared}${lastFlag}
It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
and exits 0 (pass) or 2 (fail). Capture the full JSON.
PASS iff exit 0 AND the printed "problems" array is EMPTY. Soft notes are NOT failures (the slides-only
genesis-continuity note${v.v === '2' ? ' for this genesis video' : ''}, the no-per-video-snapshot
checkpoint note). Set drift_pass accordingly; put the joined problems array in "problems" (or "").

TEACHING-LAYER CHECK (vs the card + DoD V-rows; judge git-tracked files only, ignore __pycache__/
.pytest_cache/.ipynb_checkpoints):
- Only the card's sub_folders were built (${v.sub.join(', ')}); no invented sub-folder; never after/slides.
${slidesOnly
  ? '- This is SLIDES-ONLY: ONLY before/slides exists; no app, no notebooks, no after/ side.'
  : `- after/app = before/app + exactly the DoD video-${v.v} delta; imports clean under ${PY}.
- Continuity: ${v.prev === '0' ? 'genesis (no prior after/app), continuity vacuous.' : `diff -rq --exclude=__pycache__ ${WT}/module_1/${prevDir}/after/app ${WT}/module_1/${dir}/before/app must be empty.`}
${v.sub.includes('notebooks') ? '- before notebook teaching cells are bare # None (committed source == "# None"); after every # None filled + cell-for-cell parity; 4-beat + diagram per concept.' : ''}
${v.sub.includes('slides') ? '- before/slides present, offline Dometrain Reveal deck (vendored reveal, embedded PNGs, no CDN/live-mermaid).' : ''}`}
- AI-tells clean across module_1/${dir} (no em/en dash, no Unicode multiply, no bare --- in prose).
You MAY use codex if available (codex exec --model gpt-5.5 -C ${WT} ...); else do the audit yourself.
Set codex_pass = true iff the teaching-layer check is clean; put real findings in "findings" (or "").

ALWAYS call StructuredOutput at the end: video, drift_pass (bool), codex_pass (bool), problems, findings.`
}

const summary = []
for (const v of VIDEOS) {
  phase('Build')

  // BUILD (commits on wf/module_1). git is the source of truth, not the agent return - so a skipped
  // StructuredOutput must not abort the run: swallow it with .catch(() => null).
  const build = await agent(buildPrompt(v), {
    label: `build:m1-${v.v}`, phase: 'Build', schema: BUILD_SCHEMA,
  }).catch(() => null)

  // AUDIT video K against its card (deterministic drift gate + teaching-layer review).
  const audit = await agent(auditPrompt(v), {
    label: `audit:m1-${v.v}`, phase: 'Build', schema: AUDIT_SCHEMA,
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
  log(`m1 v${v.v} (${v.slug}): built=${built} drift_pass=${driftPass} codex_pass=${codexPass}`)

  // STOP the loop on a real drift or teaching fail. A broken video corrupts every later carry, and
  // the history up to the last good (committed) video stays clean - resume from git, never rebuild.
  if (!ok) {
    log(`STOPPING at v${v.v}: ${audit ? (audit.problems || audit.findings || 'audit failed') : 'no audit result'}.`)
    return { stoppedAt: v.v, summary }
  }
}

return { done: true, total: VIDEOS.length, summary }
