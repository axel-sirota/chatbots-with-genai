export const meta = {
  name: 'build-module3',
  description: 'Build all Module 3 MedAssist course videos SEQUENTIALLY in the wf/module_3 worktree on branch module_3: per video BUILD (/build-video in blanket-go, delegating to /build-slides for slides) -> COMMIT -> AUDIT-vs-card (deterministic slice_gate.py then teaching-layer review) -> next. before/app[K] carried from after/app[K-1] byte-for-byte. Stops at the first video that drifts from its card. git is the source of truth.',
  phases: [{ title: 'Build' }],
}

// ---------------------------------------------------------------------------
// Exact paths (the worktree owns everything; never touch the main checkout).
// ---------------------------------------------------------------------------
const WT = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_3'
const PY = '/Users/axelsirota/.venv/ai-global/bin/python3'
const GATE = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_3/.claude/skills/workflow-execute/scripts/slice_gate.py'
const REFDIR = 'module3' // reference_app/module3 is the app-code source of truth

// ---------------------------------------------------------------------------
// The ordered video list (from the DoD summary table + the per-video cards).
// Module 3 = 10 videos: v1 (slides-only genesis) .. v9, then the epilogue.
//   v        - video id used by /build-video and slice_gate.py ('1'..'9','epilogue')
//   slug     - the video slug (commit message + folder naming)
//   sub      - the card's sub_folders (build ONLY these)
//   prev     - the prior video id for continuity (before/app[K] == after/app[prev]); '0' = genesis
//   appDelta - false only for the slides-only v1 (no app folders)
//   last     - true only for the final video (epilogue) -> slice_gate.py gets --last
//   dodFiles   - the DoD video-K declared files (relative to after/app) - seed for the scope check
//   dodSymbols - the DoD video-K declared symbols (app_artifact_out + V-row symbols) - seed
// Each agent RE-EXTRACTS the authoritative declared set from the DoD section at run time; these
// seeds are a starting point, not a substitute for reading the DoD.
// ---------------------------------------------------------------------------
const VIDEOS = [
  {
    v: '1', slug: 'text-as-vectors', sub: ['slides'], prev: '0', appDelta: false, last: false,
    dodFiles: '', dodSymbols: '',
  },
  {
    v: '2', slug: 'embeddings-similarity', sub: ['app', 'notebooks', 'slides'], prev: '1', appDelta: true, last: false,
    dodFiles: 'medassist/rag/__init__.py,medassist/rag/embeddings.py,tests/unit/test_rag_embeddings.py',
    dodSymbols: 'embed,cosine_sim,EMBED_MODEL_ID',
  },
  {
    v: '3', slug: 'faiss-index', sub: ['app', 'notebooks', 'slides'], prev: '2', appDelta: true, last: false,
    dodFiles: 'medassist/rag/faiss_store.py,tests/unit/test_rag_faiss_store.py',
    dodSymbols: 'build_index,search,Index,CHUNK_CHARS,DEFAULT_CORPUS_DIR',
  },
  {
    v: '4', slug: 'retrieve-tool', sub: ['app', 'notebooks', 'slides'], prev: '3', appDelta: true, last: false,
    dodFiles: 'medassist/rag/retrieve.py,medassist/agent/graph.py,tests/unit/test_rag_retrieve.py',
    dodSymbols: 'retrieve,get_index,set_index,DEFAULT_TOOLS',
  },
  {
    v: '5', slug: 'remote-pinecone-haystack', sub: ['app', 'notebooks', 'slides'], prev: '4', appDelta: true, last: false,
    dodFiles: 'medassist/rag/remote.py,medassist/config.py,medassist/rag/retrieve.py,tests/unit/test_rag_remote.py',
    dodSymbols: 'build_document_store,build_indexing_pipeline,build_query_pipeline,build_remote_index,remote_retrieve,public_retrieve,retrieval_source',
  },
  {
    v: '6', slug: 'local-file-upload', sub: ['app', 'notebooks', 'slides'], prev: '5', appDelta: true, last: false,
    dodFiles: 'medassist/rag/local_upload.py,medassist/agent/graph.py,medassist/app.py,tests/unit/test_rag_local_upload.py',
    dodSymbols: 'index_upload,retrieve_local,has_uploads,reset_uploads,handle_upload',
  },
  {
    v: '7', slug: 'local-vs-remote', sub: ['app', 'notebooks', 'slides'], prev: '6', appDelta: true, last: false,
    dodFiles: 'medassist/rag/compare.py,tests/unit/test_rag_compare.py',
    dodSymbols: 'compare_sources,_timed,COMPARISON_AXES,RULE_OF_THUMB',
  },
  {
    v: '8', slug: 'deepeval-eval', sub: ['app', 'notebooks', 'slides'], prev: '7', appDelta: true, last: false,
    dodFiles: 'medassist/rag/eval.py,tests/eval/cases.py,tests/eval/test_rag_deepeval.py',
    dodSymbols: 'EvalCase,EvalReport,build_metrics,run_eval,EVAL_CASES',
  },
  {
    v: '9', slug: 'deepeval-tune', sub: ['app', 'notebooks', 'slides'], prev: '8', appDelta: true, last: false,
    dodFiles: 'medassist/rag/tune.py,tests/unit/test_rag_tune.py',
    dodSymbols: 'DEFAULT_GRID,DEFAULT_OBJECTIVE,CHOSEN_CONFIG,SweepResult,_grid_settings,sweep,set_chosen_config,get_chosen_config',
  },
  {
    v: 'epilogue', slug: 'bedrock-kb', sub: ['app', 'notebooks', 'slides'], prev: '9', appDelta: true, last: true,
    dodFiles: 'medassist/rag/bedrock_kb.py,tests/unit/test_rag_bedrock_kb.py',
    dodSymbols: 'bedrock_retrieve,DEFAULT_KB_ID,MEDASSIST_BEDROCK_KB_ID',
  },
]

function dirName(k) { return k === 'epilogue' ? 'epilogue' : `video_${k}` }

// ---------------------------------------------------------------------------
// Schemas. Each agent MUST call StructuredOutput at the end with these fields.
// ---------------------------------------------------------------------------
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
    drift_pass: { type: 'boolean' },   // slice_gate.py exit 0 AND problems == []
    codex_pass: { type: 'boolean' },   // teaching-layer review vs the card
    problems: { type: 'string' },      // slice_gate.py problems joined by " | ", or ""
    findings: { type: 'string' },      // teaching-layer findings, or ""
  },
}

// ---------------------------------------------------------------------------
// BUILD prompt: run /build-video in blanket-go, slice the app, build slides
// (delegated), commit. Slides-only / genesis handled.
// ---------------------------------------------------------------------------
function buildPrompt(v, repair) {
  const dir = dirName(v.v)
  const slidesOnly = !v.appDelta
  const subList = v.sub.join(', ')

  let carry
  if (v.v === '1') {
    carry = `This video is SLIDES-ONLY (NO APP DELTA, prev=0). Build ONLY before/slides; create NO app
folders, no notebooks. before/app == after/app == the finished Module 2 app, conceptually (nothing to
slice for this video).`
  } else if (v.v === '2') {
    carry = `GENESIS app video. before/app[v2] = the finished Module 2 app, carried forward byte-for-byte:
  cp -R ${WT}/reference_app/module2/medassist  ${WT}/module_3/video_2/before/app/medassist
  cp ${WT}/reference_app/module2/{pyproject.toml,requirements.txt,.env.example,README.md} ${WT}/module_3/video_2/before/app/ 2>/dev/null
  cp -R ${WT}/reference_app/module2/tests ${WT}/module_3/video_2/before/app/tests
(v1 is slides-only and has no after/app, so continuity for v2 holds vacuously - the genesis note.)`
  } else {
    const pdir = dirName(v.prev)
    carry = `before/app[${v.v}] = after/app of the prior video (${pdir}), carried forward BYTE-FOR-BYTE:
  cp -R ${WT}/module_3/${pdir}/after/app/.  ${WT}/module_3/${dir}/before/app/
(the prior after/app already exists this run from its committed build; do NOT reconstruct it.)`
  }

  const appBuild = slidesOnly ? '' : `
APP (CARVE from the reference app at ${WT}/reference_app/${REFDIR} - the app-code source of truth):
- ${carry}
- after/app[${v.v}] = before/app[${v.v}] PLUS exactly this video's DoD delta. Copy before/app to
  after/app, then add/modify ONLY the files this video's DoD section + card declare:
    cp -R ${WT}/module_3/${dir}/before/app/.  ${WT}/module_3/${dir}/after/app/
  Take delta CONTENT verbatim from ${WT}/reference_app/${REFDIR}/medassist (do not hand-write app
  code); if a reference file is the later, fuller form, slice it back to THIS video's form per the
  card App Delta. after/app imports clean under ${PY}; NO live API calls.`

  const nbBuild = slidesOnly ? '' : `
NOTEBOOKS (from the research plan, cell by cell):
- before/notebooks/${v.slug.replace(/-/g, '_')}.ipynb: every teaching cell a bare # None; setup cells
  fully runnable; a markdown lead-in + HTML on-camera cue before each # None; 4-beat arc per concept;
  a <!-- DIAGRAM --> placeholder per concept.
- after/notebooks/<same>.ipynb: every # None filled and runnable; cell-for-cell identical to before.`

  const slidesBuild = v.sub.includes('slides') ? `
SLIDES: /build-video MUST delegate to /build-slides 3 ${v.v} (the offline Dometrain Reveal deck:
vendored reveal + embedded diagram PNGs, NO CDN, NO live mermaid). Build module_3/${dir}/before/slides
ONLY - slides are before-only; there is never an after/slides.` : ''

  return `You are the BUILD step for ONE MedAssist course video, Module 3 video ${v.v} (slug: ${v.slug}).
WORK ONLY inside ${WT} (branch module_3). Use git -C ${WT} for all git. Absolute paths under ${WT} only.
Do NOT touch /Users/axelsirota/repos/chatbots-with-genai directly; no push, no merge, no new worktrees.
${repair ? `\nREPAIR pass - the audit FAILED with:\n${repair}\nFix EXACTLY these, then re-commit.\n` : ''}
GROUNDING INPUTS (read first, all under ${WT}):
1. CARD: plans/module3/tasks/video_${v.v}.card.yaml (the per-video contract: slug, sub_folders, app_artifact_in/out)
2. DoD (THE SPINE): reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_${REFDIR}.md (this video's section + V-rows)
3. RESEARCH: plans/module3/video_${v.v}.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. REFERENCE APP: reference_app/${REFDIR}/ (built app = app-code source of truth) + reference_app/module2/ (the v2 genesis base)

BUILD video ${v.v} by running /build-video ${v.v} in BLANKET-GO (no human approval pauses; the
cell-by-cell notebook discipline still holds). sub_folders for this video: [${subList}]. Build ONLY
these - never invent a sub-folder this card does not declare. Course dir: module_3/${dir}/
${appBuild}${nbBuild}${slidesBuild}
DIAGRAMS: fill the research plan's <!-- DIAGRAM --> placeholders as .mmd under plans/module3/video_${v.v}/diagrams/.

RULES: plain ASCII, zero AI-tells (no em/en dash, no Unicode multiply, no bare --- separators in prose).
Use ${PY} for import smoke + pytest; NO live API calls. Never commit runtime junk:
  find ${WT}/module_3/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  find ${WT}/module_3/${dir} -name '*.pyc' -delete 2>/dev/null

COMMIT video ${v.v} on branch module_3 (the durable checkpoint):
  find ${WT}/module_3/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  git -C ${WT} add module_3/${dir} plans/module3/video_${v.v}/diagrams 2>/dev/null
  git -C ${WT} commit -m "build(m3 ${v.v}): ${v.slug}"
  git -C ${WT} rev-parse HEAD   # capture this as commit_sha

ALWAYS finish by calling StructuredOutput with: video="${v.v}", built_subfolders (the sub-folders you
built, comma-joined), committed (bool), commit_sha (HEAD after your commit, or ""), one-line summary.`
}

// ---------------------------------------------------------------------------
// AUDIT prompt: deterministic slice_gate.py FIRST (drift-vs-card), then a
// teaching-layer review vs the card. PASS = both pass.
// ---------------------------------------------------------------------------
function auditPrompt(v) {
  const dir = dirName(v.v)
  const slidesOnly = !v.appDelta
  const lastFlag = v.last ? ' --last' : ''
  const seedFiles = v.dodFiles || '(none - extract from the DoD)'
  const seedSymbols = v.dodSymbols || '(none - extract from the DoD)'

  return `You are the AUDIT step for Module 3 video ${v.v} (${v.slug}), built and COMMITTED in ${WT} on
branch module_3. You JUDGE the committed tree against THIS video's card; you do NOT fix. git is the
source of truth - judge the LATEST commit, only git-tracked files (git -C ${WT} ls-files module_3/${dir}).
Runtime junk is never a defect: __pycache__/, *.pyc, .deepeval/, .pytest_cache/, .ipynb_checkpoints/.

STEP A - extract the authoritative declared delta from the DoD (the scope source of truth). Read
  ${WT}/reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_${REFDIR}.md, find the video-${v.v} section, and collect:
  - DECLARED FILES: every medassist/... or tests/... file the section says this video ADDS or CHANGES,
    relative to after/app. Seed (reconcile against the DoD): ${seedFiles}
  - DECLARED SYMBOLS: every function/class/constant the section names as added (app_artifact_out + any
    V-row symbol). Seed (reconcile against the DoD): ${seedSymbols}
  Comma-join each list, no spaces inside (e.g. "a.py,b.py").

STEP B - GATE 1, the DETERMINISTIC drift-vs-card gate. Run slice_gate.py (absolute paths, module venv):
  ${PY} ${GATE} ${WT} 3 ${v.v} ${v.prev} --course-dir ${WT} --venv ${PY} \\
    --declared-files "<files>" --declared-symbols "<symbols>"${lastFlag}
It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
and exits 0 (pass) or 2 (fail). drift_pass = true IFF the printed "problems" array is EMPTY (exit 0).
Soft notes (a missing per-video ref snapshot, the slides-only GENESIS continuity note) are NOT failures.
${slidesOnly ? 'This is a SLIDES-ONLY video: there is no after/app; the gate checks scope/continuity vacuously (genesis-style soft notes only).' : ''}
If drift_pass is false, STOP here: report drift_pass=false with problems; do NOT run the teaching layer.

STEP C - GATE 2, the teaching-layer check (ONLY if Gate 1 passed). Review module_3/${dir} (committed
tree) against the card + the DoD V-rows: ${slidesOnly ? 'before/slides present (offline Dometrain deck, no CDN); no app/notebooks; AI-tells clean.' : `after/app = before/app PLUS exactly this video's DoD delta and imports clean under ${PY}; before notebook teaching cells are EXACTLY "# None" (stripped) with the 4-beat arc + a diagram per concept; after notebook fills every # None with parity; before/slides present; AI-tells clean (no em/en dash, no bare --- separators).`}
  Prefer: cd ${WT} && codex exec --model gpt-5.5 -C ${WT} "Adversarially review module_3/${dir} for the
  MedAssist video '${v.slug}' vs its card: app slice correct, notebook 4-beat + bare # None before /
  filled after / parity, slides present, AI-tells. Judge only git-tracked files; ignore __pycache__/
  .deepeval/.pytest_cache. List real problems; else SHIP." 2>&1 | tail -40
  (If codex is missing or errors, do the teaching-layer audit yourself.) codex may re-flag something a
  repair already fixed - VERIFY each finding against the committed tree; if it is no longer present, it
  is RESOLVED. codex_pass = true iff the committed tree audits clean (codex SHIP or all findings
  already-resolved/cosmetic). Equality and scope are NEVER judged here - Gate 1 owns them.

ALWAYS finish by calling StructuredOutput with: video="${v.v}", drift_pass (bool), codex_pass (bool),
problems (slice_gate.py problems joined by " | ", or ""), findings (teaching-layer findings, or "").`
}

// ---------------------------------------------------------------------------
// THE BUILD LOOP. Strictly sequential: one await at a time, no parallel().
// Both agent() calls are wrapped in .catch(() => null) so a skipped
// StructuredOutput cannot abort the run - git is the source of truth, not the
// agent return. STOP (break) when the audit reports a real drift or teaching
// fail; otherwise advance to the next video.
// ---------------------------------------------------------------------------
const summary = []
let stoppedAt = null

for (const v of VIDEOS) {
  phase('Build')

  // 1) BUILD + COMMIT video v (blanket-go /build-video, delegating to /build-slides for slides).
  const build = await agent(buildPrompt(v), {
    label: `build:m3-${v.v}`, phase: 'Build', schema: BUILD_SCHEMA,
  }).catch(() => null)

  // 2) AUDIT video v against its card (deterministic slice_gate.py, then teaching layer).
  let audit = await agent(auditPrompt(v), {
    label: `audit:m3-${v.v}`, phase: 'Build', schema: AUDIT_SCHEMA,
  }).catch(() => null)

  const driftPass = !!(audit && audit.drift_pass)
  const codexPass = !!(audit && audit.codex_pass)

  // 3) On a real drift OR teaching fail: repair once, then re-audit.
  if (audit && (!driftPass || !codexPass)) {
    const why = !driftPass
      ? `GATE 1 deterministic drift-vs-card problems: ${audit.problems}`
      : `GATE 2 teaching-layer findings: ${audit.findings}`
    log(`v${v.v} AUDIT FAIL (${!driftPass ? 'drift' : 'teaching'}) -- repairing once: ${why}`)
    await agent(buildPrompt(v, why), {
      label: `repair:m3-${v.v}`, phase: 'Build', schema: BUILD_SCHEMA,
    }).catch(() => null)
    audit = await agent(auditPrompt(v), {
      label: `re-audit:m3-${v.v}`, phase: 'Build', schema: AUDIT_SCHEMA,
    }).catch(() => null)
  }

  const okDrift = !!(audit && audit.drift_pass)
  const okCodex = !!(audit && audit.codex_pass)
  const ok = okDrift && okCodex

  summary.push({
    video: v.v,
    built: !!(build && build.committed),
    commit_sha: build ? (build.commit_sha || '') : '',
    drift_pass: okDrift,
    codex_pass: okCodex,
    verdict: ok ? 'PASS' : 'FAIL',
  })
  log(`v${v.v}: built=${!!(build && build.committed)} drift=${okDrift} codex=${okCodex} -> ${ok ? 'PASS' : 'FAIL'}`)

  // 4) MATCH -> continue; otherwise STOP (a broken video corrupts every later carry). The history up
  //    to the last good committed video is clean; fix + resume from git.
  if (!ok) {
    stoppedAt = v.v
    log(`STOPPING at v${v.v} (audit failed after one repair). Resume from the last good build(m3) commit.`)
    break
  }
}

// 5) After the LAST video passes: the module is done (one module-level audit + DoD-increment reconcile
//    happen as the FINISH step, outside this loop). git holds every committed checkpoint.
if (stoppedAt) return { stoppedAt, total: VIDEOS.length, summary }
return { done: true, total: VIDEOS.length, summary }
