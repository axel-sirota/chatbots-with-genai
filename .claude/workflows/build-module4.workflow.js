export const meta = {
  name: 'build-module4',
  description: 'BUILD Module 4 of the MedAssist course SEQUENTIALLY (video by video, continuity order) inside the git worktree wf/module_4/. PER VIDEO, INLINE: (1) a BUILD agent runs /build-video <K> in blanket-go, slicing before/after STRICTLY from the card diff (app_artifact_in -> app_artifact_out, read from the card on disk) carved from reference_app/module4/, delegating to /build-slides 4 <K> when slides is in sub_folders, then commits build(m4 K): <slug> on wf/module_4; (2) a separate AUDIT agent re-checks THAT video deterministically with slice_gate.py (drift-vs-card, declared-symbols derived from the card diff) AND with a teaching-layer review vs the card + DoD V-rows. Build vK -> audit vK -> build v(K+1) -> audit v(K+1) ... Videos run STRICTLY sequentially (one await at a time) because before/app[K] == after/app[K-1] byte-for-byte. Both agent calls are wrapped in .catch(() => null) so a skipped StructuredOutput cannot abort the run; git (the commit advancing) plus the audit verdict drive continue/stop, not a fragile agent return.',
  phases: [
    { title: 'Build', detail: 'per video K: build vK -> commit -> audit vK (slice_gate + teaching) -> next' },
  ],
}

// Exact paths (per the module-4 build brief plans/module4/TRANSITION.md).
const REPO = '/Users/axelsirota/repos/chatbots-with-genai'
const MODULE = '4'
const REFDIR = 'module4'
const WT = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_4'
const PY = '/Users/axelsirota/.venv/ai-global/bin/python3'
const GATE = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_4/.claude/skills/workflow-execute/scripts/slice_gate.py'
const BRANCH = 'wf/module_4'

// Continuity-chain order (== build order). The EXACT app_artifact_in/out diff lives in each card on
// disk (plans/module4/tasks/video_<K>.card.yaml). The AUDIT agent reads the card and derives the
// slice_gate declared-symbols from (app_artifact_out MINUS app_artifact_in) so the contract is
// single-sourced from the card, never transcribed here. dodFiles/dodSymbols below are SEEDS (from the
// DoD per-video delta) the audit agent uses + reconciles against the card; slug/sub are for labeling.
// v1 is slides-only (prev=0, no before/app). v9 wraps existing symbols (out==in, no new-symbol delta).
const VIDEOS = [
  { v: '1',  slug: 'parts-to-system',             sub: '[slides]',                  prev: '0',
    dodFiles: '', dodSymbols: '' },
  { v: '2',  slug: 'one-project-one-agent',        sub: '[app, notebooks, slides]', prev: '1',
    dodFiles: 'medassist/agent/medassist.py,medassist/app.py',
    dodSymbols: 'build_medassist,run_medassist' },
  { v: '3',  slug: 'register-all-tools',           sub: '[app, notebooks, slides]', prev: '2',
    dodFiles: 'medassist/agent/medassist.py',
    dodSymbols: 'default_tools,build_medassist' },
  { v: '4',  slug: 'tool-selection-descriptions',  sub: '[app, notebooks, slides]', prev: '3',
    dodFiles: 'medassist/tools/agent_tools.py',
    dodSymbols: 'agent_tools,retrieve,retrieve_local,web_search,calculator,now,bmi,default_tools' },
  { v: '5',  slug: 'coherent-system-prompt',       sub: '[app, notebooks, slides]', prev: '4',
    dodFiles: 'medassist/agent/system_prompt.py,medassist/agent/medassist.py',
    dodSymbols: 'PERSONA,SCOPE,TOOL_POLICY,REFUSALS,SYSTEM_PROMPT' },
  { v: '6',  slug: 'grounding-citation-policy',     sub: '[app, notebooks, slides]', prev: '5',
    dodFiles: 'medassist/agent/policy.py',
    dodSymbols: 'grounding_policy,GroundedAnswer,UNGROUNDED_REFUSAL,_format_passages' },
  { v: '7',  slug: 'routing-retrieval',            sub: '[app, notebooks, slides]', prev: '6',
    dodFiles: 'medassist/agent/routing.py',
    dodSymbols: 'route_source,dispatch_retrieval,VALID_SOURCES,_heuristic_route,_LOCAL_CUES,_WEB_CUES' },
  { v: '8',  slug: 'memory-rag-pii',               sub: '[app, notebooks, slides]', prev: '7',
    dodFiles: 'medassist/memory/pii_filter.py',
    dodSymbols: 'safe_to_remember,safe_remember,_SSN,_PHONE,_EMAIL,_DOB,_MRN,_PII_PHRASES' },
  { v: '9',  slug: 'guardrails-whole-flow',         sub: '[app, notebooks, slides]', prev: '8',
    dodFiles: 'medassist/agent/medassist.py',
    dodSymbols: '' },  // out == in: behavioral wrap of build_medassist/run_medassist, no new symbol
  { v: '10', slug: 'end-to-end-trace',             sub: '[app, notebooks, slides]', prev: '9',
    dodFiles: 'medassist/observability/trace.py',
    dodSymbols: 'Span,_ROOTS,_STACK,request_trace,get_trace_tree' },
  { v: '11', slug: 'cost-latency-budget',          sub: '[app, notebooks, slides]', prev: '10',
    dodFiles: 'medassist/agent/budget.py',
    dodSymbols: 'BudgetConfig,BudgetReport,budget_guard,_cost_from_response,_usage_from_response' },
  { v: '12', slug: 'finished-medassist-scored',     sub: '[app, notebooks, slides]', prev: '11',
    dodFiles: 'medassist/eval/probes.py,medassist/app.py',
    dodSymbols: 'PROBES,score_probes,ScoreRow,baseline_answer,run_scorecard' },
  { v: 'epilogue', slug: 'bedrock-whole',          sub: '[app, notebooks, slides]', prev: '12',
    dodFiles: 'medassist/config.py,medassist/rag/bedrock_retrieve.py',
    dodSymbols: 'bedrock_retrieve,DEFAULT_KB_ID' },
]

const BUILD_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['module', 'video', 'built', 'committed', 'commit_sha', 'sub_folders_built', 'summary'],
  properties: {
    module: { type: 'string' }, video: { type: 'string' },
    built: { type: 'boolean' },
    committed: { type: 'boolean' }, commit_sha: { type: 'string' },
    sub_folders_built: { type: 'string' },
    summary: { type: 'string' },
  },
}

const AUDIT_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['module', 'video', 'drift_pass', 'codex_pass', 'problems', 'summary'],
  properties: {
    module: { type: 'string' }, video: { type: 'string' },
    drift_pass: { type: 'boolean' },
    codex_pass: { type: 'boolean' },
    problems: { type: 'string' },
    summary: { type: 'string' },
  },
}

function vdir(v) { return v === 'epilogue' ? 'epilogue' : `video_${v}` }
function planFile(v) { return v === 'epilogue' ? 'video_epilogue.md' : `video_${v}.md` }
function cardFile(v) { return v === 'epilogue' ? 'video_epilogue.card.yaml' : `video_${v}.card.yaml` }
function prevAfterRel(prev) {
  if (prev === '0') return null
  return `module_${MODULE}/${vdir(prev)}/after/app/`
}

function buildPrompt(it) {
  const { v, slug, sub, prev } = it
  const dir = vdir(v)
  const card = `plans/module${MODULE}/tasks/${cardFile(v)}`
  const plan = `plans/module${MODULE}/${planFile(v)}`
  const prevRel = prevAfterRel(prev)
  const continuity = prevRel
    ? `before/app == the prior video's after/app BYTE-FOR-BYTE. Copy it first: cp -R ${WT}/${prevRel} ${WT}/module_${MODULE}/${dir}/before/app  (then carve THIS video's delta into after/app from the reference app).`
    : `this is the FIRST video of the module (slides-only "From Parts to a System"). Per its card sub_folders=[slides] with app_artifact_in == app_artifact_out (the inherited finished Module 3 app): NO APP DELTA. Build ONLY before/slides; do NOT create before/app or after/app for this video.`

  return `You are the BUILD agent for ONE MedAssist course video: MODULE ${MODULE}, video "${v}" (slug: ${slug}).
You work INSIDE the pre-created git worktree ${WT} (branch ${BRANCH}). Operate ONLY with absolute paths
under ${WT} and \`git -C ${WT}\`. Do NOT touch ${REPO} directly. Do NOT push. Do NOT merge. Do NOT create
worktrees (the worktree already exists). NEVER delete anything outside this video's own folders.

STRICT-CARDS CONTRACT (the whole point): build EXACTLY this video's diff, nothing more, nothing less.
READ THE CARD ON DISK - it is the authoritative contract:
  card:          ${WT}/${card}      <- read app_artifact_in, app_artifact_out, sub_folders FROM HERE
  research plan: ${WT}/${plan}
  sub_folders (label): ${sub}
The DIFF between the card's app_artifact_in and app_artifact_out IS the contract. The reference app
${WT}/reference_app/${REFDIR}/medassist/ is the SOURCE OF TRUTH for the code - you SLICE from it, never
re-invent. after/app of this video == the reference app at the checkpoint AFTER videos 1..${v} (exactly
the symbols in the card's app_artifact_out, NO symbol introduced by a LATER video). before/app == the
reference app after the previous video == the card's app_artifact_in.

CONTINUITY: ${continuity}

STEPS:
1. Read the card (for the exact in/out diff + sub_folders) + the research plan +
   reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_${REFDIR}.md (this video's V-rows). Confirm exactly
   which of {app, notebooks, slides} this video builds from the CARD's sub_folders.
2. Build ONLY those sub_folders by running /build-video ${v} in BLANKET-GO mode from inside ${WT}
   (autonomous: straight through, no human checkpoints), running the AI-tells scan. /build-video slices
   before/after app from the reference app and builds the concept notebook (before = bare # None teaching
   cells with runnable setup; after = every # None filled + runnable, cell-for-cell parity). SLIDES ARE
   MANDATORY-DELEGATED: if slides is in sub_folders you MUST build before/slides by invoking the
   /build-slides ${MODULE} ${v} skill from inside /build-video - NEVER hand-author deck HTML. before/slides
   only - there is never an after/slides.
   Build into ${WT}/module_${MODULE}/${dir}/ and ${WT}/plans/module${MODULE}/${dir}/diagrams/ ONLY.
3. Clean runtime junk before committing: remove any __pycache__, .pytest_cache, .deepeval,
   .ipynb_checkpoints, .DS_Store under module_${MODULE}/${dir}/ (find ... -prune). Do NOT commit those.
4. COMMIT on the ${BRANCH} branch ONLY (commit-per-video, the durable checkpoint):
     git -C ${WT} add -A module_${MODULE}/${dir}/ plans/module${MODULE}/${dir}/
     git -C ${WT} commit -m "build(m${MODULE} ${v}): ${slug}"
   Then capture the sha: git -C ${WT} rev-parse HEAD

You are NOT the auditor - a separate audit agent drift-gates + teaching-reviews this video next. Just
build EXACTLY the card's delta from the reference app and commit it.

ALWAYS end by calling the StructuredOutput tool: module="${MODULE}", video="${v}", built (bool),
committed (bool), commit_sha (the sha you captured, or "" if you could not commit), sub_folders_built
(e.g. "app, notebooks, slides"), one-line summary (note any card-vs-reference discrepancy you repaired).`
}

function auditPrompt(it) {
  const { v, slug, sub, prev, dodFiles, dodSymbols } = it
  const dir = vdir(v)
  const card = `plans/module${MODULE}/tasks/${cardFile(v)}`
  const isLast = v === 'epilogue'
  const lastFlag = isLast ? ' --last' : ''
  const filesArg = dodFiles ? ` --declared-files ${dodFiles}` : ''
  // The audit agent re-derives declared-symbols from the card diff (out - in). dodSymbols below is the
  // DoD seed it reconciles against; if empty (v1 slides-only, v9 behavioral wrap), omit the flag.
  const seedSymbols = dodSymbols ? dodSymbols : '(none - out == in for this video)'

  return `You are the AUDIT agent for ONE MedAssist course video that was JUST built + committed:
MODULE ${MODULE}, video "${v}" (slug: ${slug}). Work READ-MOSTLY inside the worktree ${WT}
(branch ${BRANCH}). Do NOT rebuild. Do NOT push or merge. You run TWO gates on THIS video, in order.

DERIVE THE DECLARED SET FROM THE CARD (single source of truth):
  card: ${WT}/${card}
Read app_artifact_in and app_artifact_out. The DECLARED NEW SYMBOLS for this video are
(app_artifact_out MINUS app_artifact_in) - the bare symbol names this video adds. The DoD seed for this
video is: files=[${dodFiles || '(none)'}], symbols=[${seedSymbols}]. Reconcile the card diff with the DoD
seed; if they disagree, trust the card diff and note it. If out == in (slides-only v1, or the v9
behavioral guardrails-wrap), there are NO declared symbols and NO new-symbol delta to score.

GATE 1 - DETERMINISTIC drift-vs-card (run FIRST; equality/scope are NEVER judged by an LLM, only here).
Build the declared-symbols list from the card diff above (comma-separated, bare names), then run the
slice gate exactly (omit --declared-symbols entirely if the diff is empty):
  ${PY} ${GATE} ${WT} ${MODULE} ${v} ${prev}${filesArg} --declared-symbols <OUT_MINUS_IN> --venv ${PY}${lastFlag} 2>&1 | cat ; echo "GATE_EXIT=\${PIPESTATUS[0]}"
It emits JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems, soft_notes} and
GATE_EXIT. GATE_EXIT 0 AND problems == [] == PASS. (soft_notes are NOT failures - e.g. a slides-only
predecessor genesis-continuity note for v2, or "no per-video ref snapshot".) The gate checks: after/app
delta == the card-declared symbols with NO leakage and NO omission; before/app[K] == after/app[K-1]
byte-for-byte (or genesis if the prior video is slides-only); tests green under the venv.
If GATE 1 FAILS: report it precisely in problems and set drift_pass=false. Do NOT fix it yourself and do
NOT run Gate 2 - the main loop decides whether to re-run /build-video ${v}.
${v === '1' ? 'NOTE: video 1 is slides-only (no app, out==in, prev=0). The gate has no app delta to score; treat checkpoint/continuity as vacuous and focus Gate 2 on the slides deck.' : ''}${v === '9' ? 'NOTE: video 9 wraps existing symbols (out==in: guardrails applied inside build_medassist/run_medassist). Run the gate with NO --declared-symbols; it scores file-change + continuity + tests only, and Gate 2 carries the teaching weight.' : ''}

GATE 2 - TEACHING-LAYER review (ONLY if Gate 1 passed). Adversarially review THIS video vs its card +
the DoD V-rows (use /codex-consult or /codex-adversarial if available; else read carefully):
  card: ${WT}/${card}
  built: ${WT}/module_${MODULE}/${dir}/{before,after}/
- ${sub.includes('notebooks') ? 'before notebook: bare # None teaching cells + runnable setup cells + 4-beat arc + a diagram placeholder + markdown lead-in + on-camera cue + Beat-4 references app_artifact_in by EXACT name; after notebook: every # None filled + runnable, cell-for-cell parity with before.' : 'no notebooks this video (not in sub_folders) - skip the notebook checks.'}
- ${sub.includes('slides') ? 'before/slides is the offline Dometrain Reveal deck built by /build-slides (vendored Reveal, embedded diagram PNGs, no CDN); diagram-first; AI-tells clean.' : 'no slides this video.'}
- ${sub.includes('app') ? 'after/app runs / imports cleanly; the delta matches the DoD V-rows for this video; shared corpus referenced from assets/, never copied into after/app.' : 'no app delta this video (slides-only).'}
- AI-tells clean across everything this video authored: plain ASCII, no em/en dash, no Unicode multiply, no bare --- separators.
Set codex_pass=false and list specifics in problems if anything fails; else codex_pass=true.

ALWAYS end by calling the StructuredOutput tool: module="${MODULE}", video="${v}", drift_pass (bool),
codex_pass (bool), problems (precise list or "none"), one-line summary.`
}

phase('Build')
log(`module ${MODULE}: build->audit per video, inline, in worktree ${WT} (branch ${BRANCH})`)

const results = []
let prevTip = null  // sha of the previous committed video, to detect a NEW commit landed

for (let i = 0; i < VIDEOS.length; i++) {
  const it = VIDEOS[i]

  // --- BUILD vK (sequential: one await at a time; never parallel within a module) ---
  log(`m${MODULE} BUILD video ${it.v} (${it.slug})`)
  const b = await agent(buildPrompt(it), {
    label: `build:m${MODULE}-${it.v}`,
    phase: 'Build',
    schema: BUILD_SCHEMA,
  }).catch(() => null)  // a skipped StructuredOutput must not abort the run; git is the source of truth

  const reportedSha = b && b.commit_sha ? b.commit_sha : null
  const committed = !!(b && b.committed && reportedSha && reportedSha !== prevTip)
  if (!b) {
    log(`m${MODULE} v${it.v}: BUILD agent returned null (likely skipped StructuredOutput) - auditing on-disk state anyway`)
  } else if (!committed) {
    log(`m${MODULE} v${it.v}: build reported committed=${b.committed} sha=${reportedSha} (prev=${prevTip}) - audit will verify on disk`)
  } else {
    log(`m${MODULE} v${it.v}: built + committed ${reportedSha}`)
  }

  // --- AUDIT vK (slice_gate drift-vs-card  +  teaching-layer review) ---
  log(`m${MODULE} AUDIT video ${it.v}: slice_gate drift-vs-card + teaching review`)
  const a = await agent(auditPrompt(it), {
    label: `audit:m${MODULE}-${it.v}`,
    phase: 'Build',
    schema: AUDIT_SCHEMA,
  }).catch(() => null)  // audit return is advisory; a null does not abort - but we cannot confirm pass

  const driftPass = !!(a && a.drift_pass)
  const codexPass = !!(a && a.codex_pass)
  results.push({
    video: it.v, slug: it.slug,
    committed, reportedSha,
    drift_pass: driftPass, codex_pass: codexPass,
    problems: a ? a.problems : 'audit agent returned null',
  })

  if (!driftPass) {
    log(`m${MODULE} v${it.v}: DRIFT GATE FAILED (or audit null) - ${a ? a.problems : 'no audit result'}. STOPPING the chain (continuity would propagate the drift). Fix /build-video ${it.v} and resume from git.`)
    break
  }
  if (!codexPass) {
    log(`m${MODULE} v${it.v}: drift gate PASSED but teaching review flagged issues: ${a.problems}. STOPPING for review (teaching layer not clean). Fix and resume.`)
    break
  }
  log(`m${MODULE} v${it.v}: AUDIT PASS (drift-gate + teaching). advancing.`)
  if (reportedSha) prevTip = reportedSha
}

const passed = results.filter((r) => r.drift_pass && r.codex_pass)
log(`m${MODULE} done: ${passed.length}/${VIDEOS.length} videos built + audited clean on ${BRANCH}`)

return {
  module: MODULE,
  worktree: WT,
  branch: BRANCH,
  total: VIDEOS.length,
  passed: passed.length,
  all_clean: passed.length === VIDEOS.length,
  videos: results,
}
