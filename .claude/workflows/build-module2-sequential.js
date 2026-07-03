export const meta = {
  name: 'build-module2-sequential',
  description: 'BUILD Module 2 of the MedAssist course SEQUENTIALLY (video by video, continuity order) inside ONE git worktree wf/module_2/. PER VIDEO, INLINE: (1) a BUILD agent runs /build-video <K> in blanket-go, slicing before/after STRICTLY from the card diff (app_artifact_in -> app_artifact_out, read from the card on disk) carved from reference_app/module2/, then commits on wf/module_2; (2) a separate AUDIT agent re-checks THAT video deterministically with slice_gate.py (drift-vs-card, declared-symbols derived from the card diff) AND with a codex review of that video teaching layer. Build vK -> audit vK -> build v(K+1) -> audit v(K+1) ... Videos run STRICTLY sequentially (one await at a time) because before/app[K] == after/app[K-1] byte-for-byte. The workflow JS derives continue/stop from the commit advancing + the audit verdict (not a fragile StructuredOutput). The module owns its own worktree (wf/module_2) so it runs concurrently with the module-1 build workflow (the module-level-parallelism test).',
  phases: [
    { title: 'Build', detail: 'per video K: build vK -> commit -> audit vK (slice_gate + codex) -> next' },
  ],
}

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'
const MODULE = '2'
const REFDIR = 'module2'
const WT = `${REPO}/wf/module_${MODULE}`
const PY = `${WT}/.venv/bin/python3`
const GATE = `${WT}/.claude/skills/workflow-execute/scripts/slice_gate.py`

// Continuity-chain order (== merge_order from load_wave). The EXACT app_artifact_in/out diff lives in
// each card on disk (plans/module2/tasks/video_<K>.card.yaml). The AUDIT agent reads the card and
// derives the slice_gate declared-symbols from (app_artifact_out - app_artifact_in) so the contract is
// single-sourced from the card, never transcribed here. slug + sub are for labeling only.
const VIDEOS = [
  { v: '1', slug: 'what-makes-an-agent', sub: '[slides]' },
  { v: '2', slug: 'pure-python-loop', sub: '[app, notebooks, slides]' },
  { v: '3', slug: 'web-search-tool', sub: '[app, notebooks, slides]' },
  { v: '4', slug: 'multi-tool-routing', sub: '[app, notebooks, slides]' },
  { v: '5', slug: 'langgraph-react-agent', sub: '[app, notebooks, slides]' },
  { v: '6', slug: 'litellm-provider-swap', sub: '[app, notebooks, slides]' },
  { v: '7', slug: 'mem0-memory', sub: '[app, notebooks, slides]' },
  { v: '8', slug: 'small-tools', sub: '[app, notebooks, slides]' },
  { v: '9', slug: 'guardrails', sub: '[app, notebooks, slides]' },
  { v: '10', slug: 'error-handling', sub: '[app, notebooks, slides]' },
  { v: '11', slug: 'observability', sub: '[app, notebooks, slides]' },
  { v: '12', slug: 'gradio-scorecard', sub: '[app, notebooks, slides]' },
  { v: 'epilogue', slug: 'bedrock-agent', sub: '[app, notebooks, slides]' },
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
  required: ['module', 'video', 'drift_gate_pass', 'codex_pass', 'problems', 'summary'],
  properties: {
    module: { type: 'string' }, video: { type: 'string' },
    drift_gate_pass: { type: 'boolean' },
    codex_pass: { type: 'boolean' },
    problems: { type: 'string' },
    summary: { type: 'string' },
  },
}

function vdir(v) { return v === 'epilogue' ? 'epilogue' : `video_${v}` }
function planFile(v) { return v === 'epilogue' ? 'video_epilogue.md' : `video_${v}.md` }
function cardFile(v) { return v === 'epilogue' ? 'video_epilogue.card.yaml' : `video_${v}.card.yaml` }
function prevK(idx) { return idx === 0 ? null : VIDEOS[idx - 1].v }
function prevAfterRel(idx) {
  if (idx === 0) return null
  return `module_${MODULE}/${vdir(VIDEOS[idx - 1].v)}/after/app/`
}

function buildPrompt(it, idx) {
  const { v, slug, sub } = it
  const dir = vdir(v)
  const card = `plans/module${MODULE}/tasks/${cardFile(v)}`
  const plan = `plans/module${MODULE}/${planFile(v)}`
  const prev = prevAfterRel(idx)
  const continuity = prev
    ? `before/app == the prior video's after/app BYTE-FOR-BYTE. Copy it first: cp -R ${WT}/${prev} ${WT}/module_${MODULE}/${dir}/before/app  (then build THIS video's delta into after/app).`
    : `this is the FIRST video of the module (slides-only "what makes an agent"). Per its card sub_folders=[slides] with app_artifact_in == app_artifact_out (the inherited finished Module 1 app): NO APP DELTA. Build ONLY before/slides; do NOT create before/app or after/app for this video.`

  return `You are the BUILD agent for ONE MedAssist course video: MODULE ${MODULE}, video "${v}" (slug: ${slug}).
You work INSIDE the pre-created git worktree ${WT} (branch wf/module_${MODULE}). Operate ONLY with absolute
paths under ${WT} and \`git -C ${WT}\`. Do NOT touch ${REPO} directly. Do NOT push. Do NOT merge. Do NOT
run any worktree.sh (the worktree already exists). NEVER delete anything outside this video's own folders.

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
   .ipynb_checkpoints under module_${MODULE}/${dir}/ (find ... -prune). Do NOT commit those.
4. COMMIT on the wf/module_${MODULE} branch ONLY (commit-per-video):
     git -C ${WT} add -A module_${MODULE}/${dir}/ plans/module${MODULE}/${dir}/
     git -C ${WT} commit -m "build(m${MODULE} ${v}): ${slug} - slice before/after from reference app (cards-strict)"
   Then capture the sha: git -C ${WT} rev-parse HEAD

You are NOT the auditor - a separate audit agent drift-gates + codex-reviews this video next. Just build
EXACTLY the card's delta from the reference app and commit it.

End by calling StructuredOutput: module="${MODULE}", video="${v}", built (bool), committed (bool),
commit_sha (the sha you captured, or "" if you could not commit), sub_folders_built (e.g.
"app, notebooks, slides"), one-line summary (note any card-vs-reference discrepancy you repaired).`
}

function auditPrompt(it, idx) {
  const { v, slug, sub } = it
  const dir = vdir(v)
  const card = `plans/module${MODULE}/tasks/${cardFile(v)}`
  const pk = prevK(idx)
  const pkArg = pk === null ? '0' : pk

  return `You are the AUDIT agent for ONE MedAssist course video that was JUST built + committed:
MODULE ${MODULE}, video "${v}" (slug: ${slug}). Work READ-MOSTLY inside the worktree ${WT}
(branch wf/module_${MODULE}). Do NOT rebuild. Do NOT push or merge. You run TWO gates on THIS video.

DERIVE THE DECLARED SET FROM THE CARD (single source of truth):
  card: ${WT}/${card}
Read app_artifact_in and app_artifact_out. The DECLARED NEW SYMBOLS for this video are
(app_artifact_out MINUS app_artifact_in) - the bare symbol names this video adds. If out == in
(slides-only / no-app-delta video, e.g. v1), there are NO declared symbols and NO app delta to score.

GATE 1 - DETERMINISTIC drift-vs-card (run FIRST; equality/scope are NEVER judged by an LLM, only here).
Build the declared-symbols list from the card diff above (comma-separated, bare names), then run the
slice gate exactly (omit --declared-symbols entirely if the diff is empty):
  ${PY} ${GATE} ${WT} ${MODULE} ${v} ${pkArg} --declared-symbols <OUT_MINUS_IN> --venv ${PY} 2>&1 | cat ; echo "GATE_EXIT=\${PIPESTATUS[0]}"
It emits JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems, soft_notes} and
GATE_EXIT. GATE_EXIT 0 AND problems == [] == PASS. (soft_notes are NOT failures - e.g. a slides-only
predecessor genesis-continuity note, or "no per-video ref snapshot".) The gate checks: after/app delta
== the card-declared symbols with NO leakage and NO omission; before/app[K] == after/app[K-1]
byte-for-byte (or genesis if the prior video is slides-only); tests green.
If GATE 1 FAILS: report it precisely in problems and set drift_gate_pass=false. Do NOT fix it yourself
and do NOT run Gate 2 - the main loop decides whether to re-run /build-video ${v}.
${v === '1' ? 'NOTE: video 1 is slides-only (no app, out==in). The gate has no app delta to score; treat checkpoint/continuity as vacuous and focus Gate 2 on the slides deck.' : ''}

GATE 2 - CODEX teaching-layer review (ONLY if Gate 1 passed). Adversarially review THIS video vs its
card + the DoD V-rows (use /codex-consult or /codex-adversarial if available; else read carefully):
  card: ${WT}/${card}
  built: ${WT}/module_${MODULE}/${dir}/{before,after}/
- ${sub.includes('notebooks') ? 'before notebook: bare # None teaching cells + runnable setup cells + 4-beat arc + a diagram placeholder + markdown lead-in + on-camera cue + Beat-4 references app_artifact_in by EXACT name; after notebook: every # None filled + runnable, cell-for-cell parity with before.' : 'no notebooks this video (not in sub_folders) - skip the notebook checks.'}
- ${sub.includes('slides') ? 'before/slides is the offline Dometrain Reveal deck built by /build-slides (vendored Reveal, embedded diagram PNGs, no CDN); diagram-first; AI-tells clean.' : 'no slides this video.'}
- ${sub.includes('app') ? 'after/app runs / imports cleanly; the delta matches the DoD V-rows for this video; shared corpus referenced from assets/, never copied into after/app.' : 'no app delta this video (slides-only).'}
- AI-tells clean across everything this video authored: plain ASCII, no em/en dash, no Unicode multiply, no bare --- separators.
Set codex_pass=false and list specifics in problems if anything fails; else codex_pass=true.

End by calling StructuredOutput: module="${MODULE}", video="${v}", drift_gate_pass (bool),
codex_pass (bool), problems (precise list or "none"), one-line summary.`
}

phase('Build')
log(`module ${MODULE}: build->audit per video, inline, in worktree ${WT} (branch wf/module_${MODULE})`)

const results = []
let prevTip = null  // sha of the previous committed video, to detect a NEW commit landed

for (let i = 0; i < VIDEOS.length; i++) {
  const it = VIDEOS[i]

  // --- BUILD vK ---
  log(`m${MODULE} BUILD video ${it.v} (${it.slug})`)
  const b = await agent(buildPrompt(it, i), {
    label: `build:m${MODULE}-${it.v}`,
    phase: 'Build',
    schema: BUILD_SCHEMA,
  })

  const reportedSha = b && b.commit_sha ? b.commit_sha : null
  const committed = !!(b && b.committed && reportedSha && reportedSha !== prevTip)
  if (!b) {
    log(`m${MODULE} v${it.v}: BUILD agent returned null (likely skipped StructuredOutput) - auditing on-disk state anyway`)
  } else if (!committed) {
    log(`m${MODULE} v${it.v}: build reported committed=${b.committed} sha=${reportedSha} (prev=${prevTip}) - audit will verify on disk`)
  } else {
    log(`m${MODULE} v${it.v}: built + committed ${reportedSha}`)
  }

  // --- AUDIT vK (slice_gate drift-vs-card  +  codex teaching review) ---
  log(`m${MODULE} AUDIT video ${it.v}: slice_gate drift-vs-card + codex review`)
  const a = await agent(auditPrompt(it, i), {
    label: `audit:m${MODULE}-${it.v}`,
    phase: 'Build',
    schema: AUDIT_SCHEMA,
  })

  const driftPass = !!(a && a.drift_gate_pass)
  const codexPass = !!(a && a.codex_pass)
  results.push({
    video: it.v, slug: it.slug,
    committed, reportedSha,
    drift_gate_pass: driftPass, codex_pass: codexPass,
    problems: a ? a.problems : 'audit agent returned null',
  })

  if (!driftPass) {
    log(`m${MODULE} v${it.v}: DRIFT GATE FAILED - ${a ? a.problems : 'no audit result'}. STOPPING the chain (continuity would propagate the drift). Fix /build-video ${it.v} and resume.`)
    break
  }
  if (!codexPass) {
    log(`m${MODULE} v${it.v}: drift gate PASSED but codex flagged issues: ${a.problems}. STOPPING for review (teaching layer not clean). Fix and resume.`)
    break
  }
  log(`m${MODULE} v${it.v}: AUDIT PASS (drift-gate + codex). advancing.`)
  if (reportedSha) prevTip = reportedSha
}

const passed = results.filter((r) => r.drift_gate_pass && r.codex_pass)
log(`m${MODULE} done: ${passed.length}/${VIDEOS.length} videos built + audited clean on wf/module_${MODULE}`)

return {
  module: MODULE,
  worktree: WT,
  total: VIDEOS.length,
  passed: passed.length,
  all_clean: passed.length === VIDEOS.length,
  videos: results,
}
