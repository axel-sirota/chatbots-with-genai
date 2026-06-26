export const meta = {
  name: 'build-module2',
  description: 'Build Module 2 MedAssist course videos SEQUENTIALLY in the wf/module_2 worktree: per video run /build-video in blanket-go (delegating to /build-slides when slides in sub), carry before/app[K]==after/app[K-1] byte-for-byte, COMMIT build(m2 K): slug, then audit the slice against its card with slice_gate.py + a teaching-layer review, and only on PASS advance to K+1.',
  phases: [{ title: 'Build' }],
}

// Absolute paths (this worktree only - never the parent repo).
const WT = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_2'
const PY = '/Users/axelsirota/.venv/ai-global/bin/python3'
const GATE = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_2/.claude/skills/workflow-execute/scripts/slice_gate.py'
const REFDIR = 'module2'
const BRANCH = 'wf/module_2'

// The ordered video list (from the DoD summary table + the per-video cards). prev is the prior video
// in continuity order (prev=0 means the genesis carry: v1 is slides-only so v2 carries from the
// finished Module 1 app; slice_gate emits a soft GENESIS note there, not a failure). dodFiles /
// dodSymbols are the DoD-declared delta for video K, comma-joined (no spaces), as the audit scope.
const VIDEOS = [
  { v: '1', slug: 'what-makes-an-agent', sub: 'slides', prev: '0',
    dodFiles: '', dodSymbols: '' },
  { v: '2', slug: 'pure-python-loop', sub: 'app, notebooks, slides', prev: '1',
    dodFiles: 'medassist/agent/__init__.py,medassist/agent/loop.py,tests/unit/test_agent_loop.py',
    dodSymbols: 'run_loop,DEFAULT_MAX_STEPS' },
  { v: '3', slug: 'web-search-tool', sub: 'app, notebooks, slides', prev: '2',
    dodFiles: 'medassist/tools/schemas.py,medassist/agent/loop.py,tests/unit/test_agent_tools.py',
    dodSymbols: 'tool_spec,chat_with_tools,TOOLS,run_loop' },
  { v: '4', slug: 'multi-tool-routing', sub: 'app, notebooks, slides', prev: '3',
    dodFiles: 'medassist/agent/loop.py,tests/unit/test_agent_tools.py',
    dodSymbols: 'run_loop,web_search,file_search,_run_tool,tool_spec' },
  { v: '5', slug: 'langgraph-react-agent', sub: 'app, notebooks, slides', prev: '4',
    dodFiles: 'medassist/agent/graph.py,tests/unit/test_agent_graph.py',
    dodSymbols: 'build_agent,run_agent,DEFAULT_TOOLS,_model_string' },
  { v: '6', slug: 'litellm-provider-swap', sub: 'app, notebooks, slides', prev: '5',
    dodFiles: 'medassist/llm/client.py,medassist/config.py,tests/unit/test_llm_litellm.py',
    dodSymbols: 'chat,DEFAULT_MODEL_ID' },
  { v: '7', slug: 'mem0-memory', sub: 'app, notebooks, slides', prev: '6',
    dodFiles: 'medassist/memory/mem0_store.py,tests/unit/test_mem0_store.py',
    dodSymbols: 'remember,recall' },
  { v: '8', slug: 'small-tools', sub: 'app, notebooks, slides', prev: '7',
    dodFiles: 'medassist/tools/utilities.py,tests/unit/test_utilities.py',
    dodSymbols: 'calculator,now,bmi' },
  { v: '9', slug: 'guardrails', sub: 'app, notebooks, slides', prev: '8',
    dodFiles: 'medassist/guardrails/__init__.py,medassist/guardrails/policy.py,medassist/app.py,tests/unit/test_guardrails.py',
    dodSymbols: 'check_input,check_output,Verdict,REFUSAL_MESSAGE' },
  { v: '10', slug: 'error-handling', sub: 'app, notebooks, slides', prev: '9',
    dodFiles: 'medassist/agent/loop.py,medassist/agent/graph.py,tests/unit/test_agent_hardening.py',
    dodSymbols: 'safe_tool,with_retries,DEFAULT_RETRIES,DEFAULT_BASE_DELAY' },
  { v: '11', slug: 'observability', sub: 'app, notebooks, slides', prev: '10',
    dodFiles: 'medassist/observability/__init__.py,medassist/observability/trace.py,tests/unit/test_observability.py',
    dodSymbols: 'trace,Span,reset_traces,get_traces' },
  { v: '12', slug: 'gradio-scorecard', sub: 'app, notebooks, slides', prev: '11',
    dodFiles: 'medassist/eval/scorecard.py,medassist/app.py,tests/unit/test_app_agent.py',
    dodSymbols: 'score,PROBES,ProbeResult' },
  { v: 'epilogue', slug: 'bedrock-agent', sub: 'app, notebooks, slides', prev: '12',
    dodFiles: 'medassist/config.py',
    dodSymbols: '' },
]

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
    drift_pass: { type: 'boolean', description: 'slice_gate.py: exit 0 AND problems == []' },
    codex_pass: { type: 'boolean', description: 'teaching-layer review vs the card + DoD V-rows passes' },
    problems: { type: 'string', description: 'slice_gate problems joined by " | ", or ""' },
    findings: { type: 'string', description: 'teaching-layer findings if codex_pass is false; else ""' },
  },
}

function dirName(k) { return k === 'epilogue' ? 'epilogue' : `video_${k}` }

function buildPrompt(item) {
  const dir = dirName(item.v)
  const slidesOnly = item.sub.trim() === 'slides'
  const slugUnderscore = item.slug.replace(/-/g, '_')

  let carry
  if (item.prev === '0') {
    carry = `This video is SLIDES-ONLY (NO APP DELTA, DoD VE0). Build NO app folder and NO notebooks.
before/app == after/app == the inherited finished Module 1 app conceptually, but you create NO app
files this video. The next app video (v2) carries from the finished Module 1 app.`
  } else if (item.v === '2') {
    carry = `before/app[v2] = the FINISHED Module 1 app, carried forward byte-for-byte (the GENESIS
carry: v1 was slides-only so there is no v1 after/app). Copy the finished Module 1 app from
${WT}/reference_app/module1 into ${WT}/module_2/video_2/before/app (medassist/, tests/,
pyproject.toml, requirements.txt, .env.example, README.md). Do NOT copy .venv or __pycache__.`
  } else {
    const pdir = dirName(item.prev)
    carry = `before/app[${item.v}] = after/app of the PRIOR video (${pdir}), carried forward
BYTE-FOR-BYTE. Copy ${WT}/module_2/${pdir}/after/app/. into ${WT}/module_2/${dir}/before/app/. The
prior after/app already exists this run (do NOT reconstruct it). Do NOT copy __pycache__.`
  }

  const slidesNote = `If the card's sub_folders includes slides, /build-video MUST delegate to
/build-slides 2 ${item.v} - an OFFLINE Dometrain Reveal deck (vendored reveal + embedded diagram
PNGs, NO CDN, NO live mermaid). Slides are BEFORE-only: before/slides only, never after/slides.`

  return `You are the BUILD step for ONE MedAssist course video in a SEQUENTIAL build inside the
worktree ${WT} on branch ${BRANCH}. Module 2, video ${item.v} (slug: ${item.slug}).

Run /build-video ${item.v} in BLANKET-GO mode (auto-approve every checkpoint, no pauses) from inside
${WT}. Operate ONLY inside ${WT}; use absolute paths under ${WT} and git -C ${WT}. Never touch the
parent repo /Users/axelsirota/repos/chatbots-with-genai, never push, never merge, never create
worktrees.

THE FOUR GROUNDING INPUTS (read first):
1. CARD: ${WT}/plans/module2/tasks/video_${item.v}.card.yaml (sub_folders, app_artifact in/out)
2. DoD: ${WT}/reference_app/module2/plans/DEFINITION_OF_DONE_module2.md (video ${item.v} section + V-rows)
3. RESEARCH: ${WT}/plans/module2/video_${item.v}.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. REFERENCE APP: ${WT}/reference_app/${REFDIR}/ (built app = the app-code source of truth) and
   ${WT}/reference_app/module1/ (finished prior module = v2's before/app base)

BUILD video ${item.v}. sub_folders to build: [${item.sub}]. Build ONLY these. Course dir: module_2/${dir}/

CONTINUITY CARRY:
- ${carry}
${slidesOnly ? '' : `
APP (slice from reference_app/${REFDIR}, the source of truth - do NOT hand-write app code):
- after/app[${item.v}] = before/app[${item.v}] PLUS exactly this video's DoD delta. Take delta file
  CONTENT verbatim from reference_app/${REFDIR}/medassist at this video's state; if a delta file is the
  LATER form there, slice it back to THIS video's form per the research plan's App Delta.
- This video's DoD-declared delta files: ${item.dodFiles || '(see the DoD video section)'}.
- This video's DoD-declared delta symbols (must be present by EXACT name): ${item.dodSymbols || '(none new)'}.
- after/app must import clean under ${PY} (no live API calls).

NOTEBOOKS (from the research plan's cell-by-cell content):
- before notebook module_2/${dir}/before/notebooks/${slugUnderscore}.ipynb: teaching code cells are
  bare "# None"; setup cells runnable; each # None preceded by a markdown lead-in + an HTML-comment
  narration cue; 4-beat arc per concept; a diagram placeholder per concept.
- after notebook (same name): every # None filled with the plan's AFTER-fill code, runnable;
  cell-for-cell identical to before (same count, types, order, markdown).`}

SLIDES: ${slidesNote}

DIAGRAMS: fill the research plan's <!-- DIAGRAM --> placeholders as Mermaid .mmd under
${WT}/plans/module2/${dir}/diagrams/.

RULES: plain ASCII, zero AI-tells (no em dash, no en dash, no Unicode multiplication sign, no bare
separators in prose). Use ${PY} for any import smoke; NO live API calls. Never commit runtime junk
(__pycache__/, *.pyc, .pytest_cache/, .ipynb_checkpoints/, .deepeval/):
  find ${WT}/module_2/${dir} -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null

COMMIT on ${BRANCH} (this commit is the durable checkpoint / resume point):
  find ${WT}/module_2/${dir} -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null
  git -C ${WT} add module_2/${dir} plans/module2/${dir}/diagrams 2>/dev/null
  git -C ${WT} commit -m "build(m2 ${item.v}): ${item.slug}"
  git -C ${WT} rev-parse HEAD

ALWAYS call StructuredOutput at the end with: video, built_subfolders, committed (bool), commit_sha
(the HEAD sha after the commit, or ""), one-line summary.`
}

function auditPrompt(item) {
  const dir = dirName(item.v)
  const prevK = item.prev
  const slidesOnly = item.sub.trim() === 'slides'
  const lastFlag = item.v === 'epilogue' ? ' --last' : ''
  const declaredFiles = item.dodFiles
  const declaredSymbols = item.dodSymbols

  return `You are the AUDIT step (drift-vs-card) for ONE MedAssist course video in a sequential build.
Module 2, video ${item.v} (${item.slug}), already built and committed on branch ${BRANCH} at
${WT}/module_2/${dir}/. Operate ONLY inside ${WT}. Do NOT fix anything; judge and report.

STEP 1 - DETERMINISTIC DRIFT-VS-CARD GATE. Run the checker with the DoD declared files/symbols for
video ${item.v} (absolute paths, module venv python):
  ${PY} ${GATE} ${WT} 2 ${item.v} ${prevK} --course-dir ${WT} --venv ${PY} \\
    --declared-files "${declaredFiles}" --declared-symbols "${declaredSymbols}"${lastFlag}
It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
and exits 0 (pass) or 2 (fail). Capture the full JSON.
PASS (drift_pass=true) IFF the printed "problems" array is EMPTY (exit 0). Soft notes (a missing
per-video ref snapshot, a not-provided declared set, or the GENESIS "no prior after/app" continuity
note for the slides-only predecessor) are NOT failures.

STEP 2 - TEACHING-LAYER CHECK vs the card + DoD V-rows (judge ONLY git-tracked files; ignore
__pycache__/.pytest_cache/.ipynb_checkpoints/.deepeval runtime artifacts; use git -C ${WT} ls-files
and --exclude on diffs). Confirm:
   - ONLY the card's sub_folders [${item.sub}] were built; nothing extra.
   ${slidesOnly
     ? '- v1 is SLIDES-ONLY: only before/slides exists; NO app, NO notebooks, NO after/slides; slides are the OFFLINE Dometrain deck (no CDN, no live mermaid).'
     : `- before/app[${item.v}] == ${prevK === '1' ? 'the finished Module 1 app (GENESIS carry)' : 'after/app of the prior video'} byte-for-byte (ignore __pycache__).
   - after/app = before/app + exactly this video's DoD delta; every DoD-declared symbol for video ${item.v} (${declaredSymbols || 'none new'}) is present by EXACT name; after/app imports clean under ${PY}.
   - before notebook: teaching cells are bare "# None" (committed source == "# None"), setup runnable, 4-beat arc, a diagram per concept, lead-in + narration cue per # None.
   - after notebook: every # None filled + runnable; before/after cell-for-cell identical.
   - slides present and OFFLINE (vendored reveal + embedded PNGs, no CDN, no live mermaid).`}
   - AI-tells clean across module_2/${dir} (no em dash, no en dash, no Unicode multiplication sign).

VERDICT: codex_pass=true only if the teaching-layer check is clean. drift_pass per Step 1.
ALWAYS call StructuredOutput at the end with: video, drift_pass (bool), codex_pass (bool), problems
(slice_gate problems joined by " | ", or ""), findings (teaching-layer findings if codex_pass false, else "").`
}

const summary = []
let stoppedAt = null

for (const item of VIDEOS) {
  phase('Build')

  // BUILD - wrapped so a skipped StructuredOutput cannot abort the run (git is the source of truth).
  const build = await agent(buildPrompt(item), {
    label: `build:m2-v${item.v}`, phase: 'Build', schema: BUILD_SCHEMA,
  }).catch(() => null)

  // AUDIT-AGAINST-CARD - drift gate + teaching-layer review. Also wrapped.
  const audit = await agent(auditPrompt(item), {
    label: `audit:m2-v${item.v}`, phase: 'Build', schema: AUDIT_SCHEMA,
  }).catch(() => null)

  const driftPass = !!(audit && audit.drift_pass)
  const teachPass = !!(audit && audit.codex_pass)
  const matched = driftPass && teachPass

  summary.push({
    video: item.v,
    built: !!(build && build.committed),
    commit_sha: build ? (build.commit_sha || '') : '',
    drift_pass: driftPass,
    codex_pass: teachPass,
  })
  log(`v${item.v}: built=${!!(build && build.committed)} drift=${driftPass} teaching=${teachPass} problems=${audit ? (audit.problems || '') : 'no-audit'}`)

  // STOP the loop on a real drift or teaching fail. A broken video corrupts the byte-for-byte carry
  // into every later video, so the chain cannot continue. History up to the last good commit is clean.
  if (!matched) {
    stoppedAt = item.v
    log(`STOPPING at v${item.v}: audit did not pass (drift=${driftPass}, teaching=${teachPass}). Resume from the last build(m2 K) commit on ${BRANCH} after fixing.`)
    break
  }
}

if (stoppedAt) {
  return { stoppedAt, summary }
}

return { done: true, total: VIDEOS.length, summary }
