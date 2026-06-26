export const meta = {
  name: 'build-module6',
  description: 'Build all Module 6 course videos SEQUENTIALLY in the wf/module_6 worktree: build video K -> commit -> audit K against its card (slice_gate.py deterministic drift gate + teaching-layer review) -> advance only on PASS. before/app[K] is carried from after/app[K-1] byte-for-byte; v1 is slides-only; v2 is the genesis app video carried from the finished Module 5 app. Module-level parallelism only (this module owns its worktree).',
  phases: [{ title: 'Build' }],
}

// Exact paths (this module owns its worktree; everything is absolute under WT).
const WT = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_6'
const PY = '/Users/axelsirota/.venv/ai-global/bin/python3'
const GATE = '/Users/axelsirota/repos/chatbots-with-genai/wf/module_6/.claude/skills/workflow-execute/scripts/slice_gate.py'
const REFDIR = 'module6'        // reference_app/module6 (no underscore) is the app-code source of truth
const PREVREFDIR = 'module5'    // genesis (v2) carries from the finished Module 5 app

// Module 6 = 11 videos in continuity order. v1 slides-only (no app, no notebooks). epilogue last.
// dodFiles / dodSymbols are the DoD video-K declared delta the deterministic gate scopes against.
const VIDEOS = [
  {
    v: '1', slug: 'one-agent-not-enough', sub: ['slides'], prev: '0',
    dodFiles: '', dodSymbols: '',
  },
  {
    v: '2', slug: 'single-agent-struggles', sub: ['app', 'notebooks', 'slides'], prev: '1',
    dodFiles: 'medassist/agents/__init__.py,medassist/agents/struggle_probe.py,tests/unit/test_agents_struggle_probe.py',
    dodSymbols: 'deep_probe,StruggleReport',
  },
  {
    v: '3', slug: 'design-two-agent-split', sub: ['app', 'notebooks', 'slides'], prev: '2',
    dodFiles: 'medassist/agents/contract.py,tests/unit/test_agents_contract.py',
    dodSymbols: 'Citation,ResearchRequest,ResearchBrief,ResearchBrief.cited_sources',
  },
  {
    v: '4', slug: 'researcher-in-isolation', sub: ['app', 'notebooks', 'slides'], prev: '3',
    dodFiles: 'medassist/agents/researcher.py,tests/unit/test_agents_researcher.py',
    dodSymbols: 'RESEARCHER_PROMPT,RESEARCHER_TOOLS,build_researcher,research',
  },
  {
    v: '5', slug: 'delegate-to-researcher-tool', sub: ['app', 'notebooks', 'slides'], prev: '4',
    dodFiles: 'medassist/agents/medassist.py,tests/unit/test_agents_delegate.py',
    dodSymbols: 'delegate_to_researcher,delegate_to_researcher_tool,delegate_to_researcher_spec,build_chatbot',
  },
  {
    v: '6', slug: 'when-to-delegate', sub: ['app', 'notebooks', 'slides'], prev: '5',
    dodFiles: 'medassist/agents/delegate_policy.py,tests/unit/test_agents_delegate_policy.py',
    dodSymbols: 'should_delegate,_is_trivial,_TRIVIAL_CUES,_DEEP_CUES,_LONG_QUESTION_WORDS',
  },
  {
    v: '7', slug: 'typed-handoff', sub: ['app', 'notebooks', 'slides'], prev: '6',
    dodFiles: 'medassist/agents/medassist.py,tests/unit/test_agents_typed_handoff.py',
    dodSymbols: 'delegate_to_researcher,_format_brief',
  },
  {
    v: '8', slug: 'errors-timeouts-cost-two-agents', sub: ['app', 'notebooks', 'slides'], prev: '7',
    dodFiles: 'medassist/agents/researcher_guard.py,tests/unit/test_agents_researcher_guard.py',
    dodSymbols: 'guarded_research,_fallback_brief,DEFAULT_TIMEOUT_S,DEFAULT_RESEARCH_BUDGET',
  },
  {
    v: '9', slug: 'observability-two-agents', sub: ['app', 'notebooks', 'slides'], prev: '8',
    dodFiles: 'medassist/observability/trace.py,tests/unit/test_two_agent_trace.py',
    dodSymbols: 'delegate_span,researcher_span,find_span',
  },
  {
    v: '10', slug: 'two-agent-scored', sub: ['app', 'notebooks', 'slides'], prev: '9',
    dodFiles: 'medassist/eval/probes.py,medassist/eval/scorecard.py,medassist/app.py,tests/unit/test_two_agent_scorecard.py',
    dodSymbols: 'TWO_AGENT_PROBES,score_two_agent,TwoAgentRow,run_two_agent_scorecard',
  },
  {
    v: 'epilogue', slug: 'both-agents-bedrock', sub: ['app', 'notebooks', 'slides'], prev: '10',
    dodFiles: 'medassist/config.py,medassist/rag/bedrock.py,tests/unit/test_both_agents_bedrock.py',
    dodSymbols: 'bedrock_retrieve',
  },
]

const BUILD_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['video', 'built_subfolders', 'committed', 'summary'],
  properties: {
    video: { type: 'string' },
    built_subfolders: { type: 'string' },
    committed: { type: 'boolean' },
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

function dirName(k) { return k === 'epilogue' ? 'epilogue' : `video_${k}` }
function priorDirName(p) { return p === 'epilogue' ? 'epilogue' : `video_${p}` }
function nbSlug(slug) { return slug.replace(/-/g, '_') }

function buildPrompt(v, repair) {
  const dir = dirName(v.v)
  const slidesOnly = v.sub.length === 1 && v.sub[0] === 'slides'
  const hasSlides = v.sub.includes('slides')
  const hasApp = v.sub.includes('app')
  const hasNb = v.sub.includes('notebooks')

  let carry
  if (v.v === '1') {
    carry = `This video is SLIDES-ONLY (NO APP DELTA). Build ONLY before/slides; create NO app or notebook folders.
before/app == after/app == the finished Module 5 app conceptually, but you write NO app files this video.`
  } else if (v.v === '2') {
    // GENESIS app video: carry the finished Module 5 app forward byte-for-byte as before/app[v2].
    carry = `GENESIS app video. before/app[v2] = the finished Module 5 app, carried forward byte-for-byte:
  cp -R ${WT}/reference_app/${PREVREFDIR}/medassist  ${WT}/module_6/video_2/before/app/medassist
  cp ${WT}/reference_app/${PREVREFDIR}/{pyproject.toml,requirements.txt,.env.example,README.md} ${WT}/module_6/video_2/before/app/ 2>/dev/null || true
  cp -R ${WT}/reference_app/${PREVREFDIR}/tests ${WT}/module_6/video_2/before/app/tests
(no .venv, no __pycache__). prev=0 for the gate -> the genesis-continuity soft note is expected and is NOT a failure.`
  } else {
    const pdir = priorDirName(v.prev)
    carry = `before/app[${v.v}] = after/app of the prior video (${pdir}), carried forward BYTE-FOR-BYTE:
  cp -R ${WT}/module_6/${pdir}/after/app/.  ${WT}/module_6/${dir}/before/app/
(the prior after/app already exists this run from its committed build; do NOT reconstruct it; remove any __pycache__ after.)`
  }

  const appBuild = !hasApp ? '' : `
APP (slice from the reference app, the source of truth - never hand-write app code):
- ${carry}
- after/app[${v.v}] = before/app[${v.v}] PLUS exactly this video's DoD delta. The delta files/symbols are:
    files:   ${v.dodFiles || '(none)'}
    symbols: ${v.dodSymbols || '(none)'}
  Take the delta CONTENT verbatim from ${WT}/reference_app/${REFDIR}/medassist/ at this video's state.
  If a file there is in a LATER form, slice it back to THIS video's form per the DoD video-${v.v} section.
  cp -R ${WT}/module_6/${dir}/before/app/.  ${WT}/module_6/${dir}/after/app/   then add/modify ONLY the delta files.
  after/app imports clean under ${PY}; NO live API calls; externals mocked in the unit layer.`

  const nbBuild = !hasNb ? '' : `
NOTEBOOKS (from the research plan, cell-by-cell, diagram-first):
- before/notebooks/${nbSlug(v.slug)}.ipynb: teaching cells are a bare # None; setup cells (imports, key
  load) are fully runnable; each # None has a markdown lead-in plus an HTML <!-- on camera: ... --> cue;
  4-beat arc per concept; a diagram placeholder per concept.
- after/notebooks/${nbSlug(v.slug)}.ipynb: every # None filled and runnable; cell-for-cell identical to before (parity).`

  const slidesBuild = !hasSlides ? '' : `
SLIDES: build module_6/${dir}/before/slides/ by delegating to /build-slides 6 ${v.v} (the Dometrain
offline Reveal deck: vendored reveal + embedded diagram PNGs, NO CDN, NO live mermaid). before/slides ONLY
(never after/slides). Never hand-author the HTML.`

  return `You are the BUILD step for ONE MedAssist course video in a SEQUENTIAL build that runs in ITS OWN
worktree (module-level parallelism). Module 6, video ${v.v} (slug: ${v.slug}).
WORK ONLY inside ${WT} on branch wf/module_6. Use git -C ${WT} for git. Absolute paths under ${WT}.
${repair ? `\nREPAIR pass - the audit FAILED with:\n${repair}\nFix exactly these and re-commit in place.\n` : ''}
SAFETY: create + edit ONLY this video's files; commit; never delete outside module_6/${dir}; no push, no merge.

Run /build-video ${v.v} in BLANKET-GO inside ${WT} as your build engine. It is pinned to the DoD spine
(reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_module6.md video-${v.v} section) and to the card.

FOUR GROUNDING INPUTS (read first, all under ${WT}):
1. CARD: plans/module6/tasks/video_${v.v}.card.yaml (the per-video contract: slug, sub_folders, app_artifact_in/out)
2. DoD: reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_module6.md (video ${v.v} section + its V-rows)
3. RESEARCH: plans/module6/video_${v.v}.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. REFERENCE APP: reference_app/${REFDIR}/ (built app = app-code source of truth) + reference_app/${PREVREFDIR}/ (Module 5 app, the v2 before base)

BUILD video ${v.v}. sub_folders: [${v.sub.join(', ')}]. Build ONLY these. Course dir: module_6/${dir}/
${appBuild}${nbBuild}${slidesBuild}
DIAGRAMS: fill the research plan's <!-- DIAGRAM --> placeholders as .mmd under plans/module6/${dir}/diagrams/.

RULES: plain ASCII, zero AI-tells (no em dash, no en dash, no Unicode multiply, no bare --- separators).
Use ${PY} for import smoke; NO live API calls. Never commit runtime junk; clean it first:
  find ${WT}/module_6/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  find ${WT}/module_6/${dir} -name '*.pyc' -delete 2>/dev/null

COMMIT on wf/module_6 (the commit is the durable checkpoint; git is the source of truth):
  find ${WT}/module_6/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  git -C ${WT} add module_6/${dir} plans/module6/${dir}/diagrams 2>/dev/null
  git -C ${WT} commit -m "build(m6 ${v.v}): ${v.slug}"

ALWAYS call StructuredOutput at the end with: video, built_subfolders, committed (bool), one-line summary.`
}

function auditPrompt(v) {
  const dir = dirName(v.v)
  const slidesOnly = v.sub.length === 1 && v.sub[0] === 'slides'
  const lastFlag = v.v === 'epilogue' ? ' --last' : ''
  const declared = (v.dodFiles || v.dodSymbols)
    ? `--declared-files "${v.dodFiles}" --declared-symbols "${v.dodSymbols}"`
    : `(no declared delta for this slides-only video; pass empty declared sets - the gate emits a soft
       "declared set not provided" note which is NOT a failure)`

  return `You are the AUDIT step for Module 6 video ${v.v} (${v.slug}), built in ${WT} on branch wf/module_6.
Judge the COMMITTED tree, do not fix and do not rebuild. The build has ALREADY committed; judge the
LATEST commit (git -C ${WT} log --oneline -3 -- module_6/${dir}), only git-tracked files
(git -C ${WT} ls-files module_6/${dir}). Runtime artifacts are NEVER defects (__pycache__/, *.pyc,
.pytest_cache/, .ipynb_checkpoints/) - exclude them from every diff.

GATE 1 - DETERMINISTIC drift-vs-card (slice_gate.py). You RUN the checker and report what it prints;
you do NOT judge scope/equality/continuity by reading (the LLM has negation blindness on those).
  ${PY} ${GATE} ${WT} 6 ${v.v} ${v.prev} \\
    --course-dir ${WT} --venv ${PY} \\
    ${declared}${lastFlag}
It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
and exits 0 (pass) or 2 (fail). drift_pass = true IFF exit code 0 AND the printed "problems" array is
EMPTY. Soft notes (a slides-only genesis-continuity note, a missing per-video ref snapshot, a missing
declared-set note) are NOT failures. Put the joined problems array into the "problems" field ("" if empty).

GATE 2 - TEACHING-LAYER review vs the card + DoD V-rows (only meaningful if Gate 1 passed; still report it).
  Judge the committed tree: ${slidesOnly
    ? 'ONLY before/slides exists (no app, no notebooks); the deck is the Dometrain offline Reveal deck (vendored reveal, embedded PNGs, no CDN, no live mermaid).'
    : `after/app = before/app PLUS exactly this video's DoD delta (files: ${v.dodFiles || '(none)'}; symbols: ${v.dodSymbols || '(none)'}); imports clean under ${PY}. before notebook teaching cells are a bare committed "# None" with a 4-beat arc and a diagram per concept; after notebook fills every # None with cell-for-cell parity. before/slides present (Dometrain offline Reveal).`}
  AI-tells clean across module_6/${dir} (no em dash, no en dash, no Unicode multiply, no bare --- separators);
  only the card sub_folders [${v.sub.join(', ')}] are built; no __pycache__ TRACKED (git ls-files).
  Optionally run: cd ${WT} && codex exec --model gpt-5.5 -C ${WT} "Adversarially review module_6/${dir} for the MedAssist video '${v.slug}': app slice correct, notebook bare # None in before + filled in after + parity, slides present, AI-tells clean. Judge only git-tracked files; ignore __pycache__/.pytest_cache. List real problems else SHIP." 2>&1 | tail -40
  (If codex is missing or errors, do the audit yourself.) codex_pass = true IFF the committed tree audits
  clean (codex SHIP, or every finding is already-resolved/cosmetic when checked against the committed files).

ALWAYS call StructuredOutput at the end with: video, drift_pass (bool), codex_pass (bool),
problems (Gate 1 problems joined by " | ", or ""), findings (Gate 2 findings, or "").`
}

const summary = []
let prev = '0'   // fresh run from v1; the resume point is the last build(m6 K) commit on wf/module_6
for (const v of VIDEOS) {
  phase('Build')

  // BUILD video v (commits build(m6 v): slug). .catch(()=>null): a skipped StructuredOutput must not
  // abort the run - git is the source of truth, not the agent return.
  const build = await agent(buildPrompt(v), {
    label: `build:m6-v${v.v}`, phase: 'Build', schema: BUILD_SCHEMA,
  }).catch(() => null)

  // AUDIT video v against its card (Gate 1 deterministic drift + Gate 2 teaching review).
  let audit = await agent(auditPrompt(v), {
    label: `audit:m6-v${v.v}`, phase: 'Build', schema: AUDIT_SCHEMA,
  }).catch(() => null)

  const driftPass = !!(audit && audit.drift_pass)
  const codexPass = !!(audit && audit.codex_pass)

  // Repair once on a real audit fail, then re-audit.
  if (audit && (!driftPass || !codexPass)) {
    const repair = `Gate 1 (drift) problems: ${audit.problems || '(none)'} | Gate 2 (teaching) findings: ${audit.findings || '(none)'}`
    log(`v${v.v} AUDIT FAIL (drift=${driftPass} codex=${codexPass}) -- repairing once: ${repair}`)
    await agent(buildPrompt(v, repair), {
      label: `repair:m6-v${v.v}`, phase: 'Build', schema: BUILD_SCHEMA,
    }).catch(() => null)
    audit = await agent(auditPrompt(v), {
      label: `audit-re:m6-v${v.v}`, phase: 'Build', schema: AUDIT_SCHEMA,
    }).catch(() => null)
  }

  const ok = !!(audit && audit.drift_pass && audit.codex_pass)
  summary.push({
    video: v.v,
    built: !!(build && build.committed),
    drift_pass: !!(audit && audit.drift_pass),
    codex_pass: !!(audit && audit.codex_pass),
    verdict: ok ? 'PASS' : 'FAIL',
  })
  log(`v${v.v}: built=${!!(build && build.committed)} drift=${!!(audit && audit.drift_pass)} codex=${!!(audit && audit.codex_pass)}`)

  // STOP the loop on a real drift or teaching fail: a broken video corrupts every later carry. The
  // history up to the last good (committed) video is clean; fix + resume from git.
  if (!ok) {
    log(`STOPPING at v${v.v} (audit failed after repair). History up to the last good video is committed; resume from git.`)
    return { stoppedAt: v.v, summary }
  }
  prev = v.v
}

return { done: true, total: VIDEOS.length, summary }
