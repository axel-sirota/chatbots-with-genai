export const meta = {
  name: 'm3-build-sequential',
  description: 'Build all Module 3 course videos SEQUENTIALLY in the build/module-3 worktree: build -> codex review -> next. before/app[K] carried from after/app[K-1] byte-for-byte. Runs concurrently with other modules (module-level parallelism test).',
  phases: [
    { title: 'Build', detail: 'per video: slice before/after app + notebook + slides from card/DoD/research/reference app' },
    { title: 'Review', detail: 'per video: GATE 1 deterministic slice_gate.py (checkpoint==/delta-scope/continuity/tests) MUST pass, then GATE 2 codex adversarial narrative' },
  ],
}

// M3 = 10 videos. v1 slides-only. Sequential. v1-v6 built+verified (resume from v7; fix active).
const VIDEOS = [
  { k: '7',  slug: 'local-vs-remote',          appDelta: true },
  { k: '8',  slug: 'deepeval-eval',            appDelta: true },
  { k: '9',  slug: 'deepeval-tune',            appDelta: true },
  { k: 'epilogue', slug: 'bedrock-kb',         appDelta: true },
]

// IMPORTANT: this module builds in ITS OWN worktree (module-level parallelism). All paths are under it.
const WT = '/Users/axelsirota/repos/chatbots-with-genai/.worktrees/build-module3'
const VENV = '/Users/axelsirota/.venv/ai-global/bin/python3'

const BUILD_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['video', 'built_subfolders', 'committed', 'summary'],
  properties: { video: { type: 'string' }, built_subfolders: { type: 'string' }, committed: { type: 'boolean' }, summary: { type: 'string' } },
}
const REVIEW_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['video', 'verdict', 'continuity_ok', 'findings'],
  properties: { video: { type: 'string' }, verdict: { type: 'string', enum: ['PASS', 'FAIL'] }, continuity_ok: { type: 'boolean' }, findings: { type: 'string' } },
}
const GATE1_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['video', 'verdict', 'problems', 'soft_notes'],
  properties: { video: { type: 'string' }, verdict: { type: 'string', enum: ['PASS', 'FAIL'] }, problems: { type: 'string' }, soft_notes: { type: 'string' } },
}

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'
const GATE = `${REPO}/.claude/skills/workflow-execute/scripts/slice_gate.py`

// GATE 1 - DETERMINISTIC. Runs slice_gate.py with the DoD video-K declared file/symbol set.
// Negation-blindness fix: equality/scope/continuity/tests are checked by the script, never the LLM.
function gate1Prompt(v, prevK) {
  const dir = dirName(v.k)
  return `You are GATE 1 (the DETERMINISTIC quality gate) for Module 3 video ${v.k} (${v.slug}),
built in ${WT} on build/module-3. You do NOT judge by reading - you RUN the deterministic checker and
report exactly what it prints. The codex review (Gate 2) runs only if you PASS.

STEP A - extract the DoD video-${v.k} declared delta (the source of truth for scope). Read:
  ${WT}/reference_app/module3/plans/DEFINITION_OF_DONE_module3.md
Find the video-${v.k} section. Collect:
  - DECLARED FILES: every medassist/... file the section says this video ADDS or CHANGES (relative to
    after/app, e.g. medassist/eval/deepeval_runner.py, tests/unit/test_eval_runner.py).
  - DECLARED SYMBOLS: every function/class/method the section names as added (app_artifact_out +
    any V-row symbol), e.g. run_eval, DeepEvalRunner, DeepEvalRunner.score.
Comma-join each list (no spaces inside, e.g. "a.py,b.py").

STEP B - run the checker (use the module venv python, absolute paths):
  ${VENV} ${GATE} ${WT} 3 ${v.k} ${prevK} --course-dir ${WT} --venv ${VENV} \\
    --declared-files "<files>" --declared-symbols "<symbols>"${v.k === 'epilogue' ? ' --last' : ''}
It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
and exits 0 (pass) or 2 (fail). Capture the full JSON.

VERDICT: PASS iff the printed "problems" array is EMPTY (exit 0). Otherwise FAIL.
Return: video, verdict, problems (the JSON problems array joined by " | ", or ""), soft_notes (joined).`
}

function dirName(k) { return k === 'epilogue' ? 'epilogue' : `video_${k}` }
function priorDirName(p) { return p === 'epilogue' ? 'epilogue' : `video_${p}` }

function buildPrompt(v, prevK, repair) {
  const dir = dirName(v.k)
  const slidesOnly = !v.appDelta
  let carry
  if (v.k === '1') {
    carry = `This video is SLIDES-ONLY (NO APP DELTA). Build ONLY before/slides; create NO app folders.`
  } else if (v.k === '2') {
    carry = `before/app[v2] = the finished Module 2 app, carried forward byte-for-byte:
  cp -R ${WT}/reference_app/module2/medassist  ${WT}/module_3/video_2/before/app/medassist
  cp ${WT}/reference_app/module2/{pyproject.toml,requirements.txt,.env.example,README.md} ${WT}/module_3/video_2/before/app/
  cp -R ${WT}/reference_app/module2/tests ${WT}/module_3/video_2/before/app/tests
(no .venv, no __pycache__).`
  } else {
    const pdir = priorDirName(prevK)
    carry = `before/app[${v.k}] = after/app of the prior video, carried forward BYTE-FOR-BYTE:
  cp -R ${WT}/module_3/${pdir}/after/app/.  ${WT}/module_3/${dir}/before/app/
(the prior after/app already exists this run; do NOT reconstruct; remove any __pycache__ after.)`
  }
  const appBuild = slidesOnly ? '' : `
APP (slice from the reference app, source of truth):
- ${carry}
- after/app[${v.k}] = before/app[${v.k}] PLUS exactly this video's delta. Delta files come from
  ${WT}/reference_app/module3/medassist/ at this video's state. The research plan's App Delta names
  exactly which files/symbols this video ADDS/CHANGES. Apply ONLY that delta:
  cp -R ${WT}/module_3/${dir}/before/app/.  ${WT}/module_3/${dir}/after/app/   then add/modify the delta files.
- Take delta CONTENT verbatim from reference_app/module3 (do not hand-write app code); if a file is the
  later form, slice it back to THIS video's form per the App Delta. after/app imports clean under ${VENV}.`
  const nbBuild = slidesOnly ? '' : `
NOTEBOOKS (from the research plan cell-by-cell):
- before/notebooks/${v.slug.replace(/-/g, '_')}.ipynb: teaching cells bare # None; setup runnable; markdown
  lead-in + HTML on-camera cue per # None; 4-beat arc per concept; diagram placeholder per concept.
- after/notebooks/<same>.ipynb: every # None filled + runnable; cell-for-cell identical to before.`
  const slidesBuild = `
SLIDES: build module_3/${dir}/before/slides/ via the /build-slides 3 ${v.k} skill (Dometrain offline
Reveal deck from the research plan's slides outline; never hand-author HTML).`

  return `You are the BUILD step for ONE MedAssist course video in a SEQUENTIAL build that runs in ITS
OWN worktree (module-level parallelism). Module 3, video ${v.k} (slug: ${v.slug}).
WORK ONLY inside ${WT} on branch build/module-3. Use git -C ${WT} for git. Absolute paths under ${WT}.
${repair ? `\nREPAIR pass - the review FAILED with:\n${repair}\nFix exactly these.\n` : ''}
SAFETY: create + edit this video's files only; commit; never delete outside module_3/${dir}; no push/merge.

FOUR GROUNDING INPUTS (read first, all under ${WT}):
1. CARD: plans/module_3/tasks/video_${v.k}.card.yaml
2. DoD: reference_app/module3/plans/DEFINITION_OF_DONE_module3.md (video ${v.k} section + V-rows)
3. RESEARCH: plans/module3/video_${v.k}.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. REFERENCE APP: reference_app/module3/ (built app = app-code source of truth) + reference_app/module2/ (v2 before base)

BUILD video ${v.k}. sub_folders: [${slidesOnly ? 'slides' : 'app, notebooks, slides'}]. Build ONLY these. Course dir: module_3/${dir}/
${appBuild}${nbBuild}${slidesBuild}
DIAGRAMS: fill the research plan's <!-- DIAGRAM --> placeholders as .mmd under plans/module3/video_${v.k}/diagrams/.

RULES: plain ASCII, zero AI-tells. Use ${VENV} (3.12) for import smoke; NO live API calls. Never commit
__pycache__: find ${WT}/module_3/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null

COMMIT on build/module-3:
  find ${WT}/module_3/${dir} -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  git -C ${WT} add module_3/${dir} plans/module3/video_${v.k}/diagrams 2>/dev/null
  git -C ${WT} commit -m "build(m3 v${v.k}): ${v.slug}"

Return: video, built_subfolders, committed (bool), one-line summary.`
}

function reviewPrompt(v, prevK) {
  const dir = dirName(v.k)
  const slidesOnly = !v.appDelta
  const cont = `Continuity (KEY): diff -rq --exclude=__pycache__ --exclude=.deepeval ${WT}/module_3/${priorDirName(prevK)}/after/app ${WT}/module_3/${dir}/before/app  must be empty.`
  return `You are the REVIEW + AUDIT step for Module 3 video ${v.k} (${v.slug}), built in ${WT} on
build/module-3. Judge, do not fix.

CRITICAL - JUDGE THE COMMITTED TREE, NOT DISK (repair-aware):
- The build (and any repair) has ALREADY committed. Judge the LATEST commit, never a stale copy:
    cd ${WT} && git -C ${WT} log --oneline -3 -- module_3/${dir}
- Check ONLY git-TRACKED files (git -C ${WT} ls-files module_3/${dir}). Runtime artifacts that are NOT
  tracked are NEVER defects: __pycache__/, *.pyc, .deepeval/, .pytest_cache/, .ipynb_checkpoints/.
  Use --exclude on every diff for all of these. Do NOT flag a dir that merely appears on disk after a
  smoke import/pytest.
- For notebooks, judge the COMMITTED source (a repair may have just rewritten teaching cells); a
  teaching cell is correct iff its committed source is EXACTLY "# None" (stripped).

1. CODEX: cd ${WT} && codex exec --model gpt-5.5 -C ${WT} "Adversarially review module_3/${dir} for the MedAssist video '${v.slug}': app slice correct, notebook 4-beat + bare # None in before + filled in after + parity, slides present, AI-tells (no em/en dash). Judge only git-tracked files; ignore __pycache__/.deepeval/.pytest_cache. List real problems; else SHIP." 2>&1 | tail -40
   (If codex missing/errors, do the audit yourself.) codex may re-flag an issue the repair already
   fixed - VERIFY each finding against the committed tree; if the committed file no longer has it, it
   is RESOLVED, do not fail on it.
2. AUDIT (over the committed tree): ${cont}  (exclude __pycache__/.deepeval/.pytest_cache)
   ${slidesOnly ? 'ONLY before/slides exists; no app/notebooks.' : `after/app = before + exactly this video's DoD delta; imports clean under ${VENV}. before notebook bare # None (committed source == "# None") + 4-beat + diagram per concept; after every # None filled + parity.`}
   AI-tells clean across module_3/${dir}; only card sub_folders built; no __pycache__ TRACKED (git ls-files).
Verdict PASS only if continuity holds AND the committed tree audits clean (codex SHIP, or findings
already-resolved/cosmetic when checked against committed files). Else FAIL with findings ACTUALLY
present in the committed tree now.
Return: video, verdict (PASS|FAIL), continuity_ok (bool), findings.`
}

const summary = []
let prevK = '6'  // resume: v1-v6 built+verified; v7 carries from v6's after/app
for (const v of VIDEOS) {
  phase('Build')
  const build = await agent(buildPrompt(v, prevK), { label: `build:m3-v${v.k}`, phase: 'Build', schema: BUILD_SCHEMA })

  // GATE 1 - DETERMINISTIC (must PASS before codex). Repair once on failure, re-run Gate 1.
  phase('Review')
  let gate1 = await agent(gate1Prompt(v, prevK), { label: `gate1:m3-v${v.k}`, phase: 'Review', schema: GATE1_SCHEMA })
  if (gate1 && gate1.verdict === 'FAIL') {
    log(`v${v.k} GATE 1 FAIL (deterministic): ${gate1.problems} -- repairing once`)
    await agent(buildPrompt(v, prevK, `GATE 1 deterministic problems (fix exactly these): ${gate1.problems}`), { label: `repair:m3-v${v.k}`, phase: 'Build', schema: BUILD_SCHEMA })
    gate1 = await agent(gate1Prompt(v, prevK), { label: `gate1-re:m3-v${v.k}`, phase: 'Review', schema: GATE1_SCHEMA })
  }
  if (!gate1 || gate1.verdict !== 'PASS') {
    summary.push({ video: v.k, built: !!(build && build.committed), gate1: gate1 ? gate1.verdict : 'NONE', verdict: 'GATE1_FAIL' })
    log(`STOPPING at v${v.k} (Gate 1 deterministic failed after repair: ${gate1 ? gate1.problems : 'no result'}).`)
    return { stoppedAt: v.k, gate1Problems: gate1 ? gate1.problems : null, summary }
  }

  // GATE 2 - CODEX adversarial (teaching narrative only; only runs because Gate 1 passed).
  let review = await agent(reviewPrompt(v, prevK), { label: `review:m3-v${v.k}`, phase: 'Review', schema: REVIEW_SCHEMA })
  if (review && review.verdict === 'FAIL') {
    log(`v${v.k} GATE 2 (codex) FAIL: ${review.findings} -- repairing once`)
    await agent(buildPrompt(v, prevK, review.findings), { label: `repair2:m3-v${v.k}`, phase: 'Build', schema: BUILD_SCHEMA })
    // re-run BOTH gates after a repair (a narrative fix could touch code)
    gate1 = await agent(gate1Prompt(v, prevK), { label: `gate1-re2:m3-v${v.k}`, phase: 'Review', schema: GATE1_SCHEMA })
    review = await agent(reviewPrompt(v, prevK), { label: `re-review:m3-v${v.k}`, phase: 'Review', schema: REVIEW_SCHEMA })
  }
  const ok = gate1 && gate1.verdict === 'PASS' && review && review.verdict === 'PASS'
  summary.push({ video: v.k, built: !!(build && build.committed), gate1: gate1 ? gate1.verdict : 'NONE', verdict: review ? review.verdict : 'NONE' })
  log(`v${v.k}: built=${!!(build && build.committed)} gate1=${gate1 ? gate1.verdict : 'NONE'} gate2=${review ? review.verdict : 'NONE'}`)
  if (!ok) { log(`STOPPING at v${v.k} (failed after repair).`); return { stoppedAt: v.k, summary } }
  prevK = v.k
}
return { done: true, total: VIDEOS.length, summary }
