export const meta = {
  name: 'm2-build-sequential',
  description: 'Build all Module 2 course videos SEQUENTIALLY (one at a time): build -> codex review+audit -> next. before/app[K] carried forward from after/app[K-1] byte-for-byte.',
  phases: [
    { title: 'Build', detail: 'per video: slice before/after app + notebook + slides from card/DoD/research/reference app' },
    { title: 'Review', detail: 'per video: GATE 1 deterministic slice_gate.py (checkpoint==/delta-scope/continuity/tests) MUST pass, then GATE 2 codex adversarial narrative' },
  ],
}

// All 13 videos IN ORDER. v1 slides-only (no app delta). Build is strictly sequential.
// v1-v12 built + verified. Only the epilogue remains. prevK seeded to '12' below.
const VIDEOS = [
  { k: 'epilogue', slug: 'bedrock-agent',   subs: 'app, notebooks, slides', appDelta: true },
]

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'
const VENV = '/Users/axelsirota/.venv/ai-global/bin/python3'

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

const REVIEW_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['video', 'verdict', 'continuity_ok', 'findings'],
  properties: {
    video: { type: 'string' },
    verdict: { type: 'string', enum: ['PASS', 'FAIL'] },
    continuity_ok: { type: 'boolean', description: 'before/app[K] == after/app[K-1] byte-for-byte' },
    findings: { type: 'string', description: 'what must be fixed if FAIL; empty if PASS' },
  },
}

const GATE1_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['video', 'verdict', 'problems', 'soft_notes'],
  properties: { video: { type: 'string' }, verdict: { type: 'string', enum: ['PASS', 'FAIL'] }, problems: { type: 'string' }, soft_notes: { type: 'string' } },
}
const GATE = `${REPO}/.claude/skills/workflow-execute/scripts/slice_gate.py`

function dirName(k) { return k === 'epilogue' ? 'epilogue' : `video_${k}` }
function priorDirName(prevK) { return prevK === 'epilogue' ? 'epilogue' : `video_${prevK}` }

// GATE 1 - DETERMINISTIC. M2 builds in-place in REPO, so course-dir == REPO.
function gate1Prompt(v, prevK) {
  return `You are GATE 1 (the DETERMINISTIC quality gate) for Module 2 video ${v.k} (${v.slug}).
You do NOT judge by reading - you RUN the deterministic checker and report exactly what it prints.
The codex review (Gate 2) runs only if you PASS.

STEP A - extract the DoD video-${v.k} declared delta (the scope source of truth). Read:
  ${REPO}/reference_app/module2/plans/DEFINITION_OF_DONE_module2.md
Find the video-${v.k} section. Collect DECLARED FILES (every medassist/... + tests/... file this
video ADDS or CHANGES) and DECLARED SYMBOLS (every function/class/method it names: app_artifact_out
+ V-row symbols). Comma-join each (no spaces, e.g. "a.py,b.py").

STEP B - run the checker (module venv python, absolute paths):
  ${VENV} ${GATE} ${REPO} 2 ${v.k} ${prevK} --course-dir ${REPO} --venv ${VENV} \\
    --declared-files "<files>" --declared-symbols "<symbols>"${v.k === 'epilogue' ? ' --last' : ''}
It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
and exits 0 (pass) or 2 (fail). Capture the full JSON.

VERDICT: PASS iff the printed "problems" array is EMPTY (exit 0). Otherwise FAIL.
Return: video, verdict, problems (JSON problems joined by " | ", or ""), soft_notes (joined).`
}

function buildPrompt(v, prevK, repairFindings) {
  const dir = dirName(v.k)
  const slidesOnly = !v.appDelta
  // carry-forward source: the prior video's after/app (already built this run), or M1 for v2, or none for v1
  let carry
  if (v.k === '1') {
    carry = `This video is SLIDES-ONLY (NO APP DELTA). Do NOT build any app folder. before/app == after/app == the inherited Module 1 app conceptually, but you create NO app files this video.`
  } else if (v.k === '2') {
    carry = `before/app[v2] = the FINISHED Module 1 app, carried forward byte-for-byte. Copy it:
  cp -R ${REPO}/reference_app/module1/medassist  ${REPO}/module_2/video_2/before/app/medassist
  cp ${REPO}/reference_app/module1/{pyproject.toml,requirements.txt,.env.example,README.md} ${REPO}/module_2/video_2/before/app/
  cp -R ${REPO}/reference_app/module1/tests ${REPO}/module_2/video_2/before/app/tests
(do NOT copy .venv or __pycache__).`
  } else {
    const pdir = priorDirName(prevK)
    carry = `before/app[${v.k}] = after/app of the PRIOR video, carried forward BYTE-FOR-BYTE. Copy it:
  cp -R ${REPO}/module_2/${pdir}/after/app/.  ${REPO}/module_2/${dir}/before/app/
(this is the sequential carry - the prior after/app already exists this run; do NOT reconstruct it,
do NOT copy __pycache__. Use: cp -R then delete any __pycache__.)`
  }

  const appBuild = slidesOnly ? '' : `
APP (slice from the reference app, the source of truth):
- ${carry}
- after/app[${v.k}] = before/app[${v.k}] PLUS exactly this video's delta. The delta files come from
  ${REPO}/reference_app/module2/medassist/ at this video's state. The research plan's "App Delta"
  section names exactly which files/symbols this video ADDS or CHANGES. Apply ONLY that delta:
  cp -R ${REPO}/module_2/${dir}/before/app/.  ${REPO}/module_2/${dir}/after/app/   then add/modify the delta files.
- Take delta file CONTENT verbatim from reference_app/module2 (do not hand-write app code). If a
  delta file is the LATER form in reference_app (e.g. loop.py has tools that arrive in a later video),
  slice it back to THIS video's form per the research plan's App Delta description.
- after/app must import clean under ${VENV} (no live calls).`

  const nbBuild = slidesOnly ? '' : `
NOTEBOOKS (from the research plan's cell-by-cell content):
- module_2/${dir}/before/notebooks/${v.slug.replace(/-/g, '_')}.ipynb : teaching code cells are bare
  \`# None\`; setup cells runnable; each # None preceded by a markdown lead-in + an HTML-comment
  on-camera narration cue; 4-beat arc per concept; a diagram placeholder per concept.
- module_2/${dir}/after/notebooks/<same>.ipynb : every # None filled with the plan's AFTER-fill code,
  runnable; cell-for-cell identical to before (same count, types, order, markdown).`

  const slidesBuild = `
SLIDES: module_2/${dir}/before/slides/ : the HTML concept deck from the research plan's Slides
Outline (problem-first, diagram-first; no # None; before-side only).`

  return `You are the BUILD step for ONE MedAssist course video in a SEQUENTIAL build. Module 2, video
${v.k} (slug: ${v.slug}). You build directly in the main working tree at ${REPO} on branch
build/module-2 (NO worktree - the build is sequential, one tree).
${repairFindings ? `\nThis is a REPAIR pass. The codex review FAILED with these findings - fix them:\n${repairFindings}\n` : ''}
SAFETY: create + edit your video's files only; commit; never delete outside module_2/${dir}; no push.

THE FOUR GROUNDING INPUTS (read first):
1. CARD: ${REPO}/plans/module_2/tasks/video_${v.k}.card.yaml (sub_folders, app_artifact in/out)
2. DoD: ${REPO}/reference_app/module2/plans/DEFINITION_OF_DONE_module2.md (video ${v.k} section + V-rows)
3. RESEARCH: ${REPO}/plans/module2/video_${v.k}.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. REFERENCE APP: ${REPO}/reference_app/module2/ (built app = app-code source of truth) and
   ${REPO}/reference_app/module1/ (finished prior module = v2's before/app base)

BUILD video ${v.k}. sub_folders to build: [${v.subs}]. Build ONLY these. Course dir: module_2/${dir}/
${appBuild}${nbBuild}${slidesBuild}

DIAGRAMS: fill the research plan's <!-- DIAGRAM --> placeholders as Mermaid .mmd under
plans/module2/video_${v.k}/diagrams/.

RULES: plain ASCII, zero AI-tells (no em/en dash, no Unicode x, no bare --- in prose). Use ${VENV}
(Python 3.12) for any import smoke; NO live API calls. Never commit __pycache__:
  find ${REPO}/module_2/${dir} -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null

COMMIT on build/module-2:
  find ${REPO}/module_2/${dir} -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null
  git -C ${REPO} add module_2/${dir} plans/module2/video_${v.k}/diagrams 2>/dev/null
  git -C ${REPO} commit -m "build(m2 v${v.k}): ${v.slug}"

Return: video, built_subfolders, committed (bool), one-line summary.`
}

function reviewPrompt(v, prevK) {
  const dir = dirName(v.k)
  const slidesOnly = !v.appDelta
  const continuityCheck = (v.k === '1' || v.k === '2')
    ? (v.k === '2'
       ? `Continuity: module_2/video_2/before/app/medassist must equal reference_app/module1/medassist byte-for-byte (ignore __pycache__).`
       : `Continuity: v1 is slides-only, no app to check.`)
    : `Continuity (THE KEY INVARIANT): module_2/${dir}/before/app must equal module_2/${priorDirName(prevK)}/after/app byte-for-byte (ignore __pycache__). Run:
  diff -rq --exclude=__pycache__ ${REPO}/module_2/${priorDirName(prevK)}/after/app ${REPO}/module_2/${dir}/before/app`

  return `You are the REVIEW + AUDIT step for ONE MedAssist course video in a sequential build. Module 2,
video ${v.k} (${v.slug}), built on branch build/module-2 at ${REPO}/module_2/${dir}/.

Run an adversarial review using the codex CLI, then audit the continuity + course invariants. Do NOT
fix anything; just judge and report.

CRITICAL - JUDGE THE COMMITTED TREE, NOT DISK (this is a resumable/repair-aware review):
- FIRST refresh your view of the actual committed state. The build step (and any repair) has ALREADY
  committed; you must judge the LATEST commit, never a stale working copy:
    cd ${REPO} && git -C ${REPO} log --oneline -3 -- module_2/${dir}
- Check ONLY git-TRACKED files: git -C ${REPO} ls-files module_2/${dir}. Runtime artifacts that are
  NOT tracked are NEVER defects: __pycache__/, *.pyc, .deepeval/, .pytest_cache/, .ipynb_checkpoints/.
  Confirm with git ls-files (tracked?) and git check-ignore; do NOT flag a dir that merely appears on
  disk after an import/pytest smoke. Use --exclude=__pycache__ --exclude=.deepeval
  --exclude=.pytest_cache --exclude=.ipynb_checkpoints on every diff.
- For notebooks, judge the COMMITTED notebook (git show HEAD:<path> or re-read the file now), because a
  repair may have just rewritten the teaching cells; a teaching cell is correct iff its committed
  source is EXACTLY "# None" (strip whitespace) - do not judge a cached earlier version.

1. CODEX REVIEW: run the repo's codex adversarial review over the CURRENT committed video. Invoke:
     cd ${REPO} && codex exec --model gpt-5.5 -C ${REPO} "Adversarially review module_2/${dir} for the MedAssist course video '${v.slug}'. Check: app slices correct, notebook 4-beat arc + bare # None in before + filled in after + cell-for-cell parity, slides present, AI-tells (no em/en dash). Judge only git-tracked files; ignore __pycache__/.deepeval/.pytest_cache runtime artifacts. List every real problem; if none, say SHIP." 2>&1 | tail -40
   (If the codex binary is missing or errors, note it and do the audit yourself as a strong reviewer.)
   IMPORTANT: codex may re-flag an issue the repair already fixed (it sometimes reads stale context).
   Before counting any codex finding as a defect, VERIFY it against the committed tree yourself; if the
   committed file no longer has the issue, the finding is RESOLVED - do not fail on it.

2. AUDIT these invariants yourself (authoritative, over the committed tree):
   - ${continuityCheck}
   ${slidesOnly ? '- ONLY before/slides exists for this video; no app, no notebooks, no after/slides.' : `- after/app = before/app + exactly this video's delta (per the research plan App Delta); after/app imports clean under ${VENV}.
   - before notebook: teaching cells bare # None (committed source == "# None"), setup runnable, 4-beat arc, diagram placeholder per concept, lead-in + cue per # None.
   - after notebook: every # None filled + runnable; before/after cell-for-cell identical.`}
   - AI-tells clean across module_2/${dir} (grep tracked files for em dash, en dash, Unicode multiplication).
   - ONLY the card's sub_folders [${v.subs}] built; no __pycache__ TRACKED in git (git ls-files).

Verdict PASS only if continuity holds AND the audit of the COMMITTED tree is clean (codex SHIP, or its
findings are all already-resolved/cosmetic when checked against the committed files). Otherwise FAIL
with specific, actionable findings that are ACTUALLY present in the committed tree right now.

Return: video, verdict (PASS|FAIL), continuity_ok (bool), findings (what to fix if FAIL; empty if PASS).`
}

// ---- SEQUENTIAL DRIVER ----
const summary = []
let prevK = '12'  // resume: v1-v12 built+verified; epilogue carries from v12's after/app
for (const v of VIDEOS) {
  phase('Build')
  let build = await agent(buildPrompt(v, prevK), { label: `build:m2-v${v.k}`, phase: 'Build', schema: BUILD_SCHEMA })

  // GATE 1 - DETERMINISTIC (must PASS before codex). Repair once, re-run Gate 1.
  phase('Review')
  let gate1 = await agent(gate1Prompt(v, prevK), { label: `gate1:m2-v${v.k}`, phase: 'Review', schema: GATE1_SCHEMA })
  if (gate1 && gate1.verdict === 'FAIL') {
    log(`v${v.k} GATE 1 FAIL (deterministic): ${gate1.problems} -- repairing once`)
    await agent(buildPrompt(v, prevK, `GATE 1 deterministic problems (fix exactly these): ${gate1.problems}`), { label: `repair:m2-v${v.k}`, phase: 'Build', schema: BUILD_SCHEMA })
    gate1 = await agent(gate1Prompt(v, prevK), { label: `gate1-re:m2-v${v.k}`, phase: 'Review', schema: GATE1_SCHEMA })
  }
  if (!gate1 || gate1.verdict !== 'PASS') {
    summary.push({ video: v.k, built: !!(build && build.committed), gate1: gate1 ? gate1.verdict : 'NONE', verdict: 'GATE1_FAIL' })
    log(`STOPPING at v${v.k} (Gate 1 deterministic failed after repair: ${gate1 ? gate1.problems : 'no result'}).`)
    return { stoppedAt: v.k, gate1Problems: gate1 ? gate1.problems : null, summary }
  }

  // GATE 2 - CODEX adversarial (teaching narrative only; runs because Gate 1 passed).
  let review = await agent(reviewPrompt(v, prevK), { label: `review:m2-v${v.k}`, phase: 'Review', schema: REVIEW_SCHEMA })
  if (review && review.verdict === 'FAIL') {
    log(`v${v.k} GATE 2 (codex) FAILED: ${review.findings} -- repairing once`)
    await agent(buildPrompt(v, prevK, review.findings), { label: `repair2:m2-v${v.k}`, phase: 'Build', schema: BUILD_SCHEMA })
    // re-run BOTH gates after a repair (a fix could touch code)
    gate1 = await agent(gate1Prompt(v, prevK), { label: `gate1-re2:m2-v${v.k}`, phase: 'Review', schema: GATE1_SCHEMA })
    review = await agent(reviewPrompt(v, prevK), { label: `re-review:m2-v${v.k}`, phase: 'Review', schema: REVIEW_SCHEMA })
  }

  const ok = gate1 && gate1.verdict === 'PASS' && review && review.verdict === 'PASS'
  summary.push({ video: v.k, built: !!(build && build.committed), gate1: gate1 ? gate1.verdict : 'NONE', verdict: review ? review.verdict : 'NONE', continuity: !!(review && review.continuity_ok) })
  log(`v${v.k}: built=${!!(build && build.committed)} gate1=${gate1 ? gate1.verdict : 'NONE'} gate2=${review ? review.verdict : 'NONE'}`)

  if (!ok) {
    log(`STOPPING: v${v.k} did not pass both gates after repair. Sequential chain cannot continue safely.`)
    return { stoppedAt: v.k, summary }
  }
  prevK = v.k
}

// FINAL DoD-INCREMENT RECONCILE (mandatory end-of-run gate): for every adjacent pair, the app diff
// (video K vs K-1) must equal EXACTLY the increment the DoD declares for video K, and the last
// after/app must equal the built reference_app/module2.
phase('Review')
const reconcilePrompt = `You are the FINAL module-level reconcile for the Module 2 sequential build on
branch build/module-2 at ${REPO}. Every video v1..v12 + epilogue is built and committed under
module_2/. Your job: prove the sequential course slices reproduce, increment by increment, EXACTLY the
DoD we built the reference app against.

For EVERY adjacent app-delta pair (v2..v12, epilogue), run:
  diff -rq --exclude=__pycache__ ${REPO}/module_2/<prevdir>/after/app ${REPO}/module_2/<dir>/after/app
and confirm the added/changed files equal EXACTLY the increment the video-K section of
${REPO}/reference_app/module2/plans/DEFINITION_OF_DONE_module2.md declares ("What after/app must add"
/ V-rows) - no leakage from a later video, nothing missing. (dir = video_<K> or epilogue; the first
app-delta pair is v2 vs the finished Module 1 app at ${REPO}/reference_app/module1.)
Also confirm: module_2/epilogue/after/app (or video_12/after/app for the non-Bedrock state) matches
the built ${REPO}/reference_app/module2 app, and before/app[K] == after/app[K-1] byte-for-byte for all K.

Use codex if available:
  cd ${REPO} && codex exec --model gpt-5.5 -C ${REPO} "Reconcile Module 2 course slices vs the DoD increments: for each video, does after/app[K] minus after/app[K-1] equal exactly the DoD's declared video-K app delta? List any leakage or omission." 2>&1 | tail -40

Return: verdict PASS only if every K-vs-(K-1) diff equals its DoD increment AND the final after/app
matches the reference app; else FAIL with the specific mismatches.`

const reconcile = await agent(reconcilePrompt, { label: 'reconcile:m2-dod-increments', phase: 'Review', schema: REVIEW_SCHEMA })
log(`final DoD-increment reconcile: ${reconcile ? reconcile.verdict : 'NONE'}`)

return { done: true, total: VIDEOS.length, summary, reconcile: reconcile || null }
