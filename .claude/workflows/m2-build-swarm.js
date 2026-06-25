export const meta = {
  name: 'm2-build-swarm',
  description: 'Build the remaining 12 Module 2 course videos (slice before/after from the built reference app) in per-video worktrees',
  phases: [{ title: 'Build', detail: 'v1, v3-v12, epilogue: worktree up, /build-video, commit on wf branch' }],
}

// v2 already built + verified (shake-out). Remaining 12.
const VIDEOS = [
  { k: '1',  slug: 'what-makes-an-agent',   subs: 'slides' },
  { k: '3',  slug: 'web-search-tool',       subs: 'app, notebooks, slides' },
  { k: '4',  slug: 'multi-tool-routing',    subs: 'app, notebooks, slides' },
  { k: '5',  slug: 'langgraph-react-agent', subs: 'app, notebooks, slides' },
  { k: '6',  slug: 'litellm-provider-swap', subs: 'app, notebooks, slides' },
  { k: '7',  slug: 'mem0-memory',           subs: 'app, notebooks, slides' },
  { k: '8',  slug: 'small-tools',           subs: 'app, notebooks, slides' },
  { k: '9',  slug: 'guardrails',            subs: 'app, notebooks, slides' },
  { k: '10', slug: 'error-handling',        subs: 'app, notebooks, slides' },
  { k: '11', slug: 'observability',         subs: 'app, notebooks, slides' },
  { k: '12', slug: 'gradio-scorecard',      subs: 'app, notebooks, slides' },
  { k: 'epilogue', slug: 'bedrock-agent',   subs: 'app, notebooks, slides' },
]

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'
const VENV = '/Users/axelsirota/.venv/ai-global/bin/python3'

const SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['video', 'built_subfolders', 'committed', 'self_verify_pass', 'summary'],
  properties: {
    video: { type: 'string' },
    built_subfolders: { type: 'string' },
    committed: { type: 'boolean' },
    self_verify_pass: { type: 'boolean' },
    summary: { type: 'string' },
  },
}

function prompt(v) {
  const wt = `${REPO}/wf/module_2/video_${v.k}`
  const dirName = v.k === 'epilogue' ? 'epilogue' : `video_${v.k}`
  const slidesOnly = v.subs.trim() === 'slides'
  return `You are a BUILD agent for ONE MedAssist course video, alone in your own git worktree.

SETUP - create your worktree (HEAD-based) if it does not exist:
  bash ${REPO}/.claude/skills/workflow-execute/scripts/worktree.sh up video_${v.k} module_2
Then work ONLY inside ${wt} with absolute paths; use git -C ${wt} for git.

SAFETY (non-negotiable): CREATE and COMMIT only. NEVER delete outside your own build output (no rm -rf
of anything you did not just create). Do NOT push. Do NOT merge. Commit on branch wf/module_2/video_${v.k} only.

WHAT TO BUILD: Module 2, video ${v.k}, slug "${v.slug}". sub_folders: [${v.subs}]. Build ONLY these.
Course folder: module_2/${dirName}/

READ FIRST (inside the worktree):
- ${wt}/plans/module2/video_${v.k}.md  -- THE RESEARCH PLAN (cell-by-cell notebook, slides outline, App Delta, diagram index). Follow it exactly.
- ${wt}/plans/module_2/transitions/video_${v.k}.md  -- your transition (scope, app_artifact in/out, self-verify).
- ${wt}/reference_app/module2/  -- the BUILT reference app (single source of truth for app code).
- ${wt}/reference_app/module1/  -- finished Module 1 app.
- ${wt}/.claude/commands/build-video.md  -- the build-video contract. Follow it (4-beat arc, bare # None teaching cells, runnable setup cells, before/after notebook cell-for-cell parity, AI-tells clean).
- ${wt}/CLAUDE.md  -- the artifact model.

THE SLICE MODEL (build-then-slice; the built reference app is the source of truth, NEVER re-invent code):
${slidesOnly
  ? `- This video is SLIDES-ONLY (NO APP DELTA). Build ONLY module_2/${dirName}/before/slides/ (the HTML concept deck from the plan's Slides Outline). Do NOT build app or notebooks. before/app == after/app == the inherited app, so create NO app folders.`
  : `- module_2/${dirName}/before/app/ = the reference app state AFTER the PRIOR video's deltas (a FULL runnable copy). Read this video's plan App Delta: it lists exactly what before/app already contains. Slice that state from reference_app/module2 (cp -R the medassist package + pyproject + requirements + .env.example + README + tests), then REMOVE the files this video ADDS (so before/app is the prior state). If unsure of the prior state, the plan's "What before/app already contains" section is authoritative.
- module_2/${dirName}/after/app/ = before/app PLUS exactly this video's delta, taken from reference_app/module2/medassist/ by exact file/symbol name (the plan's "What after/app must add"). A FULL runnable copy.
- Do NOT include later-video code than this video introduces. Match the plan's App Delta precisely.
- NOTEBOOKS: build module_2/${dirName}/before/notebooks/${v.slug.replace(/-/g,'_')}.ipynb (teaching cells bare # None, setup cells runnable, markdown lead-in + HTML-comment narration cue per # None, 4-beat arc per concept, diagram placeholder per concept) AND after/notebooks/<same>.ipynb (every # None filled + runnable, cell-for-cell identical to before). Follow the plan's cell-by-cell content and ~/.claude/NOTEBOOK_EDIT_PROTOCOL.md if present.
- SLIDES: build module_2/${dirName}/before/slides/ (HTML deck from the plan; no # None; before-side only).`}
- DIAGRAMS: fill the plan's <!-- DIAGRAM --> placeholders as Mermaid .mmd under plans/module2/video_${v.k}/diagrams/.

PYTHON: for any import/smoke check use ${VENV} (Python 3.12; do NOT use system python3, which is 3.14
and lacks the deps). Do NOT make live API calls (import/smoke only, no keys).

DO NOT COMMIT __pycache__ or .pyc. Before committing:
  find ${wt}/module_2/${dirName} -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null

SELF-VERIFY before reporting (all must hold):
${slidesOnly
  ? `1. ONLY before/slides built; no app, no notebooks, no after/ for slides. 2. AI-tells clean (plain ASCII). 3. slides reflect the plan's outline (problem-first, diagram-first).`
  : `1. before/app full runnable copy = prior-video state; after/app = before/app + this video's delta only (by exact name). 2. ${VENV} import smoke of after/app medassist is clean. 3. before/app matches the plan's "before/app already contains" list. 4. before notebook: every teaching cell bare # None, setup runnable, 4-beat arc, diagram placeholder per concept, lead-in + cue per # None. 5. after notebook: every # None filled + runnable; before/after cell-for-cell identical. 6. AI-tells clean. 7. ONLY the listed sub_folders built; no __pycache__ committed.`}

COMMIT on the wf branch:
  find ${wt}/module_2/${dirName} -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null
  git -C ${wt} add module_2/${dirName} plans/module2/video_${v.k}/diagrams 2>/dev/null
  git -C ${wt} commit -m "build(m2 v${v.k}): ${v.slug} ${slidesOnly ? 'slides' : 'before/after app + notebook + slides'}"

Return the structured result: video, built_subfolders, committed (bool), self_verify_pass (bool), one-line summary.`
}

phase('Build')

// Batches of 3 to avoid the API-overload failures seen when firing many agents at once.
const BATCH = 3
const all = []
for (let i = 0; i < VIDEOS.length; i += BATCH) {
  const batch = VIDEOS.slice(i, i + BATCH)
  log(`batch ${i / BATCH + 1}: ${batch.map((v) => 'v' + v.k).join(', ')}`)
  const res = await parallel(
    batch.map((v) => () =>
      agent(prompt(v), { label: `build:m2-v${v.k}`, phase: 'Build', schema: SCHEMA })
    )
  )
  all.push(...res)
}

const ok = all.filter(Boolean)
log(`build agents returned: ${ok.length}/${VIDEOS.length}`)
return {
  total: VIDEOS.length,
  returned: ok.length,
  committed: ok.filter((r) => r.committed).length,
  verified: ok.filter((r) => r.self_verify_pass).length,
  results: ok,
}
