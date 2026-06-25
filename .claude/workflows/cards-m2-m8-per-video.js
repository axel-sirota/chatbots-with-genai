export const meta = {
  name: 'cards-m2-m8-per-video',
  description: 'Emit one task CARD + one TRANSITION per VIDEO for modules 2,3,4,5,6,6.5,7,8 (72 videos). ONE Opus subagent per video (batches of 5), each reading the video research plan + the BUILT reference_app/module<N>/medassist code to extract the EXACT app_artifact_in/out symbols, then commit the card+transition on its own wf branch. Disjoint paths per video => conflict-free.',
  phases: [{ title: 'Cards', detail: 'per video: read plan + reference app, extract exact in/out symbols, write card + transition, commit' }],
}

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'

// Per-module: dir-suffix (matches reference_app/module<suffix> and plans/module<suffix>) and the
// ordered video keys (continuity-chain order). epilogue is the last unit of any module that has one.
const MODULES = [
  { m: '2',   refdir: 'module2',   videos: ['1','2','3','4','5','6','7','8','9','10','11','12','epilogue'] },
  { m: '3',   refdir: 'module3',   videos: ['1','2','3','4','5','6','7','8','9','epilogue'] },
  { m: '4',   refdir: 'module4',   videos: ['1','2','3','4','5','6','7','8','9','10','11','12','epilogue'] },
  { m: '5',   refdir: 'module5',   videos: ['1','2','3','4','5','6','7','8','9','10','11','epilogue'] },
  { m: '6',   refdir: 'module6',   videos: ['1','2','3','4','5','6','7','8','9','10','epilogue'] },
  { m: '6_5', refdir: 'module6_5', videos: ['1','2'] },
  { m: '7',   refdir: 'module7',   videos: ['1','2','3','4','5','6','7','8','epilogue'] },
  { m: '8',   refdir: 'module8',   videos: ['1','2','3','4','5','6','7','8','9','10','11','epilogue'] },
]

// Flatten to one work-item per video (72 total).
const ITEMS = []
for (const mod of MODULES) {
  for (const v of mod.videos) ITEMS.push({ m: mod.m, refdir: mod.refdir, v })
}

const SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['module', 'video', 'card_path', 'transition_path', 'committed', 'app_artifact_in', 'app_artifact_out', 'sub_folders', 'summary'],
  properties: {
    module: { type: 'string' }, video: { type: 'string' },
    card_path: { type: 'string' }, transition_path: { type: 'string' },
    committed: { type: 'boolean' },
    app_artifact_in: { type: 'string', description: 'comma-separated exact symbols carried in' },
    app_artifact_out: { type: 'string', description: 'comma-separated exact symbols produced out' },
    sub_folders: { type: 'string', description: 'e.g. "app, notebooks, slides" or "slides"' },
    summary: { type: 'string' },
  },
}

function videoDir(v) { return v === 'epilogue' ? 'epilogue' : `video_${v}` }
function planFile(v) { return v === 'epilogue' ? 'video_epilogue.md' : `video_${v}.md` }
function cardFile(v) { return v === 'epilogue' ? 'video_epilogue.card.yaml' : `video_${v}.card.yaml` }
function vidId(m, v) { return v === 'epilogue' ? `m${m}-epilogue` : `m${m}-v${v}` }

function prompt(it) {
  const { m, refdir, v } = it
  const wt = `${REPO}/wf/module_${m}/${videoDir(v)}`
  const vdir = videoDir(v)
  const id = vidId(m, v)
  const moduleUnder = m === '6_5' ? '6_5' : m   // path uses module<m> exactly as the refdir suffix
  const plan = `plans/module${moduleUnder}/${planFile(v)}`
  return `You are a CARD-EMISSION agent for ONE MedAssist course video. Module ${m}, video "${v}".

Your ONLY job: emit ONE task card and ONE transition prompt for this video, with the EXACT
app_artifact_in / app_artifact_out symbol sets, then commit them on your wf branch. You do NOT build
app code, notebooks, or slides. You write exactly two files (a .card.yaml and a transition .md).

SETUP - create your isolated HEAD-based worktree (worktree.sh now branches from main, resolves ROOT to
the main repo; use the repo-root path exactly):
  bash ${REPO}/.claude/skills/workflow-execute/scripts/worktree.sh up ${vdir} module_${m}
Then operate with git -C ${wt} and absolute paths under ${wt}/. If the worktree resolves anywhere other
than ${wt}, STOP and report (do not create nested worktrees).

SAFETY: CREATE + COMMIT only. NEVER delete (no rm). Work ONLY inside ${wt}. Do NOT push, do NOT merge.

GROUND TRUTH (read all four, in ${wt}):
1. ${wt}/${plan}
   - THE PRIMARY SOURCE. Its "App artifact" bullet states "carried IN = ..." and "Produced OUT = ..."
     with the exact symbols in backticks. Its header line states "sub_folders: [...]".
2. ${wt}/reference_app/${refdir}/medassist/  (the BUILT app - the real code; VERIFY every OUT symbol
   actually exists here. The built app is ground truth: if the plan names a symbol the code does not
   have, trust the CODE and report the discrepancy in your summary.)
3. ${wt}/reference_app/${refdir}/plans/DEFINITION_OF_DONE_${refdir}.md
   - the by-video summary table (the slug + title + files/functions for video ${v}) and this video's
     V-rows (the exact files/symbols it adds).
4. ${wt}/plans/module1/tasks/video_1.card.yaml and .../video_2.card.yaml + a transition under
   ${wt}/plans/module1/transitions/ - the EXACT card + transition shape to match (frozen schema).

EXTRACT THE EXACT ARTIFACTS:
- app_artifact_out = the exact public symbols the medassist package exposes AFTER videos 1..${v}
  (this video's "Produced OUT" set from the plan, VERIFIED present in reference_app/${refdir}/medassist/).
  Use bare symbol names as in the M1 cards (e.g. build_agent, run_loop, SYSTEM_PROMPT, web_search),
  not file paths. A slides-only / NO-APP-DELTA video produces OUT == its IN (identical; no delta).
- app_artifact_in = the plan's "carried IN" set = the prior video's OUT. For the FIRST video of the
  module, IN = the inherited symbols from the prior module (the plan states them; for a slides-only
  opener IN == OUT == the finished prior-module symbol set). Keep spelling IDENTICAL to how the prior
  video states its OUT so the continuity chain app_artifact_in[K] == app_artifact_out[K-1] holds.
- sub_folders = from the plan header (e.g. [app, notebooks, slides]; slides-only => [slides];
  pure app-wiring => [app]).

WRITE THE CARD at ${wt}/plans/module${moduleUnder}/tasks/${cardFile(v)} using EXACTLY this frozen flat
schema (field order exact, no extra fields; lists inline in [brackets]):
  id: ${id}
  title: "Video ${v}: <Title from the DoD summary table>"     (for epilogue: "Epilogue: <Title>")
  type: video
  module: ${m === '6_5' ? '6.5' : m}
  video: ${v}
  slug: <slug from the DoD summary table / plan header>
  research_plan: ${plan}
  build_command: "/build-video ${v}"
  files_owned:
    - module_${m}/${vdir}/before/
    - module_${m}/${vdir}/after/
    - plans/module${moduleUnder}/${vdir}/diagrams/
  app_artifact_in: [<exact symbols, comma-separated, or empty []>]
  app_artifact_out: [<exact symbols, comma-separated, or empty []>]
  sub_folders: [<from plan header>]

WRITE THE TRANSITION at ${wt}/plans/module${moduleUnder}/transitions/${planFile(v)} - the self-contained
build brief: video id/slug/title, research_plan path, app_artifact IN (by exact name) and OUT, the
sub_folders that exist, the instruction "run /build-video ${v} in BLANKET-GO mode", the files it owns
(only those three paths), and the self-verify (before/app == prior after/app byte-for-byte; after/app
runs; Beat-4 references app_artifact_in by exact name; AI-tells clean). Match the shape of the M1
transition you read.

PLAIN ASCII ONLY in both files (no em/en dash, no Unicode x, no bare --- separators in prose).

COMMIT on your wf branch ONLY:
  git -C ${wt} add plans/module${moduleUnder}/tasks/${cardFile(v)} plans/module${moduleUnder}/transitions/${planFile(v)}
  git -C ${wt} commit -m "cards(m${m} ${v}): task card + transition (exact app_artifact in/out)"

You MUST end by calling the StructuredOutput tool with: module, video, card_path, transition_path,
committed (bool), app_artifact_in (comma-separated), app_artifact_out (comma-separated), sub_folders,
and a one-line summary (note any plan-vs-code discrepancy you found).`
}

phase('Cards')
const BATCH = 5
const all = []
for (let i = 0; i < ITEMS.length; i += BATCH) {
  const batch = ITEMS.slice(i, i + BATCH)
  log(`batch ${i / BATCH + 1}: ${batch.map((it) => `m${it.m}-${it.v}`).join(', ')}`)
  const res = await parallel(
    batch.map((it) => () => agent(prompt(it), { label: `card:m${it.m}-${it.v}`, phase: 'Cards', schema: SCHEMA }))
  )
  all.push(...res)
}
const ok = all.filter(Boolean)
log(`cards returned: ${ok.length}/${ITEMS.length}`)
return {
  total: ITEMS.length,
  returned: ok.length,
  committed: ok.filter((r) => r.committed).length,
  results: ok.map((r) => ({ id: `m${r.module}-${r.video}`, in: r.app_artifact_in, out: r.app_artifact_out, sub: r.sub_folders, committed: r.committed })),
}
