export const meta = {
  name: 'cards-sequential-batch3',
  description: 'Author before/after task CARDS + TRANSITIONS for every video of modules 2,3,4,5,6,6.5,7,8, MODULE-SEQUENTIAL (M2 fully done before M3, etc.), BATCHES OF 3 within each module. Each card is authored by ONE Opus agent (judgment, not deterministic) that reads the video research plan + the BUILT reference_app/module<N>/medassist code and emits the EXACT app_artifact_in/out so /build-video later has a precise, drift-proof contract. Agents write straight to plans/module<N>/{tasks,transitions}/ on main (NO worktrees); the orchestrator commits per batch so a session death loses at most one in-flight batch of 3.',
  phases: [
    { title: 'M2', detail: 'author M2 cards in batches of 3' },
    { title: 'M3', detail: 'author M3 cards in batches of 3' },
    { title: 'M4', detail: 'author M4 cards in batches of 3' },
    { title: 'M5', detail: 'author M5 cards in batches of 3' },
    { title: 'M6', detail: 'author M6 cards in batches of 3' },
    { title: 'M6.5', detail: 'author M6.5 cards in batches of 3' },
    { title: 'M7', detail: 'author M7 cards in batches of 3' },
    { title: 'M8', detail: 'author M8 cards in batches of 3' },
  ],
}

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'

// Module-sequential order. refdir = reference_app/<refdir> + plans/<refdir> dir-suffix.
// videos = ordered video keys (continuity-chain order); epilogue is the last unit where present.
const MODULES = [
  { m: '2',   phase: 'M2',   refdir: 'module2',   videos: ['1','2','3','4','5','6','7','8','9','10','11','12','epilogue'] },
  { m: '3',   phase: 'M3',   refdir: 'module3',   videos: ['1','2','3','4','5','6','7','8','9','epilogue'] },
  { m: '4',   phase: 'M4',   refdir: 'module4',   videos: ['1','2','3','4','5','6','7','8','9','10','11','12','epilogue'] },
  { m: '5',   phase: 'M5',   refdir: 'module5',   videos: ['1','2','3','4','5','6','7','8','9','10','11','epilogue'] },
  { m: '6',   phase: 'M6',   refdir: 'module6',   videos: ['1','2','3','4','5','6','7','8','9','10','epilogue'] },
  { m: '6_5', phase: 'M6.5', refdir: 'module6_5', videos: ['1','2'] },
  { m: '7',   phase: 'M7',   refdir: 'module7',   videos: ['1','2','3','4','5','6','7','8','epilogue'] },
  { m: '8',   phase: 'M8',   refdir: 'module8',   videos: ['1','2','3','4','5','6','7','8','9','10','11','epilogue'] },
]

const SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['module', 'video', 'card_path', 'transition_path', 'written', 'app_artifact_in', 'app_artifact_out', 'sub_folders', 'summary'],
  properties: {
    module: { type: 'string' }, video: { type: 'string' },
    card_path: { type: 'string' }, transition_path: { type: 'string' },
    written: { type: 'boolean' },
    app_artifact_in: { type: 'string' }, app_artifact_out: { type: 'string' },
    sub_folders: { type: 'string' },
    summary: { type: 'string' },
  },
}

function vdir(v) { return v === 'epilogue' ? 'epilogue' : `video_${v}` }
function planFile(v) { return v === 'epilogue' ? 'video_epilogue.md' : `video_${v}.md` }
function cardFile(v) { return v === 'epilogue' ? 'video_epilogue.card.yaml' : `video_${v}.card.yaml` }
function vid(m, v) { return v === 'epilogue' ? `m${m}-epilogue` : `m${m}-v${v}` }

function prompt(mod, v) {
  const { m, refdir } = mod
  const id = vid(m, v)
  const dir = vdir(v)
  const moduleN = m  // plans/module<m> and module_<m> use the suffix as-is (6_5 stays 6_5)
  const plan = `plans/module${moduleN}/${planFile(v)}`
  return `You are a CARD-AUTHORING agent for ONE MedAssist course video: module ${m}, video "${v}".
You exercise JUDGMENT (you are not a deterministic script). Your card is the anti-drift contract: it
tells /build-video later EXACTLY what before/after to build so it DOES NOT DRIFT from the reference app.

You write exactly TWO files, directly under ${REPO} on the current branch (NO worktree, NO git, NO commit -
the orchestrator commits). Do NOT touch any other path. Do NOT run /build-video. Do NOT build app code.

READ (all four, judgment comes from cross-reading them):
1. ${REPO}/${plan}
   - THE RESEARCH PLAN (verified). Its "App artifact" bullet states "carried IN = ..." and "Produced OUT
     = ..." with exact backtick symbols; its header states "sub_folders: [...]". This is your primary source.
2. ${REPO}/reference_app/${refdir}/medassist/
   - THE BUILT APP (ground truth). VERIFY every OUT symbol actually exists in this code. If the plan names
     a symbol the code lacks, trust the CODE and note the discrepancy in your summary. This verification
     is what makes the card drift-proof.
3. ${REPO}/reference_app/${refdir}/plans/DEFINITION_OF_DONE_${refdir}.md
   - the by-video summary table (the exact Title + slug + files/functions for video ${v}) and this video's
     V-rows (the precise files/symbols it adds).
4. ${REPO}/plans/module1/tasks/video_2.card.yaml and ${REPO}/plans/module1/transitions/video_2.md
   - the FROZEN card schema + transition shape to match exactly.

DECIDE (the judgment that prevents drift):
- app_artifact_out = the EXACT public symbols the medassist package exposes AFTER videos 1..${v}, i.e. this
  video's "Produced OUT" set, each VERIFIED present in reference_app/${refdir}/medassist/. Bare symbol names
  (build_agent, run_loop, SYSTEM_PROMPT, web_search), not file paths. A slides-only / NO-APP-DELTA video has
  OUT == IN (identical; no delta).
- app_artifact_in = this video's "carried IN" set = the prior video's OUT. Keep spelling IDENTICAL to how the
  prior video's plan states its OUT, so the chain app_artifact_in[K] == app_artifact_out[K-1] holds. For the
  FIRST video of the module, IN = the inherited symbols from the prior module (the plan states them).
- sub_folders = from the plan header ([app, notebooks, slides]; slides-only => [slides]; app-wiring => [app]).

WRITE THE CARD at ${REPO}/plans/module${moduleN}/tasks/${cardFile(v)} - FROZEN flat schema, field order exact,
no extra fields, lists inline in [brackets]:
  id: ${id}
  title: "Video ${v}: <Title from the DoD summary table>"     (epilogue: "Epilogue: <Title>")
  type: video
  module: ${m === '6_5' ? '6.5' : m}
  video: ${v}
  slug: <slug from the DoD table / plan header>
  research_plan: ${plan}
  build_command: "/build-video ${v}"
  files_owned:
    - module_${m}/${dir}/before/
    - module_${m}/${dir}/after/
    - plans/module${moduleN}/${dir}/diagrams/
  app_artifact_in: [<exact verified symbols, comma-separated, or empty []>]
  app_artifact_out: [<exact verified symbols, comma-separated, or empty []>]
  sub_folders: [<from plan header>]

WRITE THE TRANSITION at ${REPO}/plans/module${moduleN}/transitions/${planFile(v)} - the self-contained build
brief that matches the module1/transitions/video_2.md shape: identity (id/slug/title/research_plan path),
continuity (app_artifact IN and OUT by exact name), sub_folders to build, files owned (only the three paths
above), the instruction "run /build-video ${v} in BLANKET-GO mode", and the self-verify (before/app == prior
after/app byte-for-byte; after/app runs; Beat-4 references app_artifact_in by exact name; AI-tells clean;
before notebook bare # None, after notebook filled + parity).

PLAIN ASCII ONLY in both files (no em/en dash, no Unicode x, no bare --- separators in prose).

End by calling the StructuredOutput tool: module, video, card_path, transition_path, written (bool),
app_artifact_in (comma-separated), app_artifact_out (comma-separated), sub_folders, one-line summary
(note any plan-vs-code discrepancy).`
}

const BATCH = 3
const summary = []

for (const mod of MODULES) {
  phase(mod.phase)
  const wrote = []
  for (let i = 0; i < mod.videos.length; i += BATCH) {
    const batch = mod.videos.slice(i, i + BATCH)
    log(`m${mod.m} batch ${i / BATCH + 1}: ${batch.map((v) => 'v' + v).join(', ')}`)
    const res = await parallel(
      batch.map((v) => () => agent(prompt(mod, v), { label: `card:m${mod.m}-${v}`, phase: mod.phase, schema: SCHEMA }))
    )
    wrote.push(...res.filter(Boolean))
  }
  summary.push({ module: mod.m, total: mod.videos.length, authored: wrote.length })
  log(`m${mod.m} done: ${wrote.length}/${mod.videos.length} cards authored`)
}

return { done: true, modules: summary }
