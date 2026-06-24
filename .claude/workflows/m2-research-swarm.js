export const meta = {
  name: 'm2-research-swarm',
  description: 'Research all 13 Module 2 videos (teaching slice) in per-video worktrees, commit each on its wf branch',
  phases: [
    { title: 'Research', detail: 'one agent per video: worktree up, /run-research-video + /verify-research, commit' },
  ],
}

// The 13 Module 2 videos (matches DoD module 2, ratified at GATE 1). v1 is slides-only (no app delta).
const VIDEOS = [
  { k: '1',  slug: 'what-makes-an-agent',   delta: false },
  { k: '2',  slug: 'pure-python-loop',      delta: true },
  { k: '3',  slug: 'web-search-tool',       delta: true },
  { k: '4',  slug: 'multi-tool-routing',    delta: true },
  { k: '5',  slug: 'langgraph-react-agent', delta: true },
  { k: '6',  slug: 'litellm-provider-swap', delta: true },
  { k: '7',  slug: 'mem0-memory',           delta: true },
  { k: '8',  slug: 'small-tools',           delta: true },
  { k: '9',  slug: 'guardrails',            delta: true },
  { k: '10', slug: 'error-handling',        delta: true },
  { k: '11', slug: 'observability',         delta: true },
  { k: '12', slug: 'gradio-scorecard',      delta: true },
  { k: 'epilogue', slug: 'bedrock-agent',   delta: true },
]

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'

const SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['video', 'plan_path', 'committed', 'verify_passed', 'summary'],
  properties: {
    video: { type: 'string' },
    plan_path: { type: 'string', description: 'plans/module2/video_<K>.md' },
    committed: { type: 'boolean', description: 'true if committed on the wf branch' },
    verify_passed: { type: 'boolean', description: 'true if /verify-research passed' },
    summary: { type: 'string', description: 'one line on what the plan covers' },
  },
}

function prompt(v) {
  const wt = `${REPO}/wf/module_2/video_${v.k}`
  return `You are a RESEARCH agent for ONE MedAssist course video. Module 2, video ${v.k} (slug: ${v.slug}).

ABSOLUTE SAFETY RULES (non-negotiable):
- You CREATE and COMMIT files only. You NEVER delete anything. No rm, no rm -rf, ever.
- Work ONLY inside your worktree at ${wt}. Use absolute paths. Never touch the main checkout.
- You do NOT push and you do NOT merge. The orchestrator merges.

SETUP - create your isolated worktree (HEAD-based) and work inside it:
  bash ${REPO}/.claude/skills/workflow-execute/scripts/worktree.sh up video_${v.k} module_2
Then operate with: git -C ${wt} ...  and read/write files under ${wt}/ with absolute paths.
(If the worktree already exists, just use it.)

GROUND TRUTH TO READ FIRST (the app is ALREADY BUILT - this is the teaching-slice research):
- ${wt}/reference_app/module2/plans/DEFINITION_OF_DONE_module2.md  (THE SPINE: this video's section + V-rows)
- ${wt}/reference_app/module2/medassist/  (the BUILT Module 2 app - the real code this video teaches)
- ${wt}/reference_app/module1/plans/DEFINITION_OF_DONE_module1.md  AND ${wt}/reference_app/module1/medassist/  (Module 1 it builds on - read ALL of it)
- ${wt}/plans/CORE_TECHNOLOGIES_AND_DECISIONS.md  (stack + corpus)
- ${wt}/new_version/plans/MedAssist_Module_2.md  (source design)

YOUR TASK:
1. Run the per-video research command for video ${v.k}, writing the plan to plans/module2/video_${v.k}.md
   inside your worktree. The command is /run-research-video ${v.k} - follow its contract
   (${wt}/.claude/commands/run-research-video.md). Since the app is BUILT, take the app-delta from the
   real code in reference_app/module2/medassist/ (do not re-derive it); FOCUS the research on the
   TEACHING SLICE: the felt-pain framing (problem-first), the slides outline, the concept-notebook
   cell-by-cell plan (4-beat arc, bare # None teaching cells), and the diagram index. Diagram-first.
   ${v.delta ? '' : 'NOTE: video 1 is SLIDES-ONLY (NO APP DELTA): app_artifact_in == app_artifact_out == the inherited symbols; the plan has slides + concept only, no app code delta.'}
2. Then verify it: follow /verify-research ${v.k} (${wt}/.claude/commands/verify-research.md). Fix the
   plan until it PASSES (app-delta or no-delta, slides, 4-beat, diagram index, app_artifact continuity,
   AI-tells clean, stack correct, branding). PLAIN ASCII only - no em dash, no en dash, no unicode x.
3. Commit on your wf branch ONLY (do not push, do not merge):
   git -C ${wt} add plans/module2/video_${v.k}.md && git -C ${wt} commit -m "research(m2 v${v.k}): ${v.slug} teaching-slice plan"

Return the structured result: the plan path, whether it committed, whether verify passed, one-line summary.`
}

phase('Research')
const results = await parallel(
  VIDEOS.map((v) => () =>
    agent(prompt(v), { label: `research:m2-v${v.k}`, phase: 'Research', schema: SCHEMA })
  )
)

const ok = results.filter(Boolean)
log(`research agents returned: ${ok.length}/${VIDEOS.length}`)
return {
  total: VIDEOS.length,
  returned: ok.length,
  committed: ok.filter((r) => r.committed).length,
  verified: ok.filter((r) => r.verify_passed).length,
  results: ok,
}
