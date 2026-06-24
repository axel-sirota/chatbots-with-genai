export const meta = {
  name: 'm2-research-retry',
  description: 'Re-run the 4 Module 2 research videos that failed (v3, v5, v7, v8) in their existing worktrees',
  phases: [{ title: 'Research', detail: 'v3, v5, v7, v8 - write plan, verify, commit on wf branch' }],
}

const VIDEOS = [
  { k: '3', slug: 'web-search-tool' },
  { k: '5', slug: 'langgraph-react-agent' },
  { k: '7', slug: 'mem0-memory' },
  { k: '8', slug: 'small-tools' },
]

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'

const SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['video', 'plan_path', 'committed', 'verify_passed', 'summary'],
  properties: {
    video: { type: 'string' },
    plan_path: { type: 'string' },
    committed: { type: 'boolean' },
    verify_passed: { type: 'boolean' },
    summary: { type: 'string' },
  },
}

function prompt(v) {
  const wt = `${REPO}/wf/module_2/video_${v.k}`
  return `You are a RESEARCH agent for ONE MedAssist course video. Module 2, video ${v.k} (slug: ${v.slug}).
This is a RETRY - your worktree at ${wt} already exists (do NOT re-create it; do NOT run worktree.sh).

ABSOLUTE SAFETY RULES: you CREATE and COMMIT only, NEVER delete (no rm). Work ONLY inside ${wt} with
absolute paths. Do NOT push, do NOT merge. Use git -C ${wt} for git.

GROUND TRUTH (the app is ALREADY BUILT - teaching-slice research):
- ${wt}/reference_app/module2/plans/DEFINITION_OF_DONE_module2.md  (THE SPINE: this video's section + V-rows)
- ${wt}/reference_app/module2/medassist/  (the BUILT Module 2 app - the real code this video teaches)
- ${wt}/reference_app/module1/  (Module 1 it builds on - read the DoD and the medassist package)
- ${wt}/plans/CORE_TECHNOLOGIES_AND_DECISIONS.md and ${wt}/new_version/plans/MedAssist_Module_2.md

TASK:
1. Write the per-video plan to ${wt}/plans/module2/video_${v.k}.md following /run-research-video ${v.k}
   (${wt}/.claude/commands/run-research-video.md). The app-delta is taken from the BUILT code in
   reference_app/module2/medassist/ (do not re-derive it). FOCUS on the TEACHING SLICE: felt-pain
   (problem-first), slides outline, concept-notebook cell-by-cell plan (4-beat arc, bare # None
   teaching cells), diagram index. Diagram-first. PLAIN ASCII only (no em dash, no en dash, no x sign).
   Match the shape/depth of the sibling plans already in other worktrees (roughly 400-650 lines).
2. Verify against /verify-research ${v.k} (${wt}/.claude/commands/verify-research.md); fix until PASS.
3. Commit on the wf branch ONLY:
   git -C ${wt} add plans/module2/video_${v.k}.md && git -C ${wt} commit -m "research(m2 v${v.k}): ${v.slug} teaching-slice plan"

IMPORTANT: you MUST end by calling the StructuredOutput tool with the result fields. Do not finish
with prose - call StructuredOutput.

Return: plan path, committed (bool), verify_passed (bool), one-line summary.`
}

phase('Research')
const results = await parallel(
  VIDEOS.map((v) => () =>
    agent(prompt(v), { label: `research:m2-v${v.k}`, phase: 'Research', schema: SCHEMA })
  )
)
const ok = results.filter(Boolean)
log(`retry returned: ${ok.length}/${VIDEOS.length}`)
return { returned: ok.length, committed: ok.filter((r) => r.committed).length, results: ok }
