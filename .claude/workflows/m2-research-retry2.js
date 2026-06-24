export const meta = {
  name: 'm2-research-retry2',
  description: 'Final retry: Module 2 research videos v5 and v7 (no schema; verified on disk)',
  phases: [{ title: 'Research', detail: 'v5, v7 - write plan, verify, commit on wf branch' }],
}

const VIDEOS = [
  { k: '5', slug: 'langgraph-react-agent' },
  { k: '7', slug: 'mem0-memory' },
]

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'

function prompt(v) {
  const wt = `${REPO}/wf/module_2/video_${v.k}`
  return `You are a RESEARCH agent for ONE MedAssist course video. Module 2, video ${v.k} (slug: ${v.slug}).
RETRY: your worktree at ${wt} already exists. Do NOT run worktree.sh, do NOT re-create it.

ABSOLUTE SAFETY: CREATE and COMMIT only, NEVER delete (no rm). Work ONLY inside ${wt} with absolute
paths. Do NOT push, do NOT merge. Use git -C ${wt} for git.

GROUND TRUTH (app already built - teaching-slice research):
- ${wt}/reference_app/module2/plans/DEFINITION_OF_DONE_module2.md  (THE SPINE: video ${v.k} section + V-rows)
- ${wt}/reference_app/module2/medassist/  (the BUILT app - the real code this video teaches:
  ${v.k === '5' ? 'agent/graph.py build_agent via create_react_agent' : 'memory/mem0_store.py remember/recall'})
- ${wt}/reference_app/module1/  (Module 1 it builds on)
- ${wt}/plans/CORE_TECHNOLOGIES_AND_DECISIONS.md and ${wt}/new_version/plans/MedAssist_Module_2.md

TASK:
1. Write ${wt}/plans/module2/video_${v.k}.md per /run-research-video ${v.k}
   (${wt}/.claude/commands/run-research-video.md). App-delta from the BUILT code (do not re-derive).
   FOCUS the teaching slice: felt-pain first, slides outline, concept-notebook cell plan (4-beat arc,
   bare # None teaching cells), diagram index. Diagram-first. PLAIN ASCII only (no em/en dash, no x).
   Match sibling depth (~450-650 lines).
2. Verify against /verify-research ${v.k}; fix until PASS.
3. Commit on the wf branch ONLY:
   git -C ${wt} add plans/module2/video_${v.k}.md && git -C ${wt} commit -m "research(m2 v${v.k}): ${v.slug} teaching-slice plan"

End with a short plain-text status line: video ${v.k}, committed yes/no, verify yes/no.`
}

phase('Research')
const results = await parallel(
  VIDEOS.map((v) => () =>
    agent(prompt(v), { label: `research:m2-v${v.k}`, phase: 'Research' })
  )
)
log(`retry2 returned: ${results.filter(Boolean).length}/${VIDEOS.length}`)
return { returned: results.filter(Boolean).length }
