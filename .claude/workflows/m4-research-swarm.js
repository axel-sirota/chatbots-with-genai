export const meta = {
  name: 'm4-research-swarm',
  description: 'Research all 13 Module 4 videos (teaching slice) in per-video worktrees, batches of 3, commit each on its wf branch',
  phases: [{ title: 'Research', detail: 'per video: worktree up, /run-research-video + /verify-research, commit' }],
}

// M4 video list (matches DoD module 4). v1 slides-only (no app delta). M4 = integration module.
const VIDEOS = [
  { k: '1',  slug: 'parts-to-system',         delta: false },
  { k: '2',  slug: 'one-project-one-agent',   delta: true },
  { k: '3',  slug: 'register-all-tools',      delta: true },
  { k: '4',  slug: 'tool-selection',          delta: true },
  { k: '5',  slug: 'coherent-system-prompt',  delta: true },
  { k: '6',  slug: 'grounding-citation-policy', delta: true },
  { k: '7',  slug: 'routing-retrieval',       delta: true },
  { k: '8',  slug: 'memory-rag-pii',          delta: true },
  { k: '9',  slug: 'guardrails-whole-flow',   delta: true },
  { k: '10', slug: 'end-to-end-trace',        delta: true },
  { k: '11', slug: 'cost-latency-budget',     delta: true },
  { k: '12', slug: 'finished-scored',         delta: true },
  { k: 'epilogue', slug: 'bedrock-whole',     delta: true },
]

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'

const SCHEMA = {
  type: 'object', additionalProperties: false,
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
  const wt = `${REPO}/wf/module_4/video_${v.k}`
  return `You are a RESEARCH agent for ONE MedAssist course video. Module 4, video ${v.k} (slug: ${v.slug}).
Module 4 is the INTEGRATION module (one entry point build_medassist(), tool registry, one system prompt,
grounding/citation policy, routing, PII-safe memory, whole-flow guardrails, end-to-end trace, budget, scorecard).

SETUP - create your isolated HEAD-based worktree and work inside it:
  bash ${REPO}/.claude/skills/workflow-execute/scripts/worktree.sh up video_${v.k} module_4
Then operate with git -C ${wt} and absolute paths under ${wt}/.

SAFETY: CREATE and COMMIT only. NEVER delete (no rm). Work ONLY inside ${wt}. Do NOT push, do NOT merge.

GROUND TRUTH (the Module 4 app is ALREADY BUILT - this is teaching-slice research):
- ${wt}/reference_app/module4/plans/DEFINITION_OF_DONE_module4.md  (THE SPINE: this video's section + V-rows)
- ${wt}/reference_app/module4/medassist/  (the BUILT Module 4 app - the real code this video teaches, esp. agent/medassist.py + agent/*)
- ${wt}/reference_app/module3/  (Module 3 it builds on)
- ${wt}/plans/CORE_TECHNOLOGIES_AND_DECISIONS.md and ${wt}/new_version/plans/MedAssist_Module_4.md

TASK:
1. Write plans/module4/video_${v.k}.md following /run-research-video ${v.k}
   (${wt}/.claude/commands/run-research-video.md). The app is BUILT, so take the app-delta from the
   real code in reference_app/module4/medassist/ (do not re-derive it). FOCUS on the TEACHING SLICE:
   felt-pain framing (problem-first), slides outline, concept-notebook cell-by-cell plan (4-beat arc,
   bare # None teaching cells), diagram index. Diagram-first. PLAIN ASCII only (no em/en dash, no x).
   Match sibling depth (~450-700 lines).
   ${v.delta ? '' : 'NOTE: video 1 is SLIDES-ONLY (NO APP DELTA): app_artifact_in == app_artifact_out == inherited Module 3 symbols; slides + concept only, no app code delta.'}
2. Verify against /verify-research ${v.k} (${wt}/.claude/commands/verify-research.md); fix until PASS.
3. Commit on the wf branch ONLY:
   git -C ${wt} add plans/module4/video_${v.k}.md && git -C ${wt} commit -m "research(m4 v${v.k}): ${v.slug} teaching-slice plan"

You MUST end by calling the StructuredOutput tool with the result. Return: plan path, committed, verify_passed, one-line summary.`
}

phase('Research')
const BATCH = 3
const all = []
for (let i = 0; i < VIDEOS.length; i += BATCH) {
  const batch = VIDEOS.slice(i, i + BATCH)
  log(`batch ${i / BATCH + 1}: ${batch.map((v) => 'v' + v.k).join(', ')}`)
  const res = await parallel(
    batch.map((v) => () => agent(prompt(v), { label: `research:m4-v${v.k}`, phase: 'Research', schema: SCHEMA }))
  )
  all.push(...res)
}
const ok = all.filter(Boolean)
log(`research returned: ${ok.length}/${VIDEOS.length}`)
return { total: VIDEOS.length, returned: ok.length, committed: ok.filter((r) => r.committed).length, verified: ok.filter((r) => r.verify_passed).length, results: ok }
