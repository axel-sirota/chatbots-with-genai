export const meta = {
  name: 'm3-research-swarm',
  description: 'Research all 11 Module 3 videos (teaching slice) in per-video worktrees, batches of 3, commit each on its wf branch',
  phases: [{ title: 'Research', detail: 'per video: worktree up, /run-research-video + /verify-research, commit' }],
}

// M3 video list (matches DoD module 3). v1 slides-only (no app delta).
const VIDEOS = [
  { k: '1',  slug: 'text-as-vectors',          delta: false },
  { k: '2',  slug: 'embeddings-similarity',    delta: true },
  { k: '3',  slug: 'faiss-index',              delta: true },
  { k: '4',  slug: 'retrieve-tool',            delta: true },
  { k: '5',  slug: 'remote-pinecone-haystack', delta: true },
  { k: '6',  slug: 'local-file-upload',        delta: true },
  { k: '7',  slug: 'local-vs-remote',          delta: true },
  { k: '8',  slug: 'deepeval-eval',            delta: true },
  { k: '9',  slug: 'deepeval-tune',            delta: true },
  { k: 'epilogue', slug: 'bedrock-kb',         delta: true },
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
  const wt = `${REPO}/wf/module_3/video_${v.k}`
  return `You are a RESEARCH agent for ONE MedAssist course video. Module 3, video ${v.k} (slug: ${v.slug}).

SETUP - create your isolated HEAD-based worktree and work inside it:
  bash ${REPO}/.claude/skills/workflow-execute/scripts/worktree.sh up video_${v.k} module_3
Then operate with git -C ${wt} and absolute paths under ${wt}/.

SAFETY: CREATE and COMMIT only. NEVER delete (no rm). Work ONLY inside ${wt}. Do NOT push, do NOT merge.

GROUND TRUTH (the Module 3 app is ALREADY BUILT - this is teaching-slice research):
- ${wt}/reference_app/module3/plans/DEFINITION_OF_DONE_module3.md  (THE SPINE: this video's section + V-rows)
- ${wt}/reference_app/module3/medassist/  (the BUILT Module 3 app - the real code this video teaches, esp. medassist/rag/)
- ${wt}/reference_app/module2/  (Module 2 it builds on - the agent it inherits)
- ${wt}/plans/CORE_TECHNOLOGIES_AND_DECISIONS.md and ${wt}/new_version/plans/MedAssist_Module_3.md

TASK:
1. Write plans/module3/video_${v.k}.md following /run-research-video ${v.k}
   (${wt}/.claude/commands/run-research-video.md). The app is BUILT, so take the app-delta from the
   real code in reference_app/module3/medassist/ (do not re-derive it). FOCUS on the TEACHING SLICE:
   felt-pain framing (problem-first), slides outline, concept-notebook cell-by-cell plan (4-beat arc,
   bare # None teaching cells), diagram index. Diagram-first. PLAIN ASCII only (no em/en dash, no x).
   Match sibling depth (~450-650 lines).
   ${v.delta ? '' : 'NOTE: video 1 is SLIDES-ONLY (NO APP DELTA): app_artifact_in == app_artifact_out == inherited Module 2 symbols; slides + concept only, no app code delta.'}
   ${v.k === '8' || v.k === '9' ? 'NOTE: this is a DeepEval (automated test) video - the teaching includes the measured RAG metrics, not a manual Gradio check.' : ''}
2. Verify against /verify-research ${v.k} (${wt}/.claude/commands/verify-research.md); fix until PASS.
3. Commit on the wf branch ONLY:
   git -C ${wt} add plans/module3/video_${v.k}.md && git -C ${wt} commit -m "research(m3 v${v.k}): ${v.slug} teaching-slice plan"

You MUST end by calling the StructuredOutput tool with the result. Return: plan path, committed, verify_passed, one-line summary.`
}

phase('Research')
const BATCH = 3
const all = []
for (let i = 0; i < VIDEOS.length; i += BATCH) {
  const batch = VIDEOS.slice(i, i + BATCH)
  log(`batch ${i / BATCH + 1}: ${batch.map((v) => 'v' + v.k).join(', ')}`)
  const res = await parallel(
    batch.map((v) => () => agent(prompt(v), { label: `research:m3-v${v.k}`, phase: 'Research', schema: SCHEMA }))
  )
  all.push(...res)
}
const ok = all.filter(Boolean)
log(`research returned: ${ok.length}/${VIDEOS.length}`)
return { total: VIDEOS.length, returned: ok.length, committed: ok.filter((r) => r.committed).length, verified: ok.filter((r) => r.verify_passed).length, results: ok }
