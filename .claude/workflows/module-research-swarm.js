export const meta = {
  name: 'module-research-swarm',
  description: 'Generic per-module teaching-slice research swarm: research every video in args.module (batches of 3, per-video worktrees, commit each on its wf branch). Pass args={module, dir, videos:[{k,slug,delta}]}.',
  phases: [{ title: 'Research', detail: 'per video: worktree up, /run-research-video + /verify-research, commit' }],
}

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'
const A = typeof args === 'string' ? JSON.parse(args) : args   // args may arrive stringified
const M = A.module             // "5", "6", "6_5"  (used in wf/module_<M> + plans/module<M>)
const REFDIR = A.dir           // reference_app dir name: "module5", "module6", "module6_5"
const VIDEOS = A.videos        // [{k, slug, delta}]

const SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['video', 'plan_path', 'committed', 'verify_passed', 'summary'],
  properties: {
    video: { type: 'string' }, plan_path: { type: 'string' }, committed: { type: 'boolean' },
    verify_passed: { type: 'boolean' }, summary: { type: 'string' },
  },
}

function prompt(v) {
  const wt = `${REPO}/wf/module_${M}/video_${v.k}`
  return `You are a RESEARCH agent for ONE MedAssist course video. Module ${M}, video ${v.k} (slug: ${v.slug}).

SETUP - create your isolated HEAD-based worktree and work inside it (use the repo-root path exactly):
  bash ${REPO}/.claude/skills/workflow-execute/scripts/worktree.sh up video_${v.k} module_${M}
Then operate with git -C ${wt} and absolute paths under ${wt}/. If the worktree resolves somewhere
other than ${wt}, STOP and report (do not create nested worktrees).

SAFETY: CREATE and COMMIT only. NEVER delete (no rm). Work ONLY inside ${wt}. Do NOT push, do NOT merge.

GROUND TRUTH (the Module ${M} app is ALREADY BUILT - this is teaching-slice research):
- ${wt}/reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_${REFDIR}.md  (THE SPINE: this video's section + V-rows)
- ${wt}/reference_app/${REFDIR}/medassist/  (the BUILT app - the real code this video teaches)
- ${wt}/reference_app/  (prior modules it builds on)
- ${wt}/plans/CORE_TECHNOLOGIES_AND_DECISIONS.md

TASK:
1. Write plans/module${M}/video_${v.k}.md following /run-research-video ${v.k}
   (${wt}/.claude/commands/run-research-video.md). The app is BUILT, so take the app-delta from the
   real code in reference_app/${REFDIR}/medassist/ (do not re-derive). FOCUS on the TEACHING SLICE:
   felt-pain framing (problem-first), slides outline, concept-notebook cell-by-cell plan (4-beat arc,
   bare # None teaching cells), diagram index. Diagram-first. PLAIN ASCII only (no em/en dash, no x).
   Match sibling depth (~450-700 lines).
   ${v.delta ? '' : 'NOTE: this is a SLIDES-ONLY video (NO APP DELTA): app_artifact_in == app_artifact_out == inherited symbols; slides + concept only, no app code delta.'}
2. Verify against /verify-research ${v.k} (${wt}/.claude/commands/verify-research.md); fix until PASS.
3. Commit on the wf branch ONLY:
   git -C ${wt} add plans/module${M}/video_${v.k}.md && git -C ${wt} commit -m "research(m${M} v${v.k}): ${v.slug} teaching-slice plan"

You MUST end by calling the StructuredOutput tool. Return: plan path, committed, verify_passed, one-line summary.`
}

phase('Research')
const BATCH = 3
const all = []
for (let i = 0; i < VIDEOS.length; i += BATCH) {
  const batch = VIDEOS.slice(i, i + BATCH)
  log(`m${M} batch ${i / BATCH + 1}: ${batch.map((v) => 'v' + v.k).join(', ')}`)
  const res = await parallel(
    batch.map((v) => () => agent(prompt(v), { label: `research:m${M}-v${v.k}`, phase: 'Research', schema: SCHEMA }))
  )
  all.push(...res)
}
const ok = all.filter(Boolean)
log(`m${M} research returned: ${ok.length}/${VIDEOS.length}`)
return { module: M, total: VIDEOS.length, returned: ok.length, committed: ok.filter((r) => r.committed).length, verified: ok.filter((r) => r.verify_passed).length, results: ok }
