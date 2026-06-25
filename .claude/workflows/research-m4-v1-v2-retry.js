export const meta = {
  name: 'research-m4-v1-v2-retry',
  description: 'Re-research the two Module 4 videos (v1, v2) that failed mid-run (API connection dropped). Same model as the main run: own HEAD worktree, kryla wsk (tavily->serper, keys from ~/.claude/.env) for ALL web search/fetch, /run-research-video + /verify-research, commit on the wf branch.',
  phases: [{ title: 'Module 4 retry', detail: 're-research v1, v2 (batch of 2), kryla wsk' }],
}

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'
const VENV = '/Users/axelsirota/.venv/ai-global/bin/python3'
const KRYLA = '/Users/axelsirota/repos/kryla'

const VIDEOS = [
  { k: '1', slug: 'from-parts-to-a-system', slidesOnly: true },
  { k: '2', slug: 'one-project-one-agent' },
]

const SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['video', 'plan_path', 'committed', 'verify_passed', 'used_kryla_wsk', 'summary'],
  properties: {
    video: { type: 'string' },
    plan_path: { type: 'string' },
    committed: { type: 'boolean' },
    verify_passed: { type: 'boolean' },
    used_kryla_wsk: { type: 'boolean' },
    summary: { type: 'string' },
  },
}

function videoPrompt(v) {
  const M = '4'
  const dir = 'module4'
  return `You are a RESEARCH agent for ONE MedAssist course video. Module ${M}, video ${v.k} (slug: ${v.slug}).
Re-research this video from scratch (it failed mid-run; overwrite the stale prior plan).

=== WEB SEARCH/FETCH: USE KRYLA WSK ONLY (HARD RULE) ===
For ALL web search and fetch you MUST use kryla's wsk tools, NOT the native WebSearch / WebFetch:
- load the keys first (tavily + serper live in ~/.claude/.env):
    set -a; . ~/.claude/.env; set +a
- search:  cd ${KRYLA} && ${VENV} -m kryla_shared.wsk_search "<query>" 5
- fetch:   cd ${KRYLA} && ${VENV} -m kryla_shared.wsk_fetch "<url>"
The backend ladder is tavily -> serper -> ddgs; with both keys present it uses tavily, then serper.
Do NOT call the host WebSearch or WebFetch tools at all. Confirm used_kryla_wsk=true only if you ran wsk.

SETUP - create your isolated HEAD-based worktree and work inside it (use the repo-root path exactly):
  bash ${REPO}/.claude/skills/workflow-execute/scripts/worktree.sh up video_${v.k} module_${M}
Then operate with git -C and absolute paths under ${REPO}/wf/module_${M}/video_${v.k}/. If the worktree
resolves anywhere else, STOP and report (do NOT create nested worktrees).

SAFETY: CREATE and COMMIT only. NEVER delete (no rm). Work ONLY inside your worktree. Do NOT push, do NOT merge.

GROUND TRUTH (the Module ${M} app is ALREADY BUILT - teaching-slice research):
- reference_app/${dir}/plans/DEFINITION_OF_DONE_${dir}.md  (THE SPINE: this video's section + V-rows)
- reference_app/${dir}/medassist/  (the BUILT app - the real code this video teaches)
- reference_app/  (prior modules); plans/CORE_TECHNOLOGIES_AND_DECISIONS.md

TASK:
1. Write plans/module${M}/video_${v.k}.md following /run-research-video ${v.k}
   (.claude/commands/run-research-video.md), routing every web search through kryla wsk (above). Take
   the app-delta from the real code in reference_app/${dir}/medassist/. FOCUS on the TEACHING SLICE:
   felt-pain framing, slides outline, concept-notebook cell-by-cell plan (4-beat arc, bare # None),
   diagram index. Diagram-first. PLAIN ASCII only (no em/en dash, no x). Match sibling depth (~450-700).
   ${v.slidesOnly ? 'NOTE: SLIDES-ONLY (NO APP DELTA): app_artifact_in == app_artifact_out == inherited; slides + concept only.' : ''}
2. Verify against /verify-research ${v.k}; fix until PASS.
3. Commit on the wf branch ONLY:
   git -C ${REPO}/wf/module_${M}/video_${v.k} add plans/module${M}/video_${v.k}.md && git -C ${REPO}/wf/module_${M}/video_${v.k} commit -m "research(m${M} v${v.k}): ${v.slug} teaching-slice plan (kryla wsk)"

You MUST end by calling the StructuredOutput tool. Return: plan path, committed, verify_passed,
used_kryla_wsk, one-line summary.`
}

phase('Module 4 retry')
const res = await parallel(
  VIDEOS.map((v) => () =>
    agent(videoPrompt(v), { label: `research:m4-v${v.k}`, phase: 'Module 4 retry', schema: SCHEMA })
  )
)
const ok = res.filter(Boolean)
return {
  done: true,
  returned: ok.length,
  committed: ok.filter((r) => r.committed).length,
  verified: ok.filter((r) => r.verify_passed).length,
  used_kryla_wsk: ok.filter((r) => r.used_kryla_wsk).length,
  results: ok,
}
