export const meta = {
  name: 'research-modules-3-onward',
  description: 'Sequentially run per-module teaching-slice research for modules 3,4,5,6,6.5,7,8 (each module fully done before the next). WITHIN a module, fan out per-video research in BATCHES OF 3. Every agent uses kryla wsk (tavily->serper, keys from ~/.claude/.env) for ALL web search/fetch, NEVER the native WebSearch/WebFetch.',
  phases: [
    { title: 'Module 3', detail: 'research v1-v9 + epilogue, batches of 3' },
    { title: 'Module 4', detail: 'research v1-v12 + epilogue, batches of 3' },
    { title: 'Module 5', detail: 'research v1-v11 + epilogue, batches of 3' },
    { title: 'Module 6', detail: 'research v1-v10 + epilogue, batches of 3' },
    { title: 'Module 6.5', detail: 'research v1-v2, batches of 3' },
    { title: 'Module 7', detail: 'research v1-v8 + epilogue, batches of 3' },
    { title: 'Module 8', detail: 'research v1-v11 + epilogue, batches of 3' },
  ],
}

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'
const VENV = '/Users/axelsirota/.venv/ai-global/bin/python3'
const KRYLA = '/Users/axelsirota/repos/kryla'
const BATCH = 3

// Each module: the phase title, the reference_app dir name, and its video list (from the DoD summary
// table). k is the video key; slidesOnly marks NO-APP-DELTA videos (v1 concept slides). epilogue is a
// real research unit (before=OpenAI / after=Bedrock) where the DoD has one.
const MODULES = [
  {
    phase: 'Module 3', m: '3', dir: 'module3',
    videos: [
      { k: '1', slug: 'representing-text-as-vectors', slidesOnly: true },
      { k: '2', slug: 'embeddings-and-similarity' },
      { k: '3', slug: 'store-and-search-faiss' },
      { k: '4', slug: 'retrieve-tool-in-agent' },
      { k: '5', slug: 'remote-pinecone-haystack' },
      { k: '6', slug: 'gradio-upload-local-index' },
      { k: '7', slug: 'compare-local-vs-remote-rag' },
      { k: '8', slug: 'evaluate-rag-deepeval' },
      { k: '9', slug: 'tune-rag-deepeval' },
      { k: 'epilogue', slug: 'bedrock-knowledge-base' },
    ],
  },
  {
    phase: 'Module 4', m: '4', dir: 'module4',
    videos: [
      { k: '1', slug: 'from-parts-to-a-system', slidesOnly: true },
      { k: '2', slug: 'one-project-one-agent' },
      { k: '3', slug: 'register-all-tools' },
      { k: '4', slug: 'better-tool-descriptions' },
      { k: '5', slug: 'one-system-prompt' },
      { k: '6', slug: 'grounding-first-cited' },
      { k: '7', slug: 'routing-local-remote-web' },
      { k: '8', slug: 'memory-rag-pii' },
      { k: '9', slug: 'guardrails-across-flow' },
      { k: '10', slug: 'one-end-to-end-trace' },
      { k: '11', slug: 'cost-latency-budget' },
      { k: '12', slug: 'finished-medassist-scored' },
      { k: 'epilogue', slug: 'whole-medassist-bedrock' },
    ],
  },
  {
    phase: 'Module 5', m: '5', dir: 'module5',
    videos: [
      { k: '1', slug: 'finetuning-peft', slidesOnly: true },
      { k: '2', slug: 'generalist-wrong-tool' },
      { k: '3', slug: 'summarization-data' },
      { k: '4', slug: 'finetune-summarizer' },
      { k: '5', slug: 'check-summarizer' },
      { k: '6', slug: 'classification-data' },
      { k: '7', slug: 'finetune-classifier' },
      { k: '8', slug: 'check-classifier' },
      { k: '9', slug: 'delegate-specialists' },
      { k: '10', slug: 'delegation-policy' },
      { k: '11', slug: 'measure-specialist-vs-generalist' },
      { k: 'epilogue', slug: 'specialists-aws' },
    ],
  },
  {
    phase: 'Module 6', m: '6', dir: 'module6',
    videos: [
      { k: '1', slug: 'when-one-agent-not-enough', slidesOnly: true },
      { k: '2', slug: 'single-agent-struggles-deep-research' },
      { k: '3', slug: 'design-two-agent-split' },
      { k: '4', slug: 'researcher-in-isolation' },
      { k: '5', slug: 'delegate-to-researcher-tool' },
      { k: '6', slug: 'deciding-when-to-delegate' },
      { k: '7', slug: 'context-and-structured-brief' },
      { k: '8', slug: 'errors-timeouts-cost-two-agents' },
      { k: '9', slug: 'observability-two-agents' },
      { k: '10', slug: 'two-agent-medassist-scored' },
      { k: 'epilogue', slug: 'both-agents-bedrock' },
    ],
  },
  {
    phase: 'Module 6.5', m: '6_5', dir: 'module6_5',
    videos: [
      { k: '1', slug: 'why-auditability', slidesOnly: true },
      { k: '2', slug: 'wire-langfuse' },
    ],
  },
  {
    phase: 'Module 7', m: '7', dir: 'module7',
    videos: [
      { k: '1', slug: 'what-a-space-is', slidesOnly: true },
      { k: '2', slug: 'prepare-the-app' },
      { k: '3', slug: 'create-and-push' },
      { k: '4', slug: 'manage-secrets' },
      { k: '5', slug: 'hardware-and-persistence' },
      { k: '6', slug: 'multiple-users-and-uploads' },
      { k: '7', slug: 'docker-space' },
      { k: '8', slug: 'go-live-and-share-scored' },
      { k: 'epilogue', slug: 'public-space-backed-by-bedrock' },
    ],
  },
  {
    phase: 'Module 8', m: '8', dir: 'module8',
    videos: [
      { k: '1', slug: 'production-moving-parts', slidesOnly: true },
      { k: '2', slug: 'dockerize-medassist' },
      { k: '3', slug: 'push-to-ecr' },
      { k: '4', slug: 'terraform-basics' },
      { k: '5', slug: 'network-and-cluster' },
      { k: '6', slug: 'service-task-alb' },
      { k: '7', slug: 'secrets-and-iam' },
      { k: '8', slug: 'apply-and-go-live' },
      { k: '9', slug: 'grafana-monitoring' },
      { k: '10', slug: 'update-rollback-teardown' },
      { k: '11', slug: 'production-scored-observed' },
      { k: 'epilogue', slug: 'hipaa-ready-medassist' },
    ],
  },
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

function videoPrompt(mod, v) {
  const dir = mod.dir
  const M = mod.m
  return `You are a RESEARCH agent for ONE MedAssist course video. Module ${M}, video ${v.k} (slug: ${v.slug}).
Re-research this video from scratch (a prior plan, if any, may be overwritten).

=== WEB SEARCH/FETCH: USE KRYLA WSK ONLY (HARD RULE) ===
For ALL web search and fetch you MUST use kryla's wsk tools, NOT the native WebSearch / WebFetch:
- load the keys first (tavily + serper live in ~/.claude/.env):
    set -a; . ~/.claude/.env; set +a
- search:  cd ${KRYLA} && ${VENV} -m kryla_shared.wsk_search "<query>" 5
- fetch:   cd ${KRYLA} && ${VENV} -m kryla_shared.wsk_fetch "<url>"
The backend ladder is tavily -> serper -> ddgs; with both keys present it uses tavily, then serper.
Do NOT call the host WebSearch or WebFetch tools at all. If wsk prints a "all backends failed" notice,
report it and retry; do not silently fall back to native search. The /research skill's 5 cycles still
apply, but every search inside them goes through wsk as above. Confirm used_kryla_wsk=true only if you
actually ran wsk for your searches.

SETUP - create your isolated HEAD-based worktree and work inside it (use the repo-root path exactly):
  bash ${REPO}/.claude/skills/workflow-execute/scripts/worktree.sh up video_${v.k} module_${M}
Then operate with git -C and absolute paths under ${REPO}/wf/module_${M}/video_${v.k}/. If the
worktree resolves anywhere else, STOP and report (do NOT create nested worktrees).

SAFETY: CREATE and COMMIT only. NEVER delete (no rm). Work ONLY inside your worktree. Do NOT push, do NOT merge.

GROUND TRUTH (the Module ${M} app is ALREADY BUILT - this is teaching-slice research):
- reference_app/${dir}/plans/DEFINITION_OF_DONE_${dir}.md  (THE SPINE: this video's section + V-rows)
- reference_app/${dir}/medassist/  (the BUILT app - the real code this video teaches)
- reference_app/  (prior modules it builds on)
- plans/CORE_TECHNOLOGIES_AND_DECISIONS.md

TASK:
1. Write plans/module${M}/video_${v.k}.md following /run-research-video ${v.k}
   (.claude/commands/run-research-video.md), BUT route every web search through kryla wsk (above), not
   the native tools. The app is BUILT, so take the app-delta from the real code in
   reference_app/${dir}/medassist/ (do not re-derive). FOCUS on the TEACHING SLICE: felt-pain framing
   (problem-first), slides outline, concept-notebook cell-by-cell plan (4-beat arc, bare # None
   teaching cells), diagram index. Diagram-first. PLAIN ASCII only (no em/en dash, no x). Match sibling
   depth (~450-700 lines).
   ${v.slidesOnly ? 'NOTE: this is a SLIDES-ONLY video (NO APP DELTA): app_artifact_in == app_artifact_out == inherited symbols; slides + concept only, no app code delta.' : ''}
2. Verify against /verify-research ${v.k} (.claude/commands/verify-research.md); fix until PASS.
3. Commit on the wf branch ONLY:
   git -C ${REPO}/wf/module_${M}/video_${v.k} add plans/module${M}/video_${v.k}.md && git -C ${REPO}/wf/module_${M}/video_${v.k} commit -m "research(m${M} v${v.k}): ${v.slug} teaching-slice plan (kryla wsk)"

You MUST end by calling the StructuredOutput tool. Return: plan path, committed, verify_passed,
used_kryla_wsk, one-line summary.`
}

// === SEQUENTIAL over modules; BATCHES OF 3 within each module ===
const report = []
for (const mod of MODULES) {
  phase(mod.phase)
  log(`=== ${mod.phase}: ${mod.videos.length} videos, batches of ${BATCH} ===`)
  const modResults = []
  for (let i = 0; i < mod.videos.length; i += BATCH) {
    const batch = mod.videos.slice(i, i + BATCH)
    log(`${mod.phase} batch ${i / BATCH + 1}: ${batch.map((v) => 'v' + v.k).join(', ')}`)
    const res = await parallel(
      batch.map((v) => () =>
        agent(videoPrompt(mod, v), {
          label: `research:m${mod.m}-v${v.k}`,
          phase: mod.phase,
          schema: SCHEMA,
        })
      )
    )
    modResults.push(...res.filter(Boolean))
  }
  const committed = modResults.filter((r) => r.committed).length
  const verified = modResults.filter((r) => r.verify_passed).length
  const wsk = modResults.filter((r) => r.used_kryla_wsk).length
  log(`${mod.phase} done: ${modResults.length}/${mod.videos.length} returned, ${committed} committed, ${verified} verified, ${wsk} used wsk`)
  report.push({
    module: mod.m,
    total: mod.videos.length,
    returned: modResults.length,
    committed,
    verified,
    used_kryla_wsk: wsk,
  })
}

return { done: true, modules: report }
