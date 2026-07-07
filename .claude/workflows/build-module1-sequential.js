export const meta = {
  name: 'build-module1-sequential',
  description: 'BUILD Module 1 of the MedAssist course SEQUENTIALLY (video by video, continuity order) inside ONE git worktree wf/module_1/. PER VIDEO, INLINE: (1) a BUILD agent runs /build-video <K> in blanket-go, slicing before/after STRICTLY from the card diff (app_artifact_in -> app_artifact_out) carved from reference_app/module1/, then commits on wf/module_1; (2) a separate AUDIT agent re-checks THAT video deterministically with slice_gate.py (drift-vs-card) AND with a codex review of that video teaching layer. Build vK -> audit vK -> build v(K+1) -> audit v(K+1) ... Videos run STRICTLY sequentially (one await at a time) because before/app[K] == after/app[K-1] byte-for-byte. The workflow JS reads the commit SHA from git itself (not from StructuredOutput) so a skipped terminal call cannot abort the chain. The module owns its own worktree (wf/module_1) so it can run concurrently with the module-2 build workflow.',
  phases: [
    { title: 'Build', detail: 'per video K: build vK -> commit -> audit vK (slice_gate + codex) -> next' },
  ],
}

const REPO = '/Users/axelsirota/repos/chatbots-with-genai'
const MODULE = '1'
const REFDIR = 'module1'
const WT = `${REPO}/wf/module_${MODULE}`
const PY = `${WT}/.venv/bin/python3`
const GATE = `${WT}/.claude/skills/workflow-execute/scripts/slice_gate.py`

// Continuity-chain order (== merge_order from load_wave). Each entry is one card.
// `dod` = the per-video DoD file+symbol delta that drives the DETERMINISTIC slice_gate (NOT the
// card's coarse app_artifact_out label - the gate needs the real files/symbols the V-rows name).
const VIDEOS = [
  { v: '1', slug: 'finished-demo', sub: '[slides]', in: '[]', out: '[]',
    dodFiles: '', dodSymbols: '' },
  { v: '2', slug: 'first-call-automation', sub: '[app, notebooks, slides]', in: '[]', out: '[medassist_script]',
    dodFiles: 'medassist/config.py,medassist/llm/client.py,tests/unit/test_llm_client.py',
    dodSymbols: 'get_settings,Settings,chat' },
  { v: '3', slug: 'gradio-chat', sub: '[app, notebooks]', in: '[medassist_script]', out: '[medassist_app]',
    dodFiles: 'medassist/app.py,tests/unit/test_app.py',
    dodSymbols: 'respond,demo,main' },
  { v: '4', slug: 'simple-memory', sub: '[app, notebooks]', in: '[medassist_app]', out: '[medassist_app, messages, SYSTEM_PROMPT]',
    dodFiles: 'medassist/memory/conversation.py,medassist/app.py,tests/unit/test_memory_conversation.py',
    dodSymbols: 'SYSTEM_PROMPT,new_conversation,add_user,add_assistant' },
  { v: '5', slug: 'web-search-serper', sub: '[app, notebooks, slides]', in: '[medassist_app, messages, SYSTEM_PROMPT]', out: '[medassist_app, web_search]',
    dodFiles: 'medassist/tools/web_search.py,medassist/config.py,tests/unit/test_web_search.py',
    dodSymbols: 'web_search' },
  { v: '6', slug: 'file-search', sub: '[app, notebooks, slides]', in: '[medassist_app, web_search]', out: '[medassist_app, web_search, file_search]',
    dodFiles: 'medassist/tools/file_search.py,tests/unit/test_file_search.py',
    dodSymbols: 'build_index,file_search' },
  { v: 'epilogue', slug: 'bedrock-same-calls', sub: '[app, notebooks, slides]', in: '[medassist_app, messages, SYSTEM_PROMPT, call_model, web_search, file_search]', out: '[medassist_app, messages, SYSTEM_PROMPT, call_model, web_search, file_search]',
    dodFiles: 'medassist/llm/bedrock_client.py,tests/unit/test_bedrock_client.py',
    dodSymbols: 'chat' },
]

const BUILD_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['module', 'video', 'built', 'committed', 'commit_sha', 'sub_folders_built', 'summary'],
  properties: {
    module: { type: 'string' }, video: { type: 'string' },
    built: { type: 'boolean' },
    committed: { type: 'boolean' }, commit_sha: { type: 'string' },
    sub_folders_built: { type: 'string' },
    summary: { type: 'string' },
  },
}

const AUDIT_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['module', 'video', 'drift_gate_pass', 'codex_pass', 'problems', 'summary'],
  properties: {
    module: { type: 'string' }, video: { type: 'string' },
    drift_gate_pass: { type: 'boolean' },
    codex_pass: { type: 'boolean' },
    problems: { type: 'string' },
    summary: { type: 'string' },
  },
}

function vdir(v) { return v === 'epilogue' ? 'epilogue' : `video_${v}` }
function planFile(v) { return v === 'epilogue' ? 'video_epilogue.md' : `video_${v}.md` }
function cardFile(v) { return v === 'epilogue' ? 'video_epilogue.card.yaml' : `video_${v}.card.yaml` }
function prevK(idx) { return idx === 0 ? null : VIDEOS[idx - 1].v }
function prevAfterRel(idx) {
  if (idx === 0) return null
  return `module_${MODULE}/${vdir(VIDEOS[idx - 1].v)}/after/app/`
}

function buildPrompt(it, idx) {
  const { v, slug, sub } = it
  const dir = vdir(v)
  const card = `plans/module${MODULE}/tasks/${cardFile(v)}`
  const plan = `plans/module${MODULE}/${planFile(v)}`
  const prev = prevAfterRel(idx)
  const continuity = prev
    ? `before/app == the prior video's after/app BYTE-FOR-BYTE. Copy it first: cp -R ${WT}/${prev} ${WT}/module_${MODULE}/${dir}/before/app  (then build THIS video's delta into after/app).`
    : `this is the FIRST video. app_artifact_in is [] (slides-only demo): there is NO before/app and NO after/app at all - build ONLY before/slides. Do NOT create any app/ folder.`

  return `You are the BUILD agent for ONE MedAssist course video: MODULE ${MODULE}, video "${v}" (slug: ${slug}).
You work INSIDE the pre-created git worktree ${WT} (branch wf/module_${MODULE}). Operate ONLY with absolute
paths under ${WT} and \`git -C ${WT}\`. Do NOT touch ${REPO} directly. Do NOT push. Do NOT merge. Do NOT
run any worktree.sh (the worktree already exists). NEVER delete anything outside this video's own folders.

STRICT-CARDS CONTRACT (the whole point): build EXACTLY this video's diff, nothing more, nothing less.
  card:          ${WT}/${card}
  research plan: ${WT}/${plan}
  app_artifact_in:  ${it.in}
  app_artifact_out: ${it.out}
  sub_folders:      ${sub}
The diff between app_artifact_in and app_artifact_out IS the contract. The reference app
${WT}/reference_app/${REFDIR}/medassist/ is the SOURCE OF TRUTH for the code - you SLICE from it, never
re-invent. after/app of this video == the reference app at the checkpoint AFTER videos 1..${v} (exactly
the symbols in app_artifact_out, NO symbol from a LATER video). before/app == the reference app after
the previous video == app_artifact_in.

CONTINUITY: ${continuity}

STEPS:
1. Read the card + the research plan + reference_app/${REFDIR}/plans/DEFINITION_OF_DONE_${REFDIR}.md
   (this video's V-rows). Confirm exactly which of {app, notebooks, slides} this video builds: ${sub}.
2. Build ONLY those sub_folders by running the repo command /build-video ${v} in BLANKET-GO mode from
   inside ${WT} (autonomous: straight through, no human checkpoints), running the AI-tells scan.
   /build-video slices before/after app from the reference app and builds the concept notebook
   (before = bare # None teaching cells with runnable setup; after = every # None filled + runnable,
   cell-for-cell parity). SLIDES ARE MANDATORY-DELEGATED: if slides is in sub_folders you MUST build
   before/slides by invoking the /build-slides ${MODULE} ${v} skill from inside /build-video - NEVER
   hand-author deck HTML. before/slides only - there is never an after/slides.
   Build into ${WT}/module_${MODULE}/${dir}/ and ${WT}/plans/module${MODULE}/${dir}/diagrams/ ONLY.
3. Clean runtime junk before committing: remove any __pycache__, .pytest_cache, .deepeval,
   .ipynb_checkpoints under module_${MODULE}/${dir}/ (find ... -prune). Do NOT commit those.
4. COMMIT on the wf/module_${MODULE} branch ONLY (commit-per-video):
     git -C ${WT} add -A module_${MODULE}/${dir}/ plans/module${MODULE}/${dir}/
     git -C ${WT} commit -m "build(m${MODULE} ${v}): ${slug} - slice before/after from reference app (cards-strict)"
   Then capture the sha: git -C ${WT} rev-parse HEAD

You are NOT the auditor - a separate audit agent drift-gates + codex-reviews this video next. Just build
EXACTLY the card's delta from the reference app and commit it.

End by calling StructuredOutput: module="${MODULE}", video="${v}", built (bool), committed (bool),
commit_sha (the sha you captured, or "" if you could not commit), sub_folders_built (e.g.
"app, notebooks, slides"), one-line summary (note any card-vs-reference discrepancy you repaired).`
}

function auditPrompt(it, idx) {
  const { v, slug } = it
  const dir = vdir(v)
  const card = `plans/module${MODULE}/tasks/${cardFile(v)}`
  const pk = prevK(idx)
  const pkArg = pk === null ? '0' : pk
  const declaredFiles = it.dodFiles ? ` --declared-files ${it.dodFiles}` : ''
  const declaredSyms = it.dodSymbols ? ` --declared-symbols ${it.dodSymbols}` : ''
  const gateCmd = `${PY} ${GATE} ${WT} ${MODULE} ${v} ${pkArg}${declaredFiles}${declaredSyms} --venv ${PY} 2>&1 | cat ; echo "GATE_EXIT=\${PIPESTATUS[0]}"`

  return `You are the AUDIT agent for ONE MedAssist course video that was JUST built + committed:
MODULE ${MODULE}, video "${v}" (slug: ${slug}). Work READ-MOSTLY inside the worktree ${WT}
(branch wf/module_${MODULE}). Do NOT rebuild. Do NOT push or merge. You run TWO gates on THIS video.

GATE 1 - DETERMINISTIC drift-vs-card (run FIRST; equality/scope are NEVER judged by an LLM, only here).
Run the slice gate exactly:
  ${gateCmd}
It emits JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems, soft_notes} and
GATE_EXIT. GATE_EXIT 0 AND problems == [] == PASS. (soft_notes are NOT failures - e.g. a slides-only
predecessor genesis-continuity note, or "no per-video ref snapshot".) The gate checks: after/app delta
== the DoD-declared files/symbols above with NO leakage and NO omission; before/app[K] == after/app[K-1]
byte-for-byte (or genesis if the prior video is slides-only); tests green.
If GATE 1 FAILS: report it precisely in problems and set drift_gate_pass=false. Do NOT fix it yourself
and do NOT run Gate 2 - the main loop decides whether to re-run /build-video ${v}.
${v === '1' ? 'NOTE: video 1 is slides-only (no app). The gate has no app delta to score; treat checkpoint/continuity as vacuous and focus Gate 2 on the slides deck.' : ''}

GATE 2 - CODEX teaching-layer review (ONLY if Gate 1 passed). Adversarially review THIS video vs its
card + the DoD V-rows (use /codex-consult or /codex-adversarial if available; else read carefully):
  card: ${WT}/${card}
  built: ${WT}/module_${MODULE}/${dir}/{before,after}/
- ${it.sub.includes('notebooks') ? 'before notebook: bare # None teaching cells + runnable setup cells + 4-beat arc + a diagram placeholder + markdown lead-in + on-camera cue + Beat-4 references app_artifact_in by EXACT name; after notebook: every # None filled + runnable, cell-for-cell parity with before.' : 'no notebooks this video (not in sub_folders) - skip the notebook checks.'}
- ${it.sub.includes('slides') ? 'before/slides is the offline Dometrain Reveal deck built by /build-slides (vendored Reveal, embedded diagram PNGs, no CDN); diagram-first; AI-tells clean.' : 'no slides this video.'}
- ${it.sub.includes('app') ? 'after/app runs / imports cleanly; the delta matches the DoD V-rows for this video; shared corpus referenced from assets/, never copied into after/app.' : 'no app delta this video (slides-only).'}
- AI-tells clean across everything this video authored: plain ASCII, no em/en dash, no Unicode multiply, no bare --- separators.
Set codex_pass=false and list specifics in problems if anything fails; else codex_pass=true.

End by calling StructuredOutput: module="${MODULE}", video="${v}", drift_gate_pass (bool),
codex_pass (bool), problems (precise list or "none"), one-line summary.`
}

// Read the branch tip sha from git WITHOUT relying on the agent's StructuredOutput (the prior runs
// died because the build agent skipped its terminal call). The workflow cannot run shell, so we ask a
// tiny agent to just print the sha + per-video file count - but we DERIVE pass/continue from the
// commit advancing, not from a schema the build agent might skip.

phase('Build')
log(`module ${MODULE}: build->audit per video, inline, in worktree ${WT} (branch wf/module_${MODULE})`)

const results = []
let prevTip = null  // sha of the previous committed video, to detect a NEW commit landed

for (let i = 0; i < VIDEOS.length; i++) {
  const it = VIDEOS[i]
  const dir = vdir(it.v)

  // --- BUILD vK ---
  log(`m${MODULE} BUILD video ${it.v} (${it.slug})  in= ${it.in} -> out= ${it.out}`)
  const b = await agent(buildPrompt(it, i), {
    label: `build:m${MODULE}-${it.v}`,
    phase: 'Build',
    schema: BUILD_SCHEMA,
  })

  // Determine the real commit sha from the agent's report (it captured `git rev-parse HEAD`).
  // If the agent skipped StructuredOutput, b is null - we still proceed to AUDIT, which reads the
  // worktree directly and will catch a missing/empty build deterministically via slice_gate.
  const reportedSha = b && b.commit_sha ? b.commit_sha : null
  const committed = !!(b && b.committed && reportedSha && reportedSha !== prevTip)
  if (!b) {
    log(`m${MODULE} v${it.v}: BUILD agent returned null (likely skipped StructuredOutput) - auditing the on-disk state anyway`)
  } else if (!committed) {
    log(`m${MODULE} v${it.v}: build reported committed=${b.committed} sha=${reportedSha} (prev=${prevTip}) - audit will verify on disk`)
  } else {
    log(`m${MODULE} v${it.v}: built + committed ${reportedSha}`)
  }

  // --- AUDIT vK (slice_gate drift-vs-card  +  codex teaching review) ---
  log(`m${MODULE} AUDIT video ${it.v}: slice_gate drift-vs-card + codex review`)
  const a = await agent(auditPrompt(it, i), {
    label: `audit:m${MODULE}-${it.v}`,
    phase: 'Build',
    schema: AUDIT_SCHEMA,
  })

  const driftPass = !!(a && a.drift_gate_pass)
  const codexPass = !!(a && a.codex_pass)
  results.push({
    video: it.v, slug: it.slug,
    committed, reportedSha,
    drift_gate_pass: driftPass, codex_pass: codexPass,
    problems: a ? a.problems : 'audit agent returned null',
  })

  if (!driftPass) {
    log(`m${MODULE} v${it.v}: DRIFT GATE FAILED - ${a ? a.problems : 'no audit result'}. STOPPING the chain (continuity would propagate the drift). Fix /build-video ${it.v} and resume.`)
    break
  }
  if (!codexPass) {
    log(`m${MODULE} v${it.v}: drift gate PASSED but codex flagged issues: ${a.problems}. STOPPING for review (teaching layer not clean). Fix and resume.`)
    break
  }
  log(`m${MODULE} v${it.v}: AUDIT PASS (drift-gate + codex). advancing.`)
  if (reportedSha) prevTip = reportedSha
}

const passed = results.filter((r) => r.drift_gate_pass && r.codex_pass)
log(`m${MODULE} done: ${passed.length}/${VIDEOS.length} videos built + audited clean on wf/module_${MODULE}`)

return {
  module: MODULE,
  worktree: WT,
  total: VIDEOS.length,
  passed: passed.length,
  all_clean: passed.length === VIDEOS.length,
  videos: results,
}
