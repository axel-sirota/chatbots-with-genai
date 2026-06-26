# Module 6 build brief (TRANSITION.md)

## 🎯 Module identity

- Module number: 6
- Module title: Multi-Agent MedAssist (a conversational chatbot plus a researcher sub-agent with a typed handoff)
- Worktree: /Users/axelsirota/repos/chatbots-with-genai/wf/module_6
- Branch: wf/module_6 (the per-module worktree branch; the prompt calls it "module_6", the registered branch is wf/module_6)
- Video count: 11 (v1..v10 plus one epilogue)
- Reference app (source of truth for app code): reference_app/module6/ (REFDIR = module6)
- Course video folders: module_6/video_<K>/{before,after}/{app,notebooks,slides} (note: module_6 with underscore; reference_app/module6 with no underscore)

This brief tells the builder HOW Module 6 gets built, one video at a time, in continuity order. It does
NOT build anything. The runnable encoding of this same loop is
.claude/workflows/build-module6.workflow.js.

## 🎬 What Module 6 does (the teaching arc)

Module 6 splits the single integrated Module 5 agent into TWO agents: a conversational CHATBOT (the
inherited build_medassist agent) and a dedicated RESEARCHER sub-agent the chatbot calls only when a
question needs deep digging. The handoff is typed (ResearchRequest in, ResearchBrief out with
citations), gated by a delegation policy, and wrapped with timeout, budget, and a graceful fallback.
Gradio stays the live front end throughout; Module 6 changes what happens behind it. The module ends
scored in Gradio (deep plus simple probes) against the Module 4 single-agent baseline, then an
optional Bedrock epilogue runs both agents in-account.

## 📋 The ordered video list

Each video K below states: id, slug, title, sub_folders, app_artifact_in to app_artifact_out (from
the card), and the DoD declared files/symbols that define its delta (the scope the audit gate checks).
v1 is slides-only (NO APP DELTA): before/app == after/app == the finished Module 5 app, so it has no
declared app delta. The epilogue is a no-net-new-symbol migration (config repoint) whose only declared
new symbol is bedrock_retrieve.

### Video 1 - one-agent-not-enough  (NO APP DELTA, slides only)
- id: m6-v1
- title: When One Agent Is Not Enough
- sub_folders: [slides]
- app_artifact_in to out: build_medassist, build_agent, web_search, remote_retrieve, tool_spec, trace, budget_guard, check_input, check_output, respond (UNCHANGED in to out)
- DoD declared delta: NONE (concept slide; before/app == after/app == finished Module 5 app)
- DoD declared files: (none)
- DoD declared symbols: (none)

### Video 2 - single-agent-struggles  (adds the deep-research struggle probe)
- id: m6-v2
- title: Watch the Single Agent Struggle on Deep Research
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: ... respond -> ... respond, deep_probe, StruggleReport
- DoD declared files: medassist/agents/__init__.py, medassist/agents/struggle_probe.py, tests/unit/test_agents_struggle_probe.py
- DoD declared symbols: deep_probe, StruggleReport

### Video 3 - design-two-agent-split  (adds the handoff contract types)
- id: m6-v3
- title: Design the Two-Agent Split
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: (inherited Module 5 symbols + deep_probe) -> Citation, ResearchRequest, ResearchBrief (+ ResearchBrief.cited_sources)
- DoD declared files: medassist/agents/contract.py, tests/unit/test_agents_contract.py
- DoD declared symbols: Citation, ResearchRequest, ResearchBrief, ResearchBrief.cited_sources

### Video 4 - researcher-in-isolation  (adds the standalone researcher agent)
- id: m6-v4
- title: Build the Researcher Agent in Isolation
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: contract types -> RESEARCHER_PROMPT, RESEARCHER_TOOLS, build_researcher, research
- DoD declared files: medassist/agents/researcher.py, tests/unit/test_agents_researcher.py
- DoD declared symbols: RESEARCHER_PROMPT, RESEARCHER_TOOLS, build_researcher, research

### Video 5 - delegate-to-researcher-tool  (adds the chatbot delegate tool; the real demo)
- id: m6-v5
- title: Give the Chatbot a Delegate-to-Researcher Tool
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: research, build_researcher, contract types, build_medassist, default_tools, tool_spec, trace -> delegate_to_researcher, delegate_to_researcher_tool, delegate_to_researcher_spec, build_chatbot
- DoD declared files: medassist/agents/medassist.py, tests/unit/test_agents_delegate.py
- DoD declared symbols: delegate_to_researcher, delegate_to_researcher_tool, delegate_to_researcher_spec, build_chatbot

### Video 6 - when-to-delegate  (adds the delegation trigger policy)
- id: m6-v6
- title: Deciding When to Delegate to the Researcher
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: build_chatbot, delegate_to_researcher, answer, research, ResearchRequest, ResearchBrief, guarded_research -> should_delegate, _is_trivial, _TRIVIAL_CUES, _DEEP_CUES, _LONG_QUESTION_WORDS
- DoD declared files: medassist/agents/delegate_policy.py, tests/unit/test_agents_delegate_policy.py
- DoD declared symbols: should_delegate, _is_trivial, _TRIVIAL_CUES, _DEEP_CUES, _LONG_QUESTION_WORDS

### Video 7 - typed-handoff  (enforces the typed contract on the delegate path)
- id: m6-v7
- title: Passing Context and Returning a Structured Brief
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: should_delegate, delegate_to_researcher, research, ResearchRequest, ResearchBrief, Citation -> delegate_to_researcher (model_dump/model_validate path), _format_brief
- DoD declared files: medassist/agents/medassist.py (changed), tests/unit/test_agents_typed_handoff.py
- DoD declared symbols: delegate_to_researcher, _format_brief

### Video 8 - errors-timeouts-cost-two-agents  (timeout, budget, fallback around the researcher)
- id: m6-v8
- title: Errors, Timeouts, and Cost Across Two Agents
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: research, contract types, delegate_to_researcher, budget_guard, BudgetConfig -> guarded_research, _fallback_brief, DEFAULT_TIMEOUT_S, DEFAULT_RESEARCH_BUDGET
- DoD declared files: medassist/agents/researcher_guard.py, tests/unit/test_agents_researcher_guard.py
- DoD declared symbols: guarded_research, _fallback_brief, DEFAULT_TIMEOUT_S, DEFAULT_RESEARCH_BUDGET

### Video 9 - observability-two-agents  (the cross-agent trace)
- id: m6-v9
- title: Observability Across Two Agents
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: trace machinery + delegate path -> ... plus delegate_span, researcher_span, find_span
- DoD declared files: medassist/observability/trace.py (changed), tests/unit/test_two_agent_trace.py
- DoD declared symbols: delegate_span, researcher_span, find_span

### Video 10 - two-agent-scored  (the two-agent Gradio scorecard)
- id: m6-v10
- title: Run the Two-Agent MedAssist in Gradio, Scored
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: trace + delegate path -> ... plus TWO_AGENT_PROBES, score_two_agent, TwoAgentRow, run_two_agent_scorecard
- DoD declared files: medassist/eval/probes.py (changed), medassist/eval/scorecard.py, medassist/app.py (changed), tests/unit/test_two_agent_scorecard.py
- DoD declared symbols: TWO_AGENT_PROBES, score_two_agent, TwoAgentRow, run_two_agent_scorecard

### Epilogue - both-agents-bedrock  (both agents in-account on Bedrock)
- id: m6-epilogue
- title: Both Agents on Bedrock
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: the full Module 6 symbol set -> the same set plus bedrock_retrieve (config repoints both models and retrieval at Bedrock; agents and handoff unchanged)
- DoD declared files: medassist/config (changed), medassist/rag/bedrock.py (or equivalent), tests/unit/test_both_agents_bedrock.py
- DoD declared symbols: bedrock_retrieve

## 🔁 THE BUILD LOOP (the heart)

Strictly sequential, one video at a time, in the order above. For each video K:

1. BUILD video K
   - Run /build-video K in BLANKET-GO inside /Users/axelsirota/repos/chatbots-with-genai/wf/module_6.
   - It slices before/app and after/app from reference_app/module6 per the card diff: before/app[K] is
     carried from after/app[K-1] byte-for-byte; after/app[K] = before/app[K] plus exactly this video's
     declared delta (the delta CONTENT comes verbatim from reference_app/module6; if a file is in a
     later form, slice it back to this video's form).
   - It builds the concept notebook: before/notebooks ships every teaching cell as a bare # None with a
     runnable setup (imports, key load) and a markdown lead-in plus an HTML on-camera cue per # None;
     after/notebooks fills every # None and is cell-for-cell identical to before (parity).
   - If the card sub_folders includes slides, /build-video MUST delegate to /build-slides 6 K (the
     offline Dometrain Reveal deck: vendored reveal plus embedded diagram PNGs, NO CDN, NO live
     mermaid). Slides live on the before side ONLY (before/slides), never after/slides.
   - Build ONLY the card sub_folders. v1 is slides-only (no app, no notebooks). v2..v10 and the
     epilogue are [app, notebooks, slides].
   - Clean runtime junk before committing: remove __pycache__, *.pyc, .pytest_cache,
     .ipynb_checkpoints (these are never tracked, never defects).

2. COMMIT video K on wf/module_6
   - git -C /Users/axelsirota/repos/chatbots-with-genai/wf/module_6 add module_6/<dir> plans/module6/<dir>/diagrams
   - git -C /Users/axelsirota/repos/chatbots-with-genai/wf/module_6 commit -m "build(m6 K): <slug>"
   - The commit is the durable checkpoint. Git is the source of truth, not any agent return value.

3. AUDIT video K AGAINST ITS CARD (two checks)
   - GATE 1 (deterministic, slice_gate.py): run the drift-vs-card gate with the DoD declared
     files/symbols for video K:
       /Users/axelsirota/.venv/ai-global/bin/python3 \
         /Users/axelsirota/repos/chatbots-with-genai/wf/module_6/.claude/skills/workflow-execute/scripts/slice_gate.py \
         /Users/axelsirota/repos/chatbots-with-genai/wf/module_6 6 K prevK \
         --course-dir /Users/axelsirota/repos/chatbots-with-genai/wf/module_6 \
         --venv /Users/axelsirota/.venv/ai-global/bin/python3 \
         --declared-files "<f1,f2>" --declared-symbols "<s1,s2>" [--last for the epilogue]
     It prints JSON {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]}
     and exits 0 (pass) or 2 (fail). PASS = exit 0 AND problems == []. Soft notes (for example a
     slides-only genesis-continuity note, a missing per-video ref snapshot, or a missing declared set
     note) are NOT failures.
   - GATE 2 (teaching-layer review): judge the COMMITTED tree (not disk) against the card and the DoD
     V-rows: app slice correct, notebook 4-beat with bare # None in before and filled in after with
     parity, slides present, AI-tells clean (no em dash, no en dash, no Unicode multiply, no bare ---
     separators). Judge only git-tracked files; ignore runtime artifacts.

4. ADVANCE or STOP
   - If the video MATCHES its card (both gates PASS) -> CONTINUE to video K+1; set prevK = K.
   - If NOT -> STOP at this video. Do not advance: a broken video corrupts every later carry
     (before/app[K+1] would inherit the drift). The history up to the last good video is clean and
     committed; fix the failing video, then resume from git at the last build(m6 K) commit.

5. After the LAST video (the epilogue, run with --last on the gate), the module is done: run one
   module-level audit plus the DoD-increment reconcile (every per-video V-row satisfied, M6-A..M6-L
   green, the two-agent topology present and typed, nothing from Modules 1-5 regressed), then FINISH.

## 🔗 The continuity rule

- before/app[K] == after/app[K-1] byte-for-byte (excluding runtime artifacts). slice_gate checks this
  as continuity_ok.
- v1 is slides-only and has no app; v2 is the GENESIS app video (before/app[v2] = the finished
  Module 5 app at reference_app/module5, carried forward; the gate emits a soft genesis-continuity
  note that is NOT a failure).
- The chain is SEQUENTIAL within the module: each after/app feeds the next before/app. Per-video
  parallelism is forbidden (the byte-for-byte carry makes video K+1 depend on video K). Parallelism is
  only BETWEEN modules (separate worktrees, one per module).

## ⏪ Resume rule

The last build(m6 K) commit on wf/module_6 is the resume point. Never rebuild a committed video. To
resume, read git log for the latest build(m6 ...) commit, set prevK to that video, and start the loop
at the next video. A repair re-commits the same video in place; both gates re-run after a repair.
