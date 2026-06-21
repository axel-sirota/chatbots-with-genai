# Plan: Adapt notebook commands to the recorded-course methodology

Date: 2026-06-20
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Status: APPROVED scope by Axel (methodology Q&A complete). Plan written before execution per CLAUDE.md.

## Why
This is a Dometrain course recorded on camera. Axel reads the notebook while talking and
fills code live in Colab. So the old "prefilled demo + 3 lab tiers + stretch labs + safety
nets for students" model does NOT apply. Notebooks are a recording scaffold: markdown +
heavy diagrams + deliberately-blank `# None` code cells Axel fills live, with a solution
notebook as his on-camera fill reference.

## Locked methodology (the new contract)

### 4-beat arc, EVERY concept (replaces old problem/diagram/demo/lab-tiers)
1. Beat 1 - Problem: markdown problem statement + HTML-comment narration cue. Naive/broken
   runnable code OPTIONAL (include only when the pain is worth showing live).
2. Beat 2 - Diagram: `<!-- DIAGRAM: ... -->` placeholder. THE primary explanatory device.
   Diagram-first, every concept. This is where the concept is taught visually.
3. Beat 3 - Lab simple = ISOLATED DEMO: a small standalone `# None` live-fill example of the
   concept in isolation. NOT the project.
4. Beat 4 - Lab complex = THE CHATBOT: `# None` live-fill, less guided, ALWAYS advances the
   medical-knowledge chatbot. Must reference prior topics' chatbot artifact by EXACT name
   (enforced continuity).

### Cell mechanics
- Teaching code cells ship as bare `# None` (max blank canvas). NO `# YOUR CODE`, NO tiers,
  NO Tier-3 signature-only, NO stretch labs.
- Setup cells (pip install, imports, data load, API keys) are ALWAYS fully runnable in BOTH
  notebooks. Only conceptual/teaching code is `# None`.
- Each `# None` cell is preceded by: a "what we're about to build" markdown lead-in + an
  HTML-comment narration cue (`<!-- on camera: ... -->`) for Axel.
- Exercise <-> Solution are CELL-FOR-CELL IDENTICAL: same markdown, diagrams, order; the only
  difference is exercise has `# None` where solution has the real, filled, runnable code.
  Solution is Axel's on-camera reference (he reads it to fill correctly while recording).
- Speaker/narration notes: HTML comments only (invisible in rendered Colab).

### Stack (replaces SageMaker / Barclays S3)
- Environment: Google Colab (deploy chapters at the very end use Bedrock).
- LLM: OpenAI (chat completions). Keep OpenAI as the LLM provider; specific model id is a
  /init-course manifest TODO (default to a current OpenAI chat model). The getpass OPENAI key
  pattern stays. Do NOT assume Anthropic; do NOT hard-gate "gpt-4o exactly".
- Libraries: Hugging Face (transformers + datasets), PyTorch, pandas, PEFT (fine-tuning),
  LangGraph (agent part), FAISS (knowledge base / retrieval), later Bedrock (managed KB + deploy).
- Project capstone: medical-knowledge chatbot, built cumulatively across topics.
- Exact medical dataset: leave as /init-course TODO placeholder; bake in the library stack
  above + OpenAI-as-LLM as the defaults.

### Strip everywhere (old-course residue)
- "SageMaker", "ml.t3.medium", "execution role", "get_execution_role", SAGEMAKER_LESSONS_LEARNED
- KEEP OpenAI as the LLM, but soften "gpt-4o EXACTLY" hard-gate to "an OpenAI chat model (id
  per manifest)"; drop the rigid "OpenAI-only alignment" CHECK framing and any anthropic/claude
  assumption text. OpenAI stays; the brittle exact-model assertion goes.
- "barclays-prompt-eng-data" S3 bucket; "Barclays" scenario references
- "Customer Service Assistant" capstone -> "medical-knowledge chatbot"
- Lab Tier 1/2/3, stretch labs, "one Tier 2 per day", "Tier 3 last topic of day"
- Safety-net cells (students no longer run partial notebooks; Axel fills live). REMOVE the
  safety-net concept entirely from build + validate + verify.
- "Day 1: topics 1-3 / Day 2 / Day 3" rigid day model -> neutral topic sequencing (course is
  recorded, not a 3-day live class). Keep per-topic timing as a rough recording estimate only.
- numpy<2 pin: keep as a Colab-compatibility note but make it advisory, not a hard gate
  (verify it still applies for the HF/torch stack via /research at research time, not assert blindly).

## Files to change (sequential, one Write/Edit per block)

1. commands/build-topic-notebook.md  (HEAVY rewrite)
   - Replace Core Teaching Principles section: new 4-beat arc; remove lab tiers; `# None` rule;
     setup-always-runnable; exercise<->solution identical; narration-cue lead-ins.
   - Rewrite "Notebook Structure": header cells (Colab, not SageMaker); per-concept = 4 beats;
     diagram cell is primary. Closing cell bridges chatbot to next topic.
   - Rewrite "Exercise vs Solution Notebooks": cell-for-cell identical; `# None` vs filled;
     remove safety-net subsection.
   - Rework-mode + cell_id protocol + 5-cell checkpoints + save-state: KEEP (still good).
   - Replace validate_notebooks.py invocations to match new validator contract.
   - Rewrite Checklist to the new contract.
   - Environment line: "always sagemaker" -> "always Google Colab (Bedrock only in deploy topics)".

2. commands/run-research-topic.md  (HEAVY rewrite)
   - Pre-work reading: drop SAGEMAKER_LESSONS_LEARNED; keep CORE_TECH + DEFINITION_OF_DONE.
   - 3 intro questions: replace "Barclays-specific" with "medical-domain context / clinical
     accuracy constraints".
   - Cycle 3: new 4-beat arc (problem / diagram / isolated-demo `# None` / chatbot `# None`).
   - Cycle 4: retitle from "Lab Difficulty and Stretch Labs" to "Isolated-demo vs Chatbot-build
     calibration + continuity": ensure Beat 3 is genuinely isolated, Beat 4 genuinely advances
     the chatbot and names the prior artifact. Drop stretch/tier/safety-net.
   - Cycle 5: wrap-up names the chatbot component built; drop rigid Day model.
   - Plan File Structure: Key decisions -> Colab + the locked library stack; Beat-4 continuity
     field ("Chatbot artifact in: <var/func names carried in and out>").
   - Non-negotiables + checklist: swap tier/stretch/safety-net for `# None`/diagram-every-concept/
     Beat-4-continuity. Keep AI-tells ASCII rule and /research-every-cycle rule.
   - CYCLE TRACKER labels updated.

3. commands/verify-research.md  (MEDIUM rewrite)
   - Check 5 four-beat arc: redefine beats (problem opt-code / diagram / isolated `# None` /
     chatbot `# None`).
   - Check 7 "Lab tiers" -> "Beat 3/4 shape": Beat 3 isolated `# None`, Beat 4 chatbot `# None`.
   - Check 8 "Stretch labs" -> "Beat-4 chatbot continuity": every topic>1 Beat 4 references
     prior chatbot artifact by exact name (ENFORCED).
   - Check 9 "Safety-net cells" -> REMOVE (replace with "setup cells fully runnable" check).
   - Check 11 "OpenAI-only alignment" -> "Stack alignment": HF/torch/PEFT/LangGraph/FAISS/Bedrock;
     no SageMaker; model left to manifest.
   - Check 12 branding: drop Barclays-allow note; keep no-training-company branding.
   - Report table rows renamed to match.

4. commands/validate-notebooks.md  (MEDIUM rewrite)
   - Exercise checks: every teaching code cell is bare `# None` and genuinely blank (no leaked
     solution); setup cells fully runnable; diagram placeholder per concept; 4-beat arc;
     remove tier/stretch/safety-net language.
   - Solution checks: matching teaching cell is FILLED + runnable; no `# None` left in teaching
     cells; cell-for-cell parity with exercise (same count, same types, same markdown).
   - Both: AI-tells (keep); drop numpy<2 hard gate to advisory; replace "gpt-4o only" with the
     stack note; drop SageMaker.
   - Pair check: identical structure, exercise `# None` <-> solution filled.
   - Note: validate_notebooks.py does not exist in this repo yet -> mark the script-backed
     commands as "script TODO" (the markdown checks are authoritative until the script is ported).

5. commands/build-week-notebook.md + commands/run_research_week.md  (PARALLEL variants)
   - Apply the SAME transformations as their topic counterparts (these are the PE-repo "week"
     variants of the GFD "topic" commands). Keep them as week-scoped but same methodology.

6. commands/audit-notebook.md + commands/audit.md  (LIGHT)
   - Update any four-beat / tier / SageMaker / Customer-Service references to the new contract.

7. settings.json notes  (LIGHT)
   - Update the "Pipeline:" note line to the new arc/stack vocabulary. No behavior change.

## NOT changing this pass
- skills/ (workflow-execute, workflow-plan, codex-*) - unrelated to notebook pedagogy.
- Hooks, permissions. No SDD infra added.
- build-diagrams.md - already compatible (diagram-first, one-at-a-time, ASCII-only). Only a
  tiny emphasis edit: "diagram is the primary explanatory device, one per concept minimum"
  and confirm path consistency (topic_<N>_<slug>/diagrams). Treat as LIGHT.

## Execution order
build-topic-notebook -> run-research-topic -> verify-research -> validate-notebooks ->
build-week-notebook -> run_research_week -> audit-notebook -> audit -> build-diagrams (light)
-> settings.json note. One file per block. Read-before-edit already done for the 5 core files;
read the week/audit variants before editing them.

## Verification at end
- grep the commands dir for residue that must be gone:
  SageMaker, sagemaker, gpt-4o, Barclays, barclays, "Customer Service", "Tier 1", "Tier 2",
  "Tier 3", "stretch", "safety-net", "safety net".
  (Some may legitimately remain in build-diagrams examples; review each hit, don't blind-delete.)
- grep for the new vocabulary present: "# None", "medical", "chatbot", "Colab", "diagram-first",
  "Beat 4", "FAISS"/"LangGraph"/"PEFT" stack note.
- Confirm exercise<->solution "cell-for-cell identical" rule appears in build + validate + verify.
- Confirm Beat-4 continuity enforcement appears in run-research-topic + verify-research.
