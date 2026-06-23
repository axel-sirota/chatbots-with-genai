# Plan: Module 1 research clean re-run + MedQA dataset setup + CORE_TECHNOLOGIES manifest

Date: 2026-06-22
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Authoritative model: repo CLAUDE.md (module -> video; before/after x app/notebooks/slides).

## Decisions locked this session (Axel)
- Scope: BOTH (finish/clean the Module 1 research workflow + set up the dataset).
- Approach: CLEAN RE-RUN (supersedes "recover then re-verify"). Teardown all worktrees/branches,
  drop scattered plans, regenerate all 7 plans (v1..v6 + epilogue) from zero.
- Bad commits on main: A1 - leave history, add ONE cleanup commit removing stray worktree-path files.
- Workflow tool: AUTHORIZED this turn (parallel agents, one worktree per video).
- Corpus: MedQA 18-textbook set. Layout: gitignored assets/medical_textbooks/.

## Supersedes
- plans/2026-06-21-module1-research-workflow.md (stalled mid-flight)
- plans/2026-06-22-module1-research-CLEAN-RERUN.md (this folds it in + adds dataset + manifest)

## Validated facts (web searches this turn, per pre-planning protocol)
1. Corpus identity/license: MedQA 18 English USMLE textbooks (Jin et al.). HF mirror
   MedRAG/textbooks = same corpus, 125,847 chunks, RecursiveCharacterTextSplitter <=1000 chars,
   fields id/title/content/contents. MedQA code/packaging is MIT (jind11/MedQA); the 18 textbooks
   are COPYRIGHTED, research-use only. HF card shows NO license tag. -> gitignore raw txt; point
   learners at the HF mirror; cite Xiong et al. 2024 (arXiv:2402.13178).
2. Git recovery NOT needed (clean re-run), but teardown uses git worktree remove/prune + branch -D.
3. v6 FAISS recipe: all-MiniLM-L6-v2 (384d), recursive ~500char/100 overlap (or reuse HF 1000-char
   chunks), faiss.normalize_L2 + IndexFlatIP (cosine), metadata store (id/title), k=10 -> top 3-5.
4. Epilogue Bedrock KB: S3 data source -> KB auto chunk/embed/store; Titan Embeddings v2;
   vector store OpenSearch Serverless or S3 Vectors (GA 2025-12-02). Mirrors local FAISS flow.
5. Asset folder pattern: assets/medical_textbooks/.gitignore = `*` + `!.gitignore` + `!README.md`,
   plus a committed README.md (provenance + HF download steps). One file does keep+ignore.

## PREREQUISITE (blocks re-verify): create plans/CORE_TECHNOLOGIES_AND_DECISIONS.md
/verify-research hard-stops if this manifest is absent (it currently IS absent). So it must exist
before any /verify-research call. It is also the home for the corpus decision. Content:
- Course stack summary (from CLAUDE.md: OpenAI+LiteLLM, hand-loop->LangGraph, mem0, serper,
  FAISS->Pinecone/Haystack->Bedrock KB, PEFT/LoRA, Gradio, HF Spaces->ECS, Langfuse, DeepEval).
- Corpus decision: MedQA 18-textbook set; assets/medical_textbooks/ (gitignored); HF mirror
  MedRAG/textbooks as the learner load path; license note (MIT packaging, copyrighted content,
  research-use, not redistributed); v6 uses FAISS-local, epilogue uses Bedrock KB on the same corpus.
- AI-tells rule restated (plain ASCII).

## Confirmed video list (GATE 1, carried over - no re-confirm)
v1 finished-demo (slides) | v2 first-call-automation (app+nb+slides, merges source V2+V3) |
v3 gradio-chat (app+nb) | v4 simple-memory (app+nb, ADD concept notebook) |
v5 web-search-serper (app+nb+slides) | v6 file-search (app+nb+slides) |
epilogue bedrock-same-calls (app+nb+slides).
Continuity chain: each video K app_artifact_in == video K-1 app_artifact_out.

## Execution order (all sequential tool calls; Workflow tool spawns the parallel agents)
### Phase 0 - Dataset setup (do first, independent, low-risk)
1. Create assets/medical_textbooks/ with .gitignore (`*` / `!.gitignore` / `!README.md`) + README.md
   (provenance, 18 titles, HF mirror link, copyright/research-use note, local copy instructions).
2. Copy the 18 en/*.txt from the Dropbox path into assets/medical_textbooks/ (gitignored; for local
   build/use only). Source: ~/Library/CloudStorage/Dropbox/Used in Trainings/Linkedin/textbooks/en/
3. Verify: git status shows only assets/medical_textbooks/.gitignore + README.md as additions
   (the .txt are ignored). du -sh confirms ~85MB present locally.

### Phase 1 - Manifest (prerequisite for verify)
4. Write plans/CORE_TECHNOLOGIES_AND_DECISIONS.md (content above).

### Phase 2 - Teardown (clean git state)
5. git worktree remove --force wf/module_1/research_video_4 (and _5, _6).
6. Remove stale on-disk worktree dirs research_video_1, _3, _epilogue (worktree remove --force, or
   rm -rf only after confirming each holds only regenerable plan files).
7. git worktree prune.
8. git branch -D wf/module_1/research_video_4 _5 _6 (and _epilogue if it exists as a branch).
9. ONE cleanup commit (A1): remove the stray wf/module_1/research_video_*/ tracked files from main.
10. Clear any uncommitted plans/module1/ working-tree content so plans/module1/ starts empty.
11. Verify clean: git worktree list = only main; git branch = only main; plans/module1/ empty/absent;
    wf/ empty/absent; git status otherwise clean.

### Phase 3 - Research workflow (Workflow tool, one worktree per video)
12. Phase A (7 agents, parallel via Workflow): each works in wf/module_1/research_video_<K>, runs
    /run-research-video <K> then /verify-research <K>, re-running until verify PASSES, injecting the
    "very descriptive" requirement (slide-by-slide content; cell-by-cell notebook with # None /
    filled + <!-- on camera --> cues + <!-- DIAGRAM --> placeholders; exact app in/out + narrative).
    Writes ONLY plans/module1/video_<K>.md (disjoint -> parallel-safe). v6 + epilogue cite the
    corpus + the validated FAISS / Bedrock-KB specifics from the manifest.
13. Phase B (1 reconcile agent): pull every plans/module1/video_<K>.md back to main, check the
    continuity chain in order, AI-tells scan, report drift. Does NOT create cards.

### Phase 4 - Index (orchestrator owns it)
14. Write plans/module1/INDEX.md: research+verified [x] per video; card+build [ ].

## NOT in this pass
- No cards/transitions (that is /workflow-plan <module>, GATE 2 - later).
- No notebooks/apps/slides built (that is /build-module / /build-video).
- No terraform, no supabase. The .txt corpus is never committed.

## Verification at end
- assets/medical_textbooks/ exists; only .gitignore + README.md tracked; 18 .txt present locally, ignored.
- plans/CORE_TECHNOLOGIES_AND_DECISIONS.md exists with the corpus decision.
- git worktree list = only main; git branch = only main (+origin).
- plans/module1/video_1.md .. video_6.md + video_epilogue.md all exist on main, all PASSED /verify-research.
- Continuity chain holds across all 7.
- plans/module1/INDEX.md written: research+verified [x], card+build [ ].
- AI-tells clean (plain ASCII, no em/en dash, no unicode x, no bare ---) in every authored file.
- No module_1/ artifact created; no cards created.
