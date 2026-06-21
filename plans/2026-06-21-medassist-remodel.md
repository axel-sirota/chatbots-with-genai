# Plan: Remodel the repo into the MedAssist course (module/video, before/after)

Date: 2026-06-21
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Status: ARCHITECTURE - written for Axel's approval. This session = plan + scaffold Module 1
skeleton ONLY. No old_version move, no toolkit rewrite, no content build until approved.

## Why
The course is being rebuilt as MedAssist: one medical-assistant app built incrementally across
8 modules (+ optional 6.5), each module a sequence of videos, each module ending scored in a
Gradio UI, each with a Bedrock epilogue (the in-AWS / HIPAA path). The plans live in
new_version/plans/MedAssist_Module_*.md. This is a STRUCTURAL remodel, not a content swap:
the unit is module -> video (not topic), and the artifact is an evolving APP plus concept
notebooks and HTML slides, not Colab exercise/solution notebook pairs.

## Locked decisions (from Axel, this session)

### Artifact model - per video
Each `module_<N>/video_<K>/` has two sides:
- `before/` = what the learner STARTS the video with:
  - `before/app/`     = the MedAssist code up to (NOT including) this video's work
  - `before/notebooks/` = concept notebook(s), UNSOLVED (the `# None` live-fill model), used to
    explain the concept/issue this video tackles
  - `before/slides/`  = the HTML concept deck we generate and present for this video (slides live
    on the BEFORE side only - they are teaching material you present, not something filled in)
- `after/` = the RESULT of the video:
  - `after/app/`      = the MedAssist code AFTER this video's work (the "solution" app state)
  - `after/notebooks/` = the SAME notebook(s), SOLVED (filled, runnable reference)
  - (no `after/slides/` - slides are not "filled in", so they do not get an after copy)

A video omits any sub-folder it does not use:
- a slide/demo-only video has only `before/slides/` (no app, no notebooks)
- a no-concept video (e.g. pure Gradio wiring) has no `notebooks/` and no `slides/`, just app
- the app is a FULL self-contained copy in each before/ and after/ (each video folder runs on its
  own). `before/app/` of video K == `after/app/` of video K-1.

### Naming and layout
- Module/video unit: `module_<N>` / `video_<K>`. Video counts per module are NOT hardcoded
  anywhere in the toolkit (Axel has not fixed them yet).
- The module tree lives at the REPO ROOT: `module_1/`, `module_2/`, ... (NOT under new_version/).
- The plans stay at `new_version/plans/`.
- Epilogue: `module_<N>/epilogue/` is ONE video -> single `before/` + `after/`
  (before = app at end of the module on OpenAI; after = migrated to Bedrock) + a Bedrock-API
  concept notebook + `before/slides/` (Bedrock HTML deck). No video_E1/E2/E3 split.

### Old course
- Move existing course material into `old_version/`: `notebooks/`, `medical-rag-chatbot/`,
  `ecs-deployment/`. CARE:
  - `medical-rag-chatbot/` is a git SUBMODULE (url git@hf.co:spaces/axelsirota/medical-rag-chatbot,
    tracked in .gitmodules). Moving it requires `git mv` + editing `.gitmodules` path, not a plain mv.
  - `ecs-deployment/` contains `terraform.tfstate` + `.backup`. NEVER delete or damage .tfstate
    (global rule). The move must preserve them byte for byte.
- This MOVE is NOT done in this session. It is staged as its own step for after plan approval.

### This session scope
1. Write THIS plan (done when this file is saved).
2. Scaffold the Module 1 skeleton (empty before/after folders per the template). No content.
3. STOP for approval before: moving old_version, scaffolding modules 2-8, or touching the toolkit.

## Module 1 - concrete video breakdown (the pattern template)
Theme: automate with LLMs -> Gradio interface -> memory -> simple tools. Epilogue: switch to Bedrock.

- video_1  Demo of the finished MedAssist + HTML concept slides. NO app. -> before/slides/ only.
           (Axel: "leave it for now" - scaffold the folder, no content.)
- video_2  Notebook: how to call OpenAI in a few situations + diagram. App STARTS: a script that
           takes a question on input, answers via OpenAI, and analyzes the response METADATA.
           -> before/{slides,notebooks,app(empty)} ; after/{notebooks(solved),app(single-call script)}
- video_3  Adds a loop + memory for a conversation, on top of v2. Notebook: memory in
           conversational bots. -> before(=v2 after)+notebooks(unsolved) ; after app has loop+memory.
- video_4  Wrap it in Gradio. NO new concept -> no notebooks, no slides. Just app before/after.
- video_5  Web search tool (serper.dev). Notebook if a concept needs explaining (serper response).
- video_6  Document search tool (keyword file search). Notebook for the scan/rank concept.
- epilogue One video. before = app at end of v6 (OpenAI). after = migrated to Bedrock.
           + notebooks/ explaining the Bedrock API. + before/slides/ = Bedrock HTML deck.

(Exact per-video sub-folder presence is enumerated in the scaffold step below.)

## Module 1 scaffold - exact folders to create (skeleton, empty)
```
module_1/
  video_1/  before/slides/
  video_2/  before/slides/   before/notebooks/   before/app/
            after/notebooks/  after/app/
  video_3/  before/notebooks/ before/app/
            after/notebooks/  after/app/
  video_4/  before/app/
            after/app/
  video_5/  before/slides/   before/notebooks/   before/app/
            after/notebooks/  after/app/
  video_6/  before/slides/   before/notebooks/   before/app/
            after/notebooks/  after/app/
  epilogue/ before/slides/   before/notebooks/   before/app/
            after/notebooks/  after/app/
```
Each leaf folder gets a `.gitkeep` so the empty skeleton is committable. NOTE: which videos get
slides/notebooks is a first pass; we refine per video when we build content. video_1 slides and
the "leave for now" note are scaffold-only.

## Open items to resolve WITH Axel (not blocking the scaffold)
1. Module 4 vs 5 ordering: Module 4 ("integrate everything") lists the Module 5 specialists as
   already built, and M4's epilogue references "the imported specialist in Module 5" -> dependency
   runs 5 -> 4. Decide: teach 5 before 4 in practice / renumber / leave as known forward-reference.
2. Shared data/corpus: V6 needs medical files; M3 needs a corpus; later modules reuse them.
   Full-copy rule is for CODE. Decide whether datasets are copied into each after/app/ or shared
   from a repo-root assets/ and referenced. (Lean: shared assets/, referenced - the one exception
   to full-copy, because corpora are large.)
3. Toolkit fate: the current .claude commands (run-research-topic, build-topic-notebook,
   validate_notebooks.py, workflow-plan/execute) assume topic_<N>_<slug> + Colab exercise/solution
   pairs. For MedAssist they need rework to: research a VIDEO, produce before/after app snapshots +
   concept notebook + HTML slides, validate the before->after diff and the notebook solved/unsolved
   pair. Decide: rework in place / new parallel command set / assess per-command. (Lean: assess
   per-command and propose in a follow-up plan - it is a big job and belongs after the structure
   is settled.)
4. CLAUDE.md rewrite: the current CLAUDE.md describes the topic/Colab model. It needs rewriting to
   the module/video before/after MedAssist model. Staged as a follow-up after structure approval.

## Execution order (after approval)
A. (this session) Write plan + scaffold Module 1 skeleton. STOP.
B. Move old course -> old_version/ (submodule + tfstate care).
C. Resolve open items 1-4 with Axel.
D. Rework toolkit + CLAUDE.md to module/video before/after.
E. Build content module by module, video by video, starting Module 1 video_2.

## Verification (this session)
- plans/2026-06-21-medassist-remodel.md exists (this file).
- module_1/ skeleton created with the exact folder tree above; every leaf has .gitkeep.
- nothing else moved or modified; old_version not created yet; toolkit untouched; CLAUDE.md untouched.
