# 00 - Overview

## The product

The course builds ONE application, MedAssist (a medical-knowledge chatbot), incrementally. The unit
of the course is `module -> video`. Each video advances the same app by one slice. Nothing is a
throwaway toy: every video moves the same codebase toward the finished product shown in the very
first demo video.

The instructor records on camera. For each video the instructor presents concept slides, explains
the concept in a notebook (filling code cells live), then builds the next slice of the app live.

## The three phases

Producing a module is three phases, in order. See `diagrams/pipeline.mmd`.

```
RESEARCH  ->  AUDIT  ->  BUILD
```

- RESEARCH produces a per-video build plan (`plans/module<N>/video_<K>.md`) for every video. Each
  plan is a cell-by-cell specification: the slide content, the concept notebook cell by cell, the
  exact app delta in and out. It is rich enough that the build phase fills it without inventing.
- AUDIT gates the research: each plan must PASS `/verify-research`, the continuity chain must hold
  across all videos, and the AI-tells scan must be clean. The module status index
  (`plans/module<N>/INDEX.md`) records what passed.
- BUILD turns the plans into artifacts: the before/after app, the concept notebook (unsolved and
  solved), and the slides, under `module_<N>/video_<K>/`.

This handbook documents all three, but be honest about maturity: RESEARCH is proven, AUDIT is
proven for the gate and reconcile, BUILD has not been run end to end yet (see
[06-WORKFLOW-BUILD.md](06-WORKFLOW-BUILD.md)).

## The five inputs a module needs

Before a module can be researched, five things must exist:

1. Source design - `new_version/plans/MedAssist_Module_<N>.md`. The high-level, human-authored
   per-video spec (description, what it teaches, before, after, learning objective).
2. Manifest - `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`. The course-wide decisions: audience,
   stack, the corpus, the continuity rules, the AI-tells rule. Every engine command reads this
   first and hard-stops if it is missing.
3. Corpus - `assets/medical_textbooks/` (gitignored). The shared medical text the RAG videos use.
4. Scaffold - the empty `module_<N>/video_<K>/{before,after}/...` folder tree.
5. A confirmed video list - the ordered set of videos for the module (human gate 1).

## The continuity spine

The app is the spine that carries the course. The one invariant that ties videos together:

> video K `app_artifact_in` == video K-1 `app_artifact_out`

and, at build time,

> video K `before/app` == video K-1 `after/app`, byte for byte.

Module 1's real chain (the worked example used throughout these docs):

```
v1  []                                  ->  []                 (demo only)
v2  []                                  ->  medassist_script
v3  medassist_script                    ->  medassist_app
v4  medassist_app                       ->  medassist_app + memory + sysprompt
v5  medassist_app, messages, prompt     ->  + web_search
v6  medassist_app, web_search           ->  + file_search
ep  all of the above                    ->  same app on Bedrock
```

## Two human gates

The pipeline pauses for a human twice:

1. Confirm the video list (before any research runs).
2. Approve the cards (after research, before build), inside `/workflow-plan`.

Everything else runs without a checkpoint, but nothing destructive happens without these two
confirmations and the rules in [07-ENFORCED-RULES.md](07-ENFORCED-RULES.md).
