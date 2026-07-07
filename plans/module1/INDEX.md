# Module 1: From a Plain API Call to a Chatbot With Its First Tools - INDEX

Research status index for Module 1. Owned by /run-research-module.
All 7 per-video research plans are written, verified, and merged to main (commit 096b18e).
Continuity chain verified end to end.

| id        | slug                  | research plan                       | research | verified | card  | build |
|-----------|-----------------------|-------------------------------------|----------|----------|-------|-------|
| m1-v1     | finished-demo         | plans/module1/video_1.md            | [x]      | [x]      | [x]   | [x]   |
| m1-v2     | first-call-automation | plans/module1/video_2.md            | [x]      | [x]      | [x]   | [x]   |
| m1-v3     | gradio-chat           | plans/module1/video_3.md            | [x]      | [x]      | [x]   | [x]   |
| m1-v4     | simple-memory         | plans/module1/video_4.md            | [x]      | [x]      | [x]   | [x]   |
| m1-v5     | web-search-serper     | plans/module1/video_5.md            | [x]      | [x]      | [x]   | [x]   |
| m1-v6     | file-search           | plans/module1/video_6.md            | [x]      | [x]      | [x]   | [x]   |
| m1-epilogue | bedrock-same-calls  | plans/module1/video_epilogue.md     | [x]      | [x]      | [x]   | [ ]   |

Cards + transitions emitted by /workflow-plan (GATE 2): see plans/module1/WORKFLOW.md,
plans/module1/tasks/, and plans/module1/transitions/. Build run command: /workflow-execute plans/module1.

## Continuity chain (verified)

```
v1  in []                                            out []
v2  in []                                            out medassist_script
v3  in medassist_script                              out medassist_app
v4  in medassist_app                                 out medassist_app + memory + sysprompt
v5  in medassist_app, messages, SYSTEM_PROMPT        out + web_search
v6  in medassist_app, web_search                     out + file_search
ep  in medassist_app, messages, SYSTEM_PROMPT,       out same, on Bedrock (call_model -> Bedrock Converse)
       call_model, web_search, file_search
```

## Corpus decision (in CORE_TECHNOLOGIES_AND_DECISIONS.md)

MedQA 18-textbook set, gitignored assets/medical_textbooks/ (raw .txt never committed).
Learner load path = HF mirror MedRAG/textbooks (Xiong et al. 2024, arXiv:2402.13178).
v6 file-search uses local FAISS over this corpus; epilogue uses a Bedrock Knowledge Base over the same corpus.

## Swarm plan (cards emitted by /workflow-plan)

All 7 videos are ONE parallel wave. Each owns disjoint files, so overlaps is {} and the build merge
is a trivial union.

Per video: one card + one transition.

| id          | card                                       | transition                              |
|-------------|--------------------------------------------|-----------------------------------------|
| m1-v1       | plans/module1/tasks/video_1.card.yaml      | plans/module1/transitions/video_1.md    |
| m1-v2       | plans/module1/tasks/video_2.card.yaml      | plans/module1/transitions/video_2.md    |
| m1-v3       | plans/module1/tasks/video_3.card.yaml      | plans/module1/transitions/video_3.md    |
| m1-v4       | plans/module1/tasks/video_4.card.yaml      | plans/module1/transitions/video_4.md    |
| m1-v5       | plans/module1/tasks/video_5.card.yaml      | plans/module1/transitions/video_5.md    |
| m1-v6       | plans/module1/tasks/video_6.card.yaml      | plans/module1/transitions/video_6.md    |
| m1-epilogue | plans/module1/tasks/video_epilogue.card.yaml | plans/module1/transitions/video_epilogue.md |

merge_order (default = video order): m1-v1, m1-v2, m1-v3, m1-v4, m1-v5, m1-v6, m1-epilogue
overlaps: {}

## Next step

Cards are emitted and the card column is [x]. After you approve them (GATE 2), build the module:
`/build-module 1` (drives /workflow-execute: one worktree per video, /build-video in blanket-go,
master merges to the feature branch). The build half is UNPROVEN end to end; see
docs/06-WORKFLOW-BUILD.md before running it.
