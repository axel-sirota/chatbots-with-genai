# Module 1 Build Swarm - WORKFLOW (cards + transitions)

Produced by `/workflow-plan 1`. This is the GATE 2 review artifact: the per-video cards and
transition prompts that `/workflow-execute plans/module1` consumes to build the module as a parallel
swarm. Research is DONE and verified (see `INDEX.md`); this pass only emits cards + transitions.

## The wave (one parallel fan-out, disjoint files)

All 7 videos are ONE wave. Each owns disjoint files
(`module_1/video_<K>/before/`, `.../after/`, `plans/module1/video_<K>/diagrams/`), so the build is a
fully parallel fan-out and the merge is a trivial union. `overlaps: {}`.

| id          | slug                  | card                                   | transition                              | sub_folders            |
|-------------|-----------------------|----------------------------------------|-----------------------------------------|------------------------|
| m1-v1       | finished-demo         | tasks/video_1.card.yaml                | transitions/video_1.md                  | slides                 |
| m1-v2       | first-call-automation | tasks/video_2.card.yaml                | transitions/video_2.md                  | app, notebooks, slides |
| m1-v3       | gradio-chat           | tasks/video_3.card.yaml                | transitions/video_3.md                  | app, notebooks         |
| m1-v4       | simple-memory         | tasks/video_4.card.yaml                | transitions/video_4.md                  | app, notebooks         |
| m1-v5       | web-search-serper     | tasks/video_5.card.yaml                | transitions/video_5.md                  | app, notebooks, slides |
| m1-v6       | file-search           | tasks/video_6.card.yaml                | transitions/video_6.md                  | app, notebooks, slides |
| m1-epilogue | bedrock-same-calls    | tasks/video_epilogue.card.yaml         | transitions/video_epilogue.md           | app, notebooks, slides |

## App-artifact continuity chain (verified across the cards)

```
v1  in []                                        out []
v2  in []                                        out [medassist_script]
v3  in [medassist_script]                        out [medassist_app]
v4  in [medassist_app]                            out [medassist_app, messages, SYSTEM_PROMPT]
v5  in [medassist_app, messages, SYSTEM_PROMPT]   out [medassist_app, web_search]
v6  in [medassist_app, web_search]                out [medassist_app, web_search, file_search]
ep  in [medassist_app, messages, SYSTEM_PROMPT,   out same set, call_model now on Bedrock Converse
       call_model, web_search, file_search]
```

Each video K `app_artifact_in` equals video K-1 `app_artifact_out`, and `before/app` of video K
equals `after/app` of video K-1 byte-for-byte (the master checks this at merge time).

Naming note: Video 4's plan phrases its output as "medassist_app + memory + sysprompt"; the cards use
the concrete object names `messages` (the memory list) and `SYSTEM_PROMPT` (the persona string), which
is exactly what Video 5 consumes, so the chain reads identically across cards.

Epilogue note: the literal `in` set enumerates the full internal object set of the Module 1 app
(including `messages`, `SYSTEM_PROMPT`, `call_model`), which is the same app Video 6 ends at; the
epilogue only re-points `call_model` at Bedrock. `before/app` == Video 6 `after/app` byte-for-byte.

## Run command

```
/workflow-execute plans/module1
```

The runner reads the cards (research_plan, build_command, files_owned, app_artifact_in, sub_folders).
It does NOT re-derive them and does NOT re-run research. Build agents work in their own worktrees,
commit on their `wf/module_1/video_<K>` branch, and never merge; the master is the sole merger.

## Build-half caveat

The build half (`/build-module`, `/workflow-execute`, `/build-video`) has NOT been run end to end in
this repo yet, and may still reference older patterns. Expect a one-time shakeout, like research had.
See `docs/06-WORKFLOW-BUILD.md` and `docs/08-LESSONS-LEARNED.md`.
