# 11 - Build Lessons Learned

The scar tissue from running `/build-module` end to end (Module 1 including a resumed session that
finished the epilogue video, and Module 2's start including a systemic card-continuity repair before
the first video could build). Each entry is Symptom -> Root cause -> Fix (now enforced). Read this
before running `/build-module` or `/build-video`. Companion to
[08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md), which covers the research phase; this doc covers the
build phase.

## 1. Parallel tool calls and parallel agents are different rules

Symptom: it is easy to conflate the house rule "never batch 2+ tool calls in one response block"
with the module build model's "modules build in parallel, videos within a module build
sequentially."

Root cause: both rules use the word "parallel" but govern different layers. One is about batching
raw tool calls in a single response block; the other is about workflow/worktree concurrency across
whole modules.

Fix (enforced): tool calls are always sequential, one per response block, full stop. Cross-module
parallelism is achieved via the Workflow tool, separate worktrees, or `run_in_background` agents -
never via batching raw tool calls in one block. See
[10-REFERENCE-APP-MODEL.md](10-REFERENCE-APP-MODEL.md) for the build-order rule and
[07-ENFORCED-RULES.md](07-ENFORCED-RULES.md) rule 18 (build parallelism is module-level only).

## 2. Build order within a video: app, then notebooks, then slides - never reordered

Symptom: it is tempting to build slides early since the outline is known upfront.

Root cause: slides quote diagrams and narrative that depend on what the app delta actually ended up
being, and that scope can change mid-build (it did, on the epilogue's Knowledge Base question - see
lesson 6). Slides built against a not-yet-settled app delta teach something that didn't ship.

Fix (enforced): finish and commit the app delta first, then the notebook (which documents what was
actually built), then slides last. `/build-slides` has no context-reading step of its own - it
trusts the outline you hand it - so the outline must be written after the notebook, not before. See
`.claude/commands/build-video.md` Workflow Summary for the app -> notebooks -> slides order.

## 3. `slice_gate.py`'s module argument is a bare number, not `module<N>`

Symptom: running `slice_gate.py . module1 epilogue 6` silently reports `"TESTS: no after/app dir"`
instead of a clear path error, even though the app exists on disk.

Root cause: the script hardcodes `f"module_{module}"` when building the checkpoint path. Passing
`module1` builds a nonexistent path, so it can't find `after/app` and degrades to a soft note
instead of failing loud.

Fix (enforced): always pass the bare module number: `slice_gate.py . 1 epilogue 6 ...`. When a soft
note says "no after/app dir" for a video you know has a built app, suspect the module-arg format
first, before suspecting the app.

## 4. `--declared-files`/`--declared-symbols` are required for a real Gate 1, not optional

Symptom: running `slice_gate.py` without these flags makes every touched file look like "LEAKAGE" (a
false positive), because the scope check has nothing to compare against.

Root cause: `check_delta_scope` only activates strict leakage detection when declared sets are
passed. Omitting them either skips the check (soft note) or, if only one of the two flags is passed,
produces misleading leakage noise.

Fix (enforced): always pass both flags together, sourced from the card's `app_artifact_in`/
`app_artifact_out` plus the DoD's video-K file list. Never eyeball scope from the raw diff alone.

## 5. `NotebookEdit` can silently double-escape `new_source` content - and `ast.parse()` alone MISSES it

Symptom: after inserting several code cells with `NotebookEdit`, `ast.parse()` on the resulting
`.ipynb` failed with "unexpected character after line continuation" - the on-disk `source` field
contained literal `\n` and `\"` text instead of real newlines/quotes, even though
`nbformat.validate()` passed cleanly.

Root cause (part 1): `nbformat.validate()` only checks JSON shape, not that code cells are
meaningfully parseable Python. A double-escaped string is still valid JSON, so schema validation
gives false confidence.

Root cause (part 2, found later, more serious): `ast.parse()` ALSO gives false confidence in a
specific case - a corrupted cell whose source starts with `#`. Because every following literal
`\n` stays inside that one comment, the WHOLE cell parses as one giant, syntactically valid Python
comment line. `ast.parse()` reports success; the cell is semantically dead (none of the code
executes) but the check says nothing is wrong. This is not a rare edge case: on one video (a
Bedrock-config epilogue) 18 of 25 cells were corrupted this way - including most markdown cells,
which have no parser to catch it at all - and the per-cell `ast.parse()` check that had caught
every prior instance missed all of them. A second, previously-built video's notebook (12 of 14
cells) turned out to have the same undetected corruption from earlier in the same session.

Fix (enforced, supersedes the old ast.parse()-only fix): after ANY notebook build or fill pass,
run a check that specifically looks for the corruption signature - literal backslash-n present
with no real newline character in the same string - not just `ast.parse()`:
```python
import json
nb = json.load(open("<path>.ipynb"))
corrupted = [i for i, c in enumerate(nb["cells"])
             if "\\n" in c["source"] and "\n" not in c["source"]]
```
Run this over EVERY cell (markdown and code, not just code), and over the WHOLE notebook, not a
sample. If corruption is found, repair by replacing the literal `\n` with a real newline
(`src.replace("\\n", "\n")`) - check first whether the cell also has legitimate literal `\"`
sequences before blanket-replacing those too (rare, but possible in a cell whose intended content
quotes a shell command). Re-run the check to confirm zero remaining. As part of any module-level
final audit, sweep ALL of that module's notebooks with this check, not just the most recently
built one - the bug does not consistently reproduce, so a video that seemed fine earlier in a
session is not proof later videos (or even that same video, if re-edited) are fine too.

## 6. A research plan and the reference-app DoD can genuinely disagree on scope

Symptom: the Module 1 epilogue's video research plan (`plans/module1/video_epilogue.md`) explicitly
scoped in a Bedrock Knowledge Base rewrite of `file_search`, but the module DoD
(`reference_app/module1/plans/DEFINITION_OF_DONE_module1.md`, VE.1-VE.3) only required the
`call_model`/`chat()` swap.

Root cause: the DoD and the per-video research plan are authored at different times by different
passes and can drift apart. `/build-video`'s own guard text says "the DoD is authoritative... if
they disagree, follow the DoD and flag it," but doesn't say how to record the flag.

Fix (enforced): (a) follow the DoD for anything touching committed app code; (b) the richer
research-plan scope can still be taught in the notebook as an explicit "reference pattern, not
applied to the app this video" (see the epilogue's Concept 2 reframing); (c) write the disagreement
into the build's `progress.txt` and the commit message so it is discoverable later, instead of
silently resolving it one way and losing the trail.

## 7. `AskUserQuestion` can time out with no response mid-build; don't block indefinitely

Symptom: twice in one session, `AskUserQuestion` calls about the epilogue's scope got no response
after 60 seconds (user away from keyboard).

Root cause: none - this is expected async behavior, not a bug.

Fix (enforced): when this happens, proceed with the clearly-labeled "Recommended" option (the
lower-risk, reversible choice), and write the open question plus how to revisit it into
`progress.txt` so the decision stays visible and reversible, rather than stalling the whole build
waiting for a response.

## 8. `INDEX.md`'s `build` column goes stale as soon as videos are built out of band

Symptom: `plans/module1/INDEX.md` still showed `[ ]` in the build column for videos 1-6 despite all
of them being built, tested, and committed - only caught by manually diffing `git log` against the
index.

Root cause: `/build-module`'s Step 4 ("Update INDEX + report") owns this column, but a build resumed
mid-session (as this one was, after an interruption) can finish real work without that step ever
re-running.

Fix (enforced): on any `/build-module` resume, treat the INDEX build column as untrusted. Verify
actual state via `git log` and on-disk `after/app` existence + passing tests for every video before
trusting `[ ]`/`[x]`, and always run Step 4 explicitly before declaring the module done, even
mid-resume.

## 9. Card fields name the interface, not the implementation

Symptom: the epilogue's card lists `file_search` in both `app_artifact_in` and `app_artifact_out` -
which could be read as "unchanged" or as "same name, swapped implementation," and both readings look
identical in the YAML.

Root cause: the card schema doesn't distinguish "this symbol name passed through untouched" from
"this symbol name persists but its body changed."

Fix (enforced): when a symbol appears unchanged in a card's in/out lists, verify against the actual
before/after diff of that file, not just the card. The card only promises the *name* survives, never
the *behavior*.

## 10. A module's cards can be non-cumulative EVERYWHERE, not just at one video

Symptom: on Module 2, 11 of 13 cards had non-cumulative `app_artifact_in`/`app_artifact_out` (only
listing symbols narrowly relevant to that video's own narrative, not the full carried state) -
caught only because `/build-module`'s Step 0 explicitly requires a manual continuity check
(`load_wave.py` itself does not implement it; see its own docstring).

Root cause: cards for a whole module can be authored in a batch, straight from each video's research
plan's own `app_artifact_out:` line - and if the research plans themselves were written with a
narrower "what's new" convention instead of Module 1's cumulative "everything carried plus what's
new" convention, the drift is systemic across the module, not a one-off typo.

Fix (enforced): before trusting `load_wave.py`'s `problems: []`, run a separate manual check that
`app_artifact_in[K] == app_artifact_out[K-1]` for every adjacent pair (a short Python script over the
`load_wave.py --json` output). If it fails on more than one video, treat it as systemic: read every
video's "Coordination with Video N" prose (which usually states the correct cumulative intent even
when the `app_artifact_out:` line contradicts it) and the DoD's per-video V-rows, then rebuild every
card's in/out as a true cumulative set in one pass, not video-by-video patches.

## 11. A video that inherits an ENTIRE finished module needs its full inherited state declared

Symptom: Module 2's video 2 (the first video with an app, since video 1 was slides-only) inherits
the WHOLE finished Module 1 app as `before/app`. Running `slice_gate.py` with only video 2's own new
files/symbols declared produced a flood of `LEAKAGE` errors for every inherited Module 1 file
(`medassist/app.py`, `medassist/config.py`, etc.) - the delta-scope check has no prior `after/app` to
diff against (video 1 has none at all), so every file in `after/app` reads as "changed" relative to
nothing.

Root cause: `check_delta_scope`'s `_walk_files(prev_after_app)` on a nonexistent directory correctly
returns an empty set, but that means the WHOLE inherited baseline (not just this video's genuine
delta) shows up as an apparent change with nothing declared to explain it. This is different from the
"no after/app dir" soft-note fix (that was about a slides-only PREDECESSOR being absent); this is
about THIS video's own delta-scope check having no baseline to diff the inherited files against.

Fix (enforced): for a video in this exact shape (first app-video of a module, following a slides-only
genesis video, inheriting a full prior module), declare the COMPLETE file and symbol list of
`after/app` in `--declared-files`/`--declared-symbols` - not just the video's own new additions. This
is still an honest, correct declaration (it genuinely documents everything present in the checkpoint,
inherited plus new); it is just broader than a normal video's declared set. `find module_<N>/video_<K>/after/app
-type f | grep -v __pycache__` gives the file list; the symbol list is every exported name across
those files (both inherited and new).

## 12. A test file copied from the reference app can itself be missing DoD coverage

Symptom: Gate 2 (codex) caught that `test_agent_loop.py`, carved verbatim from the reference app's
own commit for video 2, satisfied V2.1 and V2.2 but not V2.3 ("a scripted multi-step model output
runs N steps then stops") - the existing tests covered one-step-done and always-empty-to-cap, never
a genuine multi-step run via `side_effect`.

Root cause: carving the checkpoint from the built reference app (the correct, drift-proof approach
per the CARVE-do-not-rebuild rule) also carves forward any gap that was already present in the
reference app's own test suite at that commit. Gate 1 (`slice_gate.py`) only checks that declared
files/symbols exist and tests pass - it does not check each DoD V-row's `test=` description against
what the test actually exercises.

Fix (enforced): after carving a video's tests from the reference app, read the DoD's V-row `test=`
descriptions for that video literally (not just "a test with this name exists") and confirm each one
is actually exercised, not just nominally covered by a same-titled test. This is exactly what Gate 2
is for - deterministic Gate 1 cannot catch it, so do not skip Gate 2 as a formality once Gate 1 is
green.

## 13. Shell `find`/`ls -la` in this environment can silently omit dotfiles like `.gitkeep`

Symptom: `slice_gate.py` reported a `LEAKAGE` on a stray `.gitkeep` file, but both `find
module_2/video_3/after/app -iname ".gitkeep"` and `ls -la module_2/video_3/after/app/` reported
nothing - the file appeared not to exist. Chased this as a phantom bug for several steps before a
direct `python3 -c "os.path.exists(...)"` / `os.listdir(...)` call proved the file was genuinely
there.

Root cause: unclear (likely a quirk of this session's rtk-wrapped `find`/`ls` shell tools with
dotfile handling), but the practical effect is that the shell tools cannot always be trusted for
dotfile presence/absence in this environment.

Fix (enforced): when a script-driven check (slice_gate, git status, a test failure) disagrees with
what `find`/`ls -la` shows for a file's existence, verify with a direct Python check
(`python3 -c "import os; print(os.path.exists(path)); print(os.listdir(dirname))"`) before trusting
the shell tool's listing, and remove/inspect the file with Python (`os.remove`) rather than `rm` if
`rm -f` appeared to silently no-op.

## 14. Codex Gate 2 findings must be individually verified, not applied wholesale

Symptom: on video 3, codex Gate 2 raised 4 FAIL findings. On inspection: one (three consecutive
`# None` cells under one Beat-4 lead-in) was exactly the research plan's own specified structure,
not a defect; one (test mocking style) was byte-identical to the reference app's own accepted test
at that commit, carved faithfully; one (emoji in the notebook title) directly contradicts this
repo's own AI-tells rule, which explicitly allows emoji in headers; only the underlying
"chat_with_tools notebook fill omits get_settings()" observation had any substance, and even that
matched the established notebook-simplification pattern from video 2's own accepted fill.

Root cause: an adversarial reviewer with no access to this repo's specific conventions (the
plan's own cell structure, the reference app's actual accepted test style, this repo's AI-tells
rule) will flag deviations from a generic "best practice" that are not actually deviations from
THIS repo's rules.

Fix (enforced): treat every Gate 2 FAIL as a claim to verify, not an instruction to obey. For each
finding: (a) check it against the actual research plan / card / DoD text, not general best
practice; (b) check it against what the reference app itself does at the relevant commit, since
that is the source of truth this build carves from; (c) check it against this repo's own house
rules (CLAUDE.md) before assuming a "violation." Only findings that survive this check are real -
apply fixes only to those, and record why the others were dismissed if the reasoning is non-obvious.

## 15. A research plan's own code can be wrong against the currently-installed library versions

Symptom: video 5's plan specified a hand-rolled `FakeModel` class (with just `.invoke` and
`.bind_tools` methods) passed directly to `create_react_agent`, to demo the LangGraph react agent
without a live API key. Running it raised `TypeError: Expected a Runnable, callable or dict` -
`create_react_agent` requires a real `Runnable`/`BaseChatModel` subclass, not a duck-typed object.
Swapping in LangChain's own built-in fakes (`FakeListChatModel`, `GenericFakeChatModel`) failed too,
both raising `NotImplementedError` from `bind_tools()` - neither actually implements tool binding.

Root cause: the plan's "RESEARCH VALIDATED" section cited `create_react_agent`'s call shape from
docs, but never actually ran the isolated-demo code against a live install before writing it into
the plan. A pattern can look right by reading the API reference and still fail against a specific
installed version's stricter type coercion.

Fix (enforced): when a plan's isolated-demo code involves any kind of model/client mocking (not just
`unittest.mock.patch`, but a hand-rolled duck-typed stand-in object passed INTO a real library
function), actually execute it in the target venv before trusting it, the same way app-code and
tests get executed and verified. If it fails, do not keep guessing at fixes indefinitely - after one
or two targeted attempts, either find the library's own documented test-double (and verify THAT
against the real function too, not just import it) or fall back to a real API call matching the
pattern other videos already use for felt-pain demos, and flag the plan's own code as having a
real bug (not just a version-pin drift) in the build commit message.

## 16. A fix landed on `main` does not automatically reach an already-branched worktree

Symptom: a systemic card-continuity fix (11 of 13 Module 2 cards) was committed to `main` mid-
session, but a later drift audit found the SAME broken, non-cumulative cards still active on
`wf/module_2` - as if the fix had never happened. Five videos (v1-v5) had already been built
against the stale cards.

Root cause: `wf/module_2` was created as a worktree branched from `main` BEFORE the fix commit
landed. A worktree branch is a snapshot at branch-creation time; commits added to `main` afterward
do not propagate into it automatically. The fix was real and correct on `main` the whole time - it
simply never reached the branch the actual build was running on.

Fix (enforced): after making any fix to shared planning artifacts (cards, DoDs, INDEX files) on
`main` mid-build, explicitly check whether the artifact also needs to be copied/merged into every
worktree branch already in flight (`git merge-base --is-ancestor <fix-commit> <worktree-HEAD>`
returns non-zero if the worktree is missing it). Do not assume a `main` fix is "done" until it is
confirmed present on every branch that actually consumes the file. When resuming a long build
across multiple sessions, treat this as a standing check, not a one-time fix.

## 17. A DoD requirement can be added by a later commit with no reference-app implementation to carve

Symptom: a video's research plan and DoD both clearly required a UI feature (a Gradio scorecard
accordion), but the reference app's actual built code for that video had none - not a stale
version of it, literally nothing.

Root cause: an earlier session's own codex-caught fix commit corrected that video's DoD/plan text
(to resolve an unrelated story/timing inconsistency) and, in the same pass, ADDED a genuinely new
requirement that the reference app was never revisited to implement. `git log --all` and a direct
filesystem search confirmed: no commit, ever, touched the reference app to add this piece. The DoD
and the reference app had silently drifted apart on this one point.

Fix: when a declared requirement has zero reference-app history (check both `git log --all -- 
<suspected file>` and `git log --oneline -- reference_app/module<N>/` filtered for the video's
slug/number, plus a direct `find`/`ls` for anything matching), there is no carve source - stop
looking for one. Build the feature by hand directly from the DoD/plan text, using the SAME
conventions the rest of that video's app uses (naming, docstring style, test patterns). Verify
byte-identity of every file that is supposed to stay untouched, so the hand-built piece is
provably scoped to exactly the new requirement and nothing else. Hand-written code gets extra
scrutiny for realistic-input edge cases (a hand-built Markdown table renderer this session broke on
answers containing a newline or a literal `|` - caught by Gate 2, not by the author).

## 18. A "fix" commit that only partially corrects a plan/DoD is often deliberate, not incomplete

Symptom: a later commit corrected a video's DoD, and the plan's Context/App-Delta/Slides sections,
to fix a genuine scope-timing inconsistency (the DoD said a feature landed in video N; it had
actually already landed in an earlier video per a prior session's own decision) - but that same
commit left the plan's cell-by-cell notebook content completely unchanged, still describing the
old, now-incorrect story.

Root cause: none - this was intentional. The fix commit's own message said the notebook would be
"re-cut on the build resume," meaning the person who eventually builds that video is expected to
reconcile the cell-by-cell content against the now-corrected Context/App-Delta sections, not follow
the stale cells literally.

Fix: when a plan's high-level sections (Context, App Delta, Slides Outline) and its detailed
Cell-by-Cell section disagree, do not assume the detailed section is authoritative just because
it's more specific - check the git history of the plan file itself
(`git log --oneline -- plans/module<N>/video_<K>.md`) for a later, narrower commit. If one exists,
read its commit message for language like "re-cut," "on resume," or "deferred" before treating the
disagreement as an oversight. The corrected high-level sections are the ground truth; adapt the
detailed cells to match them (e.g., turn a "teach this as new wiring" concept into an explicit
recap when the DoD confirms the wiring is already done) rather than re-teaching stale content.

## The meta-lesson

These were almost all process failures, not content failures - the app code, notebook, and slides
all came out correct in the end, but each issue cost a detour to catch. The common thread: validate
mechanically before trusting a summary signal. `nbformat.validate()` isn't enough, `INDEX.md` isn't
enough, a card's name lists aren't enough - always drop one level to the actual diff, the actual
`ast.parse()`, the actual test run.
