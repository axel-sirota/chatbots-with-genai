# 02 - Skeleton Strategy

"Skeleton" means three different (and reinforcing) things in this course. All three are deliberate.

## 1. The folder skeleton (scaffold-first)

Before any build, the empty folder tree exists: `module_<N>/video_<K>/{before,after}/{app,
notebooks,slides}` with `.gitkeep` placeholders. Every video's folders exist before any content is
written.

Why scaffold-first:

- Each video owns a DISJOINT set of folders (`module_<N>/video_<K>/before/`,
  `module_<N>/video_<K>/after/`, `plans/module<N>/video_<K>/diagrams/`). No two videos touch the
  same path.
- Disjoint folders are what make the parallel swarm safe: many videos build at once, each in its own
  git worktree, and the combine step is a trivial union with no merge conflicts. See
  `diagrams/worktree-swarm.mmd` and [04-WORKFLOW-RESEARCH.md](04-WORKFLOW-RESEARCH.md).
- A real git merge conflict during the combine means the disjoint invariant was violated. That is a
  STOP-and-investigate signal, not a thing to force-resolve.

## 2. The teaching skeleton (the 4-beat arc and the bare `# None` cell)

Every concept in a concept notebook follows the same 4-beat skeleton, in order:

1. Problem - markdown plus an HTML-comment narration cue, and optionally a runnable naive example,
   so the learner FEELS the gap before the fix.
2. Diagram - the primary teaching device. A `<!-- DIAGRAM: ... -->` placeholder and a link to the
   `.mmd` file. Every concept gets a diagram, before any code.
3. Lab simple (isolated demo) - a small standalone example of the concept in isolation. The teaching
   line is a bare `# None`.
4. Lab complex (the app build) - a `# None` cell (or app-code delta) that advances MedAssist and
   references the prior video's artifact by exact name.

The bare `# None` cell IS the skeleton the instructor fills live on camera. The before notebook is
the skeleton (cells are `# None`); the after notebook is the same notebook with every `# None`
filled, cell for cell. This is the entire recording model: read the skeleton, fill it on camera, and
the after notebook is the answer key.

Hard rule: a teaching cell is a bare `# None`. Never `# YOUR CODE`, never a function signature, never
numbered micro-steps, never tiers. Setup cells (install, imports, client, key) are always fully
runnable in both notebooks; only the conceptual code is blank.

## 3. The plan as the skeleton of the build

The per-video research plan (`plans/module<N>/video_<K>.md`) is itself a skeleton: it specifies the
build cell by cell. It contains the slide content slide by slide, the concept notebook cell by cell
(every markdown lead-in, every narration cue, every code cell as the bare `# None` for before and
the filled code for after, a diagram placeholder per concept), and the exact app delta in and out.

Because the plan is that detailed, `/build-video` fills in the skeleton without inventing content.
The plan gates the build: research produces the skeleton, audit verifies it, build realizes it.

## Why skeleton-first wins

- Disjoint folders give safe parallelism.
- The `# None` skeleton gives a clean recording: nothing to invent on camera, the after notebook is
  the reference.
- The plan-as-skeleton gives a build that matches intent: the builder fills, it does not design.

The whole pipeline is "skeleton first, fill later, verify the fill."
