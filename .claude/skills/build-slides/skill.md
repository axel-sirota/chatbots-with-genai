---
name: build-slides
description: Build the Dometrain-themed Reveal.js HTML concept deck for one MedAssist video's before/slides/. Use this WHENEVER building a theoretical/concept video that needs slides (any video that declares `slides` in its sub_folders). Produces a fully self-contained, OFFLINE deck (vendored Reveal.js, embedded diagram PNGs, no CDN) in the locked Dometrain brand theme (violet/Arial/green, real Dometrain logo). Five base layouts: diagram, code, table, module-opener, image-right. Diagrams are pre-rendered to PNG via mmdc (NEVER live in-browser mermaid - it clips node labels). All helper scripts ship inside the skill. Usage: /build-slides <module-number> <video-number>
argument-hint: "<module-number> <video-number>"
disable-model-invocation: false
user-invocable: true
---

# build-slides (Dometrain concept-deck builder)

Builds `module_<N>/video_<K>/before/slides/index.html` - the HTML concept deck the instructor
presents for a theoretical/concept video. Slides are BEFORE-only (presented, never filled in;
there is never an `after/slides/`).

## When this fires
- AUTOMATICALLY from `/build-video` whenever the video declares `slides` in its `sub_folders`
  (i.e. it is a theoretical/concept video, or a slide-only demo).
- Or run directly: `/build-slides <N> <K>`.

## What it produces (offline, self-contained)
```
module_<N>/video_<K>/before/slides/
  index.html
  assets/
    dometrain.css          (the locked brand theme)
    dometrain-logo.png     (real Dometrain mark)
    reveal/reveal.css|js   (vendored - decks render with NO internet)
    <diagram>.png          (each diagram, rendered by mmdc)
```

## The 5 base layouts (mapped from the official Dometrain template)
| layout key    | use for                          | key fields in the outline                       |
|---------------|----------------------------------|-------------------------------------------------|
| `diagram`     | a concept explained by a diagram | eyebrow, title[2], subhead, diagram (.mmd)       |
| `code`        | showing a code snippet           | title[2], code (HTML w/ .kw/.st/.cm spans)       |
| `table`       | a comparison / list table        | title[2], headers[], rows[][]                    |
| `opener`      | the module/section opening slide | eyebrow, title, subhead, number                  |
| `image-right` | text left, image/diagram right   | title[2], bullets[], diagram (.mmd) OR image     |
| `statement`   | a text-only hook or bridge slide | eyebrow, title, body (no media)                  |

`title[2]` = a two-element list `["black part ", "blue-accent part"]` reproducing the Dometrain
two-colour title. A plain string also works (no accent).

## How to run it (the pipeline)

1. **Build the deck outline.** From the video's research plan / task card, write an
   `outline.json` (see shape below). Pick a layout per slide. Diagram slides reference a `.mmd`
   slug that lives at `plans/module<N>/video_<K>/diagrams/<slug>.mmd` (the repo convention,
   built by `/build-diagrams`). **Confirm the slide list with the user (gate 1).**

2. **Assemble.** Run the engine (uses the venv python; mmdc renders each diagram to PNG):
   ```bash
   .venv/bin/python3 .claude/skills/build-slides/scripts/build_deck.py \
       <outline.json> module_<N>/video_<K>/before/slides \
       --mmd-dir plans/module<N>/video_<K>/diagrams
   ```
   (If this repo's interpreter is the ai-global venv, use `~/.venv/ai-global/bin/python3`.)

3. **Verify.** Screenshot every slide headless and confirm no overflow/clipping:
   ```bash
   .venv/bin/python3 .claude/skills/build-slides/scripts/screenshot_check.py \
       module_<N>/video_<K>/before/slides/index.html /tmp/slidecheck <n_slides>
   ```
   Exit code 0 = all slides rendered clean. Inspect the PNGs.

4. **Show the user the render (gate 2)** before declaring the slides done.

## Outline JSON shape
```json
{
  "title": "<deck title - video title>",
  "module": "<N>",
  "slides": [
    { "layout":"opener", "eyebrow":"MODULE 2", "title":"What Is an Agent",
      "subhead":"The loop behind every agent", "number":"02" },
    { "layout":"diagram", "eyebrow":"MODULE 2 - WHAT IS AN AGENT",
      "title":["What Makes ","an Agent?"], "subhead":"observe -> think -> act",
      "diagram":"agent_loop.mmd" },
    { "layout":"code", "title":["A minimal ","agent loop"],
      "code":"<span class=\"kw\">while</span> not done:\n    action = llm(state)\n    state = act(action)" },
    { "layout":"table", "title":["The agent's ","tools"],
      "headers":["Tool","Purpose"], "rows":[["web_search","find current docs"],["file_read","open a record"]] },
    { "layout":"image-right", "title":["Agent ","anatomy"],
      "bullets":["A model that decides","Tools it can call","A loop until the goal is met"],
      "diagram":"anatomy.mmd" }
  ]
}
```

## Hard rules
- **Diagrams are PNG, rendered by mmdc** (`scripts/render_mmd.sh`). NEVER use live `<pre class=
  "mermaid">` - in-browser mermaid clips two-line node labels. This is non-negotiable and is the
  reason the skill exists in this shape.
- **Offline only.** Reveal is vendored into `assets/reveal/`; never link a CDN.
- **AI-tells clean.** Plain ASCII in all slide text: no em/en dashes, no bare `---`, no Unicode
  multiplication sign. Emojis in headers are fine. Use `->` for arrows.
- **Diagram-first.** Most concept slides should be a `diagram` layout. A concept without a diagram
  is the exception (per the course philosophy).
- Slides are BEFORE-only. Never write an `after/slides/`.

## Scripts (all inside this skill)
- `scripts/build_deck.py` - assembles index.html from outline.json + templates + theme; renders
  diagrams; vendors assets. The engine.
- `scripts/render_mmd.sh` - `.mmd -> PNG` via mmdc (Chrome path + puppeteer config handled; works
  with x64 node on arm64 mac).
- `scripts/screenshot_check.py` - headless-Chrome render of every slide; flags overflow.

## Requirements
- `mmdc` (`npm i -g @mermaid-js/mermaid-cli`) and a Chrome/Chromium for rendering.
- python with the repo venv. No extra pip packages needed by the engine itself.
