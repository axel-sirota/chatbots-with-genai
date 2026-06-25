# Plan: /build-slides skill

## Goal
A reusable, agent-invocable skill that builds the Dometrain-themed Reveal.js HTML concept
deck for a video's `before/slides/`. Auto-fires from `/build-video` whenever a video declares
`slides` in its `sub_folders` (theoretical/concept videos). Diagrams are pre-rendered to PNG
via `mmdc` (the live-browser Mermaid clips labels; the mmdc PNG is crisp - proven in testing).
Reveal.js is vendored locally so decks render fully offline. All helper scripts live INSIDE
the skill.

## Format decision (settled with Axel after a two-format bake-off)
- WINNER: Reveal.js HTML, Dometrain-inspired CSS theme (violet wash, Arial, blue title accent,
  green diagram accent, gradient page badge).
- REJECTED: native .pptx via python-pptx - the Google-exported master gradient renders GREY in
  real PowerPoint (looked fine only in the LibreOffice preview). Dropped entirely.

## The 6 base layouts (mapped from the Dometrain template slides)
| key            | from template slide | shape                                            |
|----------------|---------------------|--------------------------------------------------|
| diagram        | 4                   | eyebrow + 2-color title + subhead + diagram PNG  |
| code           | 8                   | title-left + dark code panel right               |
| table          | 11                  | centered title + purple-header zebra table       |
| opener         | 12                  | eyebrow + title + subtitle + big module number   |
| image-right    | 14                  | title + bullets left, image/diagram PNG right    |
| statement      | (added)             | eyebrow + accent bar + big title + short body    |

`statement` was added while building Module 2 Video 5: that outline has text-only hook/bridge
slides (no diagram/code/table). Diagram layout figure zone was enlarged (top:300px -> bottom:7%,
fit by both dims) so diagram-centric slides give the graph the lower two-thirds of the canvas.

## Dometrain palette (extracted from the .pptx theme1.xml)
- violet #7A2FB5 / deep #4B1E86 ; green accent #158158 ; title-blue #1920E9
- ink #262626 ; muted #3F3F3F ; bg gradient #ffffff -> #EFEAFB ; Arial throughout

## Files the skill ships
```
.claude/skills/build-slides/
  skill.md                      <- the skill (frontmatter: user-invocable, model-invocable)
  assets/
    dometrain.css               <- the locked theme (one file, all 5 layouts)
    reveal/                      <- VENDORED reveal.css + reveal.js (offline)
    dometrain-logo.png          <- extracted from the template (real mark)
  templates/
    deck.html.tmpl              <- shell: <head> + vendored links + slides loop
    slide_diagram.html          <- per-layout section snippets
    slide_code.html
    slide_table.html
    slide_opener.html
    slide_image_right.html
  scripts/
    render_mmd.sh               <- .mmd -> PNG via mmdc (Chrome path + puppeteer cfg baked in)
    screenshot_check.py         <- headless-Chrome shot of each slide; flags overflow/clipping
    build_deck.py               <- assembles index.html from an outline.json + the templates
```

## Inputs (how it is called)
`/build-slides <module N> <video K>` - reads the video's research plan / task card for the deck
outline (slide list: each slide = a layout key + title + body/bullets/code + optional diagram
.mmd slug). Diagram .mmd files come from the repo convention at
`plans/module<N>/video_<K>/diagrams/<slug>.mmd` (built by /build-diagrams).

## Output
`module_<N>/video_<K>/before/slides/`
  index.html
  assets/  (dometrain.css, reveal/, *.png diagrams, logo)

## Pipeline inside the skill
1. Parse the deck outline (slide list + layout per slide) - confirm with user (gate 1).
2. For each diagram slide: `render_mmd.sh` -> PNG into slides/assets/.
3. `build_deck.py` assembles index.html from templates + dometrain.css (vendored reveal).
4. `screenshot_check.py` renders every slide headless; if any overflows/clips, report and fix.
5. Show the render to the user (gate 2) before declaring done.

## Workflow insertion
Edit `.claude/commands/build-video.md` "Slides build (before/slides)" section: when a video
declares `slides` in sub_folders, DELEGATE to `/build-slides <N> <K>` instead of hand-authoring
HTML. Keep the AI-tells rule. This makes it auto-fire for every theoretical/concept video.

## Why mmdc-PNG not live mermaid (the key lesson)
Live `<pre class="mermaid">` in-browser clipped node labels ("User goa", "call a to") because
mermaid fixes node widths and the <br/> two-line labels overflowed. The mmdc CLI render at
`-s 3 -b transparent` was crisp with zero clipping. So diagrams are PNG, embedded, offline.

## Verification
- Each built deck passes screenshot_check (no overflow).
- AI-tells clean (plain ASCII).
- Decks open offline (vendored reveal, embedded PNGs, no CDN).
