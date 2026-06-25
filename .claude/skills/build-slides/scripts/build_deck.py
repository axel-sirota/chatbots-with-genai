#!/usr/bin/env python3
"""
build_deck.py - assemble a Dometrain Reveal.js deck from an outline JSON.

Reads an outline describing each slide (a layout key + content), renders any diagram
.mmd to PNG via render_mmd.sh, copies the theme + vendored reveal + logo into the
deck's assets/, and writes index.html.

Outline JSON shape:
{
  "title": "What Makes an Agent - MedAssist Module 2 Video 1",
  "module": "2",
  "slides": [
    { "layout":"diagram", "eyebrow":"MODULE 2 - WHAT IS AN AGENT",
      "title":["What Makes ", "an Agent?"], "subhead":"...", "diagram":"agent_loop.mmd" },
    { "layout":"code", "title":["A minimal ","agent loop"], "code":"<span class=kw>def</span> ..." },
    { "layout":"table", "title":["The agent's ","tools"],
      "headers":["Tool","Purpose"], "rows":[["search","find docs"], ...] },
    { "layout":"opener", "eyebrow":"MODULE 2", "title":"What Is an Agent",
      "subhead":"...", "number":"02" },
    { "layout":"image-right", "title":["Agent ","anatomy"],
      "bullets":["...", "..."], "diagram":"anatomy.mmd" }
  ]
}

Usage: build_deck.py <outline.json> <out_slides_dir> [--mmd-dir DIR]
  out_slides_dir is the video's before/slides/  (index.html + assets/ go there)
  --mmd-dir is where the referenced .mmd files live (e.g. plans/module2/video_1/diagrams)
"""
import sys, os, json, shutil, html, subprocess, argparse

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(SKILL_DIR, "assets")
TEMPLATES = os.path.join(SKILL_DIR, "templates")
RENDER_MMD = os.path.join(SKILL_DIR, "scripts", "render_mmd.sh")


def esc(s):
    return html.escape(s, quote=False)


def title_html(t):
    """title may be a string, or [black, blue-accent] two-colour split."""
    if isinstance(t, list):
        head = esc(t[0])
        acc = esc(t[1]) if len(t) > 1 else ""
        return f'{head}<span class="accent">{acc}</span>'
    return esc(t)


def load_tmpl(name):
    with open(os.path.join(TEMPLATES, name), encoding="utf-8") as f:
        return f.read()


def render_diagram(mmd_name, mmd_dir, assets_out):
    """render <mmd_dir>/<mmd_name> -> assets_out/<stem>.png ; return relative href."""
    src = os.path.join(mmd_dir, mmd_name)
    if not os.path.isfile(src):
        raise SystemExit(f"build_deck: diagram .mmd not found: {src}")
    stem = os.path.splitext(os.path.basename(mmd_name))[0]
    png = os.path.join(assets_out, f"{stem}.png")
    subprocess.run(["bash", RENDER_MMD, src, png, "3"], check=True)
    return f"assets/{stem}.png"


def build_slide(s, idx, mmd_dir, assets_out):
    layout = s["layout"]
    page = idx + 1
    if layout == "diagram":
        fig = render_diagram(s["diagram"], mmd_dir, assets_out)
        return load_tmpl("slide_diagram.html").format(
            eyebrow=esc(s.get("eyebrow", "")), title=title_html(s["title"]),
            subhead=esc(s.get("subhead", "")), figure=fig, page=page)
    if layout == "statement":
        return load_tmpl("slide_statement.html").format(
            eyebrow=esc(s.get("eyebrow", "")), title=title_html(s["title"]),
            body=esc(s.get("body", "")), page=page)
    if layout == "code":
        return load_tmpl("slide_code.html").format(
            title=title_html(s["title"]), code=s["code"], page=page)
    if layout == "table":
        thead = "".join(f"<th>{esc(h)}</th>" for h in s["headers"])
        tbody = "".join(
            "<tr>" + "".join(f"<td>{esc(str(c))}</td>" for c in row) + "</tr>"
            for row in s["rows"])
        return load_tmpl("slide_table.html").format(
            title=title_html(s["title"]), thead=thead, tbody=tbody, page=page)
    if layout == "opener":
        return load_tmpl("slide_opener.html").format(
            eyebrow=esc(s.get("eyebrow", "")), title=title_html(s["title"]),
            subhead=esc(s.get("subhead", "")), number=esc(str(s.get("number", ""))))
    if layout == "image-right":
        if s.get("diagram"):
            media = f'<img src="{render_diagram(s["diagram"], mmd_dir, assets_out)}" alt="">'
        else:
            media = f'<img src="assets/{esc(s["image"])}" alt="">'
        bullets = "".join(f"<li>{esc(b)}</li>" for b in s.get("bullets", []))
        return load_tmpl("slide_image_right.html").format(
            title=title_html(s["title"]), bullets=bullets, media=media, page=page)
    raise SystemExit(f"build_deck: unknown layout {layout!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outline")
    ap.add_argument("out_dir")
    ap.add_argument("--mmd-dir", default=".")
    a = ap.parse_args()

    with open(a.outline, encoding="utf-8") as f:
        outline = json.load(f)

    out_dir = os.path.abspath(a.out_dir)
    assets_out = os.path.join(out_dir, "assets")
    os.makedirs(assets_out, exist_ok=True)

    # vendor theme + reveal + logo into the deck so it is fully self-contained / offline
    shutil.copy2(os.path.join(ASSETS, "dometrain.css"), assets_out)
    shutil.copy2(os.path.join(ASSETS, "dometrain-logo.png"), assets_out)
    shutil.copy2(os.path.join(ASSETS, "dometrain-logo-white.png"), assets_out)
    reveal_out = os.path.join(assets_out, "reveal")
    os.makedirs(reveal_out, exist_ok=True)
    for f in ("reveal.css", "reveal.js"):
        shutil.copy2(os.path.join(ASSETS, "reveal", f), reveal_out)

    sections = "\n".join(
        build_slide(s, i, os.path.abspath(a.mmd_dir), assets_out)
        for i, s in enumerate(outline["slides"]))

    deck = load_tmpl("deck.html.tmpl").format(
        title=esc(outline.get("title", "MedAssist deck")), sections=sections)
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(deck)
    print(os.path.join(out_dir, "index.html"))
    print(f"slides: {len(outline['slides'])}")


if __name__ == "__main__":
    main()
