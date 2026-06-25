#!/usr/bin/env bash
# render_mmd.sh - render a Mermaid .mmd file to a crisp transparent PNG via mmdc.
#
# WHY a script (and PNG, not live mermaid): live in-browser mermaid clips two-line
# node labels because it fixes node widths. The mmdc CLI render at -s 3 is crisp with
# zero clipping. Diagrams in Dometrain decks are ALWAYS pre-rendered PNGs.
#
# Usage: render_mmd.sh <input.mmd> <output.png> [scale]
# Requires: mmdc (npm i -g @mermaid-js/mermaid-cli) and a Chrome/Chromium.
set -euo pipefail

IN="${1:?usage: render_mmd.sh <input.mmd> <output.png> [scale]}"
OUT="${2:?usage: render_mmd.sh <input.mmd> <output.png> [scale]}"
SCALE="${3:-3}"

# locate a Chrome puppeteer can drive (x64 node on arm64 mac needs an explicit path)
CHROME=""
for c in \
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  "/Applications/Chromium.app/Contents/MacOS/Chromium" \
  "$(command -v google-chrome 2>/dev/null || true)" \
  "$(command -v chromium 2>/dev/null || true)"; do
  if [ -n "$c" ] && [ -x "$c" ]; then CHROME="$c"; break; fi
done

TMPCFG="$(mktemp -t puppeteer.XXXXXX.json)"
trap 'rm -f "$TMPCFG"' EXIT
printf '{ "args": ["--no-sandbox","--disable-setuid-sandbox"] }\n' > "$TMPCFG"

# PUPPETEER_EXECUTABLE_PATH is the reliable way to point at system Chrome
[ -n "$CHROME" ] && export PUPPETEER_EXECUTABLE_PATH="$CHROME"

mmdc -i "$IN" -o "$OUT" -b transparent -s "$SCALE" -p "$TMPCFG" >/dev/null 2>&1 \
  || { echo "render_mmd.sh: mmdc failed for $IN" >&2; exit 1; }

[ -s "$OUT" ] || { echo "render_mmd.sh: no output produced at $OUT" >&2; exit 1; }
echo "$OUT"
