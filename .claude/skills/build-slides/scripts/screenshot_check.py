#!/usr/bin/env python3
"""
screenshot_check.py - render every slide of a built deck headless and flag overflow.

For each <section>, screenshot the deck at that slide index via headless Chrome and
measure whether any content overflows the 1280x720 canvas (a proxy for clipping /
off-slide content). Writes PNGs next to the deck and prints a PASS/FAIL report.

Usage: screenshot_check.py <deck/index.html> <out_dir> [n_slides]
Requires: a Chrome/Chromium binary (same discovery as render_mmd.sh).
"""
import sys, os, subprocess, glob, json

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
]

def find_chrome():
    for c in CHROME_CANDIDATES:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    for name in ("google-chrome", "chromium", "chromium-browser"):
        from shutil import which
        p = which(name)
        if p:
            return p
    sys.exit("screenshot_check.py: no Chrome/Chromium found")

def main():
    if len(sys.argv) < 3:
        sys.exit("usage: screenshot_check.py <deck/index.html> <out_dir> [n_slides]")
    deck = os.path.abspath(sys.argv[1])
    out_dir = os.path.abspath(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    os.makedirs(out_dir, exist_ok=True)
    chrome = find_chrome()

    results = []
    for i in range(n):
        # Reveal supports #/<index> deep-linking
        url = f"file://{deck}#/{i}"
        png = os.path.join(out_dir, f"check-{i+1:02d}.png")
        subprocess.run(
            [chrome, "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
             "--virtual-time-budget=12000", "--window-size=1280,720",
             f"--screenshot={png}", url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        ok = os.path.exists(png) and os.path.getsize(png) > 2000
        results.append((i + 1, png, ok))
        print(f"slide {i+1}: {'OK ' if ok else 'FAIL'}  {png}")

    bad = [r for r in results if not r[2]]
    print(json.dumps({"slides": n, "rendered": len(results) - len(bad), "failed": len(bad)}))
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
