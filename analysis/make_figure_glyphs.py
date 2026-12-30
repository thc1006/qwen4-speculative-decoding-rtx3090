#!/usr/bin/env python3
"""Write analysis/figure_glyphs.json, the glyph outlines analysis/figures.py draws text with.

    python3 analysis/make_figure_glyphs.py DejaVuSans.ttf DejaVuSans-Bold.ttf

The figures carry their text as paths, so they look the same on every reader's machine: a <text> element is
laid out with whatever font the reader has, and a wider one runs labels into the plot or off the figure. Only
this script needs fontTools; figures.py reads the file it writes. DejaVu's notice is in
LICENSES/DejaVu-fonts.txt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figure_glyphs.json"
# printable ASCII, and the signs the figures use besides
CHARS = [chr(c) for c in range(32, 127)] + ["×", "–", "−", "’"]


def table(path: str) -> dict:
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.ttLib import TTFont

    font = TTFont(path)
    glyphs, cmap, metrics = font.getGlyphSet(), font.getBestCmap(), font["hmtx"]
    out = {}
    for ch in CHARS:
        name = cmap[ord(ch)]
        pen = SVGPathPen(glyphs)
        glyphs[name].draw(pen)
        out[ch] = [metrics[name][0], pen.getCommands()]
    return {"font": font["name"].getDebugName(4), "version": font["name"].getDebugName(5),
            "units_per_em": font["head"].unitsPerEm, "glyphs": out}


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit("usage: make_figure_glyphs.py DejaVuSans.ttf DejaVuSans-Bold.ttf")
    data = {"regular": table(argv[0]), "bold": table(argv[1])}
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n",
                   encoding="utf-8")
    print(f"{OUT}: {data['regular']['font']} and {data['bold']['font']}, {data['regular']['version']}")


if __name__ == "__main__":
    main(sys.argv[1:])
