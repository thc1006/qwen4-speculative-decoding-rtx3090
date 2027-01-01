#!/usr/bin/env python3
"""The front page's three figures, drawn from the committed reports.

    python3 analysis/figures.py [OUTDIR]     docs/figures by default

Every plotted number is read from a report under analysis/ by a pattern that must match exactly one line.
Each figure's title says what the figure shows, and the script stops when its numbers no longer bear the title
out. Text is drawn as paths from analysis/figure_glyphs.json, so a figure looks the same whatever fonts the
reader has. The script writes, for each figure, a light and a dark SVG 838 px wide and a 360 px SVG that
follows the reader's colour scheme, and numbers.md, the same numbers as tables. analysis/front_page.py reads
the same numbers for the text beside the figures. Standard library only; tests/test_front_page.py regenerates
the files and compares them byte for byte.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
REPORTS = {
    "i": "analysis/i_report_i1_20261212_075103.md",
    "j": "analysis/j_report_j1_20261213_055404.md",
    "k": "analysis/k_report_k1_20261214_155230.md",
    "m": "analysis/m_report_m1_20261210_164550.md",
    "p": "analysis/p_report_p1_20261218_092059.md",
    "q": "analysis/q_report_q1_20261224_162816.md",
    "r": "analysis/r_report_r1_20261227_091754.md",
    "s": "analysis/s_report_s1_20261229_032951.md",
    "v": "analysis/v_report_v1_20270101_123000.md",
}
NUM = r"([0-9]+\.[0-9]+)"


def one(key: str, pattern: str, text: str | None = None) -> list:
    """The groups, as floats, of the one line of a report that matches."""
    path = REPORTS[key]
    hits = [m for line in (read_report(key) if text is None else text).splitlines()
            for m in [re.search(pattern, line)] if m]
    if len(hits) != 1:
        raise SystemExit(f"{path}: {len(hits)} lines, not one, match {pattern!r}")
    return [float(g) for g in hits[0].groups()]


def read_report(key: str) -> str:
    return (ROOT / REPORTS[key]).read_text(encoding="utf-8")


def family(key: str, arm: str, base: str, level: str = "") -> list:
    """A row of a families table: ratio, low, high, confidence level."""
    mid = rf" {level} \|" if level else ""
    return one(key, rf"^\| [^|]* \| {arm} against {base} \|{mid}(?: \d+ \| \d+ \|)? {NUM} \| {NUM} to {NUM} "
                    rf"\({NUM} %\)")


def r_row(cond: str) -> list:
    """Phase R's family E: the new file at depth 2 over no speculation at a condition."""
    text = read_report("r")
    start = text.index("\n### Family E:")
    table = text[start:text.index("\n### ", start + 1)]
    return one("r", rf"^\| {cond} \| new file, depth 2 over no speculation \| {NUM} \| {NUM} to {NUM} \|", table) \
        + one("r", r"^### Family E: each MTP arm over no speculation at its condition, ([0-9.]+) % two-sided")


def s_row(cond: str, key: str = "s") -> list:
    """Phase S's or V's family E: depth 2 over no speculation at a condition on its own 100 prompts, a judged row."""
    text = read_report(key)
    start = text.index("\n### Family E:")
    table = text[start:text.index("\n### ", start + 1)]
    return one(key, rf"^\| {cond} \| depth 2 over no speculation \| {NUM} \| {NUM} to {NUM} \| [^|]*\| [^|]*\| [^|]*\| "
                    r"faster, by more than 1 % \|$", table) \
        + one(key, r"^### Family E: each depth over no speculation at its condition, ([0-9.]+) % two-sided")


# the report's kinds of prompt, and the names the numbers page gives them
KINDS = {"brainstorming": "brainstorming", "classification": "classification", "closed_qa": "closed QA",
         "code": "code", "creative_writing": "creative writing", "general_qa": "general QA",
         "information_extraction": "information extraction", "math": "maths", "open_qa": "open QA",
         "summarization": "summarization"}


def read() -> dict:
    d: dict = {}
    m_base = "baseline-pr33778-mtp1207"
    d["new"] = {n: family("m", f"spec-mtpe-n{n}-pr33778-mtp1207", m_base) for n in (1, 2, 3, 4, 5)}
    d["old"] = {n: one("m", rf"^- spec-mtpe-n{n}-pr33778 against baseline-pr33778: {NUM} \({NUM} to {NUM}, {NUM} %\)")
                for n in (1, 2, 3)}
    d["m"] = d["new"][2]
    # by kind of prompt the report gives each comparison's mean over the kind's prompts, with no interval
    d["kind"] = {kind: {n: one("m", rf"^  - {kind}: .*?spec-mtpe-n{n}-pr33778-mtp1207 against "
                                    rf"baseline-pr33778-mtp1207 {NUM}")[0] for n in (1, 2, 3, 4, 5)}
                 for kind in KINDS}
    # Phase Q's report states no level for G; its registration's is 99 %
    d["q"] = one("q", rf"^G spec-mtpe-n2-u4897f07-mtp1207-t1: {NUM} \({NUM} to {NUM}\), faster, eligible$") + [99.0]
    d["i"] = family("i", "spec-mtpe-n2-pr33778-mtp1207", m_base)
    for k, level in (("j65", "65,536"), ("j113", "113,664")):
        d[k] = family("j", "spec-mtpe-n2-pr33778-mtp1207", m_base, level)
    d["t2"] = one("p", rf"^\| T2: [^|]*\| [^|]*\| \d+ \| {NUM} \| {NUM} to {NUM} \({NUM} %\)")
    for cond in ("off", "c2", "c4"):
        d[cond] = r_row(cond)
    for key, cond in (("son", "on"), ("soff", "off"), ("s4", "c4")):
        d[key] = s_row(cond)
    for key, cond in (("v2", "c2"), ("v4", "c4"), ("voff2", "c2-off"), ("voff4", "c4-off")):
        d[key] = s_row(cond, "v")
    # with two in flight Phase S kept too few sub-blocks to judge depth 2, so it has no row
    one("s", r"^\| c2 \| depth 2 over no speculation \|.*\| not judged: 2 sub-blocks counted for both arms, fewer than "
             r"(4) \|$")
    power: dict = {}
    for arm in ("no speculation", "depth 2"):
        power[arm] = {420: (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)}
        for w in (350, 280, 250, 220):
            power[arm][w] = tuple(one(
                "k", rf"^\| {arm} at {w} W against 420 W \| {NUM} \[{NUM}, {NUM}\] \| [a-z ]+ \| {NUM} "
                     rf"\[{NUM}, {NUM}\]"))
    d["power"] = power
    d["k_level"] = one("k", rf"question 3 {NUM} % and one-sided")[0]
    return d


# ---------------------------------------------------------------- drawing

LIGHT = {"bg": "#ffffff", "fg": "#1f2328", "mut": "#59636e", "grid": "#d8dee4", "a": "#0072b2", "b": "#c04d00"}
DARK = {"bg": "#0d1117", "fg": "#e6edf3", "mut": "#9198a1", "grid": "#30363d", "a": "#338ced", "b": "#e76624"}
GLYPHS = json.loads((Path(__file__).resolve().parent / "figure_glyphs.json").read_text(encoding="utf-8"))


def width(s: str, size: float, bold: bool = False) -> float:
    """The drawn width of a line of text."""
    t = GLYPHS["bold" if bold else "regular"]
    return sum(t["glyphs"][c][0] for c in s) * size / t["units_per_em"]


class Svg:
    """Shapes carry a role (fg, mut, grid, a, b), so one drawing gives a light, a dark or an adaptive file."""

    def __init__(self, w: int):
        self.w, self.body, self.used = w, [], set()

    def text(self, x, y, s, size=14.0, role="fg", anchor="start", bold=False):
        face = "b" if bold else "r"
        t = GLYPHS["bold" if bold else "regular"]
        w = width(s, size, bold)
        x -= w * {"start": 0.0, "middle": 0.5, "end": 1.0}[anchor]
        if x < 0 or x + w > self.w - 4:
            raise SystemExit(f"figures: {s!r} runs off a figure {self.w} wide")
        k = size / t["units_per_em"]
        uses, at = [], 0
        for c in s:
            advance, outline = t["glyphs"][c]
            if outline:
                self.used.add((face, c))
                uses.append(f'<use xlink:href="#{face}{ord(c)}" x="{at}"/>')
            at += advance
        self.body.append(f'<g class="f-{role}" transform="translate({x:.1f} {y:.1f}) scale({k:.6f} {-k:.6f})">'
                         + "".join(uses) + "</g>")

    def lines(self, x, y, texts, size, role="fg", bold=False, leading=1.45) -> float:
        """Lines of text from a first baseline at y; returns the baseline after the last."""
        for t in texts:
            self.text(x, y, t, size, role, bold=bold)
            y += size * leading
        return y

    def rule(self, x1, y1, x2, y2, role="grid", w=1.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.body.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke-width="{w}"'
                         f'{d} class="s-{role}"/>')

    def cover(self, x, y, w, h):
        self.body.append(f'<rect class="bg" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"/>')

    def dot(self, x, y, role="a", r=4.0):
        self.body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="f-{role}"/>')

    def square(self, x, y, role="b", r=3.8):
        self.body.append(f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" class="f-{role}"/>')

    def poly(self, pts, role="a", w=1.5, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.body.append(f'<polyline points="{p}" fill="none" stroke-width="{w}"{d} class="s-{role}"/>')

    @staticmethod
    def css(c: dict) -> str:
        return (f".bg{{fill:{c['bg']}}}" + "".join(f".f-{k}{{fill:{c[k]}}}.s-{k}{{stroke:{c[k]}}}"
                                                 for k in ("fg", "mut", "grid", "a", "b")))

    def render(self, height: float, theme: str, title: str) -> str:
        style = self.css(LIGHT if theme != "dark" else DARK)
        if theme == "auto":
            style += "@media (prefers-color-scheme:dark){" + self.css(DARK) + "}"
        h = int(height + 0.999)
        faces = {"r": GLYPHS["regular"]["glyphs"], "b": GLYPHS["bold"]["glyphs"]}
        defs = "".join(f'<path id="{f}{ord(c)}" d="{faces[f][c][1]}"/>' for f, c in sorted(self.used))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{self.w}" height="{h}" viewBox="0 0 {self.w} {h}" role="img">\n'
                f'<title>{title}</title>\n<style>{style}</style>\n<defs>{defs}</defs>\n'
                f'<rect class="bg" width="{self.w}" height="{h}"/>\n' + "\n".join(self.body) + "\n</svg>\n")


def claim(holds: bool, title: str) -> None:
    if not holds:
        raise SystemExit(f"figures: the numbers no longer bear out the title: {title}")


LO, HI = 1.0, 1.65
TICKS = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6)


def at(v: float, x0: float, x1: float) -> float:
    return x0 + (v - LO) / (HI - LO) * (x1 - x0)


def ratio_axis(s: Svg, x0, x1, top, bottom, size):
    """Gridlines and ticks of a rate over the rate without speculation, its baseline at 1.0 named."""
    for t in TICKS:
        x = at(t, x0, x1)
        s.rule(x, top, x, bottom, "mut" if t == LO else "grid", 2.0 if t == LO else 1.0)
        s.text(x, bottom + size + 5, f"{t:.1f}×", size, "mut", "middle")
    s.text(max(at(LO, x0, x1) - width("no speculation", size) / 2, 8.0), top - 7, "no speculation", size, "mut")


def interval(s: Svg, lo, mid, hi, y, x0, x1, role="a", half=3.0):
    """An interval as a line with its estimate as a tick across it."""
    claim(LO <= lo and hi <= HI, "every interval fits the axis")
    s.rule(at(lo, x0, x1), y, at(hi, x0, x1), y, role, 2.0)
    s.rule(at(mid, x0, x1), y - half, at(mid, x0, x1), y + half, role, 2.5)


HEAD_ROWS = [  # a group's title, or a row of it: label, key of read(), phase
    ("One request at a time, thinking on", None, None),
    ("responses up to 512 tokens", "m", "M"),
    ("the file's sampling", "q", "Q"),
    ("responses up to 2,048 tokens", "i", "I"),
    ("on upstream 4897f0762", "t2", "P"),
    ("prompts of 65,536 tokens", "j65", "J"),
    ("prompts of 113,664 tokens", "j113", "J"),
    ("other prompts, up to 2,048 tokens", "son", "S"),
    ("One request at a time, thinking off", None, None),
    ("responses up to 2,048 tokens", "off", "R"),
    ("other prompts, up to 2,048 tokens", "soff", "S"),
    ("Requests in flight, server full, thinking on", None, None),
    ("two in flight", "c2", "R"),
    ("four in flight", "c4", "R"),
    ("four in flight, other prompts", "s4", "S"),
    ("two in flight, a third set of prompts", "v2", "V"),
    ("four in flight, a third set of prompts", "v4", "V"),
    ("Requests in flight, server full, thinking off", None, None),
    ("two in flight, a third set of prompts", "voff2", "V"),
    ("four in flight, a third set of prompts", "voff4", "V"),
]
# the first figure's rows: a condition and the setups of HEAD_ROWS it gathers. A setup measured in more than
# one phase is drawn once, by the run HEAD_ROWS names
CONDITIONS = (("One request at a time, thinking on", ("m", "q", "i", "t2", "j65", "j113", "son")),
              ("One request at a time, thinking off", ("off", "soff")),
              ("2 requests at once, thinking on", ("c2", "v2")),
              ("4 requests at once, thinking on", ("c4", "s4", "v4")),
              ("2 requests at once, thinking off", ("voff2",)),
              ("4 requests at once, thinking off", ("voff4",)))


def span(d: dict, keys) -> str:
    lo, hi = min(d[k][0] for k in keys), max(d[k][0] for k in keys)
    return f"{lo:.2f}×" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f}–{hi:.2f}×"


def headline(d: dict, narrow: bool) -> tuple:
    claim(sorted(k for _, keys in CONDITIONS for k in keys) == sorted(k for _, k, _ in HEAD_ROWS if k),
          "every row is in one condition")
    single = [d[k][0] for _, keys in CONDITIONS[:2] for k in keys]
    crowd = [d[k][0] for _, keys in CONDITIONS[2:] for k in keys]
    claim(1.40 <= min(single) and max(single) < 1.55, "1.4 to 1.5 times as fast with one request at a time")
    claim(1.15 <= min(crowd) < 1.25 <= max(crowd) < 1.35, "1.2 to 1.3 times with requests at once")
    s = Svg(360 if narrow else 838)
    if narrow:
        y = s.lines(8, 24, ["With MTP, Qwen4 decoded", "1.4 to 1.5 times as fast"], 17, bold=True, leading=1.35)
        y = s.lines(8, y + 2, ["One request at a time; with 2 or 4 at once,", "1.2 to 1.3 times. MTP at draft depth 2",
                               "against no speculation, on an RTX 3090", "at stock clocks and 420 W."], 13, "mut")
        x0, x1, step = 16.0, 336.0, 8.0
    else:
        y = s.lines(8, 26, ["With MTP, Qwen4 decoded 1.4 to 1.5 times as fast"], 20, bold=True)
        y = s.lines(8, y + 2, ["One request at a time; with 2 or 4 requests at once, 1.2 to 1.3 times.",
                               "MTP at draft depth 2 against no speculation, on an RTX 3090 at stock clocks and 420 W."],
                    13.5, "mut")
        x0, x1, step = 330.0, 700.0, 7.0
    top = y + 14
    rows, y = [], top
    for label, keys in CONDITIONS:
        band = max(2, len(keys) - 1) * step
        h = (46 if narrow else 14) + band + 18
        rows.append((label, keys, y, h, band))
        y += h
    bottom = y + 2
    ratio_axis(s, x0, x1, top, bottom, 12 if narrow else 13)
    for label, keys, ytop, h, band in rows:
        count = "1 setup" if len(keys) == 1 else f"{len(keys)} setups"
        if narrow:
            value = span(d, keys)
            after = 8 + width(value, 16, True) + 10
            s.cover(6, ytop + 4, width(label, 13.5, True) + 4, 18)
            s.cover(6, ytop + 22, after + width(count, 12.5) - 4, 20)
            s.text(8, ytop + 18, label, 13.5, bold=True)
            s.text(8, ytop + 38, value, 16, bold=True)
            s.text(after, ytop + 38, count, 12.5, "mut")
            first = ytop + 50 + (band - step * (len(keys) - 1)) / 2
        else:
            middle = ytop + h / 2
            s.text(8, middle - 2, label, 15, bold=True)
            s.text(8, middle + 16, count, 13, "mut")
            s.text(830, middle + 6, span(d, keys), 18, anchor="end", bold=True)
            first = middle - step * (len(keys) - 1) / 2
        for i, key in enumerate(keys):
            v, lo, hi, _ = d[key]
            interval(s, lo, v, hi, first + step * i, x0, x1)
    foot = ["Each line is one setup with its confidence interval.",
            "One request: the average over prompts. 2 or 4 at once: the server's total rate while full."]
    if narrow:
        foot = ["Each line is one setup with its confidence", "interval. One request: the average over",
                "prompts. 2 or 4 at once: the server's", "total rate while full."]
    y = s.lines(8, bottom + (44 if narrow else 46), foot, 12 if narrow else 12.5, "mut")
    return s, y - 6


def depth(d: dict, narrow: bool) -> tuple:
    new, old = d["new"], d["old"]
    claim(max(new[n][0] for n in (3, 4, 5)) - new[2][0] <= 0.03 and new[5][0] < new[2][0] and old[3][0] < old[2][0],
          "drafting more than 2 tokens added little, or lost speed")
    claim(all(d["kind"][k][n + 1] > d["kind"][k][n] for k in ("code", "math") for n in (2, 3, 4)),
          "code and maths prompts still gained up to depth 5")
    rest = [(max((2, 3, 4, 5), key=v.get), max(v[3], v[4]) / v[2] - 1)
            for kind, v in d["kind"].items() if kind not in ("code", "math")]
    claim(all(best <= 4 and gain < 0.05 for best, gain in rest) and any(best > 2 for best, _ in rest),
          "some others gained a little up to depth 3 or 4")
    level = f"{new[2][3]:g} %"
    s = Svg(360 if narrow else 838)
    size = 13 if narrow else 14
    x0, x1 = (78.0, 296.0) if narrow else (170.0, 700.0)
    vx = 352 if narrow else 780
    if narrow:
        y = s.lines(8, 24, ["On average, drafting past 2 tokens", "added little, or lost speed"], 16, bold=True,
                    leading=1.35)
        y = s.lines(8, y + 2, ["MTP decode rate by draft depth, 100", "prompts, one request at a time, thinking",
                               "on, up to 512 tokens, RTX 3090 at stock", f"clocks, 420 W. Bars: {level} intervals.",
                               "Code and maths prompts still gained up", "to depth 5, some others a little to 3 or 4."],
                    13, "mut")
    else:
        y = s.lines(8, 26, ["On average, drafting beyond 2 tokens added little, or lost speed"], 20, bold=True)
        y = s.lines(8, y + 2, ["MTP decode rate by draft depth against no speculation: 100 prompts of ten kinds, one "
                               "request at a time,", "thinking on, responses up to 512 tokens, RTX 3090 at stock clocks "
                               f"and 420 W. Bars: {level} intervals.", "Code and maths prompts still gained up to "
                               "depth 5; some others gained a little up to depth 3 or 4."], 13.5, "mut")
    ky = y + 4
    s.dot(14, ky - 5, "a", 5)
    s.text(26, ky, "MTP layer of 2026-12-07 (new file)", size)
    lx2, ky2 = (8, ky + 20) if narrow else (320, ky)
    s.square(lx2 + 6, ky2 - 5, "b", 4.5)
    s.text(lx2 + 18, ky2, "older MTP layer (old file)", size)
    top = ky2 + 34
    y = top + 4.0
    rows = []
    for n in (1, 2, 3, 4, 5):
        series = [("new", "a", "dot")] + ([("old", "b", "square")] if n in old else [])
        h = 22 * len(series) + 14
        rows.append((n, series, y))
        y += h
    ratio_axis(s, x0, x1, top, y, 12 if narrow else 13)
    for n, series, ytop in rows:
        mid = ytop + 7 + 11 * len(series)
        s.text(8, mid + (-2 if n == 2 else 5), f"depth {n}", size, bold=(n == 2))
        if n == 2:
            s.text(8, mid + 15, "chosen", size - 1, "mut")
        for i, (name, role, shape) in enumerate(series):
            yc = ytop + 16 + 22 * i
            v, lo, hi, _ = d[name][n]
            claim(LO <= lo and hi <= HI, "every interval fits the axis")
            s.rule(at(lo, x0, x1), yc, at(hi, x0, x1), yc, role, 3.0)
            (s.dot if shape == "dot" else s.square)(at(v, x0, x1), yc, role, 5 if shape == "dot" else 4.5)
            s.text(vx, yc + 5, f"{v:.2f}×", size, "fg" if name == "new" else "mut", "end", name == "new")
    return s, y + 34


WATTS = (220, 250, 280, 350, 420)


def power(d: dict, narrow: bool) -> tuple:
    for arm in ("no speculation", "depth 2"):
        rate, energy = d["power"][arm][220][0], d["power"][arm][220][3]
        claim(0.85 <= rate <= 0.92 and 0.60 <= energy <= 0.72,
              "at 220 W about a tenth slower and about a third less energy per token")
    s = Svg(360 if narrow else 838)
    size = 13 if narrow else 14
    ylo, yhi = 0.6, 1.02
    if narrow:
        y = s.lines(8, 24, ["At 220 W instead of 420 W: a tenth", "slower, a third less energy per token"], 15,
                    bold=True, leading=1.35)
        y = s.lines(8, y + 2, ["Each arm against itself at 420 W, one", "request at a time, thinking on, up to",
                               "512 tokens, RTX 3090 at stock clocks.", "Energy is the card's own counter, board",
                               f"only. Upright bars: {d['k_level']:g} % intervals."], 13, "mut")
    else:
        y = s.lines(8, 26, ["At a 220 W limit: a tenth slower, a third less energy per token"], 20, bold=True)
        y = s.lines(8, y + 2, ["Each arm against itself at 420 W; one request at a time, thinking on, responses up to "
                               "512 tokens,", "RTX 3090 at stock clocks. Energy per token is from the card's own "
                               f"counter: board only. Upright bars: {d['k_level']:g} % intervals."], 13.5, "mut")
    ky = y + 4
    s.dot(14, ky - 5, "a", 5)
    s.text(26, ky, "MTP, depth 2", size)
    s.square(154, ky - 5, "b", 4.5)
    s.text(166, ky, "no speculation", size)
    first = ky + 38
    if narrow:
        panels = [(46.0, 340.0, first, first + 170.0), (46.0, 340.0, first + 246.0, first + 416.0)]
    else:
        panels = [(52.0, 390.0, first, first + 220.0), (470.0, 830.0, first, first + 220.0)]
    titles = ("decode rate, times that at 420 W", "energy per token, times that at 420 W")
    for (x0, x1, top, base), name, idx in zip(panels, titles, (0, 3)):
        s.text(x0 - 38, top - 16, name, size, bold=True)

        def px(w, x0=x0, x1=x1):
            return x0 + 40 + (w - 220) / 200 * (x1 - x0 - 50)

        def py(v, top=top, base=base):
            return base - (v - ylo) / (yhi - ylo) * (base - top)

        for t in (0.6, 0.7, 0.8, 0.9, 1.0):
            s.rule(x0, py(t), x1, py(t), "grid", 1.0)
            s.text(x0 - 6, py(t) + 4, f"{t:.1f}", size, "mut", "end")
        for w in WATTS:
            s.rule(px(w), base, px(w), base + 4, "mut")
            s.text(px(w), base + 19, str(w), size, "mut", "middle")
        s.text((x0 + x1) / 2, base + 37, "power limit, W", size, "mut", "middle")
        for arm, role, shape, dash in (("no speculation", "b", "square", "5 4"), ("depth 2", "a", "dot", "")):
            vals = d["power"][arm]
            s.poly([(px(w), py(vals[w][idx])) for w in WATTS], role, 1.5, dash)
            for w in WATTS:
                v, lo, hi = vals[w][idx:idx + 3]
                if lo != hi:
                    s.rule(px(w), py(hi), px(w), py(lo), role, 3.0)
                (s.dot if shape == "dot" else s.square)(px(w), py(v), role, 4 if shape == "dot" else 3.6)
        # the two values at 220 W, left of their points, the higher above and the lower below
        ends = sorted(((d["power"][arm][220][idx], role) for arm, role in (("no speculation", "b"), ("depth 2", "a"))),
                      reverse=True)
        for (v, role), dy in zip(ends, (-1, 11)):
            w = width(f"{v:.2f}", size, True)
            s.cover(px(220) - 9 - w, py(v) + dy - size * 0.78, w + 2, size * 0.84)
            s.text(px(220) - 8, py(v) + dy, f"{v:.2f}", size, role, "end", True)
    return s, panels[-1][3] + 46


FIGURES = {
    "headline": (headline, "With MTP, Qwen4 decoded 1.4 to 1.5 times as fast, one request at a time"),
    "depth": (depth, "On average, drafting beyond 2 tokens added little, or lost speed"),
    "power": (power, "At a 220 W limit, about a tenth slower and a third less energy per token than at 420 W"),
}


def tables(d: dict) -> str:
    out = ["# The numbers in the front page's figures", "",
           "Printed by `analysis/figures.py` from the reports it names. Intervals are each report's own; their levels",
           "differ, and they are corrected within one question of one phase only.", "",
           "## Figure 1: MTP at depth 2 against no speculation", "",
           "| case | condition | phase | ratio | interval | level |", "|---|---|---|---|---|---|"]
    group = ""
    for label, key, phase in HEAD_ROWS:
        if key is None:
            group = label
            continue
        v, lo, hi, level = d[key]
        out.append(f"| {group} | {label} | {phase} | {v:.4f} | {lo:.4f} to {hi:.4f} | {level:g} % |")
    out += ["", "Phase J compares each prompt over as many tokens as the shortest response to it had.",
            "Phase S's other prompts are 100 that were not used to choose the depth; with two in flight it did not judge depth 2.",
            "Phase V's are a third set of 100; with thinking off they are the prompts that chose the depth.",
            "", "Sources: " + ", ".join(f"[`{REPORTS[k]}`](../../{REPORTS[k]})" for k in "mqipjrsv") + ".", "",
            "## Figure 2: draft depth (Phase M)", "",
            "| MTP layer | depth | ratio | 99 % interval |", "|---|---|---|---|"]
    for name, text in (("new", "2026-12-07"), ("old", "older")):
        for n, (v, lo, hi, _) in d[name].items():
            out.append(f"| {text} | {n} | {v:.4f} | {lo:.4f} to {hi:.4f} |")
    out += ["", "By kind of prompt, the new layer over no speculation, each the mean over the kind's prompts:", "",
            "| kind | depth 1 | depth 2 | depth 3 | depth 4 | depth 5 |", "|---|---|---|---|---|---|"]
    for kind, text in KINDS.items():
        out.append(f"| {text} | " + " | ".join(f"{d['kind'][kind][n]:.4f}" for n in (1, 2, 3, 4, 5)) + " |")
    out += ["", f"Source: [`{REPORTS['m']}`](../../{REPORTS['m']}).", "",
            "## Figure 3: power limit (Phase K), each arm against itself at 420 W", "",
            f"| arm | limit, W | rate | {d['k_level']:g} % interval | energy per token | {d['k_level']:g} % interval |",
            "|---|---|---|---|---|---|"]
    for arm, rows in d["power"].items():
        for w in (350, 280, 250, 220):
            r, rl, rh, e, el, eh = rows[w]
            out.append(f"| {arm} | {w} | {r:.4f} | {rl:.4f} to {rh:.4f} | {e:.4f} | {el:.4f} to {eh:.4f} |")
    out += ["", "Energy is NVML's counter, the board alone, with no external meter.", "",
            f"Source: [`{REPORTS['k']}`](../../{REPORTS['k']}).", ""]
    return "\n".join(out)


def files() -> dict[str, str]:
    """Every file the script writes, by name."""
    d = read()
    out = {}
    for name, (draw, title) in FIGURES.items():
        for suffix, narrow, theme in (("", False, "light"), ("_dark", False, "dark"), ("_narrow", True, "auto")):
            svg, height = draw(d, narrow)
            out[f"{name}{suffix}.svg"] = svg.render(height, theme, title)
    out["numbers.md"] = tables(d)
    return out


def main(argv: list[str]) -> None:
    if len(argv) > 1:
        raise SystemExit("usage: figures.py [OUTDIR]")
    to = Path(argv[0]) if argv else OUT
    to.mkdir(parents=True, exist_ok=True)
    made = files()
    for name, text in made.items():
        (to / name).write_bytes(text.encode("utf-8"))
    print(f"{len(made)} files written to {to}")


if __name__ == "__main__":
    main(sys.argv[1:])
