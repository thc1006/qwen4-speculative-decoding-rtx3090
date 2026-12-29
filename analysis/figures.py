#!/usr/bin/env python3
"""The front page's three figures, drawn from the committed reports.

    python3 analysis/figures.py [OUTDIR]     docs/figures by default

Every plotted number is read from a report under analysis/ by a pattern that must match exactly one line. The
script writes, for each figure, a light and a dark SVG 838 px wide and a 360 px SVG that follows the reader's
colour scheme, and numbers.md, the same numbers as tables. analysis/front_page.py reads the same numbers for
the text beside the figures. Standard library only; tests/test_front_page.py regenerates the files and compares
them byte for byte.
"""
from __future__ import annotations

import math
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


def s_row(cond: str) -> list:
    """Phase S's family E: depth 2 over no speculation at a condition on its own 100 prompts, a judged row."""
    text = read_report("s")
    start = text.index("\n### Family E:")
    table = text[start:text.index("\n### ", start + 1)]
    return one("s", rf"^\| {cond} \| depth 2 over no speculation \| {NUM} \| {NUM} to {NUM} \| [^|]*\| [^|]*\| [^|]*\| "
                    r"faster, by more than 1 % \|$", table) \
        + one("s", r"^### Family E: each depth over no speculation at its condition, ([0-9.]+) % two-sided")


def read() -> dict:
    d: dict = {}
    m_base = "baseline-pr33778-mtp1207"
    d["new"] = {n: family("m", f"spec-mtpe-n{n}-pr33778-mtp1207", m_base) for n in (1, 2, 3, 4, 5)}
    d["old"] = {n: one("m", rf"^- spec-mtpe-n{n}-pr33778 against baseline-pr33778: {NUM} \({NUM} to {NUM}, {NUM} %\)")
                for n in (1, 2, 3)}
    d["m"] = d["new"][2]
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
DARK = {"bg": "#0d1117", "fg": "#e6edf3", "mut": "#9198a1", "grid": "#30363d", "a": "#56b4e9", "b": "#e8853a"}
FONT = "system-ui,-apple-system,'Segoe UI',Helvetica,Arial,'DejaVu Sans',sans-serif"


class Svg:
    """Shapes carry a role (fg, mut, grid, a, b), so one drawing gives a light, a dark or an adaptive file."""

    def __init__(self, width: int):
        self.w, self.body = width, []

    def text(self, x, y, s, size=14, role="fg", anchor="start", bold=False):
        s = s.replace("&", "&amp;").replace("<", "&lt;")
        b = ' font-weight="600"' if bold else ""
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        self.body.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}"{a}{b} class="f-{role}">{s}</text>')

    def line(self, x1, y1, x2, y2, role="grid", width=1.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.body.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke-width="{width}"'
                         f'{d} class="s-{role}"/>')

    def dot(self, x, y, role="a", r=4.0):
        self.body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="f-{role}"/>')

    def square(self, x, y, role="b", r=3.8):
        self.body.append(f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" class="f-{role}"/>')

    def poly(self, pts, role="a", width=1.5, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.body.append(f'<polyline points="{p}" fill="none" stroke-width="{width}"{d} class="s-{role}"/>')

    @staticmethod
    def css(c: dict) -> str:
        return (f".bg{{fill:{c['bg']}}}" + "".join(f".f-{k}{{fill:{c[k]}}}.s-{k}{{stroke:{c[k]}}}"
                                                 for k in ("fg", "mut", "grid", "a", "b")))

    def render(self, height: float, theme: str, title: str) -> str:
        style = self.css(LIGHT if theme != "dark" else DARK)
        if theme == "auto":
            style += "@media (prefers-color-scheme:dark){" + self.css(DARK) + "}"
        h = int(math.ceil(height))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{h}" viewBox="0 0 {self.w} {h}" '
                f'role="img" font-family="{FONT}">\n<title>{title}</title>\n<style>{style}</style>\n'
                f'<rect class="bg" width="{self.w}" height="{h}"/>\n' + "\n".join(self.body) + "\n</svg>\n")


LO, HI = 1.0, 1.65
TICKS = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6)


def xlog(v: float, x0: float, x1: float) -> float:
    return x0 + (math.log(v / LO) / math.log(HI / LO)) * (x1 - x0)


def axis(s: Svg, x0, x1, top, bottom, size):
    for t in TICKS:
        x = xlog(t, x0, x1)
        s.line(x, top, x, bottom, "mut" if t == 1.0 else "grid", 2.0 if t == 1.0 else 1.0)
        s.text(x, bottom + size + 4, f"{t:.1f}", size, "mut", "middle")


def whisker(s: Svg, lo, mid, hi, y, x0, x1, role, shape="dot"):
    s.line(xlog(lo, x0, x1), y, xlog(hi, x0, x1), y, role, 3.0)
    x = xlog(mid, x0, x1)
    if shape == "dot":
        s.line(x, y - 8, x, y + 8, role, 2.5)
    else:
        s.square(x, y, role)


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
]


def headline(d: dict, narrow: bool) -> tuple:
    s = Svg(360 if narrow else 838)
    if not narrow:
        x0, x1 = 300.0, 718.0
        s.text(x1 + 50, 20, "ratio", 14, "mut", "end")
        s.text(822, 20, "phase", 14, "mut", "end")
        s.text(x0, 20, "no speculation", 14, "mut", "middle")
        y = 30.0
        rows = []
        for label, key, phase in HEAD_ROWS:
            h = 34 if key is None else 30
            rows.append((label, key, phase, y + h / 2, y))
            y += h
        axis(s, x0, x1, 30, y + 4, 14)
        for label, key, phase, yc, ytop in rows:
            if key is None:
                # the axis lines stop where a group's title would cross them
                s.body.append(f'<rect class="bg" x="0" y="{ytop + 9:.1f}" width="{x1 + 6:.1f}" height="22"/>')
                s.text(8, yc + 8, label, 15, "fg", bold=True)
                continue
            s.text(22, yc + 5, label, 15)
            v, lo, hi, _ = d[key]
            whisker(s, lo, v, hi, yc, x0, x1, "a")
            s.text(x1 + 50, yc + 5, f"{v:.2f}", 15, "fg", "end", bold=True)
            s.text(822, yc + 5, phase, 14, "mut", "end")
        s.text((x0 + x1) / 2, y + 44, "decode rate, times that without speculation (log scale)", 14, "mut", "middle")
        return s, y + 56
    x0, x1 = 16.0, 344.0
    s.text(x0 - 6, 18, "no speculation", 13, "mut")
    y = 26.0
    rows = []
    for label, key, phase in HEAD_ROWS:
        h = 30 if key is None else 42
        rows.append((label, key, phase, y))
        y += h
    axis(s, x0, x1, 26, y + 2, 13)
    for label, key, phase, ytop in rows:
        if key is None:
            s.body.append(f'<rect class="bg" x="0" y="{ytop + 3:.1f}" width="360" height="24"/>')
            s.text(8, ytop + 20, label, 14, "fg", bold=True)
            continue
        v, lo, hi, _ = d[key]
        s.body.append(f'<rect class="bg" x="{x0 + 4:.1f}" y="{ytop + 2:.1f}" width="{360 - x0 - 4:.1f}" height="20"/>')
        s.text(x0 + 8, ytop + 17, f"{label} ({phase})", 13)
        s.text(352, ytop + 17, f"{v:.2f}", 14, "fg", "end", bold=True)
        whisker(s, lo, v, hi, ytop + 30, x0, x1, "a")
    s.text(180, y + 38, "times the rate without speculation", 13, "mut", "middle")
    s.text(180, y + 55, "(log scale)", 13, "mut", "middle")
    return s, y + 66


def depth(d: dict, narrow: bool) -> tuple:
    s = Svg(360 if narrow else 838)
    size = 13 if narrow else 15
    x0, x1 = (78.0, 296.0) if narrow else (170.0, 718.0)
    vx = 352 if narrow else x1 + 68
    ky = 18
    lx = 8 if narrow else x0
    s.dot(lx + 6, ky - 5, "a", 5)
    s.text(lx + 18, ky, "MTP layer of 2026-12-07" if narrow else "MTP layer of 2026-12-07 (new file)", size)
    lx2 = lx if narrow else x0 + 300
    ky2 = ky + 20 if narrow else ky
    s.square(lx2 + 6, ky2 - 5, "b", 4.5)
    s.text(lx2 + 18, ky2, "older layer" if narrow else "older layer (old file)", size)
    top = ky2 + 14
    y = top + 4.0
    rows = []
    for n in (1, 2, 3, 4, 5):
        series = [("new", "a", "dot")] + ([("old", "b", "square")] if n in d["old"] else [])
        h = 22 * len(series) + 14
        rows.append((n, series, y))
        y += h
    axis(s, x0, x1, top, y, 13 if narrow else 14)
    for n, series, ytop in rows:
        label = f"depth {n}"
        mid = ytop + 7 + 11 * len(series)
        s.text(8, mid + (-2 if n == 2 else 5), label, size, "fg", bold=(n == 2))
        if n == 2:
            s.text(8, mid + 15, "chosen", size - 1, "mut")
        for i, (name, role, shape) in enumerate(series):
            yc = ytop + 16 + 22 * i
            v, lo, hi, _ = d[name][n]
            s.line(xlog(lo, x0, x1), yc, xlog(hi, x0, x1), yc, role, 3.0)
            (s.dot if shape == "dot" else s.square)(xlog(v, x0, x1), yc, role, 5 if shape == "dot" else 4.5)
            s.text(vx, yc + 5, f"{v:.2f}", size, "fg" if name == "new" else "mut", "end", bold=(name == "new"))
    xm = 180 if narrow else (x0 + x1) / 2
    if narrow:
        s.text(xm, y + 38, "times the rate without speculation", 13, "mut", "middle")
        s.text(xm, y + 55, "(log scale)", 13, "mut", "middle")
        return s, y + 66
    s.text(xm, y + 44, "decode rate, times that without speculation, same file (log scale)", 14, "mut", "middle")
    return s, y + 56


WATTS = (220, 250, 280, 350, 420)


def power(d: dict, narrow: bool) -> tuple:
    s = Svg(360 if narrow else 838)
    size = 13 if narrow else 14
    ylo, yhi = 0.6, 1.02
    s.dot(14, 13, "a", 5)
    s.text(26, 18, "MTP, depth 2", size)
    s.square(154, 13, "b", 4.5)
    s.text(166, 18, "no speculation", size)
    if narrow:
        panels = [(46.0, 316.0, 62.0, 232.0), (46.0, 316.0, 318.0, 488.0)]
        bottom = 532
    else:
        panels = [(52.0, 372.0, 62.0, 282.0), (470.0, 790.0, 62.0, 282.0)]
        bottom = 326
    titles = ("decode rate, times that at 420 W", "energy per token, times that at 420 W")
    for (x0, x1, top, base), title, idx in zip(panels, titles, (0, 3)):
        s.text(x0 - 38, top - 16, title, size, "fg", bold=True)

        def px(w, x0=x0, x1=x1):
            return x0 + 8 + (w - 220) / 200 * (x1 - x0 - 16)

        def py(v, top=top, base=base):
            return base - (v - ylo) / (yhi - ylo) * (base - top)

        for t in (0.6, 0.7, 0.8, 0.9, 1.0):
            s.line(x0, py(t), x1, py(t), "grid", 1.0)
            s.text(x0 - 6, py(t) + 4, f"{t:.1f}", size, "mut", "end")
        for w in WATTS:
            s.line(px(w), base, px(w), base + 4, "mut")
            s.text(px(w), base + 19, str(w), size, "mut", "middle")
        s.text((x0 + x1) / 2, base + 37, "power limit, W", size, "mut", "middle")
        for arm, role, shape, dx, dash in (("no speculation", "b", "square", 0, "5 4"), ("depth 2", "a", "dot", 0, "")):
            vals = d["power"][arm]
            s.poly([(px(w) + dx, py(vals[w][idx])) for w in WATTS], role, 1.5, dash)
            for w in WATTS:
                v, lo, hi = vals[w][idx:idx + 3]
                if lo != hi:
                    s.line(px(w) + dx, py(hi), px(w) + dx, py(lo), role, 3.0)
                (s.dot if shape == "dot" else s.square)(px(w) + dx, py(v), role, 4 if shape == "dot" else 3.6)
        lo_d2, lo_b = d["power"]["depth 2"][220][idx], d["power"]["no speculation"][220][idx]
        upper, lower = (lo_b, lo_d2) if lo_b >= lo_d2 else (lo_d2, lo_b)
        s.text(px(220) + 2, py(upper) - 10, f"{upper:.2f}", size, "b" if upper == lo_b else "a", "middle", True)
        s.text(px(220) + 2, py(lower) + 22, f"{lower:.2f}", size, "a" if lower == lo_d2 else "b", "middle", True)
    return s, bottom


FIGURES = {
    "headline": (headline, "Decode rate with MTP at draft depth 2 against no speculation, stock clocks"),
    "depth": (depth, "Decode rate by MTP draft depth for the new and the older MTP layer, stock clocks"),
    "power": (power, "Decode rate and board energy per token by power limit, stock clocks"),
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
            "", "Sources: " + ", ".join(f"[`{REPORTS[k]}`](../../{REPORTS[k]})" for k in "mqipjrs") + ".", "",
            "## Figure 2: draft depth (Phase M)", "",
            "| MTP layer | depth | ratio | 99 % interval |", "|---|---|---|---|"]
    for name, text in (("new", "2026-12-07"), ("old", "older")):
        for n, (v, lo, hi, _) in d[name].items():
            out.append(f"| {text} | {n} | {v:.4f} | {lo:.4f} to {hi:.4f} |")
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
