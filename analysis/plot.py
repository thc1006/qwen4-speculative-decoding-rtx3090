"""The README's figures, drawn from the committed results.

    ~/.venvs/plot/bin/python analysis/plot.py      (matplotlib 3.11.1, numpy 2.5.2)

Every number goes through the functions the reports print from: `l2_report.rows`,
`l3_report.load` and `l3_report.ratio_table`, and `l3_dips.repetitions` and
`l3_dips.slow_cut`. A figure cannot then say something its report does not.

Sizes follow where the figures are read. On a repository's front page GitHub
shows the README in a column 838 CSS px wide at any window of 1280 px or more
(1012 px on the README's own page), and scales a wider image down. Type on the
screen is pt x 838 / (72 x width in inches), so at 7.6 in, 10.5 pt arrives at
16 px, the README's body size. 270 dpi gives 2052 px, twice the widest column,
for high-density screens. Two views of one result are stacked, never set side
by side.

Colour is Wong's palette (Nature Methods 8:441, 2011). In the L2 and L3
interference figures each colour comes with its own marker shape, except where
a mean in the interference figure is a tick, named by its row label, because
its interval is narrower than two markers. The repetitions figure is grey with
the slow repetitions filled. Dark-theme values are the ones the qwen3.8
repository measured against GitHub's dark background. Each figure is
written twice, light and dark, for a <picture> element with
prefers-color-scheme. PNG metadata carries no software version, so a rerun with
the same libraries writes the same bytes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtrans  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import l2_report  # noqa: E402
import l3_dips  # noqa: E402
import l3_report  # noqa: E402

L2_RUN = ROOT / "results/l2_20261205_012903"
L3_RUN = ROOT / "results/l3_20261205_025955"
OUT = ROOT / "analysis"
DPI = 270
W = 7.6
MINUS = "−"

PALETTE = {
    "light": {"blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73",
              "purple": "#CC79A7", "fg": "#111111", "mut": "#5a5a5a",
              "grid": "#d0d0d0", "bg": "#ffffff", "band": "#e8e8e8"},
    "dark": {"blue": "#4DA6E0", "vermillion": "#EE7733", "green": "#1FB894",
             "purple": "#E58FC2", "fg": "#e6edf3", "mut": "#9aa4b0",
             "grid": "#3a4149", "bg": "#0d1117", "band": "#21262d"},
}


def style(mode: str) -> dict:
    c = PALETTE[mode]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 13,
        "axes.labelsize": 10.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
        "figure.facecolor": c["bg"], "axes.facecolor": c["bg"],
        "savefig.facecolor": c["bg"], "text.color": c["fg"],
        "axes.labelcolor": c["fg"], "axes.edgecolor": c["mut"],
        "xtick.color": c["mut"], "ytick.color": c["fg"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "bold",
    })
    return c


def signed(v: float, dp: int = 1) -> str:
    """+1.2, −1.2, and 0.0 for anything that rounds to zero."""
    if round(v, dp) == 0:
        return f"{0:.{dp}f}"
    return f"{v:+.{dp}f}".replace("-", MINUS)


def right_of_axes(ax, fig, points: float):
    """A transform: x in points right of the axes' right edge, y in data."""
    return ax.get_yaxis_transform() + mtrans.ScaledTranslation(points / 72, 0, fig.dpi_scale_trans)


def header(fig, c, title: str, sub: str, top: float = 0.975) -> None:
    fig.text(0.012, top, title, fontsize=13, weight="bold", va="top")
    fig.text(0.012, top - 0.045, sub, fontsize=10.5, color=c["mut"], va="top", linespacing=1.3)


def save(fig, name: str, mode: str) -> None:
    path = OUT / (f"{name}.png" if mode == "light" else f"{name}_dark.png")
    fig.savefig(path, dpi=DPI, metadata={"Software": None})
    plt.close(fig)
    print(path.relative_to(ROOT))


# ---- L2: how the table is read ---------------------------------------------
L2_ROWS = [  # top to bottom
    ("read_lzmoff", "Copied into process memory", "--load-mode none", "blue", "o"),
    ("mmap_lzmon", "Mapped, rows read on demand", "--lazy-mode on, the default here", "green", "s"),
    ("mmap_lzmoff", "Mapped, prefetched at load", "--lazy-mode off", "vermillion", "D"),
]
# Invocations 8 to 10 span the timestamped other work (PREREGISTRATION.md, L2
# results); other work also ran earlier in the phase, which the subtitle says.
L2_OTHER_WORK = {8, 9, 10}


def l2_figure(mode: str) -> None:
    c = style(mode)
    rows, bad = l2_report.rows(L2_RUN)
    assert not bad, bad
    fig, axes = plt.subplots(2, 1, figsize=(W, 5.6))
    fig.subplots_adjust(left=0.335, right=0.895, top=0.76, bottom=0.08, hspace=0.62)
    header(fig, c, "Where the 11.5 GB n-gram table is read from (L2)",
           "llama-bench, six invocations per placement, offset upward in run order;\n"
           "a bar marks the mean. Hollow: invocations 8 to 10, which span the\n"
           "timestamped other work; other work also ran earlier in the phase.")
    for ax, test, lo, hi, step, note in ((axes[0], "tg128", 100, 140, 10, "axis from 100"),
                                         (axes[1], "pp512", 0, 5500, 1000, "axis from 0")):
        for y, (cond, name, flag, col, mk) in enumerate(L2_ROWS):
            pts = sorted((r for r in rows if r["cond"] == cond), key=lambda r: r["seq"])
            yy = len(L2_ROWS) - 1 - y
            for i, r in enumerate(pts):
                hollow = r["seq"] in L2_OTHER_WORK
                # hollow markers above the filled ones and the mean bar
                ax.plot(r[test], yy + (i - 2.5) * 0.09, mk, ms=5.5, mew=1.2,
                        mec=c[col], mfc=c["bg"] if hollow else c[col],
                        zorder=6 if hollow else 3)
            mean = sum(r[test] for r in pts) / len(pts)
            ax.plot([mean, mean], [yy - 0.32, yy + 0.32], color=c["fg"], lw=1.4, zorder=4)
            ax.text(1.0, yy, f"{mean:,.0f}" if test == "pp512" else f"{mean:.1f}",
                    transform=right_of_axes(ax, fig, 8), va="center")
        ax.set_yticks(range(len(L2_ROWS)))
        ax.set_yticklabels([f"{n}\n{f}" for _, n, f, _, _ in reversed(L2_ROWS)])
        for lab in ax.get_yticklabels():
            lab.set_linespacing(1.25)
        ax.set_ylim(-0.6, len(L2_ROWS) - 0.4)
        ax.set_xlim(lo, hi)
        ax.set_xticks(range(lo, hi + 1, step))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="x", color=c["grid"], lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{test}, tok/s, " + ("decode" if test == "tg128" else "prompt processing")
                     + f" ({note})", fontsize=10.5, pad=6)
        ax.text(1.0, len(L2_ROWS) - 0.45, "mean", transform=right_of_axes(ax, fig, 8),
                color=c["mut"], va="bottom")
    save(fig, "plot_l2_placement", mode)


# ---- L3: does other work slow the benchmark ---------------------------------
MARKER_PT = 6.5
L3_GROUPS = [  # top to bottom; a gap separates the groups. Numbers are vCPUs.
    [("N2", "idle, second reference", "blue", "o")],
    [("C", "3 CPU workers, 8–10", "green", "s"),
     ("M", "memory bandwidth, 8–10", "green", "s"),
     ("R", "repo's tests, 8–10", "green", "s")],
    [("T0", "GPU sampler stopped", "purple", "D")],
    [("W", "20 % of vCPU 7", "vermillion", "^"),
     ("P", "8 CPU workers, 0–7", "vermillion", "^")],
]


def l3_rows():
    """(y, cond, label, colour, marker), top row highest, half a row between groups."""
    out, y = [], 0.0
    for g in L3_GROUPS:
        for cond, label, col, mk in g:
            out.append((y, cond, label, col, mk))
            y -= 1
        y -= 0.5
    return out


def l3_figure(mode: str) -> None:
    c = style(mode)
    rows, _ = l3_report.load(L3_RUN)
    assert not l3_report.complete(L3_RUN, rows)
    void, table = l3_report.ratio_table(rows)
    assert not void
    layout = l3_rows()
    fig, axes = plt.subplots(2, 1, figsize=(W, 8.4))
    fig.subplots_adjust(left=0.315, right=0.625, top=0.80, bottom=0.07, hspace=0.36)
    header(fig, c, "Does other work on the host slow the benchmark? (L3)",
           "Change against the idle reference, mean over ten rounds, 90 % interval.\n"
           "Shaded: the bound registered before the run. 8–10 and 0–7 are vCPUs.\n"
           "A tick marks a mean whose interval is narrower than two markers; values right.")
    for ax, test in ((axes[0], "tg128"), (axes[1], "pp512")):
        b = 100 * l3_report.BOUND[test]
        ax.axvspan(-b, b, color=c["band"], zorder=0, lw=0)
        for e in (-b, b):   # the band alone is 1.2:1 against the background
            ax.axvline(e, color=c["mut"], lw=1.2, ls=(0, (4, 3)), zorder=0.6)   # above the grid
        ax.axvline(0, color=c["mut"], lw=0.8, zorder=1)
        # points per percentage point on this axis, so a mark's width can be
        # compared with the interval it sits on
        pt_per_pc = (fig.subplotpars.right - fig.subplotpars.left) * W * 72 / (3 - (-15))
        for yy, cond, name, col, mk in layout:
            x = table[(cond, test)]
            m, lo, hi = (100 * (x[k] - 1) for k in ("ratio", "lo", "hi"))
            ax.plot([lo, hi], [yy, yy], color=c[col], lw=2.0, solid_capstyle="butt", zorder=2)
            # A marker wider than half its interval would hide a width the data
            # have, so such a mean is a tick, and the value is printed beside it.
            # the diamond is drawn sqrt(2) wider than its size; compare the shape's real width
            width = MARKER_PT * (2 ** 0.5 if mk == "D" else 1)
            if (hi - lo) * pt_per_pc < 2 * width:
                ax.plot([m, m], [yy - 0.3, yy + 0.3], color=c[col], lw=1.2, zorder=3)
            else:
                ax.plot(m, yy, mk, ms=MARKER_PT, mfc=c[col], mec=c["bg"], mew=0.6, zorder=3)
            verdict = ("yes" if x["eq"] else "below" if x["slower"] else "not shown")
            ax.text(1.0, yy, signed(m), transform=right_of_axes(ax, fig, 34), va="center", ha="right")
            ax.text(1.0, yy, f"{signed(lo)} to {signed(hi)}", transform=right_of_axes(ax, fig, 40),
                    va="center", color=c["mut"])
            ax.text(1.0, yy, verdict, transform=right_of_axes(ax, fig, 126), va="center",
                    weight="bold" if verdict != "yes" else "normal")
        top = layout[0][0] + 0.55
        for pts, txt, ha in ((34, "mean", "right"), (40, "interval", "left"),
                             (126, "within bound?", "left")):
            ax.text(1.0, top, txt, transform=right_of_axes(ax, fig, pts), color=c["mut"],
                    va="bottom", ha=ha)
        ax.set_yticks([r[0] for r in layout])
        ax.set_yticklabels([f"{name}  {cond}" for _, cond, name, _, _ in layout])
        ax.set_ylim(layout[-1][0] - 0.6, layout[0][0] + 0.6)
        ax.set_xlim(-15, 3)
        ax.set_xticks(range(-12, 1, 4))
        ax.set_xticks(range(-14, 3, 2), minor=True)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:+.0f}".replace("-", MINUS) if v else "0"))
        ax.grid(axis="x", which="both", color=c["grid"], lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("change, %", color=c["mut"])
        ax.set_title(f"{test}, bound {MINUS}{b:.0f} to +{b:.0f} %", fontsize=10.5, pad=18)
    save(fig, "plot_l3_interference", mode)


# ---- L3: where the slow pp512 repetitions fall ------------------------------
REP_GROUPS = [
    (("N", "N2", "C"), "N, N2, C: idle, and 3 CPU workers on vCPUs 8–10"),
    (("M", "R", "T0"), "M, R, T0: memory bandwidth, tests, sampler stopped"),
    (("W", "P"), "W, P: load on the benchmark's own vCPUs"),
]


def l3_repetitions_figure(mode: str) -> None:
    c = style(mode)
    inv, _, _, skipped = l3_dips.repetitions(L3_RUN)
    assert not skipped
    ref, cut = l3_dips.slow_cut(inv)
    inv = sorted(inv)
    pos = {seq: i + 1 for i, (seq, _, _, _) in enumerate(inv)}
    fig, axes = plt.subplots(3, 1, figsize=(W, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.125, right=0.975, top=0.745, bottom=0.08, hspace=0.45)
    header(fig, c, "pp512 repetitions in the order they ran (L3)",
           f"Five per counted invocation. Dashed: {cut:,.0f} tok/s, 0.9 of the median\n"
           "idle repetition, a cut defined after the run. Below it: filled.")
    starts = {}
    for seq, rnd, _, _ in inv:
        starts.setdefault(rnd, pos[seq])
    for ax, (conds, label) in zip(axes, REP_GROUPS):
        hi_x, hi_y, lo_x, lo_y = [], [], [], []
        for seq, _, cond, pp in inv:
            if cond in conds:
                for v in pp:
                    (lo_x if v < cut else hi_x).append(pos[seq])
                    (lo_y if v < cut else hi_y).append(v)
        ax.plot(hi_x, hi_y, "o", ms=3.2, mfc="none", mec=c["mut"], mew=0.7, ls="none", zorder=2)
        ax.plot(lo_x, lo_y, "o", ms=4.2, mfc=c["fg"], mec=c["fg"], mew=0.7,
                ls="none", zorder=3)
        ax.axhline(cut, color=c["fg"], lw=1.1, ls=(0, (5, 3)), zorder=1)
        for rnd, x0 in starts.items():
            if rnd > 1:
                ax.axvline(x0 - 0.5, color=c["grid"], lw=0.8, zorder=0)
        ax.set_title(f"{label}: {len(lo_x)} of {len(lo_x) + len(hi_x)} below",
                     fontsize=10.5, pad=22 if ax is axes[0] else 4, weight="normal")
        ax.set_ylim(3600, 5000)
        ax.set_yticks([3700, 4300, 4900])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="y", color=c["grid"], lw=0.6)
        ax.set_axisbelow(True)
    sec = axes[0].secondary_xaxis("top")
    ends = {rnd: max(pos[s] for s, r, _, _ in inv if r == rnd) for rnd in starts}
    sec.set_xticks([(starts[r] + ends[r]) / 2 for r in sorted(starts)])
    sec.set_xticklabels([str(r) for r in sorted(starts)])
    sec.tick_params(length=0, colors=c["mut"], pad=2)
    sec.spines["top"].set_visible(False)
    axes[0].text(-0.01, 1.0, "round", transform=axes[0].transAxes, ha="right", va="bottom",
                 color=c["mut"])
    axes[-1].set_xlim(0.3, len(inv) + 0.7)
    axes[-1].set_xlabel("counted invocation, in run order")
    axes[1].set_ylabel("pp512, tok/s")
    save(fig, "plot_l3_repetitions", mode)


def tables() -> str:
    """The numbers each figure draws, as the README's tables under it."""
    out = ["<!-- written by analysis/plot.py -->", "", "plot_l2_placement", "",
           "| placement | tg128 mean | tg128 range | pp512 mean | pp512 range |",
           "|---|---|---|---|---|"]
    rows, _ = l2_report.rows(L2_RUN)
    for cond, name, flag, _, _ in L2_ROWS:
        g = [r for r in rows if r["cond"] == cond]
        tg = [r["tg128"] for r in g]
        pp = [r["pp512"] for r in g]
        out.append(f"| {name} (`{flag.split(',')[0]}`) | {sum(tg) / len(tg):.2f} | "
                   f"{min(tg):.2f} to {max(tg):.2f} | {sum(pp) / len(pp):,.2f} | "
                   f"{min(pp):,.2f} to {max(pp):,.2f} |")
    out += ["", "plot_l3_interference", "",
            "| condition | tg128, % | 90 % interval | within 1 %? | pp512, % | 90 % interval | within 2 %? |",
            "|---|---|---|---|---|---|---|"]
    r3, _ = l3_report.load(L3_RUN)
    _, table = l3_report.ratio_table(r3)
    for _, cond, name, _, _ in l3_rows():
        cells = []
        for t in ("tg128", "pp512"):
            x = table[(cond, t)]
            v = "yes" if x["eq"] else "below" if x["slower"] else "not shown"
            cells += [signed(100 * (x["ratio"] - 1)),
                      f"{signed(100 * (x['lo'] - 1))} to {signed(100 * (x['hi'] - 1))}", v]
        out.append(f"| {cond}, {name} | " + " | ".join(cells) + " |")
    out += ["", "plot_l3_repetitions", "",
            "| conditions | repetitions | below the cut | invocations with one or more below | lowest |",
            "|---|---|---|---|---|"]
    inv, _, _, _ = l3_dips.repetitions(L3_RUN)
    _, cut = l3_dips.slow_cut(inv)
    for conds, label in REP_GROUPS:
        g = [pp for _, _, c, pp in inv if c in conds]
        below = [v for pp in g for v in pp if v < cut]
        out.append(f"| {', '.join(conds)} | {sum(len(pp) for pp in g)} | {len(below)} | "
                   f"{sum(min(pp) < cut for pp in g)} of {len(g)} | {min(v for pp in g for v in pp):,.0f} |")
    out.append(f"\nCut: {cut:,.1f} tok/s.")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (OUT / "figure_numbers.md").write_text(tables())
    for mode in ("light", "dark"):
        l2_figure(mode)
        l3_figure(mode)
        l3_repetitions_figure(mode)
