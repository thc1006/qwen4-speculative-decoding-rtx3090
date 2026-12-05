"""The README's figures, drawn from the committed results.

    ~/.venvs/plot/bin/python analysis/plot.py      (matplotlib 3.11.1, numpy 2.5.2)

Every number goes through the functions the reports print from: `l2_report.rows`,
`l3_report.load` and `l3_report.ratio_table`, `l3_dips.repetitions` and
`l3_dips.slow_cut`, and what `a_report.main` and `b_report.main` leave in their
`RESULT`. A figure cannot then say something its report does not. The ranges
and acceptances assumed before Phase A come from `a_predictions.py`.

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

import contextlib
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtrans  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_predictions  # noqa: E402
import a_report  # noqa: E402
import b_report  # noqa: E402
import l2_report  # noqa: E402
import l3_dips  # noqa: E402
import l3_report  # noqa: E402

L2_RUN = ROOT / "results/l2_20261205_012903"
L3_RUN = ROOT / "results/l3_20261205_025955"
A_RUN = ROOT / "results/a_20261205_144004"
B_RUN = ROOT / "results/b_20261205_191636"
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


# ---- A: MTP speculative decoding by draft depth -------------------------------
def a_result() -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        a_report.main(A_RUN)
    r = dict(a_report.RESULT)
    assert r["verdicts"] and r["phase"] == "A", r
    return r


def a_figure(mode: str) -> None:
    c = style(mode)
    r = a_result()
    depths = sorted(r["est"])
    fig, axes = plt.subplots(2, 1, figsize=(W, 5.9), gridspec_kw={"height_ratios": [1, 1]})
    fig.subplots_adjust(left=0.185, right=0.6, top=0.735, bottom=0.08, hspace=0.62)
    six = [n for n in depths if r["blocks"][n] == a_report.REPEATS]
    fewer = sorted({r["blocks"][n] for n in depths} - {a_report.REPEATS})
    words = {4: "four", 5: "five"}
    blocks = (f"six blocks, {', '.join(words.get(b, str(b)) for b in fewer)} counted at depths "
              f"{' and '.join(str(n) for n in depths if n not in six)}" if fewer else "six blocks")
    header(fig, c, "MTP speculative decoding by draft depth (A)",
           f"MT-Bench's first turns, 40 prompts, {blocks}. Interval: 98.75 %.\n"
           "Grey, above: the ratio range predicted before the run. Grey, below: the\n"
           "acceptance assumed in deriving that range, not itself a prediction.")
    lo_x, hi_x = 0.65, 1.45
    ax = axes[0]
    pt_per_unit = (fig.subplotpars.right - fig.subplotpars.left) * W * 72 / (hi_x - lo_x)
    for n in depths:
        y = -n
        plo, phi = a_predictions_range(n)
        ax.fill_between([plo, phi], y - 0.28, y + 0.28, color=c["band"], lw=0, zorder=0.5)
        for e in (plo, phi):   # the band alone is about 1.2:1 against the dark background
            ax.plot([e, e], [y - 0.28, y + 0.28], color=c["mut"], lw=0.9, zorder=0.6)
        m, lo, hi = r["est"][n]
        ax.plot([lo, hi], [y, y], color=c["blue"], lw=2.0, solid_capstyle="butt", zorder=2)
        if (hi - lo) * pt_per_unit < 2 * MARKER_PT:
            ax.plot([m, m], [y - 0.3, y + 0.3], color=c["blue"], lw=1.2, zorder=3)
        else:
            ax.plot(m, y, "o", ms=MARKER_PT, mfc=c["blue"], mec=c["bg"], mew=0.6, zorder=3)
        ax.text(1.0, y, f"{m:.3f}", transform=right_of_axes(ax, fig, 40), va="center", ha="right")
        ax.text(1.0, y, f"{lo:.3f} to {hi:.3f}", transform=right_of_axes(ax, fig, 46), va="center",
                color=c["mut"])
        ax.text(1.0, y, f"{plo:.2f} to {phi:.2f}", transform=right_of_axes(ax, fig, 132), va="center",
                color=c["mut"])
    for pts, txt, ha in ((40, "ratio", "right"), (46, "interval", "left"), (132, "predicted", "left")):
        ax.text(1.0, -0.45, txt, transform=right_of_axes(ax, fig, pts), color=c["mut"], va="bottom", ha=ha)
    ax.axvline(1.0, color=c["mut"], lw=0.8, zorder=1)
    ax.set_xlim(lo_x, hi_x)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
    ax.set_xlabel("decode rate against no speculation (1 = no speculation)", color=c["mut"])
    ax.set_title("Decode rate", fontsize=10.5, pad=18)
    ax2 = axes[1]
    for n in depths:
        y = -n
        assumed = a_predictions.A[n]
        got = r["accept"][n]
        ax2.fill_between([assumed - a_predictions.DA, assumed + a_predictions.DA], y - 0.28, y + 0.28,
                         color=c["band"], lw=0, zorder=0.5)
        for e in (assumed - a_predictions.DA, assumed + a_predictions.DA):
            ax2.plot([e, e], [y - 0.28, y + 0.28], color=c["mut"], lw=0.9, zorder=0.6)
        # a tick, not a dot: at depth 4 the value lies 2.5 pt from the band, less than a dot's radius
        ax2.plot([got, got], [y - 0.3, y + 0.3], color=c["blue"], lw=1.6, zorder=3)
        ax2.text(1.0, y, f"{got:.3f}", transform=right_of_axes(ax2, fig, 40), va="center", ha="right")
        ax2.text(1.0, y, f"{assumed - a_predictions.DA:.2f} to {assumed + a_predictions.DA:.2f}",
                 transform=right_of_axes(ax2, fig, 132), va="center", color=c["mut"])
    for pts, txt, ha in ((40, "measured", "right"), (132, "assumed", "left")):
        ax2.text(1.0, -0.45, txt, transform=right_of_axes(ax2, fig, pts), color=c["mut"], va="bottom", ha=ha)
    ax2.set_xlim(0, 1)
    ax2.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel("drafted tokens accepted", color=c["mut"])
    ax2.set_title("Acceptance", fontsize=10.5, pad=18)
    for a_ in axes:
        a_.set_yticks([-n for n in depths])
        a_.set_yticklabels([f"depth {n}" + (" (chosen)" if n == r["pick"] else "") for n in depths])
        a_.set_ylim(-depths[-1] - 0.6, -depths[0] + 0.6)
        a_.grid(axis="x", color=c["grid"], lw=0.6)
        a_.set_axisbelow(True)
        a_.tick_params(axis="y", length=0)
        a_.spines["left"].set_visible(False)
    save(fig, "plot_a_depth", mode)


def a_predictions_range(n: int) -> tuple[float, float]:
    """Phase A's predicted ratio range at depth n, as registered (a_report.PREDICTED),
    checked against a_predictions.py's inputs rounded as the registration printed them."""
    k0, k1 = a_predictions.K0, a_predictions.K1
    derived = (a_predictions.ratio(n, a_predictions.A[n] - a_predictions.DA, k0[2], k1[2]),
               a_predictions.ratio(n, a_predictions.A[n] + a_predictions.DA, k0[0], k1[0]))
    assert tuple(round(x, 2) for x in derived) == a_report.PREDICTED[n], (n, derived)
    return a_report.PREDICTED[n]


# ---- B: decode and prompt processing by context depth -------------------------
B_SERIES = [("f16", "blue", "o", -3.0), ("q8_0", "vermillion", "s", 3.0)]


def b_result() -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        code = b_report.main(B_RUN)
    assert code == 0
    return dict(b_report.RESULT)


def b_figure(mode: str) -> None:
    c = style(mode)
    res = b_result()["res"]
    fig, axes = plt.subplots(2, 1, figsize=(W, 6.4), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.83, top=0.79, bottom=0.085, hspace=0.32)
    header(fig, c, "Speed kept with context already in the cache (B)",
           "llama-bench, against depth 0 of the same K/V cache type (1 by definition, hollow),\n"
           "mean over six rounds, 95 % interval: a vertical line where taller than the marker.\n"
           "Dotted lines carry no values between depths. Each type is moved 3 pt to its side.")
    for ax, t, label in ((axes[0], "tg128", "tg128, decode"), (axes[1], "pp512", "pp512, prompt processing")):
        pt_per_unit = (ax.get_position().height * 6.4 * 72) / 1.05
        ends = {}
        for kv, col, mk, dx in B_SERIES:
            off = mtrans.offset_copy(ax.transData, fig=fig, x=dx, y=0, units="points")
            xs, ys = [0], [1.0]
            for d in b_report.DEPTHS[1:]:
                m, lo, hi = res[("ret", kv, d, t)]
                xs.append(d)
                ys.append(m)
                if (hi - lo) * pt_per_unit > MARKER_PT:
                    ax.plot([d, d], [lo, hi], color=c[col], lw=1.6, transform=off, zorder=2)
            ax.plot(xs, ys, color=c[col], lw=1.0, ls=(0, (1.5, 2.5)), transform=off, zorder=1.5)
            ax.plot(xs[1:], ys[1:], mk, ms=MARKER_PT, mfc=c[col], mec=c["bg"], mew=0.6, ls="none",
                    transform=off, zorder=3)
            ax.plot(xs[:1], ys[:1], mk, ms=MARKER_PT, mfc=c["bg"], mec=c[col], mew=1.2, ls="none",
                    transform=off, zorder=3)
            ends[kv] = ys[-1]
        # labels at the line ends, pushed apart to 13 pt where the ends are closer
        (k_hi, y_hi), (k_lo, y_lo) = sorted(ends.items(), key=lambda kv_: -kv_[1])
        gap = 13 / pt_per_unit
        if y_hi - y_lo < gap:
            mid = (y_hi + y_lo) / 2
            y_hi, y_lo = mid + gap / 2, mid - gap / 2
        for k, y in ((k_hi, y_hi), (k_lo, y_lo)):
            ax.text(1.0, y, f"{k}  {ends[k]:.3f}", transform=right_of_axes(ax, fig, 8), va="center")
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", color=c["grid"], lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(label, fontsize=10.5, pad=6)
        ax.set_ylabel("rate kept")
    axes[1].set_xlim(-4000, 135000)
    axes[1].set_xticks(list(b_report.DEPTHS))
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].set_xlabel("tokens already in the cache")
    handles = [matplotlib.lines.Line2D([], [], color=c[col], marker=mk, ms=MARKER_PT, mec=c["bg"],
                                       lw=1.0, ls=(0, (1.5, 2.5)), label=f"K/V {kv}")
               for kv, col, mk, _ in B_SERIES]
    axes[0].legend(handles=handles, loc="lower left", frameon=False, ncol=2)
    save(fig, "plot_b_depth", mode)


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
    r = a_result()
    out += ["", "plot_a_depth", "",
            "| depth | ratio to no speculation | 98.75 % interval | predicted range | acceptance | assumed acceptance |",
            "|---|---|---|---|---|---|"]
    for n in sorted(r["est"]):
        m, lo, hi = r["est"][n]
        plo, phi = a_predictions_range(n)
        a0 = a_predictions.A[n]
        out.append(f"| {n}{' (chosen)' if n == r['pick'] else ''} | {m:.4f} | {lo:.4f} to {hi:.4f} | "
                   f"{plo:.2f} to {phi:.2f} | {r['accept'][n]:.3f} | "
                   f"{a0 - a_predictions.DA:.2f} to {a0 + a_predictions.DA:.2f} |")
    res = b_result()["res"]
    out += ["", "plot_b_depth", "",
            "| depth | test | q8_0 kept | 95 % interval | f16 kept | 95 % interval |",
            "|---|---|---|---|---|---|"]
    for t in b_report.TESTS:
        for d in b_report.DEPTHS[1:]:
            cells = []
            for kv in ("q8_0", "f16"):
                m, lo, hi = res[("ret", kv, d, t)]
                cells += [f"{m:.4f}", f"{lo:.4f} to {hi:.4f}"]
            out.append(f"| {d:,} | {t} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (OUT / "figure_numbers.md").write_text(tables())
    for mode in ("light", "dark"):
        l2_figure(mode)
        l3_figure(mode)
        l3_repetitions_figure(mode)
        a_figure(mode)
        b_figure(mode)
