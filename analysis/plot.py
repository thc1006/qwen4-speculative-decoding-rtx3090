"""The README's figures, drawn from the committed results.

    ~/.venvs/plot/bin/python analysis/plot.py      (matplotlib 3.11.1, numpy 2.5.2)

Every number goes through the functions the reports print from: `l2_report.rows`,
`l3_report.load` and `l3_report.ratio_table`, and `l3_dips.repetitions` and
`l3_dips.slow_cut`. A figure cannot then say something its report does not.

Sizes follow where the figures are read. GitHub shows a README in a column of
about 1010 px and scales wider images down, so each figure is 9 in at 150 dpi
(1350 px) and two views of one result are stacked, not set side by side. Type is
10.5 pt or larger, about 16 px at that width.

Colour is Wong's palette (Nature Methods 8:441, 2011), which stays separable
under the common colour-vision deficiencies, and every colour distinction is
repeated by marker shape. Its dark-theme values are the ones the qwen3.8
repository measured against GitHub's dark background. Each figure is written
twice, light and dark, for a <picture> element with prefers-color-scheme.
PNG metadata carries no software version, so a rerun with the same libraries
writes the same bytes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import l2_report  # noqa: E402
import l3_dips  # noqa: E402
import l3_report  # noqa: E402

L2_RUN = ROOT / "results/l2_20261205_012903"
L3_RUN = ROOT / "results/l3_20261205_025955"
OUT = ROOT / "analysis"
DPI = 150
W = 9.0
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
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
        "axes.labelsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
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
    fig, axes = plt.subplots(2, 1, figsize=(W, 6.0))
    fig.subplots_adjust(left=0.30, right=0.88, top=0.79, bottom=0.09, hspace=0.62)
    fig.text(0.015, 0.97, "Where the 11.5 GB n-gram table is read from (phase L2)",
             fontsize=13, weight="bold", va="top")
    fig.text(0.015, 0.92, "llama-bench, six invocations per placement; a bar marks the mean. Hollow: "
             "invocations 8 to 10,\nwhich span the timestamped other work; other work also ran "
             "earlier in the phase.",
             fontsize=10.5, color=c["mut"], va="top")
    for ax, test, lo, hi, unit_step in ((axes[0], "tg128", 100, 140, 10),
                                        (axes[1], "pp512", 0, 5500, 1000)):
        for y, (cond, name, flag, col, mk) in enumerate(L2_ROWS):
            pts = sorted((r for r in rows if r["cond"] == cond), key=lambda r: r["seq"])
            yy = len(L2_ROWS) - 1 - y
            for i, r in enumerate(pts):
                hollow = r["seq"] in L2_OTHER_WORK
                # hollow markers above the filled ones and the mean bar, so
                # none of the three is hidden behind a neighbour
                ax.plot(r[test], yy + (i - 2.5) * 0.09, mk, ms=7, mew=1.4,
                        mec=c[col], mfc=c["bg"] if hollow else c[col],
                        zorder=6 if hollow else 3)
            mean = sum(r[test] for r in pts) / len(pts)
            ax.plot([mean, mean], [yy - 0.3, yy + 0.3], color=c["fg"], lw=1.6, zorder=4)
            ax.text(1.01, yy, f"{mean:,.0f}" if test == "pp512" else f"{mean:.1f}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=11)
        ax.set_yticks(range(len(L2_ROWS)))
        ax.set_yticklabels([f"{n}\n{f}" for _, n, f, _, _ in reversed(L2_ROWS)], fontsize=10.5)
        for lab in ax.get_yticklabels():
            lab.set_linespacing(1.25)
        ax.set_ylim(-0.6, len(L2_ROWS) - 0.4)
        ax.set_xlim(lo, hi)
        ax.set_xticks(range(lo, hi + 1, unit_step))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="x", color=c["grid"], lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{test}, tok/s" + ("  (decode)" if test == "tg128" else "  (prompt processing)"),
                     fontsize=11.5, pad=6)
        ax.text(1.01, len(L2_ROWS) - 0.45, "mean", transform=ax.get_yaxis_transform(),
                fontsize=10.5, color=c["mut"], va="bottom")
    save(fig, "plot_l2_placement", mode)


# ---- L3: does other work slow the benchmark ---------------------------------
L3_ROWS = [  # top to bottom
    ("N2", "idle, second reference", "blue", "o"),
    ("C", "3 CPU workers, vCPUs 8–10", "green", "s"),
    ("M", "memory bandwidth, vCPUs 8–10", "green", "s"),
    ("R", "this repo's tests, vCPUs 8–10", "green", "s"),
    ("T0", "GPU sampler stopped", "purple", "D"),
    ("W", "20 % of benchmark vCPU 7", "vermillion", "^"),
    ("P", "8 CPU workers, vCPUs 0–7", "vermillion", "^"),
]


def l3_figure(mode: str) -> None:
    c = style(mode)
    rows, _ = l3_report.load(L3_RUN)
    assert not l3_report.complete(L3_RUN, rows)
    void, table = l3_report.ratio_table(rows)
    assert not void
    fig, axes = plt.subplots(2, 1, figsize=(W, 7.6))
    fig.subplots_adjust(left=0.33, right=0.74, top=0.83, bottom=0.08, hspace=0.40)
    fig.text(0.015, 0.978, "Does other work on the host slow the benchmark? (phase L3)",
             fontsize=13, weight="bold", va="top")
    fig.text(0.015, 0.94, "Change against the idle reference: mean over ten rounds and its 90 % "
             "interval.\nShaded: the bound registered before the run. N2 is compared with N.",
             fontsize=10.5, color=c["mut"], va="top")
    for ax, test in ((axes[0], "tg128"), (axes[1], "pp512")):
        b = 100 * l3_report.BOUND[test]
        ax.axvspan(-b, b, color=c["band"], zorder=0, lw=0)
        for e in (-b, b):   # the band alone is 1.2:1 against the background
            ax.axvline(e, color=c["mut"], lw=0.8, ls=(0, (2, 2)), zorder=0.5)
        ax.axvline(0, color=c["mut"], lw=0.8, zorder=1)
        for y, (cond, name, col, mk) in enumerate(L3_ROWS):
            x = table[(cond, test)]
            yy = len(L3_ROWS) - 1 - y
            m, lo, hi = (100 * (x[k] - 1) for k in ("ratio", "lo", "hi"))
            ax.plot([lo, hi], [yy, yy], color=c[col], lw=2.2, solid_capstyle="butt", zorder=2)
            # A marker wider than its interval would draw a width the data do not
            # have. tg128's intervals are 4 to 13 px here, so its mean is a thin
            # tick and the printed column carries the interval; the row label,
            # not the shape, names the condition.
            if test == "tg128":
                ax.plot([m, m], [yy - 0.28, yy + 0.28], color=c[col], lw=1.6, zorder=3)
            else:
                ax.plot(m, yy, mk, ms=8, mfc=c[col], mec=c["bg"], mew=0.6, zorder=3)
            ax.text(1.115, yy, f"{signed(m)}", transform=ax.get_yaxis_transform(),
                    va="center", ha="right", fontsize=11)
            ax.text(1.14, yy, f"{signed(lo)} to {signed(hi)}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=10.5, color=c["mut"])
        ax.text(1.115, len(L3_ROWS) - 0.45, "mean", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=10.5, color=c["mut"])
        ax.text(1.14, len(L3_ROWS) - 0.45, "90 % interval", transform=ax.get_yaxis_transform(),
                va="bottom", fontsize=10.5, color=c["mut"])
        ax.set_yticks(range(len(L3_ROWS)))
        ax.set_yticklabels([f"{n}  {cond}" for cond, n, _, _ in reversed(L3_ROWS)], fontsize=10.5)
        ax.set_ylim(-0.6, len(L3_ROWS) - 0.4)
        ax.set_xlim(-15, 3)
        ax.set_xticks(range(-14, 3, 2))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:+.0f}".replace("-", MINUS) if v else "0"))
        ax.set_xlabel("change, %", fontsize=10.5, color=c["mut"])
        ax.grid(axis="x", color=c["grid"], lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{test}, bound {MINUS}{b:.0f} to +{b:.0f} %", fontsize=11.5, pad=18)
    save(fig, "plot_l3_interference", mode)


# Neutral inks only: the interference figure above gives each colour and shape
# a meaning per condition, and this figure groups the conditions differently.
GROUPS = [  # (conditions, label, ink, marker, size, filled), drawn in this order
    (("W", "P"), "W, P: load on the benchmark's vCPUs", "mut", "^", 4.5, False),
    (("M", "R", "T0"), "M, R, T0", "fg", "s", 5.0, True),
    (("N", "N2", "C"), "N, N2, C", "mut", "o", 5.5, False),
]


def l3_repetitions_figure(mode: str) -> None:
    c = style(mode)
    inv, _, _, skipped = l3_dips.repetitions(L3_RUN)
    assert not skipped
    ref, cut = l3_dips.slow_cut(inv)
    inv = sorted(inv)
    pos = {seq: i + 1 for i, (seq, _, _, _) in enumerate(inv)}
    fig, ax = plt.subplots(figsize=(W, 5.0))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.75, bottom=0.21)
    fig.text(0.015, 0.975, "pp512 repetitions in the order they ran (phase L3)",
             fontsize=13, weight="bold", va="top")
    fig.text(0.015, 0.925, f"Five per counted invocation. Dashed: {cut:,.0f} tok/s, 0.9 of the median "
             "idle repetition;\nbelow it a repetition is counted as slow (defined after the run).",
             fontsize=10.5, color=c["mut"], va="top")
    for conds, label, col, mk, ms, filled in GROUPS:
        xs, ys = [], []
        for seq, _, cond, pp in inv:
            if cond in conds:
                xs += [pos[seq]] * len(pp)
                ys += pp
        ax.plot(xs, ys, mk, ms=ms, mfc=c[col] if filled else "none",
                mec=c[col], mew=0.9, ls="none", label=label, zorder=3 if filled else 2)
    ax.axhline(cut, color=c["fg"], lw=1.0, ls=(0, (5, 3)), zorder=1)
    starts = {}
    for seq, rnd, _, _ in inv:
        starts.setdefault(rnd, pos[seq])
    for rnd, x0 in starts.items():
        if rnd > 1:
            ax.axvline(x0 - 0.5, color=c["grid"], lw=0.8, zorder=0)
    sec = ax.secondary_xaxis("top")
    ends = {rnd: max(pos[s] for s, r, _, _ in inv if r == rnd) for rnd in starts}
    sec.set_xticks([(starts[r] + ends[r]) / 2 for r in sorted(starts)])
    sec.set_xticklabels([str(r) for r in sorted(starts)])
    sec.tick_params(length=0, colors=c["mut"])
    sec.spines["top"].set_visible(False)
    sec.set_xlabel("round", color=c["mut"], fontsize=10.5, labelpad=4)
    ax.set_xlim(0.3, len(inv) + 0.7)
    ax.set_ylim(3600, 5000)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("counted invocation, in run order")
    ax.set_ylabel("pp512, tok/s")
    ax.grid(axis="y", color=c["grid"], lw=0.6)
    ax.set_axisbelow(True)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(-0.01, -0.15), ncols=3, frameon=False,
                    fontsize=10.5, handletextpad=0.3, columnspacing=1.6)
    for t in leg.get_texts():
        t.set_color(c["fg"])
    save(fig, "plot_l3_repetitions", mode)


if __name__ == "__main__":
    for mode in ("light", "dark"):
        l2_figure(mode)
        l3_figure(mode)
        l3_repetitions_figure(mode)
