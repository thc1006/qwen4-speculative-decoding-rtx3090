"""Phase H described after its results: MTP's gain and depth 1 over depth 2,
by how far each response ran (PREREGISTRATION.md, "Phase H, described after
the results, 2026-12-09").

    python3 analysis/h_more.py results/h1_<stamp>

Over the counted requests of analysis/h_report.py's `table`:

- by arm, the requests that reached the 512-token cap, those of them with no
  answer text (an empty `content`: cut while thinking), and the mean tokens
  generated;
- by kind of prompt, the prompts at which every arm, no arm, or some arms
  reached the cap (every arm gives a prompt the same length in all six
  blocks, which the script checks, so a prompt's pairs fall in one class);
- each arm's decode rate (predicted_n / predicted_ms), median over the
  requests whose response length falls in each band;
- each MTP arm over its own build's baseline, and depth 1 over depth 2 on each
  build, as geometric means of per-request ratios over the request pairs (same
  block, same prompt) in which both responses reached 512 tokens, both stopped
  before it, or one of each, with the prompts behind the pairs and their mean
  length ratio, and each class's share of the summed log ratio over all pairs;
- the same ratios block by block, over all 100 prompts, beside the baseline's
  arithmetic mean rate;
- the text of PREREGISTRATION.md's section and of the README's paragraph that
  quote these figures, filled from them, after checking that the data have the
  shape the words describe (tests/test_h_predictions.py holds both files to
  this text).

The classes are chosen by response length, which speculation itself changes;
for that reason, among others, Phase A's revision rejected such a set as its
primary analysis. Phase H's registration describes, and does not judge, one
set chosen by length (the prompts at which every request reached the cap) and
gives no reason for it. Which classes here coincide with that set is printed
from the data.

Nothing here is judged: these are descriptions written after the run, and the
registered verdicts and decision stand as analysis/h_report.py gives them.
"""
from __future__ import annotations

import json
import math
import textwrap
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import h_report as H  # noqa: E402

CAP = H.MAX_TOKENS
# Phase M's run, which ran this run's arms on the #33778 build again, and Phase I's, which measured the new file's
# depths on responses past this run's cap
M_RUN = ROOT / "results" / "m1_20261210_164550"
I_ARM = ROOT / "results" / "i1_20261212_075103" / "sq1" / "spec-mtpe-n2-pr33778-mtp1207__rep0.json"
BANDS = ((1, 127), (128, 255), (256, 383), (384, 511), (512, 512))
CLASSES = ("both at 512", "one at 512", "both below 512")


def rate(row: dict) -> float:
    """Tokens a second while decoding."""
    return row["predicted_n"] / row["predicted_ms"] * 1000.0


def pair_class(x: dict, y: dict) -> str:
    a, b = x["predicted_n"] == CAP, y["predicted_n"] == CAP
    return CLASSES[0] if a and b else CLASSES[2] if not a and not b else CLASSES[1]


def gmean(vals: list[float]) -> float:
    return math.exp(st.mean(math.log(v) for v in vals))


def refuse(holds: bool, why: str) -> None:
    """Stop before printing a sentence the data do not bear out."""
    if not holds:
        raise SystemExit(f"the text does not fit the data: {why}")


def tick(label: str) -> str:
    num, den = label.split(" over ")
    return f"`{num}` over `{den}`"


def registered_sentence(at_sets: dict, every: set) -> str:
    """Which comparisons' class at the cap is the registered set, named from the data."""
    same = [label for label, tags in at_sets.items() if tags == every]
    if not same:
        return "None of the classes here, taken comparison by comparison, was registered."
    ticks = [tick(label) for label in same]
    named = ticks[0] if len(ticks) == 1 else ", ".join(ticks[:-1]) + " and " + ticks[-1]
    return (f"For {named}, the class at the cap is that set; the other classes here, taken comparison by "
            f"comparison, were not registered.")


def comparisons() -> list[tuple[str, str, str]]:
    """(label, numerator arm, denominator arm), in the report's order."""
    out = []
    for b in H.BUILDS:
        for arm in H.MTP[b]:
            out.append((f"{arm} over {H.BASE[b]}", arm, H.BASE[b]))
    for b in H.BUILDS:
        out.append((f"{H.MTP[b][0]} over {H.MTP[b][1]}", H.MTP[b][0], H.MTP[b][1]))
    return out


def fill(text: str) -> str:
    """Paragraphs wrapped at 78 columns; table rows and blank lines as they are."""
    out = []
    for para in text.strip("\n").split("\n\n"):
        lines = para.split("\n")
        out.append(para if lines[0].startswith("|") else textwrap.fill(" ".join(lines), 78,
                                                                        break_on_hyphens=False,
                                                                        break_long_words=False))
    return "\n\n".join(out)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: h_more.py RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    data = H.load(run_dir)
    tab = H.table(data["attempts"])
    rows = {k: a["row"] for k, a in tab.items()}
    blocks = sorted({k[1] for k in rows})
    tags = sorted({k[2] for k in rows})
    # what the description rests on: every request counted, none past the cap, no
    # prompt left out, and each arm's length for a prompt the same in every block
    if tags != sorted(data["order"]):
        raise SystemExit(f"{len(tags)} of the prompt file's {len(data['order'])} prompts have a counted request")
    if len(rows) != len(H.ARMS) * len(blocks) * len(tags) or len(blocks) != H.REPEATS:
        raise SystemExit(f"{len(rows)} counted requests: the description needs the complete square")
    if H.left_out(tab):
        raise SystemExit(f"prompts left out: {sorted(H.left_out(tab))}")
    if any(r["predicted_n"] > CAP for r in rows.values()):
        raise SystemExit(f"a response longer than {CAP} tokens")
    if any(len({rows[(a, b, t)]["predicted_n"] for b in blocks}) != 1 for a in H.ARMS for t in tags):
        raise SystemExit("an arm's response length for a prompt differs between blocks")
    if any(not isinstance(r.get("content"), str) for r in rows.values()):
        raise SystemExit("a counted request with no content field")
    kind = {t: data["meta"][t]["kind"] for t in tags}
    B, P = len(blocks), len(tags)

    capped = {a: [r for k, r in rows.items() if k[0] == a and r["predicted_n"] == CAP] for a in H.ARMS}
    empty = {a: sum(not r["content"].strip() for r in capped[a]) for a in H.ARMS}
    per_arm = {a: len([1 for k in rows if k[0] == a]) for a in H.ARMS}
    at_cap = {t: sum(rows[(a, blocks[0], t)]["predicted_n"] == CAP for a in H.ARMS) for t in tags}
    kinds = {}
    for k in sorted(set(kind.values())):
        ts = [t for t in tags if kind[t] == k]
        kinds[k] = (len(ts), sum(at_cap[t] == len(H.ARMS) for t in ts), sum(at_cap[t] == 0 for t in ts))
    bands = {a: [[rate(r) for k, r in rows.items() if k[0] == a and lo <= r["predicted_n"] <= hi]
                 for lo, hi in BANDS] for a in H.ARMS}
    stats = {}
    for label, num, den in comparisons():
        groups = {c: [] for c in CLASSES}
        for (arm, blk, tag), x in rows.items():
            if arm == num and (den, blk, tag) in rows:
                y = rows[(den, blk, tag)]
                groups[pair_class(x, y)].append((rate(x) / rate(y), x["predicted_n"] / y["predicted_n"]))
        allr = [r for g in groups.values() for r, _ in g]
        total = sum(math.log(r) for r in allr)
        stats[label] = {c: (gmean([r for r, _ in g]) if g else None, len(g), len(g) // B,
                            st.mean(l for _, l in g) if g else None,
                            100 * sum(math.log(r) for r, _ in g) / total if total else None)
                        for c, g in groups.items()}
        stats[label]["tags"] = {c: {t for (arm, blk, t), x in rows.items() if arm == num and blk == blocks[0]
                                    and pair_class(x, rows[(den, blk, t)]) == c} for c in CLASSES}
        stats[label]["all"] = (gmean(allr), len(allr))
    per_block = {blk: {label: gmean([rate(rows[(num, blk, t)]) / rate(rows[(den, blk, t)]) for t in tags])
                       for label, num, den in comparisons()} for blk in blocks}
    base_block = {blk: st.mean(rate(rows[(H.BASE[H.STOCK], blk, t)]) for t in tags) for blk in blocks}
    every = [t for t in tags if at_cap[t] == len(H.ARMS)]
    refuse(bool(every), "no prompt at which every request reached the cap (\"over those prompts\")")
    choice = {b: f"{H.MTP[b][0]} over {H.MTP[b][1]}" for b in H.BUILDS}
    sub = {b: gmean([rate(rows[(H.MTP[b][0], blk, t)]) / rate(rows[(H.MTP[b][1], blk, t)])
                     for t in every for blk in blocks]) for b in H.BUILDS}

    print(f"# Phase H, {run_dir.name}: described after the results\n")
    print(f"{len(rows)} counted requests, {P} prompts, {B} blocks. Nothing here is judged.\n")
    print(f"## Responses at the {CAP}-token cap\n")
    print("| arm | requests | at the cap | at the cap with no answer text | mean tokens |")
    print("|---|---|---|---|---|")
    for a in H.ARMS:
        xs = [r for k, r in rows.items() if k[0] == a]
        print(f"| {a} | {len(xs)} | {len(capped[a])} | {empty[a]} | {st.mean(r['predicted_n'] for r in xs):.1f} |")
    print("\n## Prompts by kind and class (each prompt's length is the same in every block)\n")
    print("| kind | prompts | every arm at the cap | no arm at the cap | some arms |")
    print("|---|---|---|---|---|")
    for k, (n, e, z) in kinds.items():
        print(f"| {k} | {n} | {e} | {z} | {n - e - z} |")
    print("\n## Decode rate by response length (median tok/s; requests in brackets)\n")
    print("| arm | " + " | ".join(f"{lo} to {hi}" if lo != hi else f"{lo}" for lo, hi in BANDS) + " |")
    print("|---|" + "---|" * len(BANDS))
    for a in H.ARMS:
        print(f"| {a} | " + " | ".join(f"{st.median(x):.1f} ({len(x)})" if x else "-" for x in bands[a]) + " |")
    print("\n## Ratios by pair class (geometric mean of per-request ratios; pairs (prompts); mean length ratio)\n")
    print("| comparison | " + " | ".join(CLASSES) + " | all pairs | share of the summed log ratio, "
          + ", ".join(CLASSES) + " |")
    print("|---|" + "---|" * (len(CLASSES) + 2))
    for label in stats:
        sx = stats[label]
        cells = [f"{sx[c][0]:.4f}; {sx[c][1]} ({sx[c][2]}); {sx[c][3]:.3f}" if sx[c][1] else "-" for c in CLASSES]
        cells.append(f"{sx['all'][0]:.4f}; {sx['all'][1]}")
        cells.append(", ".join(f"{sx[c][4]:.0f} %" for c in CLASSES))
        print(f"| {label} | " + " | ".join(cells) + " |")
    print("\n## By block (ratios: geometric mean of per-request ratios over the block's prompts)\n")
    print(f"| block | {H.BASE[H.STOCK]} mean tok/s | " + " | ".join(stats) + " |")
    print("|---|---|" + "---|" * len(stats))
    for blk in blocks:
        print(f"| {blk} | {base_block[blk]:.2f} | " + " | ".join(f"{per_block[blk][l]:.4f}" for l in stats) + " |")

    # the shape the words below describe, checked before they are printed. Each
    # refusal names the sentence it protects, and they run in this order so that
    # data breaking one reach it before a later one.
    AT, ONE, BEFORE = CLASSES
    mtp = [f"{a} over {H.BASE[b]}" for b in H.BUILDS for a in H.MTP[b]]

    named = ("general_qa", "brainstorming", "creative_writing", "code", "math", "closed_qa")
    refuse(all(k in kinds for k in named), "a kind the kinds sentence names has no prompt")
    refuse(all(stats[l][BEFORE][1] for l in stats),
           "a comparison with no pair before the cap (the tables print it)")
    refuse(all(bands[a][0] for a in H.ARMS),
           "an arm with no response in a band the rate table prints")
    refuse(all(r["finish_reason"] == "length" for r in rows.values() if r["predicted_n"] == CAP),
           "a response at the cap did not end by length (\"cut at the cap\")")
    refuse(all(r["finish_reason"] != "length" for r in rows.values() if r["predicted_n"] < CAP),
           "a response below the cap ended by length (\"stopped before it\")")
    pids = {(a, b): {rows[(a, b, t)]["server_pid"] for t in tags} for a in H.ARMS for b in blocks}
    refuse(all(not (pids[(a, b)] & pids[(a, c)]) for a in H.ARMS for b in blocks for c in blocks if b < c),
           "a server answered in two blocks (\"each with its own server starts\")")
    refuse(any(stats[l][ONE][1] for l in mtp),
           "no pair has one response at the cap and one below it (\"which speculation changes\")")
    refuse(all(rows[(H.BASE[H.STOCK], b, t)]["predicted_n"] == rows[(H.BASE[H.ALT], b, t)]["predicted_n"]
               for b in blocks for t in tags),
           "the two baselines' lengths differ (\"which speculation changes\")")
    refuse(kinds["general_qa"][1] == kinds["general_qa"][0], "a general question below the cap (\"at all\")")
    refuse(kinds["math"][2] == kinds["math"][0], "a maths prompt at the cap (\"at any of\")")
    refuse(stats[choice[H.STOCK]][AT][2] == stats[choice[H.ALT]][AT][2],
           "the two builds' choices differ in their numbers of prompts at the cap (one count is printed)")
    refuse(stats[choice[H.STOCK]][BEFORE][2] == stats[choice[H.ALT]][BEFORE][2],
           "the two builds' choices differ in their numbers of prompts before the cap (one count is printed)")
    refuse(all(stats[l][AT][0] > 1 for l in mtp), "an MTP arm is not faster than its baseline at the cap")
    refuse(all(stats[l][BEFORE][0] > 1 for l in mtp), "an MTP arm is not faster than its baseline before the cap")
    refuse(all(stats[l][AT][0] < stats[l][BEFORE][0] for l in mtp), "MTP's gain is not smaller at the cap")
    refuse(all(stats[choice[b]][AT][0] < 1 for b in H.BUILDS), "depth 1 is not below depth 2 at the cap")
    refuse(all(stats[choice[b]][BEFORE][0] < 1 for b in H.BUILDS), "depth 1 is not below depth 2 before the cap")
    refuse(all(stats[choice[b]][AT][0] > stats[choice[b]][BEFORE][0] for b in H.BUILDS),
           "depth 2's margin is not smaller at the cap")
    # last: with every direction above holding, only the class of mixed pairs can push it out
    refuse(all(stats[choice[b]][BEFORE][4] >= 0 for b in H.BUILDS), "a share of the summed log ratio below 0 %")
    refuse(all(stats[choice[b]][BEFORE][4] <= 100 for b in H.BUILDS), "a share of the summed log ratio above 100 %")
    reg_classes = registered_sentence({l: stats[l]["tags"][AT] for l in stats}, set(every))
    f4 = lambda x: f"{x:.4f}"  # noqa: E731
    n1s, n2s = H.MTP[H.STOCK]
    st_c, al_c = stats[choice[H.STOCK]], stats[choice[H.ALT]]
    short = [len(bands[a][0]) // B for a in H.ARMS]
    short_sets = {frozenset(t for t in tags if rows[(a, blocks[0], t)]["predicted_n"] <= BANDS[0][1]) for a in H.ARMS}
    short_n = f"{min(short)} to {max(short)} prompts" if min(short) < max(short) else f"{min(short)} prompts"
    short_n += ", not the same ones in every row" if len(short_sets) > 1 else ", the same ones in every row"
    nums = lambda xs: f"{min(xs)} to {max(xs)}" if min(xs) < max(xs) else f"{min(xs)}"  # noqa: E731
    caps, empties = [len(capped[a]) for a in H.ARMS], list(empty.values())
    n1b = [per_block[blk][mtp[0]] for blk in blocks]
    chb = [per_block[blk][choice[H.ALT]] for blk in blocks]
    k = kinds
    rate_rows = "\n".join(f"| `{a}` | {st.median(bands[a][0]):.1f} | {st.median(bands[a][-1]):.1f} |" for a in H.ARMS)
    ratio_rows = "\n".join(
        f"| `{stats_l.split(' over ')[0]}` over `{stats_l.split(' over ')[1]}` | {f4(stats[stats_l][AT][0])} | "
        f"{stats[stats_l][AT][2]} | {f4(stats[stats_l][BEFORE][0])} | {stats[stats_l][BEFORE][2]} |"
        for stats_l in stats)
    reg = f"""
Written after the results from `analysis/h_more_{run_dir.name}.md`
(`analysis/h_more.py`, which prints this text). Nothing in it is judged; the
verdicts and the decision in the results stand.

Each arm gave each prompt a response of the same length in all {B} blocks, so
a prompt's {B} request pairs fall in one class, and the classes below are sets
of prompts. Of each arm's {per_arm[H.ARMS[0]]} responses, {nums(caps)} were cut at the
{CAP}-token cap, {nums(empties)} of them before any answer text; how much further a
response with thinking on would have run was not measured. Every arm reached
the cap at all {k['general_qa'][0]} general questions, at {k['brainstorming'][1]} of the {k['brainstorming'][0]} brainstorming and
{k['creative_writing'][1]} of the {k['creative_writing'][0]} creative-writing prompts and at {k['code'][1]} of the {k['code'][0]} code prompts;
no arm reached it at any of the {k['math'][0]} maths prompts or at {k['closed_qa'][2]} of the {k['closed_qa'][0]} closed
questions.

Median decode rate in tokens a second, over the responses shorter than
{BANDS[0][1] + 1} tokens ({short_n}) and over those
at the cap:

| arm | shorter than {BANDS[0][1] + 1} tokens | at the cap |
|---|---|---|
{rate_rows}

Ratios over the request pairs in which both responses reached the cap and in
which both stopped before it, geometric means of per-request ratios, with the
prompts behind them:

| comparison | both at the cap | prompts | both before it | prompts |
|---|---|---|---|---|
{ratio_rows}

MTP's gain was smaller at the prompts whose responses ran to the cap than at
those that stopped before it, and so was depth 2's margin over depth 1. At
the cap, depth 1 over depth 2 was {f4(st_c[AT][0])} on the stock build and {f4(al_c[AT][0])} on the
#33778 build; before it, {f4(st_c[BEFORE][0])} and {f4(al_c[BEFORE][0])}. These are
point estimates over {st_c[AT][2]} and {st_c[BEFORE][2]} prompts, and the rule judges a bound, not an
estimate. Of the summed log ratio of depth 1 over depth 2 over all {st_c['all'][1]}
pairs, the pairs that stopped before the cap hold {st_c[BEFORE][4]:.0f} % on the stock build
and {al_c[BEFORE][4]:.0f} % on the #33778 build. The two classes are different prompts, so
these figures do not separate the part of a response being decoded from the
kind of prompt. The classes are also chosen by response length, which
speculation changes; for that reason, among others, Phase A's revision
rejected such a set as its primary analysis. Phase H's registration
describes, and does not judge, one set chosen by length, the prompts at which
every request reached the cap ({len(every)} here), and gives no reason for it.
{reg_classes} The results section's {f4(sub[H.STOCK])} and {f4(sub[H.ALT])} are over those {len(every)}
prompts; the table keeps, for each comparison, the prompts at which its own two
arms did.

The run is one session. Its {B} blocks, each with its own server starts, gave
`{n1s}` over `{H.BASE[H.STOCK]}` from {f4(min(n1b))} to {f4(max(n1b))} and depth 1 over depth 2
on the #33778 build from {f4(min(chb))} to {f4(max(chb))}; no second session on another day,
as A2 was for Phase A, has been run, and the intervals in the results cover
this session alone.
"""
    refuse(all((M_RUN / "sq1" / f"{a}__rep0.json").is_file() for a in (H.BASE[H.ALT], *H.MTP[H.ALT])),
           "Phase M did not run the #33778 build's arms again")
    refuse(I_ARM.is_file() and any(r["predicted_n"] > CAP for r in json.loads(I_ARM.read_text(encoding="utf-8"))["rows"]),
           f"Phase I measured no response past {CAP} tokens with the new file")
    s1, s2 = stats[mtp[0]], stats[mtp[1]]
    readme = f"""
Two limits were described after the results. MTP's gain was smaller at the
prompts whose responses ran to the {CAP}-token cap than at those that stopped
before it: {f4(s1[AT][0])} against {f4(s1[BEFORE][0])} at depth 1 and {f4(s2[AT][0])} against {f4(s2[BEFORE][0])} at depth 2
on the stock build. Depth 2's margin was smaller there too: depth 1 over
depth 2 was {f4(st_c[AT][0])} at the cap and {f4(st_c[BEFORE][0])} before it on the stock build, and
{f4(al_c[AT][0])} and {f4(al_c[BEFORE][0])} on the #33778 build. The two sets are different prompts, so
this does not separate the part of a response being decoded from the kind of
prompt; they are also chosen by a length that speculation itself changes. This
run did not measure how the rates continue past {CAP} tokens; Phase I later did,
with the new file. The figures above are from this run alone
([described](PREREGISTRATION.md#phase-h-described-after-the-results-2026-12-09));
Phase M later ran its baseline and depths 1 and 2 on the #33778 build again, on
another day.
"""
    print("\n## Text for PREREGISTRATION.md, under \"### Phase H, described after the results, 2026-12-09\"\n")
    print(fill(reg))
    print("\n## Text for README.md, Phase H section\n")
    print(fill(readme))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
