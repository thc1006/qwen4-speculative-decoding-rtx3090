"""Phase M (the MTP head of 2026-12-07 against the one every earlier phase used,
on the #33778 build): planning figures and predictions.

    python3 analysis/m_predictions.py > analysis/m_predictions_output.md

Nothing here is measured by this script. Every input is read from a file this
repository commits, or is a figure quoted below from upstream with its source;
the script stops if a file lacks the line it reads or a run does not have the
shape the figures assume. Every output is a derivation under the assumptions
stated with it, not evidence.

Inputs:

- Phase H's run, results/h1_20261209_021336, read with analysis/h_report.py's
  loader, and its report, analysis/h_report_h1_20261209_021336.md (acceptance
  by draft position and step cost of the #33778 build's MTP arms). In a git
  work tree the script refuses a run directory that holds a file git does not
  track or a tracked file that was modified.
- Phase A's and A2's runs (results/a_20261205_144004,
  results/a2_20261206_172812) for the variance of comparisons that involve
  depths 3 and 4, which Phase H did not run, and Phase A's
  analysis/a_more_a_20261205_144004.md for the step cost and acceptance by
  position at depths 1 to 4. Nothing has measured depth 5, and nothing has
  measured the new head at positions 4 or 5: the figures there are modelled
  only, and labelled so.
- The smoke test of 2026-12-10, results/pilot/msmoke_20261210 (rows.json and
  the eight server logs, analysis/diag/m_smoke.py): two prompts outside Phase
  H's set, one request each, old and new head, depths 1 to 3. Not Phase M
  data.
- unsloth's MTP/README.md at revision 9bf175881f7277a5721b020e78d42b0983b07cb1
  of unsloth/Qwen4-35B-A3B-GGUF, as read on 2026-12-10: one B200, main model
  UD-Q4_K_XL, 13 prompts, greedy, 384 tokens, 3 draft tokens, without MTP
  146.6 tokens/s; "Previous, built in | 0.87 / 0.49 / 0.16 | 2.51 | 192.1 |
  1.31x" and "Updated, built in | 0.85 / 0.68 / 0.54 | 3.07 | 220.8 | 1.51x"
  (acceptance by draft token 1 / 2 / 3, mean accepted length, tokens/s,
  speedup). One plus the three shares is the mean accepted length (checked
  below), so the shares are of steps, as llama.cpp's `acc per pos` prints
  them, not conditional rates.

The model is Phase A's: a step at depth N yields tau(N) = 1 + q_1 + ... + q_N
tokens, q_k the share of steps that accepted draft position k, and costs c(N)
plain-token times; the ratio to no speculation is tau(N) / c(N). The two heads
have the same tensor names, types and shapes (the header bytes are the same),
so the MTP graph is the same and c(N) is taken as the same for both; a head's
effect at depth N is tau_new(N) / tau_old(N).

Python 3 standard library only.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import re
import statistics as st
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import h_predictions as HP  # noqa: E402
import h_report as H  # noqa: E402
import i_predictions as IP  # noqa: E402

RUN_H = "results/h1_20261209_021336"
H_REPORT = "analysis/h_report_h1_20261209_021336.md"
A_MORE = "analysis/a_more_a_20261205_144004.md"
RUNS_A = ("results/a_20261205_144004", "results/a2_20261206_172812")
A_REPORTS = ("analysis/a_report_a_20261205_144004.md", "analysis/a_report_a2_20261206_172812.md")
SMOKE = "results/pilot/msmoke_20261210"

# unsloth's README, the built-in rows: (shares by draft position, mean accepted length, tokens/s)
UNSLOTH = {"old": ((0.87, 0.49, 0.16), 2.51, 192.1), "new": ((0.85, 0.68, 0.54), 3.07, 220.8)}
UNSLOTH_PLAIN = 146.6

ALT = H.ALT
STOCK = H.STOCK
SUFFIX = "-mtp1207"
OLD_BASE = H.BASE[ALT]                                   # baseline-pr33778
OLD_H = {1: H.MTP[ALT][0], 2: H.MTP[ALT][1]}             # Phase H's #33778 arms, the old head
OLD = {**OLD_H, 3: f"spec-mtpe-n3-{ALT}"}
NEW_BASE = OLD_BASE + SUFFIX
DEPTHS = (1, 2, 3, 4, 5)
NEW = {n: f"spec-mtpe-n{n}-{ALT}{SUFFIX}" for n in DEPTHS}
ARMS = (OLD_BASE, OLD[1], OLD[2], OLD[3], NEW_BASE, NEW[1], NEW[2], NEW[3], NEW[4], NEW[5])
HEAD_DEPTHS = (1, 2, 3)
MEASURED = (1, 2, 3)                                     # depths the smoke test ran
CLAIM_DEPTHS = (3, 4, 5)
A_DEPTHS = (1, 2, 3, 4)                                  # depths Phase A ran
SEED = 20261220
RUN = "m1"
CAP = H.MAX_TOKENS                                       # 512
HANG_S = 120
MIN_BLOCKS = H.MIN_BLOCKS                                # 4
BUDGET_H = 8.0
ALPHA = 0.05
KN_LEVEL = 0.90
PC_LEVEL = 1 - ALPHA / len(DEPTHS)                       # five new depths against the new baseline
HEAD_LEVEL = 1 - ALPHA / len(HEAD_DEPTHS)                # the head at depths 1 to 3
CHOICE_ONE_SIDED = 1 - ALPHA / (len(DEPTHS) - 1)         # Phase A's: one-sided 95 %, Bonferroni over the other four
CHOICE_TWO_SIDED = 1 - 2 * ALPHA / (len(DEPTHS) - 1)
CLAIM_LEVEL = 1 - ALPHA / len(CLAIM_DEPTHS)              # depths 3, 4 and 5 against depth 2
SWITCH_LEVEL = 1 - ALPHA                                 # one comparison
NEAR = 0.98
WORTH = 1.01
EQUIV = 0.01
STORY_TOL = 0.03
REGISTERED = "S"                         # the source whose outcomes are registered
REGISTERED_DESIGN = "ten (registered)"
SMOKE_PROMPTS = ("primes", "code")

untracked_or_modified = HP.untracked_or_modified


# ------------------------------------------------------------- reading ----
def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def grab(rel: str, pattern: str) -> re.Match:
    m = re.search(pattern, read(rel), re.M)
    if not m:
        raise SystemExit(f"{rel}: no line matches {pattern!r}")
    return m


def tracked_only(rel: str) -> None:
    bad = untracked_or_modified(rel)
    if bad:
        raise SystemExit(f"{rel}: holds files git does not track or that were modified "
                         f"({len(bad)}, first {bad[0]}); the planning figures read tracked results only")


def load_h1():
    """Phase H's counted requests, {(arm, block, tag): row}, the prompt order and the
    run's data, after checking the shape the figures rest on."""
    tracked_only(RUN_H)
    data = H.load(ROOT / RUN_H)
    tab = H.table(data["attempts"])
    rows = {k: a["row"] for k, a in tab.items()}
    order = list(data["order"])
    blocks = sorted({k[1] for k in rows})
    used = (OLD_BASE, OLD_H[1], OLD_H[2], H.BASE[STOCK], *H.MTP[STOCK])
    if blocks != list(range(H.REPEATS)) or any((a, b, t) not in rows for a in used for b in blocks for t in order):
        raise SystemExit(f"{RUN_H}: the figures need every request of {', '.join(used)} counted")
    if H.left_out(tab):
        raise SystemExit(f"{RUN_H}: prompts left out: {sorted(H.left_out(tab))}")
    if any(len({rows[(a, b, t)]["predicted_n"] for b in blocks}) != 1 for a in used for t in order):
        raise SystemExit(f"{RUN_H}: an arm's response length for a prompt differs between blocks")
    return rows, order, blocks, data


def h_positions() -> dict:
    """{depth: (shares by position, step cost)} of the #33778 build's MTP arms, from Phase H's report."""
    out = {}
    for n, arm in OLD_H.items():
        m = grab(H_REPORT, rf"^- {re.escape(arm)}: acceptance by draft position (.*) over \d+ requests; "
                           r"tokens a step [0-9.]+, step cost \(tokens a step over the rate ratio\) ([0-9.]+)$")
        q = [float(x) for x in re.findall(r"position \d+ ([0-9.]+)", m.group(1))]
        if len(q) != n:
            raise SystemExit(f"{H_REPORT}: {arm} gives {len(q)} positions, not {n}")
        out[n] = (q, float(m.group(2)))
    return out


def a_depths() -> dict:
    """{depth: (shares, conditional rates, step cost)} for depths 1 to 4, Phase A's."""
    out = {}
    text = read(A_MORE)
    for n in A_DEPTHS:
        m = re.search(rf"^- spec-mtpe-n{n}: (.*); acceptance, accepted over drafted, [0-9.]+$", text, re.M)
        # the step table: tokens per step, (n - 1) / steps, 1 + N x acceptance, ratio, step cost
        c = re.search(rf"^\| spec-mtpe-n{n} \| \d+ \| \d+ \| \d+\.\d{{4}} \| \d+\.\d{{4}} \| \d+\.\d{{4}} \| "
                      r"\d+\.\d{4} \| (\d+\.\d{3}) \|", text, re.M)
        if not m or not c:
            raise SystemExit(f"{A_MORE}: no line for spec-mtpe-n{n}")
        pairs = re.findall(r"([0-9.]+) \(([0-9.]+)\)", m.group(1))
        if len(pairs) != n:
            raise SystemExit(f"{A_MORE}: spec-mtpe-n{n} gives {len(pairs)} positions, not {n}")
        out[n] = ([float(a) for a, _ in pairs], [float(b) for _, b in pairs], float(c.group(1)))
    return out


def a_text_pairs() -> list[tuple[int, int]]:
    """[(identical, pairs)] of Phase A's and A2's two identical servers, from their reports."""
    return [tuple(int(x) for x in grab(rel, r"^- baseline-b identical to baseline in the same block: (\d+) of (\d+)$")
                  .groups()) for rel in A_REPORTS]


def h_text_pairs(rows: dict, order: list, blocks: list) -> tuple[int, int]:
    """(identical, pairs) of Phase H's two builds' baselines: reasoning and answer text, prompt by block."""
    def text(r):
        return (r.get("reasoning_content") or "", r.get("content") or "")
    pairs = [(rows[(OLD_BASE, b, tg)], rows[(H.BASE[STOCK], b, tg)]) for tg in order for b in blocks]
    return sum(text(x) == text(y) for x, y in pairs), len(pairs)


def unsloth_checked() -> dict:
    """unsloth's rows, after checking that one plus the shares is the stated mean accepted
    length, to the README's two decimals."""
    for k, (q, length, _) in UNSLOTH.items():
        if abs(1 + sum(q) - length) > 0.01 + 1e-9:
            raise SystemExit(f"unsloth's {k} row: 1 + {' + '.join(map(str, q))} is not its mean accepted "
                             f"length {length}")
    return UNSLOTH


def load_smoke():
    """{label: {prompt: row}} from the smoke's rows.json, and {label: [shares by position, one
    list a request]} from its server logs, the warm-up's line left out."""
    tracked_only(SMOKE)
    rows = json.loads(read(f"{SMOKE}/rows.json"))
    labels = [f"{f}-{'base' if n is None else f'n{n}'}" for f in ("old", "new") for n in (None, 1, 2, 3)]
    by = {}
    for r in rows:
        if "text" not in r or r.get("finish") != "length" or r.get("predicted_n") != CAP:
            raise SystemExit(f"{SMOKE}/rows.json: {r.get('arm')} {r.get('prompt')} is not a {CAP}-token response")
        by.setdefault(r["arm"], {})[r["prompt"]] = r
    for lab in labels:
        if set(by.get(lab, {})) != set(SMOKE_PROMPTS):
            raise SystemExit(f"{SMOKE}/rows.json: {lab} does not answer both prompts")
    pos = {}
    for lab in labels:
        if lab.endswith("base"):
            continue
        n = int(lab[-1])
        got = [[float(x) for x in m.group(2).split(",") if x.strip()]
               for m in D.PER_POS.finditer(read(f"{SMOKE}/{lab}.server.log"))]
        if len(got) != 1 + len(SMOKE_PROMPTS) or any(len(x) != n for x in got):
            raise SystemExit(f"{SMOKE}/{lab}.server.log: {len(got)} acceptance lines, not one for the warm-up "
                             f"and one for each of the {len(SMOKE_PROMPTS)} prompts, each of {n} positions")
        pos[lab] = got[1:]
    return by, pos


def tps(r: dict) -> float:
    """Tokens a step, (n - 1) / (n - 1 - accepted), as Phase H counts them."""
    return (r["predicted_n"] - 1) / (r["predicted_n"] - 1 - r["draft_n_accepted"])


def span(lo, hi) -> str:
    """A rounded range, or the one value when both ends round alike."""
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def level(x: float) -> str:
    """A confidence level in per cent, without trailing zeros: 97.5, 98.33, 90."""
    return f"{100 * x:.2f}".rstrip("0").rstrip(".")


def first_diff(a: str, b: str) -> int | None:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


# ------------------------------------------------------------ variances ----
def a_terms() -> dict:
    """Phase A's and A2's terms, the mean over the two sessions, for the comparisons the
    planning needs that Phase H did not run."""
    cells = {}
    for rel in RUNS_A:
        tracked_only(rel)
        _, _, c, *_ = A.load(ROOT / rel)
        cells[rel] = c
    pairs = {"A12": (1, 2), "A23": (2, 3), "A24": (2, 4), "A34": (3, 4), "A13": (1, 3), "A14": (1, 4),
             "APC3": (3, 0), "APC4": (4, 0)}
    out = {}
    for key, (x, y) in pairs.items():
        a = f"spec-mtpe-n{x}"
        b = "baseline" if y == 0 else f"spec-mtpe-n{y}"
        per = [HP.components(c, a, b, range(A.REPEATS), D.rate) for c in cells.values()]
        if any(p is None for p in per):
            raise SystemExit(f"{key}: a session has fewer than two blocks with both arms")
        out[key] = {k: st.mean(p[k] for p in per) for k in ("sp", "sb", "se")}
        out[key].update(P=per[0]["P"], B=sum(p["B"] for p in per), m=st.mean(p["m"] for p in per))
    return out


def scaled(a: dict, h: dict, ref: dict) -> dict:
    """a's terms each multiplied by h's over ref's (Phase H's depth 1 against depth 2 over Phase A's)."""
    out = dict(a)
    for k in ("sp", "sb", "se"):
        r = max(h[k], 0.0) / ref[k] if ref[k] > 0 else 1.0
        out[k] = max(a[k], 0.0) * r
    return out


# ------------------------------------------------------------ the model ----
def tau(q) -> float:
    return 1 + sum(q)


def old_shares(hpos: dict, ad: dict) -> dict:
    """The old head's shares by position at depths 1 to 3 on Phase H's prompts and build:
    Phase H's at depths 1 and 2; at 3, Phase H's depth-2 shares continued with Phase A's
    conditional rate at position 3."""
    q2 = hpos[2][0]
    return {1: hpos[1][0], 2: q2, 3: q2 + [q2[1] * ad[3][1][2]]}


def step_costs(hpos: dict, ad: dict) -> dict:
    """c(N): Phase H's at depths 1 and 2; at 3 and 4 its depth-2 cost times Phase A's c(N) / c(2);
    at 5, which nothing ran, Phase A's c(4) plus its last step, c(4) - c(3), the same way."""
    c2 = hpos[2][1]
    a5 = 2 * ad[4][2] - ad[3][2]
    return {1: hpos[1][1], 2: c2, 3: c2 * ad[3][2] / ad[2][2], 4: c2 * ad[4][2] / ad[2][2], 5: c2 * a5 / ad[2][2]}


def new_shares(q_old: dict, factors: dict, r: float) -> dict:
    """The new head's shares: the old ones at depths 1 to 3 times each position's factor at that
    depth (depths 4 and 5 take depth 3's), and positions 4 and 5 each the share before it times
    r, a conditional rate no source has measured for the new head."""
    out = {}
    for n in DEPTHS:
        m = min(n, 3)
        f = factors[m]
        q = [q_old[m][k] * f[k] for k in range(m)]
        while len(q) < n:
            q.append(q[-1] * r)
        if any(q[k + 1] > q[k] for k in range(len(q) - 1)) or q[0] > 1:
            raise SystemExit(f"factors {f} give shares {q} at depth {n} that rise with the position")
        out[n] = q
    return out


def p_near(mu: float, c: dict, P: int, B: int) -> float:
    """How likely a depth whose true log ratio to the reference is mu is near it (its one-sided
    bound at CHOICE_ONE_SIDED not below log NEAR), the estimate normal with the planning error."""
    s, df = HP.plan(c, P, B)
    t = A.t_quantile(CHOICE_ONE_SIDED, df)
    return 1 - IP.phi((math.log(NEAR) - t * s - mu) / s)


def p_shown(mu: float, c: dict, P: int, B: int, level: float) -> tuple[float, float]:
    """(P shown below 1, P shown above 1) of a two-sided interval at `level`."""
    s, df = HP.plan(c, P, B)
    t = A.t_quantile(1 - (1 - level) / 2, df)
    return IP.phi((-t * s - mu) / s), IP.phi((mu - t * s) / s)


def added(*cs: dict) -> dict:
    """Terms of a difference of independent contrasts: each component the sum, negatives as 0."""
    return {k: sum(max(c[k], 0.0) for c in cs) for k in ("sp", "sb", "se")}


def p_known_negative(mu: float, c: dict, P: int, B: int) -> float:
    """How likely the known negative's blocks-only interval at KN_LEVEL lies within 1 -/+ EQUIV
    when the true log ratio is mu, the estimate normal with the blocks-only error."""
    s = math.sqrt((max(c["sb"], 0.0) + max(c["se"], 0.0) / P) / B)
    t = A.t_quantile(1 - (1 - KN_LEVEL) / 2, B - 1)
    lo, hi = math.log(1 - EQUIV) + t * s, math.log(1 + EQUIV) - t * s
    return max(0.0, IP.phi((hi - mu) / s) - IP.phi((lo - mu) / s))


def p_eligible(mu: float, c: dict, P: int, B: int) -> float:
    s, df = HP.plan(c, P, B)
    t = A.t_quantile(1 - (1 - PC_LEVEL) / 2, df)
    return IP.phi((mu - math.log(WORTH) - t * s) / s)


def remainder(c_old: float, c_new: float, k: float) -> float:
    """What a difference in differences keeps of an offset k (the new baseline over the old) that lies only
    in the main model's forward pass: |log(1/c + k (1 - 1/c))| with the old arm's c if the old file's pass
    carries it, |log(1/c + (1 - 1/c) / k)| with the new arm's c if the new file's does; k cannot tell which,
    so the larger. An arm without speculation (c 1 or less) keeps none."""
    def one(cc: float, kk: float) -> float:
        return abs(math.log(1 / cc + kk * (1 - 1 / cc))) if cc > 1 else 0.0
    return max(one(c_old, k), one(c_new, 1 / k))


def chosen_dist(ratios: dict, terms, P: int, B: int) -> tuple[int, dict]:
    """(the reference, {depth: probability Phase A's rule chooses it}), the reference taken as the
    model's fastest depth and the depths' 'near' events as independent."""
    ref = max(ratios, key=ratios.get)
    near = {n: 1.0 if n == ref else p_near(math.log(ratios[n] / ratios[ref]), terms(n, ref), P, B) for n in DEPTHS}
    out, left = {}, 1.0
    for n in DEPTHS:
        out[n] = left * near[n]
        left *= 1 - near[n]
    return ref, out


# ------------------------------------------------------------ the section ----
# Phase M's section of PREREGISTRATION.md, from its heading to the end. `{{name}}` is filled with the
# rule of that name below, one paragraph or list item a unit; the whole is then wrapped at 78
# columns. `python3 analysis/m_predictions.py --section` prints it, and the registration must be it.
SECTION = """## Phase M: the MTP head of 2026-12-07 against the earlier one

Registered 2026-12-10, after Phase H's results and Phase I's registration,
and before any Phase M data: no Phase M run or pilot had taken place when this
was first committed. One smoke test of the new head ran before it, on two
prompts outside Phase H's set ("The smoke test", below); it is not Phase M
data. The harness is written after this text; what it must do is listed under
"What the harness must do". Every planning figure below is printed by
`analysis/m_predictions.py`, whose output is
`analysis/m_predictions_output.md`; other numbers are cited where they
appear. Any later revision is listed at the end of this section with what had
run by then.

**Why.** On 2026-12-07 Qwen published new weights for Qwen4-35B-A3B's MTP
layer, and unsloth published new GGUF files: commit
9bf175881f7277a5721b020e78d42b0983b07cb1 of `unsloth/Qwen4-35B-A3B-GGUF`
changed the first of UD-IQ4_XS's two files and left the second as it was.
Every phase so far ran revision 85a51187d937d87d799be9a10fa30732ee31432c
("Host and build"). unsloth's `MTP/README.md` at that commit reports, on one
B200 with UD-Q4_K_XL and three draft tokens, shares of steps accepting draft
positions 1, 2 and 3 of 0.87, 0.49 and 0.16 with the earlier head and 0.85,
0.68 and 0.54 with the new one, a mean accepted length from 2.51 to 3.07 and
a rate from 192.1 to 220.8 tokens/s, and says the gain comes from draft
tokens 2 and 3. A post the user shared, without a link, says that with the
new head depth 2 is "the sweet spot" and that "3 or 4 are slower". Phase H
chose depth 2 on the #33778 build with the earlier head.

**Questions.** On the #33778 build, one request at a time, thinking on, on
Phase H's prompts: (1) does the new head change the decode rate against the
earlier head at the same depth, at depths 1, 2 and 3; (2) which depth of 1 to
5 Phase A's rule chooses with the new head; (3) do the two files decode alike
without MTP (the known negative); (4) do the post's claim and unsloth's
account by position hold, each scored as a prediction stated below. The
answers decide which file and depth later phases use (Decision).

**The two files.** The old file is the registered one: revision
85a51187d937d87d799be9a10fa30732ee31432c,
`models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`,
20,516,282,464 bytes, sha256
513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c, with its
second file, 11,520,258,240 bytes, sha256
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4. The new
file is revision 9bf175881f7277a5721b020e78d42b0983b07cb1's first file,
`models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`,
sha256 `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`,
20,516,282,464 bytes. Hugging Face's listing gives that revision's second
file the same size and sha256 as the old revision's, 11,520,258,240 bytes,
sha256 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4, and
the new directory holds it as a hard link to the old one, one inode. The
listings of both revisions and the link are in the record below.

The new file was not downloaded whole. It was built here from the old one:
the bytes [19155584096, 19749470304), which hold the 30 tensors of `blk.40`,
the MTP layer, and no other tensor, were replaced by the same range fetched
at 9bf17588 (`analysis/diag/mtp_verify.py`, whose record is
`docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json`). The header, bytes [0,
11006560), is the same at both revisions, so every tensor has the same name,
type, shape and offset in both files; all 30 tensors of the layer changed;
and the built file's sha256 is the LFS oid Hugging Face records for the file
at 9bf17588. The new file is therefore the old one outside the MTP layer,
byte for byte. Without MTP the server creates no draft context, the one that
evaluates the layer (the smoke test's baseline logs have no `creating MTP
draft context` line), so the two files' baselines should decode the same
model the same way; the known negative tests that.

**Build.** The #33778 build alone, as Phase H registered it: its record is
`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256
cb2791b91d8e790857fedbbc6a841d125e950688bf8b3e1f4c3537d41e9edf48), its
commit 5ad48a0798b5a832a1b480b0031ab4efa3784f65 and its tree
7e0431bce466f98658f06a81b64d7fea40fdebcf; the driver checks the clone's tree
and status, the libraries' sha256 and the binary's version line as it did
for Phase H, and every arm-run's server log must name commit 5ad48a079. The
stock build is not run.

**Arms.** Ten, in one 10 x 10 Williams square, ten blocks, row order
shuffled with seed 20261220. On the old file: `baseline-pr33778`,
`spec-mtpe-n1-pr33778` and `spec-mtpe-n2-pr33778`, Phase H's three arms of
the #33778 build, unchanged, and `spec-mtpe-n3-pr33778`. On the new file:
`baseline-pr33778-mtp1207` and `spec-mtpe-nN-pr33778-mtp1207` for N = 1, 2,
3, 4 and 5. The server is Phase H's, Phase A's with Phase E's flags: q8_0
K/V, `-c 16384`, one slot, the default `-ub`. An arm's argv is that of Phase
H's arm of the #33778 build at its depth, with `-m` naming its file; at
depths 3 to 5 it is Phase H's depth-2 argv with `--spec-draft-n-max` 3, 4 or
5; nothing else differs. Driver `bench/run_d.sh` with `D_RUN=m1`; report
`analysis/m_report.py`.

Why these ten. The old file runs at depth 1 because later phases keep depth
1 for thinking off, requests in flight and prompts of 65,536 tokens or more
(Phases E and G), and whether those settings move to the new file turns on
the head's effect at depth 1 (Decision). It runs at depth 3 because the
smoke test showed the new head's largest gain there, and unsloth's figures
are for three draft tokens. It does not run at depth 4: Phase A and A2 put
the old head's depth 4 below its depth 3, and its depth 3 below its depth 2
(depth 2 over depth 3 1.0813, the two sessions' mean). The new file runs at
depths 1 to 5: the model below puts its fastest depth at 3 or 4, and a depth
rule can choose a depth only from those it runs: with depth 4 the rule sees
past 3, and with depth 5 it sees past 4 if depth 4 is faster than depth 3.
Depths 4 and 5 also test the post's "3 or 4 are slower". The runner's
Williams square has one block for each arm, two for each when the number of
arms is odd, and refuses a truncated square, so nine arms would take
eighteen blocks (12.61 to 12.92 h) and ten take ten.

**Stock clocks.** As in Phases G, H and I: both clock offsets at 0 for the
load pilot and the run, set, read back, checked and restored as Phase G's
"Clock state" says.

**Prompts and requests.** `bench/prompts/h_prompts.jsonl`, sha256
`dd35b1ef2d325a3a9289d19b78c52b6e508d57673f9b997abeb7af1ed8b32a04`, Phase
H's 100 prompts, sent in the file's order with Phase H's system message.
Phase H's request body: temperature 0, seed 42, thinking at the template's
default, `max_tokens` 512, no `logprobs`, `cache_prompt` false, not
streamed, one request at a time after a warm-up.

**The smoke test.** `analysis/diag/m_smoke.py`, run on 2026-12-10 before
this text; its rows and the eight server logs are in
`results/pilot/msmoke_20261210`. On the #33778 build with Phase H's argv
(`-m`, the port and `--spec-draft-n-max` changed), it started a baseline and
depths 1, 2 and 3 on each file, the old file's four servers first, and sent
each server a short warm-up and then two prompts that are not in Phase H's
set (a proof and a code task), 512 tokens, greedy, not streamed. In tokens a
second (proof / code): old baseline 129.25 / 129.13 and new 127.30 / 128.16,
the same texts; old depth 1 159.52 / 160.09, depth 2 163.32 / 168.87, depth
3 156.03 / 164.95; new depth 1 156.54 / 159.01, depth 2 165.67 / 168.64,
depth 3 171.29 / 184.34. New over old, geometric means over the two prompts,
tokens a step was 0.9933 at depth 1, 1.0081 at depth 2 and 1.1156 at depth
3, and the rate 0.9873, 1.0065 and 1.1076. The new baseline ran at 0.9887 of
the old one's rate. The new file's servers ran after the old file's, but
nothing tested whether that order caused the difference, and its cause is
not known; the rates of the new file's servers may carry it, while tokens a
step, a count, does not, and nor does a difference in differences, which
divides each file's MTP server by the same file's baseline: 0.9986 at depth
1, 1.0180 at depth 2 and 1.1203 at depth 3. Share of steps accepting each position, old / new,
mean of the two requests: depth 2 0.768 / 0.697 and 0.351 / 0.440; depth 3
0.808 / 0.730, 0.405 / 0.510 and 0.137 / 0.378. At each depth the two heads
gave the same text for both prompts; each MTP text left its file's baseline
text at character 154 to 358, as in earlier phases. Two prompts and one
request each: this is a check that the build loads and runs the new head,
and an input to the model below, not a measurement of Phase M's questions.

{{rules}}

{{no verdict}}

{{analysis}}

{{known negative}}
{{positive control}}
{{head}}
{{choice}}
{{post's claim}}
{{switch}}

{{unsloth}}

Described, not judged: acceptance by draft position, tokens a step and the
step cost of every MTP arm; the old arms against the old baseline, and each
of Phase H's arms against Phase H's run (another session); the head arm
against arm and its effect on tokens a step; the switch arm against arm;
the known negative's offset;
text identity and first differing characters, by depth, and each baseline's
agreement with itself across blocks; length ratios; every comparison by
kind; over only the prompts whose every request reached 512 tokens; without
requests answered in a retry round; clocks and power in decode windows;
crashes by arm and class; every Xid line.

{{decision}}

{{next}}

**Predictions.** From `analysis/m_predictions.py`, a derivation and not
evidence; the numbered list below is printed there word for word. The old
head's shares by position and step costs on these prompts are Phase H's at
depths 1 and 2 (0.815; 0.804 and 0.473; 1.393 and 1.644); at depth 3 the
shares continue with Phase A's conditional rate (0.291), and the costs at
depths 3 and 4 are 1.644 times Phase A's c(N) / c(2). Nothing has run depth
5: its cost is modelled as Phase A's c(4) plus its last step. The two heads
share c(N): the header is the same, so the MTP graph is. The new head's
shares are the old ones times a factor for each position, from two sources:
S, the smoke test's at the same depth, and U, unsloth's (0.9770, 1.3878 and
3.3750). No source has measured the new head at positions 4 and 5; there
the model takes the share before each times a conditional rate between Phase
A's 0.201 and the new head's own at position 3, so depths 4 and 5 are
modelled only and not predicted. In unsloth's table the rate rose by 0.69 of
the mean accepted length's rise, in logs, where a shared c(N) would give the
same rise; in the smoke test at depth 3 they were 1.1076 and 1.1156. The
registered outcomes are S's, measured on this card and file, and for the
head those of every source that bears on it, the smoke test's tokens a step
(T) and difference in differences (D) among them; U's, from another card and
file, are given beside them.

{{predictions}}

{{may fail}}

{{scoring}}

**Size and precision.** Phase H's terms by prompt and block stand for the
comparisons it ran on this build. The head arm against arm at depths 1 and 2
takes those of its #33778 arm against the stock arm at the same depth (E1
and E2, a change of drafts at one depth with the text the same in every
pair, which is what the smoke test showed the new head to be), and the
difference in differences adds the two baselines' (K), as Phase H's planning
did; the known negative takes K. Comparisons with depth 3 or 4, which Phase
H did not run, take Phase A's and A2's terms, each multiplied by Phase H's
over Phase A's for depth 1 against depth 2 (whose prompt term is 1.40 times
Phase A's); a comparison with depth 5, which nothing has run, takes the same
comparison with depth 4 in its place. The head at depth 3 takes depth 2
against depth 3 so scaled, a change of drafts by a whole depth, as its upper
stand-in. The prompt term dominates every MTP comparison, so blocks buy
little: the ten the square needs give nearly the half-widths Phase H's six
would. {{precision}}

**Cost.** 10,000 requests: 7.67 to 7.97 h before the pilot, crashes and
retries, from Phase H's rates and its 18.1 s an arm-run and 0.116 s a
request beyond decoding, the other arms' decode times from the model's
ratios. An arm-run whose file is not in the page cache loads it from disk,
which adds to its start and is not in these figures. No crash is planned
for: Phase H's 3,600 requests had none.

**Load pilot.** Before the run, `D_PILOT=load-m1`, with the offsets at 0,
starts each of the ten arms once with the run's argv, warms it up and sends
the first two prompts, keeping what Phase H's load pilot keeps and nothing
from which a decode rate could be derived. A check then confirms what Phase
H's control confirmed (each server's commit, the libraries' sha256, the MTP
arms' logged `n_max`, `n_min`, `p_min` and `backend_sampling`, a baseline
that drafts nothing, peak memory at least 512 MiB under the 24,123 MiB CUDA
reports, and stock clocks), and that each server's log names its arm's file
and each MTP server creates its draft context against that file. Whether
the two baselines' texts, and the two heads' texts at depths 1 to 3, are
the same is recorded. A failed check is a fault of the harness or the files:
it is repaired and the pilot run again; the pilot changes nothing else. The
run accepts a pilot of its own commit, or of an ancestor whose tree differs
from the run's in this file alone.

**What the harness must do.**

- add a script that builds the new file from the old one as
  `analysis/diag/mtp_verify.py` did, fetching only the MTP layer's bytes at
  9bf175881f7277a5721b020e78d42b0983b07cb1, and refuses unless the header
  bytes are the same, no other tensor lies in the range, and the built
  file's sha256 is the one registered above; it links the second file and
  writes a check file beside the new one, as `fetch_quant.sh` does;
- run the ten arms in one 10 x 10 Williams square of ten blocks shuffled
  with seed 20261220, an arm whose name ends in `-mtp1207` with `-m` naming
  the new file, and every argv otherwise Phase H's for its depth, with
  `--spec-draft-n-max` 3, 4 or 5 at those depths;
- `D_RUN=m1` and `D_PILOT=load-m1` beside h1 and i1, reading the prompt
  file's sha256, the record's sha256, the hang, and the new file's path and
  sha256 from this section alone, as the driver reads them from Phase H's,
  and checking both files against their sha256 before a pilot or run;
- refuse a request whose server log does not name its arm's file;
- the pilot's checks above;
- the report, its families, decision and predictions, the known negative's
  text part as defined above, and each new guard with a mutation the suite
  kills.

**Not in this phase.** The stock build; the old file at depths 4 and 5;
depths above 5; `p_min` truncation; thinking off; requests in flight; long
prompts; streaming; responses past 512 tokens; unsloth's standalone MTP
files; other quantisations; the card with its clock offsets.
"""
WIDTH = 78
ITEM = re.compile(r"^(- |\d+\. )")


def render(units: list[str]) -> str:
    """Units as markdown: list items on consecutive lines, anything else a paragraph of its own."""
    out = ""
    for k, u in enumerate(units):
        if k:
            out += "\n" if ITEM.match(u) and ITEM.match(units[k - 1]) else "\n\n"
        out += u
    return out


def wrapped(text: str) -> str:
    """Each paragraph and list item of `text` wrapped at WIDTH, headings untouched, a list item's later
    lines indented to its text; a number and its per cent sign stay on one line."""
    text = re.sub(r"(\d) %", "\\1\u00a0%", text)
    out, cur = [], []

    def flush():
        if cur:
            m = ITEM.match(cur[0])
            pre = m.group(1) if m else ""
            body = " ".join(x.strip() for x in cur)[len(pre):]
            out.extend(textwrap.wrap(body, WIDTH, initial_indent=pre, subsequent_indent=" " * len(pre),
                                     break_on_hyphens=False, break_long_words=False))
            cur.clear()
    for line in text.split("\n"):
        if not line.strip():
            flush()
            out.append("")
        elif line.startswith("#"):
            flush()
            out.append(line)
        else:
            if ITEM.match(line):
                flush()
            cur.append(line)
    flush()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out).replace("\u00a0", " ")).rstrip("\n") + "\n"


def section(rules: dict, precision: str) -> str:
    text = SECTION
    for name, units in rules.items():
        key = "{{" + name + "}}"
        if text.count(key) != 1:
            raise SystemExit(f"the section's template has {key} {text.count(key)} times, not once")
        text = text.replace(key, render(units))
    if text.count("{{precision}}") != 1 or "{{" in text.replace("{{precision}}", ""):
        raise SystemExit("the section's template has a placeholder no rule fills")
    return wrapped(text.replace("{{precision}}", precision))


# ------------------------------------------------------------------ main ----
def main() -> int:
    """Print the planning figures, or with --section only Phase M's section of PREREGISTRATION.md."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sec = figures()
    sys.stdout.write(sec if "--section" in sys.argv[1:] else buf.getvalue())
    return 0


def figures() -> str:
    rows, order, blocks, data = load_h1()
    hpos = h_positions()
    ad = a_depths()
    uns = unsloth_checked()
    smoke, spos = load_smoke()
    P = len(order)
    B = len(ARMS)                    # one Williams square of an even number of arms: a block for each arm
    B_H = len(blocks)

    print("# Phase M: predictions and planning figures\n")
    print("Written by `analysis/m_predictions.py`. A derivation, not evidence; every input is named "
          "where it is read.\n")

    # ---- the smoke test
    print("## The smoke test (not Phase M data)\n")
    print(f"`{SMOKE}`: two prompts outside Phase H's set, one request each after a warm-up, "
          f"{CAP} tokens, not streamed, greedy; old and new shard 1 on the #33778 build.\n")
    print("| server | prompt | tok/s | tokens a step | acceptance by position | same text as the same file's "
          "baseline | first differing character | same text as the other file's server |")
    print("|---|---|---|---|---|---|---|---|")
    for f in ("old", "new"):
        for n in (None, 1, 2, 3):
            lab = f"{f}-{'base' if n is None else f'n{n}'}"
            other = f"{'new' if f == 'old' else 'old'}-{lab.split('-')[1]}"
            for i, pk in enumerate(SMOKE_PROMPTS):
                r = smoke[lab][pk]
                base = smoke[f"{f}-base"][pk]["text"]
                fd = first_diff(base, r["text"])
                print(f"| {lab} | {pk} | {r['tok_s']:.2f} | " + ("1" if n is None else f"{tps(r):.3f}") + " | "
                      + ("" if n is None else ", ".join(f"{x:.3f}" for x in spos[lab][i])) + " | "
                      + ("yes" if r["text"] == base else "no") + " | " + ("" if fd is None else str(fd)) + " | "
                      + ("yes" if r["text"] == smoke[other][pk]["text"] else "no") + " |")
    sm_rate = {n: math.exp(st.mean(math.log(smoke[f"new-n{n}"][p]["tok_s"] / smoke[f"old-n{n}"][p]["tok_s"])
                                   for p in SMOKE_PROMPTS)) for n in (1, 2, 3)}
    sm_tps = {n: math.exp(st.mean(math.log(tps(smoke[f"new-n{n}"][p]) / tps(smoke[f"old-n{n}"][p]))
                                  for p in SMOKE_PROMPTS)) for n in (1, 2, 3)}
    sm_base = math.exp(st.mean(math.log(smoke["new-base"][p]["tok_s"] / smoke["old-base"][p]["tok_s"])
                               for p in SMOKE_PROMPTS))
    sm_pos = {n: ([st.mean(x[k] for x in spos[f"old-n{n}"]) for k in range(n)],
                  [st.mean(x[k] for x in spos[f"new-n{n}"]) for k in range(n)]) for n in (1, 2, 3)}
    print("\nNew over old at each depth, geometric means over the two prompts: "
          + "; ".join(f"depth {n} rate {sm_rate[n]:.4f}, tokens a step {sm_tps[n]:.4f}" for n in (1, 2, 3))
          + f"; the two baselines' rates {sm_base:.4f}. Acceptance by position, the mean over the two "
          "requests (old / new): "
          + "; ".join(f"depth {n} " + ", ".join(f"{o:.3f} / {w:.3f}" for o, w in zip(*sm_pos[n])) for n in (1, 2, 3))
          + ".")
    same_depth = all(smoke[f"old-n{n}"][p]["text"] == smoke[f"new-n{n}"][p]["text"] for n in (1, 2, 3)
                     for p in SMOKE_PROMPTS)
    print(f"At each depth the two heads' texts are {'the same' if same_depth else 'not all the same'} for both "
          "prompts; the drafts differ (the counts above), the accepted text does not. Acceptance by position is "
          "the unweighted mean over a server's requests of each request's `acc per pos` line, the share of its "
          "steps that accepted each position, not the server's lifetime `#acc rate/pos` line.")
    sm_did = {n: math.exp(st.mean(math.log((smoke[f"new-n{n}"][p]["tok_s"] / smoke["new-base"][p]["tok_s"])
                                           / (smoke[f"old-n{n}"][p]["tok_s"] / smoke["old-base"][p]["tok_s"]))
                                  for p in SMOKE_PROMPTS)) for n in (1, 2, 3)}
    print("The smoke test's own difference in differences, each file's MTP server over the same file's baseline, "
          "new over old, geometric mean of the two prompts: " + ", ".join(f"depth {n} {sm_did[n]:.4f}" for n in
                                                                        (1, 2, 3))
          + " (D below); it removes the baselines' offset, which tokens a step (T) never carried.")
    sm_32 = math.exp(st.mean(math.log(smoke["new-n3"][p]["tok_s"] / smoke["new-n2"][p]["tok_s"])
                             for p in SMOKE_PROMPTS))

    # ---- unsloth
    print("\n## unsloth's figures\n")
    (qo, lo_, ro), (qn, ln, rn) = uns["old"], uns["new"]
    print(f"Built-in head, three draft tokens, one B200, UD-Q4_K_XL: shares by draft position "
          f"{' / '.join(map(str, qo))} before and {' / '.join(map(str, qn))} after; one plus them is "
          f"{tau(qo):.2f} and {tau(qn):.2f}, the stated mean accepted lengths {lo_} and {ln}. Their ratio is "
          f"{ln / lo_:.4f}; the rates' ratio is {rn / ro:.4f} ({rn} over {ro} tokens/s, speedups "
          f"{ro / UNSLOTH_PLAIN:.4f} and {rn / UNSLOTH_PLAIN:.4f} over {UNSLOTH_PLAIN}). With c(N) the same for "
          f"both heads the two ratios would be equal; in unsloth's table the rate rose by "
          f"{math.log(rn / ro) / math.log(ln / lo_):.2f} of the mean accepted length's rise, in logs. In the "
          f"smoke test at depth 3 the rate rose by {sm_rate[3]:.4f} and tokens a step by {sm_tps[3]:.4f}.")
    f_u = [b / a for a, b in zip(qo, qn)]
    print("Factors by position, new over old: " + ", ".join(f"{x:.4f}" for x in f_u) + ".")

    # ---- the model
    q_old = old_shares(hpos, ad)
    c = step_costs(hpos, ad)
    print("\n## The model\n")
    print(f"Old head on Phase H's prompts and build (`{H_REPORT}`): shares by position "
          f"{', '.join(f'{x:.3f}' for x in hpos[1][0])} at depth 1 and {', '.join(f'{x:.3f}' for x in hpos[2][0])} "
          f"at depth 2, step costs {hpos[1][1]:.3f} and {hpos[2][1]:.3f}. Depth 3 was not run there: its shares "
          f"continue the depth-2 ones with Phase A's conditional rate at position 3 ({ad[3][1][2]:.3f}). Step "
          f"costs at depths 3 and 4 are the depth-2 cost times Phase A's c(N) / c(2) ({ad[3][2]:.3f} / "
          f"{ad[2][2]:.3f} and {ad[4][2]:.3f} / {ad[2][2]:.3f}); at depth 5, which nothing has run, Phase A's "
          f"c(4) plus its last step, {2 * ad[4][2] - ad[3][2]:.3f} / {ad[2][2]:.3f} (modelled).\n")
    f_s = {n: [w / o for o, w in zip(*sm_pos[n])] for n in MEASURED}
    scen = {}
    lo_r = ad[4][1][3]
    for name, fac in (("U", {n: f_u for n in MEASURED}), ("S", f_s)):
        probe = new_shares(q_old, fac, lo_r)
        hi_r = probe[3][2] / probe[3][1]
        for tag, r in (("low", lo_r), ("high", hi_r)):
            scen[f"{name}-{tag}"] = (fac, r, new_shares(q_old, fac, r))
    print("New head, two sources of factors by position: U, unsloth's (the same at every depth); S, the smoke "
          "test's at the same depth (depths 4 and 5 take depth 3's). No source has measured the new head at "
          "positions 4 and 5: each takes the share before it times a conditional rate, low, Phase A's old "
          f"{lo_r:.3f} at position 4, or high, the new head's own at position 3. Depths 4 and 5 are modelled "
          "only.\n")
    print("| depth | c(N) | old shares | old ratio | " + " | ".join(f"{k} shares | {k} ratio | {k} head effect"
                                                             for k in scen) + " |")
    print("|---|---|---|---|" + "---|---|---|" * len(scen))
    model = {k: {} for k in scen}
    old_ratio = {}
    for n in DEPTHS:
        if n in q_old:
            old_ratio[n] = tau(q_old[n]) / c[n]
        cells = []
        for k, (_, _, qn_) in scen.items():
            he = tau(qn_[n]) / tau(q_old[n]) if n in q_old else None
            model[k][n] = (tau(qn_[n]) / c[n], he)
            cells.append(f"{', '.join(f'{x:.3f}' for x in qn_[n])} | {model[k][n][0]:.4f} | "
                         + ("" if he is None else f"{he:.4f}"))
        print(f"| {n}{'' if n in MEASURED else ' (modelled)'} | {c[n]:.3f} | "
              + (f"{', '.join(f'{x:.3f}' for x in q_old[n])} | {old_ratio[n]:.4f}" if n in q_old else " | ")
              + " | " + " | ".join(cells) + " |")
    print("\nThe model's old ratios at depths 1 and 2 are Phase H's own ("
          f"{old_ratio[1]:.4f} and {old_ratio[2]:.4f}, from tokens a step over step cost). The head effect at "
          "depths 1 to 3 does not depend on positions 4 and 5. T, the smoke test's tokens a step taken whole: "
          + ", ".join(f"depth {n} {sm_tps[n]:.4f}" for n in MEASURED) + ".")
    head = {n: sorted([model[k][n][1] for k in scen] + [sm_tps[n], sm_did[n]]) for n in HEAD_DEPTHS}

    # ---- variances
    hc = {
        "K": ("the two builds' baselines (Phase H's known negative)", OLD_BASE, H.BASE[STOCK]),
        "E1": ("#33778 against the stock build at depth 1, arm against arm, the same text in every pair",
               OLD[1], H.MTP[STOCK][0]),
        "E2": ("the same at depth 2", OLD[2], H.MTP[STOCK][1]),
        "PC1": ("depth 1 against the baseline", OLD[1], OLD_BASE),
        "PC2": ("depth 2 against the baseline", OLD[2], OLD_BASE),
        "CH": ("depth 1 against depth 2", OLD[1], OLD[2]),
    }
    terms = {k: IP.components(rows, a, b, order, blocks) for k, (_, a, b) in hc.items()}
    at = a_terms()
    print("\n## Planning variances\n")
    print(f"Phase H (`{RUN_H}`, the #33778 build, {P} prompts, {B_H} blocks), and Phase A and A2 (MT-Bench, 40 "
          "prompts; the mean of the two sessions' terms) for comparisons with depth 3 or 4, which Phase H did "
          "not run. Negative components are taken as 0.\n")
    print("| key | contrast | P | B | estimate | s2_prompt | s2_block | s2_resid |")
    print("|---|---|---|---|---|---|---|---|")
    for k, (what, *_r) in hc.items():
        v = terms[k]
        print(f"| {k} | {what} | {v['P']} | {v['B']} | {math.exp(v['m']):.4f} | {v['sp']:.3e} | {v['sb']:.3e} | "
              f"{v['se']:.3e} |")
    names = {"A12": "depth 1 against depth 2", "A23": "depth 2 against depth 3", "A24": "depth 2 against depth 4",
             "A34": "depth 3 against depth 4", "A13": "depth 1 against depth 3", "A14": "depth 1 against depth 4",
             "APC3": "depth 3 against the baseline", "APC4": "depth 4 against the baseline"}
    for k, what in names.items():
        v = at[k]
        print(f"| {k} | Phase A and A2: {what} | {v['P']} | {v['B']} | {math.exp(v['m']):.4f} | {v['sp']:.3e} | "
              f"{v['sb']:.3e} | {v['se']:.3e} |")
    print(f"\nPhase H's prompt term for depth 1 against depth 2 is {terms['CH']['sp'] / at['A12']['sp']:.2f} times "
          "Phase A's. Comparisons with depth 3 or 4 take Phase A's terms each multiplied by Phase H's over "
          "Phase A's for depth 1 against depth 2 (CH over A12); a comparison with depth 5, which nothing has "
          "run, takes the same comparison with depth 4 in its place (A34 for depth 4 against depth 5). The head "
          "takes E1 and E2 at depths 1 and 2, a change of drafts at one depth with the text unchanged, which is "
          "what the smoke test showed the new head to be; at depth 3, which Phase H did not run, A23 (scaled), "
          "a change of drafts by a whole depth, as the upper stand-in, with E2 beside it as the lower.")
    sc = {k: scaled(at[k], terms["CH"], at["A12"]) for k in names}

    def pair(x: int, y: int) -> dict:
        x, y = sorted((x, y))
        if y == 5:
            x, y = (3, 4) if x == 4 else (x, 4)
        return terms["CH"] if (x, y) == (1, 2) else sc[f"A{x}{y}"]

    def pair_key(x: int, y: int) -> str:
        x, y = sorted((x, y))
        if (x, y) == (1, 2):
            return "CH"
        if y == 5:
            return f"A{3 if x == 4 else x}4 (scaled, for depth 5)"
        return f"A{x}{y} (scaled)"

    def pc(n: int) -> dict:
        return terms[f"PC{n}"] if n in (1, 2) else sc[f"APC{min(n, 4)}"]

    def arm_terms(n: int) -> dict:
        """The head arm against arm (described): E1, E2, and at depth 3 A23 (scaled)."""
        return terms[f"E{n}"] if n in (1, 2) else pair(2, 3)

    def switch_terms(d: int) -> dict:
        """The switch, the new head at depth d over its baseline against the old at depth 2 over its."""
        return head_terms(2) if d == 2 else added(pair(2, d), terms["K"])

    def head_terms(n: int) -> dict:
        """The head as registered, Phase H's difference in differences: the arms' terms plus the
        two baselines' (K), as analysis/h_predictions.py adds them."""
        return added(arm_terms(n), terms["K"])

    # ---- the design and its cost
    print("\n## The design and its cost\n")
    arm_over, req_over, _ = IP.run_overheads(rows, data)
    dec = {a: sum(rows[(a, b, t)]["predicted_ms"] for t in order for b in blocks) / B_H / 1000
           for a in (OLD_BASE, OLD[1], OLD[2])}

    def arm_min(kind: str, n: int | None, ratio: float | None = None) -> float:
        if kind == "old" and n in (None, 1, 2):
            d = dec[OLD_BASE if n is None else OLD[n]]
        else:
            d = dec[OLD_BASE] / (1 if n is None else ratio)
        return (d + P * req_over + arm_over) / 60

    slow = {n: min(model[k][n][0] for k in scen) for n in DEPTHS}
    fast = {n: max(model[k][n][0] for k in scen) for n in DEPTHS}
    olds = [("old", None), ("old", 1), ("old", 2)]
    designs = {
        REGISTERED_DESIGN: olds + [("old", 3), ("new", None)] + [("new", n) for n in DEPTHS],
        "nine, without new depth 5": olds + [("old", 3), ("new", None)] + [("new", n) for n in (1, 2, 3, 4)],
        "eight, without old depth 3 and new depth 5": olds + [("new", None)] + [("new", n) for n in (1, 2, 3, 4)],
    }
    print(f"From Phase H's run: an arm-run took {arm_over:.1f} s beyond its requests and a request "
          f"{req_over:.3f} s beyond its decode. Phase H's three #33778 arms take their own decode times; the old "
          "head at depth 3 the baseline's decode time over its modelled ratio, and every new arm the same with "
          "the slowest and fastest of the four scenarios. The runner's Williams square "
          "(`bench/retest_runner.py`, `williams_square`) has one block for each arm, two for each when the "
          "number of arms is odd, and it refuses a truncated square.\n")
    print("| design | arms | blocks | a block, min | the run, h |")
    print("|---|---|---|---|---|")
    run_h = {}
    for name, arms in designs.items():
        nb = len(arms) * (2 if len(arms) % 2 else 1)
        lo_b = sum(arm_min(k, n, None if n is None else (old_ratio[n] if k == "old" else fast[n])) for k, n in arms)
        hi_b = sum(arm_min(k, n, None if n is None else (old_ratio[n] if k == "old" else slow[n])) for k, n in arms)
        run_h[name] = (nb * lo_b / 60, nb * hi_b / 60)
        print(f"| {name} | {len(arms)} | {nb} | {lo_b:.1f} to {hi_b:.1f} | {nb * lo_b / 60:.2f} to "
              f"{nb * hi_b / 60:.2f} |")
    reg = run_h[REGISTERED_DESIGN]
    if len(designs[REGISTERED_DESIGN]) != len(ARMS) or B != len(ARMS):
        raise SystemExit("the registered design's arms are not the script's")
    print(f"\nThe registered design: {len(ARMS)} arms, one {B} x {B} Williams square, {B} blocks, "
          f"{len(ARMS) * B * P:,} requests, {reg[0]:.2f} to {reg[1]:.2f} h before the pilot, crashes and retries; "
          f"{'within' if reg[1] <= BUDGET_H else 'above'} {BUDGET_H:.0f} h by {abs(reg[1] - BUDGET_H):.2f} h at "
          "the slow end. Loading a file that is not in the page cache adds to an arm-run's start; it is not in "
          "these figures.")

    # ---- precision
    print(f"\n## Precision at B = {B} (and at Phase H's {B_H}), in per cent of the ratio\n")
    print("| comparison | level | stand-in | half-width, B = " + f"{B} | B = {B_H} | detects with probability "
          f"{HP.POWER:.2f}, B = {B} |")
    print("|---|---|---|---|---|---|")

    def prow(label, lvl, key, cc, blocks_only=False):
        if blocks_only:
            hw = [HP.blocks_only_half_width(cc, P, b, lvl) for b in (B, B_H)]
            print(f"| {label} | {level(lvl)} % | {key} | {HP.pct(hw[0])} | {HP.pct(hw[1])} | |")
            return
        hw = [HP.half_width(cc, P, b, lvl) for b in (B, B_H)]
        print(f"| {label} | {level(lvl)} % | {key} | {HP.pct(hw[0])} | {HP.pct(hw[1])} | "
              f"{HP.pct(HP.mde(cc, P, B, lvl))} |")
    prow("known negative, per block over prompts", KN_LEVEL, "K", terms["K"], True)
    for n in DEPTHS:
        prow(f"depth {n} against the new baseline", PC_LEVEL,
             "PC" if n < 3 else ("APC (scaled)" if n < 5 else "APC4 (scaled, for depth 5)"), pc(n))
    for n in HEAD_DEPTHS:
        prow(f"the head at depth {n}, difference in differences", HEAD_LEVEL,
             (f"E{n}" if n < 3 else "A23 (scaled)") + " + K", head_terms(n))
    prow("the head at depth 3, difference in differences, lower stand-in", HEAD_LEVEL, "E2 + K",
         added(terms["E2"], terms["K"]))
    for n in HEAD_DEPTHS:
        prow(f"the head at depth {n}, arm against arm (described)", HEAD_LEVEL,
             f"E{n}" if n < 3 else "A23 (scaled)", arm_terms(n))
    for x, y in ((1, 2), (2, 3), (3, 4), (4, 5), (2, 4), (2, 5), (3, 5), (1, 3)):
        prow(f"depth {x} against depth {y} (choice, two-sided level whose upper end is the one-sided bound)",
             CHOICE_TWO_SIDED, pair_key(x, y), pair(x, y))
    for n in CLAIM_DEPTHS:
        prow(f"the post's claim: depth {n} against depth 2", CLAIM_LEVEL, pair_key(2, n), pair(2, n))
    prow("the switch, difference in differences, the new head at depth 2 against the old at depth 2",
         SWITCH_LEVEL, "E2 + K", switch_terms(2))
    prow("the switch, difference in differences, the new head at depth 3 against the old at depth 2",
         SWITCH_LEVEL, "A23 (scaled) + K", switch_terms(3))
    off = {(x, y): HP.half_width(pair(x, y), P, B, CHOICE_TWO_SIDED) for x, y in ((1, 2), (2, 3), (3, 4), (4, 5))}
    print("\nA depth is shown more than 2 % slower than the reference when its estimate is below about "
          + ", ".join(f"{NEAR * math.exp(-o):.4f} (depth {x} against {y})" for (x, y), o in off.items())
          + f": its one-sided {level(CHOICE_ONE_SIDED)} % upper bound below {NEAR}, Phase A's one-sided 95 % with "
          f"Bonferroni over the other {len(DEPTHS) - 1} depths.")

    kn_true = (1.000, 0.995, 0.989)
    kn_p = {x: p_known_negative(math.log(x), terms["K"], P, B) for x in kn_true}
    print(f"\nThe known negative's rate part holds (its {level(KN_LEVEL)} % interval within {1 - EQUIV:.2f} to "
          f"{1 + EQUIV:.2f}) with probability "
          + ", ".join(f"{kn_p[x]:.3f} if the true ratio is {x:.3f}" for x in kn_true)
          + f", at B = {B} with K's terms. A file-level offset inside the margin would leave the head's "
          "difference in differences largely unchanged: it divides each file's MTP arm by the same file's "
          "baseline, and only the part of a step spent drafting keeps the offset (below).")

    # ---- what the model gives
    print("\n## What each scenario gives\n")
    print("Each estimate taken as normal about the scenario's ratio with the planning standard error at "
          f"B = {B}; the reference is the scenario's fastest new depth, and the depths' 'near' events are taken "
          "as independent. Depths 4 and 5 enter with their modelled ratios.\n")
    print("| scenario | new ratios, depths 1 to 5 | reference | chosen: depth 1 / 2 / 3 / 4 / 5 | eligible, each "
          "depth | head at depths 1 / 2 / 3: slower, faster | depths 3 / 4 / 5 against 2: faster, slower |")
    print("|---|---|---|---|---|---|---|")
    outcome = {}
    for k in scen:
        r = {n: model[k][n][0] for n in DEPTHS}
        ref, ch = chosen_dist(r, pair, P, B)
        el = [p_eligible(math.log(r[n]), pc(n), P, B) for n in DEPTHS]
        hd = {n: p_shown(math.log(model[k][n][1]), head_terms(n), P, B, HEAD_LEVEL) for n in HEAD_DEPTHS}
        cl = {n: p_shown(math.log(r[n] / r[2]), pair(2, n), P, B, CLAIM_LEVEL) for n in CLAIM_DEPTHS}
        outcome[k] = (r, ref, ch, hd, cl)
        print(f"| {k} | " + ", ".join(f"{r[n]:.4f}" for n in DEPTHS) + f" | {ref} | "
              + " / ".join(f"{ch[n]:.3f}" for n in DEPTHS) + " | " + ", ".join(f"{x:.3f}" for x in el) + " | "
              + " / ".join(f"{hd[n][0]:.3f}, {hd[n][1]:.3f}" for n in HEAD_DEPTHS) + " | "
              + " / ".join(f"{cl[n][1]:.3f}, {cl[n][0]:.3f}" for n in CLAIM_DEPTHS) + " |")
    pick = {k: max(DEPTHS, key=outcome[k][2].get) for k in scen}
    sw = {}
    for k in scen:
        d = pick[k]
        mu = math.log(model[k][d][0] / old_ratio[2])
        sw[k] = p_shown(mu, switch_terms(d), P, B, SWITCH_LEVEL)[0]
    print("\nThe switch (the new head at the depth chosen against the old head at depth 2, "
          f"{level(SWITCH_LEVEL)} %), probability it shows the new head slower: "
          + ", ".join(f"{k} {sw[k]:.3f} (depth {pick[k]})" for k in scen) + ".")

    # ---- the per-position story
    print("\n## unsloth's account by position, at depth 3\n")
    print(f"unsloth: the gain comes from draft tokens 2 and 3; the first draft's share moved by "
          f"{qn[0] - qo[0]:+.2f}. Scored at depth 3, unsloth's own three draft tokens, on the old and new head "
          f"in this run: the account holds at position 1 if the share moves by no more than {STORY_TOL:.2f} "
          f"either way, and at positions 2 and 3 if each rises by more than {STORY_TOL:.2f}. The old head's "
          "share at position 3 is modelled (above).\n")
    print("| source | position 1, old to new | change | position 2, old to new | change | position 3, old to new "
          "| change |")
    print("|---|---|---|---|---|---|---|")
    story = {}
    for k, fac in (("U", f_u), ("S", f_s[3])):
        story[k] = [q_old[3][i] * (fac[i] - 1) for i in range(3)]
        print(f"| {k} | " + " | ".join(f"{q_old[3][i]:.3f} to {q_old[3][i] * fac[i]:.3f} | {story[k][i]:+.3f}"
                                     for i in range(3)) + " |")

    # ---- the smoke test against the model at depths 2 and 3
    print("\n## Depth 3 over depth 2 on the new head\n")
    m32 = {k: model[k][3][0] / model[k][2][0] for k in scen}
    print(f"In the smoke test the new head at depth 3 ran at {sm_32:.3f} of its rate at depth 2 (geometric mean "
          "of the two prompts, a proof and a code task, the kinds on which Phase A's and Phase H's MTP gains "
          "were largest); the model on Phase H's prompts gives " + ", ".join(f"{m32[k]:.3f} ({k})" for k in scen)
          + ". If this run's depth 3 over depth 2 is like the smoke test's, depth 2 is shown more than 2 % slower "
          "and prediction 5 fails.")

    # ---- the head under every source, and the switch against a baselines' offset
    print("\n## The head by source, and the switch against an offset between the baselines\n")
    src = {**{k: {n: model[k][n][1] for n in HEAD_DEPTHS} for k in scen}, "T": sm_tps, "D": sm_did}
    hp = {s: {n: p_shown(math.log(v[n]), head_terms(n), P, B, HEAD_LEVEL) for n in HEAD_DEPTHS} for s, v in src.items()}
    print("T is the smoke test's tokens a step, new over old; D its difference in differences of rates. "
          f"Probability that the head's {level(HEAD_LEVEL)} % interval shows it slower / faster:\n")
    print("| source | depth 1 | depth 2 | depth 3 |")
    print("|---|---|---|---|")
    for s, v in src.items():
        print(f"| {s} | " + " | ".join(f"{v[n]:.4f}: {hp[s][n][0]:.3f} / {hp[s][n][1]:.3f}" for n in HEAD_DEPTHS)
              + " |")
    offs = (1.000, 0.995, 0.989)
    h2 = {s: src[s][2] for s in (REGISTERED + "-low", "T", "D")}
    # an offset confined to the main model's forward pass: a difference in differences keeps
    # |log(1/c + k (1 - 1/c))| of it if the old file's pass carries it and |log(1/c + (1 - 1/c) / k)| if the
    # new file's does, each with its own arm's c; remainder() takes the larger
    res = {(n, o): remainder(c[n], c[n], o) for n in HEAD_DEPTHS for o in offs}
    print("\nAn offset between the baselines confined to the main model's forward pass is cancelled by a "
          "difference in differences only for the part of a step spent there: |log(1/c + k (1 - 1/c))| of it "
          "remains if the old file's pass carries it and |log(1/c + (1 - 1/c) / k)| if the new file's does, k "
          "the new baseline over the old and c the arm's step cost (planning: "
          + ", ".join(f"{c[n]:.3f} at depth {n}" for n in HEAD_DEPTHS) + "); the larger of the two"
          + ", in per cent of the ratio, at true baseline ratios "
          + " and ".join(f"{o:.3f}" for o in offs[1:]) + ": "
          + "; ".join(f"depth {n} " + " and ".join(f"{100 * res[(n, o)]:.2f} %" for o in offs[1:])
                      for n in HEAD_DEPTHS) + ".")
    sw_did = {(s, o): p_shown(math.log(h2[s]) - res[(2, o)], switch_terms(2), P, B, SWITCH_LEVEL)[0]
              for s in h2 for o in offs}
    sw_arm = {(s, o): p_shown(math.log(h2[s] * o), terms["E2"], P, B, SWITCH_LEVEL)[0] for s in h2 for o in offs}
    print(f"\nThe switch at depth 2 ({level(SWITCH_LEVEL)} %), probability it shows the new file slower, with the "
          "head at depth 2 as each source gives it and the new baseline at each true ratio to the old one. As a "
          "difference in differences only the remainder above is left, taken here against the new file; arm "
          "against arm the whole offset is.\n")
    print("| head at depth 2 | difference in differences, baselines at " + ", ".join(f"{o:.3f}" for o in offs)
          + " | arm against arm, the same |")
    print("|---|---|---|")
    for s in h2:
        print(f"| {s}: {h2[s]:.4f} | " + ", ".join(f"{sw_did[(s, o)]:.3f}" for o in offs) + " | "
              + ", ".join(f"{sw_arm[(s, o)]:.3f}" for o in offs) + " |")
    h1t = {(o, sgn): p_shown(math.log(src["T"][1]) + sgn * res[(1, o)], head_terms(1), P, B, HEAD_LEVEL)[0]
           for o in offs for sgn in (1, -1)}
    print("\nThe head at depth 1 at T's " + f"{src['T'][1]:.4f}, probability it is shown slower with the remainder "
          "toward the new file / toward the old, at true baseline ratios " + ", ".join(f"{o:.3f}" for o in offs)
          + ": " + ", ".join(f"{h1t[(o, 1)]:.3f} / {h1t[(o, -1)]:.3f}" for o in offs) + ".")

    # ---- the guard. Under this model, an offset between the baselines that lies only in the main model's
    # forward pass, a difference in differences keeps |log(1/c + k (1 - 1/c))| of it if the old file's pass
    # carries it and |log(1/c + (1 - 1/c) / k)| if the new file's does, each with its own arm's c; k cannot
    # tell which file's pass carries it, so r is the larger of the two (remainder()).
    # With k below 1 it can only favour the new file, above 1 only the old. The head's verdicts take r on
    # that side; the two decisions (the switch and the depth-1 move) on the old file's side whatever k.
    ks = (1.000, 0.995, 0.992, 0.989)

    def spread(cc: dict, lvl: float) -> tuple[float, float]:
        """(standard error, t quantile) of a two-sided interval at `lvl` with the planning terms."""
        s_, df = HP.plan(cc, P, B)
        return s_, A.t_quantile(1 - (1 - lvl) / 2, df)

    def p_lo(mu: float, cc: dict, lvl: float, shift: float) -> float:
        """P(lower end + shift > 0)."""
        s_, tq = spread(cc, lvl)
        return IP.phi((mu + shift - tq * s_) / s_)

    def p_hi(mu: float, cc: dict, lvl: float, shift: float) -> float:
        """P(upper end + shift < 0)."""
        s_, tq = spread(cc, lvl)
        return IP.phi((-shift - tq * s_ - mu) / s_)
    sides = {"below": ks, "above": tuple(1 / k for k in ks)}
    # planning: both files share c(N), so each arm's r at a depth is the same
    g_r = {(n, k): remainder(c[n], c[n], k) for n in HEAD_DEPTHS for kk in sides.values() for k in kk}
    # the switch: old depth 2 (O) against the new setting's arm at depth d
    g_rs = {(d, k): remainder(c[2], c[d], k) for d in (1, 2, 3) for kk in sides.values() for k in kk}

    def bias(side: str, b: int, r: float) -> float:
        """The remainder really in the estimate: b of it, toward the new file below 1, the old above."""
        return b * r if side == "below" else -b * r
    # decisions: upper end moved down by r whatever the side
    g1 = {(sd, j_, b): p_hi(math.log(src["T"][1]) + bias(sd, b, g_r[(1, k)]), head_terms(1), HEAD_LEVEL,
                            -g_r[(1, k)])
          for sd, kk in sides.items() for j_, k in enumerate(kk) for b in (1, 0)}
    g2 = {(sd, j_, b): p_hi(math.log(src["T"][2]) + bias(sd, b, g_rs[(2, k)]), switch_terms(2), SWITCH_LEVEL,
                            -g_rs[(2, k)])
          for sd, kk in sides.items() for j_, k in enumerate(kk) for b in (1, 0)}
    # the depth-1 move under the verdicts' convention, k above 1: blocked only if the upper end plus r is below 1
    g1v = {j_: p_hi(math.log(src["T"][1]), head_terms(1), HEAD_LEVEL, g_r[(1, k)])
           for j_, k in enumerate(sides["above"])}
    # verdicts: faster below 1 from the lower end less r; above 1 from the lower end as estimated
    gh = {(s, n, sd, j_, b): p_lo(math.log(src[s][n]) + bias(sd, b, g_r[(n, k)]), head_terms(n), HEAD_LEVEL,
                                  -g_r[(n, k)] if sd == "below" else 0.0)
          for s in (REGISTERED + "-low", "D") for n in (2, 3) for sd, kk in sides.items()
          for j_, k in enumerate(kk) for b in (1, 0)}
    g_r.update({(n, k): remainder(c[n], c[n], k) for n in HEAD_DEPTHS for k in (0.970, 1 / 0.970)})
    gnull = {(n, k, g): p_lo(g_r[(n, k)], head_terms(n), HEAD_LEVEL, -g_r[(n, k)] if g else 0.0)
             for n in HEAD_DEPTHS for k in ks + (0.970,) for g in (1, 0)}
    # above 1: a true head of 1.000 with the whole remainder against the new file, shown slower
    gnull_up = {(n, k, g): p_hi(-g_r[(n, 1 / k)], head_terms(n), HEAD_LEVEL, g_r[(n, 1 / k)] if g else 0.0)
                for n in HEAD_DEPTHS for k in ks + (0.970,) for g in (1, 0)}
    print("\nThe guard, under this model (an offset only in the main model's forward pass). r is the larger of "
          "|log(1/c + k (1 - 1/c))| with the old arm's c and |log(1/c + (1 - 1/c) / k)| with the new arm's; "
          "with the planning step costs, at "
          "k of " + ", ".join(f"{k:.3f}" for k in ks) + ": "
          + "; ".join(f"depth {n} " + ", ".join(f"{100 * g_r[(n, k)]:.2f} %" for k in ks) for n in HEAD_DEPTHS)
          + "; the switch with the new file at depth 1 (old depth 2 against new depth 1), "
          + ", ".join(f"{100 * g_rs[(1, k)]:.2f} %" for k in ks)
          + ". Below, each figure is at |log k| equal to that at those four k, with k below 1 / above 1, and "
          "with the whole remainder in the estimate / none of it.\n")
    def four(f, sd, b):
        return ", ".join(f"{f(sd, j_, b):.3f}" for j_ in range(len(ks)))
    kn = ks + (0.970,)
    print("- a true head of 1.000 with the whole remainder in its estimate: k below 1 (k = "
          + ", ".join(f"{k:.3f}" for k in kn) + "), shown faster without the guard / with it, "
          + "; ".join(f"depth {n} " + ", ".join(f"{gnull[(n, k, 0)]:.3f}" for k in kn) + " / "
                      + ", ".join(f"{gnull[(n, k, 1)]:.3f}" for k in kn) for n in HEAD_DEPTHS)
          + "; k above 1 (|log k| the same), shown slower without the guard / with it, "
          + "; ".join(f"depth {n} " + ", ".join(f"{gnull_up[(n, k, 0)]:.3f}" for k in kn) + " / "
                      + ", ".join(f"{gnull_up[(n, k, 1)]:.3f}" for k in kn) for n in HEAD_DEPTHS) + ";")
    for s in (REGISTERED + "-low", "D"):
        for n in (2, 3):
            print(f"- {s}, the head at depth {n} shown faster: "
                  + " / ".join(four(lambda sd, j_, b, s=s, n=n: gh[(s, n, sd, j_, b)], sd, b)
                               for sd in sides for b in (1, 0)) + ";")
    print(f"- the head at depth 1 at T's {src['T'][1]:.4f} blocks the move: "
          + " / ".join(four(lambda sd, j_, b: g1[(sd, j_, b)], sd, b) for sd in sides for b in (1, 0))
          + "; with the verdicts' convention instead, above 1 and none of the remainder, it would block it with "
          "probability " + ", ".join(f"{g1v[j_]:.3f}" for j_ in range(len(ks))) + ";")
    print(f"- the switch at depth 2 at T's {src['T'][2]:.4f} shows the new file slower: "
          + " / ".join(four(lambda sd, j_, b: g2[(sd, j_, b)], sd, b) for sd in sides for b in (1, 0)) + ".")

    # ---- the known negative's text part: chance differences
    a_pairs = a_text_pairs()
    same_a, all_a = sum(x for x, _ in a_pairs), sum(y for _, y in a_pairs)
    h_same, h_all = h_text_pairs(rows, order, blocks)
    chance = 1000 * (all_a - same_a) / all_a
    print(f"\n## Text identity of two servers that should decode alike\n\nPhase A and A2, two identical servers with "
          f"the clock offsets: {', '.join(f'{x} of {y}' for x, y in a_pairs)} pairs the same, {all_a - same_a} of "
          f"{all_a} differing, about {chance:.1f} in 1,000 pairs. Phase H, the two builds' baselines at stock "
          f"clocks: {h_same} of {h_all} the same.")

    # ---- predictions
    print("\n## Predictions, as registered\n")
    r2 = D.round2
    s_keys = [k for k in scen if k.startswith(f"{REGISTERED}-")]
    words = {4: "four", 8: "eight", 10: "ten"}

    def agreed(f):
        """The outcome both of the registered source's scenarios give, else stop."""
        got = {f(k) for k in s_keys}
        if len(got) != 1:
            raise SystemExit(f"{REGISTERED}'s scenarios disagree on a registered outcome: {sorted(map(str, got))}")
        return got.pop()

    def verdict(ps: tuple[float, float]) -> str:
        return "slower" if ps[0] > 0.5 else "faster" if ps[1] > 0.5 else "not shown either way"

    def rng(n, f) -> str:
        return span(r2(min(f(k, n) for k in scen)), r2(max(f(k, n) for k in scen)))
    print(f"The outcomes registered are those of {REGISTERED}, the factors the smoke test measured on this card "
          "and file, and, for the head, of every source that bears on it; U's, from another card and file, are "
          "given beside them. Ranges are of point estimates rounded to two decimals, half up "
          "(analysis/d_report.py's round2), over all four scenarios and, for the head, T and D. The numbered "
          "list is the registration's text, word for word.\n")
    h_pc = {n: IP.h_estimate(rows, OLD[n], OLD_BASE, order, blocks, H.POS_LEVEL)["m"] for n in (1, 2)}
    hv = {n: {s: verdict(hp[s][n]) for s in src} for n in HEAD_DEPTHS}
    d_pick = agreed(lambda k: pick[k])
    d_ref = agreed(lambda k: outcome[k][1])
    u_pick = sorted({pick[k] for k in scen if k not in s_keys})
    v3 = agreed(lambda k: verdict(outcome[k][4][3]))
    ok = {k: (abs(story[k][0]) <= STORY_TOL, story[k][1] > STORY_TOL, story[k][2] > STORY_TOL) for k in story}
    if ok[REGISTERED][1:] != (True, True) or ok["U"] != (True, True, True):
        raise SystemExit("unsloth's account no longer has the outcomes prediction 7's wording states")
    if any(len(set(hv[n].values())) != 1 or hv[n]["D"] != "faster" for n in (2, 3)):
        raise SystemExit("the sources no longer agree that the head is shown faster at depths 2 and 3")
    d1 = set(hv[1].values())
    if d1 != {"slower", "not shown either way"} or hv[1]["D"] != "not shown either way":
        raise SystemExit(f"the head at depth 1 no longer has the split prediction 4 states: {hv[1]}")
    slow1 = [s for s in src if hv[1][s] == "slower"]
    p_ch = {k: outcome[k][2][d_pick] for k in s_keys}
    p3f = {k: outcome[k][4][3][1] for k in scen}
    us = [k for k in scen if k not in s_keys]
    if any(sw[k] > 0.5 for k in scen) or any(x > 0.5 for x in sw_did.values()):
        raise SystemExit("the switch no longer has the outcome prediction 8's wording states")
    preds = [
        f"1. The known negative holds: its {level(KN_LEVEL)} % interval lies within {1 - EQUIV:.2f} to "
        f"{1 + EQUIV:.2f}, and no judged prompt's two baselines differ in text. At {words[B]} blocks it "
        f"holds on rate with probability {kn_p[1.000]:.3f} if the true ratio is 1.000, {kn_p[0.995]:.3f} at 0.995 "
        f"and {kn_p[0.989]:.3f} at 0.989.",
        "2. Every new MTP arm at depths 1 to 3 is faster than the new baseline and eligible. The old arms at "
        f"depths 1 and 2 round to {r2(math.exp(h_pc[1]))} and {r2(math.exp(h_pc[2]))} over the old baseline, as "
        "in Phase H (scored on the point estimates).",
        "3. Ratios to the new baseline, point estimates rounded to two decimals: "
        + ", ".join(f"depth {n} {rng(n, lambda k, n: model[k][n][0])}" for n in MEASURED)
        + ". Depths 4 and 5 are not predicted (modelled: "
        + " and ".join(rng(n, lambda k, n: model[k][n][0]) for n in DEPTHS if n not in MEASURED) + ").",
        "4. The head, Phase H's difference in differences: at depth 1 it rounds to "
        f"{span(r2(head[1][0]), r2(head[1][-1]))}, and whether it is shown slower is not predicted: "
        f"{', '.join(slow1[:-1])} and {slow1[-1]} put it near {r2(src['T'][1])}, shown slower, and the smoke test's "
        f"own difference in differences at {sm_did[1]:.4f}, not shown either way. At depth 2 it rounds to "
        f"{span(r2(head[2][0]), r2(head[2][-1]))} and at depth 3 to {span(r2(head[3][0]), r2(head[3][-1]))}, each "
        "shown faster. At each depth the two heads' texts are the same in every pair (scored on the count).",
        f"5. Phase A's rule on the new head chooses depth {d_pick} (scored on the depth chosen; the reference is "
        f"reported, not scored). {REGISTERED} gives it with probability {min(p_ch.values()):.3f}, with depth "
        f"{d_ref} the reference; U gives depth {' or '.join(map(str, u_pick))}.",
        f"6. The post's claim {'fails' if v3 == 'faster' else 'is not settled'}: depth 3 is shown {v3} than "
        f"depth 2 (probability {min(p3f[k] for k in s_keys):.3f} in {REGISTERED}, {min(p3f[k] for k in us):.3f} "
        "in U). Depths 4 and 5 against depth 2 are not predicted.",
        f"7. unsloth's account at depth 3 {'fails' if not ok[REGISTERED][0] else 'holds'} at position 1 "
        f"({REGISTERED}: {story[REGISTERED][0]:+.3f}) and holds at positions 2 and 3 "
        f"({story[REGISTERED][1]:+.3f} and {story[REGISTERED][2]:+.3f}), scored on the shares' point estimates; "
        f"U's factors give {story['U'][0]:+.3f}, {story['U'][1]:+.3f} and {story['U'][2]:+.3f}, where it holds "
        "at all three.",
        "8. The switch does not show the new file slower (scored on the switch alone), so later phases use the "
        "new file at the depth the rule chooses. "
        "Whether the settings at depth 1 move to the new file is not predicted, since it turns on the head at "
        "depth 1 (prediction 4).",
    ]
    for x in preds:
        print(x)
    print("\nProbabilities of the head's verdicts and of the switch are in the tables above.")

    # ---- the registration's rules, word for word
    print("\n## The registration's rules, word for word\n")
    print("Each paragraph or list item is one line here and one unit of the registration, which quotes them in "
          "this order within each part.\n")
    sw_off = ", ".join(f"{sw_arm[('T', o)]:.3f}" for o in offs)
    sw_worst = max(sw_did[("T", o)] for o in offs)
    offs_txt = ", ".join(f"{o:.3f}" for o in offs)
    w = words[len(ARMS)]
    rules = {
        "rules": [
            "**Rules.** Phase H's \"Rules\" apply, with its resume, retry rounds, crash classes P, D and O and "
            "crash rule, each MTP arm tested against its own file's baseline, with these changes:",
            "- A request's server must name its own build's commit, have its own build's libraries and name its "
            "arm's file as the model it loads.",
            f"- A request unanswered within {HANG_S} s while its server lives is a hang, the same rule as Phase H's.",
            "- A prompt is left out of every comparison if any counted request for it fails Phase A's 32-token or "
            f"ending rule. A comparison needs, for each prompt kept, {words[MIN_BLOCKS]} of the {w} blocks in "
            "which both of its requests counted (for the head and the switch, all four); with more than ten of "
            f"the {P} prompts left out or short of blocks it is not judged."],
        "no verdict": [
            "No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest of the square or a "
            "retry that differs from the registered one, a prompt file whose sha256 differs from the one above, a "
            "build whose tree or libraries differ from its record, or a model file whose sha256 differs from the "
            "one above. A known negative that fails withholds less (Analysis)."],
        "analysis": [
            "**Analysis.** Rate: `predicted_n / predicted_ms` per request, as in Phase A. Tokens a step: (n - 1) "
            "/ (n - 1 - accepted) per request, as in Phase H. Each comparison is Phase H's estimator: the log "
            "ratio of two arms' requests for a prompt in one block, averaged over the blocks where both counted "
            "and then over prompts, with Phase A's prompt and block terms and Welch-Satterthwaite degrees of "
            "freedom. Families, Bonferroni within each over its comparisons, as in Phases A, H and I. No "
            "correction is made across families: each answers its own question and is read alone, and the "
            "decision reads each family for its own part, as Phase H's decision did."],
        "known negative": [
            "- **Known negative:** `baseline-pr33778-mtp1207` against `baseline-pr33778`, in two parts. Rate: per "
            f"block over prompts, as Phase A's noise floor, the {level(KN_LEVEL)} % interval must lie within "
            f"{1 - EQUIV:.2f} to {1 + EQUIV:.2f}. Text: every prompt is read, including one left out of the "
            "comparisons by the 32-token or ending rule, and a prompt is judged when both baselines counted in at "
            f"least {words[MIN_BLOCKS]} of the same blocks; its two baselines differ when their texts differ in "
            "every such block, and the part holds when no judged prompt's do. A difference between the files is "
            "deterministic under greedy decoding and would recur in every block, while a difference that comes "
            "and goes is the server's own. Phase H's two builds, at stock clocks as here, gave the same text in "
            + (f"all {h_all}" if h_same == h_all else f"{h_same} of {h_all}")
            + " baseline pairs; Phase A's two identical "
            f"servers, with the clock offsets, in {a_pairs[0][0]} of {a_pairs[0][1]} pairs and A2's in "
            f"{a_pairs[1][0]} of {a_pairs[1][1]}, a rate at which about {chance:.1f} pairs in 1,000 would differ by "
            "chance. Requiring a majority of blocks instead of all would count such chance differences that "
            "happen to cluster. Differences in some blocks only are described, beside each baseline's own "
            "agreement with itself across blocks. If the text part fails, or the known negative is not judged, "
            "the files are not shown to decode the main model alike: the head and the switch give no verdicts, "
            "and the decision is the one taken without verdicts (Decision); the comparisons within the new file "
            "(the positive control, the choice and the post's claim) are still judged. If the rate part fails "
            "alone, nothing is withheld: the head, the switch and the move of the depth-1 settings are each "
            "judged with the guard (Decision), as they are when the rate part holds; the offset is reported."],
        "positive control": [
            "- **Positive control and eligibility:** each `spec-mtpe-nN-pr33778-mtp1207` against "
            f"`baseline-pr33778-mtp1207`, {level(PC_LEVEL)} % (Bonferroni over five depths). An arm is faster "
            f"when the interval lies above 1; a depth is eligible when its lower bound is above {WORTH:.2f}."],
        "head": [
            "- **The head:** Phase H's difference in differences. At depth N, per prompt and block, the log ratio "
            "of `spec-mtpe-nN-pr33778-mtp1207` to `baseline-pr33778-mtp1207` less that of `spec-mtpe-nN-pr33778` "
            "to `baseline-pr33778`, decode rate, for N = 1, 2 and 3, "
            f"{level(HEAD_LEVEL)} % (Bonferroni over three depths), with the guard (Decision): faster, slower, or "
            "not shown either way; the interval as estimated is described. The "
            f"known negative's margin, {EQUIV * 100:.0f} %, is about the size of the effect predicted at depth 1, "
            "so a file-level offset the known negative passes could alone decide a verdict arm against arm; the "
            "difference in differences largely cancels such an offset (one confined to the main model's forward "
            "pass cancels only in part, since an MTP step also spends time drafting), and also the order in which "
            "the square runs the two files' arms. Arm against arm is described. Whether the two heads' texts are "
            "the same at each depth is described, not required: in the smoke test they were, at depths 1 to 3. "
            "If texts differ, nothing is withheld, since each arm's rate is measured on its own text, as in every "
            "phase since A; the count of differing pairs, their first differing characters and the head over the "
            "prompts whose texts were the same in every block are reported."],
        "choice": [
            "- **The choice:** Phase A's rule among the new file's depths 1 to 5. The reference is the judged "
            "depth with the highest estimate against the new baseline; another depth is near it unless its ratio "
            f"to the reference has a one-sided {level(CHOICE_ONE_SIDED)} % upper bound below {NEAR} (Phase A's "
            "one-sided 95 % with Bonferroni over the other four depths, over the others judged when fewer are), "
            "that is, unless it is shown more than 2 % slower; the chosen depth is the smallest near one. A depth "
            "not judged, or whose arm fails the crash rule, takes no part. Phase H's choice was "
            "Bonferroni-corrected over its two builds; this one is made on one file, so no such correction "
            "applies."],
        "post's claim": [
            "- **The post's claim:** `spec-mtpe-nN-pr33778-mtp1207` for N = 3, 4 and 5 against "
            f"`spec-mtpe-n2-pr33778-mtp1207`, {level(CLAIM_LEVEL)} % (Bonferroni over three): faster, slower, or "
            "not shown. The claim holds when depth 2 has the highest estimate of the five new depths and depths "
            "3, 4 and 5 are all shown slower than it; it fails when any of them is shown faster; otherwise it is "
            "not settled."],
        "switch": [
            "- **The switch:** the new file's setting (Decision) against `spec-mtpe-n2-pr33778`, Phase H's "
            "setting, as a difference in differences like the head's: the setting's arm over "
            "`baseline-pr33778-mtp1207` against `spec-mtpe-n2-pr33778` over `baseline-pr33778`, "
            f"{level(SWITCH_LEVEL)} %; the new file is shown slower when the interval, moved by the guard "
            "(Decision), lies below 1. When the "
            "setting is no speculation its arm is the new baseline, so the switch compares no speculation with the "
            "old file's depth 2. An offset between the baselines cannot come from the files, which are the same "
            "outside a layer the baselines do not run. Arm against arm, with the head at depth 2 at the smoke "
            f"test's tokens a step, {sm_tps[2]:.4f}, baselines at true ratios {offs_txt} would show the new file "
            f"slower with probability {sw_off}; as a difference in differences, with what remains of the offset "
            f"taken against the new file and before the guard, at most {sw_worst:.3f} at each of these offsets. "
            "The depth compared was "
            "chosen with this run's data, which favours the new file; the switch asks only whether it is shown "
            "slower."],
        "unsloth": [
            "**unsloth's account** is scored at depth 3, unsloth's three draft tokens, from the share of steps "
            "accepting each draft position: Phase H's reading, the unweighted mean over a depth's requests of "
            "each request's `acc per pos` line, not the server's lifetime `#acc rate/pos` line; unsloth's own "
            "figures may be pooled over steps. New against old, the account holds at position 1 if the share "
            f"moves by no more than {STORY_TOL:.2f} either way (unsloth's moved by {abs(qn[0] - qo[0]):.2f}), and "
            f"at positions 2 and 3 if each rises by more than {STORY_TOL:.2f}. Nothing is decided on it."],
        "decision": [
            "**Decision.** If no verdicts are computed, or the known negative's text part fails or it is not "
            "judged, no decision is taken: later phases keep the old file, with Phase H's setting (the #33778 "
            "build, depth 2) unless `spec-mtpe-n2-pr33778` fails the crash rule, and then without speculation "
            "until a registered rerun, and with depth 1 where they keep depth 1 unless `spec-mtpe-n1-pr33778` "
            "fails the crash rule, and then without speculation there until a registered rerun; in a run without "
            "`RUN_COMPLETE` the crash rule is read from the arm-runs that completed. The README says why. "
            "Otherwise the new file's setting is Phase A's decision on the choice: the chosen depth if it is "
            "eligible, otherwise the smallest near depth that is eligible, otherwise no speculation. Then, one "
            "rule in order, with the new setting's arm X and `spec-mtpe-n2-pr33778` O:",
            "- if X fails the crash rule: the old file at depth 2, or, if O fails it as well, the old file without "
            "speculation until a registered rerun;",
            "- otherwise, if O fails the crash rule: the new file with its setting, the switch not read;",
            "- otherwise: the new file with its setting, unless the switch shows it slower than the old file at "
            "depth 2 or is not judged; then the old file at depth 2.",
            "The guard. Under this model, an offset between the baselines that lies only in the main model's "
            "forward pass, a difference in differences cancels it only for the part of a step spent there. With "
            "k the known negative's estimate (the new baseline over the old), |log(1/c + k (1 - 1/c))| of it "
            "remains if the old file's pass carries it, c the old arm's step cost, and |log(1/c + (1 - 1/c) / k)| "
            "if the new file's does, c the new arm's. An arm's step cost is its mean tokens a step over its "
            "counted requests of kept prompts, divided by its point estimate against its own file's baseline; an "
            "arm without speculation keeps none of an offset. k cannot tell which file's pass carries an offset, "
            "so r is the larger of the two: for the head at depth N, with the two depth-N arms; for the switch, "
            "with `spec-mtpe-n2-pr33778` as the old arm and the new setting's arm as the new. Under this model "
            "the remainder can "
            "only favour the new file when k is below 1, and only the old one when k is above 1. The head's "
            "verdicts take r on that side: with k below 1 the head is shown faster only if its lower end less r "
            "is above 1, and with k above 1 it is shown slower only if its upper end plus r is below 1; its other "
            "verdicts come from the interval as estimated. The two decisions take r on the old file's side "
            "whatever k is: the switch shows the new file slower, and the head at depth 1 blocks the move of the "
            "depth-1 settings, when the interval's upper end less r is below 1. A decision moves later phases, "
            "and taking r on the remainder's side alone would let k above 1 move the depth-1 settings to a new "
            f"file truly at {src['T'][1]:.4f} at depth 1 with probability {1 - g1v[len(ks) - 1]:.3f} at k of "
            f"1/{ks[-1]:.3f} with none of the offset in the main model's pass. This "
            "holds whether the known negative's rate part passes or fails. With the planning step costs r is "
            f"{100 * g_r[(1, 0.995)]:.2f} % at depth 1, {100 * g_r[(2, 0.995)]:.2f} % at depth 2 and "
            f"{100 * g_r[(3, 0.995)]:.2f} % at depth 3 for k of 0.995, and {100 * g_r[(1, 0.989)]:.2f} %, "
            f"{100 * g_r[(2, 0.989)]:.2f} % and {100 * g_r[(3, 0.989)]:.2f} % for 0.989.",
            "Requests of 65,536 tokens or more keep Phase G's depth 1, and phases with thinking off or requests "
            "in flight keep depth 1, as Phase E decided. They move to the new file only if the later phases' "
            "setting is on the new file, the head at depth 1 is judged and not shown slower with the guard, as "
            "the guard paragraph defines for the move, and "
            "`spec-mtpe-n1-pr33778-mtp1207` does not fail the crash rule. Otherwise they "
            "stay on the old file at depth 1, unless `spec-mtpe-n1-pr33778` fails the crash rule; then they run "
            "without speculation until a registered rerun, even if the new file's depth 1 passed: the head at "
            "depth 1 is then not judged, and the move needs it. Both files are kept on disk. The README says which "
            "file each setting runs on and why. The setting applies to one request at a time, with thinking on, "
            "on prompts below 65,536 tokens, on the #33778 build, measured at stock clocks."],
        "next": [
            "**What the outcome changes next.** Phase I's registration will be revised, before any Phase I data "
            "and in a commit of its own, to run on the file chosen here; if this phase's setting is depth 3 or "
            "more, Phase I's depth-2 arm becomes that depth. Phase I's load pilot, "
            "`results/pilot/iload_20261210_001039`, ran on the old file and its control passed; no Phase I run "
            "has taken place. Phases J and K, drafted and not merged, will use the file chosen here."],
        "predictions": preds,
        "may fail": [
            f"Prediction 1 may fail: in the smoke test the new baseline ran at {sm_base:.4f} of the old one's rate, "
            "for a reason not known. Prediction 5 may fail: in S depth 3 is the fastest by about 2 %, so depth 2 "
            "is chosen only because it is not shown more than 2 % slower, at "
            f"{NEAR * math.exp(-off[(2, 3)]):.4f} the estimate below which it would be; U puts depth 3 well clear, "
            f"and in the smoke test the new head's depth 3 ran at {sm_32:.3f} of its depth 2's rate, against "
            f"{m32[REGISTERED + '-low']:.3f} in S. If this run's depth 3 over depth 2 is like the smoke test's, "
            "prediction 5 fails. Under the guard's model, with |log k| equal to that at "
            + ", ".join(f"{k:.3f}" for k in ks) + ", k below 1 and none of the offset in the main model's pass "
            "(where the guard costs most): with the head at depth 2 at the smoke test's tokens a step, "
            f"{sm_tps[2]:.4f}, the switch shows the new file slower with probability "
            + four(lambda sd, j_, b: g2[(sd, j_, b)], "below", 0) + ", where arm against arm it would be "
            f"{sw_off} at {offs_txt}; depth 2 and depth 3 are shown faster (prediction 4) with probability "
            + four(lambda sd, j_, b: gh[(REGISTERED + "-low", 2, sd, j_, b)], "below", 0) + " and "
            + four(lambda sd, j_, b: gh[(REGISTERED + "-low", 3, sd, j_, b)], "below", 0) + f" in {REGISTERED}, "
            "and " + four(lambda sd, j_, b: gh[("D", 2, sd, j_, b)], "below", 0) + " and "
            + four(lambda sd, j_, b: gh[("D", 3, sd, j_, b)], "below", 0) + " at the smoke test's difference in "
            f"differences; with the head at depth 1 at {src['T'][1]:.4f}, the depth-1 settings stay on the old "
            "file with probability " + four(lambda sd, j_, b: g1[(sd, j_, b)], "below", 0) + ". With k above 1 "
            "and none of the offset in the pass, the depth-1 settings stay on the old file with probability "
            + four(lambda sd, j_, b: g1[(sd, j_, b)], "above", 0) + " and the switch shows the new file slower "
            "with probability " + four(lambda sd, j_, b: g2[(sd, j_, b)], "above", 0) + "; with the whole of it "
            "in the pass, against the new file, " + four(lambda sd, j_, b: g1[(sd, j_, b)], "above", 1) + " and "
            + four(lambda sd, j_, b: g2[(sd, j_, b)], "above", 1) + ". A true head of 1.000 "
            "with the whole remainder in its estimate is shown faster with probability "
            + ", ".join(f"{gnull[(n, ks[-1], 1)]:.3f}" for n in HEAD_DEPTHS) + " at depths 1 to 3 with the guard, "
            "against " + ", ".join(f"{gnull[(n, ks[-1], 0)]:.3f}" for n in HEAD_DEPTHS) + " without it at k of "
            f"{ks[-1]:.3f}; with k at 1/{ks[-1]:.3f} it is shown slower with probability "
            + ", ".join(f"{gnull_up[(n, ks[-1], 1)]:.3f}" for n in HEAD_DEPTHS) + " with the guard and "
            + ", ".join(f"{gnull_up[(n, ks[-1], 0)]:.3f}" for n in HEAD_DEPTHS) + " without it. Predictions 4 and "
            "7 rest on two smoke-test "
            "prompts."],
        "scoring": [
            "Scoring. Prediction 2's old arms, prediction 4's texts and prediction 7 rest on figures outside the "
            "families: they are scored on their stated point estimates or counts, and are not scored only when an "
            "arm they involve fails the crash rule or the run gives no verdicts. Every other prediction is not "
            "scored when a comparison it uses is not judged or gives no verdict, or when it involves an arm that "
            "fails the crash rule, with one exception: in a run without verdicts prediction 1 alone is scored, on "
            "the known negative's interval and texts, when the known negative was judged and the run's prompt "
            "file, build and new file are the registered ones."],
    }
    for name, units in rules.items():
        print(f"### {name}\n\n" + "\n".join(units) + "\n")

    # ---- the precision sentence the registration quotes
    print("## Precision, as registered\n")
    hw = lambda c, lvl: HP.pct(HP.half_width(c, P, B, lvl))  # noqa: E731
    md = lambda c, lvl: HP.pct(HP.mde(c, P, B, lvl))  # noqa: E731
    pcs = [hw(pc(n), PC_LEVEL) for n in DEPTHS]
    if pcs[3] != pcs[4]:
        raise SystemExit("depths 4 and 5 no longer share the positive control's half-width")
    cls = [hw(pair(2, n), CLAIM_LEVEL) for n in CLAIM_DEPTHS]
    if cls[1] != cls[2]:
        raise SystemExit("depths 4 and 5 no longer share the post's claim's half-width")
    prec = (f"At {words[B]} blocks: the known negative's {level(KN_LEVEL)} % half-width is "
          f"{HP.pct(HP.blocks_only_half_width(terms['K'], P, B, KN_LEVEL))}; the positive control's "
          f"{level(PC_LEVEL)} % half-widths are {pcs[0]}, {pcs[1]} and {pcs[2]} at depths 1 to 3, and {pcs[3]} at "
          f"depths 4 and 5; the head's {level(HEAD_LEVEL)} % half-widths, as a difference in differences, are "
          + ", ".join(hw(head_terms(n), HEAD_LEVEL) for n in (1, 2)) + f" and {hw(head_terms(3), HEAD_LEVEL)} at "
          f"depths 1 to 3 ({hw(added(terms['E2'], terms['K']), HEAD_LEVEL)} at depth 3 with the lower stand-in), "
          "detecting effects of " + ", ".join(md(head_terms(n), HEAD_LEVEL) for n in (1, 2))
          + f" and {md(head_terms(3), HEAD_LEVEL)} with probability {HP.POWER:.2f}, against "
          + ", ".join(hw(arm_terms(n), HEAD_LEVEL) for n in (1, 2)) + f" and {hw(arm_terms(3), HEAD_LEVEL)} arm "
          f"against arm; the switch's {level(SWITCH_LEVEL)} % half-width, as a difference in differences, is "
          f"{hw(switch_terms(2), SWITCH_LEVEL)} at depth 2 and {hw(switch_terms(3), SWITCH_LEVEL)} at depth 3; the "
          f"post's claim's {level(CLAIM_LEVEL)} % half-widths are {cls[0]} at depth 3 and {cls[1]} at depths 4 and "
          f"5. A depth is shown more than 2 % slower than the reference when its estimate is below about "
          f"{NEAR * math.exp(-off[(1, 2)]):.4f} (depth 1 against 2), {NEAR * math.exp(-off[(2, 3)]):.4f} (depth 2 "
          f"against 3) and {NEAR * math.exp(-off[(3, 4)]):.4f} (depth 3 against 4, and depth 4 against 5).")
    print(prec)
    if f"{off[(3, 4)]:.6f}" != f"{off[(4, 5)]:.6f}":
        raise SystemExit("depth 4 against 5 no longer shares depth 3 against 4's threshold")
    return section(rules, prec)


if __name__ == "__main__":
    sys.exit(main())
