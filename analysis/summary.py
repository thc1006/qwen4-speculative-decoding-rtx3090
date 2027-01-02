""""What to run": the settings the phases point to, each with its measured figure, and the command line that turns
MTP on (docs/settings.md); the words the documents' sections use (docs/findings.md); and, for the front page,
a shorter "What to run" with the same command (front). Every figure is read from a committed report or from a
run's records; the script stops when one no longer fits its sentence.

    python3 analysis/summary.py      prints the block and the words
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "analysis"
sys.path.insert(0, str(A))

import disclosures as DS  # noqa: E402
import j_results  # noqa: E402
import m_results  # noqa: E402
import q_results  # noqa: E402
import r_results  # noqa: E402
from k_results import para  # noqa: E402
import layout as LY  # noqa: E402
import s_results as SR  # noqa: E402

need = DS.need
Q_RUN = "q1_20261224_162816"
R_RUN = "r1_20261227_091754"
REPORTS = {
    "b": "b_report_b_20261205_191636.md",
    "d1": "d_report_d1_20261206_191559.md",
    "d2": "d_report_d2_20261206_230950.md",
    "e": "d_report_e1_20261207_065552.md",
    "g": "g_predictions_output.md",
    "j": "j_report_j1_20261213_055404.md",
    "k": "k_report_k1_20261214_155230.md",
    "l2": "l2_report_l2_20261205_012903.md",
    "m": "m_report_m1_20261210_164550.md",
    "p": "p_report_p1_20261218_092059.md",
    "q": f"q_report_{Q_RUN}.md",
    "r": f"r_report_{R_RUN}.md",
}
HEAD = "# What to run"


def report(key: str) -> str:
    return (A / REPORTS[key]).read_text(encoding="utf-8")


def one(key: str, pattern: str) -> tuple:
    found = re.findall(pattern, report(key), re.M)
    need(len(found) == 1, f"{REPORTS[key]}: {len(found)} lines, not one, match {pattern!r}")
    return found[0] if isinstance(found[0], tuple) else (found[0],)


def rates() -> dict:
    """Phase Q's arms with no speculation and depth 2 with greedy drafts, at the first seed: all the tokens of
    an arm's responses over all their decode time, tok/s."""
    total: dict = {}
    for f in sorted((ROOT / "results" / Q_RUN / "sq1").glob("*__rep*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        for row in rec["rows"]:
            t = total.setdefault(rec["arm"], [0, 0.0])
            t[0] += row["timings"]["predicted_n"]
            t[1] += row["timings"]["predicted_ms"]
    base, mtp = "baseline-u4897f07-mtp1207-t1", "spec-mtpe-n2-u4897f07-mtp1207-t1"
    need(base in total and mtp in total, "Phase Q's records lack an arm")
    return {k: 1000 * total[a][0] / total[a][1] for k, a in (("base", base), ("mtp", mtp))}


def peak(run: str) -> int:
    """The most memory the card held in any telemetry sample of a run, MiB."""
    lines = (ROOT / "results" / run / "telemetry.csv").read_text(encoding="utf-8").splitlines()
    need(lines[0].split(", ")[2] == "memory.used [MiB]", f"{run}'s telemetry has not memory third")
    return max(int(x.split(", ")[2].split()[0]) for x in lines[1:] if x.count(", ") >= 9)


def h_lengths() -> tuple:
    """Phase H's prompts, in tokens: the shortest, the median and the longest."""
    seen: dict = {}
    for f in sorted((ROOT / "results" / "h1_20261209_021336").rglob("*__rep*.json")):
        for row in json.loads(f.read_text(encoding="utf-8"))["rows"]:
            seen.setdefault(row["tag"], set()).add(row["prompt_n"])
    need(len(seen) == 100 and all(len(v) == 1 for v in seen.values()), "Phase H's prompts are not 100 of one length each")
    lengths = [v.pop() for v in seen.values()]
    return min(lengths), int(statistics.median(lengths)), max(lengths)


def alike() -> tuple:
    """At two and four in flight, the prompts, of 100, whose response was the one-at-a-time text in every block."""
    found = re.findall(r"^- \S+-c[24]: the same text in every block and as \S+'s in (\d+) of 100 prompts$", report("p"),
                       re.M)
    need(len(found) == 4, "Phase P's report has not four arms' text against one in flight")
    return min(map(int, found)), max(map(int, found))


def weights() -> tuple:
    """The Hugging Face revisions of the old and the new MTP layer, from the record that compared their files."""
    rec = json.loads((ROOT / "docs" / "weights" / "UD-IQ4_XS-mtp1207.mtp_verify.json").read_text(encoding="utf-8"))
    need(rec["built_sha256"] == rec["new_oid"] != rec["old_oid"] and rec["record_checks"]["shard2_oid_same_at_both_revisions"],
         "the weights record does not show the new first file, and the same second one")
    return rec["old_rev"][:8], rec["new_rev"][:8]


def memory_clocks(run: str) -> set:
    """The card's memory clock, MHz, in each snapshot a llama-bench run took before an invocation."""
    return {int(line.split(", ")[4].split()[0]) for f in sorted((ROOT / "results" / run).glob("*.pre"))
            for line in f.read_text(encoding="utf-8").splitlines() if line.startswith("gpu ")}


def replay_binaries() -> set:
    """The llama-server binaries of the replay's four slices of 2026-12-08."""
    out = set()
    for f in sorted((ROOT / "results" / "diag").glob("xid_replay_20261208_*_off*/instances.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            out |= {a for a in json.loads(line).get("argv", []) if a.endswith("/llama-server")}
    return out


def argvs(run: str) -> list:
    """The server's arguments in each arm's first record of a run's square."""
    files = sorted((ROOT / "results" / run / "sq1").glob("*__rep0.json"))
    need(files, f"{run} has no records")
    return [json.loads(f.read_text(encoding="utf-8"))["argv"] for f in files]


def builds_and_clocks() -> None:
    """The block says which build and clocks its phases ran; hold that to what their records say."""
    by = DS.server_builds()
    q = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((ROOT / "results" / Q_RUN / "sq1").glob("*__rep*.json"))]
    replay = replay_binaries()
    need(replay and all(b.endswith("/qwen4-speculative-decoding-rtx3090/llama.cpp/build/bin/llama-server")
                        for b in replay), "the replay ran another build")
    need(all(by[p] == {"base"} for p in ("D1", "D2", "E")) and all(by[p] == {"pr33778"} for p in ("J", "K", "M"))
         and by["P"] == {"4897f0762"} and q
         and all("/4897f076/" in next(a for a in r["argv"] if a.endswith("/llama-server")) for r in q),
         "a phase the summary names ran another build")
    r = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((ROOT / "results" / R_RUN / "sq1").glob("*__rep*.json"))]
    need(r and all("/4897f076/" in next(a for a in x["argv"] if a.endswith("/llama-server")) for x in r),
         "a phase the summary names ran another build")
    need(all(by[p] == {"4897f0762"} and p in DS.offsets_read_zeroed() for p in ("S", "V")),
         "Phase S or V ran another build or other clocks")
    for run in ("b_20261205_191636", "l2_20261205_012903"):
        rows = [json.loads(x) for f in sorted((ROOT / "results" / run).glob("*.jsonl"))
                for x in f.read_text(encoding="utf-8").splitlines() if x.startswith("{")]
        need({r.get("build_commit") for r in rows} == {"a274a3948"}, f"{run} ran another build")
    offsets = {"graphics_clock_offset=100", "memory_transfer_rate_offset=800"}
    zero = {"graphics_clock_offset=0", "memory_transfer_rate_offset=0"}
    state = lambda run, name: set((ROOT / "results" / run / name).read_text(encoding="utf-8").split())
    need({"D", "E"} <= set(DS.offsets_recorded()) and offsets <= state("b_20261205_191636", "gpu_state.txt")
         and {"J", "K", "M", "P"} <= set(DS.offsets_read_zeroed())
         and zero <= state(Q_RUN, "gpu_state_zeroed.txt") & state(Q_RUN, "gpu_state_after.txt")
         and zero <= state(R_RUN, "gpu_state_zeroed.txt") & state(R_RUN, "gpu_state_after.txt"),
         "a phase the summary names ran at other clocks")
    # L2 kept no gpu_state.txt; its snapshots read the memory 400 MHz above stock, as the +800 MT/s offset sets it
    clocks = memory_clocks("l2_20261205_012903")
    need(clocks & {9901, 10151} and not clocks & {9501, 9751}, "Phase L2 ran at another memory clock")


def facts() -> dict:
    builds_and_clocks()
    f: dict = {}
    q = q_results.facts(report("q"))
    f["q2"] = q["g"]["depth 2, greedy"][0]
    f["m2"] = m_results.facts(report("m"))["by"][("positive control", (2,))]["ratio"]
    long = {r["level"]: r["ratio"] for r in j_results.facts(report("j"))["rows"]
            if r["comparison"].startswith("spec-mtpe-n2-pr33778-mtp1207 against baseline-pr33778-mtp1207")}
    need(sorted(long) == ["113,664", "65,536"], "Phase J's depth 2 rows are not the two levels")
    f["j"] = (long["65,536"], long["113,664"])
    f["rates"] = rates()
    f["revs"] = weights()
    f["even"] = tuple(round(v[2], -1) for _, v in sorted(DS.end_to_end().items()))
    f["lengths"], f["alike"] = h_lengths(), alike()
    flight = max((peak(R_RUN), "R"), (peak(DS.V_RUN), "V"))
    f["peak"] = (peak(Q_RUN), peak("j1_20261213_055404"), flight[0])
    f["peak_flight"] = flight[1]
    rr = report("r")
    need(all("--no-cache-prompt" in argv for run in (Q_RUN, R_RUN, DS.S_RUN, DS.V_RUN) for argv in argvs(run)),
         "a run had the prompt cache on")
    need(rr.count("- setting: new file, depth 2 (decided)") == 3,
         "Phase R did not decide depth 2 on the new file at all three conditions")
    need(all(v[4] == "shown more than 2 % slower" for head in ("### Family C", "### Family D")
             for v in r_results.family(rr, head).values()), "a file at depth 1 was not shown slower than depth 2")
    f["r"] = tuple(one("r", rf"^\| {c} \| new file, depth 2 over no speculation \| ([0-9.]+) \|")[0]
                   for c in ("off", "c2", "c4"))
    cut = [float(x) for x in re.findall(r"^\| spec-mtpe-n[248]-p(?:30|75) \| spec-mtpe-n1 \| \d+ \| ([0-9.]+) \|",
                                        report("e"), re.M)]
    need(len(cut) == 6 and max(cut) < 1, "Phase E's six truncated arms are not all slower than depth 1")
    f["cut"] = (round(100 * (1 - max(cut))), round(100 * (1 - min(cut))))
    # SR.facts() stops unless depth 2 is borne out with one request at a time and in flight is not decided
    st = SR.facts()["table"]
    f["s"] = tuple(st[c, "depth 2 over no speculation"][0] for c in ("on", "off"))
    # Phase V: depth 2 borne out with thinking on and chosen with it off, two and four requests in flight
    DS.v_decisions()
    vt = SR.family((A / f"v_report_{DS.V_RUN}.md").read_text(encoding="utf-8"), "### Family E")
    f["v"] = tuple(vt[c, "depth 2 over no speculation"][0] for c in ("c2", "c4", "c2-off", "c4-off"))
    vl = SR.family((A / f"v_report_{DS.V_RUN}.md").read_text(encoding="utf-8"), "### Family L")
    need(all(vl[c, "depth 1 over depth 2"][3] == SR.SLOWER for c in ("c2-off", "c4-off")),
         "depth 1 with thinking off in flight was not shown slower than depth 2")
    f["drafted"] = {a: int(one("d1", rf"^\| {a} \| (\d+) \| \d+ \| [0-9.]+ \| \d+ \|")[0])
                    for a in ("ngram-mod-n24", "ngram-map-k4v-m8")}
    need(max(f["drafted"].values()) < 2000, "an n-gram arm drafted 2,000 tokens or more")
    f["other"] = {a: one("d1", rf"^\| {a} \| baseline, baseline-b \| \d+ \| ([0-9.]+) \|")[0]
                  for a in ("spec-mtpe-n7", "spec-mtpe-n8", "ngram-cache", "spec-ext-n4")}
    f["kv"] = {t: one("b", rf"^\| {t} \| 131072 \| tg128 \| \d+ \| ([0-9.]+) \|")[0] for t in ("f16", "q8_0")}
    f["table"] = one("l2", r"^- P3, read_lzmoff tg128 >= mmap_lzmoff: ([0-9.]+) against ([0-9.]+) -> holds")
    f["default_load"] = one("l2", r"^\| mmap_lzmon \| \d+ \| ([0-9.]+) \|")[0]
    cap = one("k", r"^\| depth 2 at 350 W against 420 W \| ([0-9.]+) \[[^\]]*\] \| not shown \| ([0-9.]+) \[")
    f["cap"] = cap
    # the session that replayed the same prompts both ways
    f["crash"] = (one("g", r"^\| 20261208 \| default \| as booted \| ([0-9,]+) \| (\d+) \|"),
                  one("g", r"^\| 20261208 \| default \| 0, 0 \| ([0-9,]+) \| (\d+) \|"))
    need(f["crash"][1][1] == "0", "the stock-clock replay has a crash")
    return f


# the command line that turns MTP on, Phase Q's own arguments at depth 2
COMMAND = "\n".join([
    "```sh",
    "llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \\",
    "  -ngl 999 -c 16384 -fa on -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 \\",
    "  --jinja --load-mode none -ot per_layer_token_embd=CPU --parallel 1 -t 8 -tb 8 \\",
    "  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1",
    "```"])


def front(f: dict) -> str:
    """The front page's "What to run": the settings the phases at stock clocks point to, and no figure of a phase
    run overclocked. docs/settings.md holds the rest."""
    long_ = "-ctk f16 -ctv f16 -c 114688"
    rows = [
        ("one request at a time, thinking on", "as above", "M, Q, S"),
        ("thinking off, temperature 0", "as above", "R, S"),
        ("two or four requests in flight, temperature 0",
         "`--parallel 2 -c 32768` or `--parallel 4 -c 65536`", "R, V"),
        ("prompts of 65,536 tokens or more", f"`{long_}`; short responses finish sooner without MTP (see above)",
         "J"),
        ("power limit", "420 W, or 350 W for less energy per token", "K"),
    ]
    return "\n\n".join([
        "## What to run",
        para("One RTX 3090 at stock clocks, upstream llama.cpp 4897f0762, and unsloth's UD-IQ4_XS of",
             f"Qwen4-35B-A3B at Hugging Face revision `{f['revs'][1]}`, both files. The first holds Qwen's MTP",
             f"layer of 2026-12-07; revision `{f['revs'][0]}` has files of the same names with the older layer.",
             "This command serves one request at a time, with Phase Q's model and draft settings. llama.cpp's",
             "default draft depth is 3, so it sets 2:"),
        COMMAND,
        para("`--load-mode none` copies the model's per-layer n-gram table into memory, about 12 GiB of RAM. The",
             "command sets no temperature, so a request that sets none is sampled at the model file's defaults. Q's",
             "servers also ran with the prompt cache off (`--no-cache-prompt -cram 0`), which the command does not",
             "pass."),
        "\n".join(["| case | setting | phase |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]),
        para(f"The card held at most {f['peak'][0]:,} of its 24,123 MiB at a context of 16,384 (Q),",
             f"{f['peak'][1]:,} at 114,688 (J) and {f['peak'][2]:,} with four requests in flight at 65,536",
             f"({f['peak_flight']}). M, J and K ran on a274a3948 with",
             "[#33778](https://github.com/ggml-org/llama.cpp/pull/33778), Q, R, S and V on 4897f0762. S and V tested",
             "depth 2 on prompts not used to choose it: it held with one request at a time (S) and, with thinking on,",
             "with two and four in flight (V); with thinking off in flight, V's prompts chose it.",
             "[The full table](docs/settings.md) has the other settings, some tried only with the card overclocked."),
    ])


def texts() -> dict:
    f = facts()
    q2, m2, (j65, j113), (t, two, four), (s_on, s_off) = f["q2"], f["m2"], f["j"], f["r"], f["s"]
    mmap, read = f["default_load"], f["table"][0]
    v_on, v_off = f["v"][:2], f["v"][2:]
    need(float(q2) > 1.3 and float(m2) > 1.3 and float(read) > float(mmap), "a figure turned the sentence over")
    both = f"{float(j65):.2f}" == f"{float(j113):.2f}"
    (n, crashed), (z, _) = f["crash"]
    rows = [
        ("speculation", "MTP, draft depth 2, greedy drafts, thinking on",
         (f"{float(q2):.2f} times the decode rate without speculation, both at the file's default sampling (Q) "
          "and with greedy decoding (M)" if f"{float(q2):.2f}" == f"{float(m2):.2f}" else
          f"{float(q2):.2f} times the decode rate without speculation at the file's default sampling (Q) and "
          f"{float(m2):.2f} with greedy decoding (M)")
         + f", each a mean over prompts; {float(s_on):.2f} on 100 prompts not used to choose the depth (S)"
         ". In Q, over all the tokens at the first seed: "
         f"{f['rates']['base']:.0f} tok/s without MTP and {f['rates']['mtp']:.0f} with, "
         f"{f['rates']['mtp'] / f['rates']['base']:.2f} times"),
        ("prompts of 65,536 tokens or more", "the same depth, with `-ctk f16 -ctv f16 -c 114688`",
         (f"decoding {float(j65):.2f} times as fast at both 65,536 and 113,664 tokens" if both else
          f"decoding {float(j65):.2f} and {float(j113):.2f} times as fast at 65,536 and 113,664 tokens")
         + " (J). In J, MTP made the prompt take longer, so end to end a request would gain only on a long "
         "response, below"),
        ("thinking off, temperature 0", "the same depth",
         f"{float(t):.2f} times as fast as without speculation (R), and {float(s_off):.2f} on prompts not used to "
         "choose the depth (S)"),
        ("two or four requests in flight, temperature 0",
         "the same depth, with `--parallel 2 -c 32768` or `--parallel 4 -c 65536`",
         f"with thinking on, the full server {float(two):.2f} and {float(four):.2f} times as fast as without "
         f"speculation (R), and {float(v_on[0]):.2f} and {float(v_on[1]):.2f} on prompts not used to choose the depth "
         f"(V); with it off, {float(v_off[0]):.2f} and {float(v_off[1]):.2f}, on prompts that chose it (V)"),
        ("truncated drafts", "leave `--spec-draft-p-min` at 0",
         f"every truncated setting {f['cut'][0]} to {f['cut'][1]} % slower than depth 1 (E)"),
        ("other speculation", "none (tried on MT-Bench's first turns only)",
         f"`ngram-cache` {float(f['other']['ngram-cache']):.2f} times as fast as no speculation; a Qwen3.5-0.8B draft model "
         f"{float(f['other']['spec-ext-n4']):.2f}; MTP at depth 7, "
         f"{float(f['other']['spec-mtpe-n7']):.2f}, and at depth 8, {float(f['other']['spec-mtpe-n8']):.2f}; "
         "`ngram-mod` and "
         "`ngram-map-k4v` drafted almost nothing (D); repetitive text such as code editing was not tried"),
        ("n-gram table", "`--load-mode none`, about 12 GiB of RAM",
         f"tg128 {read} tok/s against {mmap} with the default on-demand reads (L2, llama-bench)"),
        ("K/V type at long context", "f16",
         f"at 131,072 tokens, f16 kept {float(f['kv']['f16']):.2f} of its empty-cache rate, q8_0 "
         f"{float(f['kv']['q8_0']):.2f} (B, on a274a3948, before #33682 changed q8_0's decode; not compared on "
         "4897f0762)"),
        ("power limit", "420 W, or 350 W",
         f"depth 2 at 350 W: {float(f['cap'][0]):.3f} of its rate at 420 W, {float(f['cap'][1]):.2f} of its "
         "energy per token, the board's reading alone (K)"),
        ("clocks", "stock",
         "in a diagnostic replay of prompt processing alone, on a274a3948 without speculation (synthetic "
         "prompts and seven of "
         f"MT-Bench's), {crashed} of {n} requests crashed with +100 MHz and +800 MT/s, none of {z} with both "
         "offsets at 0 ([crashes](#the-crashes))"),
    ]
    table = "\n".join(["| choice | setting | measured |", "|---|---|---|"]
                      + [f"| {a} | {b} | {c} |" for a, b, c in rows])
    words = "\n\n".join([
        para("**Shown** means the phase's registered test passed; **not shown** does not mean equal. An arm is one",
             "setting, a block is one pass of every setting over the prompts, and an arm-run is one setting in one",
             "block. **Tokens a step** is the mean number of tokens each verification step adds."),
        para(f"Most depth choices after Phase A rest on Phase H's 100 prompts, {f['lengths'][0]} to",
             f"{f['lengths'][2]} tokens long (median {f['lengths'][1]}); Phase J's are long documents."),
    ])
    return LY.place({"docs/settings.md, what to run": "\n\n".join([
        HEAD,
        para("One RTX 3090 at stock clocks, upstream llama.cpp 4897f0762, and unsloth's UD-IQ4_XS of",
             f"Qwen4-35B-A3B at Hugging Face revision `{f['revs'][1]}`, both files. Its first file holds Qwen's MTP",
             f"layer of 2026-12-07; revision `{f['revs'][0]}` has files of the same names with the older layer",
             "([hashes](#host-build-and-weights))."),
        para("These arguments, from Phase Q's own command lines, start a server for one request at a time with MTP at",
             "the depth chosen. llama.cpp's default draft depth is 3, so `--spec-draft-n-max 2` is needed:"),
        COMMAND,
        para(f"The card held at most {f['peak'][0]:,} of its 24,123 MiB in Q's run (context 16,384), and",
             f"{f['peak'][1]:,} in J's (context 114,688, f16); in {f['peak_flight']}'s, with four requests in flight",
             f"and a context of 65,536, {f['peak'][2]:,}. Letters in brackets name the phase a figure comes",
             "from. Not every phase ran this build or these clocks: B, D, E and L2 ran on a274a3948 with the card",
             "overclocked, so their tok/s do not compare with Q's; J, K and M ran on a274a3948 with #33778, at stock",
             "clocks."),
        table,
        para("On prompts of 65,536 tokens or more, with no prompt reused, a request would come out ahead end to end only",
             f"with a response of about {f['even'][0]:,.0f} tokens or more at 65,536, or {f['even'][1]:,.0f} or more at",
             "113,664 (computed, not run); at `-c 114688` a prompt of 113,664 tokens leaves room for 1,024. J's",
             "build lacks #33702, which 4897f0762 holds. Its description says that before the change prompt",
             "processing was 9 to 10 % slower with MTP than without, and that the change narrowed the gap. This",
             "was not measured again ([limits](#what-these-results-do-not-cover))."),
        para("With thinking off one request at a time, and with thinking on with two or four in flight, depth 1",
             "with either MTP layer was shown more than 2 % slower than the new layer at depth 2 (R). With thinking",
             "off in flight, depth 1 with the new layer was also shown more than 2 % slower than depth 2 (V). With",
             "thinking on and two or four in flight, with or without",
             f"MTP, only {f['alike'][0]} to {f['alike'][1]} of 100 prompts got the same response in every block as",
             "they got one at a time (P)."),
        para("R's figures are for temperature 0, prompts of Phase H's kind and responses of up to 2,048 tokens, and",
             "S's and V's for the same on other prompts from the same sources.",
             "Numbers in flight other than one, two and four were not measured, and nothing is recommended for them.",
             "The command sets no temperature, so the server samples at the file's default unless a request sets",
             "`temperature` to 0. The runs of Q, R, S and V also passed `--no-cache-prompt -cram 0`, so their figures",
             "are with the prompt cache off."),
    ]), "docs/findings.md, the words used": words})


if __name__ == "__main__":
    for name, block in texts().items():
        print(f"<!-- {name} -->\n{block}\n")
