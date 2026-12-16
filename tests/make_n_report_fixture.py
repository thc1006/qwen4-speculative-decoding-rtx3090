"""Write tests/fixtures/n_report_run, n_report_patches.json and n_report_synthetic.md.

    python3 tests/make_n_report_fixture.py

The fixture is a square the runner wrote against the fake build's server (tests.test_phase_n's NRunKit: the
six arms, six blocks, the first two prompts), its rates rewritten as tests.test_n_report's verdict test
rewrites them (each Qwen4 arm 1.1 times Qwen3.6's, MTP twice the baseline, a spread by block), with a grade for
every counted request; n_report_patches.json holds what the kit's run is not of the registered one; and
n_report_synthetic.md is analysis/n_report.py's report of it under those patches. tests.test_n_report holds
the report to it byte for byte, in its own process and under other hash seeds. Run it again only when the
report's output is meant to change, and read the difference before committing it.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tests.test_n_report as T  # noqa: E402
import tests.test_phase_n as TN  # noqa: E402


PLACEHOLDER = "/fixture"
# a kit's root: tests.test_phase_g's scratch(), tempfile.mkdtemp(prefix="qwen4-replay-test-") under TMPDIR
SCRATCH_ROOT = re.compile(r"/[^\"\s]*?/qwen4-replay-test-[A-Za-z0-9_]+")


def placeholder(text: str) -> str:
    return SCRATCH_ROOT.sub(PLACEHOLDER, text)


def main() -> int:
    kit = TN.NRunKit()
    if kit.proc.returncode != 0:
        print(kit.proc.stderr[-2000:], file=sys.stderr)
        return 1
    d = kit.copy()
    idx = {t: i for i, t in enumerate(kit.tags)}
    T.rewrite_rates(d, lambda a, b, t: (1 / 1.1 if T.NR.MODEL[a] == "qwen4" else 1.0)
                    * (0.5 if T.NR.DEPTH[a] else 1.0) * (1 + 0.002 * (((b * 3 + idx[t] + T.IDX[a]) % 5) - 2)))
    graded = []
    for f in sorted((d / "sq1").glob("*__rep*.json")):
        r = json.loads(f.read_text())
        for row in r["rows"]:
            graded.append({"dir": "sq1", "arm": r["arm"], "block": r["repeat"], "tag": row["tag"],
                           "attempt": row["attempt"], "kind": "gsm8k", "strict": True, "lenient": False,
                           "tail": (row.get("content") or "")[-200:], "content_sha256": T.NR.content_sha256(row)})
    (d / T.NR.GRADES).write_text(json.dumps({"run": d.name, "graded": graded}, indent=1, sort_keys=True) + "\n")
    # kept small: the runner's summary of every record, which the report does not read, and the server logs,
    # which only the acceptance by draft position reads (the fake server writes no `acc per pos` lines)
    (d / "sq1" / "all_results.json").unlink()
    shutil.rmtree(d / "sq1" / "server_logs")
    # no host name in a committed file: the manifest's, which the report does not read
    f = d / "sq1" / "manifest.json"
    man = json.loads(f.read_text())
    man["host"] = "the test host"
    f.write_text(json.dumps(man, indent=2) + "\n")
    patches = {"reg": {k: list(v) for k, v in kit.reg.items()}, "argv": kit.argv, "cpus": sorted(kit.cpus),
               "client_cpus": kit.man["client_cpus"], "build": kit.k.nbuild, "rec_sha": kit.k.nrec_sha,
               "tags": list(kit.tags), "runner_sha256": kit.man["runner_sha256"]}
    if T.FIXTURE_DIR.exists():
        shutil.rmtree(T.FIXTURE_DIR)
    T.FIXTURE_DIR.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(d, T.FIXTURE_DIR)
    # no scratch path in a committed file: each kit directory's root, a random name under TMPDIR, becomes one
    # fixed placeholder in every file written, the records, the manifest and the patches alike, so that their
    # paths still agree with one another and a fixture made again is the same
    for f in sorted(T.FIXTURE_DIR.rglob("*")):
        if f.is_file():
            f.write_text(placeholder(f.read_text(encoding="utf-8")), encoding="utf-8")
    T.FIXTURE_PATCHES.write_text(placeholder(json.dumps(patches, indent=1, sort_keys=True)) + "\n", encoding="utf-8")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = T.fixture_main(T.FIXTURE_DIR)
    if rc != 0:
        print(out.getvalue()[-2000:], file=sys.stderr)
        return 1
    T.FIXTURE_REPORT.write_text(out.getvalue(), encoding="utf-8")
    print(f"wrote {T.FIXTURE_DIR.relative_to(ROOT)}, {T.FIXTURE_PATCHES.name} and {T.FIXTURE_REPORT.name}")
    T.TG.tearDownModule()
    return 0


if __name__ == "__main__":
    sys.exit(main())
