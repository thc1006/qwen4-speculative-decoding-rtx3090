"""Smoke test of the Dec 7 MTP head on the #33778 build, before Phase M is registered.

Not Phase M data: two prompts outside bench/prompts/h_prompts.jsonl, not streamed, cap 512,
greedy, one request each per server after a short warm-up. Servers: baseline on the old and on
the new file, and depth 1, 2 and 3 on each file (argv as Phase H recorded them, -m, the port and
--spec-draft-n-max changed). Checks that the build loads the new head, that the two files'
baseline texts are the same, and how the draft counts compare.

    python3 m_smoke.py OUT_DIR

Run on 2026-12-10, when this file was named l_smoke.py and wrote into a directory named
lsmoke_20261210; both were renamed with the phase, and the code and its output are otherwise as
they were. Its rows.json and the eight server logs are in results/pilot/msmoke_20261210/.
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path.home() / "dev/qwen4-speculative-decoding-rtx3090"
OLD = REPO / "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
NEW = REPO / "models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PORT = 18299
SYSTEM = "You are a helpful assistant."
PROMPTS = {
    "primes": ("Prove that there are infinitely many prime numbers in three different ways, then compare "
               "the three proofs in detail: what each assumes, how each could be generalised, and which "
               "you find most convincing and why."),
    "code": ("Write a Python function that parses an ISO 8601 duration such as P3DT4H5M6S into seconds, "
             "with tests for edge cases, and explain each part of the code."),
}
MAX_TOKENS = 512


def argv(model: Path, depth: int | None) -> list[str]:
    arm = "baseline-pr33778" if depth is None else "spec-mtpe-n2-pr33778"
    a = list(json.load(open(REPO / f"results/h1_20261209_021336/sq1/{arm}__rep0.json"))["argv"])
    a[a.index("--port") + 1] = str(PORT)
    a[a.index("-m") + 1] = str(model)
    if depth is not None:
        a[a.index("--spec-draft-n-max") + 1] = str(depth)
    return a


def wait_ready(proc, limit=300) -> bool:
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            return False
        try:
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
            c.request("GET", "/health")
            ok = c.getresponse().status == 200
            c.close()
            if ok:
                return True
        except OSError:
            pass
        time.sleep(2)
    return False


def ask(user: str, max_tokens: int) -> dict:
    b = {"model": "retest", "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
         "max_tokens": max_tokens, "temperature": 0.0, "seed": 42, "stream": False}
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read())
    c.close()
    return d


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fname, model in (("old", OLD), ("new", NEW)):
        for depth in (None, 1, 2, 3):
            label = f"{fname}-{'base' if depth is None else f'n{depth}'}"
            log = open(out / f"{label}.server.log", "w")
            proc = subprocess.Popen(argv(model, depth), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if not wait_ready(proc):
                    rows.append({"arm": label, "error": "server not ready", "rc": proc.poll()})
                    continue
                ask("Say hello.", 16)
                for pk, user in PROMPTS.items():
                    d = ask(user, MAX_TOKENS)
                    t = d.get("timings", {}) or {}
                    msg = d["choices"][0]["message"]
                    text = (msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or "")
                    rows.append({"arm": label, "prompt": pk, "finish": d["choices"][0]["finish_reason"],
                                 "predicted_n": t.get("predicted_n"),
                                 "tok_s": round(t["predicted_n"] / t["predicted_ms"] * 1000, 2),
                                 "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                                 "text": text})
            finally:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                log.close()
            time.sleep(5)
    (out / "rows.json").write_text(json.dumps(rows, indent=1))
    texts = {(r["arm"], r["prompt"]): r["text"] for r in rows if "text" in r}
    for r in rows:
        if "text" not in r:
            print(r)
            continue
        acc = (r["draft_n_accepted"] / r["draft_n"]) if r.get("draft_n") else None
        same = texts.get(("old-base", r["prompt"])) == r["text"]
        print(f"{r['arm']:9s} {r['prompt']:6s} n={r['predicted_n']} {r['finish']:6s} {r['tok_s']:7.2f} tok/s "
              f"draft {r['draft_n']}/{r['draft_n_accepted']} acc {acc if acc is None else round(acc, 3)} "
              f"same text as old-base: {same}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
