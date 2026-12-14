"""Phase K: a mark, the request that bench/k_sampler.py read the energy counter now
(bench/K_HARNESS.md, item 7).

    python3 bench/k_marks.py SAMPLER_DIR LABEL
        sends the mark and waits up to MARK_WAIT_S for its confirmation; prints
        the confirmation and exits 0, or exits 1 when it was not confirmed in time

A mark is a file `marks/LABEL.req` in the sampler's directory, written whole
(a temporary name, then a rename), then one byte on the sampler's FIFO
`marks.fifo`, which wakes it at once. The sampler reads field 186 and then the
counter, records CLOCK_MONOTONIC before and after the counter's read in its
marks.csv, and confirms by writing `marks/LABEL.done` whole: a JSON object with
the label, the clock readings and the counter, or `error` when the read failed.
A label is used once: a second request with a label already requested is
refused here, so an arm-run never reads the counter twice for one end.

When no process holds the FIFO open for reading (the sampler is gone) the
write fails at once and the mark is not confirmed. A mark not confirmed within
MARK_WAIT_S leaves its arm-run without an energy figure (analysis/k_report.py's
`window`), even when the sampler reads it later: that later read is still
recorded, and its clock readings are checked against the window's rule too.
MARK_WAIT_S is the harness's own bound, not a registered number.
"""
from __future__ import annotations

import errno
import json
import os
import re
import sys
import time
from pathlib import Path

MARK_WAIT_S = 5.0              # how long a runner waits for a confirmation
POLL_S = 0.01
LABEL = re.compile(r"[A-Za-z0-9_.:-]{1,200}")
FIFO = "marks.fifo"
MARKS = "marks"


def label_ok(label: str) -> bool:
    return bool(LABEL.fullmatch(label)) and label not in (".", "..")


def send(sampler_dir, label: str, wait_s: float = MARK_WAIT_S, clock=time.monotonic) -> dict:
    """Request a mark and wait for its confirmation. {"label", "confirmed", "t_request", "t_confirmed",
    "waited_s", "why", plus the sampler's confirmation's fields}. t_request is CLOCK_MONOTONIC as the
    request was written, t_confirmed when the confirmation was seen."""
    d = Path(sampler_dir) / MARKS
    out = {"label": label, "confirmed": False, "t_request": None, "t_confirmed": None, "waited_s": None, "why": None}
    if not label_ok(label):
        out["why"] = f"the label {label!r} is not a name a mark may have"
        return out
    req, done = d / f"{label}.req", d / f"{label}.done"
    if req.exists() or done.exists():
        out["why"] = f"the mark {label} was requested before"
        return out
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{label}.req.tmp"
        tmp.write_text(json.dumps({"label": label, "pid": os.getpid()}) + "\n", encoding="utf-8")
        out["t_request"] = clock()
        os.rename(tmp, req)
    except OSError as e:
        out["why"] = f"the mark could not be written: {e}"
        return out
    try:
        fd = os.open(Path(sampler_dir) / FIFO, os.O_WRONLY | os.O_NONBLOCK)
        try:
            os.write(fd, b"\n")
        finally:
            os.close(fd)
    except OSError as e:
        # ENXIO: nobody reads the FIFO; EAGAIN: it is full, and the sampler will read the file anyway
        if e.errno != errno.EAGAIN:
            out["why"] = f"the sampler is not reading its FIFO ({errno.errorcode.get(e.errno, e.errno)})"
            return out
    while True:
        if done.exists():
            try:
                body = json.loads(done.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                body = None
            if isinstance(body, dict):
                out["t_confirmed"] = clock()
                out["waited_s"] = out["t_confirmed"] - out["t_request"]
                out.update({k: v for k, v in body.items() if k not in out})
                if body.get("error"):
                    out["why"] = f"the sampler could not read the counter: {body['error']}"
                else:
                    out["confirmed"] = True
                return out
        if clock() - out["t_request"] >= wait_s:
            out["why"] = f"not confirmed within {wait_s:g} s"
            return out
        time.sleep(POLL_S)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: k_marks.py SAMPLER_DIR LABEL", file=sys.stderr)
        return 2
    r = send(argv[0], argv[1])
    print(json.dumps(r, sort_keys=True))
    return 0 if r["confirmed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
