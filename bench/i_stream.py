"""Phase I's reader of a streamed chat response (bench/I_HARNESS.md, item 1).

One module for the runner (bench/retest_runner.py, which reads the stream and
records it), the load pilot's control (bench/i_control.py) and the report
(analysis/i_report.py, which places the windows again from the recorded
steps), so that the three read a stream one way. Python 3 standard library
only.

What the server sends (#33778 clone at 5ad48a079; PREREGISTRATION.md, Phase I,
"What a streamed response carries", and bench/I_HARNESS.md): server-sent
events, each `data: <JSON>` and a blank line; a comment line `:` when no result
came for 30 s; one partial result for each token whose text can be sent, made
into a role chunk on the first token, a chunk for each changed field of the
parsed message (the reasoning, then the answer), and `timings` on the last of
them when the request asked for `timings_per_token`; then the final result's
chunks: the text the parser held, a `finish_reason` chunk, the usage chunk
with empty `choices` and the final `timings`, and `data: [DONE]`. An error is
`data: {"error": ...}` and ends the stream without `[DONE]`.

`read(lines)` takes the lines of one response, each with its receive time in
ms since the request was sent, and returns what the runner records of it:
whether it was answered (`[DONE]` with no error event), the problems the
registration's "Rules" find in it, the counts, the closing events, the end of
every step, the windows, and the text. No problem names a time.
"""
from __future__ import annotations

import json

DONE = "[DONE]"
# window number, its last token
WINDOWS = ((1, 512), (2, 1024), (3, 2048))
COUNTERS = ("predicted_n", "predicted_ms", "draft_n", "draft_n_accepted")
DRAFT = ("draft_n", "draft_n_accepted")


def read_events(lines) -> dict:
    """The events of one response's lines ((text, receive ms) pairs, the line
    ending removed): its data chunks with their receive times, whether
    `data: [DONE]` came, an error event's payload, the comment lines counted,
    and the lines that are none of these. Nothing after `[DONE]` or an error
    event is read."""
    out = {"chunks": [], "done": False, "error": None, "pings": 0, "problems": []}
    for i, (line, t) in enumerate(lines):
        if line == "":
            continue
        if line.startswith(":"):
            out["pings"] += 1
            continue
        if not line.startswith("data:"):
            out["problems"].append(f"line {i} is neither an event's data nor a comment")
            continue
        payload = line[5:]
        if payload.startswith(" "):
            payload = payload[1:]
        if payload == DONE:
            out["done"] = True
            break
        try:
            obj = json.loads(payload)
        except ValueError:
            out["problems"].append(f"line {i} is not JSON")
            continue
        if isinstance(obj, dict) and "error" in obj:
            out["error"] = obj["error"]
            break
        out["chunks"].append((obj, t))
    return out


def kind(obj) -> str:
    """'role', 'diff', 'finish', 'usage' or 'bad'."""
    if not isinstance(obj, dict):
        return "bad"
    ch = obj.get("choices")
    if ch == []:
        return "usage"
    if not (isinstance(ch, list) and isinstance(ch[0], dict)):
        return "bad"
    if ch[0].get("finish_reason") is not None:
        return "finish"
    delta = ch[0].get("delta")
    if not isinstance(delta, dict):
        return "bad"
    return "role" if "role" in delta else "diff"


def timings_of(obj):
    t = obj.get("timings") if isinstance(obj, dict) else None
    return t if isinstance(t, dict) else None


def channel(obj) -> str | None:
    """'reasoning' or 'content' for a diff chunk carrying one of them as text, else None."""
    delta = obj["choices"][0]["delta"]
    got = [k for k in ("reasoning_content", "content") if isinstance(delta.get(k), str)]
    return {"reasoning_content": "reasoning", "content": "content"}[got[0]] if len(got) == 1 else None


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def counters(t: dict) -> tuple:
    """predicted_n, predicted_ms, draft_n, draft_n_accepted; a draft counter absent read as 0."""
    return (t.get("predicted_n"), t.get("predicted_ms"), t.get("draft_n", 0), t.get("draft_n_accepted", 0))


def check(ev: dict) -> list[str]:
    """Every way the stream breaks the registration's "Rules", by chunk index
    and counter name; empty for a stream read to its end as registered."""
    chunks = [o for o, _ in ev["chunks"]]
    out = list(ev["problems"])
    if ev["error"] is not None:
        out.append("an error event")
    if not ev["done"]:
        out.append("no `data: [DONE]`")
    kinds = [kind(o) for o in chunks]
    n = len(chunks)
    for i, k in enumerate(kinds):
        if k == "bad":
            out.append(f"chunk {i} is not a chat completion chunk")
    fin = [i for i, k in enumerate(kinds) if k == "finish"]
    use = [i for i, k in enumerate(kinds) if k == "usage"]
    if fin != [n - 2] or use != [n - 1]:
        out.append(f"the closing events are not one finish_reason chunk, then one usage chunk, then [DONE] "
                   f"(finish_reason at {fin}, usage at {use}, of {n} chunks)")
    for i in fin:
        if "usage" in chunks[i] or "timings" in chunks[i]:
            out.append(f"the finish_reason chunk {i} carries the usage or timings")
    for i in use:
        if not isinstance(chunks[i].get("usage"), dict) or timings_of(chunks[i]) is None:
            out.append(f"the usage chunk {i} lacks the usage or the final timings")
    # every chunk with timings: its counters, the draft counters' presence, no fall
    prev = None
    drafted = None
    for i, o in enumerate(chunks):
        t = timings_of(o)
        if t is None:
            if "timings" in o:
                out.append(f"chunk {i}'s timings are not an object")
            continue
        if not (isinstance(t.get("predicted_n"), int) and not isinstance(t.get("predicted_n"), bool)
                and _num(t.get("predicted_ms"))):
            out.append(f"chunk {i}'s timings lack predicted_n or predicted_ms")
            continue
        has = [k in t for k in DRAFT]
        if has[0] != has[1]:
            out.append(f"chunk {i}'s timings carry one of draft_n and draft_n_accepted")
        elif has[0] and not (all(isinstance(t[k], int) and not isinstance(t[k], bool) for k in DRAFT)):
            out.append(f"chunk {i}'s draft counters are not whole numbers")
            continue
        if drafted is not None and not all(has):
            out.append(f"chunk {i}'s timings lack the draft counters chunk {drafted}'s carried")
        if drafted is None and all(has):
            drafted = i
        cur = counters(t)
        if prev is not None:
            for name, a, b in zip(COUNTERS, prev[1], cur):
                if _num(a) and _num(b) and b < a:
                    out.append(f"{name} falls from chunk {prev[0]} to chunk {i}")
        prev = (i, cur)
    # every chunk without timings: the role chunk, one immediately followed by a
    # chunk with timings, or a closing chunk
    partial = [i for i, k in enumerate(kinds) if k in ("role", "diff")]
    last_timed = max((i for i in partial if timings_of(chunks[i]) is not None), default=-1)
    end = fin[0] if fin else n
    roles = [i for i, k in enumerate(kinds) if k == "role"]
    if roles and roles != [0]:
        out.append(f"role chunks at {roles}, not the first chunk alone")
    closing = []
    for i in partial:
        if kinds[i] == "diff" and channel(chunks[i]) is None:
            out.append(f"chunk {i}'s delta is not one field of text")
        if timings_of(chunks[i]) is not None or i in roles:
            continue
        if last_timed < i < end:
            closing.append(i)
        elif not (i + 1 < n and kinds[i + 1] == "diff" and timings_of(chunks[i + 1]) is not None
                  and (channel(chunks[i]), channel(chunks[i + 1])) == ("reasoning", "content")):
            # one result's two chunks: its reasoning, then its answer with the timings (at most one
            # chunk a field, the reasoning first: common/chat.cpp 244-261)
            out.append(f"chunk {i} carries no timings and is not the role chunk, nor followed by a chunk with "
                       f"its result's timings, nor a closing chunk")
    held = [channel(chunks[i]) for i in closing]
    if held not in ([], ["reasoning"], ["content"], ["reasoning", "content"]):
        out.append(f"the closing chunks before the finish_reason chunk are {held}, not at most one with reasoning "
                   f"then one with the answer")
    if use and timings_of(chunks[use[-1]]) is not None and isinstance(chunks[use[-1]].get("usage"), dict):
        fn = timings_of(chunks[use[-1]]).get("predicted_n")
        ct = chunks[use[-1]]["usage"].get("completion_tokens")
        if fn != ct or not isinstance(fn, int):
            out.append(f"the final predicted_n {fn} is not the usage's completion_tokens {ct}")
    return out


def timed(ev: dict, partial_only: bool = False) -> list[tuple[dict, float]]:
    """(timings, receive ms) of every chunk with valid timings, in order; with
    `partial_only`, the partial results' chunks alone (not the usage chunk)."""
    out = []
    for o, t in ev["chunks"]:
        tm = timings_of(o)
        if tm is None or not isinstance(tm.get("predicted_n"), int) or not _num(tm.get("predicted_ms")):
            continue
        if partial_only and kind(o) not in ("role", "diff"):
            continue
        out.append((tm, t))
    return out


def steps(ev: dict) -> list[list]:
    """The end of every step: the last chunk with timings for each predicted_ms,
    the final timings included, as [predicted_n, predicted_ms, draft_n,
    draft_n_accepted, receive ms]."""
    out: list[list] = []
    for tm, t in timed(ev):
        row = [tm["predicted_n"], tm["predicted_ms"], tm.get("draft_n", 0), tm.get("draft_n_accepted", 0), t]
        if out and out[-1][1] == row[1]:
            out[-1] = row
        else:
            out.append(row)
    return out


def tokens_without_chunk(ev: dict, final_n: int | None) -> int:
    """Tokens with no chunk of their own, from the rise in predicted_n between
    consecutive partial chunks with timings (each rise less one, from 0 before
    the first), and every token past the last of them to the final timings."""
    miss, prev = 0, 0
    for tm, _ in timed(ev, partial_only=True):
        miss += max(0, tm["predicted_n"] - prev - 1)
        prev = max(prev, tm["predicted_n"])
    if isinstance(final_n, int):
        miss += max(0, final_n - prev)
    return miss


def windows(steps_: list[list], final_n: int | None) -> list[dict]:
    """Windows 1 to 3 of a response from its step ends (registration, Phase I,
    "Windows"). A window's end is the first step end whose predicted_n reaches
    its last token; window 3 ends at the final timings; window 1 of a response
    shorter than 512 tokens is the whole response."""
    out = []
    prev = None                         # the previous window's end, when placed
    for w, last in WINDOWS:
        x = {"w": w, "last": last, "reached": False, "placed": False, "whole": False, "end": None,
             "late_by": None, "rate": None, "tokens_a_step": None}
        out.append(x)
        if not steps_ or not isinstance(final_n, int):
            prev = None
            continue
        if final_n >= last:
            x["reached"] = True
            if w == WINDOWS[-1][0]:
                end = steps_[-1]
            else:
                end = next((s for s in steps_ if s[0] >= last), None)
                if end is not None:
                    x["late_by"] = end[0] - last
        elif w == 1:
            x["reached"] = x["whole"] = True
            end = steps_[-1]
        else:
            prev = None
            continue
        if end is None:
            prev = None
            continue
        x["end"] = list(end)
        if w == 1:
            dn, dms, dacc = end[0] - 1, end[1], end[3]
            n_rate = end[0]
        elif prev is None:
            continue
        else:
            dn, dms, dacc = end[0] - prev[0], end[1] - prev[1], end[3] - prev[3]
            n_rate = dn
        if n_rate > 0 and dms > 0:
            x["placed"] = True
            x["rate"] = 1000.0 * n_rate / dms
            x["tokens_a_step"] = dn / (dn - dacc) if dn - dacc > 0 else None
        prev = end if x["placed"] else None
    return out


# Phase J: the shortest window a pilot checks, and the window's first token
J_MIN_K = 32


def window_end(steps_: list[list], k, final_n) -> dict:
    """Phase J's window of a response, its first k tokens (registration, Phase J, "The
    window"): its end placed as window 1's, with k in place of 512, at the first step end
    whose predicted_n reaches k, the end of the step that generated token k as far as the
    stream shows it; a response of k tokens read whole, at its final timings. The rate is
    predicted_n / predicted_ms there, in tokens a second; `late_by` is how far past token k
    the end falls. Not reached when the response is shorter than k."""
    x = {"k": k, "reached": False, "placed": False, "whole": False, "end": None, "late_by": None, "rate": None,
         "tokens_a_step": None}
    if not steps_ or not isinstance(final_n, int) or not isinstance(k, int) or k < 1 or final_n < k:
        return x
    x["reached"] = True
    if final_n == k:
        x["whole"] = True
        end = steps_[-1]
    else:
        end = next((s for s in steps_ if s[0] >= k), None)
    if end is None:
        return x
    x["end"] = list(end)
    x["late_by"] = end[0] - k
    if end[0] > 0 and end[1] > 0:
        x["placed"] = True
        x["rate"] = 1000.0 * end[0] / end[1]
        dn, dacc = end[0] - 1, end[3]
        x["tokens_a_step"] = dn / (dn - dacc) if dn - dacc > 0 else None
    return x


def unplaced(steps_: list[list], final_n, lo: int = J_MIN_K) -> list[int]:
    """Phase J's pilot: every window length from `lo` to the response's own whose end
    cannot be placed (empty for a stream every window of which can be read)."""
    if not isinstance(final_n, int):
        return [lo]
    return [k for k in range(lo, final_n + 1) if not window_end(steps_, k, final_n)["placed"]]


def text(ev: dict) -> tuple[str, str]:
    """(reasoning, answer) rebuilt from the deltas."""
    r, c = [], []
    for o, _ in ev["chunks"]:
        if kind(o) not in ("role", "diff"):
            continue
        d = o["choices"][0]["delta"]
        if isinstance(d.get("reasoning_content"), str):
            r.append(d["reasoning_content"])
        if isinstance(d.get("content"), str):
            c.append(d["content"])
    return "".join(r), "".join(c)


def channel_times(ev: dict) -> dict:
    """Phase N (bench/N_HARNESS.md, item 3): the receive time, in ms since the request was sent, of
    the last chunk with reasoning text and of the first answer chunk: the first chunk whose answer
    text is not empty once whitespace is stripped, after the last reasoning chunk; None for either
    when there is no such chunk. A chunk's channel is in the chunk, not in the steps, so these are
    read as the stream is, and kept with the request's row."""
    last_r = first_a = None
    i_r = -1
    diffs = [(i, o, t) for i, (o, t) in enumerate(ev["chunks"]) if kind(o) in ("role", "diff")]
    for i, o, t in diffs:
        r = o["choices"][0]["delta"].get("reasoning_content")
        if isinstance(r, str) and r != "":
            i_r, last_r = i, t
    for i, o, t in diffs:
        c = o["choices"][0]["delta"].get("content")
        if i > i_r and isinstance(c, str) and c.strip() != "":
            first_a = t
            break
    return {"last_reasoning_ms": last_r, "first_answer_ms": first_a}


def read(lines) -> dict:
    """Everything the runner records of one streamed response."""
    ev = read_events(lines)
    problems = check(ev)
    chunks = [o for o, _ in ev["chunks"]]
    kinds = [kind(o) for o in chunks]
    fin = next((o for o, k in zip(chunks, kinds) if k == "finish"), None)
    use = next((o for o, k in zip(chunks, kinds) if k == "usage"), None)
    final = timings_of(use) if use is not None else None
    final_n = final.get("predicted_n") if final else None
    st = steps(ev)
    reasoning, content = text(ev)
    return {
        "answered": ev["done"] and ev["error"] is None,
        "error": ev["error"],
        "problems": problems,
        "chunks_timed": sum(1 for o in chunks if timings_of(o) is not None),
        "chunks_untimed": sum(1 for o in chunks if timings_of(o) is None),
        "pings": ev["pings"],
        "role_chunk": bool(kinds) and kinds[0] == "role",
        "tokens_without_chunk": tokens_without_chunk(ev, final_n),
        "closing": {"finish_reason": fin["choices"][0].get("finish_reason") if fin else None,
                    "usage": use.get("usage") if use else None, "timings": final},
        "steps": st,
        "windows": windows(st, final_n),
        "reasoning_content": reasoning,
        "content": content,
    }
