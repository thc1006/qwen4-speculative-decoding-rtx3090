"""Streamed chat responses as the #33778 llama-server writes them, for
tests/test_i_stream.py, tests/test_phase_i.py and tests/fake_g_server.py. No
server: a response is built from a plan and encoded as its bytes.

The rules followed (bench/I_HARNESS.md, "What the server sends"): one partial
result for each generated token; the first opens with a role chunk; each
result makes a chunk for each changed field of the parsed message, the
reasoning then the answer, and `timings` on the last of them; a token whose
text is held back makes no chunk (the first token's result still makes its
role chunk, which then carries the timings), and its text arrives with the
next token's chunks, or at the end in the closing chunks; one `predicted_ms`
for every token of a step (one token a step without speculation; with MTP at
depth d the first token alone, then steps of 1 to d + 1 tokens);
`draft_n` and `draft_n_accepted` absent until the first draft, then
cumulative; the final result's held text, a `finish_reason` chunk without
usage or timings, the usage chunk with empty `choices` and the final timings
(on the `finish_reason` chunk when usage was not asked for), and
`data: [DONE]`.

An event is a dict (a chunk), "[DONE]", ":" (a ping) or ("error", payload).
"""
from __future__ import annotations

import json


def step_sizes(n: int, depth: int, pattern=None) -> list[int]:
    """Tokens a step summing to n: the first token alone, then the pattern's
    sizes in turn (default: depth + 1, 1, depth, ...), each 1 to depth + 1, the
    last cut to what is left."""
    if n <= 0:
        return []
    if depth <= 0:
        return [1] * n
    pat = [x for x in (pattern or [depth + 1, 1, depth]) if 1 <= x <= depth + 1] or [1]
    out, left, k = [1], n - 1, 0
    while left > 0:
        s = min(pat[k % len(pat)], left)
        out.append(s)
        left -= s
        k += 1
    return out


def chunk(delta: dict, finish=None, timings=None, **extra) -> dict:
    c = {"choices": [{"finish_reason": finish, "index": 0, "delta": delta}], "created": 1765000000,
         "id": "chatcmpl-x", "model": "retest", "system_fingerprint": "b1-5ad48a079",
         "object": "chat.completion.chunk", **extra}
    if timings is not None:
        c["timings"] = timings
    return c


def build(n: int, depth: int = 0, *, think: int | None = None, hold=(), hold_end: int = 0, finish: str = "length",
          pattern=None, ms_step: float = 7.25, timings: bool = True, include_usage: bool = True,
          prompt_n: int = 50, first_none: int = 0, utf8: bool = False, no_reasoning: bool = False) -> list:
    """The events of one response of n tokens. `think`: tokens of reasoning (the
    token after them ends it and starts the answer, making a chunk for each);
    default n // 3. `hold`: tokens whose text is held back; `hold_end`: the last
    tokens held to the end. `first_none`: the first tokens (this many) leave the
    text ending inside a multibyte character, so they make no result at all, and
    no role chunk is sent
    (the role chunk is the result of n_decoded 1 alone: tools/server/server-task.cpp
    1145-1150; server-context.cpp 2145, 2172-2176). `utf8`: every token's text
    carries characters outside ASCII. `no_reasoning`: no reasoning text at all, as a request with
    thinking off gets (Phase P's -think0 arms); `think` is then 0."""
    mark = "é思" if utf8 else ""
    think = 0 if no_reasoning else n // 3 if think is None else think
    sizes = step_sizes(n, depth, pattern)
    held = set(hold) | set(range(n - hold_end + 1, n + 1))
    ev: list = []
    ms = 0.001
    tok = 0
    drafted = accepted = 0
    pend_r, pend_c = "", ""
    timing = None
    for si, size in enumerate(sizes):
        if si > 0:
            ms = round(ms + ms_step * (1 + 0.25 * (si % 3)), 3)
            if depth > 0:
                drafted += depth
                accepted += size - 1
        for _ in range(size):
            tok += 1
            if tok <= think:
                pend_r += f"r{mark}{tok} "
            elif tok == think + 1:
                if not no_reasoning:
                    pend_r += "z "
                pend_c += f"c{mark}{tok} "
            else:
                pend_c += f"c{mark}{tok} "
            timing = {"cache_n": 0, "prompt_n": prompt_n, "prompt_ms": 20.5, "predicted_n": tok,
                      "predicted_ms": ms, "predicted_per_token_ms": 1.0, "predicted_per_second": 1.0}
            if depth > 0 and drafted > 0:
                timing.update(draft_n=drafted, draft_n_accepted=accepted)
            if (tok in held and tok != 1) or tok <= int(first_none):
                continue
            res = []
            if tok == 1:
                res.append(chunk({"role": "assistant", "content": None}))
            if tok not in held:
                if pend_r:
                    res.append(chunk({"reasoning_content": pend_r}))
                if pend_c:
                    res.append(chunk({"content": pend_c}))
                pend_r = pend_c = ""
            if timings:
                res[-1]["timings"] = dict(timing)
            ev += res
    closing = []
    if pend_r:
        closing.append(chunk({"reasoning_content": pend_r}))
    if pend_c:
        closing.append(chunk({"content": pend_c}))
    ev += closing
    ev.append(chunk({}, finish=finish))
    final = dict(timing or {})
    if include_usage:
        ev.append({"choices": [], "created": 1765000000, "id": "chatcmpl-x", "model": "retest",
                   "system_fingerprint": "b1-5ad48a079", "object": "chat.completion.chunk",
                   "usage": {"completion_tokens": n, "prompt_tokens": prompt_n, "total_tokens": n + prompt_n},
                   "timings": final})
    else:
        ev[-1]["timings"] = final
    ev.append("[DONE]")
    return ev


def encode(events) -> list[bytes]:
    """Each event as the server writes it: `data: <JSON>` and a blank line, `:`
    and a blank line for a ping."""
    out = []
    for e in events:
        if e == "[DONE]":
            out.append(b"data: [DONE]\n\n")
        elif e == ":":
            out.append(b":\n\n")
        elif isinstance(e, tuple) and e[0] == "error":
            out.append(b"data: " + json.dumps({"error": e[1]}).encode() + b"\n\n")
        else:
            out.append(b"data: " + json.dumps(e, separators=(",", ":")).encode() + b"\n\n")
    return out


def lines(events, dt: float = 1.0) -> list[tuple[str, float]]:
    """The response's lines, as the runner reads them, each with a receive time
    in ms: one dt after another."""
    out = []
    t = 0.0
    for raw in encode(events):
        for ln in raw.decode().split("\n")[:-1]:
            t += dt
            out.append((ln, t))
    return out


def timed_indices(events) -> list[int]:
    """Indices of the chunks (events that are dicts) that carry timings, by chunk index."""
    ch = [e for e in events if isinstance(e, dict)]
    return [i for i, c in enumerate(ch) if "timings" in c]


def chunks_of(events) -> list[dict]:
    return [e for e in events if isinstance(e, dict)]
