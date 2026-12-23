"""A stand-in for llama-server, for tests/test_q_probe.py. No GPU.

    python3 tests/fake_q_server.py --conf CONF.json [llama-server's argv]

As tests/fake_g_server.py does for Phase G: it answers /health, /props and a streamed
/v1/chat/completions (tests/fake_stream.py's events) and writes to stdout, the server's
log, the lines bench/q_probe.py reads: each request's `sampler params` block as `-lv 4`
prints it, and with LLAMA_TRACE set in its environment, in an MTP server, the
`accepted x/y draft tokens` lines. A response's text is a function of what the real
server's would depend on: the prompt, the seed, the temperature, and whether drafts are
sampled; the conf adds the faults the probe's checks must see.

CONF (JSON), every key optional:
  trace_dead      no `accepted` lines even with LLAMA_TRACE
  trace_on_base   `accepted` lines in a server without speculation too
  restore_lines   that many "(restore checkpoint)" lines a request
  params_lie      the logged top_k one above the request's
  params_fixed    the logged top_k always 20, whatever the request asked
  nondeterministic  each response's text changes from server to server
  ignore_seed     the seed changes nothing
  cold_effect     a server's first request answers other text than a later one
  pred_effect     a list of modes ("plain", "prob", "t0"): the text depends on the
                  previous request's prompt
  seed43_slow     a request with seed 43 decodes at 0.8 times the rate
  cache_leak      a prompt reused although --no-cache-prompt (its tokens and a restored line)
  tokens_leak     prompt tokens reused although --no-cache-prompt, no restored line
  restored_leak   a restored checkpoint line although --no-cache-prompt, no tokens reused
  die_on          a text: a request holding it dies in its stream (exit 134)
  hang_on         a text: a request holding it is never answered
  ignore_term     the server ignores SIGTERM
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_stream as FS  # noqa: E402


def h(*parts) -> int:
    return int(hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:12], 16)


class State:
    def __init__(self, conf: dict, argv: list[str]):
        self.conf, self.argv = conf, argv
        self.mtp = "--spec-type" in argv and argv[argv.index("--spec-type") + 1] == "draft-mtp"
        self.depth = int(argv[argv.index("--spec-draft-n-max") + 1]) if "--spec-draft-n-max" in argv else 0
        self.prob = "--spec-draft-sampling" in argv and argv[argv.index("--spec-draft-sampling") + 1] == "probabilistic"
        self.cache = "--cache-prompt" in argv
        self.trace = bool(os.environ.get("LLAMA_TRACE"))
        self.prev_prompt: str | None = None
        self.task = 0
        self.lock = threading.Lock()
        self.salt = random.random() if conf.get("nondeterministic") else 0

    def log(self, s: str) -> None:
        sys.stdout.write(s + "\n")
        sys.stdout.flush()


def make_handler(st: State):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, obj: dict, code: int = 200) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self.reply({"status": "ok"})
            elif self.path == "/props":
                self.reply({"default_generation_settings": {"params": {"temperature": 1.0, "top_k": 20, "top_p": 0.95,
                                                                        "min_p": 0.05}, "n_ctx": 16384},
                            "model_path": st.argv[st.argv.index("-m") + 1] if "-m" in st.argv else "fake.gguf"})
            else:
                self.reply({"error": "not found"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            b = json.loads(self.rfile.read(n))
            with st.lock:
                self.answer(b)

        def answer(self, b: dict) -> None:
            c = st.conf
            st.task += 1
            temp = float(b.get("temperature", 1.0))
            top_k = int(b.get("top_k", 20))
            logged_k = 20 if c.get("params_fixed") else top_k + (1 if c.get("params_lie") else 0)
            st.log(f"slot launch_slot_: id  0 | task {st.task} | sampler params: \n"
                   "\trepeat_last_n = 64, repeat_penalty = 1.000, frequency_penalty = 0.000, presence_penalty = 0.000\n"
                   f"\ttop_k = {logged_k}, top_p = {float(b.get('top_p', 0.95)):.3f}, min_p = {float(b.get('min_p', 0.05)):.3f}, "
                   f"xtc_probability = 0.000, xtc_threshold = 0.100, typical_p = 1.000, top_n_sigma = -1.000, temp = {temp:.3f}")
            msgs = b["messages"]
            prompt = "\n".join(m["content"] for m in msgs)
            if c.get("hang_on") and c["hang_on"] in prompt:
                time.sleep(3600)
            mode = "t0" if temp == 0 else ("prob" if st.prob else "plain")
            seed = "-" if c.get("ignore_seed") else b.get("seed")
            key = [prompt, mode, seed, st.depth > 0 if temp == 0 else "", st.salt]
            if c.get("cold_effect") and st.prev_prompt is None:
                key.append("cold")
            if mode in (c.get("pred_effect") or []):
                key.append(st.prev_prompt)
            word = "w%x" % (h(*key) % 0xffff)
            words = prompt.split()
            reused = 0
            if (st.cache and b.get("cache_prompt")) or c.get("cache_leak"):
                if st.prev_prompt is not None:
                    pw = st.prev_prompt.split()
                    while reused < min(len(pw), len(words)) and pw[reused] == words[reused]:
                        reused += 1
                    if reused:
                        st.log(f"slot update_slots: id  0 | task {st.task} | restored context checkpoint "
                               f"(pos_min = 0, pos_max = {reused}, n_tokens = {reused}, n_past = {reused}, size = 1.000 MiB)")
            if c.get("tokens_leak") and st.prev_prompt is not None:
                reused = 1
            if c.get("restored_leak") and st.prev_prompt is not None:
                st.log(f"slot update_slots: id  0 | task {st.task} | restored context checkpoint "
                       "(pos_min = 0, pos_max = 1, n_tokens = 1, n_past = 1, size = 1.000 MiB)")
            if st.cache:
                st.log(f"slot update_slots: id  0 | task {st.task} | created context checkpoint 1 of 32 "
                       f"(pos_min = 0, pos_max = {len(words)}, n_tokens = {len(words)}, size = 1.000 MiB)")
            st.prev_prompt = prompt
            ntok = min(int(b.get("max_tokens", 2048)), 40 + h(word) % 30)
            ms_tok = (6.0 if st.mtp else 8.0) * (1 + 0.05 * ((h(word, "r") % 2001) / 1000 - 1))
            if c.get("seed43_slow") and b.get("seed") == 43:
                ms_tok /= 0.8
            if st.trace and ((st.mtp and not c.get("trace_dead")) or (not st.mtp and c.get("trace_on_base"))):
                for _ in range(3):
                    st.log(f"slot update_slots: id  0 | task {st.task} | accepted  1/ {max(st.depth, 1)} draft tokens")
                for _ in range(int(c.get("restore_lines", 0))):
                    st.log(f"slot update_slots: id  0 | task {st.task} | accepted  0/ {max(st.depth, 1)} draft tokens (restore checkpoint)")
            ev = FS.build(ntok, st.depth if st.mtp else 0, timings=bool(b.get("timings_per_token")),
                          include_usage=True, prompt_n=len(words))
            for e in ev:
                if not isinstance(e, dict):
                    continue
                for ch in e.get("choices", []):
                    d = ch.get("delta") or {}
                    for k in ("reasoning_content", "content"):
                        if isinstance(d.get(k), str):
                            d[k] = re.sub(r"([rc])(\d+)", lambda m: f"{m[1]}{word}{m[2]}", d[k])
                t = e.get("timings")
                if t:
                    t["predicted_ms"] = round(t["predicted_n"] * ms_tok, 3)
                    t["cache_n"] = reused
                    t["prompt_n"] = len(words) - reused
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i, raw in enumerate(FS.encode(ev)):
                if c.get("die_on") and c["die_on"] in prompt and i == 3:
                    self.wfile.flush()
                    sys.stdout.flush()
                    os._exit(134)
                self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            st.log(f"slot release: id  0 | task {st.task} | stop processing: n_tokens = {ntok}")

    return H


def main(argv: list[str]) -> None:
    conf = json.loads(Path(argv[argv.index("--conf") + 1]).read_text())
    port = int(argv[argv.index("--port") + 1])
    st = State(conf, argv)
    if conf.get("ignore_term"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    st.log("build: 1 (4897f0762) with fake")
    if st.cache:
        st.log("srv load_model: context checkpoints enabled, max = 32, min spacing = 8192")
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(st))
    srv.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
