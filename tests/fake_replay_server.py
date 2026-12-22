"""A stand-in for llama-server, for tests/test_prefill_replay.py. No GPU.

    python3 tests/fake_replay_server.py --conf CONF.json [llama-server's argv]

It answers /health, /apply-template, /tokenize and /v1/chat/completions, and
writes to stdout (the replay's server log) the lines llama-server writes at
`-lv 4` for a request's prefill: `new prompt ... task.n_tokens = N`, `cached
n_tokens = S, memory_seq_rm [S, end)` at chunk starts 0, 24 and N - 4, and
`init sampler`. A prompt's tokens are its templated text's whitespace-separated
words.

CONF (JSON) says where it may fail:
  state       directory for its records: argv_<pid>.json, env_<pid>.json,
              bodies.jsonl, xid.log (the fake kernel log), counters
  die_at      prompt token counts at which it logs a CUDA error after the
              chunk start 24 and exits, the connection open
  die_max     how many deaths in all servers together (default unlimited)
  hang_at     prompt token counts at which it never answers
  hang_max    how many hangs in all (default unlimited)
  xid         write an Xid 109 line with its pid to xid.log before dying (default true)
  decoy_xid   also write one for another pid (default false)
  delay_s     seconds before each chat answer (default 0)
  die_linger_s  after the CUDA error, close the connection and wait this long before exiting
  drop_at, drop_max  prompt token counts at which it closes the connection, logs nothing and lives on
  quiet_log   log no `init sampler` line
  hang_with_error  log a CUDA error, then hang
  user_start  where the user message starts (default 24)
  die_idle_after  exit on its own this many seconds after its first answer
  token_counts  {user text: n}: a prompt holding that text is n tokens
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from descent import adopted_ancestor  # noqa: E402

ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING", "GGML_CUDA_DISABLE_GRAPHS", "BENCH_OUT")


def template(messages: list[dict]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    return "".join(parts) + "<|im_start|>assistant\n"


def batch_starts(n: int, ub: int, user_start: int) -> list[int]:
    """The batch starts of llama-server's prompt loop (server-context.cpp at
    a274a3948), walked token by token: a batch ends at the user message's
    start, or when 4 + ub or 4 tokens are left."""
    starts, pos = [0], 0
    while pos < n:
        pos += 1
        if pos == n:
            break
        if pos == user_start or n - pos == min(2048, 4 + ub) or n - pos == 4:
            starts.append(pos)
    return starts


def ntokens(conf: dict, text: str) -> int:
    for u, n in conf.get("token_counts", {}).items():
        if u in text:
            return n
    return len(text.split())


class State:
    def __init__(self, conf: dict):
        self.conf = conf
        self.dir = Path(conf["state"])
        self.lock = threading.Lock()
        self.task = 0
        self.t0 = time.monotonic()
        self.first_answer = None

    def log(self, msg: str) -> None:
        dt = time.monotonic() - self.t0
        m, s = divmod(dt, 60)
        sys.stdout.write(f"{int(m)}.{int(s):02d}.{int((s % 1) * 1e6):06d} I {msg}\n")
        sys.stdout.flush()

    def take(self, name: str, limit) -> bool:
        """One of `limit` events across every server, or False when spent."""
        if limit is None:
            return True
        # one server's handler threads, or a server and the next, at once: the count read and written
        # under a lock, as tests/fake_g_server.py's counter is
        f = self.dir / f"count_{name}"
        with open(self.dir / "count.lock", "a") as lk:
            import fcntl
            fcntl.flock(lk, fcntl.LOCK_EX)
            n = int(f.read_text()) if f.exists() else 0
            if n >= limit:
                return False
            f.write_text(str(n + 1))
            return True


def make_handler(st: State):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok"})
            elif self.path == "/props":
                self.reply(200, {"model_path": "fake"})
            else:
                self.reply(404, {"error": "no"})

        def close_now(self) -> None:
            self.close_connection = True
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_RDWR)
            self.connection.close()

        def body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_POST(self):
            b = self.body()
            if self.path == "/apply-template":
                self.reply(200, {"prompt": template(b["messages"])})
            elif self.path == "/tokenize":
                self.reply(200, {"tokens": list(range(ntokens(st.conf, b["content"])))})
            elif self.path == "/v1/chat/completions":
                self.chat(b)
            else:
                self.reply(404, {"error": "no"})

        def chat(self, b: dict) -> None:
            c = st.conf
            with (st.dir / "bodies.jsonl").open("a") as f:
                f.write(json.dumps(b) + "\n")
            n = ntokens(c, template(b["messages"]))
            with st.lock:
                st.task += 1
                task = st.task
            st.log(f"slot   operator(): id  0 | task {task} | new prompt, n_ctx_slot = 16384, n_keep = 0, "
                   f"task.n_tokens = {n}")
            starts = batch_starts(n, st.ub, c.get("user_start", 24))
            # a failure comes in the largest batch, after its start is logged
            sizes = [(e - b, i) for i, (b, e) in enumerate(zip(starts, starts[1:] + [n]))]
            k = max(sizes)[1] + 1
            for s in starts[:k]:
                st.log(f"slot   operator(): id  0 | task {task} | cached n_tokens = {s}, memory_seq_rm [{s}, end)")
            if n in c.get("die_at", []) and st.take("die", c.get("die_max")):
                time.sleep(c.get("die_after_s", 0.2))
                if c.get("xid", True):
                    with (st.dir / "xid.log").open("a") as f:
                        if c.get("decoy_xid"):
                            f.write("2026-12-07T06:59:49+08:00 host kernel: NVRM: Xid (PCI:0000:01:00): 109, "
                                    "pid=1, name=Xorg, channel 0x00000001, errorString CTX SWITCH TIMEOUT, "
                                    "Info 0x0\n")
                        f.write(f"2026-12-07T06:59:50+08:00 host kernel: NVRM: Xid (PCI:0000:01:00): 109, "
                                f"pid={os.getpid()}, name=llama-server, channel 0x00000004, errorString CTX "
                                f"SWITCH TIMEOUT, Info 0xc003\n")
                sys.stdout.write("/x/ggml-cuda.cu:117: CUDA error\n")
                st.log("CUDA error: unspecified launch failure")
                sys.stdout.flush()
                if c.get("die_linger_s"):
                    self.close_now()
                    time.sleep(c["die_linger_s"])
                os._exit(134)
            if n in c.get("drop_at", []) and st.take("drop", c.get("drop_max")):
                self.close_now()
                return
            if n in c.get("hang_at", []) and st.take("hang", c.get("hang_max")):
                with (st.dir / "hanging").open("a") as f:
                    f.write(f"{os.getpid()}\n")
                if c.get("hang_with_error"):
                    st.log("CUDA error: unspecified launch failure")
                time.sleep(10_000)
            for s in starts[k:]:
                st.log(f"slot   operator(): id  0 | task {task} | cached n_tokens = {s}, memory_seq_rm [{s}, end)")
            if not c.get("quiet_log"):
                st.log(f"slot init_sampler: id  0 | task {task} | init sampler, took 0.01 ms, tokens: text = {n}, "
                       f"total = {n}")
            time.sleep(c.get("delay_s", 0))
            m = min(b.get("max_tokens", 1), 512)
            st.log(f"slot      release: id  0 | task {task} | stop processing: n_tokens = {n + m}, truncated = 0")
            self.reply(200, {"choices": [{"finish_reason": "length", "message": {"content": "x"}}],
                             "usage": {"prompt_tokens": n, "completion_tokens": m},
                             "timings": {"prompt_n": n, "prompt_ms": 1.0, "predicted_n": m,
                                         "predicted_ms": 1.0}})
            if st.first_answer is None:
                st.first_answer = time.monotonic()
                if c.get("die_idle_after") is not None:
                    threading.Timer(c["die_idle_after"], lambda: os._exit(1)).start()

    return H


def main(argv: list[str]) -> None:
    conf = json.loads(Path(argv[argv.index("--conf") + 1]).read_text())
    # a fake no test process above it has adopted would outlive the test with nothing to stop it: it
    # refuses, and leaves its pid where the kit's alive_fakes reports it
    if adopted_ancestor() is None:
        (Path(conf["state"]) / f"unadopted_{os.getpid()}").write_text(json.dumps(argv))
        print("fake_replay_server: refused: no process above it holds an Adopted span", file=sys.stderr,
              flush=True)
        os._exit(3)
    port = int(argv[argv.index("--port") + 1])
    st = State(conf)
    st.ub = int(argv[argv.index("-ub") + 1]) if "-ub" in argv else 512
    (st.dir / f"argv_{os.getpid()}.json").write_text(json.dumps(argv))
    (st.dir / f"env_{os.getpid()}.json").write_text(json.dumps({k: os.environ[k] for k in ENV_KEYS
                                                                 if k in os.environ}))
    st.log("cmn  common_param: common_params_print_info: build 12992 (a274a3948) with GNU 14.2.0 for Linux x86_64")
    model = argv[argv.index("-m") + 1] if "-m" in argv else "fake.gguf"
    st.log(f"llama_model_loader: loaded meta data with 70 key-value pairs and 912 tensors from {model} "
           f"(version GGUF V3 (latest))")
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(st))
    srv.daemon_threads = True
    st.log("srv  main: server is listening")
    srv.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
