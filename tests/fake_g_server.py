"""A stand-in for llama-server, for tests/test_phase_g.py. No GPU.

Not tests/fake_llama_server.py, the name bench/G_HARNESS.md gives: that path
is an untracked file of the main checkout, excluded in its .git/info/exclude,
and a tracked file there would meet it on checkout.

    python3 tests/fake_g_server.py --conf CONF.json [llama-server's argv]

It answers /health, /props and /v1/chat/completions as bench/retest_runner.py
uses them, and writes to stdout (the runner's server log) the lines
llama-server writes at `-lv 4` that the runner reads: the build, CUDA device
and model lines, each context's `n_ctx_seq` and `n_ubatch` (a second context
in an MTP arm, `--spec-type draft-mtp`), each K/V cache's `K (<type>)`, the
slot line, the speculation lines, and per request `launch_slot_`, `new prompt
... task.n_tokens = N`, `cached n_tokens = S` at every batch start, `created
context checkpoint ... n_tokens = X` at 24, n - 4 - ub and n - 4, a
prompt-processing progress line, `n_gen = ..., tg = ...`, the cumulative
`statistics draft-mtp:` line in an MTP arm, and `stop processing`. A prompt's
tokens are counted from `token_counts` ({text in the request: n}), else its
words.

CONF (JSON):
  state         directory for its records: argv_<pid>.json, bodies.jsonl,
                xid.log (the fake kernel log), counters
  token_counts  {text: n}
  starts        {"<k>": "exit" | "oom" | "xid"}: the k-th server started across
                the test (1-based) exits before it is ready, "oom" after an
                `out of memory` line, "xid" after an Xid 109 naming its pid
                reached xid.log
  rules         a list of {"match": text, "times": n, "do": what, ...}: the
                first `times` requests holding `match`, across every server,
                get `do`:
                  crash   die in prefill (`klog_off`: the kernel log unreadable after;
                          `cuda`: false, without the CUDA error lines; `crash_after_s`, that
                          long after the request's first lines; `wait_received`: first, until
                          this server has received that many requests, warm-ups included;
                          `wait_logged`: until that many other requests have written every
                          line before their answer; `n4`: true, after the n - 4
                          checkpoint line; `n_gen`: true, an `n_gen =` line
                          first); `xid`: codes written to xid.log, with this
                          server's pid (`xid_pid`: "own", default), no pid
                          ("none") or another's ("other"); `xid_delay_s`: the
                          lines reach xid.log that long after the server died
                  hang    never answer
                  orphan  die without answering while a child it forked
                          holds the connection open for `hold_s` (default
                          30), so the client sees no answer and no close; the
                          child's pid is written to `holders`
                  delay   answer after `delay_s`
                  reuse   timings.prompt_n `short` (default 100) fewer, as a
                          cached prefix shows; usage.prompt_tokens stays n
                  batch_off  one batch start one token later
                  degrade    a `Drafts may degrade` line inside the request
  degrade_outside  a `Drafts may degrade` line at startup, outside any request
  n_ubatch_log  the n_ubatch the log claims (default: -ub, else 512)
  cuda_total_mib  the total the CUDA device line gives (default 24123)
  max_tokens    tokens generated (default: the request's max_tokens)
  build         the startup line's `build N (commit)` (default 12992 (a274a3948),
                the stock build's)
  arch_of       Phase N: {a model file's name: the architecture its loader line names}
  opening_of    Phase N: {a model file's name: what the prompt /apply-template renders ends with};
                without it /apply-template answers 404
  d2t_line, d2t_models  Phase N: a line an MTP server logs when its model's name is listed
  m_lines       Phase M: the lines its harness reads besides these, as the #33778
                server writes them: `load_model: loading model '<-m>'`, an MTP
                arm's `creating MTP draft context against the target model
                '<-m>'` (`draft_model`: another path in it, `draft_lines`: how
                many), and per request in an MTP arm `draft acceptance = ...`
                and `acc per pos = (...)` for its task, the shares by position
                `acc_per_pos` ({"<depth>": [...]}, default 0.8 x 0.6^(k-1)),
                a rule's `do: "accpos"` giving its own `acc` (a list, or
                "none" for no line, "twice" for two, "other_task" for the
                previous task's number); the lifetime `#acc rate/pos` line
                then carries other values than any request's
  stream        Phase I: a request with `"stream": true` is answered as the
                #33778 server streams it (tests/fake_stream.py), chunked, with
                timings only when it asked for `timings_per_token` and the
                usage chunk only when it asked for usage; this dict's `think`,
                `hold`, `hold_end` and `pattern` shape it (a rule's own
                `stream` dict over it). Rules for a streamed request, each at
                event `at` (default: the middle):
                  stream_error    an error event there, and the end
                  stream_close    the connection closed there, no [DONE]
                  stream_die      the server exits there
                  stream_untimed  chunk `at` without its timings
                  stream_fall     chunk `at`'s `key` (predicted_n) lowered
                  stream_pings    `n` pings first, `every_s` apart (0.2)
                  stream_pinghang pings every `every_s` from event `at` on,
                                  never answering
                  stream_slow     `delay_s` before every event
                  stream_batch    every event in one HTTP chunk
                  stream_close_dying  the connection closed at `at`, then no
                                  status for any request, and the server
                                  exits `die_after_s` (3) later; `xid`: codes
                                  written to xid.log, naming it, at the close
                  quiet   Phase P: hold the request and log none of it, as one not yet taken
                  hold    Phase P: log the request, then hold it: until the file `until_file`
                          names in the state directory exists (the runner wrapper writes
                          `stop_set` when its arm-run's stop event is set), then answer; with
                          no file, until the server dies
                  after   Phase P: log the request and answer it once the server has received
                          `wait_received` requests
                  die_silent      no status and no line of the request in the
                                  log; the server exits `die_after_s` (0.5) later
                  status_500      no stream: an HTTP 500 with a JSON error, as the
                                  server answers an error that is its first
                                  result, after the request's `new prompt`
                                  line and before any prefill (`xid`: an Xid line
                                  naming the server first, the server living on;
                                  `wait_received` as for crash)
                  status_500_bare the same with no line of the request in the
                                  log, and the server exiting `die_after_s`
                                  later when that is given
                  stream_stall    `n` pings `every_s` apart first, then
                                  nothing, the connection held open
  p_startup_crash  Phase P: {"xid": [...], "cuda": bool, "times": n}: die while loading, before any request
  term_delay_s  serve on that long after a SIGTERM, then exit, as a server slow to stop; the SIGTERM is
                recorded as state/term_<pid>
  term_note     [name, ...]: at a SIGTERM, before anything else, write `sigterm_<pid>.json` in the state
                directory, each name mapped to whether that file existed there then (the order of a
                runner's own events, such as `stop_set`, against its stopping the server)
  p             Phase P: the slot line gives `--parallel`'s slots and kv_unified 'false' when it
                is given (as the build at 4897f076 does), every line of a request names the slot
                its `id_slot` gives (0 without one; every request on slot 0 with `p_slot_ignore`;
                `p_kv_unified` replaces 'false'), a request whose `chat_template_kwargs`
                turn thinking off is answered without reasoning, and an MTP request logs its
                task's `draft acceptance` line
  p_hold        Phase P: {"warmup": text, "order": "fifo" | "lifo", "queue": {kind: n}, "first": bool}: the
                requests that hold `warmup` (the warm-ups) are held until the server has
                received as many as it has slots, and the first non-warm-up requests until it has
                received min(slots, queue) of them (kind `base2`, `mtp4`, ..., the server's
                speculation and slots; the queue the arm-run sends, unbounded by default); each
                group is then answered one request at a time, in the order of arrival ("fifo")
                or its reverse ("lifo"), the next released once the last's answer is written. So
                each group is in flight at once whatever the scheduling. With "first" false only
                the warm-ups are held. Every wait of the fake
                server is bounded: one that runs out writes every thread's stack to
                `fake_timeout` in the state directory and exits 70, and the kit raises
                FakeServerTimeout, an error, never an assertion, but where the wait was the
                runner's to end (a group short of its size, `stop_set` never written: the test
                reads it as the runner's failure, tests/test_phase_p.py's runners_failure)
  q             Phase Q: /props gives the file's default sampling (`q_props` replaces it), each request
                logs its `sampler params` block as `-lv 4` prints it, from the body (`q_params_lie`:
                its top_k one above; `q_params_fixed`: the file's defaults whatever the body says), and
                with LLAMA_TRACE in the server's environment an MTP request logs `accepted x/y draft
                tokens` lines (`q_trace_dead`: none; `q_trace_on_base`: a baseline's too;
                `q_restore_lines`: that many restore lines a request). A response's text carries a word
                from its prompt, temperature, seed, top_k, top_p, min_p and, at a temperature above 0,
                whether drafts are sampled (`--spec-draft-sampling probabilistic`); `q_nondet` adds the
                server's own salt, so no two servers answer alike; `q_pred` adds the prompt the server
                answered before it, the warm-up's included
                Streamed requests get their status line and headers before
                prefill, as the server's begin result sends them
                (server-context.cpp 4300-4308), unless `stream_begin` is
                false in CONF.
"""
from __future__ import annotations

import contextlib
import datetime
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_stream as FS  # noqa: E402
from descent import adopted_ancestor  # noqa: E402

# Phase Q: the GGUF header's sampling, as /props gives it for a request that names none
Q_DEFAULTS = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.05}
# llama.cpp's other sampling defaults, as its /props gives them (common/common.h)
Q_OTHER = {"repeat_last_n": 64, "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
           "dry_multiplier": 0.0, "dry_base": 1.75, "xtc_probability": 0.0, "xtc_threshold": 0.1, "typical_p": 1.0,
           "top_n_sigma": -1.0, "mirostat": 0}


def q_word(*parts) -> str:
    import hashlib
    return "w%x" % (int(hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:8], 16) % 0xffff)


def batch_starts(n: int, user_start: int, ub: int, n_batch: int = 2048) -> list[int]:
    offs = [min(n_batch, 4 + ub), 4]
    starts, pos = [], 0
    while pos < n:
        starts.append(pos)
        start = pos
        while pos < n and pos - start < n_batch:
            pos += 1
            if pos == user_start:
                break
            if any(n == pos + o for o in offs):
                break
    return starts


def counter(state: Path, name: str) -> int:
    """Increment and return a counter shared by every server of the test."""
    f = state / f"count_{name}"
    with open(state / "count.lock", "a") as lk:
        import fcntl
        fcntl.flock(lk, fcntl.LOCK_EX)
        n = int(f.read_text()) + 1 if f.exists() else 1
        f.write_text(str(n))
    return n


class Server:
    def __init__(self, conf: dict, argv: list[str]):
        self.conf = conf
        self.argv = argv
        self.state = Path(conf["state"])
        self.lock = threading.Lock()
        self.task = 0
        self.received = 0
        self.logged = 0
        self.cv = threading.Condition()
        self.groups: dict = {}
        self.ns = int(argv[argv.index("--parallel") + 1]) if "--parallel" in argv else 1
        self.t0 = time.monotonic()
        self.ub = int(argv[argv.index("-ub") + 1]) if "-ub" in argv else 512
        self.ctx = int(argv[argv.index("-c") + 1]) if "-c" in argv else 4096
        self.ctk = argv[argv.index("-ctk") + 1] if "-ctk" in argv else "f16"
        self.mtp = "--spec-type" in argv and argv[argv.index("--spec-type") + 1] == "draft-mtp"
        self.depth = int(argv[argv.index("--spec-draft-n-max") + 1]) if "--spec-draft-n-max" in argv else 0
        self.model = argv[argv.index("-m") + 1] if "-m" in argv else "fake.gguf"
        self.stats = [0, 0, 0, 0, 0, 0]   # b, g, a, gen drafts, gen tokens, acc tokens
        # Phase Q: the draft sampling, LLAMA_TRACE, the prompt answered last and the server's salt
        self.prob = "--spec-draft-sampling" in argv and argv[argv.index("--spec-draft-sampling") + 1] == "probabilistic"
        self.trace = bool(os.environ.get("LLAMA_TRACE"))
        self.prev_prompt = None
        self.salt = f"{os.getpid()}.{time.monotonic_ns()}" if conf.get("q_nondet") else ""

    def log(self, msg: str) -> None:
        dt = time.monotonic() - self.t0
        m, s = divmod(dt, 60)
        sys.stdout.write(f"0.{int(m):02d}.{int(s):02d}{int((s % 1) * 1e3):03d} I {msg}\n")
        sys.stdout.flush()

    def startup(self) -> None:
        c = self.conf
        self.log(f"cmn  common_param: common_params_print_info: build {c.get('build', '12992 (a274a3948)')} "
                 f"with GNU 14.2.0 for Linux x86_64")
        self.log(f"cmn  common_param:   - CUDA0   : NVIDIA GeForce RTX 3090 ({c.get('cuda_total_mib', 24123)} MiB, "
                 f"23843 MiB free)")
        if c.get("m_lines"):
            self.log(f"srv    load_model: loading model '{self.model}'")
        self.log(f"llama_model_loader: loaded meta data with 70 key-value pairs and 912 tensors from {self.model} "
                 f"(version GGUF V3 (latest))")
        # Phase N: the architecture of the file loaded, by the file's name, and the line a server logs
        # when it trims its draft vocabulary
        arch = (c.get("arch_of") or {}).get(Path(self.model).name)
        if arch:
            self.log(f"llama_model_loader: - kv   0:                       general.architecture str              = "
                     f"{arch}")
        if self.mtp and c.get("d2t_line") and Path(self.model).name in (c.get("d2t_models") or []):
            self.log(f"load_tensors: {c['d2t_line']}")
        if c.get("degrade_outside"):
            self.log("spec common_specu: Drafts may degrade: the draft context missed prompt positions")
        ubl = c.get("n_ubatch_log", self.ub)
        contexts = [(self.ctk, 10), ("f16", 1)] if self.mtp else [(self.ctk, 10)]
        for i, (kt, layers) in enumerate(contexts):
            self.log("llama_context: constructing llama_context")
            self.log(f"llama_context: n_ctx_seq             = {self.ctx}")
            self.log(f"llama_context: n_ubatch              = {ubl}")
            self.log(f"llama_kv_cache: size =  170.00 MiB ( {self.ctx} cells,  {layers} layers,  1/1 seqs), "
                     f"K ({kt}):   85.00 MiB, V ({kt}):   85.00 MiB")
            self.log(f"llama_kv_cache: size =   42.50 MiB ( {self.ctx} cells,  {layers} layers,  1/1 seqs), "
                     f"K ({kt}):   42.50 MiB, V ({kt}):    0.00 MiB")
        if self.mtp and c.get("m_lines"):
            for _ in range(c.get("draft_lines", 1)):
                self.log(f"common_speculative_init_result: creating MTP draft context against the target model "
                         f"'{c.get('draft_model', self.model)}'")
        if self.mtp:
            self.log("spec common_specu: adding speculative implementation 'draft-mtp'")
            self.log(f"spec common_specu: - n_max={self.depth}, n_min=1, p_min=0.00, n_embd=8192, backend_sampling=1")
            self.log("srv  load_model: speculative decoding context initialized")
        # Phase P: a crash while loading, before any request (`p_startup_crash`: {"xid": [...], "cuda": bool})
        sc = c.get("p_startup_crash")
        if sc and counter(self.state, "p_startup_crash") <= sc.get("times", 1):
            self.write_xid(sc.get("xid", [109]), "own")
            if sc.get("cuda", False):
                self.log("CUDA error: unspecified launch failure")
            sys.stdout.flush()
            os._exit(134)
        if c.get("p") and "--parallel" in self.argv:
            ns = int(self.argv[self.argv.index("--parallel") + 1])
            self.log(f"srv          init: initializing, n_slots = {ns}, n_ctx_slot = {self.ctx // ns}, "
                     f"kv_unified = '{c.get('p_kv_unified', 'false')}'")
        else:
            self.log(f"srv          init: initializing, n_slots = 1, n_ctx_slot = {self.ctx}, kv_unified = 'true'")

    def rule_for(self, text: str):
        for i, r in enumerate(self.conf.get("rules", [])):
            if r["match"] in text and counter(self.state, f"rule{i}") <= r.get("times", 1):
                return r
        return None

    def ntokens(self, text: str) -> int:
        for u, n in self.conf.get("token_counts", {}).items():
            if u in text:
                return n
        return len(text.split())

    def timed_out(self, what: str) -> None:
        """A bounded wait ran out: every thread's stack to `fake_timeout`, then exit 70; the kit raises an error."""
        import faulthandler
        with (self.state / "fake_timeout").open("a") as f:
            f.write(f"fake server {os.getpid()}: {what}\n")
            f.flush()
            faulthandler.dump_traceback(file=f, all_threads=True)
        os._exit(70)

    def wait_for(self, ok, what: str, limit: float = 60.0, poll: float | None = None) -> None:
        """Until ok() holds, read under the condition; `poll` for a state the condition is not told of (a file)."""
        end = time.monotonic() + limit
        with self.cv:
            while not ok():
                left = end - time.monotonic()
                if left <= 0:
                    self.timed_out(what() if callable(what) else what)
                self.cv.wait(left if poll is None else min(left, poll))

    def count(self, name: str) -> None:
        with self.cv:
            setattr(self, name, getattr(self, name) + 1)
            self.cv.notify_all()

    def wait_received(self, rule: dict) -> None:
        """Until this server has received `wait_received` requests, warm-ups included."""
        k = rule.get("wait_received", 0)
        self.wait_for(lambda: self.received >= k, lambda: f"received {self.received} of the {k} waited for")

    def wait_logged(self, rule: dict) -> None:
        """Until `wait_logged` requests have written every line before their answer."""
        k = rule.get("wait_logged", 0)
        self.wait_for(lambda: self.logged >= k, lambda: f"{self.logged} logged of the {k} waited for")

    def hold(self, text: str):
        """`p_hold`'s barrier: the group's token once this request may answer, None outside every group."""
        h = self.conf.get("p_hold")
        if not h:
            return None
        warm = h["warmup"] in text
        if not warm and h.get("first") is False:
            return None
        name = "warmup" if warm else "first"
        kind = f"{'mtp' if self.mtp else 'base'}{self.ns}"
        size = self.ns if warm else min(self.ns, (h.get("queue") or {}).get(kind, self.ns))
        with self.cv:
            g = self.groups.setdefault(name, {"n": 0, "next": 0})
            me = g["n"]
            g["n"] += 1
            self.cv.notify_all()
            if me >= size:
                return None
            # the group's order of arrival, which a test reads against the order the answers came in
            with (self.state / "held.jsonl").open("a") as f:
                f.write(json.dumps({"pid": os.getpid(), "group": name, "index": me, "text": text}) + "\n")
        order = list(range(size)) if h.get("order", "fifo") == "fifo" else list(range(size))[::-1]
        self.wait_for(lambda: g["n"] >= size and order[g["next"]] == me,
                      lambda: f"the {name} group: {g['n']} of {size} arrived, {g['next']} answered")
        with (self.state / "held.jsonl").open("a") as f:
            f.write(json.dumps({"pid": os.getpid(), "group": name, "answers": me}) + "\n")
        return g

    def release(self, g) -> None:
        if g is not None:
            with self.cv:
                g["next"] += 1
                self.cv.notify_all()

    def write_xid(self, codes: list[int], who: str, delay: float = 0, server_pid: int | None = None) -> None:
        server_pid = server_pid or os.getpid()
        if delay:
            # a child that outlives this server by `delay` seconds writes them, as a
            # journal that has not yet written the kernel's line would show it late
            if os.fork():
                return
            os.setsid()
            os.closerange(3, 1024)      # not the client's connection: the server's death closes it
            time.sleep(delay)
            self.write_xid(codes, who, server_pid=server_pid)
            os._exit(0)
        now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        with (self.state / "xid.log").open("a") as f:
            for code in codes:
                if who == "none":
                    f.write(f"{now} host kernel: NVRM: Xid (PCI:0000:01:00): {code}, GPU has fallen off the bus.\n")
                else:
                    pid = server_pid if who == "own" else 1
                    f.write(f"{now} host kernel: NVRM: Xid (PCI:0000:01:00): {code}, pid={pid}, name=llama-server, "
                            f"channel 0x00000004, errorString CTX SWITCH TIMEOUT, Info 0xc003\n")


def make_handler(sv: Server):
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
                out = {"model_path": sv.model, "n_ctx": sv.ctx}
                if sv.conf.get("q"):
                    out["default_generation_settings"] = {"params": {**Q_DEFAULTS, **Q_OTHER,
                                                                     **(sv.conf.get("q_props") or {})},
                                                          "n_ctx": sv.ctx}
                self.reply(200, out)
            else:
                self.reply(404, {"error": "no"})

        def do_POST(self):
            if getattr(sv, "dying", False):
                # a server on its way down: the connection closes with no status line
                self.close_connection = True
                return
            n = int(self.headers.get("Content-Length") or 0)
            b = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/v1/chat/completions":
                self.held = None
                try:
                    self.chat(b)
                finally:
                    # `p_hold`: the next of this request's group answers once this one's answer is written
                    sv.release(self.held)
            elif self.path == "/apply-template" and (sv.conf.get("opening_of") or {}).get(Path(sv.model).name) is not None:
                # Phase N: the prompt this server renders, ending with its file's template's opening
                msgs = b.get("messages") or []
                body = "".join(f"<|im_start|>{m.get('role')}\n{m.get('content')}<|im_end|>\n" for m in msgs)
                # Phase P: with the template variable off, an empty think block: Qwen4's template (its
                # header's, sha256 50383841...) closes the opening's `<think>` at once, `<think></think>`
                off = sv.conf.get("p") and (b.get("chat_template_kwargs") or {}).get("enable_thinking") is False
                self.reply(200, {"prompt": body + sv.conf["opening_of"][Path(sv.model).name]
                                 + ("</think>" if off else "")})
            else:
                self.reply(404, {"error": "no"})

        def chat(self, b: dict) -> None:
            c = sv.conf
            # Phase P: the request's slot, and whether thinking is off
            sid = int(b.get("id_slot", 0)) if c.get("p") and not c.get("p_slot_ignore") else 0
            self.think_off = bool(c.get("p")) and (b.get("chat_template_kwargs") or {}).get("enable_thinking") is False
            with (sv.state / "bodies.jsonl").open("a") as f:
                f.write(json.dumps({"pid": os.getpid(), **b}) + "\n")
            sv.count("received")
            text = "\n".join(m["content"] for m in b["messages"])
            n = sv.ntokens(text)
            rule = sv.rule_for(text)
            do = rule["do"] if rule else None
            if do == "quiet":
                # Phase P: a request held and never logged, as one the server has not yet taken, until the server
                # dies (a crash elsewhere ends the process)
                sv.wait_for(lambda: False, "held unlogged until the server died, which it did not",
                            limit=rule.get("limit_s", 300.0))
            if do == "die_silent":
                threading.Timer(rule.get("die_after_s", 0.5), lambda: os._exit(134)).start()
                self.close_connection = True
                return
            if do == "status_500_bare":
                if rule.get("die_after_s") is not None:
                    threading.Timer(rule["die_after_s"], lambda: os._exit(134)).start()
                self.reply(500, {"error": {"code": 500, "message": "fake failure", "type": "server_error"}})
                return
            self.began = False
            if b.get("stream") and do != "status_500" and c.get("stream_begin", True):
                self.begin()
            with sv.lock:
                task = sv.task
                sv.task += 1
            if c.get("q"):
                temp = float(b.get("temperature", Q_DEFAULTS["temperature"]))
                top_k = int(b.get("top_k", Q_DEFAULTS["top_k"]))
                lk = Q_DEFAULTS["top_k"] if c.get("q_params_fixed") else top_k + (1 if c.get("q_params_lie") else 0)
                sv.log(f"slot launch_slot_: id  {sid} | task {task} | sampler params: \n"
                       "\trepeat_last_n = 64, repeat_penalty = 1.000, frequency_penalty = 0.000, presence_penalty = 0.000\n"
                       f"\ttop_k = {lk}, top_p = {float(b.get('top_p', Q_DEFAULTS['top_p'])):.3f}, "
                       f"min_p = {float(b.get('min_p', Q_DEFAULTS['min_p'])):.3f}, xtc_probability = 0.000, "
                       f"xtc_threshold = 0.100, typical_p = 1.000, top_n_sigma = -1.000, temp = {temp:.3f}")
                prompt = "\n".join(m["content"] for m in b["messages"])
                key = [prompt, temp, b.get("seed"), b.get("top_k"), b.get("top_p"), b.get("min_p"),
                       sv.prob if temp > 0 else "", sv.salt]
                if c.get("q_pred"):
                    key.append(sv.prev_prompt)
                self.q_word = q_word(*key)
                sv.prev_prompt = prompt
            sv.log(f"slot launch_slot_: id  {sid} | task {task} | processing task, is_child = 0")
            sv.log(f"slot   operator(): id  {sid} | task {task} | new prompt, n_ctx_slot = {sv.ctx}, n_keep = 0, "
                   f"task.n_tokens = {n}")
            if do == "status_500":
                # an error as the first result: no prefill, no checkpoint
                sv.wait_received(rule)
                if rule.get("xid"):
                    sv.write_xid(rule["xid"], "own")
                self.reply(500, {"error": {"code": 500, "message": "fake failure", "type": "server_error"}})
                return
            starts = batch_starts(n, c.get("user_start", 24), sv.ub)
            if do == "batch_off" and len(starts) > 2:
                starts[2] += 1
            ckpts = sorted({x for x in (24, n - 4 - sv.ub, n - 4) if 0 < x < n})
            if do == "crash":
                # Phase P: `wait_received` and `wait_logged` hold the crash until the requests sent with it are
                # received and logged; `crash_after_s` is a sleep a test that asserts an order may not rest on
                sv.wait_received(rule)
                sv.wait_logged(rule)
                time.sleep(rule.get("crash_after_s", 0))
                # prefill up to the batch before the last two, then the checkpoint line if asked
                for s in starts[:-2] if not rule.get("n4") else starts:
                    sv.log(f"slot   operator(): id  {sid} | task {task} | cached n_tokens = {s}, memory_seq_rm [{s}, end)")
                if rule.get("n4"):
                    for x in ckpts:
                        sv.log(f"slot create_check: id  {sid} | task {task} | created context checkpoint 1 of 32 "
                               f"(pos_min = {x - 1}, pos_max = {x - 1}, n_tokens = {x}, size = 63.094 MiB)")
                if rule.get("n_gen"):
                    sv.log(f"slot print_timing: id  {sid} | task {task} | n_gen =    100, tg = 129.38 t/s")
                sv.write_xid(rule.get("xid", [109]), rule.get("xid_pid", "own"), rule.get("xid_delay_s", 0))
                if rule.get("klog_off"):
                    # Phase P: from now on the kernel log cannot be read (the test's BENCH_KERNEL_LOG_CMD looks)
                    (sv.state / "klog_off").write_text("")
                # Phase P: `cuda: false` dies without the CUDA error lines a real Xid 109 crash ends with
                if rule.get("cuda", True):
                    sys.stdout.write("/x/ggml-cuda.cu:117: CUDA error\n")
                    sv.log("CUDA error: unspecified launch failure")
                sys.stdout.flush()
                os._exit(134)
            for s in starts:
                sv.log(f"slot   operator(): id  {sid} | task {task} | cached n_tokens = {s}, memory_seq_rm [{s}, end)")
            sv.log(f"slot update_slots: id  {sid} | task {task} | prompt processing progress, n_tokens = {n}, "
                   f"batch.n_tokens = {n}, progress = 1.000000")
            for x in ckpts:
                sv.log(f"slot create_check: id  {sid} | task {task} | created context checkpoint 1 of 32 "
                       f"(pos_min = {x - 1}, pos_max = {x - 1}, n_tokens = {x}, size = 63.094 MiB)")
            # every line before the answer is written: what a crash's `wait_logged` counts
            sv.count("logged")
            if do == "degrade":
                sv.log("spec common_specu: Drafts may degrade: the draft context missed prompt positions")
            if do == "hang":
                with (sv.state / "hanging").open("a") as f:
                    f.write(f"{os.getpid()}\n")
                time.sleep(10_000)
            if do == "orphan":
                sys.stdout.flush()
                keep = self.connection.fileno()
                child = os.fork()
                if child == 0:
                    # the connection alone: not the listening socket, which the next server binds
                    os.closerange(3, keep)
                    os.closerange(keep + 1, 1024)
                    time.sleep(rule.get("hold_s", 30))
                    os._exit(0)
                with (sv.state / "holders").open("a") as f:
                    f.write(f"{child}\n")
                os._exit(134)
            if do == "hold":
                until = rule.get("until_file")
                if until:
                    sv.wait_for(lambda: (sv.state / until).exists(), f"held until {until}, which was not written",
                                limit=rule.get("limit_s", 120.0), poll=0.02)
                else:
                    # until the server dies: a crash elsewhere ends the process
                    sv.wait_for(lambda: False, "held until the server died, which it did not",
                                limit=rule.get("limit_s", 300.0))
            if do == "after":
                sv.wait_received(rule)
            self.held = sv.hold(text)
            if do == "delay":
                time.sleep(rule.get("delay_s", 1))
            m = c.get("max_tokens", b.get("max_tokens", 16))
            sv.log(f"slot print_timing: id  {sid} | task {task} | n_gen =    {m}, tg = 129.38 t/s, tg_3s = 129.71 t/s")
            timings = {"prompt_n": n, "prompt_ms": 12.5, "predicted_n": m, "predicted_ms": 100.0,
                       "predicted_per_second": 10.0 * m}
            if sv.mtp:
                g = m // 2
                a = g * 3 // 4
                st = sv.stats
                st[0] += 1
                st[1] += g
                st[2] += g
                st[3] += g
                st[4] += g * sv.depth
                st[5] += a
                timings.update(draft_n=g * sv.depth, draft_n_accepted=a)
                if c.get("m_lines") or c.get("p"):
                    q = (c.get("acc_per_pos") or {}).get(str(sv.depth)) or \
                        [round(0.8 * 0.6 ** k, 3) for k in range(sv.depth)]
                    acc = rule.get("acc") if do == "accpos" else q
                    lines = 0 if acc == "none" else 2 if acc == "twice" else 1
                    t = task - 1 if acc == "other_task" else task
                    if not isinstance(acc, list):
                        acc = q
                    sv.log(f"slot print_timing: id  {sid} | task {t} | draft acceptance = {a / max(1, g * sv.depth):.5f} "
                           f"(  {a} accepted /   {g * sv.depth} generated), mean len =  1.80")
                    for _ in range(lines):
                        sv.log(f"slot print_timing: id  {sid} | task {t} |      acc per pos = "
                               f"({', '.join(f'{x:.3f}' for x in acc)})")
                if c.get("q") and sv.trace and not c.get("q_trace_dead"):
                    for _ in range(3):
                        sv.log(f"slot update_slots: id  {sid} | task {task} | accepted  1/ {sv.depth} draft tokens")
                    for _ in range(int(c.get("q_restore_lines", 0))):
                        sv.log(f"slot update_slots: id  {sid} | task {task} | accepted  0/ {sv.depth} draft tokens "
                               f"(restore checkpoint)")
                sv.log(f"spec common_specu: statistics        draft-mtp: #calls(b,g,a) = {st[0]:4d} {st[1]:6d} "
                       f"{st[2]:6d}, #gen drafts = {st[3]:6d}, #acc drafts = {st[5]:6d}, #gen tokens = {st[4]:6d}, "
                       f"#acc tokens = {st[5]:6d}, #mean acc len = 1.80, #acc rate/pos = "
                       f"({', '.join(['0.111'] * sv.depth) if c.get('m_lines') else '0.800'}), "
                       f"dur(b,g,a) = 0.007, 82.188, 0.262 ms")
            if c.get("q") and sv.trace and not sv.mtp and c.get("q_trace_on_base"):
                sv.log(f"slot update_slots: id  {sid} | task {task} | accepted  1/ 1 draft tokens")
            sv.log(f"slot      release: id  {sid} | task {task} | stop processing: n_tokens = {n + m}, truncated = 0")
            timings["prompt_n"] = n - rule.get("short", 100) if do == "reuse" else n
            if b.get("stream"):
                self.stream(b, m, n, rule)
                return
            self.reply(200, {"choices": [{"finish_reason": "length",
                                          "message": {"content": "x " * 4,
                                                      "reasoning_content": "" if self.think_off else "think"}}],
                             "usage": {"prompt_tokens": n, "completion_tokens": m},
                             "timings": timings})

        def begin(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.flush()
            self.began = True

        def write_chunk(self, data: bytes) -> None:
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def stream(self, b: dict, m: int, n: int, rule) -> None:
            """Phase I: the response as the #33778 server streams it, and a rule's fault."""
            sc = {**(sv.conf.get("stream") or {}), **((rule or {}).get("stream") or {})}
            ev = FS.build(m, sv.depth if sv.mtp else 0, think=sc.get("think"),
                          no_reasoning=getattr(self, "think_off", False), hold=tuple(sc.get("hold", ())),
                          hold_end=sc.get("hold_end", 0), pattern=sc.get("pattern"), utf8=bool(sc.get("utf8")),
                          timings=bool(b.get("timings_per_token")),
                          include_usage=bool((b.get("stream_options") or {}).get("include_usage")), prompt_n=n)
            word = getattr(self, "q_word", None)
            if word:
                # Phase Q: the response's text carries its word, every token's
                import re
                for e in ev:
                    for ch in (e.get("choices") or []) if isinstance(e, dict) else []:
                        d = ch.get("delta") or {}
                        for k in ("reasoning_content", "content"):
                            if isinstance(d.get(k), str):
                                d[k] = re.sub(r"\b([rc])(\d+)", lambda mm: f"{mm[1]}{word}{mm[2]}", d[k])
            do = rule["do"] if rule else None
            at = (rule or {}).get("at", len(ev) // 2)
            if do in ("stream_untimed", "stream_fall"):
                c = [e for e in ev if isinstance(e, dict)][at]
                if do == "stream_untimed":
                    c.pop("timings", None)
                else:
                    c["timings"][rule.get("key", "predicted_n")] = 0
            if do == "stream_error":
                ev = ev[:at] + [("error", {"code": 500, "message": "fake failure", "type": "server_error"})]
            if do in ("stream_pings", "stream_stall"):
                ev = [":"] * rule.get("n", 2) + ev
            if not self.began:
                self.begin()
            if do == "stream_batch":
                self.write_chunk(b"".join(FS.encode(ev)))
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return
            if do == "stream_close_dying":
                for raw in FS.encode(ev[:at]):
                    self.write_chunk(raw)
                if rule.get("xid"):
                    sv.write_xid(rule["xid"], "own")
                sv.dying = True
                threading.Timer(rule.get("die_after_s", 3), lambda: os._exit(134)).start()
                self.close_connection = True
                return
            for i, raw in enumerate(FS.encode(ev)):
                if do == "stream_close" and i == at:
                    self.close_connection = True
                    return
                if do == "stream_die" and i == at:
                    sys.stdout.flush()
                    os._exit(134)
                if do == "stream_pinghang" and i == at:
                    while True:
                        self.write_chunk(b":\n\n")
                        time.sleep(rule.get("every_s", 0.2))
                if do in ("stream_pings", "stream_stall") and raw == b":\n\n":
                    time.sleep(rule.get("every_s", 0.2))
                if do == "stream_stall" and raw != b":\n\n":
                    time.sleep(10_000)
                if do == "stream_slow":
                    time.sleep(rule.get("delay_s", 0.03))
                self.write_chunk(raw)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    return H


def main(argv: list[str]) -> None:
    conf = json.loads(Path(argv[argv.index("--conf") + 1]).read_text())
    # a fake no test process above it has adopted would outlive the test with nothing to stop it: it
    # refuses, and leaves its pid where the kit's alive_fakes reports it
    if adopted_ancestor() is None:
        (Path(conf["state"]) / f"unadopted_{os.getpid()}").write_text(json.dumps(argv))
        print("fake_g_server: refused: no process above it holds an Adopted span", file=sys.stderr, flush=True)
        os._exit(3)
    port = int(argv[argv.index("--port") + 1])
    sv = Server(conf, argv)
    (sv.state / f"argv_{os.getpid()}.json").write_text(json.dumps(argv))
    k = counter(sv.state, "starts")
    what = conf.get("starts", {}).get(str(k))
    sv.startup()
    if what == "oom":
        sv.log("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 512.00 MiB on device 0: cudaMalloc failed: "
               "out of memory")
    if what == "xid":
        sv.write_xid([109], "own")
    if what in ("exit", "oom", "xid"):
        os._exit(1)
    if conf.get("term_delay_s") or conf.get("term_note"):
        import signal

        def on_term(*_):
            # the SIGTERM a runner's stop sends, recorded: a server that dies with its runner (bench/pdeath_exec.py's
            # SIGKILL) gets none
            (sv.state / f"term_{os.getpid()}").write_text("")
            if conf.get("term_note"):
                (sv.state / f"sigterm_{os.getpid()}.json").write_text(
                    json.dumps({n: (sv.state / n).exists() for n in conf["term_note"]}))
            if conf.get("term_delay_s"):
                threading.Timer(conf["term_delay_s"], lambda: os._exit(0)).start()
            else:
                os._exit(0)
        signal.signal(signal.SIGTERM, on_term)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(sv))
    srv.daemon_threads = True
    sv.log("srv  main: server is listening")
    with contextlib.suppress(KeyboardInterrupt):
        srv.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
