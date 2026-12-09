"""bench/i_stream.py (bench/I_HARNESS.md, item 1): the reader of a streamed
response, on streams tests/fake_stream.py builds by the #33778 server's rules.
No server, no network."""
from __future__ import annotations

import copy
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import fake_stream as F  # noqa: E402


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _load(ROOT / "bench" / "i_stream.py", "i_stream_under_test")
ARMS = {"baseline": 0, "depth 1": 1, "depth 2": 2}


def read(events, dt=1.0):
    return S.read(F.lines(events, dt))


def nth(events, i):
    """The i-th chunk (dict event) of a list of events; negative from the end."""
    ch = [e for e in events if isinstance(e, dict)]
    return ch[i]


def chunk_pos(events, i):
    """The index in `events` of chunk i."""
    idx = [k for k, e in enumerate(events) if isinstance(e, dict)]
    return idx[i]


def timed_partials(events):
    """Chunk indices of the partial results' chunks with timings."""
    ch = [e for e in events if isinstance(e, dict)]
    return [i for i, c in enumerate(ch) if "timings" in c and c.get("choices")
            and c["choices"][0].get("finish_reason") is None]


def three(xs):
    """The first, a middle and the last element."""
    return [xs[0], xs[len(xs) // 2], xs[-1]]


class AClean(unittest.TestCase):
    def test_each_arm_at_each_length_passes(self):
        for arm, d in ARMS.items():
            for n in (1, 2, 40, 511, 512, 513, 1023, 1024, 1025, 2047, 2048):
                r = read(F.build(n, d))
                self.assertEqual(r["problems"], [], (arm, n))
                self.assertTrue(r["answered"], (arm, n))
                self.assertEqual(r["closing"]["usage"]["completion_tokens"], n)
                self.assertEqual(r["steps"][-1][0], n)
                self.assertTrue(r["role_chunk"])

    def test_held_tokens_anywhere_pass_and_are_counted(self):
        for d in ARMS.values():
            for hold, hold_end in (((1,), 0), ((5, 6, 7), 0), ((300,), 2), ((), 3), ((511, 512), 0)):
                r = read(F.build(600, d, hold=hold, hold_end=hold_end))
                self.assertEqual(r["problems"], [], (d, hold, hold_end))
                # the first token's result keeps its role chunk, which carries its timings
                want = len(set(hold) - {1}) + hold_end
                self.assertEqual(r["tokens_without_chunk"], want, (d, hold, hold_end))

    def test_a_response_cut_inside_its_reasoning_closes_with_a_lone_reasoning_chunk(self):
        """Cut at the cap inside the reasoning while the text ends on the start of `</think>`,
        which the parser holds until the whole parse (common/peg-parser.cpp): the last token's
        text arrives in one closing chunk of reasoning alone."""
        for arm, d in ARMS.items():
            for n in (511, 2048):
                ev = F.build(n, d, think=n, hold_end=1)
                closing = F.chunks_of(ev)[-3]
                self.assertEqual(list(closing["choices"][0]["delta"]), ["reasoning_content"], (arm, n))
                self.assertNotIn("timings", closing)
                r = read(ev)
                self.assertEqual(r["problems"], [], (arm, n))
                self.assertEqual(r["content"], "", (arm, n))
                self.assertEqual(r["tokens_without_chunk"], 1, (arm, n))

    def test_a_first_token_that_makes_no_result_leaves_no_role_chunk(self):
        """A first token ending inside a multibyte character makes no result; the role chunk
        belongs to the result of n_decoded 1, so the stream has none, and its first chunk with
        timings carries predicted_n 2."""
        for arm, d in ARMS.items():
            # one token, or a four-byte character over three byte tokens: two without a result
            for none in (1, 2):
                for n in (3, 40, 600):
                    ev = F.build(n, d, first_none=none)
                    first = next(c for c in F.chunks_of(ev) if "timings" in c)
                    self.assertEqual(first["timings"]["predicted_n"], none + 1, (arm, n, none))
                    r = read(ev)
                    self.assertEqual(r["problems"], [], (arm, n, none))
                    self.assertFalse(r["role_chunk"], (arm, n, none))
                    self.assertEqual(r["tokens_without_chunk"], none, (arm, n, none))

    def test_nothing_after_done_or_an_error_event_is_read(self):
        for arm, d in ARMS.items():
            ev = F.build(600, d)
            extra = [F.chunk({"content": "late"}, timings={"predicted_n": 1, "predicted_ms": 0.5})]
            r = read(ev + extra)
            self.assertEqual(r["problems"], [], arm)
            self.assertEqual(r["chunks_timed"], read(ev)["chunks_timed"], arm)
            cut = len(ev) // 2
            err = ev[:cut] + [("error", {"code": 500})] + ev[cut:]
            r = read(err)
            self.assertEqual(r["chunks_timed"] + r["chunks_untimed"], len(F.chunks_of(ev[:cut])), arm)
            self.assertFalse(r["answered"], arm)

    def test_a_ping_anywhere_is_skipped(self):
        ev = F.build(600, 2)
        n = len(ev)
        for at in (0, 1, n // 2, n - 3, n - 2, n - 1):
            e = list(ev)
            e.insert(at, ":")
            r = read(e)
            self.assertEqual(r["problems"], [], at)
            self.assertEqual(r["pings"], 1, at)
            self.assertEqual([x[:4] for x in r["steps"]], [x[:4] for x in read(ev)["steps"]], at)

    def test_the_text_is_rebuilt_across_the_token_that_ends_the_reasoning(self):
        for d in ARMS.values():
            r = read(F.build(30, d, think=10))
            self.assertEqual(r["reasoning_content"], "".join(f"r{i} " for i in range(1, 11)) + "z ")
            self.assertEqual(r["content"], "".join(f"c{i} " for i in range(11, 31)))
            # the boundary token's result is two chunks, the first without timings
            r = read(F.build(30, d, think=10, hold=(12, 13)))
            self.assertEqual(r["content"], "".join(f"c{i} " for i in range(11, 31)))
            self.assertEqual(r["problems"], [])


class TheRules(unittest.TestCase):
    """Each rule breached at the first, a middle and the last place it can be, in every arm."""

    def refused(self, events, text, msg=None):
        r = read(events)
        self.assertTrue(any(text in p for p in r["problems"]), (msg, text, r["problems"]))
        return r

    def test_an_error_event_is_not_answered(self):
        for arm, d in ARMS.items():
            ev = F.build(600, d)
            for at in three(list(range(1, len(ev) - 1))):
                e = ev[:at] + [("error", {"code": 500, "message": "x", "type": "server_error"})]
                r = self.refused(e, "an error event", (arm, at))
                self.assertFalse(r["answered"])
                self.assertIsNotNone(r["error"])

    def test_a_stream_cut_before_done_is_not_answered(self):
        for arm, d in ARMS.items():
            ev = F.build(600, d)
            for at in (1, len(ev) // 2, len(ev) - 1):
                r = self.refused(ev[:at], "no `data: [DONE]`", (arm, at))
                self.assertFalse(r["answered"])
            self.assertTrue(read(ev)["answered"])

    def test_the_closing_events_in_order(self):
        for arm, d in ARMS.items():
            ev = F.build(600, d)
            fin, use = len(ev) - 3, len(ev) - 2
            cases = {
                "no finish_reason chunk": ev[:fin] + ev[fin + 1:],
                "no usage chunk": ev[:use] + ev[use + 1:],
                "usage before finish_reason": ev[:fin] + [ev[use], ev[fin]] + ev[-1:],
                "two finish_reason chunks": ev[:fin] + [ev[fin], ev[fin]] + ev[use:],
                "a chunk after the usage chunk": ev[:-1] + [F.chunk({"content": "x"})] + ev[-1:],
                "a chunk between finish and usage": ev[:use] + [F.chunk({"content": "x"})] + ev[use:],
            }
            for name, e in cases.items():
                self.refused(e, "the closing events are not one finish_reason chunk", (arm, name))

    def test_the_finish_reason_chunk_carries_neither_usage_nor_timings(self):
        for arm, d in ARMS.items():
            for key in ("usage", "timings"):
                ev = copy.deepcopy(F.build(600, d))
                nth(ev, -2)[key] = dict(nth(ev, -1)[key])
                self.refused(ev, "the finish_reason chunk", (arm, key))

    def test_the_usage_chunk_carries_both(self):
        for arm, d in ARMS.items():
            for key in ("usage", "timings"):
                ev = copy.deepcopy(F.build(600, d))
                del nth(ev, -1)[key]
                self.refused(ev, "the usage chunk", (arm, key))

    def test_every_chunk_with_timings_has_predicted_n_and_predicted_ms(self):
        for arm, d in ARMS.items():
            base = F.build(600, d)
            for key in ("predicted_n", "predicted_ms"):
                for i in three(F.timed_indices(base)):
                    ev = copy.deepcopy(base)
                    del nth(ev, i)["timings"][key]
                    self.refused(ev, f"chunk {i}'s timings lack predicted_n or predicted_ms", (arm, key, i))
                ev = copy.deepcopy(base)
                nth(ev, 3)["timings"][key] = "12"
                self.refused(ev, "chunk 3's timings lack predicted_n or predicted_ms", (arm, key))

    def test_the_draft_counters_both_or_neither_and_once_there_always(self):
        for d in (1, 2):
            base = F.build(600, d)
            drafted = [i for i in F.timed_indices(base) if "draft_n" in nth(base, i)["timings"]]
            self.assertNotIn(F.timed_indices(base)[0], drafted)     # the first token drafts nothing
            for key in ("draft_n", "draft_n_accepted"):
                for i in three(drafted):
                    ev = copy.deepcopy(base)
                    del nth(ev, i)["timings"][key]
                    self.refused(ev, f"chunk {i}'s timings carry one of draft_n and draft_n_accepted", (d, key, i))
            for i in three(drafted[1:]):
                ev = copy.deepcopy(base)
                for key in ("draft_n", "draft_n_accepted"):
                    del nth(ev, i)["timings"][key]
                self.refused(ev, f"chunk {i}'s timings lack the draft counters chunk {drafted[0]}'s carried", (d, i))
            # absent before the first draft is the registered reading: read as 0
            self.assertEqual(read(base)["problems"], [])

    def test_no_counter_falls_in_either_direction(self):
        for arm, d in ARMS.items():
            base = F.build(600, d, pattern=[1, d + 1, 2] if d else None)
            idx = F.timed_indices(base)
            pairs = list(zip(idx, idx[1:]))
            for key in S.COUNTERS:
                if key.startswith("draft") and not d:
                    continue
                for a, b in three([p for p in pairs if key in nth(base, p[0])["timings"]]):
                    # a fall from a to b: b lowered below a, or a raised above b
                    for side in ("lower b", "raise a"):
                        ev = copy.deepcopy(base)
                        ta, tb = nth(ev, a)["timings"], nth(ev, b)["timings"]
                        if side == "lower b":
                            tb[key] = ta[key] - 1
                        else:
                            ta[key] = tb[key] + 1
                        self.refused(ev, f"{key} falls from chunk {a} to chunk {b}", (arm, key, a, b, side))
                    # an equal pair and a rise do not
                    ev = copy.deepcopy(base)
                    ta, tb = nth(ev, a)["timings"], nth(ev, b)["timings"]
                    tb[key] = ta[key]
                    self.assertFalse(any("falls" in p for p in read(ev)["problems"]), (arm, key, a, b))

    def test_a_chunk_without_timings_in_the_middle_is_refused(self):
        for arm, d in ARMS.items():
            base = F.build(600, d, think=100)
            # chunks of one-chunk results in the reasoning and in the answer, each followed by another
            # token's chunk with timings in the same field: not one result's two chunks
            ch = F.chunks_of(base)
            tp = timed_partials(base)
            single = [i for i in tp if i + 1 in tp and S.channel(ch[i]) == S.channel(ch[i + 1])]
            reasoning = [i for i in single if S.channel(ch[i]) == "reasoning"]
            answer = [i for i in single if S.channel(ch[i]) == "content"]
            self.assertTrue(reasoning and answer)
            for i in three(reasoning) + three(answer):
                ev = copy.deepcopy(base)
                del nth(ev, i)["timings"]
                self.refused(ev, f"chunk {i} carries no timings and is not the role chunk", (arm, i))

    def test_the_role_chunk_is_first_and_alone(self):
        for arm, d in ARMS.items():
            base = F.build(600, d)
            for at in three(list(range(2, len(base) - 3))):
                ev = list(base)
                ev.insert(at, F.chunk({"role": "assistant", "content": None}))
                self.refused(ev, "role chunks at", (arm, at))

    def test_the_closing_chunks_are_one_reasoning_then_one_answer_at_most(self):
        for arm, d in ARMS.items():
            base = F.build(600, d, hold_end=2, think=599)       # held reasoning and answer at the end
            r = read(base)
            self.assertEqual(r["problems"], [], arm)
            fin = len(base) - 3
            for name, extra in (("two answers", [F.chunk({"content": "a"}), F.chunk({"content": "b"})]),
                                ("answer then reasoning", [F.chunk({"content": "a"}), F.chunk({"reasoning_content": "b"})]),
                                ("three", [F.chunk({"reasoning_content": "a"}), F.chunk({"content": "b"}),
                                           F.chunk({"content": "c"})])):
                ev = base[:fin - 2] + extra + base[fin:]
                self.refused(ev, "the closing chunks before the finish_reason chunk are", (arm, name))

    def test_a_diff_chunk_carries_one_field(self):
        for arm, d in ARMS.items():
            base = F.build(600, d)
            for i in three(timed_partials(base)[1:]):
                ev = copy.deepcopy(base)
                dl = nth(ev, i)["choices"][0]["delta"]
                dl["reasoning_content" if "content" in dl else "content"] = "x"
                self.refused(ev, f"chunk {i}'s delta is not one field of text", (arm, i))

    def test_the_final_predicted_n_is_the_usages_completion_tokens(self):
        for arm, d in ARMS.items():
            for delta in (-1, 1):
                ev = copy.deepcopy(F.build(600, d))
                nth(ev, -1)["usage"]["completion_tokens"] += delta
                self.refused(ev, "the final predicted_n 600 is not the usage's completion_tokens", (arm, delta))
            ev = copy.deepcopy(F.build(600, d))
            nth(ev, -1)["timings"]["predicted_n"] = 601
            r = read(ev)
            self.assertTrue(any("is not the usage's completion_tokens" in p for p in r["problems"]), arm)

    def test_a_line_that_is_neither_data_nor_a_comment_or_not_json(self):
        ev = F.build(50, 1)
        lines = F.lines(ev)
        for bad in ("event: message", "data: {not json"):
            for at in (0, len(lines) // 2, len(lines) - 2):
                ls = lines[:at] + [(bad, 0.0)] + lines[at:]
                r = S.read(ls)
                self.assertTrue(r["problems"], (bad, at))

    def test_a_chunk_that_is_not_a_chat_completion_chunk(self):
        for arm, d in ARMS.items():
            base = F.build(600, d)
            for at in three(list(range(1, len(base) - 3))):
                for bad in ({"foo": 1}, {"choices": [{"index": 0, "delta": "text", "finish_reason": None}]},
                            {"choices": "x"}, {"choices": [1]}):
                    ev = list(base)
                    ev.insert(at, bad)
                    i = len([e for e in ev[:at] if isinstance(e, dict)])
                    self.refused(ev, f"chunk {i} is not a chat completion chunk", (arm, at, bad))

    def test_timings_that_are_not_an_object(self):
        for arm, d in ARMS.items():
            base = F.build(600, d)
            for i in three(F.timed_indices(base)):
                for bad in ([1, 2], "12", 3):
                    ev = copy.deepcopy(base)
                    nth(ev, i)["timings"] = bad
                    self.refused(ev, f"chunk {i}'s timings are not an object", (arm, i, bad))

    def test_counters_that_are_not_whole_numbers(self):
        for arm, d in ARMS.items():
            base = F.build(600, d)
            for i in three(F.timed_indices(base)):
                ev = copy.deepcopy(base)
                nth(ev, i)["timings"]["predicted_n"] = float(nth(ev, i)["timings"]["predicted_n"])
                self.refused(ev, f"chunk {i}'s timings lack predicted_n or predicted_ms", (arm, i))
            if not d:
                continue
            drafted = [i for i in F.timed_indices(base) if "draft_n" in nth(base, i)["timings"]]
            for key in ("draft_n", "draft_n_accepted"):
                for i in three(drafted):
                    ev = copy.deepcopy(base)
                    nth(ev, i)["timings"][key] = nth(ev, i)["timings"][key] + 0.5
                    self.refused(ev, f"chunk {i}'s draft counters are not whole numbers", (arm, key, i))

    def test_no_problem_names_a_time(self):
        """A problem names chunks and counters: the pilot keeps them (bench/I_HARNESS.md, item 7)."""
        base = F.build(600, 2)
        ev = copy.deepcopy(base)
        nth(ev, 30)["timings"]["predicted_ms"] = 0.5
        nth(ev, 40)["timings"]["predicted_n"] = 1
        r = read(ev, dt=1234.5678)
        self.assertTrue(r["problems"])
        for p in r["problems"]:
            self.assertNotRegex(p, r"\d\.\d")


class TheSteps(unittest.TestCase):
    def test_a_step_ends_at_its_last_chunk_with_timings(self):
        for d in (1, 2):
            ev = F.build(600, d)
            st = read(ev)["steps"]
            sizes = F.step_sizes(600, d)
            self.assertEqual([s[0] for s in st], [sum(sizes[:k + 1]) for k in range(len(sizes))])
            # every step's own predicted_ms, rising
            self.assertEqual(len({s[1] for s in st}), len(st))
            # the receive time is the step's last chunk's
            ch = [c for c in F.chunks_of(ev)]
            last = max(i for i, c in enumerate(ch) if "timings" in c and c["timings"]["predicted_n"] == st[3][0]
                       and c.get("choices"))
            t = [t for line, t in F.lines(ev) if line.startswith("data: {")][last]
            self.assertEqual(st[3][4], t)

    def test_the_baseline_has_one_token_a_step(self):
        st = read(F.build(600, 0))["steps"]
        self.assertEqual([s[0] for s in st], list(range(1, 601)))
        self.assertTrue(all(s[2] == s[3] == 0 for s in st))

    def test_the_draft_counters_read_0_before_the_first_draft(self):
        st = read(F.build(600, 2))["steps"]
        self.assertEqual(st[0][2:4], [0, 0])
        self.assertGreater(st[1][2], 0)

    def test_tokens_held_at_the_end_end_their_step_at_the_final_timings(self):
        ev = F.build(600, 2, hold_end=2)
        r = read(ev)
        self.assertEqual(r["steps"][-1][0], 600)
        self.assertEqual(r["tokens_without_chunk"], 2)


class TheWindows(unittest.TestCase):
    def w(self, n, d, **kw):
        return read(F.build(n, d, **kw))["windows"]

    def test_which_windows_a_response_has(self):
        for d in ARMS.values():
            for n, want in ((40, [1]), (511, [1]), (512, [1]), (513, [1]), (1023, [1]), (1024, [1, 2]),
                            (1025, [1, 2]), (2047, [1, 2]), (2048, [1, 2, 3])):
                ws = self.w(n, d)
                self.assertEqual([x["w"] for x in ws if x["reached"]], want, (d, n))
                self.assertTrue(all(x["placed"] for x in ws if x["reached"]), (d, n))
                self.assertEqual(ws[0]["whole"], n < 512, (d, n))

    def test_a_short_responses_window_1_is_the_whole_response(self):
        for d in ARMS.values():
            ev = F.build(300, d)
            r = read(ev)
            w1 = r["windows"][0]
            fin = r["closing"]["timings"]
            self.assertEqual(w1["end"][:2], [300, fin["predicted_ms"]])
            self.assertAlmostEqual(w1["rate"], 1000 * 300 / fin["predicted_ms"])
            self.assertIsNone(w1["late_by"])

    def test_the_ends_of_each_arm_are_at_the_step_that_generates_the_last_token(self):
        for d in ARMS.values():
            for pattern in ([1], [d + 1], [d + 1, 1, d] if d else [1], [2, 1] if d else [1]):
                ev = F.build(2048, d, pattern=pattern)
                st = read(ev)["steps"]
                ws = read(ev)["windows"]
                for x in ws[:2]:
                    want = next(s for s in st if s[0] >= x["last"])
                    self.assertEqual(x["end"], want, (d, pattern, x["w"]))
                    self.assertLessEqual(x["late_by"], d, (d, pattern, x["w"]))
                    self.assertGreaterEqual(x["late_by"], 0)
                self.assertEqual(ws[2]["end"], st[-1])
                if d == 0:
                    self.assertEqual([x["late_by"] for x in ws[:2]], [0, 0])

    def test_the_rates_and_tokens_a_step(self):
        ev = F.build(2048, 2)
        r = read(ev)
        ws = r["windows"]
        e1, e2, e3 = (x["end"] for x in ws)
        self.assertAlmostEqual(ws[0]["rate"], 1000 * e1[0] / e1[1])
        self.assertAlmostEqual(ws[1]["rate"], 1000 * (e2[0] - e1[0]) / (e2[1] - e1[1]))
        self.assertAlmostEqual(ws[2]["rate"], 1000 * (e3[0] - e2[0]) / (e3[1] - e2[1]))
        self.assertAlmostEqual(ws[0]["tokens_a_step"], (e1[0] - 1) / (e1[0] - 1 - e1[3]))
        self.assertAlmostEqual(ws[1]["tokens_a_step"], (e2[0] - e1[0]) / ((e2[0] - e1[0]) - (e2[3] - e1[3])))
        self.assertAlmostEqual(ws[2]["tokens_a_step"], (e3[0] - e2[0]) / ((e3[0] - e2[0]) - (e3[3] - e2[3])))
        # Phase H's whole-response rate for a response cut at 512
        r5 = read(F.build(512, 2))
        self.assertAlmostEqual(r5["windows"][0]["rate"], 1000 * 512 / r5["closing"]["timings"]["predicted_ms"])

    def test_held_tokens_move_an_end_short_or_late(self):
        # depth 2, steps of three: tokens 512 to 514 are one step
        sizes = F.step_sizes(1100, 2, [3])
        ends = [sum(sizes[:k + 1]) for k in range(len(sizes))]
        self.assertIn(511, ends)
        self.assertIn(514, ends)
        # its last token held: the end falls one token short of the step's end, not late
        ev = F.build(1100, 2, pattern=[3], hold=(514,))
        r = read(ev)
        self.assertEqual(r["problems"], [])
        w1 = r["windows"][0]
        self.assertEqual((w1["end"][0], w1["late_by"]), (513, 1))
        self.assertIn(513, [s[0] for s in r["steps"]])
        # every token of the step held: the end is the next step's (515 to 517), late by more than the depth
        ev = F.build(1100, 2, pattern=[3], hold=(512, 513, 514))
        w1 = read(ev)["windows"][0]
        self.assertEqual((w1["end"][0], w1["late_by"]), (517, 5))
        # a hold that runs past the end of the step: late too
        ev = F.build(1100, 2, pattern=[3], hold=(514, 515, 516, 517))
        w1 = read(ev)["windows"][0]
        self.assertEqual((w1["end"][0], w1["late_by"]), (513, 1))
        ev = F.build(1100, 2, pattern=[3], hold=(512, 513, 514, 515, 516, 517))
        w1 = read(ev)["windows"][0]
        self.assertEqual((w1["end"][0], w1["late_by"]), (520, 8))
        # a baseline: token 1,024 held places window 2 one token late
        ev = F.build(1100, 0, hold=(1024,))
        w2 = read(ev)["windows"][1]
        self.assertEqual((w2["end"][0], w2["late_by"]), (1025, 1))

    def test_a_window_with_no_rise_in_time_is_not_placed(self):
        ev = copy.deepcopy(F.build(2048, 0))
        # tokens 1 to 1024 all at one time: window 2 has no time of its own
        for c in F.chunks_of(ev):
            t = c.get("timings")
            if t and 512 <= t["predicted_n"] <= 1024:
                t["predicted_ms"] = 999.0
        ws = read(ev)["windows"]
        self.assertTrue(ws[0]["placed"])
        self.assertFalse(ws[1]["placed"])
        self.assertIsNone(ws[1]["rate"])
        # and the window after it has no previous end to start from
        self.assertFalse(ws[2]["placed"])


class TokensWithoutAChunk(unittest.TestCase):
    def test_counted_from_the_rises(self):
        for d in ARMS.values():
            for hold, hold_end, want in (((), 0, 0), ((2,), 0, 1), ((10, 11, 12), 0, 3), ((), 4, 4),
                                         ((300, 301), 1, 3), ((1,), 0, 0)):
                r = read(F.build(600, d, hold=hold, hold_end=hold_end))
                self.assertEqual(r["tokens_without_chunk"], want, (d, hold, hold_end))

    def test_the_final_rise_counts_every_token(self):
        r = read(F.build(600, 2, hold_end=1))
        self.assertEqual(r["tokens_without_chunk"], 1)


if __name__ == "__main__":
    unittest.main()
