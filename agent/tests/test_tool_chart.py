"""The tool chart: one row a call, from its first letter to its result, and nothing left open."""

from __future__ import annotations

import asyncio
import io
import json
import queue
import sys
import threading
import time
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from aiohttp import web

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import token_server as ts  # noqa: E402
import tool_chart  # noqa: E402
import trace  # noqa: E402
from minicpm55 import MiniCPM55Engine  # noqa: E402
from mse_desk import Answer, MseDesk, lean_specs  # noqa: E402
from test_minicpm55 import Base  # noqa: E402
from tool_chart import ToolChart, read_result  # noqa: E402


def calls(chart: ToolChart) -> list[dict]:
    return [r for r in chart.rows.values() if r["kind"] == "call"]


class Page:
    """What the page does: ask for the changes, put them over what it has."""

    def __init__(self) -> None:
        self.visit, self.rev, self.rows, self.spans, self.seen = "", 0, {}, {}, {}

    def poll(self, chart: ToolChart) -> dict:
        got = json.loads(json.dumps(chart.since(self.visit, self.rev)))
        if got["visit"] != self.visit:
            self.visit, self.rows, self.spans = got["visit"], {}, {}
        self.rev = got["rev"]
        self.rows.update({r["n"]: r for r in got["rows"]})
        self.spans.update({s["n"]: s for s in got["spans"]})
        for r in got["rows"]:
            if r["kind"] == "call" and (not self.seen.get(r["n"]) or self.seen[r["n"]][-1] != r["status"]):
                self.seen.setdefault(r["n"], []).append(r["status"])
        return got


class LiveChartTests(Base):
    async def test_a_long_call_is_seen_being_written_running_and_answered(self) -> None:
        note = "Wakes at three, cannot fall asleep again. " * 6
        plan = {1: {"think": "Worth keeping."}, 2: {"calls": [{"name": "note", "arguments": {"text": note}}]}}
        self.fake.script = lambda now: {"say": "go on ", **plan.get(now["unit"], {})} if now["unit"] < 9 else {}
        await self.begin(tools=MseDesk("lean", {"note": Answer("done", "Kept.", 0.25)}))
        page, drafts, stop = Page(), [], False

        async def watch() -> None:
            while not stop:
                for r in page.poll(self.eng.chart)["rows"]:
                    if r["kind"] == "call" and r["status"] == "writing" and r["name"]:
                        drafts.append((r["name"], r["args"].get("text", "")))
                await asyncio.sleep(0.02)

        eyes = asyncio.create_task(watch())
        await self.mic(14, True)
        stop = True
        await eyes
        page.poll(self.eng.chart)
        self.assertEqual(list(page.seen.values()), [["writing", "running", "done"]])
        self.assertGreater(len({len(text) for _, text in drafts}), 1)  # it grows
        self.assertTrue(all(name == "note" and note.startswith(text) for name, text in drafts), drafts)
        row = next(r for r in page.rows.values() if r["kind"] == "call")
        self.assertEqual((row["args"], row["result"], row["during"]), ({"text": note[:399] + "…" if len(note) > 400 else note}, "Kept.", "talking"))
        self.assertEqual(row["port"]["kind"], "evidence")  # the call msestream would get
        self.assertGreaterEqual(row["run_ms"], 200)
        self.assertLess(row["t"], row["t_call"])
        self.assertLess(row["t_call"], row["t_done"])
        self.assertNotIn("draft", row)
        self.assertEqual([r["text"] for r in page.rows.values() if r["kind"] == "thought"], ["Worth keeping."])
        # Both voices lie over the call on the time line.
        for who in ("it", "you"):
            self.assertTrue(any(s["who"] == who and s["t"] < row["t_done"] and s["t1"] > row["t_call"] for s in page.spans.values()), who)
        self.assertIn("go on", next(s["text"] for s in page.spans.values() if s["who"] == "it"))
        # What was picked up bit by bit is what a tab opened now would get.
        fresh = Page()
        fresh.poll(self.eng.chart)
        self.assertEqual(self.steady(page.rows), self.steady(fresh.rows))
        self.assertEqual(self.steady(page.spans), self.steady(fresh.spans))

    @staticmethod
    def steady(rows: dict) -> dict:
        """Without the end of the patient's voice, which the page takes from the stretch itself."""
        rows = json.loads(json.dumps(rows))
        for row in rows.values():
            for step in row.get("chain", []):
                step.pop("t1", None)
        return rows

    async def test_the_chain_runs_from_the_voice_to_the_next_words(self) -> None:
        """Voice, thought, call, result, the second it went in, the words after it, and the call it led to."""
        after: list[int] = []

        def script(now: dict) -> dict:
            u = now["unit"]
            if any("half past nine" in m for m in now["messages"]):
                after.append(u)
                return {"say": "It is half past nine there. ", "end": True, "calls": [{"name": "note", "arguments": {"text": "Has family in Nairobi."}}]}
            return {6: {"think": "They want the time in Nairobi."}, 7: {"calls": [{"name": "get_time", "arguments": {"city": "Nairobi"}}]}}.get(u) or {}

        self.fake.script = script
        await self.begin(tools=MseDesk("lean", {"get_time": Answer("ok", "It is half past nine.", 0.15)}))
        await self.mic(3, True)
        await self.mic(20, False)
        await self.until(lambda: "chain" in self.names())
        first, second = calls(self.eng.chart)
        chain = self.eng.chart.chain(first)
        self.assertEqual([s["what"] for s in chain][:5], ["you", "thought", "call", "returned", "in"])
        self.assertEqual([s["t"] for s in chain], sorted(s["t"] for s in chain))
        then = {s["what"]: s for s in chain[5:]}
        self.assertEqual((then["said"]["text"], then["led"]["name"], len(then)), ("It is half past nine there.", "note", 2))
        self.assertGreaterEqual(first["unit_in"], first["unit"])
        # And the second call names the first.
        self.assertIn(("result", first["n"]), [(s["what"], s.get("n")) for s in self.eng.chart.chain(second)])
        its = next(s for s in self.eng.chart.spans.values() if s["who"] == "it")
        self.assertIn(["result", first["n"]], its["after"])

        line = next(e for e in self.eng.events if e["event"] == "chain" and e["name"] == "get_time")
        self.assertEqual((line["thought"], line["then_said"], line["led_to"]), ("They want the time in Nairobi.", "It is half past nine there.", "note"))
        self.assertIn("you spoke for", line["cause"])
        self.assertEqual(json.loads(line["args"]), {"city": "Nairobi"})
        self.assertGreaterEqual(min(line["run_ms"], line["in_ms"] + 1, line["said_ms"] + 1), 1)
        parts = line["story"].split(" > ")
        self.assertEqual(len(parts), 7)
        self.assertTrue(all(p[0].isdigit() for p in parts), parts)
        rows = {e["row"] for e in self.eng.events if e["event"] in ("think", "tool_call", "tool_in", "chain")}
        self.assertLessEqual(rows, set(self.eng.chart.rows))  # every line can be found on the chart
        await self.until(lambda: "you" in self.names())

    async def test_the_words_of_the_patient_reach_the_chain(self) -> None:
        asked = []

        async def inference(req: web.Request) -> web.Response:
            form = await req.post()
            with wave.open(io.BytesIO(form["file"].file.read())) as w:
                asked.append((w.getframerate(), w.getnframes(), form["response_format"]))
            return web.json_response({"text": " I wake up at three. [BLANK_AUDIO]\n"})

        app = web.Application()
        app.add_routes([web.post("/inference", inference)])
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self.fake.script = lambda now: {"calls": [{"name": "note", "arguments": {"text": "Wakes at three."}}]} if now["unit"] == 5 else {}
        with patch.dict("os.environ", {"MC55_CAPTIONS": "1", "MC55_CAPTIONS_URL": url}):
            await self.begin(tools=MseDesk("lean"))
        page = Page()
        await self.mic(3, True)
        await self.mic(14, False)
        page.poll(self.eng.chart)
        await self.until(lambda: "caption" in self.names())
        page.poll(self.eng.chart)
        await self.eng.close()
        await runner.cleanup()
        self.assertEqual(asked[0][0], 16000)
        self.assertGreaterEqual(asked[0][1], int(1.2 * 16000))
        row = next(r for r in page.rows.values() if r["kind"] == "call")
        self.assertEqual((row["chain"][0]["what"], row["chain"][0]["text"]), ("you", "I wake up at three."))
        said = [e for e in self.eng.events if e["event"] == "you"]
        self.assertEqual([e["text"] for e in said], ["I wake up at three."])
        self.assertIn('you said "I wake up at three."', next(e["story"] for e in self.eng.events if e["event"] == "chain"))

    async def test_without_a_recogniser_everything_else_goes_on(self) -> None:
        self.fake.script = lambda now: {"calls": [{"name": "note", "arguments": {"text": "x"}}]} if now["unit"] in (5, 9) else {}
        with patch.dict("os.environ", {"MC55_CAPTIONS": "1", "MC55_CAPTIONS_URL": "http://127.0.0.1:9"}):
            await self.begin(tools=MseDesk("lean"))
        for _ in range(2):
            await self.mic(2, True)
            await self.mic(8, False)
        await self.until(lambda: self.names().count("you") == 2)
        self.assertEqual(self.names().count("captions_down"), 1)
        self.assertEqual([r["status"] for r in calls(self.eng.chart)], ["done", "done"])

    async def test_asked_twice_is_two_rows_and_both_end(self) -> None:
        ask = {"name": "get_time", "arguments": {"city": "Nairobi"}}
        self.fake.script = lambda now: {"calls": [ask, dict(ask)]} if now["unit"] == 1 else {}
        await self.begin(tools=MseDesk("lean", {"get_time": Answer("ok", "It is noon.", 0.3)}))
        await self.mic(12, False)
        self.assertEqual(sorted(r["status"] for r in calls(self.eng.chart)), ["already_running", "ok"])
        self.assertEqual((self.eng.chart.counts, self.eng.chart.total), ({"get_time": 2}, 2))

    async def test_a_late_answer_joins_its_own_row(self) -> None:
        self.fake.script = lambda now: {"calls": [{"name": "get_time", "arguments": {"city": "Rome"}}]} if now["unit"] == 1 else {}
        await self.begin(tools=MseDesk("lean", {"get_time": Answer("ok", "It is noon.", 0.7)}))
        self.eng.tool_timeout_s = 0.2
        await self.mic(16, False)
        (row,) = calls(self.eng.chart)
        self.assertEqual((row["status"], row["later"]), ("late", "It is noon."))
        self.assertGreater(row["t_later"], row["t_done"])

    async def test_a_malformed_call_is_shown_as_written(self) -> None:
        self.fake.bad_call = True
        self.fake.call_on_speech = [{"name": "get_time", "arguments": {"city": "Rome"}}]
        await self.begin()
        await self.mic(2, True)
        await self.mic(6, False)
        await self.until(lambda: self.eng.stats["tool_errors"] == 1)
        (row,) = calls(self.eng.chart)
        self.assertEqual((row["status"], row["name"], row["result"]), ("malformed", "get_time", "unparseable"))
        self.assertIn("<function", row["raw"])
        self.assertEqual(self.eng.chart.total, 0)  # nothing was called

    async def test_nothing_is_left_running_when_the_connection_or_the_visit_ends(self) -> None:
        self.fake.script = lambda now: {"calls": [{"name": "get_time", "arguments": {"city": "Rome"}}]} if now["unit"] == 1 else {}
        await self.begin(tools=MseDesk("lean", {"get_time": Answer("ok", "It is noon.", 30)}))
        await self.until(lambda: any(r["status"] == "running" for r in calls(self.eng.chart)))
        self.fake.kill_at = len(self.fake.units) + 1
        await self.until(lambda: len(self.fake.inits) == 2 and self.eng.ready, 8)
        self.assertEqual([r["status"] for r in calls(self.eng.chart)], ["cut off"])
        await self.until(lambda: len(calls(self.eng.chart)) == 2 and calls(self.eng.chart)[1]["status"] == "running", 8)
        await self.eng.close()
        self.assertEqual([r["status"] for r in calls(self.eng.chart)], ["cut off", "cut off"])  # both visits' calls are kept
        self.assertIn("ended", calls(self.eng.chart)[1]["result"])
        first, again = self.eng.chart.since(), self.eng.chart.since()
        self.assertTrue(first["ended"])
        self.assertEqual(first["now"], again["now"])  # its clock has stopped


class ChartTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 100.0
        self.clock = patch.object(tool_chart, "time", types.SimpleNamespace(monotonic=lambda: self.now, time=lambda: 1.7e9 + self.now))
        self.clock.start()
        self.log: list[tuple[str, dict]] = []
        self.chart = ToolChart(lean_specs(), lambda event, **fields: self.log.append((event, fields)))

    def lines(self, event: str) -> list[tuple[str, dict]]:
        return [x for x in self.log if x[0] == event]

    def tearDown(self) -> None:
        self.clock.stop()

    def test_only_what_changed_is_sent(self) -> None:
        c, page = self.chart, Page()
        for i in range(3):
            c.call(f"1:{i}", "note", {"text": str(i)}, "silence", 100)
        self.assertEqual((len(page.poll(c)["rows"]), len(page.poll(c)["rows"])), (3, 0))
        c.result("1:1", '{"status":"done","result":"Kept.","silent":true}', True)
        got = page.poll(c)
        self.assertEqual([(r["n"], r["status"], r["silent"]) for r in got["rows"]], [(2, "done", True)])
        self.assertNotIn("menu", got)
        fresh = Page().poll(c)  # a tab opened late
        self.assertEqual((len(fresh["rows"]), len(fresh["menu"])), (3, len(lean_specs())))
        other = c.since("another visit", 3)
        self.assertEqual(len(other["rows"]), 3)

    def test_long_visits_keep_true_counts_and_stay_small(self) -> None:
        for i in range(tool_chart.KEEP + 50):
            self.chart.call(f"1:{i}", "note", {"text": "x" * 5000}, "silence", 1)
            self.chart.result(f"1:{i}", "y" * 9000, True)
        got = self.chart.since()
        self.assertEqual((got["total"], got["counts"], len(got["rows"])), (tool_chart.KEEP + 50, {"note": tool_chart.KEEP + 50}, tool_chart.KEEP))
        self.assertLessEqual(len(self.chart._by_call), tool_chart.KEEP)
        self.assertLess(len(got["rows"][-1]["args"]["text"]), 401)

    def test_a_voice_is_one_stretch_until_it_pauses_and_a_cut_shortens_it(self) -> None:
        c = self.chart
        for _ in range(3):  # a second of its speech arrives each second, ahead of being heard
            c.speech("it", 1.0, "How do you sleep")
            self.now += 0.9
        self.assertEqual([(s["t"], s["t1"]) for s in c.spans.values()], [(0.0, 3.0)])
        self.now -= 0.4
        c.cut()
        (span,) = c.spans.values()
        self.assertEqual((span["t1"], span["cut"]), (2.3, True))
        self.now += 5
        c.speech("it", 1.0, "Go on")
        self.assertEqual([s["text"] for s in c.since()["spans"]], ["How do you sleep", "Go on"])
        self.assertNotIn("_said", c.since()["spans"][0])

    def test_results_of_every_shape_are_read(self) -> None:
        self.assertEqual(read_result('{"status":"nothing_found","result":"No.","silent":true}'), ("nothing_found", "No.", True))
        self.assertEqual(read_result('{"error":"no tool called x"}'), ("failed", "no tool called x", False))
        self.assertEqual(read_result("plain words"), ("ok", "plain words", False))
        self.assertEqual(read_result("[1,2]")[0], "ok")
        self.assertEqual(json.loads(read_result('{"next_topic":"sleep"}')[1]), {"next_topic": "sleep"})

    def test_half_written_call(self) -> None:
        c = self.chart
        c.writing("1:a", "talking")
        for piece, name, args in (
            ("<function na", "", {}),
            ('me="get_time"', "get_time", {}),
            ('><param name="ci', "get_time", {}),
            ('ty">Nai', "get_time", {"city": "Nai"}),
            ("robi</par", "get_time", {"city": "Nairobi"}),
            ("am></function>", "get_time", {"city": "Nairobi"}),
        ):
            c.wrote("1:a", piece)
            (row,) = c.rows.values()
            self.assertEqual((row["name"], row["args"]), (name, args), piece)
        c.wrote("1:unknown", "x")
        c.result("1:unknown", "x", True)
        self.assertEqual(len(c.rows), 1)

    def kinds(self, n: int) -> list[str]:
        return [s["what"] for s in self.chart.chain(self.chart.rows[n])]

    def test_only_words_after_the_result_went_in_are_put_beside_the_call(self) -> None:
        c = self.chart
        for key in "abc":
            c.call(f"1:{key}", "note", {}, "silence", 1)
            c.result(f"1:{key}", "ok", True)
        c.entered("1:a", 1)
        c.speech("it", 1.0, " How is ")
        c.entered("1:b", 2)
        c.speech("it", 1.0, " How is your sleep?")
        c.entered("1:c", 3)
        c.said("How is your sleep?")
        self.assertEqual([r.get("heard") for r in c.rows.values()], ["How is your sleep?", "your sleep?", None])
        self.assertEqual([x[1]["row"] for x in self.lines("chain")], [1, 2])  # the third is still open
        c.speech("it", 1.0, "And your appetite?")
        c.said("And your appetite?")
        self.assertEqual(c.rows[3]["heard"], "And your appetite?")
        self.assertEqual((len(self.lines("chain")), c._owed), (3, {}))

    def test_words_before_the_engine_took_the_result_do_not_count(self) -> None:
        c = self.chart
        c.call("1:a", "get_time", {}, "talking", 1)
        c.result("1:a", "ok", True)
        c.speech("it", 1.0, "One moment.")
        c.said("One moment.")
        self.assertNotIn("heard", c.rows[1])
        self.now += 1
        c.entered("1:a", 4)
        c.speech("it", 1.0, "It is noon.")
        c.said("It is noon.")
        self.assertEqual(c.rows[1]["heard"], "It is noon.")

    def test_sound_the_model_had_not_been_given_is_no_cause(self) -> None:
        c = self.chart
        c.speech("you", 1.0)
        self.now += 5
        c.tick(5)
        self.now += 0.3
        late = c.speech("you", 0.2)  # begins after second 5 was sent
        self.now += 0.2
        c.writing("1:a", "listening", 5)
        self.assertEqual(c.rows[c._n]["after"], [["you", 1]])
        self.now += 0.5
        c.tick(6)
        c.writing("1:b", "listening", 6)
        self.assertEqual(c.rows[c._n]["after"], [["you", late]])  # and what it had acted on before is no news

    def test_what_is_sent_in_and_what_comes_of_nothing(self) -> None:
        c = self.chart
        c.add("finding", "He is crying.", "silence", "observer")
        self.now += 0.5
        c.tick(1)
        c.thinks("He is crying. Slow down.", "silence", 1)
        c.thought("He is crying. Slow down.", "silence", 1)
        self.now += 1
        c.tick(2)
        c.call("1:a", "note", {"text": "Tearful."}, "silence", 1, None, 2)
        c.result("1:a", "ok", True)
        c.entered("1:a", 3)
        self.now += 11
        c.tick(12)
        c.call("1:b", "note", {"text": "Still."}, "silence", 1, None, 12)
        row = next(r["n"] for r in c.rows.values() if r["kind"] == "call")
        self.assertEqual(self.kinds(row), ["finding", "thought", "call", "returned", "in"])
        self.assertEqual(self.kinds(c._n), ["finding", "thought", "called", "call"])  # nothing new since: back through the first
        self.now += 10
        c.tick(22)
        self.assertEqual(self.kinds(row)[-1], "quiet")
        ((_, line),) = self.lines("chain")
        self.assertEqual((line["then_said"], line["said_ms"], line["thought"]), ("", -1, "He is crying. Slow down."))
        self.assertIn("a finding of observer came in", line["cause"])
        self.assertIn("it had said nothing since", line["story"])

    def test_an_act_with_nothing_before_it_says_so(self) -> None:
        self.chart.writing("1:a", "silence", 0)
        self.assertEqual(self.kinds(1), ["own", "call"])

    def test_the_patient_speaking_in_between_is_shown(self) -> None:
        c = self.chart
        c.call("1:a", "note", {}, "silence", 1)
        c.result("1:a", "ok", True)
        c.entered("1:a", 1)
        self.now += 2
        n = c.speech("you", 1.0)
        self.now += 2
        c.speech("it", 1.0, "I see.")
        self.assertEqual(self.kinds(1), ["own", "call", "returned", "in", "you", "said"])
        rev = c.rev
        c.caption(n, "My sister lives there.")
        got = c.since(c.visit, rev)
        self.assertEqual([r["n"] for r in got["rows"]], [1])  # its chain has the words now
        self.assertEqual(got["rows"][0]["chain"][4]["text"], "My sister lives there.")

    def test_a_long_log_line_is_not_cut_short(self) -> None:
        with patch.object(trace, "_write_trace_line", return_value=True) as out:
            trace.trace("speech", "mc55.chain", clip=1500, story="x" * 1400)
            trace.trace("speech", "other", story="x" * 1400)
        self.assertEqual([len(json.loads(c.args[0].split(" ", 1)[1])["story"]) for c in out.call_args_list], [1400, 240])

    def test_chain_logging_does_not_flush_stdout_on_the_caller(self) -> None:
        self.assertTrue(trace._ASYNC_WRITE)
        caller = threading.get_ident()
        flushed_here: list[bool] = []
        real_flush = sys.stdout.flush

        def spy_flush() -> None:
            if threading.get_ident() == caller:
                flushed_here.append(True)
            return real_flush()

        t0 = time.monotonic()
        with patch.object(sys.stdout, "flush", spy_flush):
            trace.trace_stream("speech", "mc55.chain", clip=4000, story="x" * 2000, visit="abc", row=1)
        self.assertEqual(flushed_here, [])
        self.assertLess(time.monotonic() - t0, 0.2)

    def test_a_full_trace_queue_drops_instead_of_waiting(self) -> None:
        self.assertTrue(trace._ASYNC_WRITE)
        with patch.object(trace._trace_queue, "put_nowait", side_effect=queue.Full):
            t0 = time.monotonic()
            trace.trace("speech", "mc55.chain", clip=4000, story="drop me")
            self.assertLess(time.monotonic() - t0, 0.1)
        self.assertGreaterEqual(trace._trace_dropped, 1)
        trace._trace_dropped = 0


class ServerChartTests(unittest.IsolatedAsyncioTestCase):
    async def ask(self, **query: str) -> dict:
        return await ts.api_tool_chart(types.SimpleNamespace(query_params=query))

    async def test_the_last_visit_stays_readable_and_other_models_have_none(self) -> None:
        bot = types.SimpleNamespace(engine=MiniCPM55Engine("x", "prentiss", mode="tools", video=False))
        plain = types.SimpleNamespace(engine=types.SimpleNamespace(mode=""))
        with patch.dict(ts._bots, clear=True), patch.dict(ts._charts, clear=True):
            self.assertFalse((await self.ask(room="r"))["ok"])
            ts._bots["r"] = bot
            bot.engine.chart.call("1:a", "note", {"text": "x"}, "silence", 5)
            got = await self.ask(room="r")
            self.assertEqual((got["ok"], got["total"], len(got["rows"])), (True, 1, 1))
            self.assertEqual((await self.ask(room="r", visit=got["visit"], after=str(got["rev"])))["rows"], [])
            self.assertEqual(len((await self.ask(room="r", after="nonsense"))["rows"]), 1)
            ts._forget_bot("r")
            self.assertEqual((await self.ask(room="r"))["visit"], got["visit"])
            ts._bots["r"] = plain  # another backend has taken the room
            self.assertFalse((await self.ask(room="r"))["ok"])


if __name__ == "__main__":
    unittest.main()
