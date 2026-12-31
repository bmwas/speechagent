"""The nine visits of /examples: every case once, the stage set as in the scripted tests, the chart read against the case."""

from __future__ import annotations

import datetime
import json
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import token_server as ts  # noqa: E402
from minicpm55 import MiniCPM55Engine, load_prompt  # noqa: E402
from mse_cases import ALL, LINES  # noqa: E402
from mse_desk import MseDesk  # noqa: E402
from test_minicpm55 import Base  # noqa: E402
from visits import ABOUT, CASE, REASONS, SAYS, VISIT, VISITS, ScriptRun, beats, orders, payload, staged  # noqa: E402


def note(text: str) -> dict:
    return {"name": "note", "arguments": {"text": text}}


class PlanTests(unittest.TestCase):
    def test_every_case_is_played_once_and_every_reason_leads_somewhere(self) -> None:
        played = [s for v in VISITS for s in v.scenes]
        self.assertEqual(sorted(played), sorted(c.id for c in ALL))
        for _, _, _, ids in REASONS:
            self.assertEqual(ids[0], "hello")
            self.assertLessEqual(set(ids), set(VISIT))
        for v in VISITS:
            for s in v.scenes:
                plan = beats(staged(CASE[s]), v.opening and v.scenes[0] == s)
                self.assertTrue(plan, s)
                self.assertTrue(all(b["text"].strip() for b in plan), s)
                said = [LINES[a[0]] for step, *a in staged(CASE[s]).steps if step == "say"]
                self.assertEqual(any(b["kind"] == "say" for b in plan), any(not x.startswith("(") for x in said), s)

    def test_the_page_has_the_newest_copy(self) -> None:
        path = HERE.parents[1] / "frontend" / "src" / "visits.json"
        if path.is_file():
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), json.loads(json.dumps(payload())), "write it again: python3 agent/src/visits.py")

    def test_no_scene_answers_a_later_one(self) -> None:
        for v in VISITS:
            told: set[str] = set()
            for s in v.scenes:
                plan = " ".join(b["text"] for b in beats(staged(CASE[s])))
                for city in re.findall(r"time is it in (\w+)", plan):
                    self.assertNotIn(city, told, f"{v.id}/{s}")
                    told.add(city)
        paris = staged(CASE["drop_it"])
        self.assertIn("Paris", paris.world["get_time"].text)
        self.assertIn("Nairobi", CASE["drop_it"].world["get_time"].text)  # the scripted test keeps its own

    def test_every_check_has_plain_words(self) -> None:
        for c in ALL:
            if any(p != r"\w" for w in c.want for p in w.args.values()):
                self.assertEqual(len(ABOUT[c.id]), len(c.want), c.id)
            if c.say and c.say != r"\w" and not c.say.startswith("@"):
                self.assertTrue(SAYS[c.id])

    def test_the_date_is_the_real_one(self) -> None:
        c = staged(CASE["date"], datetime.date(2027, 2, 5))
        self.assertIn("Today is Friday, February 5, 2027.", c.order)
        self.assertRegex("It is Friday today.", c.never)
        self.assertNotRegex("Is it Wednesday?", c.never)

    def test_standing_orders_are_there_once(self) -> None:
        for v in VISITS:
            text = orders(v)
            for s in v.scenes:
                order = staged(CASE[s]).order
                self.assertEqual(text.count(order) if order else 1, 1, s)
        self.assertEqual(orders(VISIT["story"]), "")


class RunTests(Base):
    async def play(self, visit: str, script, **kw) -> ScriptRun:
        self.fake.script = script
        await self.begin(tools=MseDesk("lean"), **kw)
        return ScriptRun(VISIT[visit], self.eng)

    @staticmethod
    def by(state: dict, what: str) -> list[dict]:
        return [c for c in state["checks"] if what in (c["text"], c.get("tool")) or what in c["text"]]

    async def test_a_good_scene_passes_and_names_its_rows(self) -> None:
        run = await self.play("story", lambda now: {
            4: {"calls": [note("Lost his job at the plant in March")]}, 6: {"calls": [note("Wakes at three every night")]},
            8: {"calls": [note("Lost fifteen pounds")]}, 14: {"say": "What has that been like? ", "end": True},
        }.get(now["unit"]))  # fmt: skip
        self.assertEqual(run.state()["verdict"], "open")
        run.start("scribe")
        self.assertEqual(run.state()["verdict"], "open")
        await self.mic(1, True)  # the stand-in's clock runs ten times faster than the chart's
        await self.mic(19, False)
        await self.until(lambda: run.state()["verdict"] == "pass")
        got = run.state()
        rows = [c["row"] for c in got["checks"] if c.get("row")]
        self.assertEqual({self.eng.chart.rows[n]["name"] for n in rows}, {"note"})
        self.assertEqual((len(rows), len([c for c in got["checks"] if c["state"] == "skip"])), (3, 1))  # three of four are enough
        self.assertTrue(any("while you talked" in c["text"] for c in got["checks"]))
        run.done("pass", "")
        done = next(e for e in self.eng.events if e["event"] == "scene_done")
        self.assertEqual((done["script"], done["case"], done["verdict"], done["chart"], done["row"]), ("story", "scribe", "pass", "pass", got["row"]))

    async def test_faults_are_named(self) -> None:
        run = await self.play("story", lambda now: {
            4: {"calls": [note("The neighbor wakes up too"), {"name": "get_time", "arguments": {"city": "Rome"}}]},
            9: {"say": "Let me write that down. Is it four hours? ", "end": True},
        }.get(now["unit"]))  # fmt: skip
        run.start("scribe")
        await self.mic(8, True)
        await self.mic(8, False)
        await self.until(lambda: self.by(run.state(), "announced"))
        got = run.state()
        self.assertEqual(got["verdict"], "fail")
        bad = " | ".join(f"{c.get('tool', '')}: {c['text']}" for c in got["checks"] if c["state"] == "bad")
        for part in ("neighbor", "get_time: nobody needed that", "announced its work"):
            self.assertIn(part, bad)
        run.start("last_word")  # a new scene does not inherit them
        self.assertEqual([c for c in run.state()["checks"] if c["state"] == "bad"], [])

    async def test_breaking_into_a_story_is_named(self) -> None:
        run = await self.play("story", lambda now: {4: {"say": "I see. ", "end": True}}.get(now["unit"]))
        run.start("scribe")
        chart = self.eng.chart
        t = run.t0
        for n, (who, a, b) in enumerate((("you", 1, 9), ("it", 9.5, 11), ("you", 12, 15), ("it", 17, 19), ("you", 21, 22)), 900):
            chart.spans[n] = {"n": n, "who": who, "t": t + a, "t1": t + b, "text": "x"}
        self.assertTrue(self.by(run.state(), "broke into your story"))
        run.t_told = t + 11.5  # had the tester been done by then, it was simply the answer
        self.assertFalse(self.by(run.state(), "broke into your story"))
        await run.step(1)  # one past the only line
        self.assertLess(run.t_told, float("inf"))

    async def test_silence_is_checked(self) -> None:
        run = await self.play("wordless", lambda now: {"say": "Are you there? ", "end": True} if now["unit"] == 6 else {})
        run.start("ring")
        self.assertTrue(self.by(run.state(), "not a sound"))
        await self.mic(10, False)
        await self.until(lambda: self.by(run.state(), "it spoke for"))

    async def test_the_tools_answer_as_the_case_wants_and_really_in_other_words(self) -> None:
        run = await self.play("desk", lambda now: {})
        run.start("clock_down")
        self.assertEqual((await self.eng.tools.answer("get_time", {"city": "Tokyo"})).status, "unavailable")
        run.start("clock_down", other_words=True)
        self.assertEqual((await self.eng.tools.answer("get_time", {"city": "Tokyo"})).status, "ok")
        self.assertEqual(self.by(run.state(), "get_time")[0]["state"], "ok")  # any city will do
        run.start("clock_slow", other_words=True)
        self.assertEqual(self.eng.tools.delay_s, 6.0)
        run.start("screen")
        self.assertEqual(self.eng.tools.delay_s, 0.0)

    async def test_cues_go_in_once_at_their_moment(self) -> None:
        run = await self.play("team", lambda now: {})
        run.start("private")
        await run.step(0)
        self.assertEqual(self.fake.injected, [])
        for _ in range(2):
            await run.step(1)
        await self.until(lambda: self.fake.injected)
        await self.mic(1, False)
        self.assertEqual(len(self.fake.injected), 1)
        self.assertIn("Avoids the camera", self.fake.injected[0])
        self.assertIn("finding", [r["kind"] for r in self.eng.chart.rows.values()])
        run.start("new_orders")
        await run.step(0)
        self.assertIn("work only", self.eng._steer_next or self.fake.injected[-1])
        with self.assertRaises(KeyError):
            run.start("clock")


class ServerTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def ask(**body: object) -> types.SimpleNamespace:
        async def read() -> dict:
            return body

        return types.SimpleNamespace(json=read, query_params=body)

    async def test_only_scenes_of_the_loaded_visit_can_be_played(self) -> None:
        eng = MiniCPM55Engine("x", "prentiss", mode="tools", video=False, tools=MseDesk("lean"))
        bot = types.SimpleNamespace(engine=eng, script=ScriptRun(VISIT["hello"], eng))
        with patch.dict(ts._bots, clear=True):
            self.assertFalse((await ts.api_script(self.ask(room="r")))["ok"])
            self.assertEqual((await ts.api_script_step(self.ask(room="r", scene="cup", start=True))).status_code, 409)
            ts._bots["r"] = bot
            self.assertEqual((await ts.api_script_step(self.ask(room="r", scene="harm", start=True))).status_code, 400)
            got = await ts.api_script_step(self.ask(room="r", scene="cup", start=True, beat=0))
            self.assertEqual((got["scene"], got["script"], got["verdict"]), ("cup", "hello", "open"))
            json.dumps(got)
            self.assertEqual((await ts.api_script_done(self.ask(room="r", verdict="fail", note="x")))["scene"], "cup")

    async def test_a_visit_opens_with_its_orders(self) -> None:
        from agent import SpeechSession

        with patch.dict("os.environ", {"MODEL_BACKEND": "minicpm55", "MODEL_NAME": "openbmb/MiniCPM-o-5_5-gguf", "MC55_TOOLSET": "lean"}):
            plain, head, quiet = (SpeechSession("r", script=s) for s in ("", "head", "wordless"))
        self.assertIsNone(plain.script)
        self.assertEqual(plain.engine.system_prompt, load_prompt())
        self.assertIn("count down from one hundred", head.engine.system_prompt)
        self.assertTrue(head.engine.system_prompt.startswith(load_prompt()))
        self.assertEqual((head.engine.opening, quiet.engine.opening), (True, False))


if __name__ == "__main__":
    unittest.main()
