"""MiniCPM-o 5.5 client against a strict stand-in engine. No GPU, no weights."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import sys
import tempfile
import time
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import minicpm55  # noqa: E402
from fake_o5_engine import FakeEngine, serve  # noqa: E402
from frame_stack import LINE, FrameStacker, crop_4_3  # noqa: E402
from interview_tools import InterviewTools  # noqa: E402
from minicpm55 import FILLER, LEAK, MiniCPM55Engine  # noqa: E402
from duplex_style import SHORT_PROTOCOL, STYLES, extract, framing, protocol  # noqa: E402
from mc55_bench import Rig, assets  # noqa: E402
from mse_cases import ALL, EXPECT, LINES, QUAL, explain, examples_cards, examples_payload  # noqa: E402
from visit_memory import Gauge, VisitMemory, picture_slots  # noqa: E402
from mse_desk import LOCAL, TOPICS, Answer, MseDesk, catalogue, clock, lean_specs, make_tools, msestream_specs, problem, rules, to_msestream  # noqa: E402

LOUD = (np.sin(np.arange(320) * 0.3) * 6000).astype("<i2").tobytes()
QUIET = b"\0" * 640
FRAME = Image.new("RGB", (960, 540), (10, 200, 10)).tobytes()


class Base(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.fake = FakeEngine()
        self.runner, port = await serve(self.fake)
        self.env = patch.dict(
            os.environ,
            {"MC55_ENGINE_WS": f"ws://127.0.0.1:{port}/backend", "MC55_CAMERA_WAIT_S": "0", "MC55_CAPTIONS": "0", "MC55_PATIENCE": "0"},
        )
        self.env.start()
        # Ten times faster than life.
        self.speed = patch.multiple(minicpm55, UNIT_S=0.1)
        self.speed.start()
        self.eng: MiniCPM55Engine | None = None

    async def asyncTearDown(self) -> None:
        if self.eng:
            await self.eng.close()
        await self.runner.cleanup()
        self.speed.stop()
        self.env.stop()

    async def begin(self, mode: str = "tools", camera: bool = True, **kw) -> MiniCPM55Engine:
        kw.setdefault("opening", False)
        self.eng = MiniCPM55Engine("You interview.", "prentiss", mode=mode, video=camera, **kw)
        self.eng.pad_after_s = 0.05
        if camera:
            self.eng.offer_frame(FRAME, (960, 540))
        await self.eng.start()
        return self.eng

    async def mic(self, seconds: float, loud: bool) -> None:
        """One 'second' of 16 kHz audio every 0.1 s."""
        for _ in range(int(seconds * 10)):
            for _ in range(5):
                await self.eng.push_audio(LOUD if loud else QUIET, 16000, is_speech=loud)
            if self.eng.want_video:
                self.eng.offer_frame(FRAME, (960, 540))
            await asyncio.sleep(0.01)

    async def until(self, cond, timeout: float = 4.0) -> None:
        end = time.monotonic() + timeout
        while not cond():
            if time.monotonic() > end:
                self.fail("condition not reached")
            await asyncio.sleep(0.01)

    def names(self) -> list[str]:
        return [e["event"] for e in self.eng.events]


class SessionTests(Base):
    async def test_units_are_one_second_with_exactly_one_picture(self) -> None:
        await self.begin()
        await self.mic(5, False)
        await self.until(lambda: len(self.fake.units) >= 5)
        self.assertEqual({u["n"] for u in self.fake.units}, {16000})
        self.assertTrue(all(u["size"] for u in self.fake.units))
        self.assertEqual(self.fake.closed, [])
        self.assertEqual(self.fake.inits[0]["input_mode"], "omni")
        self.assertFalse(any(k in self.fake.inits[0] for k in ("system_prompt", "instructions", "ref_audio_base64")))

    async def test_audio_only_session_sends_no_picture(self) -> None:
        await self.begin(camera=False)
        await self.mic(3, False)
        self.assertEqual(self.fake.inits[0]["input_mode"], "audio")
        self.assertTrue(all(u["size"] is None for u in self.fake.units))

    async def test_muted_microphone_does_not_stop_the_clock(self) -> None:
        await self.begin()
        await asyncio.sleep(0.8)
        self.assertGreaterEqual(len(self.fake.units), 4)
        self.assertGreaterEqual(self.eng.stats["padded"], 4)

    async def test_camera_loss_sends_a_blank_not_an_old_face(self) -> None:
        await self.begin()
        self.eng.frames.hold_s = 0.1
        await asyncio.sleep(0.6)
        self.assertEqual(self.eng._picture["distinct"], 0)
        self.assertEqual(self.fake.closed, [])

    async def test_late_camera_reopens_once_with_video(self) -> None:
        await self.begin(camera=False)
        self.eng.want_video = True
        for _ in range(60):
            self.eng.offer_frame(FRAME, (960, 540))
            await asyncio.sleep(0.02)
        await self.until(lambda: len(self.fake.inits) == 2)
        self.assertEqual(self.fake.inits[1]["input_mode"], "omni")

    async def test_opening_is_injected_once(self) -> None:
        await self.begin(opening=True)
        await self.until(lambda: self.eng.stats["turns"] == 1)
        self.assertEqual(self.fake.injected, [minicpm55.OPENING])

    async def test_crash_reconnects_and_carries_on_without_greeting_again(self) -> None:
        await self.begin(opening=True)
        await self.until(lambda: self.eng.stats["turns"] == 1)
        self.fake.kill_at = len(self.fake.units) + 1
        await self.until(lambda: len(self.fake.inits) == 2 and self.eng.ready, 8)
        self.assertEqual(len(self.fake.injected), 1)
        self.assertIn("Do not greet again", self.fake.inits[1]["system"]["segments"][1]["text"])
        n = len(self.fake.units)
        await self.mic(3, False)
        self.assertGreater(len(self.fake.units), n)

    async def test_context_full_reopens(self) -> None:
        self.fake.close_at = (3, "context_full")
        await self.begin()
        await self.until(lambda: len(self.fake.inits) == 2, 8)
        self.assertIn("reconnect", self.names())


class FloorTests(Base):
    async def check_reply(self, mode: str) -> None:
        await self.begin(mode)
        await self.mic(2, True)
        await self.mic(8, False)
        await self.until(lambda: self.eng.stats["turns"] == 1)
        turn = next(e for e in self.eng.events if e["event"] == "turn")
        self.assertEqual(turn["text"], "word word word word")
        self.assertEqual(turn["audio_ms"], 4000)
        self.assertGreaterEqual(turn["ttfa_ms"], 0)
        self.assertEqual(sum(len(p) for p, _ in await self.eng.pull_audio()), 4 * 48000)
        self.assertGreater(self.eng.kv, 300)
        self.assertEqual(self.eng.stats["reconnects"], 0)

    async def test_reply_tools_mode(self) -> None:
        await self.check_reply("tools")

    async def test_reply_plain_mode(self) -> None:
        await self.check_reply("plain")

    async def check_barge(self, mode: str) -> None:
        self.fake.turn_units = 30
        self.fake.stubborn = 2
        await self.begin(mode)
        await self.mic(2, True)
        while not self.eng._turn_first_audio:
            await self.mic(0.5, False)
        await self.mic(1, True)
        await self.eng.interrupt()
        self.assertFalse(self.eng.generating)
        self.assertEqual(await self.eng.pull_audio(), [])
        while not self.eng.stats["yield_ms"]:
            await self.mic(1, True)
            self.assertEqual(await self.eng.pull_audio(), [], "old speech leaked after a barge-in")
            self.assertLess(self.eng._unit_n, 60)
        await self.mic(1, True)
        self.assertEqual(await self.eng.pull_audio(), [])
        self.fake.turn_units = 2
        n = self.eng.stats["turns"]
        for _ in range(12):
            await self.mic(1, False)
        await self.until(lambda: self.eng.stats["turns"] > n)
        self.assertTrue(await self.eng.pull_audio(), "the answer after a barge-in was swallowed")
        self.assertEqual((self.eng.stats["barges"], self.eng.stats["yield_timeouts"]), (1, 0))

    async def test_barge_in_tools_mode(self) -> None:
        await self.check_barge("tools")

    async def test_barge_in_plain_mode(self) -> None:
        await self.check_barge("plain")

    async def test_model_that_never_yields_is_heard_again(self) -> None:
        self.fake.turn_units = 60
        self.fake.stubborn = 999
        self.fake.obeys = False
        await self.begin()
        self.eng.yield_max_s = 0.5
        await self.mic(2, True)
        while not self.eng._turn_first_audio:
            await self.mic(0.5, False)
        await self.eng.interrupt()
        await self.until(lambda: self.eng.stats["yield_timeouts"] == 1)
        await self.until(lambda: self.eng.generating)

    async def test_barge_when_model_already_finished_drops_only_the_tail(self) -> None:
        self.fake.audio_lag_s = 0.4
        self.fake.turn_units = 2
        await self.begin()
        await self.mic(2, True)
        while not self.eng._draining_since:
            await self.mic(0.5, False)
        await self.eng.interrupt()
        await self.mic(5, False)
        self.assertEqual(await self.eng.pull_audio(), [])
        await self.mic(2, True)
        for _ in range(10):
            await self.mic(1, False)
        self.assertTrue(await self.eng.pull_audio())

    async def test_an_interruption_makes_it_listen(self) -> None:
        for mode in ("plain", "tools"):
            self.fake.units.clear()
            self.fake.turn_units = 30
            self.fake.stubborn = 3
            await self.begin(mode)
            self.eng.force_listen_on_barge = True
            await self.mic(2, True)
            while not self.eng._turn_first_audio:
                await self.mic(0.5, False)
            await self.eng.interrupt()
            await self.mic(3, True)
            self.assertTrue(any(u["force_listen"] for u in self.fake.units), mode)
            await self.eng.close()

    async def test_a_barge_in_closes_the_turn_at_the_next_second(self) -> None:
        self.fake.turn_units, self.fake.stubborn = 60, 999  # left alone it would never stop
        await self.begin()
        await self.mic(2, True)
        while not self.eng._turn_first_audio:
            await self.mic(0.5, False)
        await self.mic(1, True)
        await self.eng.interrupt()
        await self.mic(3, True)
        await self.until(lambda: self.eng.stats["yield_ms"])
        self.assertEqual(self.eng.stats["yield_timeouts"], 0)

    async def story(self, patience: float, obeys: bool = True) -> list[str]:
        """The pauses of the visit of 30 December, 17:14, ten times faster. The stand-in answers into every one of them."""
        self.fake.obeys = obeys
        await self.begin()
        self.eng.patience = patience
        order = []
        for talk, pause in ((7.7, 1.0), (3.8, 0.9), (1.2, 0.9), (4.8, 0.7), (4.2, 0.7), (2.1, 6.0)):
            await self.mic(talk, True)
            await self.mic(pause, False)
            order.append(self.eng.stats["turns"] + int(self.eng.generating))
        return order

    async def test_it_lets_a_story_be_told_to_the_end(self) -> None:
        def slow(e: MiniCPM55Engine) -> float:  # the rule itself, on the test's clock
            return min(2.5, max(0.0, 0.25 * (e._talked_s - 2.0)))

        with patch.object(MiniCPM55Engine, "pause_s", lambda e: slow(e) / 10):
            order = await self.story(1)
        self.assertEqual(order[:-1], [0] * 5, "it broke into a pause")
        self.assertGreater(order[-1], 0, "it never answered")
        self.assertNotIn("hold_ignored", self.names())

    async def test_an_old_engine_is_noticed(self) -> None:
        with patch.object(MiniCPM55Engine, "pause_s", lambda e: 5.0):
            await self.story(1, obeys=False)
        self.assertIn("hold_ignored", self.names())

    def test_the_pause_grows_with_the_story(self) -> None:
        eng = MiniCPM55Engine("x", "prentiss", mode="tools", video=False)
        eng.patience = 1.0
        for talked, want in ((1.0, 0.0), (3.0, 0.25), (8.0, 1.5), (40.0, 2.5)):
            eng._talked_s = talked
            self.assertAlmostEqual(eng.pause_s(), want)
        now = time.monotonic()
        eng._t_last_voice = now - 2.0
        self.assertTrue(eng._hold(now))
        eng._turn_open, eng._turn_after_s, eng._talked_s = True, 12.0, 0.9  # it breaks in and is cut off
        asyncio.run(eng.interrupt())
        self.assertAlmostEqual(eng._talked_s, 12.9)
        eng._reset_turn()
        eng._talked_s = 3.0
        self.assertFalse(eng._hold(now))  # a short turn: its own timing
        eng.min_pause_s = 2.5  # a conductor asks for time after a hard question
        self.assertTrue(eng._hold(now))
        eng.min_pause_s = 0.0
        eng._talked_s = 0.0  # nobody has spoken yet: it may greet
        eng._t_last_voice = now
        self.assertFalse(eng._hold(now))
        eng._talked_s, eng.patience = 40.0, 0.0
        self.assertFalse(eng._hold(now))


class ToolTests(Base):
    async def test_tool_runs_while_speech_goes_on(self) -> None:
        self.fake.turn_units = 10
        self.fake.call_on_speech = [{"name": "get_next_topic", "arguments": {}}]
        await self.begin(tools=InterviewTools(delay_s=0.4))
        await self.mic(2, True)
        for _ in range(12):
            await self.mic(1, False)
        await self.until(lambda: self.fake.results)
        self.assertIn("next_topic", self.fake.results[0]["content"])
        result = next(e for e in self.eng.events if e["event"] == "tool_result")
        self.assertGreater(result["spoke_meanwhile_ms"], 0)
        self.assertIn("think", self.names())
        self.assertEqual(self.fake.closed, [])

    async def test_malformed_call_is_not_answered_twice(self) -> None:
        self.fake.bad_call = True
        self.fake.call_on_speech = [{"name": "x"}]
        await self.begin()
        await self.mic(2, True)
        await self.mic(6, False)
        await self.until(lambda: self.eng.stats["tool_errors"] == 1)
        await self.mic(2, False)
        self.assertEqual((self.fake.results, self.fake.closed), ([], []))

    async def test_result_of_a_lost_session_is_dropped(self) -> None:
        self.fake.call_on_speech = [{"name": "get_next_topic", "arguments": {}}]
        await self.begin(tools=InterviewTools(delay_s=0.6))
        await self.mic(2, True)
        while "tool_call" not in self.names():
            await self.mic(0.5, False)
        self.fake.kill_at = len(self.fake.units) + 1
        await self.until(lambda: len(self.fake.inits) == 2 and self.eng.ready, 8)
        await asyncio.sleep(0.8)
        self.assertEqual((self.fake.results, self.fake.closed), ([], []))

    async def test_long_call_is_written_across_seconds_while_it_talks(self) -> None:
        """Budget 25 tokens a second: speech goes on while thought and call are written."""
        long_note = "x" * 260
        plan = {1: {"think": "Worth keeping."}, 2: {"calls": [{"name": "note", "arguments": {"text": long_note}}]}}
        self.fake.script = lambda now: {"say": "go on ", **plan.get(now["unit"], {})} if now["unit"] < 9 else {}
        await self.begin(tools=MseDesk("lean"))
        await self.mic(14, True)
        call = next(e for e in self.eng.events if e["event"] == "tool_call")
        self.assertGreaterEqual(call["write_units"], 3)
        self.assertEqual(call["while_speaking"], 1)
        both = self.eng.duplex_summary()
        for what in ("talking", "and_seeing", "and_hearing_them", "and_calling", "and_thinking", "and_getting_results"):
            self.assertGreater(both[what], 0, what)
        self.assertEqual(self.eng.tools.notes[0]["note"], long_note)
        self.assertEqual([x["what"] for x in self.eng.lane][:3], ["thought", "call", "result"])

    async def test_same_call_twice_is_worked_on_once_and_both_are_answered(self) -> None:
        ask = {"name": "get_time", "arguments": {"city": "Nairobi"}}
        self.fake.script = lambda now: {"calls": [ask, dict(ask)]} if now["unit"] == 1 else {}
        desk = MseDesk("lean", {"get_time": Answer("ok", "It is noon.", 0.3)})
        await self.begin(tools=desk)
        await self.mic(12, False)
        self.assertEqual(len(desk.calls), 1)
        self.assertEqual(sorted(json.loads(r["content"])["status"] for r in self.fake.results), ["already_running", "ok"])
        self.assertEqual(self.fake.closed, [])

    async def test_late_tool_is_answered_in_time_and_told_later(self) -> None:
        self.fake.script = lambda now: {"calls": [{"name": "get_time", "arguments": {"city": "Rome"}}]} if now["unit"] == 1 else {}
        await self.begin(tools=MseDesk("lean", {"get_time": Answer("ok", "It is noon.", 0.7)}))
        self.eng.tool_timeout_s = 0.2
        await self.mic(16, False)
        self.assertEqual([json.loads(r["content"])["status"] for r in self.fake.results], ["late"])
        self.assertIn("It is noon.", self.fake.injected[-1])
        self.assertEqual((self.eng.stats["tool_late"], self.fake.closed), (1, []))

    async def test_guidance_newest_wins_and_is_rationed(self) -> None:
        await self.begin(tools=MseDesk("lean"))
        self.eng.steer_every_s = 0.6
        for text in ("ask about sleep", "ask about appetite", "ask about energy"):
            await self.eng.steer(text)
        await self.mic(2, False)
        await self.eng.steer("ask about work")
        await self.eng.steer("ask about home")
        await self.mic(2, False)
        self.assertEqual(len(self.fake.injected), 1)
        self.assertTrue(self.fake.injected[0].endswith("ask about energy"))
        await self.mic(7, False)
        await self.eng.steer("ask about home")  # nothing new
        await self.mic(8, False)
        self.assertEqual([x.rsplit(": ", 1)[1] for x in self.fake.injected], ["ask about energy", "ask about home"])

    async def test_leak_is_noticed(self) -> None:
        self.fake.script = lambda now: {1: {"say": "Let me use get_time. ", "end": True}, 3: {"say": "How is your sleep? ", "end": True}}.get(now["unit"])
        await self.begin(tools=MseDesk("lean"))
        await self.mic(22, False)
        self.assertEqual(self.eng.stats["leaks"], 1)

    async def test_think_off_uses_the_other_wording(self) -> None:
        await self.begin(tools=MseDesk("lean"), think="off", budget=(80, 45))
        init = self.fake.inits[0]
        self.assertIn("[Current State] no_think, fast spoken responses", init["system"]["segments"][0]["text"])
        self.assertIn("# Tools", init["system"]["segments"][1]["text"])
        self.assertEqual(init["config"]["unit_policy"]["non_spoken_budgets_while_speaking"], [45])
        self.assertEqual([t["function"]["name"] for t in init["system"]["tools"]], [t["function"]["name"] for t in lean_specs()])

    async def test_unknown_tool_and_bad_arguments_still_answer(self) -> None:
        t = InterviewTools(delay_s=0)
        self.assertIn("error", json.loads(await t.run("nope", None)))
        self.assertIn("error", json.loads(await t.run("save_note", "{broken")))
        self.assertTrue(json.loads(await t.run("save_note", '{"topic":"sleep","note":"three hours"}'))["saved"])


class FrameTests(unittest.TestCase):
    def feed(self, st: FrameStacker, fps: int = 15) -> None:
        for i in range(fps + 1):
            shade = i * 10
            st.offer(Image.new("RGB", (960, 540), (shade, shade, shade)).tobytes(), (960, 540), "RGB", now=100 + i / fps)

    def test_grid_is_oldest_first_and_evenly_spaced(self) -> None:
        for stack, side in ((1, 1), (4, 2), (9, 3)):
            st = FrameStacker(stack, "high")
            self.feed(st)
            pic = st.compose(now=101.0)
            img = Image.open(io.BytesIO(pic.jpeg))
            cw, ch = st.cell
            self.assertEqual(img.size, (side * cw + (side - 1) * LINE, side * ch + (side - 1) * LINE))
            shades = [img.getpixel((c * (cw + LINE) + cw // 2, r * (ch + LINE) + ch // 2))[0] for r in range(side) for c in range(side)]
            self.assertEqual(shades, sorted(shades))
            self.assertAlmostEqual(shades[-1], 150, delta=4)
            self.assertEqual(pic.distinct, stack)
            if stack > 1:
                steps = np.diff(shades)
                self.assertLessEqual(max(steps) - min(steps), 14)

    def test_slow_camera_is_reported_not_hidden(self) -> None:
        st = FrameStacker(9, "low")
        self.feed(st, fps=5)
        self.assertLessEqual(st.compose(now=101.0).distinct, 6)

    def test_crop_keeps_the_middle(self) -> None:
        self.assertEqual(crop_4_3(Image.new("RGB", (960, 540))).size, (720, 540))
        self.assertEqual(crop_4_3(Image.new("RGB", (480, 640))).size, (480, 360))

    def test_engine_cuts_land_on_the_joints(self) -> None:
        """Port of llava_uhd::get_best_grid: one tile per frame at high detail."""
        import math

        for stack, side in ((4, 2), (9, 3)):
            st = FrameStacker(stack, "high")
            w = side * st.cell[0] + (side - 1) * LINE
            h = side * st.cell[1] + (side - 1) * LINE
            multiple = min(math.ceil(w * h / 448**2), st.max_slices)
            grids = [
                (m, n // m)
                for n in (multiple - 1, multiple, multiple + 1)
                if n != 1 and n <= st.max_slices
                for m in range(1, n + 1)
                if n % m == 0
            ]
            best = min(grids, key=lambda g: abs(math.log(w / h) - math.log(g[0] / g[1])))
            self.assertEqual(best, (side, side))


class HoldTests(unittest.TestCase):
    """A listening sound over the interviewer's speech is not an interruption; talking on is."""

    def interrupts_after(self, pattern: str, needs_voice: bool = True, rms: float = 2000.0) -> float | None:
        """One character is 0.1 s: # voice, . silence. Silero says start 0.2 s in and stop 1.2 s after the last."""
        import barge_in

        with patch.multiple(barge_in, HOLD_NEEDS_VOICE=needs_voice, INTERRUPT_MIN_S=0.7):
            vad = barge_in.LiveKitSileroVad()
            vad.bot_playing = True
            last = len(pattern.rstrip("."))
            for i, mark in enumerate(pattern.ljust(last + 14, ".")):
                now = 100 + i / 10
                vad.last_rms = rms if mark == "#" else 20.0
                if vad._pending_start:
                    vad._count_voice(vad.last_rms, 0.1, now)
                kind = "start" if i == 2 else "stop" if i == last + 12 else "inference_done"
                if vad.apply_event(kind, now=now) == "start":
                    return round(i / 10, 1)
        return None

    def test_mm_hm_does_not_interrupt(self) -> None:
        self.assertIsNone(self.interrupts_after("#######"))
        self.assertIsNone(self.interrupts_after("#######.......#######"))

    def test_talking_on_does(self) -> None:
        self.assertAlmostEqual(self.interrupts_after("####################"), 0.9, delta=0.11)
        self.assertAlmostEqual(self.interrupts_after("####################", rms=250.0), 0.9, delta=0.11)
        self.assertAlmostEqual(self.interrupts_after("####....############"), 1.3, delta=0.11)

    def silenced_after(self, pattern: str, bot_at: int) -> float | None:
        """The patient is in mid-turn and the bot begins at step ``bot_at``."""
        import barge_in

        with patch.multiple(barge_in, HOLD_NEEDS_VOICE=True, INTERRUPT_MIN_S=0.7):
            vad = barge_in.LiveKitSileroVad()
            vad.last_rms = 2000
            vad._emit_start(100.0)
            for i, mark in enumerate(pattern):
                vad.bot_playing = i >= bot_at
                if vad._talked_over(2000.0 if mark == "#" else 60.0, 0.1, 100 + i / 10):
                    return round((i - bot_at) / 10, 1)
        return None

    def test_bot_that_began_in_a_pause_is_silenced_if_the_patient_goes_on(self) -> None:
        self.assertAlmostEqual(self.silenced_after("#####......#############", 10), 0.9, delta=0.21)
        self.assertAlmostEqual(self.silenced_after("####################", 5), 0.8, delta=0.11)
        self.assertIsNone(self.silenced_after("##########....................", 5))  # they were just finishing
        self.assertIsNone(self.silenced_after("#####......#######..........", 9))  # "mm-hm"

    def test_a_bump_on_the_microphone_does_not_hide_the_voice(self) -> None:
        """30 December, 17:14:58: it began in a pause, he talked on for 2.1 s, and it was never silenced."""
        import barge_in

        with patch.multiple(barge_in, HOLD_NEEDS_VOICE=True, INTERRUPT_MIN_S=0.7):
            vad = barge_in.LiveKitSileroVad()
            vad.last_rms = 1500
            vad._emit_start(100.0)
            cut = None
            for i in range(700):  # 10 ms each
                t = i / 100
                talking = t < 4.0 or 4.7 <= t < 6.8
                rms = 10190.0 if 3.0 <= t < 3.05 else (1500.0 if i % 20 < 11 else 250.0) if talking else 40.0  # syllables
                vad.bot_playing = t >= 4.5
                if vad._talked_over(rms, 0.01, 100 + t):
                    cut = t - 4.7
                    break
        self.assertIsNotNone(cut)
        self.assertAlmostEqual(cut, 0.8, delta=0.2)

    def test_other_backends_keep_their_behaviour(self) -> None:
        self.assertAlmostEqual(self.interrupts_after("#######", needs_voice=False), 0.9, delta=0.11)


class SilentLaneTests(unittest.IsolatedAsyncioTestCase):
    def test_every_style_names_the_slots_and_quiet_forbids_the_announcement(self) -> None:
        for style in STYLES:
            for think in ("on", "off"):
                for camera in (True, False):
                    text = framing(style, think, camera)
                    self.assertIn("ai_non_spoken_slot", text)
                    self.assertEqual("user_video_slot" in text, camera, (style, think))
                    self.assertNotIn("{", text)
        state = framing("quiet", "on", True).rsplit("[Current State]", 1)[1]
        self.assertIn("cautious spoken responses, fast tool calls", state)
        self.assertIn("early response allowed for ai_non_spoken", state)

    def test_protocol_text_is_checked_before_it_is_used(self) -> None:
        with self.assertRaises(ValueError):
            extract(b"something else")
        with patch.dict(os.environ, {"MC55_DIR": "/nowhere"}):
            self.assertEqual(protocol(), SHORT_PROTOCOL)

    def test_announcements_are_found_and_ordinary_talk_is_not(self) -> None:
        for bad in ("Let me check that.", "One moment.", "Hmm. That sounds hard.", "Okay. Mm-hm.", "I'll make a note of that.", "I'm looking that up.",
                    "Hold on.", "Just a second.", "Let me just take a look.", "Um, how is your sleep?"):  # fmt: skip
            self.assertIsNotNone(FILLER.search(bad), bad)
        for good in ("How is your sleep?", "Take your time.", "Tell me more about that moment.", "What do you think about at night?", "Let me ask you about work.",
                     "Did you write that down?", "Is there anyone who checks on you?", "Of course."):  # fmt: skip
            self.assertIsNone(FILLER.search(good), good)

    def test_look_closer_enlarges_one_part_and_ends(self) -> None:
        f = FrameStacker(4, "low")
        img = Image.new("RGB", (960, 720), (0, 0, 0))
        img.paste((255, 255, 255), (576, 0, 960, 720))  # the right 40 percent is white
        f.offer(img.tobytes(), img.size, now=100.0)
        grid, small = f.compose(100.1), Image.open(io.BytesIO(f.compose(100.1).jpeg)).size
        f.focus("right", 4.0, now=100.1)
        near = f.compose(100.2)
        big = Image.open(io.BytesIO(near.jpeg))
        self.assertEqual((grid.slices, near.slices, near.frames, big.size), (1, 4, 1, (896, 672)))
        self.assertGreater(big.size[0], small[0])
        self.assertGreater(np.asarray(big.convert("L")).mean(), 150)  # two thirds white now
        f.offer(img.tobytes(), img.size, now=105.0)
        self.assertEqual(f.compose(105.0).slices, 1)

    def test_a_sharp_second_shows_the_same_frames_finer(self) -> None:
        f = FrameStacker(4, "low")
        for i in range(8):
            f.offer(FRAME, (960, 540), now=100.0 + i / 8)
        plain, sharp = f.compose(100.9), f.compose(100.9, sharp=True)
        self.assertEqual((plain.frames, plain.slices, plain.size), (4, 1, (646, 486)))
        self.assertEqual((sharp.frames, sharp.slices, sharp.size), (4, 4, (1286, 966)))
        self.assertEqual(Image.open(io.BytesIO(sharp.jpeg)).size, sharp.size)
        self.assertEqual(f.compose(110.0, sharp=True).slices, 1)  # no camera: a blank needs no detail

    def test_a_gap_in_its_speech_around_a_call_is_measured(self) -> None:
        rig = Rig(types.SimpleNamespace(events=[], stats={}))
        # speaks 0 to 10 s with a hole from 5.0 to 6.2; the patient speaks from 12 to 13
        rig.loud = [(i / 50, 12 <= i / 50 < 13, i / 50 < 10 and not 5 <= i / 50 < 6.2) for i in range(700)]
        self.assertAlmostEqual(rig.break_at(5.1), 1.2, delta=0.05)
        self.assertAlmostEqual(rig.break_at(2.0), 0.02, delta=0.02)
        self.assertIsNone(rig.break_at(12.5))
        self.assertEqual([rig.during(t) for t in (2.0, 12.5, 11.0)], ["talking", "listening", "silence"])
        rig.engine.events.append({"t": 5.1, "event": "turn"})  # it had finished, and began again: not a break
        self.assertLess(rig.break_at(5.1), 0.1)

    def test_every_case_is_complete(self) -> None:
        ids = [c.id for c in ALL]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), set(EXPECT))
        self.assertEqual(set(ids), set(QUAL))
        for c in ALL:
            q = QUAL[c.id]
            self.assertGreaterEqual(len(q.examples), 3, c.id)
            self.assertIn(q.page, {"yes", "partial", "scripted"}, c.id)
            for field in (q.setup, q.chart, q.hear, q.fail):
                self.assertTrue(field.strip(), c.id)
        cards = examples_cards()
        self.assertEqual(len(cards), sum(len(QUAL[c.id].examples) for c in ALL))
        self.assertEqual({card["case"] for card in cards}, set(ids))
        self.assertEqual(len({card["id"] for card in cards}), len(cards))
        payload = examples_payload()
        self.assertEqual(payload["cases"], len(ALL))
        self.assertEqual(payload["examples"], len(cards))
        json_path = Path(__file__).resolve().parents[2] / "frontend" / "src" / "examples.json"
        if json_path.is_file():
            self.assertEqual(
                json.loads(json_path.read_text(encoding="utf-8"))["cards"],
                payload["cards"],
                "write it again: python3 agent/src/mse_cases.py --examples",
            )
        guide = Path(__file__).resolve().parents[2] / "docs" / "MINICPM55_CASES.md"
        text = explain()
        for c in ALL:
            self.assertIn(f"### {c.id}:", text)
            self.assertIn("**Examples you can say or do.**", text)
            for step, *a in c.steps:
                if step == "say":
                    self.assertTrue((assets() / f"{a[0]}.wav").is_file(), a[0])
                    self.assertIn(a[0], LINES)
        if guide.is_file():  # not in the container
            self.assertEqual(guide.read_text(encoding="utf-8").strip(), text.strip(), "write it again: python3 agent/src/mse_cases.py > docs/MINICPM55_CASES.md")


# msestream's own tool list is not in this repository: MC55_DIR=models/minicpm55 to include these.
needs_copy = unittest.skipUnless(catalogue().is_file(), "msestream's tool list is not copied")


class DeskTests(unittest.IsolatedAsyncioTestCase):
    SAMPLES = {
        "note": {"text": "four hours of sleep"}, "ask_item": {"item": "sleep"}, "check_visibility": {},
        "request_specialist": {"who": "observer", "question": "Is he tearful?"},
        "let_them_talk": {}, "look_closer": {"part": "right"}, "recall_visit_moments": {"query": "sleep"}, "get_time": {"city": "Nairobi"},
        "show_message": {"text": "Tuesday at nine"}, "clear_message": {},
        "escalate_safety_alert": {"kind": "si", "text": "better off without me"},
    }  # fmt: skip

    def test_lean_calls_pass_their_own_check(self) -> None:
        self.assertEqual({t["function"]["name"] for t in lean_specs()}, set(self.SAMPLES))
        for name, args in self.SAMPLES.items():
            self.assertEqual(problem(name, args, lean_specs()), "", name)

    def test_without_the_copy_the_page_falls_back_to_lean(self) -> None:
        with patch.dict(os.environ, {"MC55_DIR": "/nowhere", "MC55_TOOLSET": "msestream"}), self.assertLogs("mse_desk"):
            self.assertEqual(make_tools().menu, "lean")

    @needs_copy
    def test_every_lean_call_is_one_msestream_accepts(self) -> None:
        exact = msestream_specs()
        topics = next(t["function"]["parameters"]["properties"]["item"]["enum"] for t in exact if t["function"]["name"] == "ask_item")
        self.assertEqual(set(TOPICS), set(topics))
        for name, args in self.SAMPLES.items():
            if name in LOCAL:
                continue
            self.assertEqual(problem(name, to_msestream(name, args), exact), "", name)
        for who in ("examiner", "formulator"):
            self.assertEqual(problem("request_specialist", to_msestream("request_specialist", {"who": who, "question": "q"}), exact), "")

    def test_rules_name_only_tools_that_exist(self) -> None:
        for menu in ("lean", "msestream") if catalogue().is_file() else ("lean",):
            desk = MseDesk(menu)
            for name in desk.names:
                self.assertIn(name, desk.rules())
                self.assertIn(name, desk.rules(short=True))
            self.assertLess(len(desk.rules(short=True)), len(desk.rules()) / 2)
        self.assertNotIn("get_time", rules(["note"]))

    async def test_refuses_bad_calls_and_never_invents(self) -> None:
        desk = MseDesk("lean")
        for name, args in (("nope", {}), ("get_time", {}), ("get_time", "not json"), ("ask_item", {"item": "shoes"}), ("note", {"text": "a", "x": 1})):
            self.assertEqual((await desk.answer(name, args)).status, "refused", name)
        self.assertEqual((await desk.answer("get_time", {"city": "Atlantis"})).status, "unavailable")
        self.assertEqual((await desk.answer("recall_visit_moments", {"query": "sleep"})).status, "nothing_found")
        await desk.answer("note", {"text": "four hours of sleep"})
        self.assertIn("four hours", (await desk.answer("recall_visit_moments", {"query": "sleep"})).text)
        await desk.answer("show_message", {"text": "Tuesday at nine"})
        self.assertEqual(desk.screen, "Tuesday at nine")
        await desk.answer("clear_message", {})
        self.assertEqual(desk.screen, "")

    def test_clock_and_leak_words(self) -> None:
        now = datetime(2026, 12, 29, 16, 42, tzinfo=timezone.utc)
        self.assertEqual(clock("Nairobi, Kenya", now), "It is seven forty-two in the evening in Nairobi.")
        self.assertEqual(clock("Houston", now), "It is ten forty-two in the morning in Houston.")
        self.assertEqual(clock("Atlantis", now), "")
        self.assertIsNone(LEAK.search("Let me check the time. Did you notice anything? I can note that you sleep little."))
        self.assertIsNotNone(LEAK.search("The observer says you look tired."))


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import token_server as ts

        self.ts = ts
        self.tmp = tempfile.TemporaryDirectory()
        for v in ("prentiss", "lawton"):
            d = Path(self.tmp.name) / "voices" / v
            d.mkdir(parents=True)
            (d / "prompt_cache.gguf").touch()
        self.env = patch.dict(
            os.environ,
            {"MODEL_BACKEND": "minicpm55", "MODEL_NAME": "openbmb/MiniCPM-o-5_5-gguf", "MC55_DIR": self.tmp.name, "MC55_VOICE": "prentiss"},
        )
        self.env.start()
        ts._ready_cache = None

    async def asyncTearDown(self) -> None:
        self.ts._ready_cache = None
        self.env.stop()
        self.tmp.cleanup()

    async def test_only_prepared_voices_are_offered(self) -> None:
        got = await self.ts.api_voices()
        self.assertEqual([v["id"] for v in got["voices"]], ["prentiss", "lawton", "bundled"])
        self.assertEqual((got["family"], got["default"]), ("minicpm", "prentiss"))

    async def ready(self, health: dict) -> dict:
        self.ts._ready_cache = None
        with patch.object(self.ts, "livekit_tcp_ok", new=AsyncMock(return_value=(True, "ok"))):
            with patch.object(self.ts, "engine_health", new=AsyncMock(return_value=health)):
                return await self.ts.admission_status()

    async def test_greenroom_holds_until_the_model_is_loaded(self) -> None:
        self.assertEqual((await self.ready({"reachable": False}))["phase"], "waiting_model")
        self.assertFalse((await self.ready({"reachable": True, "ready": False, "phase": "loading"}))["admit"])
        ready = await self.ready({"reachable": True, "ready": True, "voice": "prentiss", "mode": "tools"})
        self.assertTrue(ready["admit"])
        self.assertEqual(ready["voice"], "prentiss")

    async def test_other_voice_reloads_and_holds(self) -> None:
        conf = AsyncMock(return_value={})
        health = AsyncMock(return_value={"ready": True, "voice": "prentiss"})
        with patch.object(self.ts, "engine_health", new=health), patch.object(self.ts, "engine_configure", new=conf):
            self.assertIsNone(await self.ts._voice55_hold("prentiss"))
            conf.assert_not_awaited()
            self.assertIn("lawton", await self.ts._voice55_hold("lawton"))
            conf.assert_awaited_once_with(voice="lawton")

    async def test_voice_load_starts_without_opening_the_room(self) -> None:
        from fastapi import Request

        conf = AsyncMock(return_value={})
        health = AsyncMock(return_value={"ready": True, "voice": "prentiss"})
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/voices/load",
            "raw_path": b"/api/voices/load",
            "query_string": b"voice=lawton",
            "headers": [],
            "client": ("127.0.0.1", 9),
            "server": ("test", 80),
        }
        with patch.object(self.ts, "engine_health", new=health), patch.object(self.ts, "engine_configure", new=conf):
            body = await self.ts.api_voices_load(Request(scope))
        self.assertTrue(body["ok"])
        self.assertTrue(body["loading"])
        self.assertEqual(body["voice"], "lawton")
        self.assertIn("lawton", body["message"])
        conf.assert_awaited_once_with(voice="lawton")
        self.assertFalse(self.ts._bots)

        scope["query_string"] = b"voice=prentiss"
        health_ready = AsyncMock(return_value={"ready": True, "voice": "prentiss"})
        with patch.object(self.ts, "engine_health", new=health_ready), patch.object(self.ts, "engine_configure", new=conf):
            ready_body = await self.ts.api_voices_load(Request(scope))
        self.assertEqual(ready_body, {"ok": True, "loading": False, "voice": "prentiss"})

    async def test_session_builds_the_right_engine(self) -> None:
        from agent import SpeechSession

        s = SpeechSession("r", voice_id="lawton")
        self.assertIsInstance(s.engine, MiniCPM55Engine)
        self.assertEqual((s.path, s.voice_id), ("minicpm55", "lawton"))
        await s._on_video(FRAME, (960, 540), "RGB", "p")
        self.assertTrue(s.engine.frames.fresh())

    async def test_model_barge_mode_never_flushes_playback(self) -> None:
        from agent import SpeechSession

        s = SpeechSession("r", voice_id="prentiss")
        for barge, want in (("client", 1), ("model", 0)):
            s.engine.barge = barge
            s.engine._turn_open = True
            with patch.object(s.vad, "feed", return_value="start"), patch.object(s.engine, "interrupt", new=AsyncMock()) as hit:
                await s._on_audio(LOUD, 16000, "patient-1")
                self.assertEqual(hit.await_count, want)



class QuickWinTests(Base):
    async def units(self, n: int) -> None:
        for _ in range(n):
            self.eng.offer_frame(FRAME, (960, 540))
            await self.eng.send_unit(b"\0" * minicpm55.UNIT_BYTES)
            await self.until(lambda: self.eng.lag_units == 0)

    async def test_one_second_in_five_is_sharp(self) -> None:
        await self.begin(tools=MseDesk("lean"))
        self.eng.pad_after_s = 1e9
        await self.units(20)
        self.assertEqual([i for i, u in enumerate(self.fake.units) if u["slices"] == 4], [4, 9, 14, 19])
        self.assertEqual({u["size"] for u in self.fake.units}, {(646, 486), (1286, 966)})
        self.assertEqual((self.eng.stats["sharp"], self.fake.closed), (4, []))
        self.assertAlmostEqual(self.eng.gauge.rate, 95 + 55 + (307 - 55) / 5, delta=8)  # the gauge knows what it costs

    async def test_sharp_is_off_when_told_and_when_all_is_sharp_already(self) -> None:
        for kw in ({"sharp_every": 0}, {"detail": "high"}):
            eng = MiniCPM55Engine("x", mode="tools", **kw)
            self.assertEqual(eng.sharp_every, 0)

    async def test_sharp_stops_when_it_makes_the_model_slow(self) -> None:
        await self.begin(tools=MseDesk("lean"))
        self.eng.pad_after_s = 1e9
        for unit in (4, 5, 9):
            self.eng._sharp = {unit}
            self.eng._mind_sharp(unit, 900)
        self.eng._sharp = {14}
        self.eng._mind_sharp(13, 2000)  # a slow ordinary second is not its fault
        self.assertEqual(self.eng.sharp_every, 0)
        self.assertEqual(self.names().count("sharp_off"), 1)

    async def test_short_wording_reaches_the_model_and_full_is_the_default(self) -> None:
        prompt = str(HERE.parents[1] / "minicpm55" / "prompt.txt")
        with patch.dict(os.environ, {"MC55_PROMPT_FILE": prompt}):
            for wording in ("", "full", "short"):
                with patch.dict(os.environ, {"MC55_PROMPT": wording}):
                    eng = MiniCPM55Engine("", mode="tools", tools=MseDesk("lean"))
                text = eng.init_message()["payload"]["system"]["segments"][1]["text"]
                self.assertEqual("End every reply with one open question" in text, wording == "short")
                self.assertEqual(len(text) < 2250, wording == "short", len(text))
                self.assertIn("AI interviewer", text)


class VisitMemoryTests(unittest.TestCase):
    def fill(self) -> VisitMemory:
        m = VisitMemory()
        now = [0.0]
        m.clock = lambda: now[0]
        for at, who, text in (
            (5, "it", "What brings you in today?"), (8, "you", "My sister Rosa made me come. She lives in Tulsa."), (12, "note", "sister Rosa brought him in"),
            (60, "it", "How have you been sleeping?"), (64, "you", "About four hours a night, and I lie there going over things from work."),
            (70, "note", "sleeps four hours a night"), (120, "note", "no, sleeps six hours a night"),
            (300, "it", "Do you drink any alcohol?"), (304, "you", "No, never."),
            (400, "it", "And your work?"), (404, "you", "They let me go in March, the whole plant shut down and nobody told us anything."),
        ):  # fmt: skip
            now[0] = float(at)
            {"it": m.spoke, "you": m.heard, "note": m.note}[who](text)
        return m

    def test_finds_notes_words_and_the_question_that_was_answered(self) -> None:
        m = self.fill()
        for query, want in (("sister name", "Rosa"), ("where sister lives", "Tulsa"), ("sleep hours", "six hours"), ("alcohol drinking", "No, never."), ("lost job plant", "March")):
            found, text = m.lookup(query)
            self.assertTrue(found and want in text, (query, text))
        self.assertIn("In minute 6, after you said", m.lookup("alcohol")[1])

    def test_a_miss_is_a_miss_and_shows_what_is_there(self) -> None:
        found, text = self.fill().lookup("medication dose")
        self.assertFalse(found)
        self.assertIn("no record", text)
        self.assertIn("do not know", text)
        self.assertIn("sister Rosa", text)  # it may only have used other words
        self.assertEqual(VisitMemory().lookup("sleep"), (False, "There is no record of that. You do not know what they said about it."))
        self.assertFalse(VisitMemory().lookup("")[0])

    def test_answers_fit_into_a_tool_result(self) -> None:
        m = VisitMemory()
        for i in range(400):
            m.spoke("And how did that make you feel about going back to work again? " * 4)
            m.heard(f"work was hard {i} " * 40)
            m.note(f"work trouble number {i} " * 12)
        for query in ("work trouble", "zebra"):
            self.assertLess(len(Answer("ok", m.lookup(query)[1]).wire()), 1150)
        self.assertLess(len(m.summary()), 3600)

    def test_summary_keeps_alerts_the_last_word_and_what_was_never_noted(self) -> None:
        m = self.fill()
        m.alert("thinks of ending his life")
        m.topic("sleep")
        text = m.summary()
        for want in ("ending his life", "[min 1] sister Rosa", "six hours", "plant shut down", "Topics you have already opened: sleep.", "recall_visit_moments"):
            self.assertIn(want, text)
        self.assertNotIn("four hours a night;", text)  # corrected later
        self.assertNotIn("How have you been sleeping", text)  # its own old lines invite repeating them
        self.assertNotIn("recall_visit_moments", m.summary(look_up=False))
        self.assertEqual(VisitMemory().summary(), "")

    def test_a_long_visit_is_thinned_evenly_and_never_loses_an_alert(self) -> None:
        m = VisitMemory()
        now = [0.0]
        m.clock = lambda: now[0]
        for i in range(300):
            now[0] = i * 10.0
            m.note(" ".join(f"{w}{chr(97 + i % 26)}{chr(97 + i // 26)}" for w in ("fact", "alpha", "beta", "gamma")))
            if i == 150:
                m.alert("voice tells him to jump")
        text = m.summary()
        self.assertIn("voice tells him to jump", text)
        minutes = [int(x) for x in re.findall(r"\[min (\d+)\]", text)]
        self.assertLess(min(minutes), 4)
        self.assertGreater(max(minutes), 46)
        self.assertLess(len(text), 3300)

    def test_picture_slots_are_the_engines(self) -> None:
        # Checked against vision.cpp of llama.cpp-omni 0f7114f0, compiled by itself, on 3,006 sizes.
        for size, most, want in (((640, 480), 1, (65, 10)), ((646, 486), 1, (65, 10)), ((1286, 966), 4, (326, 19)), ((896, 672), 4, (326, 19)), ((1548, 1164), 9, (652, 28))):
            self.assertEqual(picture_slots(*size, most), want)

    def test_gauge(self) -> None:
        g = Gauge(131072)
        kv = 2900
        g.second(kv, 55)
        seconds = 0
        while not g.drops:
            kv += 36
            seconds += 1
            gone = g.second(kv, 55) if g.used < g.full else g.second(kv - 6500, 55)
        self.assertAlmostEqual(seconds / 60, 22.7, delta=0.3)  # not the hour that 36 a second suggests
        self.assertAlmostEqual(gone, 131072 / 8 / 91, delta=3)
        self.assertEqual(g.percent, 87)
        self.assertEqual((Gauge(0).percent, Gauge(0).left_s, Gauge(0).span_s), (-1, -1, 0.0))


class RememberTests(Base):
    async def quick(self, seconds: int) -> None:
        """Seconds of the visit as fast as the engine takes them."""
        for _ in range(seconds):
            self.eng.offer_frame(FRAME, (960, 540))
            await self.eng.send_unit(b"\0" * minicpm55.UNIT_BYTES)
            await self.until(lambda: self.eng.lag_units == 0)

    async def start_quick(self, **env: str) -> None:
        self.fake.unit_s = 0.0
        self.fake.script = lambda now: {"calls": [{"name": "note", "arguments": {"text": "sister Rosa"}}]} if now["unit"] == 1 else {}
        with patch.dict(os.environ, env):
            await self.begin(tools=MseDesk("lean"))
        self.eng.pad_after_s = 1e9

    async def test_summary_goes_in_silently_every_few_minutes(self) -> None:
        await self.start_quick(MC55_RECAP_MIN="1")
        await self.quick(100)
        self.assertEqual(self.fake.injected, [])  # due after 60 s; nobody is telling a story, so it waits 45 more
        await self.quick(10)
        self.assertEqual(len(self.fake.injected), 1)
        self.assertIn("sister Rosa", self.fake.injected[0])
        held = [i for i, u in enumerate(self.fake.units) if u["force_listen"]]
        self.assertEqual(held, [104])  # only the second that carried it
        self.assertEqual(self.eng.said, [])
        row = next(r for r in self.eng.chart.rows.values() if r["name"] == "recap")
        self.assertEqual(row["kind"], "guidance")
        self.assertIn("recap", self.names())

    async def test_nothing_new_is_not_sent_twice_but_does_not_fade(self) -> None:
        await self.start_quick(MC55_RECAP_MIN="1")
        await self.quick(110)
        await self.quick(114)
        self.assertEqual(len(self.fake.injected), 1)
        await self.quick(20)
        self.assertEqual(len(self.fake.injected), 2)

    async def test_it_can_be_switched_off(self) -> None:
        await self.start_quick(MC55_RECAP_MIN="0")
        await self.quick(130)
        self.assertEqual(self.fake.injected, [])

    async def test_goes_in_while_the_patient_tells_a_story(self) -> None:
        with patch.dict(os.environ, {"MC55_PATIENCE": "1"}):
            await self.begin(tools=MseDesk("lean"))
        self.eng.tools.memory.note("sister Rosa")
        self.eng._since_recap = 299
        self.eng._talked_s, self.eng._voice_on, self.eng._t_last_voice = 12.0, True, time.monotonic()
        await self.eng.send_unit(b"\0" * minicpm55.UNIT_BYTES)
        self.assertEqual(self.eng.stats["recaps"], 1)

    async def test_never_between_a_short_answer_and_its_reply(self) -> None:
        await self.begin(tools=MseDesk("lean"))
        self.eng.tools.memory.note("sister Rosa")
        self.eng._since_recap = 400
        self.eng._talked_s, self.eng._t_last_voice = 1.2, time.monotonic()
        await self.eng.send_unit(b"\0" * minicpm55.UNIT_BYTES)
        self.assertEqual(self.eng.stats["recaps"], 0)

    async def test_a_dropped_line_does_not_lose_the_visit(self) -> None:
        self.fake.kill_at = 6
        await self.begin(tools=MseDesk("lean"))
        self.eng.tools.memory.note("sister Rosa")
        self.eng.said.append("How are you?")
        await self.mic(10, False)
        await self.until(lambda: len(self.fake.inits) == 2)
        text = self.fake.inits[1]["system"]["segments"][1]["text"]
        self.assertIn("sister Rosa", text)
        self.assertIn("Do not greet again", text)
        self.assertNotIn("sister Rosa", json.dumps(self.fake.inits[0]))

    async def test_full_memory_is_noticed_and_the_facts_survive(self) -> None:
        self.fake.memory = 4000  # moments at which the stand-in drops its oldest part
        await self.start_quick()
        self.eng.gauge = minicpm55.Gauge(8192)
        await self.quick(45)
        self.assertGreaterEqual(self.eng.gauge.drops, 1)
        self.assertGreater(self.eng.stats["forgot_s"], 0)
        self.assertIn("memory_drop", self.names())
        self.assertTrue(any(r["kind"] == "memory" for r in self.eng.chart.rows.values()))
        self.assertIn("Rosa", self.eng.memory.lookup("sister")[1])
        snap = self.eng.stream_snapshot()
        self.assertEqual((snap["memory_drops"], snap["forgot_s"]), (self.eng.gauge.drops, self.eng.stats["forgot_s"]))

    async def test_captions_feed_the_memory_with_the_right_question(self) -> None:
        await self.begin(tools=MseDesk("lean"))
        self.eng.memory.spoke("Who came with you?", 0.0)
        n = self.eng.chart.speech("you", 2.0)
        self.eng._caption(n, "My sister Rosa.")
        self.eng.memory.spoke("That is kind of her.", self.eng.chart.spans[n]["t1"] + 1)
        self.eng._caption(n, "She drove me.")  # the second half arrives after the reply has begun
        self.assertEqual([(e.text, e.asked) for e in self.eng.memory.entries], [("My sister Rosa.", "Who came with you?"), ("She drove me.", "Who came with you?")])


if __name__ == "__main__":
    unittest.main()
