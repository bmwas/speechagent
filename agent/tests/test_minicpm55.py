"""MiniCPM-o 5.5 client against a strict stand-in engine. No GPU, no weights."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import time
import unittest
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
from minicpm55 import MiniCPM55Engine  # noqa: E402

LOUD = (np.sin(np.arange(320) * 0.3) * 6000).astype("<i2").tobytes()
QUIET = b"\0" * 640
FRAME = Image.new("RGB", (960, 540), (10, 200, 10)).tobytes()


class Base(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.fake = FakeEngine()
        self.runner, port = await serve(self.fake)
        self.env = patch.dict(os.environ, {"MC55_ENGINE_WS": f"ws://127.0.0.1:{port}/backend", "MC55_CAMERA_WAIT_S": "0"})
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

    async def test_force_listen_only_in_plain_mode(self) -> None:
        for mode, want in (("plain", True), ("tools", False)):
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
            self.assertEqual(any(u["force_listen"] for u in self.fake.units), want, mode)
            await self.eng.close()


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
        self.assertTrue((await self.ready({"reachable": True, "ready": True, "voice": "prentiss", "mode": "tools"}))["admit"])

    async def test_other_voice_reloads_and_holds(self) -> None:
        conf = AsyncMock(return_value={})
        health = AsyncMock(return_value={"ready": True, "voice": "prentiss"})
        with patch.object(self.ts, "engine_health", new=health), patch.object(self.ts, "engine_configure", new=conf):
            self.assertIsNone(await self.ts._voice55_hold("prentiss"))
            conf.assert_not_awaited()
            self.assertIn("lawton", await self.ts._voice55_hold("lawton"))
            conf.assert_awaited_once_with(voice="lawton")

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


if __name__ == "__main__":
    unittest.main()
