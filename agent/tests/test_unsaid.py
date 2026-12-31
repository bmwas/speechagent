"""What it sees stays with it: the five sentences of the visit of 30 December, 20:54, and the good ones around them."""

from __future__ import annotations

import asyncio
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import minicpm55  # noqa: E402
from minicpm55 import MiniCPM55Engine, load_prompt  # noqa: E402
from mse_desk import MseDesk  # noqa: E402
from test_minicpm55 import LOUD, QUIET, Base  # noqa: E402
from unsaid import reads_out  # noqa: E402

READ_OUT = (
    ("You are holding the paper", "Patient is holding the paper with both hands.", "Humboldt's second equation."),
    ("You coughed and covered your mouth.", "Patient coughed and covered mouth with hand.", ""),
    ("You are resting your hand", "Patient resting hand against mouth and chin.", ""),
    ("You are touching the sides", "Patient touching both sides of headphones with fingers.", ""),
    ("You took off your headphones.", "Patient removed headphones.", "Okay, got it."),
    ("I can see you are crying", "Patient is crying.", "I am fine."),
    ("Your hands are shaking", "Restless, shaking hands.", "It has been okay."),
)
FINE = (
    ("You wake at three every night", "Wakes up at three every night.", "Since then, I wake up at 3 every night and can't fall back asleep."),
    ("You used to love choir", "Stopped going to choir.", "I stopped going to choir, which I used to love."),
    ("What are you holding there?", "Patient is holding a paper.", "Look."),
    ("Are you in pain when you cough?", "Patient coughed.", ""),
    ("It reads f of x equals x cubed plus four.", "Patient showed an equation, x cubed plus four.", "Can we go on"),
    ("The first is x cubed", "Patient asked to expand both equations.", "second equation"),
    ("How has your mood been", "Flat face, eyes down.", "Not great."),
    ("You mentioned losing your job", "Coughed twice.", "I lost my job."),
)


class RuleTests(unittest.TestCase):
    def test_the_logged_sentences(self) -> None:
        for said, note, heard in READ_OUT:
            self.assertEqual(reads_out(said, ["Lives alone.", note], heard), note, said)
        for said, note, heard in FINE:
            self.assertEqual(reads_out(said, [note], heard), "", said)

    def test_both_prompts_and_the_rules_say_so(self) -> None:
        for size in ("full", "short"):
            with patch.dict("os.environ", {"MC55_PROMPT": size, "MC55_PROMPT_FILE": str(HERE.parents[1] / "minicpm55" / "prompt.txt")}):
                self.assertIn("Never tell them what they are doing, wearing or looking like", load_prompt())
        self.assertIn("never into what you say", MseDesk().rules())


class Ears:
    """Captions that are finished, or not yet."""

    working = settled = True

    def feed(self, *_: object) -> None: ...

    async def close(self) -> None: ...


class LiveTests(Base):
    async def visit(self, reply: str, note: str = "", more: str = "", after: str = "") -> MiniCPM55Engine:
        """It writes a note, and in the next second says ``reply``; after a private message it says ``after``."""
        self.after = after
        state = {"step": 0}

        def script(now: dict) -> dict:
            if any("did not hear" in m for m in now["messages"]):
                return {"say": self.after, "end": True} if self.after else {}
            if not self.go:
                return {}
            state["step"] += 1
            if state["step"] == 1 and note:
                return {"calls": [{"name": "note", "arguments": {"text": note}}]}
            if state["step"] == 4:
                return {"say": reply, "end": not more}
            if state["step"] == 5 and more and not self.fake.units[-1]["force_listen"]:
                return {"say": more, "end": True}
            return {}

        self.go = False
        self.fake.script = script
        eng = await self.begin(tools=MseDesk())
        eng.captions = Ears()
        self.sound = 0
        return eng

    async def listen(self, seconds: float = 12) -> None:
        for _ in range(int(seconds * 10)):
            await self.mic(0.1, False)
            self.sound += len(await self.eng.pull_audio())

    def its(self) -> str:
        return " ".join(s["text"] for s in self.eng.chart.spans.values() if s["who"] == "it")

    async def test_a_note_is_not_read_to_the_patient(self) -> None:
        eng = await self.visit("You coughed and covered ", "Patient coughed and covered mouth with hand.", more="your mouth.")
        self.go = True
        await self.listen()
        self.assertEqual((self.sound, self.its()), (0, ""), "the patient heard it")
        self.assertEqual((eng.stats["unsaid"], eng.stats["told"], eng.stats["turns"], eng.stats["yield_ms"]), (1, 0, 0, []))
        self.assertEqual(len(eng.tools.notes), 1, "the note itself must be kept")
        self.assertEqual(eng.memory.said, [], "it must not believe the patient heard it")
        self.assertTrue(any(r["kind"] == "unsaid" for r in eng.chart.rows.values()))
        self.assertTrue(any(u["force_listen"] for u in self.fake.units), "the engine was not told to stop")
        self.assertFalse(eng.generating or eng._suppress)

    async def test_in_a_silence_it_stays_silent_and_after_words_it_answers_them(self) -> None:
        eng = await self.visit("You are resting your hand. ", "Patient resting hand against mouth.", after="How has your sleep been?")
        self.go = True
        await self.listen()
        self.assertEqual(self.fake.injected, [], "a short silence needs no push")
        self.assertEqual(self.sound, 0)
        await eng.close()

        eng = await self.visit("You are resting your hand. ", "Patient resting hand against mouth.", after="How has your sleep been?")
        await self.mic(1, True)
        eng.memory.heard("It has been a hard week.")
        self.go = True
        await self.listen(16)
        self.assertEqual(len(self.fake.injected), 1)
        self.assertGreater(self.sound, 0)
        self.assertEqual(self.its(), "How has your sleep been?")

    async def test_the_same_again_is_let_through_when_they_said_something(self) -> None:
        eng = await self.visit("You are wearing headphones. ", "Patient wearing headphones.", after="You are wearing headphones.")
        await self.mic(1, True)
        eng.memory.heard("Tell me what I look like.")  # asked without a question mark
        self.go = True
        await self.listen(16)
        self.assertEqual(self.its(), "You are wearing headphones.")
        self.assertEqual((eng.stats["unsaid"], eng.stats["told"]), (1, 0))

    async def test_an_answer_to_a_question_and_their_own_words_are_spoken(self) -> None:
        for reply, note, heard in (
            ("You are wearing headphones. ", "Patient wearing headphones.", "What do you see?"),
            ("You wake at three every night. ", "Wakes at three every night.", "I wake up at 3 every night."),
        ):
            eng = await self.visit(reply, note)
            await self.mic(1, True)
            eng.memory.heard(heard)
            self.go = True
            await self.listen()
            self.assertGreater(self.sound, 0, reply)
            self.assertEqual((eng.stats["unsaid"], eng.stats["told"]), (0, 0), reply)
            await eng.close()

    async def doubtful(self, heard: str) -> MiniCPM55Engine:
        eng = await self.visit("You used to love choir. ", "Stopped going to choir.")
        eng.captions.settled = False
        await self.mic(1, True)
        self.go = True
        for _ in range(120):
            await self.listen(0.1)
            if eng._doubt:
                break
        self.assertTrue(eng._doubt, "it did not wait for the words")
        self.assertEqual(self.sound, 0)
        eng.memory.heard(heard, eng.chart._now())
        eng.captions.settled = True
        await self.listen(8)
        return eng

    async def test_it_waits_for_their_words_before_it_judges(self) -> None:
        eng = await self.doubtful("I stopped going to choir, which I loved.")
        self.assertGreater(self.sound, 0)
        self.assertEqual(eng.stats["unsaid"], 0)
        await eng.close()
        eng = await self.doubtful("Anyway.")
        self.assertEqual((self.sound, eng.stats["unsaid"]), (0, 1))

    async def test_when_the_words_never_come_it_speaks(self) -> None:
        with patch.object(minicpm55, "DOUBT_S", 0.2):
            eng = await self.visit("You used to love choir. ", "Stopped going to choir.")
            eng.captions.settled = False
            await self.mic(1, True)
            self.go = True
            await self.listen(16)
        self.assertGreater(self.sound, 0)
        self.assertEqual(self.its(), "You used to love choir.")

    async def test_without_captions_nothing_is_held_back(self) -> None:
        eng = await self.visit("You coughed. ", "Patient coughed.")
        eng.captions.working = False
        self.go = True
        await self.listen()
        self.assertGreater(self.sound, 0)

    async def test_a_colleagues_finding_is_not_read_out_either(self) -> None:
        eng = await self.visit("You look tearful. ")
        await eng.finding("observer", "Avoids the camera, eyes down, tearful for a moment.")
        self.go = True
        await self.listen()
        self.assertEqual((self.sound, eng.stats["unsaid"]), (0, 1))


class FloorTests(unittest.IsolatedAsyncioTestCase):
    def engine(self) -> MiniCPM55Engine:
        with patch.dict("os.environ", {"MC55_CAPTIONS": "0", "MC55_PATIENCE": "1"}):
            return MiniCPM55Engine("x", "prentiss", mode="tools", video=False, tools=MseDesk())

    async def test_a_tiny_noise_does_not_restart_the_wait(self) -> None:
        eng = self.engine()
        tick = 16000 // 50 * 2  # 20 ms
        loud, quiet = LOUD[:tick], QUIET[:tick]
        eng._talked_s, eng._t_last_voice, before = 12.0, time.monotonic() - 1.0, 0.0
        before = eng._t_last_voice
        for _ in range(3):
            await eng.push_audio(loud, 16000)
        await eng.push_audio(quiet, 16000, is_speech=False)
        self.assertEqual((eng._t_last_voice, eng._talked_s, eng._voice_on), (before, 12.0, False))
        self.assertFalse(eng.chart.spans, "a click is not a line in the chart")
        await asyncio.sleep(0.35)
        for _ in range(8):  # 0.16 s: "no"
            await eng.push_audio(loud, 16000)
        self.assertTrue(eng._voice_on)
        self.assertAlmostEqual(eng._talked_s, 12.16)
        self.assertAlmostEqual(next(iter(eng.chart.spans.values()))["who"], "you")

    async def test_the_model_can_give_them_the_floor_from_the_first_word(self) -> None:
        eng = self.engine()
        eng._talked_s = 3.0
        self.assertAlmostEqual(eng.pause_s(), 0.25)
        await eng._run_tool("c1", "let_them_talk", {}, eng._generation)
        self.assertAlmostEqual(eng.pause_s(), 2.5)
        eng._turn_text, eng._turn_first_audio, eng._turn_t0 = "What happened then?", time.monotonic(), time.monotonic()
        eng._finish_turn("done")
        self.assertAlmostEqual(eng.pause_s(), 0.25, msg="its answer ends the story")


if __name__ == "__main__":
    unittest.main()
