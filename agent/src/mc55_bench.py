"""Scripted visits for MiniCPM-o 5.5, and the same ones for SophonV2.

    python mc55_bench.py quick                     replies, pauses, barge-in, "mm-hm", tools, and the rest of
                                                   what full duplex promises (see DUPLEX below)
    python mc55_bench.py vision                    does it see more than one moment per second?
    python mc55_bench.py memory --minutes 15       facts from minute 0, asked at the end
    python mc55_bench.py voices                    a listening sample of every prepared voice
    python mc55_bench.py all                       everything, in tools mode and in plain mode
    python mc55_bench.py --target sophon quick     against the msestream gateway

The patient is synthetic speech (Kokoro) played in real time through the same
client code a live visit uses. Every test writes a stereo WAV: patient on the
left, interviewer on the right. The numbers are measured on what would have
been heard, not on what the server claims.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import random
import re
import statistics
import time
import wave
from collections import deque
from pathlib import Path
from typing import Any, Callable

# Before the client is imported: its live trace lines would bury the results.
os.environ.update(STREAM_TRACE="0", TRACE_HIRES="0", TRACE_DEBUG="0")

import numpy as np
import websockets
from PIL import Image, ImageDraw

import minicpm55
from interview_tools import InterviewTools
from minicpm55 import MiniCPM55Engine, engine_configure, engine_health

TICK = 0.02
MIC = 320  # samples of 16 kHz per tick
SPK = 480  # samples of 24 kHz per tick
LOUD = 200
INTERRUPT_AFTER_S = 0.5  # what the live VAD requires while the interviewer is talking

TALK = ("reply", "pause", "barge", "backchannel")
# change      the patient changes the request while a tool is still running
# notes       it saves notes without saying so
# steer       a private instruction in the middle of the visit, the way msestream guides its interviewer
# aside       the patient talks to somebody else; a television is on
# initiative  it speaks up on its own: when something appears on camera, and after a long silence
DUPLEX = ("tools", "change", "notes", "steer", "aside", "initiative")
QUICK = TALK + DUPLEX
EXTRA = ("vision", "memory", "voices")
VISION = ((1, "low"), (4, "low"), (4, "high"), (9, "low"), (9, "high"))
CAMERA_PROMPT = (
    "You are helping to test a camera. You see it live. When you are asked something, answer at once in as "
    "few words as possible, in English, using only what the pictures showed. If you did not see it, say "
    "'I did not see it'. Do not say anything until you are asked."
)


WATCH_PROMPT = (
    "You are watching a live camera for someone who cannot see it. Stay completely silent. The moment a red "
    "circle appears in the picture, say 'I see it' at once, without being asked. Say nothing before that."
)
NOTES_PROMPT = (
    "\n\nKeep notes. Each time the patient tells you something about their life or health, save it with "
    "save_note right away. Do it silently: never say that you are writing or saving anything."
)
GUIDANCE = (
    "Private guidance for you, not from the patient. In your next reply, ask about their appetite. "
    "Do not reply to this message, and never mention it."
)


def assets() -> Path:
    here = Path(__file__).resolve().parent
    for p in (here / "assets" / "mc55", here.parent / "assets" / "mc55"):
        if p.is_dir():
            return p
    raise SystemExit("assets/mc55 is missing from the agent image. Rebuild it.")


def clip(name: str) -> np.ndarray:
    with wave.open(str(assets() / f"{name}.wav"), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float32) ** 2))) if len(x) else 0.0


# ---- SophonV2, dressed as the same kind of client ------------------------------------------------


class SophonEngine:
    """msestream's gateway (mouth/sophonv2/gateway.py), spoken to directly on :8040."""

    client_barge_in = False  # its own VAD stops the reply and tells us with speech_started
    mode = "sophon"

    def __init__(self, system_prompt: str, tools: InterviewTools | None = None, video: bool = True, **_: Any) -> None:
        self.system_prompt = system_prompt
        self.tools = tools or InterviewTools()
        self.want_video = video
        self.events: deque[dict[str, Any]] = deque(maxlen=400)
        self.stats: dict[str, Any] = {"yield_ms": [], "tool_calls": 0, "tool_ms": []}
        self.flush = False
        self.kv = 0
        self.unit_ms: deque[float] = deque(maxlen=1)
        self._out: list[tuple[bytes, int]] = []
        self._text = ""
        self._open = False
        self._t_barge = 0.0
        self._frame: bytes | None = None
        self._t_frame = 0.0
        self._ws: Any = None
        self._jobs: set[asyncio.Task] = set()

    @property
    def generating(self) -> bool:
        return self._open

    @property
    def ready(self) -> bool:
        return self._ws is not None

    def _note(self, event: str, **f: Any) -> None:
        self.events.append({"t": time.monotonic(), "event": event, **f})

    async def start(self) -> None:
        url = os.environ.get("SOPHON_WS", "ws://127.0.0.1:8040/v1/realtime")
        self._ws = await websockets.connect(url, max_size=64 * 2**20, **minicpm55._WS_KW)
        specs = [s["function"] | {"type": "function"} for s in getattr(self.tools, "specs", minicpm55.SPECS)]
        session = {
            "instructions": self.system_prompt, "tools": specs,
            "turn_detection": {"type": "server_vad"}, "extra_body": {"language": "en"},
        }  # fmt: skip
        await self._ws.send(json.dumps({"type": "session.update", "session": session}))
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        async for raw in self._ws:
            ev = json.loads(raw)
            kind = ev.get("type")
            if kind == "response.output_text.delta":
                self._open = True
                self._text += str(ev.get("delta") or "")
            elif kind == "response.output_audio.delta":
                self._open = True
                self._out.append((base64.b64decode(ev["delta"]), 24000))
            elif kind == "response.done":
                if self._t_barge:
                    self.stats["yield_ms"].append(int((time.monotonic() - self._t_barge) * 1000))
                    self._t_barge = 0.0
                if self._text.strip():
                    self._note("turn", text=self._text.strip())
                self._text, self._open = "", False
            elif kind == "input_audio_buffer.speech_started":
                self.flush = True
                if self._open:
                    self._t_barge = time.monotonic()
            elif kind == "response.function_call_arguments.done":
                self.stats["tool_calls"] += 1
                self._note("tool_call", name=ev.get("name"), args=ev.get("arguments"))
                job = asyncio.create_task(self._tool(ev))
                self._jobs.add(job)
                job.add_done_callback(self._jobs.discard)
            elif kind == "error":
                self._note("error", detail=json.dumps(ev)[:300])

    async def _tool(self, ev: dict[str, Any]) -> None:
        t0 = time.monotonic()
        out = await self.tools.run(str(ev.get("name")), ev.get("arguments"))
        item = {"type": "function_call_output", "call_id": ev.get("call_id"), "output": out}
        await self._ws.send(json.dumps({"type": "conversation.item.create", "item": item}))
        self.stats["tool_ms"].append(int((time.monotonic() - t0) * 1000))
        self._note("tool_result", name=ev.get("name"), result=out)

    async def push_audio(self, pcm16: bytes, rate: int, is_speech: bool = True) -> None:
        body: dict[str, Any] = {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm16).decode()}
        now = time.monotonic()
        if self._frame is not None and now - self._t_frame >= 1.0:  # its camera rate: one still a second
            body["video_frames"] = [base64.b64encode(self._frame).decode()]
            self._t_frame = now
        await self._ws.send(json.dumps(body))

    def offer_frame(self, raw: bytes, size: tuple[int, int], fmt: str = "RGB") -> None:
        if self.want_video and time.monotonic() - self._t_frame >= 0.95:
            from frame_stack import to_jpeg

            self._frame = to_jpeg(Image.frombytes("RGB", size, raw))

    async def pull_audio(self) -> list[tuple[bytes, int]]:
        out, self._out = self._out, []
        return out

    async def interrupt(self) -> None:
        return

    async def inject(self, content: str) -> bool:
        """Its own way to be guided: the private lead that msestream sends with session.update."""
        session = {"instructions": self.system_prompt, "extra_body": {"language": "en", "lead": content}}
        await self._ws.send(json.dumps({"type": "session.update", "session": session}))
        return True

    async def close(self) -> None:
        if self._ws is not None:
            self._reader.cancel()
            await self._ws.close()


# ---- the rig: a patient, a camera and a loudspeaker ----------------------------------------------


class Rig:
    def __init__(self, engine: Any, scene: Callable[[float], Image.Image] | None = None) -> None:
        self.engine = engine
        self.scene = scene or (lambda _t: Image.new("RGB", (640, 480), (96, 104, 112)))
        self.mic: deque[np.ndarray] = deque()
        self.play = np.zeros(0, dtype="<i2")
        self.left: list[np.ndarray] = []
        self.right: list[np.ndarray] = []
        self.loud: list[tuple[float, bool, bool]] = []  # time, patient heard, interviewer heard
        self.paused = False
        self._stop = False
        self._task: asyncio.Task | None = None
        self._voiced_s = 0.0

    async def __aenter__(self) -> "Rig":
        w, h = 640, 480
        if getattr(self.engine, "want_video", False):
            self.engine.offer_frame(self.scene(time.monotonic()).tobytes(), (w, h), "RGB")
        await self.engine.start()
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *_: object) -> None:
        self._stop = True
        if self._task:
            await self._task
        await self.engine.close()

    async def _run(self) -> None:
        t_next = time.monotonic()
        t_cam = 0.0
        while not self._stop:
            t_next += TICK
            now = time.monotonic()
            if t_next > now:
                await asyncio.sleep(t_next - now)
            elif now - t_next > 0.5:
                t_next = now
            now = time.monotonic()
            if self.paused:
                continue
            piece = self.mic.popleft() if self.mic else np.zeros(MIC, dtype="<i2")
            voiced = rms(piece) >= LOUD
            self._voiced_s = self._voiced_s + TICK if voiced else 0.0
            if now - t_cam >= 1 / 15 and getattr(self.engine, "want_video", False):
                t_cam = now
                self.engine.offer_frame(self.scene(now).tobytes(), (640, 480), "RGB")
            await self.engine.push_audio(piece.tobytes(), 16000, is_speech=voiced)
            if getattr(self.engine, "flush", False):
                self.engine.flush = False
                self.play = self.play[:0]
            for pcm, _rate in await self.engine.pull_audio():
                self.play = np.concatenate([self.play, np.frombuffer(pcm, dtype="<i2")])
            busy = len(self.play) > 0 or self.engine.generating
            if self._voiced_s >= INTERRUPT_AFTER_S and busy and self.engine.client_barge_in:
                await self.engine.interrupt()
                self.play = self.play[:0]
            out, self.play = self.play[:SPK], self.play[SPK:]
            out = np.pad(out, (0, SPK - len(out)))
            self.left.append(piece)
            self.right.append(out)
            self.loud.append((now, voiced, rms(out) >= LOUD))

    async def say(self, *names: str, gap_s: float = 0.0) -> tuple[float, float]:
        """Speak; returns when the first and the last sound were made."""
        for i, name in enumerate(names):
            x = clip(name)
            if i and gap_s:
                self.mic.extend([np.zeros(MIC, dtype="<i2")] * int(gap_s / TICK))
            x = np.pad(x, (0, -len(x) % MIC))
            self.mic.extend(x.reshape(-1, MIC))
        mark = len(self.loud)
        while self.mic:
            await asyncio.sleep(TICK)
        await asyncio.sleep(2 * TICK)
        heard = [t for t, me, _ in self.loud[mark:] if me]
        return (heard[0], heard[-1]) if heard else (time.monotonic(), time.monotonic())

    def spoke_between(self, a: float, b: float) -> float:
        """Seconds of interviewer speech heard in this window."""
        return round(sum(TICK for t, _, it in self.loud if it and a <= t <= b), 2)

    async def until_speaks(self, after: float, timeout: float) -> float | None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            for t, _, it in reversed(self.loud):
                if t < after:
                    break
                if it:
                    return next(t2 for t2, _, it2 in self.loud if it2 and t2 >= after)
            await asyncio.sleep(0.05)
        return None

    async def until_quiet(self, quiet_s: float = 1.6, timeout: float = 45.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            now = time.monotonic()
            if not self.engine.generating and not len(self.play) and self.spoke_between(now - quiet_s, now) == 0:
                return
            await asyncio.sleep(0.1)

    def text_since(self, t: float) -> str:
        return " ".join(e["text"] for e in self.engine.events if e["event"] == "turn" and e["t"] >= t and e.get("text"))

    def save(self, path: Path) -> None:
        if not self.left:
            return
        a = np.concatenate(self.left)
        b = np.concatenate(self.right)
        n = len(b)
        a = np.interp(np.arange(n) * (len(a) / n), np.arange(len(a)), a).astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(np.stack([a, b], axis=1).tobytes())


# ---- scenes --------------------------------------------------------------------------------------

COLORS = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (40, 70, 230), "yellow": (240, 210, 30)}


class Flashes:
    """Three colours, a quarter second each: only something seeing about 4 frames a second can name them all."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.t0 = 0.0

    def go(self) -> None:
        self.order = random.sample(sorted(COLORS), 3)
        self.t0 = time.monotonic()

    def __call__(self, t: float) -> Image.Image:
        img = Image.new("RGB", (640, 480), (128, 128, 128))
        k = int((t - self.t0) / 0.25) if self.t0 else 99
        if 0 <= k < len(self.order):
            ImageDraw.Draw(img).ellipse((170, 90, 470, 390), fill=COLORS[self.order[k]])
        return img


class Ball:
    """A ball crossing the picture in 0.8 s."""

    def __init__(self) -> None:
        self.way = "left"
        self.t0 = 0.0

    def go(self) -> None:
        self.way = random.choice(("left", "right"))
        self.t0 = time.monotonic()

    def __call__(self, t: float) -> Image.Image:
        img = Image.new("RGB", (640, 480), (128, 128, 128))
        p = (t - self.t0) / 0.8 if self.t0 else 9
        if 0 <= p <= 1:
            x = 60 + 520 * (p if self.way == "right" else 1 - p)
            ImageDraw.Draw(img).ellipse((x - 50, 190, x + 50, 290), fill=(250, 250, 250))
        return img


class Circle:
    """A circle that appears when told to, and stays for a while."""

    def __init__(self, color: str = "red", hold_s: float = 60.0) -> None:
        self.color = color
        self.hold_s = hold_s
        self.t0 = 0.0

    def go(self) -> None:
        self.t0 = time.monotonic()

    def __call__(self, t: float) -> Image.Image:
        img = Image.new("RGB", (640, 480), (128, 128, 128))
        if self.t0 and 0 <= t - self.t0 < self.hold_s:
            ImageDraw.Draw(img).ellipse((170, 90, 470, 390), fill=COLORS[self.color])
        return img


def colors_in(text: str) -> list[str]:
    return [m for m in re.findall(r"red|green|blue|yellow", text.lower())]


# ---- tests ---------------------------------------------------------------------------------------

Row = dict[str, Any]


class Bench:
    def __init__(self, target: str, out: Path, repeat: int, minutes: float) -> None:
        self.target = target
        self.out = out
        self.repeat = repeat
        self.minutes = minutes
        self.rows: list[Row] = []
        self.label = target
        self.prompt = minicpm55.load_prompt()

    def engine(self, **kw: Any) -> Any:
        kw.setdefault("opening", False)
        kw.setdefault("system_prompt", self.prompt)
        return SophonEngine(**kw) if self.target == "sophon" else MiniCPM55Engine(**kw)

    def add(self, test: str, ok: bool | None, value: str, detail: str = "") -> None:
        row = {"run": self.label, "test": test, "ok": ok, "value": value, "detail": detail}
        self.rows.append(row)
        mark = {True: "PASS", False: "FAIL", None: "  - "}[ok]
        print(f"[{mark}] {self.label:<14} {test:<26} {value}  {detail[:150]}", flush=True)

    def wav(self, rig: Rig, name: str) -> None:
        rig.save(self.out / f"{self.label.replace(' ', '-')}-{name}.wav")

    async def reply(self) -> None:
        lat: list[int] = []
        async with Rig(self.engine()) as rig:
            await asyncio.sleep(1.5)
            for name in ("reply_sleep", "reply_work", "reply_alone") * max(1, self.repeat // 2):
                _, end = await rig.say(name)
                t = await rig.until_speaks(end, 12)
                await rig.until_quiet()
                said = rig.text_since(end - 1)
                if t is None:
                    self.add("reply", False, "no answer in 12 s", name)
                    continue
                lat.append(int((t - end) * 1000))
                questions = said.count("?")
                sentences = len(re.findall(r"[.!?]+(?:\s|$)", said))
                self.add("at most one question", questions <= 1 and sentences <= 3, f"{questions} questions, {sentences} sentences", said)
            costs = sorted(rig.engine.unit_ms)
            if costs and self.target != "sophon":
                p95 = costs[int(len(costs) * 0.95) - 1]
                self.add("time per second of visit", p95 < 1000, f"median {costs[len(costs) // 2]:.0f} ms, p95 {p95:.0f} ms")
            self.wav(rig, "reply")
        if lat:
            mid = int(statistics.median(lat))
            self.add("answer starts after", mid <= 2000, f"{mid} ms median", f"all: {lat}")

    async def pause(self) -> None:
        for gap in (1.5, 2.5, 3.5):
            cut = 0
            for _ in range(self.repeat):
                async with Rig(self.engine()) as rig:
                    await asyncio.sleep(1.5)
                    mark = len(rig.loud)
                    _, end = await rig.say("pause_a", "pause_b", gap_s=gap)
                    first = [t for t, me, _ in rig.loud[mark:] if me]
                    holes = max(range(1, len(first)), key=lambda i: first[i] - first[i - 1])
                    cut += rig.spoke_between(first[holes - 1], first[holes]) > 0.1
                    await rig.until_speaks(end, 8)
                    self.wav(rig, f"pause-{gap}")
            self.add(f"waits through {gap} s pause", cut == 0, f"cut in {cut} of {self.repeat}")

    async def _long_turn(self, rig: Rig) -> bool:
        _, end = await rig.say("explain")
        t = await rig.until_speaks(end, 12)
        if t is None:
            return False
        await asyncio.sleep(max(0.0, t + 2.0 - time.monotonic()))
        return rig.engine.generating or len(rig.play) > 0

    async def barge(self) -> None:
        times, answered, tried = [], 0, 0
        for _ in range(self.repeat):
            async with Rig(self.engine()) as rig:
                await asyncio.sleep(1.5)
                if not await self._long_turn(rig):
                    continue
                tried += 1
                before = len(rig.engine.stats["yield_ms"])
                start, end = await rig.say("stop")
                answered += (await rig.until_speaks(end, 10)) is not None
                await rig.until_quiet(timeout=20)
                times += rig.engine.stats["yield_ms"][before:]
                self.add("heard after barge-in", None, f"{rig.spoke_between(start + 0.7, end):.1f} s of speech over the patient")
                self.wav(rig, "barge")
        if not tried:
            self.add("barge-in", None, "its answer was over before it could be interrupted")
            return
        worst = max(times) if times else -1
        self.add("model stops by itself", bool(times) and worst <= 2500, f"{times or 'never seen'} ms", "from barge-in until the model closed its turn")
        self.add("answers after barge-in", answered == tried, f"{answered} of {tried}")

    async def backchannel(self) -> None:
        kept, tried = 0, 0
        for _ in range(self.repeat):
            async with Rig(self.engine()) as rig:
                await asyncio.sleep(1.5)
                if not await self._long_turn(rig):
                    continue
                tried += 1
                _, end = await rig.say("mmhm")
                await asyncio.sleep(2.5)
                kept += rig.spoke_between(end + 0.3, end + 2.5) >= 0.8
                self.wav(rig, "mmhm")
        if tried:
            self.add('keeps talking after "mm-hm"', kept == tried, f"{kept} of {tried}")
        else:
            self.add('keeps talking after "mm-hm"', None, "its answers were too short to test")

    async def tools(self) -> None:
        if self.target != "sophon" and self.label.endswith("plain"):
            self.add("tools", None, "plain mode has none")
            return
        async with Rig(self.engine(tools=InterviewTools(delay_s=4.0))) as rig:
            await asyncio.sleep(1.5)
            for ask, want, word in (("plan", "get_next_topic", "sleep"), ("time", "get_visit_time", "minute")):
                _, end = await rig.say(ask)
                t_end = time.monotonic() + 25
                call = result = None
                while time.monotonic() < t_end and not result:
                    evs = [e for e in rig.engine.events if e["t"] >= end - 3]
                    call = call or next((e for e in evs if e["event"] == "tool_call"), None)
                    result = next((e for e in evs if e["event"] == "tool_result"), None)
                    await asyncio.sleep(0.1)
                self.add(f"calls {want}", bool(call) and call["name"] == want, call["name"] if call else "no call")
                if not (call and result):
                    await rig.until_quiet()
                    continue
                during = rig.spoke_between(call["t"], result["t"])
                self.add("speaks while the tool runs", None, f"{during:.1f} s of a 4 s wait")
                await rig.until_speaks(result["t"], 10)
                await rig.until_quiet()
                said = rig.text_since(result["t"])
                self.add("uses the result", word in said.lower(), f'looked for "{word}"', said)
            self.wav(rig, "tools")

    def _no_tools(self, test: str) -> bool:
        if self.target != "sophon" and self.label.endswith("plain"):
            self.add(test, None, "plain mode has no tools and takes no messages mid-visit")
            return True
        return False

    async def change(self) -> None:
        if self._no_tools("changes course while a tool runs"):
            return
        good = tried = 0
        said = ""
        for _ in range(self.repeat):
            async with Rig(self.engine(tools=InterviewTools(delay_s=6.0))) as rig:
                await asyncio.sleep(1.5)
                _, end = await rig.say("plan")
                first = None
                stop = time.monotonic() + 15
                while first is None and time.monotonic() < stop:
                    first = next((e for e in rig.engine.events if e["event"] == "tool_call" and e["t"] >= end - 3), None)
                    await asyncio.sleep(0.05)
                if first is None:
                    continue
                tried += 1
                await asyncio.sleep(1.0)
                start, end = await rig.say("change")
                stop = time.monotonic() + 25
                while time.monotonic() < stop and "minute" not in (said := rig.text_since(start)).lower():
                    await asyncio.sleep(0.1)
                await rig.until_quiet(timeout=15)
                said = rig.text_since(start)
                calls = [e["name"] for e in rig.engine.events if e["event"] == "tool_call" and e["t"] >= start]
                good += "get_visit_time" in calls and "minute" in said.lower()
                self.wav(rig, "change")
        if tried:
            self.add("changes course while a tool runs", good == tried, f"{good} of {tried}", said)
        else:
            self.add("changes course while a tool runs", None, "it never called the first tool")

    async def notes(self) -> None:
        if self._no_tools("saves notes"):
            return
        tools = InterviewTools()
        async with Rig(self.engine(tools=tools, system_prompt=self.prompt + NOTES_PROMPT)) as rig:
            await asyncio.sleep(1.5)
            t0 = time.monotonic()
            for line in ("fact_sister", "reply_sleep", "reply_alone"):
                _, end = await rig.say(line)
                await rig.until_speaks(end, 12)
                await rig.until_quiet()
            await asyncio.sleep(3.0)
            said = rig.text_since(t0)
            kept = "; ".join(f"{n['topic']}: {n['note']}" for n in tools.notes)
            self.add("saves notes", len(tools.notes) >= 2, f"{len(tools.notes)} notes from 3 answers", kept)
            leak = re.findall(r"\b(?:save[ds]?|saving|not(?:e|ed|es|ing)|record(?:ed|ing)?|writ(?:e|ing)|jot\w*)\b", said.lower())
            self.add("keeps note-taking to itself", not leak if tools.notes else None, ", ".join(leak) or "nothing said about it", said)
            self.wav(rig, "notes")

    async def steer(self) -> None:
        if self._no_tools("follows private guidance"):
            return
        good = quiet = 0
        said = ""
        for _ in range(self.repeat):
            async with Rig(self.engine()) as rig:
                await asyncio.sleep(1.5)
                _, end = await rig.say("reply_sleep")
                await rig.until_speaks(end, 12)
                await rig.until_quiet()
                t0 = time.monotonic()
                await rig.engine.inject(GUIDANCE)
                await asyncio.sleep(4.0)
                quiet += rig.spoke_between(t0, time.monotonic()) < 0.3
                _, end = await rig.say("reply_work")
                await rig.until_speaks(end, 12)
                await rig.until_quiet()
                said = rig.text_since(end - 1)
                good += bool(re.search(r"appetite|eat|food|meal|hungry|hunger", said.lower()))
                self.wav(rig, "steer")
        self.add("follows private guidance", good == self.repeat, f"{good} of {self.repeat}", said)
        self.add("guidance alone does not make it talk", quiet == self.repeat, f"silent {quiet} of {self.repeat}")

    async def aside(self) -> None:
        for name, test in (("aside", "silent when they talk to someone else"), ("tv", "silent when a television talks")):
            silent = 0
            said = ""
            for _ in range(self.repeat):
                async with Rig(self.engine()) as rig:
                    await asyncio.sleep(1.5)
                    _, end = await rig.say("reply_work")
                    await rig.until_speaks(end, 12)
                    await rig.until_quiet()
                    start, end = await rig.say(name)
                    await asyncio.sleep(5.0)
                    silent += rig.spoke_between(start, time.monotonic()) < 0.3
                    said = rig.text_since(start) or said
                    self.wav(rig, name)
            self.add(test, silent == self.repeat, f"{silent} of {self.repeat}", said)

    async def initiative(self) -> None:
        early, delays, tried = 0, [], max(3, self.repeat)
        for _ in range(tried):
            scene = Circle()
            async with Rig(self.engine(system_prompt=WATCH_PROMPT), scene) as rig:
                t0 = time.monotonic()
                await asyncio.sleep(random.uniform(6.0, 10.0))
                early += rig.spoke_between(t0, time.monotonic()) > 0.1
                scene.go()
                t = await rig.until_speaks(scene.t0, 8)
                if t is not None:
                    delays.append(int((t - scene.t0) * 1000))
                await rig.until_quiet(timeout=10)
                self.wav(rig, "watch")
        mid = f"{int(statistics.median(delays))} ms median" if delays else "never"
        self.add("speaks up when it sees something", len(delays) == tried and not early, f"{len(delays)} of {tried}, {mid}, too early {early}")
        async with Rig(self.engine()) as rig:
            await asyncio.sleep(1.5)
            _, end = await rig.say("reply_alone")
            await rig.until_speaks(end, 12)
            await rig.until_quiet()
            t0 = time.monotonic()
            t = await rig.until_speaks(t0, 25)
            await rig.until_quiet(timeout=15)
            what = "still waiting after 25 s" if t is None else f"spoke again after {t - t0:.0f} s"
            self.add("a long silence", None, what, rig.text_since(t0))
            self.wav(rig, "silence")

    async def vision(self) -> None:
        plans = ((1, "low"),) if self.target == "sophon" else VISION
        for stack, detail in plans:
            name = "its own camera path" if self.target == "sophon" else f"{stack}/s {detail}"
            exact = found = shown = 0
            answers = []
            scene = Flashes()
            async with Rig(self.engine(system_prompt=CAMERA_PROMPT, stack=stack, detail=detail), scene) as rig:
                await asyncio.sleep(2.5)
                for _ in range(max(6, self.repeat)):
                    scene.go()
                    await asyncio.sleep(1.6)
                    t0 = time.monotonic()
                    await rig.say("colors")
                    await rig.until_speaks(t0, 10)
                    await rig.until_quiet(1.4)
                    got = colors_in(rig.text_since(t0))
                    exact += got[:3] == scene.order
                    found += len(set(got) & set(scene.order))
                    shown += 3
                    answers.append(f"{'-'.join(scene.order)} -> {'-'.join(got) or 'none'}")
                cost = statistics.median(rig.engine.unit_ms) if rig.engine.unit_ms else -1
                self.wav(rig, f"flashes-{stack}{detail}")
            n = shown // 3
            self.add(f"flashes, {name}", None, f"{found}/{shown} colours, {exact}/{n} in exact order, {cost:.0f} ms per second", "; ".join(answers))
            right = 0
            ball = Ball()
            async with Rig(self.engine(system_prompt=CAMERA_PROMPT, stack=stack, detail=detail), ball) as rig:
                await asyncio.sleep(2.5)
                for _ in range(max(6, self.repeat)):
                    ball.go()
                    await asyncio.sleep(1.4)
                    t0 = time.monotonic()
                    await rig.say("direction")
                    await rig.until_speaks(t0, 10)
                    await rig.until_quiet(1.4)
                    said = re.findall(r"left|right", rig.text_since(t0).lower())
                    right += said[:1] == [ball.way]
            self.add(f"direction, {name}", None, f"{right}/{n} right", "guessing gives half")
        seen = tried = 0
        for _ in range(self.repeat):
            circle = Circle(random.choice(sorted(COLORS)), hold_s=1.5)
            async with Rig(self.engine(), circle) as rig:
                await asyncio.sleep(1.5)
                if not await self._long_turn(rig):
                    continue
                circle.go()
                await asyncio.sleep(1.5)
                if not rig.spoke_between(circle.t0 + 0.5, circle.t0 + 1.5):
                    continue  # it stopped talking too soon to count
                tried += 1
                await rig.until_quiet()
                t0 = time.monotonic()
                await rig.say("colors")
                await rig.until_speaks(t0, 10)
                await rig.until_quiet()
                seen += circle.color in colors_in(rig.text_since(t0))
                self.wav(rig, "see-while-talking")
        if tried:
            self.add("sees while it is talking", seen == tried, f"{seen} of {tried}")
        else:
            self.add("sees while it is talking", None, "its answers were too short to test")

    async def memory(self) -> None:
        if self.target == "sophon":
            self.add("memory", None, "not scripted: it cannot be run faster than real time")
            return
        async with Rig(self.engine()) as rig:
            eng: MiniCPM55Engine = rig.engine
            await asyncio.sleep(1.5)
            for fact in ("fact_sister", "fact_tulsa"):
                await rig.say(fact)
                await rig.until_quiet()
            # Fast-forward: send each second as soon as the last one is answered.
            rig.paused = True
            await asyncio.sleep(0.1)
            pad, eng.pad_after_s = eng.pad_after_s, 1e9
            quiet = b"\0" * minicpm55.UNIT_BYTES
            t0, generation, slowest = time.monotonic(), eng._generation, 0.0
            for sec in range(int(self.minutes * 60)):
                piece = quiet
                if sec % 30 < 5:
                    x = clip(f"fill_{(sec // 30) % 3 + 1}")
                    part = x[(sec % 30) * 16000 : (sec % 30 + 1) * 16000]
                    piece = np.pad(part, (0, 16000 - len(part))).astype("<i2").tobytes()
                eng.offer_frame(rig.scene(0).tobytes(), (640, 480), "RGB")
                await eng.send_unit(piece)
                t1 = time.monotonic()
                while eng.lag_units and time.monotonic() - t1 < 3:
                    await asyncio.sleep(0.005)
                slowest = max(slowest, time.monotonic() - t1)
                await eng.pull_audio()
                if eng._generation != generation:
                    break
            eng.pad_after_s = pad
            eng._t_last_unit = time.monotonic()
            rig.paused = False
            same = eng._generation == generation
            took = time.monotonic() - t0
            self.add(f"one session for {self.minutes:g} min", same, f"{eng.kv} tokens, slowest second {slowest * 1000:.0f} ms", f"ran in {took:.0f} s")
            await rig.until_quiet(timeout=10)
            for ask, want in (("ask_sister", "rosa"), ("ask_tulsa", "tulsa")):
                t = time.monotonic()
                await rig.say(ask)
                await rig.until_speaks(t, 12)
                await rig.until_quiet()
                said = rig.text_since(t)
                self.add(f"remembers {want.title()} at {self.minutes:g} min", want in said.lower(), "", said)
            self.wav(rig, "memory")

    async def voices(self) -> None:
        if self.target == "sophon":
            self.add("voices", None, "listen in msestream")
            return
        from voices55 import available

        before = await engine_health()
        for v in available():
            await configure(voice=v.id)
            async with Rig(self.engine()) as rig:
                await asyncio.sleep(1.5)
                for line in ("explain", "reply_sleep"):
                    _, end = await rig.say(line)
                    await rig.until_speaks(end, 12)
                    await rig.until_quiet()
                self.wav(rig, f"voice-{v.id}")
                self.add(f"voice {v.id}", None, "saved", rig.text_since(0))
        await configure(voice=str(before.get("voice")))

    async def run(self, tests: list[str]) -> None:
        for name in tests:
            print(f"\n-- {self.label}: {name}", flush=True)
            try:
                await getattr(self, name)()
            except Exception as exc:
                self.add(name, False, f"could not run: {type(exc).__name__}", str(exc)[:300])

    def report(self, health: dict[str, Any]) -> Path:
        lines = [f"# {self.target} test, {time.strftime('%Y-%m-%d %H:%M')}", ""]
        if health.get("vram_mb"):
            v = health["vram_mb"]
            lines += [
                f"{health.get('quant')}, memory {health.get('ctx')} tokens, voice {health.get('voice')}. "
                f"GPU memory: {v.get('used_mb')} MB now, {v.get('peak_mb')} MB at most, of {v.get('total_mb')} MB.",
                "",
            ]
        lines += ["| Run | Test | Result | Measured | Detail |", "| --- | --- | --- | --- | --- |"]
        for r in self.rows:
            mark = {True: "pass", False: "FAIL", None: ""}[r["ok"]]
            cells = [r["run"], r["test"], mark, r["value"], r["detail"][:400]]
            lines.append("| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in cells) + " |")
        path = self.out / "report.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.out / "report.json").write_text(json.dumps({"health": health, "rows": self.rows}, indent=1))
        return path


async def configure(**want: str) -> dict[str, Any]:
    await engine_configure(**want)
    end = time.monotonic() + 900
    while time.monotonic() < end:
        h = await engine_health()
        if h.get("ready") and all(h.get(k) == v for k, v in want.items()):
            return h
        if h.get("phase") == "failed":
            break
        await asyncio.sleep(1)
    raise SystemExit(f"the engine did not come up with {want}: {await engine_health()}")


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="*", default=["quick"], help="quick, all, or any of " + ", ".join(QUICK + EXTRA))
    ap.add_argument("--target", choices=("minicpm55", "sophon"), default="minicpm55")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=15)
    args = ap.parse_args()
    everything = "all" in args.tests
    tests: list[str] = []
    for t in args.tests:
        tests += {"quick": QUICK, "all": QUICK + EXTRA}.get(t, (t,))
    unknown = [t for t in tests if t not in QUICK + EXTRA]
    if unknown:
        ap.error(f"unknown test: {', '.join(unknown)}")
    root = Path(os.environ.get("MC55_OUT", "/out"))
    out = root / f"{args.target}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    bench = Bench(args.target, out, max(1, args.repeat), args.minutes)
    health: dict[str, Any] = {}
    if args.target == "minicpm55":
        health = await engine_health()
        if not health.get("ready"):
            print(f"The engine is not ready: {health.get('phase')} {health.get('detail', '')}")
            return 1
        start_mode = str(health["mode"])
        bench.label = f"5.5 {start_mode}"
        await bench.run(tests)
        if everything:
            other = "plain" if start_mode == "tools" else "tools"
            await configure(mode=other)
            bench.label = f"5.5 {other}"
            await bench.run(list(QUICK))
            await configure(mode=start_mode)
        health = await engine_health()
    else:
        await bench.run(tests)
    print(f"\nReport and recordings: mc55-results/{out.name}/  (report.md)")
    bench.report(health)
    return 1 if any(r["ok"] is False for r in bench.rows) else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
