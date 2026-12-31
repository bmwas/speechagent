"""MiniCPM-o 5.5 full-duplex client (llama.cpp-omni ``/backend`` websocket).

One websocket per visit. Every second goes up as one unit (16 kHz audio plus one
picture) whether or not anyone is speaking, and speech comes down at the same
time. There is no turn commit anywhere in this file: the model decides, once a
second, to listen or to speak.

Two ways to run, chosen by the engine container and read from its /health:

    tools   thinking and tool calls run in a second track beside speech
    plain   speech only; the lighter comparison

Engine facts this client relies on (llama.cpp-omni 0f7114f0):
  * a unit without audio closes the session
  * in tools mode with a camera, a unit must carry exactly one picture
  * in plain mode every picture after the first is silently dropped
  * plain mode ends every speaking unit with response.done, so that event is
    not the end of a turn; a later "listen" is
  * answering an unknown or already answered tool call closes the session
  * a call that is still being written goes on in the next second; the engine tells
    the model by itself that a finished call has started
  * instructions are fixed at the start; later ones go in as private messages and
    stay in memory until it is full, so they are sent sparingly (``steer``)
  * when its memory is full it drops the oldest eighth, private messages too, and goes
    on; ``visit_memory.py`` keeps the whole visit and hands it back (``_flush_recap``)
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import websockets

from audio import MODEL_RATE, pcm_rms
from captions import Captions
from duplex_style import STYLES, framing
from frame_stack import FrameStacker
from interview_tools import SPECS
from mse_desk import LOCAL, make_tools, to_msestream
from tool_chart import ToolChart
from trace import trace_exc, trace_stream
from unsaid import FRESH_S, reads_out
from visit_memory import Gauge, VisitMemory, picture_slots

LOG = logging.getLogger("minicpm55")
OUT_RATE = 24000
UNIT_S = 1.0
UNIT_BYTES = MODEL_RATE * 2
VOICE_RMS = 300
DOUBT_S = 1.2
VOICE_MIN_S = 0.15  # a shorter sound is a click, a chair or a breath, not the patient taking the floor
# Loopback only: never let a machine-wide proxy pick up the socket (websockets 15+ would).
_WS_KW: dict[str, Any] = {"proxy": None} if int(websockets.__version__.split(".")[0]) >= 15 else {}

OPENING = (
    "The patient has just joined and can hear you. Greet them in one short sentence, "
    "then ask one open question about what brings them in."
)
GUIDANCE = (
    "Private guidance for you, not from the patient. It replaces any earlier guidance. Do not reply to it and "
    "never mention it. Use it for your next question: "
)
NUDGE = (
    "Private, not from the patient: they did not hear your last sentence, because it only told them what you see them "
    "doing. That is for your notes. If they have just said something, respond to it. If not, ask your next open question."
)
# Words that would give the machinery away if the patient heard them.
LEAK = re.compile(
    r"</?(?:function|param|tool)|\b(?:tool[ _]call|input_event|non_spoken|standalone|request_specialist|"
    r"check_visibility|ask_item|escalate_safety|recall_visit|get_time|show_message|clear_message|not_assessable|"
    r"nothing_found|the (?:observer|examiner|formulator))\b",
    re.I,
)
# Words that announce the silent work. The patient must hear none of this.
FILLER = re.compile(
    r"\b(?:let(?:'s| me| us) (?:just |quickly )?(?:check|see|look|think|pull|find out|note|write|take a (?:look|note|moment))|"
    r"(?:one|just a|give me a|wait a) (?:moment|second|sec|minute)|hold on|bear with me|"
    r"i(?:'ll|'m| will| am)(?: just)?(?: going to| gonna)? (?:check|checking|look(?:ing)? (?:that|it|into)|note|noting|"
    r"writ(?:e|ing) (?:that|it|this) down|mak(?:e|ing) a note|think(?:ing)? about (?:that|it))|"
    r"checking (?:that|it|now)|looking (?:that|it) up)\b|(?:^|[.!?,]\s*)(?:h+m+|m+-?h*m+|u+h+|u+m+)\b",
    re.I,
)
DEFAULT_PROMPT = (
    "You are a psychiatrist talking with a patient for the first time, live, in American English. "
    "Speak calmly in one or two short sentences and ask one open question at a time. "
    "A pause in the middle of an answer is not the end of it. If they interrupt, stop and listen. "
    "What you see is for you: never tell them what they are doing, wearing or looking like, unless they ask."
)


def _env(name: str, default: str) -> str:
    return (os.environ.get(name) or "").strip() or default


def _flag(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() not in ("0", "false", "no", "off")


def engine_ws_url() -> str:
    return _env("MC55_ENGINE_WS", "ws://127.0.0.1:22456/backend")


def control_url() -> str:
    return _env("MC55_CONTROL_URL", "http://127.0.0.1:22455").rstrip("/")


def _http_json(path: str, body: dict[str, Any] | None = None, timeout: float = 3.0) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(control_url() + path, data=data, headers={"Content-Type": "application/json"})
    # A machine-wide HTTP proxy must never see these loopback calls.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace") or "{}")


async def engine_health() -> dict[str, Any]:
    try:
        out = await asyncio.to_thread(_http_json, "/health")
        out["reachable"] = True
        return out
    except Exception as exc:
        return {"reachable": False, "ready": False, "phase": "down", "detail": str(exc)[:160]}


async def engine_configure(**want: str) -> dict[str, Any]:
    return await asyncio.to_thread(_http_json, "/config", dict(want))


def short_prompt() -> bool:
    return _env("MC55_PROMPT", "full").lower() == "short"


def load_prompt(short: bool | None = None) -> str:
    """minicpm55/prompt.txt, or prompt_short.txt beside it with MC55_PROMPT=short."""
    path = _env("MC55_PROMPT_FILE", "")
    files = [Path(path)] if path else []
    if files and (short_prompt() if short is None else short):
        files.insert(0, files[0].with_name("prompt_short.txt"))
    for f in files:
        text = f.read_text(encoding="utf-8").strip() if f.is_file() else ""
        if text:
            return text
    return DEFAULT_PROMPT


def pcm16_to_f32_b64(pcm16: bytes) -> str:
    x = np.frombuffer(pcm16, dtype="<i2").astype("<f4") / 32768.0
    return base64.b64encode(x.tobytes()).decode("ascii")


def f32_b64_to_pcm16(b64: str) -> bytes:
    raw = base64.b64decode(b64)
    x = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4")
    return (np.clip(np.nan_to_num(x), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _ms(a: float, b: float) -> int:
    return int((b - a) * 1000) if a > 0 else -1


class SessionRefused(RuntimeError):
    pass


class MiniCPM55Engine:
    input_rate = MODEL_RATE

    def __init__(
        self,
        system_prompt: str = "",
        voice_id: str = "",
        *,
        stack: int | None = None,
        detail: str | None = None,
        video: bool | None = None,
        opening: bool | None = None,
        tools: Any = None,
        mode: str = "",
        think: str = "",
        style: str = "",
        budget: tuple[int, int] | None = None,
        short: bool | None = None,
        sharp_every: int | None = None,
    ) -> None:
        self.short = short_prompt() if short is None else short  # the short wording of the persona and the tool rules
        self.system_prompt = (system_prompt or load_prompt(self.short)).strip()
        self.voice_id = voice_id
        self.mode = mode  # "" = take it from the engine
        self.want_video = _flag("MC55_VIDEO", True) if video is None else video
        self.opening = _flag("MC55_OPENING", True) if opening is None else opening
        self.frames = FrameStacker(
            int(_env("MC55_VIDEO_STACK", "4")) if stack is None else stack,
            _env("MC55_VIDEO_DETAIL", "low") if detail is None else detail,
        )
        # One second in so many is sent at high detail. 0: none. Only on top of "low": "high" is sharp all the time.
        self.sharp_every = int(_env("MC55_SHARP_EVERY", "5")) if sharp_every is None else sharp_every
        if self.frames.detail != "low":
            self.sharp_every = 0
        self._sharp: set[int] = set()  # units that went out sharp and are not answered yet
        self._sharp_slow = 0
        self.tools = tools or make_tools()
        self.tool_specs = getattr(self.tools, "specs", SPECS)
        # client: stop our loudspeaker the moment the VAD hears the patient (fast).
        # model:  leave stopping to the model (slower, but "mm-hm" does not cut it off).
        self.barge = _env("MC55_BARGE", "client").lower()
        self.force_listen_on_barge = _flag("MC55_FORCE_LISTEN", False)
        # How long it lets the patient pause (tools mode). The longer they have been talking, the longer.
        self.patience = float(_env("MC55_PATIENCE", "1"))
        self.min_pause_s = 0.0  # a conductor can ask for more after a hard question, as msestream does (1 to 3 s)
        self.camera_wait_s = float(_env("MC55_CAMERA_WAIT_S", "3"))
        self.yield_max_s = float(_env("MC55_YIELD_MAX_S", "6"))
        self.pad_after_s = 0.35
        self.think = think or ("off" if _env("MC55_THINK", "on").lower() in ("off", "0", "no", "false") else "on")
        self.style = (style or _env("MC55_STYLE", "quiet")).lower()
        if self.style not in STYLES:
            LOG.warning("MC55_STYLE=%s is not one of %s; using quiet", self.style, ", ".join(STYLES))
            self.style = "quiet"
        self.think_budget = budget or (int(_env("MC55_THINK_LISTENING", "45")), int(_env("MC55_THINK_SPEAKING", "25")))
        self.tool_timeout_s = float(_env("MC55_TOOL_TIMEOUT_S", "20"))
        self.steer_every_s = float(_env("MC55_STEER_EVERY_S", "8"))
        self.recap_min = float(_env("MC55_RECAP_MIN", "5"))  # a private summary this often; 0: none

        self._ws: Any = None
        self._ready = asyncio.Event()
        self._closing = False
        self._generation = 0
        self._tasks: list[asyncio.Task] = []
        self._reader: asyncio.Task | None = None
        self._tool_tasks: set[asyncio.Task] = set()
        self._send_lock = asyncio.Lock()
        self._down_reason = ""
        self._closed_reason = ""
        self._closed_evt = asyncio.Event()
        self._session_id = ""
        self._camera_session = False

        self._buf = bytearray()
        self._unit_n = 0
        self._unit_sent: dict[str, float] = {}
        self._acked = 0
        self._t_session = 0.0
        self._t_last_unit = 0.0
        self._t_last_rx = 0.0
        self._force_listen = False

        self._out: deque[tuple[bytes, int]] = deque()
        self._turn_open = False
        self._draining_since = 0.0
        self._end_unit = -1  # unit in which the model closed its last turn
        self._drop_le = -1  # audio of units up to here is no longer wanted
        self._suppress = False
        self._t_barge = 0.0

        self._t_last_voice = 0.0
        self._voice_on = False
        self._t_voice_on = 0.0
        self._turn_after_s = 0.0
        self._talked_s = 0.0  # what the patient has said since it last took the floor
        self._held: deque[int] = deque(maxlen=20)  # units it was told to listen in
        self._t_turn_over = 0.0
        self._turn_t0 = 0.0
        self._turn_text = ""
        self._turn_after_s = 0.0
        self._turn_audio_ms = 0.0
        self._turn_first_audio = 0.0
        self._turn_last_audio = 0.0
        self._turn_gap_ms = -1
        self._turn_ttfa = -1
        self._turn_ttft = -1
        self._last_turn: dict[str, Any] = {}

        self.said: list[str] = []
        self.events: deque[dict[str, Any]] = deque(maxlen=400)
        self.unit_ms: deque[float] = deque(maxlen=120)
        self.kv = 0  # the engine's own number: moments, not slots (see Gauge)
        self.gauge = Gauge()
        self._extra: dict[int, int] = {}  # unit -> slots its picture fills beyond the moments it counts for
        self._since_recap = 0  # seconds of the visit
        self._recap_rev = 0
        self._hush_unit = -1  # the second that carries a summary: it only listens
        # What it saw stays with it (unsaid.py).
        self._private: deque[tuple[float, str]] = deque(maxlen=8)  # its own notes and what colleagues sent in
        self._unsaid = False  # the present reply is not played: it was a private note, read out
        self._doubt: list[tuple[str, int, int]] = []  # the first sound of a reply, until the patient's words are written down
        self._t_doubt = 0.0
        self._nudge = ""  # what it is told after that
        self._t_nudge = 0.0
        self._t_reply = 0.0  # when its last reply that was heard began
        self._long = False  # it has marked that the patient is telling something long
        self._onset_s = 0.0  # a sound too short to be a voice yet
        self._t_onset = 0.0
        self.stats: dict[str, Any] = {
            "turns": 0, "barges": 0, "yield_ms": [], "yield_timeouts": 0, "talk_over": 0, "cut_in": 0, "held_units": 0,
            "tool_calls": 0, "tool_errors": 0, "tool_ms": [], "tool_while_speaking": 0, "think_chars": 0,
            "padded": 0, "dropped_units": 0, "late_units": 0, "reconnects": 0,
            "tool_late": 0, "tool_repeats": 0, "leaks": 0, "steers": 0, "recaps": 0, "forgot_s": 0, "sharp": 0, "fillers": 0, "looks": 0, "unsaid": 0, "told": 0,
            "calls_while": {"talking": 0, "listening": 0, "silence": 0},
        }  # fmt: skip
        # tools: calls being written, calls being worked on, and what happened, for the page and the tests
        self._writing: dict[str, dict[str, Any]] = {}
        self._working: dict[str, str] = {}
        self.lane: deque[dict[str, Any]] = deque(maxlen=60)
        self.chart = ToolChart(self.tool_specs, self._note)
        self.captions = Captions(_env("MC55_CAPTIONS_URL", "") if _flag("MC55_CAPTIONS", True) else "", self._caption, self._note)
        self.memory: VisitMemory = getattr(self.tools, "memory", None) or VisitMemory()
        self.memory.clock = self.chart._now
        self._can_look_up = any((t.get("function") or t).get("name") == "recall_visit_moments" for t in self.tool_specs)
        self._owed: dict[str, Any] | None = None  # a result it has not spoken after yet
        self._steer_next = ""
        self._steer_last = ""
        self._t_steer = 0.0
        # one row per second of the visit: what it saw, heard, said, thought and called in that second
        self.seconds: dict[int, dict[str, Any]] = {}
        self._picture = {"frames": 0, "distinct": 0, "age_ms": -1, "slices": 0}

    # ---- what the rest of the agent reads ----------------------------------------------------

    @property
    def client_barge_in(self) -> bool:
        """False: the session must not flush playback on VAD start."""
        return self.barge != "model"

    @property
    def ready(self) -> bool:
        return self._ws is not None and self._ready.is_set()

    @property
    def generating(self) -> bool:
        return (self._turn_open or self._draining_since > 0) and not self._suppress

    @property
    def lag_units(self) -> int:
        return max(0, self._unit_n - self._acked)

    def stream_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        costs = sorted(self.unit_ms)
        s = self.stats
        return {
            "path": "minicpm55",
            "mode": self.mode,
            "ready": self.ready,
            "speaking": self.generating,
            "session_id": self._session_id[:24],
            "session_generation": self._generation,
            "session_age_s": round(now - self._t_session, 1) if self._t_session else -1,
            "voice_id": self.voice_id,
            "out_q": len(self._out),
            "buf_ms": int(len(self._buf) / 32),
            "append_n": self._unit_n,
            "lag_units": self.lag_units,
            "rx_age_ms": _ms(self._t_last_rx, now),
            "kv": self.kv,
            "memory_pct": self.gauge.percent,
            "memory_left_s": self.gauge.left_s,
            "memory_drops": self.gauge.drops,
            "forgot_s": s["forgot_s"], "recaps": s["recaps"],
            "cost_all_ms_p50": round(costs[len(costs) // 2], 1) if costs else -1,
            "cost_all_ms_max": round(costs[-1], 1) if costs else -1,
            "camera": self._camera_session,
            "camera_fps": self.frames.fps(now),
            "frames_per_s": self._picture["distinct"],
            "slices": self._picture["slices"],
            "turns": s["turns"], "barges": s["barges"], "yield_timeouts": s["yield_timeouts"],
            "talk_over": s["talk_over"], "cut_in": s["cut_in"], "held_units": s["held_units"], "tool_calls": s["tool_calls"],
            "tool_errors": s["tool_errors"], "tool_while_speaking": s["tool_while_speaking"],
            "leaks": s["leaks"], "fillers": s["fillers"], "unsaid": s["unsaid"], "told": s["told"], "calls_while": s["calls_while"], "lane": self._lane_view(now), "screen": getattr(self.tools, "screen", ""),
            "both": self.duplex_summary(),
            "padded": s["padded"], "dropped_units": s["dropped_units"], "reconnects": s["reconnects"],
            "ttfa_ms": self._last_turn.get("ttfa_ms", -1),
            "ttfa_anchor": "user-stop",
            "ttft_ms": self._last_turn.get("ttft_ms", -1),
            "rtf": self._last_turn.get("rtf", -1),
            "gap_ms": self._last_turn.get("gap_ms", -1),
            "turn_audio_ms": self._last_turn.get("audio_ms", 0.0),
        }  # fmt: skip

    def _lane_view(self, now: float) -> list[dict[str, Any]]:
        keep = ("what", "name", "text", "ms", "during")
        return [{k: e[k] for k in keep if k in e} | {"ago_s": round(now - e["t"])} for e in list(self.lane)[-8:]]

    def _while(self) -> str:
        """What else was going on: it was talking, it was listening to the patient, or nobody spoke."""
        if self.generating:
            return "talking"
        return "listening" if time.monotonic() - self._t_last_voice < 1.0 and self._t_last_voice else "silence"

    def _show(self, what: str, **fields: Any) -> None:
        self.lane.append({"t": time.monotonic(), "what": what, "during": self._while(), **fields})

    def second(self, unit: int) -> dict[str, Any]:
        row = self.seconds.get(unit)
        if row is None:
            row = self.seconds[unit] = {
                "unit": unit, "patient": 0, "frames": 0, "spoke_ms": 0, "said": "", "think": 0, "call": 0,
                "calls": [], "results": [], "cost_ms": -1,
            }  # fmt: skip
            for old in [k for k in self.seconds if k < unit - 1800]:
                del self.seconds[old]
        return row

    def duplex_summary(self) -> dict[str, int]:
        """Seconds in which it was talking, and what else it did in those same seconds."""
        talk = [r for r in self.seconds.values() if r["spoke_ms"] >= 200]
        hear = [r for r in self.seconds.values() if r["patient"] and r["spoke_ms"] < 200]
        return {
            "seconds": len(self.seconds),
            "talking": len(talk),
            "and_seeing": sum(r["frames"] > 0 for r in talk),
            "and_hearing_them": sum(r["patient"] > 0 for r in talk),
            "and_thinking": sum(r["think"] > 0 for r in talk),
            "and_calling": sum(r["call"] > 0 or bool(r["calls"]) for r in talk),
            "and_getting_results": sum(bool(r["results"]) for r in talk),
            "listening": len(hear),
            "listening_thinking": sum(r["think"] > 0 for r in hear),
            "listening_calling": sum(r["call"] > 0 or bool(r["calls"]) for r in hear),
        }

    def _note(self, event: str, **fields: Any) -> None:
        self.events.append({"t": time.monotonic(), "event": event, **fields})
        # ``visit`` and ``row`` join a line to the tool chart on the page.
        # trace_stream only enqueues; the writer thread owns stdout. Never flush here.
        trace_stream("speech", f"mc55.{event}", clip=4000, visit=self.chart.visit, **fields)

    # ---- session -----------------------------------------------------------------------------

    async def start(self) -> None:
        self._closing = False
        if not self.mode:
            self.mode = await self._wait_engine()
        if self.want_video and self.camera_wait_s > 0:
            end = time.monotonic() + self.camera_wait_s
            while not self.frames.fresh() and time.monotonic() < end and not self._closing:
                await asyncio.sleep(0.05)
        await self._open(first=True)
        if self.mode == "tools":
            self.captions.start()
            self.chart.captions = bool(self.captions.url)
        self._tasks = [asyncio.create_task(self._unit_loop()), asyncio.create_task(self._keeper())]

    async def _wait_engine(self, limit_s: float = 240.0) -> str:
        end = time.monotonic() + limit_s
        health: dict[str, Any] = {}
        while time.monotonic() < end and not self._closing:
            health = await engine_health()
            if health.get("ready"):
                self.voice_id = str(health.get("voice") or self.voice_id)
                self.gauge = Gauge(int(health.get("ctx") or 0))
                return "plain" if health.get("mode") == "plain" else "tools"
            if health.get("phase") == "failed":
                break
            await asyncio.sleep(1.0)
        raise RuntimeError(f"MiniCPM-o 5.5 engine is not ready: {health.get('phase')} {health.get('detail', '')}")

    def init_message(self, first: bool = True) -> dict[str, Any]:
        """The session.init body. Kept separate so tests can feed it to the engine's own parser."""
        text = self.system_prompt
        if self._camera_session:
            text += "\n\n" + self.frames.prompt_line()
        if not first and self.said:
            text += (
                "\n\nThe visit is already under way and the line dropped for a moment. Do not greet again. "
                "The last things you said were: " + " / ".join(self.said[-6:])[-900:]
            )
            known = self.memory.summary(self._can_look_up) if self.mode == "tools" and self.recap_min > 0 else ""
            text += f"\n\n{known}" if known else ""  # it comes back with an empty memory
        payload: dict[str, Any] = {"mode": "full_duplex", "use_tts": True}
        if self._camera_session:
            payload["max_slice_nums"] = self.frames.max_slices
        if self.mode == "plain":
            text += "\n\nThe audio that follows is only a sample of your voice. Its words mean nothing."
            payload["system_prompt"] = text
            payload["config"] = {
                "temperature": float(_env("MC55_TEMPERATURE", "0.7")),
                "ls_decision_mode": _env("MC55_LS_MODE", "legacy"),
                "speak_threshold": float(_env("MC55_SPEAK_THRESHOLD", "0.5")),
            }
            return {"type": "session.init", "payload": payload}
        rules = getattr(self.tools, "rules", None)
        if callable(rules):
            text += "\n\n" + (rules(short=True) if self.short else rules())
        prefix = framing(self.style, self.think, self._camera_session)
        payload.update(
            fc_duplex=True,
            generate_audio=True,
            input_mode="omni" if self._camera_session else "audio",
            system={
                "segments": [{"kind": "text", "text": prefix}, {"kind": "text", "text": text}],
                "tools": self.tool_specs,
            },
            config={
                "unit_policy": {
                    "non_spoken_budgets_while_listening": [self.think_budget[0]],
                    "non_spoken_budgets_while_speaking": [self.think_budget[1]],
                }
            },
        )
        return {"type": "session.init", "payload": payload}

    async def _open(self, first: bool) -> None:
        self._camera_session = self.want_video and self.frames.fresh()
        deadline = time.monotonic() + 90.0
        last = "unknown"
        while not self._closing:
            try:
                await self._handshake(first)
                break
            except (OSError, asyncio.TimeoutError, SessionRefused, websockets.WebSocketException) as exc:
                last = f"{type(exc).__name__} {exc}"[:200]
                self._note("open_retry", error=last)
                await self._drop_socket()
                if time.monotonic() > deadline:
                    raise RuntimeError(f"MiniCPM-o 5.5 would not open a session: {last}") from exc
                await asyncio.sleep(1.0)
        if self._closing:
            return
        self._note(
            "session_open", mode=self.mode, camera=self._camera_session, stack=self.frames.stack,
            detail=self.frames.detail, voice_id=self.voice_id, generation=self._generation,
            style=self.style, toolset=(os.environ.get("MC55_TOOLSET") or "lean").strip().lower(),
            think=self.think, barge=self.barge, prompt="short" if self.short else "full", prompt_chars=len(self.system_prompt),
            sharp_every=self.sharp_every, ctx=self.gauge.ctx,
        )  # fmt: skip
        if first and self.opening and self.mode == "tools":
            self.chart.add("guidance", OPENING, self._while(), "opening")
            await self.inject(OPENING)

    async def _handshake(self, first: bool) -> None:
        self._ws = await asyncio.wait_for(
            websockets.connect(
                engine_ws_url(), max_size=64 * 2**20, ping_interval=None, open_timeout=10, **_WS_KW
            ),
            timeout=12,
        )
        self._closed_reason = ""
        self._closed_evt.clear()
        await self._ws.send(json.dumps(self.init_message(first)))
        end = time.monotonic() + 60
        while True:
            raw = await asyncio.wait_for(self._ws.recv(), timeout=max(0.1, end - time.monotonic()))
            ev = json.loads(raw)
            if ev.get("type") == "session.created":
                break
            if ev.get("type") == "session.closed":
                raise SessionRefused(f"{ev.get('reason')} {json.dumps(ev.get('diagnostic') or '')[:160]}")
        self._session_id = str(ev.get("session_id") or "")
        self._generation += 1
        self._unit_n = self._acked = 0
        self._unit_sent.clear()
        self._extra.clear()
        self._sharp.clear()
        self.gauge.reset()
        self._since_recap, self._hush_unit = 0, -1
        self._writing.clear()
        self._working.clear()
        self.chart.lost("The connection to the model was lost.")
        self._owed = None
        self.seconds.clear()  # the engine counts from zero again
        self._buf.clear()
        self._reset_turn()
        self._drop_le = self._end_unit = -1
        self._down_reason = ""
        self._t_session = self._t_last_unit = self._t_last_rx = time.monotonic()
        self._reader = asyncio.create_task(self._read(self._ws, self._generation))
        self._ready.set()

    async def _read(self, ws: Any, generation: int) -> None:
        try:
            async for raw in ws:
                self._t_last_rx = time.monotonic()
                try:
                    ev = json.loads(raw)
                    self._on_event(ev, generation)
                except Exception as exc:
                    trace_exc("speech", "error.mc55_event", exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._closed_reason = self._closed_reason or f"socket {type(exc).__name__}"
        finally:
            if generation == self._generation:
                self._ready.clear()
                self._closed_evt.set()
                if not self._closing:
                    self._down_reason = self._closed_reason or "socket closed"

    async def _keeper(self) -> None:
        """Reopen after a drop, and once when the camera arrives late."""
        switched = False
        delay = 0.5
        while not self._closing:
            await asyncio.sleep(0.25)
            now = time.monotonic()
            reason = self._down_reason
            if not reason and self.ready:
                if now - self._t_session > 60:
                    delay = 0.5
                if (
                    self.want_video and not self._camera_session and not switched
                    and self.frames.fresh(now) and not self.generating and not self._voice_on
                ):  # fmt: skip
                    switched, reason = True, "camera_on"
                elif self._unit_n > 3 and self.lag_units >= 20:
                    reason = "engine_stalled"
            if not reason:
                continue
            self._down_reason = ""
            self.stats["reconnects"] += 1
            self._note("reconnect", reason=reason[:160], session_age_s=round(now - self._t_session, 1), kv=self.kv)
            first = reason == "camera_on" and not self.said
            self._finish_turn("reconnect")
            await self._drop_socket()
            try:
                await self._open(first=first)
            except Exception as exc:
                trace_exc("speech", "error.mc55_reopen", exc)
                self._down_reason = reason
            await asyncio.sleep(delay)
            delay = min(delay * 2, 10.0)

    async def _drop_socket(self, polite: bool = True) -> None:
        self._ready.clear()
        ws, self._ws = self._ws, None
        reader, self._reader = self._reader, None
        if ws is not None and polite:
            try:
                await asyncio.wait_for(ws.send(json.dumps({"type": "session.close"})), 1.0)
                if reader is not None:
                    await asyncio.wait_for(self._closed_evt.wait(), 3.0)
            except Exception:
                pass
        if reader is not None:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        for task in list(self._tool_tasks):
            task.cancel()
        if ws is not None:
            try:
                await asyncio.wait_for(ws.close(), 2.0)
            except Exception:
                pass

    async def close(self) -> None:
        self._closing = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        self._finish_turn("close")
        await self._drop_socket()
        await self.captions.close()
        self.chart.end()
        self._note("session_end", **{k: v for k, v in self.stats.items() if not isinstance(v, list)})

    async def _send(self, body: dict[str, Any]) -> bool:
        ws = self._ws
        if ws is None or not self._ready.is_set():
            return False
        try:
            async with self._send_lock:
                await ws.send(json.dumps(body))
            return True
        except websockets.ConnectionClosed:
            return False  # the reader notices and the keeper reopens

    # ---- up: one unit a second ---------------------------------------------------------------

    async def push_audio(self, pcm16: bytes, sample_rate: int, is_speech: bool = True) -> None:
        if not pcm16 or sample_rate != MODEL_RATE:
            return
        now = time.monotonic()
        voiced = bool(is_speech) and pcm_rms(pcm16) >= VOICE_RMS
        took = len(pcm16) / 2 / sample_rate
        if voiced and not self._voice_on:
            # A click or a chair is loud for a moment. Until it lasts, the floor and the clock stay as they are.
            self._onset_s = took + (self._onset_s if now - self._t_onset < 0.3 else 0.0)
            self._t_onset = now
            voiced = self._onset_s >= VOICE_MIN_S
            took = self._onset_s
        if voiced:
            if not self._voice_on and self._turn_first_audio and 0 < now - self._turn_first_audio < 1.5:
                self.stats["cut_in"] += 1  # it began just before the patient went on
                self._note("cut_in", after_ms=_ms(self._turn_first_audio, now))
            if not self._voice_on:
                self._t_voice_on = now
            self._voice_on = True
            self._onset_s = 0.0
            self._t_last_voice = now
            self._talked_s += took
        elif self._voice_on and now - self._t_last_voice > 0.4:
            self._voice_on = False
        self.captions.feed(pcm16, self.chart.speech("you", took) if voiced else 0)
        if self.ready:
            self._buf.extend(pcm16)

    def offer_frame(self, raw: bytes, size: tuple[int, int], fmt: str = "RGB") -> None:
        if self.want_video:
            self.frames.offer(raw, size, fmt)

    async def push_image(self, jpeg: bytes) -> None:
        self.offer_frame(jpeg, (0, 0), "JPEG")

    async def _unit_loop(self) -> None:
        while not self._closing:
            await asyncio.sleep(0.01)
            if not self.ready:
                continue
            try:
                self._housekeeping()
                await self._flush_steer(time.monotonic())
                piece = self._next_piece(time.monotonic())
                if piece is not None:
                    await self.send_unit(piece)
            except Exception as exc:
                trace_exc("speech", "error.mc55_unit", exc)
                await asyncio.sleep(0.1)

    def _next_piece(self, now: float) -> bytes | None:
        while len(self._buf) >= 3 * UNIT_BYTES:  # fell behind: forget the oldest quiet second
            head = bytes(self._buf[:UNIT_BYTES])
            if pcm_rms(head) >= VOICE_RMS and len(self._buf) < 8 * UNIT_BYTES:
                break
            del self._buf[:UNIT_BYTES]
            self.stats["dropped_units"] += 1
        if len(self._buf) >= UNIT_BYTES:
            piece = bytes(self._buf[:UNIT_BYTES])
            del self._buf[:UNIT_BYTES]
            return piece
        if now - self._t_last_unit >= UNIT_S + self.pad_after_s:
            # Muted or stalled microphone. The model's clock only moves with units, so keep them coming.
            piece = bytes(self._buf) + b"\0" * (UNIT_BYTES - len(self._buf))
            self._buf.clear()
            self.stats["padded"] += 1
            return piece
        return None

    def pause_s(self) -> float:
        """How long the patient may pause before it may answer: 0 for a short turn, 1.5 s after 8 s of talk, at most 2.5 s.

        When the model has marked that something long is coming (``let_them_talk``), it is 2.5 s from the first word.
        """
        grown = 2.5 if self._long else min(2.5, max(0.0, 0.25 * (self._talked_s - 2.0)))
        return max(self.min_pause_s, self.patience * grown)

    def _hold(self, now: float) -> bool:
        """Has the patient still got the floor? Then the engine makes the model listen for this second.

        Its own timing is right in a quick exchange, so that is left alone. In a long story it takes a pause of
        half a second for the end. While it is held it goes on listening, looking, thinking and calling tools.
        """
        if self.mode != "tools":
            return False
        if self._suppress:
            return True  # they are talking over it: close the turn
        if self._hush_unit == self._unit_n and not self._turn_open:
            return True  # a summary has just gone in: nothing to say to that
        return not self._turn_open and self._talked_s > 0 and now - self._t_last_voice < self.pause_s()

    async def send_unit(self, pcm16: bytes) -> None:
        self._since_recap += 1
        await self._flush_recap(time.monotonic())
        await self._flush_nudge()
        unit = self._unit_n
        body: dict[str, Any] = {"input_id": f"u{unit}", "audio_base64": pcm16_to_f32_b64(pcm16)}
        if self._camera_session:
            sharp = self.sharp_every > 0 and unit % self.sharp_every == self.sharp_every - 1 and self.lag_units <= 1
            pic = await asyncio.to_thread(self.frames.compose, None, sharp)
            if sharp and pic.age_ms >= 0:
                self._sharp.add(unit)
                self.stats["sharp"] += 1
            body["video_frames"] = [base64.b64encode(pic.jpeg).decode("ascii")]
            body["max_slice_nums"] = pic.slices
            self._picture.update(frames=pic.frames, distinct=pic.distinct, age_ms=pic.age_ms)
            slots, moments = picture_slots(*pic.size, pic.slices)
            self._extra[unit] = slots - moments
        now = time.monotonic()
        forced = self._hold(now) or (self._force_listen and self.mode == "plain")
        if forced:
            body["force_listen"] = True
            self._held.append(unit)
            self.stats["held_units"] += 1
        row = self.second(unit)
        row["patient"] = int(pcm_rms(pcm16) >= VOICE_RMS)
        row["frames"] = self._picture["distinct"] if self._camera_session else 0
        self._unit_sent[body["input_id"]] = now
        self._unit_n += 1
        self._t_last_unit = now
        self.chart.tick(unit)
        if not await self._send({"type": "input.append", "input": body}):
            return
        trace_stream(
            "speech", "mc55.unit", n=unit, rms=pcm_rms(pcm16), frames=self._picture["distinct"],
            frame_age_ms=self._picture["age_ms"], lag=self.lag_units, force_listen=int(forced),
        )  # fmt: skip

    async def inject(self, content: str) -> bool:
        """Give the model an instruction in the middle of a visit (tools mode only)."""
        if self.mode != "tools":
            return False
        ok = await self._send({"type": "input.standalone_event", "content": content, "event_id": f"e{time.time_ns()}"})
        self._note("inject", ok=ok, content=content[:160])
        return ok

    async def steer(self, text: str) -> None:
        """New guidance from outside. The newest wins, and it goes in at most every few seconds.

        msestream rewrites its guidance several times per answer. Each message stays in this
        model's memory for the rest of the visit, so sending them all would fill it.
        """
        self._steer_next = " ".join(text.split())

    async def finding(self, who: str, text: str) -> bool:
        """Something a colleague noticed without being asked."""
        self._private.append((time.monotonic(), text))
        self._show("finding", name=who, text=text[:160])
        self.chart.add("finding", text, self._while(), who)
        return await self.inject(json.dumps({"from": who, "status": "observed", "result": text, "silent": True}))

    async def _flush_steer(self, now: float) -> None:
        if not self._steer_next or now - self._t_steer < self.steer_every_s:
            return
        text, self._steer_next = self._steer_next, ""
        if text == self._steer_last:
            return
        if await self.inject(GUIDANCE + text):
            self._steer_last, self._t_steer = text, now
            self.stats["steers"] += 1
            self._note("steer", text=text[:160])
            self._show("guidance", text=text[:160])
            self.chart.add("guidance", text, self._while())

    def recap_every_s(self) -> float:
        """Often enough that a summary is still in memory when what it covers has been dropped. 0: never."""
        if self.mode != "tools" or self.recap_min <= 0:
            return 0.0
        every, fits = self.recap_min * 60, self.gauge.span_s
        return max(60.0, min(every, 0.4 * fits)) if fits else every

    async def _flush_recap(self, now: float) -> None:
        """The visit so far, as a private message, before the model has forgotten the first part of it.

        It goes in while the patient is telling something longer, when the model only listens anyway. If that does not
        happen for 45 s, it goes in when nobody expects an answer, and the model is made to listen for that one second.
        """
        every = self.recap_every_s()
        late = self._since_recap - every
        if not every or late < 0 or self._suppress or self.generating:
            return
        story = self._voice_on and self._talked_s > 6 and self._hold(now)
        if not story and (late < 45 or self._waits_for_answer(now)):
            return
        if self.memory.rev == self._recap_rev and late < every:
            return  # nothing new, and the last one is still in its memory
        text = self.memory.summary(self._can_look_up)
        if not text or not await self.inject(text):
            return
        self._since_recap, self._recap_rev, self._hush_unit = 0, self.memory.rev, self._unit_n
        self.stats["recaps"] += 1
        self._note("recap", text=text, chars=len(text), kept=len(self.memory.entries), memory_pct=self.gauge.percent, story=int(story))
        self._show("guidance", text="Summary of the visit so far")
        self.chart.add("guidance", text, self._while(), "recap")

    def _reads_out(self) -> str:
        """The private note it is telling the patient. Empty when they asked, said it themselves, or nobody can tell."""
        if self.mode != "tools" or not self.captions.working:
            return ""  # without their words written down, it could be repeating what they said
        now, at = time.monotonic(), self.chart._now()
        since = self.chart._now() - (now - self._t_reply) if self._t_reply else 0.0
        said = [e for e in self.memory.entries if e.kind == "heard" and e.at >= min(since, at - 60.0)]
        lately = " ".join(e.text for e in said if e.at >= since)
        if "?" in lately or (lately and self._t_nudge > self._t_last_voice):
            return ""  # they asked it something, or it says the same again after it was told: then it means it
        fresh = [text for t, text in self._private if self._turn_t0 - t < FRESH_S]
        fresh += [w["text"] for w in self._writing.values() if "note" in w.get("text", "")]  # still being written
        return reads_out(self._turn_text, fresh, " ".join(e.text for e in said))

    def _keep_unsaid(self) -> bool:
        """Before the first sound of a reply: a private note is not read to the patient. They hear nothing of it."""
        note = "" if self._turn_first_audio or self._unsaid or not self.captions.settled else self._reads_out()
        if not note:
            return False
        now = time.monotonic()
        self.stats["unsaid"] += 1
        self._note("unsaid", text=self._turn_text.strip()[:200], note=note[:200])
        self._show("unsaid", text=self._turn_text.strip()[:160])
        self.chart.add("unsaid", self._turn_text.strip())
        self._unsaid = self._suppress = True  # the next second closes the turn
        self._t_barge = now
        self._talked_s, self._turn_after_s = self._talked_s + self._turn_after_s, 0.0  # their words are still unanswered
        spoke = self._t_last_voice > self._t_reply
        quiet_s = now - max(self._t_last_voice, self._t_reply, self.chart._t0)
        if self._t_nudge <= max(self._t_last_voice, self._t_reply) and (spoke or quiet_s > 10):
            self._nudge = NUDGE
        if not self._turn_open:  # it was a short one, and is over already
            self._drop_le = max(self._drop_le, self._end_unit)
            self._reset_turn()
        return True

    def _settle_doubt(self) -> None:
        """It sounds like a private note, but the patient's last words are not written down yet. That takes a second at most."""
        if not self._doubt or not (self.captions.settled or time.monotonic() - self._t_doubt > DOUBT_S):
            return
        held, self._doubt = self._doubt, []
        self._note("doubt", ms=_ms(self._t_doubt, time.monotonic()), settled=int(self.captions.settled))
        for i, sound in enumerate(held):
            self._on_audio(*sound, sure=i > 0 or not self.captions.settled)

    async def _flush_nudge(self) -> None:
        if not self._nudge or self._suppress or self.generating:
            return
        text, self._nudge = self._nudge, ""
        if self._voice_on:
            return  # they are talking again, which is better guidance
        self._t_nudge = time.monotonic()
        await self.inject(text)

    def _waits_for_answer(self, now: float) -> bool:
        """The patient has spoken, or is speaking, and it has not answered yet."""
        return self._talked_s > 0 and now - self._t_last_voice < 8.0

    # ---- down --------------------------------------------------------------------------------

    def _on_event(self, ev: dict[str, Any], generation: int) -> None:
        kind = str(ev.get("type") or "")
        if kind == "session.closed":
            self._closed_reason = str(ev.get("reason") or "closed")
            self._note(
                "session_closed", reason=self._closed_reason, diagnostic=json.dumps(ev.get("diagnostic") or "")[:300]
            )
            return
        unit = int(ev.get("unit_index", -1))
        metrics = ev.get("metrics") if isinstance(ev.get("metrics"), dict) else {}
        if metrics.get("kv_cache_length"):
            self.kv = int(metrics["kv_cache_length"])

        # plain mode
        if kind == "response.output.delta":
            what = ev.get("kind")
            if what == "listen":
                self._ack(ev, metrics)
                self._turn_over(unit, "listen")
            elif what == "text":
                self._on_text(str(ev.get("text") or ""), unit)
            elif what == "audio":
                self._on_audio(str(ev.get("audio") or ""), unit, OUT_RATE)
        elif kind == "response.done":
            self._ack(ev, metrics)

        # tools mode
        elif kind == "response.spoken.delta":
            if ev.get("audio"):
                self._on_audio(str(ev["audio"]), unit, int(ev.get("sample_rate") or OUT_RATE))
            else:
                self._on_text("".join(str(s.get("text") or "") for s in ev.get("steps") or []), unit)
        elif kind == "response.spoken.end":
            if ev.get("reason") in ("turn_eos", "listen"):
                self._turn_over(unit, str(ev["reason"]))
        elif kind == "response.unit.started":
            came_in = [
                str(e.get("tool_call_id") or "") for e in ev.get("tool_events") or []
                if isinstance(e, dict) and e.get("type") == "tool_result"
            ]  # fmt: skip
            for call_id in came_in:
                self.chart.entered(f"{generation}:{call_id}", unit)
            if unit >= 0:
                self.second(unit)["results"] += came_in
        elif kind == "response.think.delta":
            text = "".join(str(s.get("text") or "") for s in ev.get("steps") or [])
            self.chart.thinks(text, self._while(), unit)
            if unit >= 0:
                self.second(unit)["think"] += len(text)
        elif kind == "response.tool_call.begin":
            call_id = str(ev.get("tool_call_id") or "")
            self._writing[call_id] = {"t": time.monotonic(), "unit": unit, "talking": int(self.generating)}
            self.chart.writing(f"{generation}:{call_id}", self._while(), unit)
        elif kind == "response.tool_call.delta":
            text = "".join(str(s.get("text") or "") for s in ev.get("steps") or [])
            self.chart.wrote(f"{generation}:{ev.get('tool_call_id') or ''}", text)
            if (job := self._writing.get(str(ev.get("tool_call_id") or ""))) is not None:
                job["text"] = job.get("text", "") + text
            if unit >= 0:
                self.second(unit)["call"] += len(text)
        elif kind == "response.think.end":
            text = str(ev.get("full_text") or "")
            self._show("thought", text=text[:240])
            row = self.chart.thought(text, self._while(), unit)["n"]
            self.stats["think_chars"] += len(text)
            self._note("think", row=row, chars=len(text), text=text[:1200], while_speaking=int(self.generating))
        elif kind == "response.tool_call.done":
            self._on_tool_call(ev, generation)
        elif kind == "response.unit.metrics":
            self.kv = int(ev.get("kv_cache_length") or self.kv)
            self._ack(ev, ev)
        elif kind == "response.warning":
            self._note("warning", code=str(ev.get("code") or ""), message=str(ev.get("message") or "")[:240])

    def _ack(self, ev: dict[str, Any], metrics: dict[str, Any]) -> None:
        self._picture["slices"] = int(metrics.get("vision_slices") or self._picture["slices"])
        input_id = str(ev.get("input_id") or "")
        sent = self._unit_sent.pop(input_id, 0.0)
        if not sent:
            return
        n = int(input_id[1:])
        self._acked = max(self._acked, n + 1)
        self._measure(n, int(metrics.get("kv_cache_length") or 0))
        for old in [k for k in self._unit_sent if int(k[1:]) <= n]:
            del self._unit_sent[old]
        ms = (time.monotonic() - sent) * 1000.0
        self.unit_ms.append(ms)
        self.second(n)["cost_ms"] = int(ms)
        self._mind_sharp(n, ms)
        if ms > 1000:
            self.stats["late_units"] += 1

    def _mind_sharp(self, unit: int, ms: float) -> None:
        """Sharp pictures must never cost it its timing: three slow ones, and there are no more in this visit."""
        if unit not in self._sharp:
            return
        self._sharp = {k for k in self._sharp if k > unit}
        self._sharp_slow += ms > 800
        if self._sharp_slow >= 3 and self.sharp_every:
            self.sharp_every = 0
            self._note("sharp_off", last_ms=int(ms), sent=self.stats["sharp"])

    def _measure(self, unit: int, moments: int) -> None:
        """How full its memory is, and whether it has just forgotten something."""
        if not moments:
            return
        came = [k for k in self._extra if k <= unit]
        gone = self.gauge.second(moments, sum(self._extra.pop(k) for k in came), max(1, len(came)))
        if not gone:
            return
        self.stats["forgot_s"] += gone
        self._note("memory_drop", seconds=gone, total_s=self.stats["forgot_s"], drops=self.gauge.drops, kept=len(self.memory.entries))
        self._show("forgot", text=f"the oldest {gone} s")
        self.chart.add(
            "memory", f"Its own memory was full, so the engine dropped the oldest {gone} s of sound and picture. "
            f"The notes and words of the whole visit are kept outside it ({len(self.memory.entries)} entries).",
        )  # fmt: skip

    def _caption(self, n: int, text: str) -> None:
        """The recogniser has written down a stretch of the patient's voice: for the chart, and for looking up later."""
        span = self.chart.spans.get(n)
        self.chart.caption(n, text)
        if span and text:
            self.memory.heard(text, span["t"] if span["text"] == text else span["t1"])  # a long story comes in parts

    def _on_text(self, text: str, unit: int) -> None:
        if not text:
            return
        self._begin_turn(unit)
        if self._turn_ttft < 0:
            self._turn_ttft = _ms(self._t_last_voice, time.monotonic())
        if self._owed and not self._suppress:
            self._note("tool_answered", name=self._owed["name"], ms=_ms(self._owed["t"], time.monotonic()))
            self._owed = None
        self._turn_text += text
        if self._unsaid or self._keep_unsaid():
            return
        if unit >= 0:
            self.second(unit)["said"] += text

    def _on_audio(self, b64: str, unit: int, rate: int, sure: bool = False) -> None:
        if not b64:
            return
        if self._suppress or 0 <= unit <= self._drop_le:
            return  # tail of a reply the patient has already cut off
        pcm = f32_b64_to_pcm16(b64)
        if not pcm:
            return
        if self._doubt:
            self._doubt.append((b64, unit, rate))
            return
        if not sure and self._turn_text and not self._turn_first_audio:
            if self._keep_unsaid():  # their words, or its note, may have come in since the first word of its own
                return
            if not self.captions.settled and self._reads_out():
                self._doubt, self._t_doubt = [(b64, unit, rate)], time.monotonic()
                return
        now = time.monotonic()
        loud = pcm_rms(pcm) >= 100  # a second of padding is not speech
        if unit >= 0 and loud:
            self.second(unit)["spoke_ms"] += int(len(pcm) / 2 / rate * 1000)
        self._begin_turn(unit)
        if not self._turn_first_audio:
            self._turn_first_audio = now
            self._turn_ttfa = _ms(self._t_last_voice, now)
            self._note(
                "first_audio",
                latency_ms=self._turn_ttfa,
                bytes=len(pcm),
                unit=unit,
                rate=rate,
                after_talk_s=self._turn_after_s,
            )
            if self._voice_on and now - self._t_last_voice < 0.3:
                self.stats["talk_over"] += 1
                self._note("talk_over")
        elif self._turn_last_audio:
            self._turn_gap_ms = max(self._turn_gap_ms, _ms(self._turn_last_audio, now))
        self._turn_last_audio = now
        self._turn_audio_ms += len(pcm) / 2 / rate * 1000.0
        if loud:
            self.chart.speech("it", len(pcm) / 2 / rate, self._turn_text, unit)
        if self._draining_since:
            self._draining_since = now
        self._out.append((pcm, rate))

    def _begin_turn(self, unit: int) -> None:
        if self._draining_since:
            if unit <= self._end_unit:
                return  # late audio of the turn that just ended
            self._t_doubt = 0.0
            self._settle_doubt()
            self._finish_turn("done")
        if not self._turn_open:
            self._turn_open = True
            self._turn_t0 = time.monotonic()
            self._turn_after_s = round(self._talked_s, 1)
            self._talked_s = 0.0
            if unit in self._held and not self._suppress:
                self._note("hold_ignored", unit=unit)  # an engine built before hold.patch

    def _turn_over(self, unit: int, why: str) -> None:
        if self._suppress or self._turn_open:
            self._end_unit = unit
            self._t_turn_over = time.monotonic()
        if self._suppress and self._unsaid:
            self._drop_le = max(self._drop_le, unit)
            self._reset_turn()
        elif self._suppress:
            took = _ms(self._t_barge, time.monotonic())
            self.stats["yield_ms"].append(took)
            self._note("yielded", yield_ms=took, how=why)
            self._drop_le = max(self._drop_le, unit)
            self._suppress = False
            self._force_listen = False
            self._finish_turn("interrupted")
        elif self._turn_open:
            # The last second of speech is still being voiced; wait for it before calling the turn done.
            self._turn_open = False
            self._draining_since = time.monotonic()

    def _housekeeping(self) -> None:
        self._settle_doubt()
        now = time.monotonic()
        if self._doubt:
            return
        if self._draining_since and now - self._draining_since > 1.2:
            self._finish_turn("done")
        if self._suppress and not self._unsaid and now - self._t_barge > self.yield_max_s:
            self.stats["yield_timeouts"] += 1
            self._note("yield_timeout", waited_ms=_ms(self._t_barge, now))
            self._suppress = False
            self._force_listen = False

    def _finish_turn(self, how: str) -> None:
        text = self._turn_text.strip()
        if text and self._unsaid:
            return self._reset_turn()  # nobody heard it
        if self._turn_first_audio:
            told = self._reads_out() if self.captions.settled else ""  # it got through, for instance before their words were written down
            if told:
                self.stats["told"] += 1
                self._note("told", text=text[:300], note=told[:200])
                self._show("told", text=text[:160])
                self.chart.add("told", text)
            self._t_reply, self._long = self._turn_t0, False
        if text:
            self.chart.said(text)
            self.memory.spoke(text, self.chart._now() - max(0.0, time.monotonic() - self._turn_t0))
            self.said.append(text)
            del self.said[:-40]
            slip = LEAK.search(text)
            if slip:
                self.stats["leaks"] += 1
                self._note("leak", word=slip.group(0), text=text[:300])
            filler = FILLER.search(text)
            if filler and self.mode == "tools":
                self.stats["fillers"] += 1
                self._note("filler", word=filler.group(0), text=text[:300])
                self._show("announced", text=text[:160])
                self.chart.add("announced", text)
        if self._turn_first_audio or text:
            self.stats["turns"] += 1
            wall = _ms(self._turn_first_audio, self._turn_last_audio) + 1000 if self._turn_first_audio else -1
            self._last_turn = {
                "ttfa_ms": self._turn_ttfa, "ttft_ms": self._turn_ttft, "gap_ms": self._turn_gap_ms,
                "audio_ms": round(self._turn_audio_ms, 1),
                "rtf": round(self._turn_audio_ms / wall, 2) if wall > 0 else -1,
            }  # fmt: skip
            self._note("turn", how=how, text=text[:500], **self._last_turn)
        self._reset_turn()

    def _reset_turn(self) -> None:
        self._turn_open = False
        self._draining_since = 0.0
        self._suppress = self._unsaid = False
        self._doubt = []
        self._force_listen = False
        self._turn_t0 = self._turn_first_audio = self._turn_last_audio = 0.0
        self._turn_text = ""
        self._turn_audio_ms = 0.0
        self._turn_gap_ms = self._turn_ttfa = self._turn_ttft = -1

    # ---- tools -------------------------------------------------------------------------------

    def _on_tool_call(self, ev: dict[str, Any], generation: int) -> None:
        call_id = str(ev.get("tool_call_id") or "")
        now = time.monotonic()
        unit = int(ev.get("unit_index", -1))
        began = self._writing.pop(call_id, None) or {"t": now, "unit": unit, "talking": int(self.generating)}
        wrote = {"write_ms": _ms(began["t"], now), "write_units": max(1, unit - began["unit"] + 1), "chars": len(str(ev.get("full_text") or ""))}
        self.stats["tool_calls"] += 1
        speaking = int(self.generating)
        if ev.get("error") or not isinstance(ev.get("call"), dict):
            # The engine has already told the model its call was malformed. Answering again would end the session.
            self.stats["tool_errors"] += 1
            row = self.chart.rejected(f"{generation}:{call_id}", str(ev.get("error") or "not a call"), str(ev.get("full_text") or ""), unit)["n"]
            self._note("tool_error", row=row, call_id=call_id, error=str(ev.get("error"))[:200], raw=str(ev.get("full_text"))[:600], **wrote)
            self._show("bad call", text=str(ev.get("error"))[:160])
            return
        call = ev["call"]
        name = str(call.get("name") or "")
        args = call.get("arguments")
        self.stats["tool_while_speaking"] += speaking
        self.stats["calls_while"][self._while()] += 1
        if unit >= 0:
            self.second(unit)["calls"].append(name)
        if name == "note" and isinstance(args, dict):
            self._private.append((now, str(args.get("text") or "")))
        lean = getattr(self.tools, "menu", "") == "lean" and name not in LOCAL and isinstance(args, dict)
        port = to_msestream(name, args) if lean else None
        row = self.chart.call(f"{generation}:{call_id}", name, args, self._while(), wrote["write_ms"], port, unit)["n"]
        self._note(
            "tool_call", row=row, call_id=call_id, name=name, args=json.dumps(args, ensure_ascii=False)[:1200],
            while_speaking=speaking, during=self._while(), unit=unit, **wrote,
        )  # fmt: skip
        self._show("call", name=name, text=json.dumps(args, ensure_ascii=False)[:160], ms=wrote["write_ms"])
        key = name + json.dumps(args, sort_keys=True, default=str)
        if key in self._working.values():
            # Asked twice while the first is still being worked on. Every call must be answered exactly once.
            self.stats["tool_repeats"] += 1
            job = self._answer(call_id, name, '{"status": "already_running", "result": "You asked this a moment ago. Its answer is on the way."}', generation)
        else:
            self._working[call_id] = key
            job = self._run_tool(call_id, name, args, generation)
        task = asyncio.create_task(job)
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_tasks.discard)

    async def _answer(self, call_id: str, name: str, result: str, generation: int) -> bool:
        if generation != self._generation:
            return False  # belongs to a session that is gone
        ok = await self._send({"type": "input.tool_result", "tool_call_id": call_id, "content": result[:1200]})
        self.chart.result(f"{generation}:{call_id}", result, ok)
        self._show("result", name=name, text=result[:160])
        return ok

    async def _run_tool(self, call_id: str, name: str, args: Any, generation: int) -> None:
        t0 = time.monotonic()
        audio0 = self._turn_audio_ms
        late = False
        if name == "let_them_talk":
            self._long = True  # until it has answered them
            self._note("long_story", talked_s=round(self._talked_s, 1))
        if name == "look_closer" and isinstance(args, dict):  # its own eyes: the next pictures are larger
            part = str(args.get("part") or "all")
            self.frames.focus(part)
            self.stats["looks"] += 1
            self._note("look", part=part, seconds=4.0)
        work = asyncio.ensure_future(self.tools.run(name, args))
        try:
            done, _ = await asyncio.wait({work}, timeout=self.tool_timeout_s)
            if done:
                result = work.result()
            else:
                late = True
                self.stats["tool_late"] += 1
                result = '{"status": "late", "result": "No answer came in time. You do not know this."}'
        except asyncio.CancelledError:
            work.cancel()
            raise
        except Exception as exc:
            result = json.dumps({"status": "failed", "result": f"It did not work ({type(exc).__name__}). You do not know this."})
        self._working.pop(call_id, None)
        ok = await self._answer(call_id, name, result, generation)
        took = _ms(t0, time.monotonic())
        self.stats["tool_ms"].append(took)
        self._owed = {"name": name, "t": time.monotonic()}
        self._note(
            "tool_result", call_id=call_id, name=name, ok=ok, ms=took, result=result[:1200], late=int(late),
            spoke_meanwhile_ms=int(max(0.0, self._turn_audio_ms - audio0)),
        )  # fmt: skip
        if late:
            try:  # the call is closed, so an answer that still comes goes in as a message of its own
                result = await asyncio.wait_for(work, 60)
            except asyncio.CancelledError:
                work.cancel()
                raise
            except Exception:
                return
            if generation == self._generation:
                self.chart.later(f"{generation}:{call_id}", result)
                await self.inject(f"A late answer to your earlier {name}: {result[:1000]} Use it only if it still fits.")

    # ---- playback ----------------------------------------------------------------------------

    async def pull_audio(self) -> list[tuple[bytes, int]]:
        self._settle_doubt()
        out = list(self._out)
        self._out.clear()
        return out

    async def interrupt(self) -> None:
        """The patient is speaking over us: go silent now, and time how long the model takes to stop."""
        if not (self._turn_open or self._draining_since or self._out):
            return
        self._out.clear()
        self.chart.cut()
        if self._suppress:
            return
        self.stats["barges"] += 1
        self._talked_s += self._turn_after_s  # it broke in: they are still in the same story
        self._turn_after_s = 0.0
        if not self._turn_open:  # the model had finished; only our playback was still talking
            # Closed its turn after the patient began: it heard them before our own VAD did.
            itself = bool(self._draining_since) and self._t_turn_over >= self._t_voice_on > 0
            if itself:
                self.stats["yield_ms"].append(0)
            self._note("barge", model_was_done=1, yielded_first=int(itself))
            self._drop_le = max(self._drop_le, self._end_unit)
            self._finish_turn("interrupted")
            return
        self._suppress = True
        self._t_barge = time.monotonic()
        self._force_listen = self.force_listen_on_barge
        self._note("barge", model_was_done=0, said=self._turn_text[-120:])
