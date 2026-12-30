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
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import websockets

from audio import MODEL_RATE, pcm_rms
from frame_stack import FrameStacker
from interview_tools import SPECS, InterviewTools
from trace import trace_exc, trace_stream

LOG = logging.getLogger("minicpm55")
OUT_RATE = 24000
UNIT_S = 1.0
UNIT_BYTES = MODEL_RATE * 2
VOICE_RMS = 300
# Loopback only: never let a machine-wide proxy pick up the socket (websockets 15+ would).
_WS_KW: dict[str, Any] = {"proxy": None} if int(websockets.__version__.split(".")[0]) >= 15 else {}

# OpenBMB's own English framing for the two-track mode; the model was trained with it.
TOOLS_PREFIX = (
    "You are operating in duplex Agent mode. The timeline is organized into units of approximately "
    "one second. {video}In the user_audio_slot, you receive the user's speech for the current unit. "
    "When you need to speak, make a speak decision in the ai_spoken_slot and generate the text to be "
    "spoken during the current unit; otherwise, make a listen decision. You may generate think or "
    "tool_call content in the ai_non_spoken_slot. If no additional action is needed, make a no_action "
    "decision. In the input_event_slot, you receive tool results or other independent event "
    "information.\n"
)
VIDEO_SLOT = "In the user_video_slot, you receive one frame of the user's video for the current unit. "
OPENING = (
    "The patient has just joined and can hear you. Greet them in one short sentence, "
    "then ask one open question about what brings them in."
)
DEFAULT_PROMPT = (
    "You are a psychiatrist talking with a patient for the first time, live, in American English. "
    "Speak calmly in one or two short sentences and ask one open question at a time. "
    "A pause in the middle of an answer is not the end of it. If they interrupt, stop and listen."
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


def load_prompt() -> str:
    path = _env("MC55_PROMPT_FILE", "")
    if path and Path(path).is_file():
        text = Path(path).read_text(encoding="utf-8").strip()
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
        tools: InterviewTools | None = None,
        mode: str = "",
    ) -> None:
        self.system_prompt = (system_prompt or load_prompt()).strip()
        self.voice_id = voice_id
        self.mode = mode  # "" = take it from the engine
        self.want_video = _flag("MC55_VIDEO", True) if video is None else video
        self.opening = _flag("MC55_OPENING", True) if opening is None else opening
        self.frames = FrameStacker(
            int(_env("MC55_VIDEO_STACK", "4")) if stack is None else stack,
            _env("MC55_VIDEO_DETAIL", "low") if detail is None else detail,
        )
        self.tools = tools or InterviewTools()
        self.tool_specs = getattr(self.tools, "specs", SPECS)
        # client: stop our loudspeaker the moment the VAD hears the patient (fast).
        # model:  leave stopping to the model (slower, but "mm-hm" does not cut it off).
        self.barge = _env("MC55_BARGE", "client").lower()
        self.force_listen_on_barge = _flag("MC55_FORCE_LISTEN", False)
        self.camera_wait_s = float(_env("MC55_CAMERA_WAIT_S", "3"))
        self.yield_max_s = float(_env("MC55_YIELD_MAX_S", "6"))
        self.pad_after_s = 0.35
        self.think_budget = (int(_env("MC55_THINK_LISTENING", "45")), int(_env("MC55_THINK_SPEAKING", "25")))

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
        self._t_turn_over = 0.0
        self._turn_t0 = 0.0
        self._turn_text = ""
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
        self.kv = 0
        self.stats: dict[str, Any] = {
            "turns": 0, "barges": 0, "yield_ms": [], "yield_timeouts": 0, "talk_over": 0, "cut_in": 0,
            "tool_calls": 0, "tool_errors": 0, "tool_ms": [], "tool_while_speaking": 0, "think_chars": 0,
            "padded": 0, "dropped_units": 0, "late_units": 0, "reconnects": 0,
        }  # fmt: skip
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
            "cost_all_ms_p50": round(costs[len(costs) // 2], 1) if costs else -1,
            "cost_all_ms_max": round(costs[-1], 1) if costs else -1,
            "camera": self._camera_session,
            "camera_fps": self.frames.fps(now),
            "frames_per_s": self._picture["distinct"],
            "slices": self._picture["slices"],
            "turns": s["turns"], "barges": s["barges"], "yield_timeouts": s["yield_timeouts"],
            "talk_over": s["talk_over"], "cut_in": s["cut_in"], "tool_calls": s["tool_calls"],
            "tool_errors": s["tool_errors"], "tool_while_speaking": s["tool_while_speaking"],
            "padded": s["padded"], "dropped_units": s["dropped_units"], "reconnects": s["reconnects"],
            "ttfa_ms": self._last_turn.get("ttfa_ms", -1),
            "ttfa_anchor": "user-stop",
            "ttft_ms": self._last_turn.get("ttft_ms", -1),
            "rtf": self._last_turn.get("rtf", -1),
            "gap_ms": self._last_turn.get("gap_ms", -1),
            "turn_audio_ms": self._last_turn.get("audio_ms", 0.0),
        }  # fmt: skip

    def _note(self, event: str, **fields: Any) -> None:
        self.events.append({"t": time.monotonic(), "event": event, **fields})
        trace_stream("speech", f"mc55.{event}", **fields)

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
        self._tasks = [asyncio.create_task(self._unit_loop()), asyncio.create_task(self._keeper())]

    async def _wait_engine(self, limit_s: float = 240.0) -> str:
        end = time.monotonic() + limit_s
        health: dict[str, Any] = {}
        while time.monotonic() < end and not self._closing:
            health = await engine_health()
            if health.get("ready"):
                self.voice_id = str(health.get("voice") or self.voice_id)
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
        prefix = TOOLS_PREFIX.format(video=VIDEO_SLOT if self._camera_session else "")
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
        )  # fmt: skip
        if first and self.opening and self.mode == "tools":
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
        if voiced:
            if not self._voice_on and self._turn_first_audio and 0 < now - self._turn_first_audio < 1.5:
                self.stats["cut_in"] += 1  # it began just before the patient went on
                self._note("cut_in", after_ms=_ms(self._turn_first_audio, now))
            if not self._voice_on:
                self._t_voice_on = now
            self._voice_on = True
            self._t_last_voice = now
        elif self._voice_on and now - self._t_last_voice > 0.4:
            self._voice_on = False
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

    async def send_unit(self, pcm16: bytes) -> None:
        unit = self._unit_n
        body: dict[str, Any] = {"input_id": f"u{unit}", "audio_base64": pcm16_to_f32_b64(pcm16)}
        if self._camera_session:
            pic = await asyncio.to_thread(self.frames.compose)
            body["video_frames"] = [base64.b64encode(pic.jpeg).decode("ascii")]
            body["max_slice_nums"] = self.frames.max_slices
            self._picture.update(frames=pic.frames, distinct=pic.distinct, age_ms=pic.age_ms)
        forced = self._force_listen and self.mode == "plain"
        if forced:
            body["force_listen"] = True
        now = time.monotonic()
        self._unit_sent[body["input_id"]] = now
        self._unit_n += 1
        self._t_last_unit = now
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
        elif kind == "response.think.end":
            text = str(ev.get("full_text") or "")
            self.stats["think_chars"] += len(text)
            self._note("think", chars=len(text), text=text[:400], while_speaking=int(self.generating))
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
        for old in [k for k in self._unit_sent if int(k[1:]) <= n]:
            del self._unit_sent[old]
        ms = (time.monotonic() - sent) * 1000.0
        self.unit_ms.append(ms)
        if ms > 1000:
            self.stats["late_units"] += 1

    def _on_text(self, text: str, unit: int) -> None:
        if not text:
            return
        self._begin_turn(unit)
        if self._turn_ttft < 0:
            self._turn_ttft = _ms(self._t_last_voice, time.monotonic())
        self._turn_text += text

    def _on_audio(self, b64: str, unit: int, rate: int) -> None:
        if not b64:
            return
        if self._suppress or 0 <= unit <= self._drop_le:
            return  # tail of a reply the patient has already cut off
        pcm = f32_b64_to_pcm16(b64)
        if not pcm:
            return
        now = time.monotonic()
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
            )
            if self._voice_on and now - self._t_last_voice < 0.3:
                self.stats["talk_over"] += 1
                self._note("talk_over")
        elif self._turn_last_audio:
            self._turn_gap_ms = max(self._turn_gap_ms, _ms(self._turn_last_audio, now))
        self._turn_last_audio = now
        self._turn_audio_ms += len(pcm) / 2 / rate * 1000.0
        if self._draining_since:
            self._draining_since = now
        self._out.append((pcm, rate))

    def _begin_turn(self, unit: int) -> None:
        if self._draining_since:
            if unit <= self._end_unit:
                return  # late audio of the turn that just ended
            self._finish_turn("done")
        if not self._turn_open:
            self._turn_open = True
            self._turn_t0 = time.monotonic()

    def _turn_over(self, unit: int, why: str) -> None:
        if self._suppress or self._turn_open:
            self._end_unit = unit
            self._t_turn_over = time.monotonic()
        if self._suppress:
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
        now = time.monotonic()
        if self._draining_since and now - self._draining_since > 1.2:
            self._finish_turn("done")
        if self._suppress and now - self._t_barge > self.yield_max_s:
            self.stats["yield_timeouts"] += 1
            self._note("yield_timeout", waited_ms=_ms(self._t_barge, now))
            self._suppress = False
            self._force_listen = False

    def _finish_turn(self, how: str) -> None:
        text = self._turn_text.strip()
        if text:
            self.said.append(text)
            del self.said[:-40]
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
        self._suppress = False
        self._force_listen = False
        self._turn_t0 = self._turn_first_audio = self._turn_last_audio = 0.0
        self._turn_text = ""
        self._turn_audio_ms = 0.0
        self._turn_gap_ms = self._turn_ttfa = self._turn_ttft = -1

    # ---- tools -------------------------------------------------------------------------------

    def _on_tool_call(self, ev: dict[str, Any], generation: int) -> None:
        call_id = str(ev.get("tool_call_id") or "")
        self.stats["tool_calls"] += 1
        if ev.get("error") or not isinstance(ev.get("call"), dict):
            # The engine has already told the model its call was malformed. Answering again would end the session.
            self.stats["tool_errors"] += 1
            self._note("tool_error", call_id=call_id, error=str(ev.get("error"))[:200], raw=str(ev.get("full_text"))[:300])
            return
        call = ev["call"]
        name = str(call.get("name") or "")
        speaking = self.generating
        self.stats["tool_while_speaking"] += int(speaking)
        self._note("tool_call", call_id=call_id, name=name, args=json.dumps(call.get("arguments"))[:300], while_speaking=int(speaking))
        task = asyncio.create_task(self._run_tool(call_id, name, call.get("arguments"), generation))
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_tasks.discard)

    async def _run_tool(self, call_id: str, name: str, args: Any, generation: int) -> None:
        t0 = time.monotonic()
        audio0 = self._turn_audio_ms
        try:
            result = await self.tools.run(name, args)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            result = json.dumps({"error": f"{type(exc).__name__}: {exc}"[:200]})
        if generation != self._generation:
            return  # belongs to a session that is gone
        ok = await self._send({"type": "input.tool_result", "tool_call_id": call_id, "content": result})
        took = _ms(t0, time.monotonic())
        self.stats["tool_ms"].append(took)
        self._note(
            "tool_result", call_id=call_id, name=name, ok=ok, ms=took, result=result[:300],
            spoke_meanwhile_ms=int(max(0.0, self._turn_audio_ms - audio0)),
        )  # fmt: skip

    # ---- playback ----------------------------------------------------------------------------

    async def pull_audio(self) -> list[tuple[bytes, int]]:
        out = list(self._out)
        self._out.clear()
        return out

    async def interrupt(self) -> None:
        """The patient is speaking over us: go silent now, and time how long the model takes to stop."""
        if not (self._turn_open or self._draining_since or self._out):
            return
        self._out.clear()
        if self._suppress:
            return
        self.stats["barges"] += 1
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
