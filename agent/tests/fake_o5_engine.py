"""A stand-in for llama-omni-server, as strict as the real one about what it accepts.

Rules copied from llama.cpp-omni 0f7114f0 (tools/server/ws_handler.cpp, protocol.cpp): what closes a
session, which fields tools mode rejects, event names and order. The "brain" is a toy: it answers after
the patient falls quiet and stops when they talk over it. Runs as a program with the real one's flags too.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from PIL import Image

LEGACY = (
    "system_prompt", "instructions", "tools", "ref_audio_path", "ref_audio_base64",
    "prompt_wav_path", "tts_ref", "tts_ref_audio", "tts_ref_audio_path",
)  # fmt: skip


class FakeEngine:
    def __init__(self, *, turn_units: int = 4, unit_s: float = 0.02, audio_lag_s: float = 0.05) -> None:
        self.turn_units = turn_units
        self.unit_s = unit_s
        self.audio_lag_s = audio_lag_s
        self.loaded_fc: bool | None = None
        self.active = False
        self.inits: list[dict] = []
        self.units: list[dict] = []
        self.results: list[dict] = []
        self.injected: list[str] = []
        self.closed: list[str] = []
        self.call_on_speech: list[dict] = []  # popped one per answered utterance
        self.script = None  # one call a unit: what it heard in, what it says, thinks and calls out
        self.bad_call = False
        self.obeys = True  # False: an engine built before hold.patch
        self.memory = 0  # moments at which it drops its oldest part; 0: never
        self.stubborn = 0  # units it keeps talking after being interrupted
        self.kill_at = -1  # drop the socket at this unit
        self.close_at: tuple[int, str] | None = None
        self.reloads = 0
        self.app = web.Application(client_max_size=2**26)
        self.app.add_routes([
            web.get("/health", self._ok), web.get("/live", self._ok),
            web.post("/v1/stream/omni_init", self._init), web.get("/backend", self._ws),
        ])  # fmt: skip

    async def _ok(self, _: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def _init(self, req: web.Request) -> web.Response:
        body = await req.json()
        if "media_type" not in body and "msg_type" not in body:
            return web.json_response({"error": "media_type"}, status=400)
        self.loaded_fc = bool(body.get("fc_mode"))
        return web.json_response({"success": True})

    async def _ws(self, req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=2**26)
        await ws.prepare(req)
        lock = asyncio.Lock()
        done = False

        async def send(ev: dict) -> None:
            async with lock:
                if not done and not ws.closed:
                    await ws.send_str(json.dumps(ev))

        async def fail(reason: str, **extra: object) -> web.WebSocketResponse:
            nonlocal done
            self.closed.append(reason)
            await send({"type": "session.closed", "session_id": "s", "reason": reason, **extra})
            done = True
            await ws.close()
            return ws

        first = await ws.receive()
        if first.type != WSMsgType.TEXT:
            return ws
        msg = json.loads(first.data)
        if self.active:
            return await fail("session_limit_reached")
        p = msg.get("payload")
        if msg.get("type") != "session.init" or not isinstance(p, dict) or p.get("mode") != "full_duplex":
            return await fail("invalid_init")
        fc = p.get("fc_duplex") is True
        if fc:
            bad = [k for k in LEGACY if k in p]
            if bad:
                return await fail("invalid_init", diagnostic={"message": f"FC session.init rejects legacy field: {bad[0]}"})
            for seg in p["system"]["segments"]:
                if seg["kind"] not in ("text", "audio"):
                    return await fail("system_content_error")
        self.inits.append(p)
        if self.loaded_fc is not None and self.loaded_fc != fc:
            self.reloads += 1  # the real one would spend a minute reloading here
        self.active = True
        mode = p.get("input_mode") or "audio"
        tasks: set[asyncio.Task] = set()
        try:
            await send({"type": "session.created", "session_id": "sess_fake", "mode": "full_duplex", "metrics": {}})
            unit = -1
            heard = False
            left = 0
            stubborn = 0
            calls: dict[str, bool] = {}
            pending: list[str] = []
            kv = 300
            policy = (p.get("config") or {}).get("unit_policy") or {}
            budget = [int((policy.get(f"non_spoken_budgets_while_{k}") or [d])[0]) for k, d in (("listening", 45), ("speaking", 25))]
            track: list[dict] = []  # thoughts and calls still being written, a few tokens a second
            news: list[dict] = []  # tool events for the next unit
            messages: list[str] = []  # private messages and results the script has not seen yet
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    break
                ev = json.loads(m.data)
                kind = ev.get("type")
                if kind == "session.close":
                    return await fail("client_closed")
                if kind in ("input.tool_result", "input.standalone_event") and fc:
                    if kind == "input.standalone_event":
                        self.injected.append(ev["content"])
                        messages.append(ev["content"])
                        pending.append("event")
                        continue
                    if calls.get(ev.get("tool_call_id"), True):
                        return await fail("tool_result_error")
                    calls[ev["tool_call_id"]] = True
                    self.results.append(ev)
                    messages.append(ev["content"])
                    news.append({"type": "tool_result", "tool_call_id": ev["tool_call_id"]})
                    pending.append("result")
                    continue
                if kind != "input.append":
                    return await fail("unexpected_message_type")
                body = ev["input"]
                if not body.get("audio_base64"):
                    return await fail("missing_audio")
                audio = np.frombuffer(base64.b64decode(body["audio_base64"]), "<f4")
                frames = body.get("video_frames") or []
                if fc and ((mode == "omni" and len(frames) != 1) or (mode == "audio" and frames)):
                    return await fail("input_mode_error")
                size = Image.open(io.BytesIO(base64.b64decode(frames[0]))).size if frames else None
                unit += 1
                loud = float(np.sqrt(np.mean(audio**2))) > 0.01
                self.units.append({
                    "n": len(audio), "loud": loud, "size": size, "force_listen": body.get("force_listen", False),
                    "slices": body.get("max_slice_nums"), "id": body["input_id"],
                })  # fmt: skip
                if unit == self.kill_at:
                    self.kill_at = -1
                    ws._req.transport.abort()  # noqa: SLF001 - a crash, not a polite close
                    return ws
                if self.close_at and unit == self.close_at[0]:
                    reason, self.close_at = self.close_at[1], None
                    return await fail(reason)
                await asyncio.sleep(self.unit_s)
                kv += 95
                if self.memory and kv > self.memory:
                    kv -= self.memory // 4  # its memory is full: the oldest part goes

                todo: list[dict] = []
                text = None
                held = fc and self.obeys and bool(body.get("force_listen"))
                if held and not self.script:
                    heard = heard or loud or stubborn > 0
                    left = -1 if left else 0  # it listens, and a turn that was open is closed without a word
                elif self.script:
                    act = self.script({"unit": unit, "loud": loud, "messages": messages[:], "writing": len(track)}) or {}
                    messages.clear()
                    pending.clear()
                    todo = [{"think": act["think"]}] if act.get("think") else []
                    todo += [{"call": c} for c in act.get("calls") or []]
                    text = act.get("say") or ""
                    left = (1 if act.get("end") else 2) if text else 0
                elif left and loud:
                    if stubborn > 0:
                        stubborn -= 1
                    else:
                        left = -1  # yields: speaks nothing more, closes the turn in this unit
                        heard = True
                elif left > 0:
                    left -= 1
                elif loud:
                    heard = True
                elif heard or pending:
                    if heard and self.call_on_speech:
                        todo = [{"think": "I should look that up."}, {"call": self.call_on_speech.pop(0)}]
                    heard = False
                    pending.clear()
                    left = self.turn_units
                    stubborn = self.stubborn
                speaking = left > 0
                ending = left == 1 or left == -1
                if left == -1:
                    left = 0
                text = ("word " if speaking else "") if text is None else text
                ref = {"unit_index": unit, "input_id": body["input_id"]}
                if speaking:
                    pcm = (0.2 * np.sin(np.arange(24000) * 2 * np.pi * 220 / 24000)).astype("<f4").tobytes()
                    b64 = base64.b64encode(pcm).decode()
                    out = (
                        {"type": "response.spoken.delta", "unit_index": unit, "audio": b64, "sample_rate": 24000}
                        if fc else {"type": "response.output.delta", "kind": "audio", "audio": b64, "metrics": {}, **ref}
                    )  # fmt: skip

                    async def late(out: dict = out) -> None:
                        await asyncio.sleep(self.audio_lag_s)
                        await send(out)

                    t = asyncio.create_task(late())
                    tasks.add(t)
                    t.add_done_callback(tasks.discard)
                if fc:
                    await send({"type": "response.unit.started", **ref, "tool_events": news[:], "standalone_events": []})
                    news.clear()
                    if text:
                        await send({"type": "response.spoken.delta", "unit_index": unit, "steps": [{"kind": "text", "text": text}]})
                    reason = "turn_eos" if ending else "slot_eos" if speaking else "listen"
                    await send({"type": "response.spoken.end", "unit_index": unit, "reason": reason})
                    for item in todo:
                        if "call" in item:
                            c = item["call"]
                            fields = "".join(f'<param name="{k}">{v}</param>' for k, v in (c.get("arguments") or {}).items())
                            item.update(kind="tool_call", text=f'<function name="{c["name"]}">{fields}</function>')
                            item["id"] = {"tool_call_id": f"fc_call_{len(calls):06d}"}
                            calls[item["id"]["tool_call_id"]] = True  # not answerable before it is written
                        else:
                            item.update(kind="think", text=item["think"], id={})
                        item["at"] = 0
                        track.append(item)
                    room = budget[int(speaking)] * 4  # about four letters a token
                    while track and room > 0:
                        item = track[0]
                        head = {"unit_index": unit, **item["id"]}
                        if item["at"] == 0:
                            await send({"type": f"response.{item['kind']}.begin", **head})
                        piece = item["text"][item["at"] : item["at"] + room]
                        item["at"] += len(piece)
                        room -= len(piece)
                        await send({"type": f"response.{item['kind']}.delta", "steps": [{"kind": "text", "text": piece}], **head})
                        if item["at"] < len(item["text"]):
                            break
                        track.pop(0)
                        if item["kind"] == "think":
                            await send({"type": "response.think.end", "full_text": item["text"], **head})
                            continue
                        done_ev = {"type": "response.tool_call.done", "full_text": item["text"], **head}
                        if self.bad_call:
                            done_ev["error"] = "unparseable"  # already answered by the engine with its own error
                        else:
                            calls[head["tool_call_id"]] = False
                            done_ev["call"] = item["call"]
                        news.append({"type": "tool_started", "tool_call_id": head["tool_call_id"]})
                        await send(done_ev)
                    await send({"type": "response.non_spoken.end", "unit_index": unit, "reason": "budget_reached" if track else "no_action"})
                    await send({"type": "response.unit.committed", "unit_index": unit, "resume": {}})
                    await send({"type": "response.unit.metrics", **ref, "kv_cache_length": kv, "vision_slices": len(frames)})
                else:
                    metrics = {"kv_cache_length": kv}
                    if text:
                        await send({"type": "response.output.delta", "kind": "text", "text": text, "metrics": metrics, **ref})
                        await send({"type": "response.done", "text": text, "reason": "turn_end", "metrics": metrics, **ref})
                    elif not ending:
                        await send({"type": "response.output.delta", "kind": "listen", "metrics": metrics, **ref})
                    # a unit that only closes a turn is silent in plain mode, exactly like the real engine
                if left == 1 and speaking and ending:
                    left = 0
        finally:
            self.active = False
            for t in tasks:
                t.cancel()
        return ws


async def serve(engine: FakeEngine, port: int = 0) -> tuple[web.AppRunner, int]:
    runner = web.AppRunner(engine.app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", port)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1]  # noqa: SLF001


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", required=True)
    ap.add_argument("--port", type=int, required=True)
    args, _ = ap.parse_known_args()
    folder = Path(args.m).parent
    for need in ("vision", "audio", "tts", "token2wav-gguf/prompt_cache.gguf"):
        if not (folder / need).exists():
            sys.exit(f"missing required model file ({need})")

    async def run() -> None:
        engine = FakeEngine(unit_s=0.25, audio_lag_s=0.2, turn_units=8)
        engine.call_on_speech = [{"name": "get_time", "arguments": {"city": "Nairobi"}}] * 99
        await serve(engine, args.port)
        await asyncio.Event().wait()

    asyncio.run(run())


if __name__ == "__main__":
    main()
