"""Runs llama-omni-server and owns the two things it can only take at start: voice and mode.

    GET  /health            {"ready": bool, "phase": ..., "voice": ..., "mode": ..., "vram_mb": ...}
    POST /config            {"voice": "prentiss", "mode": "tools" | "plain"}   restarts only if something changed

The agent talks to the engine's own websocket on ENGINE_PORT; nothing sits between them.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

import prepare

ROOT = prepare.ROOT
ENGINE = os.environ.get("MC55_ENGINE_BIN", "/opt/lco/bin/llama-omni-server")
CONTROL_PORT = int(os.environ.get("MC55_CONTROL_PORT", "22455"))
ENGINE_PORT = int(os.environ.get("MC55_ENGINE_PORT", "22456"))
RUN = Path(os.environ.get("MC55_RUN", "/run/mc55"))
STATE = ROOT / "state.json"
LOG_DIR = ROOT / "logs"
MODES = ("tools", "plain")
BUNDLED = "bundled"
LOAD_TIMEOUT_S = float(os.environ.get("MC55_LOAD_TIMEOUT_S", "900"))


def log(event: str, **fields: object) -> None:
    # Promtail only labels events that start with SA_TRACE (same as the agent).
    # Load / ready / down cadence only — not per-frame — so flush is fine.
    print(
        "SA_TRACE "
        + json.dumps(
            {"ts": time.time(), "agent": "mc55-engine", "event": event, **fields},
            default=str,
            separators=(",", ":"),
        ),
        flush=True,
    )


def engine_env(ctx: int, voice_ref: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    high = ctx - 4096
    env.update(
        OMNI_TTS_RETRY_FIRST="1",
        OMNI_O5_EAGER_PCM="1",
        OMNI_O5_AUDIO_GRACE_MS="120",
        OMNI_O5_REQUIRE_PROMPT_CACHE="1",
        OMNI_SLICE_CAP="9",  # default 1 silently ignores max_slice_nums
        # Keep the whole visit word for word while it fits, then drop the oldest seconds but keep
        # what the model itself said. Defaults would start forgetting much sooner.
        OMNI_O5_WINDOW_MODE="kv_surgery",
        OMNI_O5_CONTEXT_MAX_TOKENS=str(high),
        OMNI_O5_CONTEXT_LOW_TOKENS=str(max(2048, high - ctx // 8)),
        OMNI_O5_TEXT_SINK="1024",
        OMNI_O5_TEXT_WINDOW="3072",
        OMNI_SW_HIGH=str(high),
    )
    env.pop("OMNI_O5_DEFAULT_REF_AUDIO", None)
    if voice_ref is not None:
        env["OMNI_O5_DEFAULT_REF_AUDIO"] = str(voice_ref)
    return env


def build_view(model: Path, voice: str) -> tuple[Path, Path | None]:
    """A folder of links, so choosing a voice never touches the downloaded files."""
    gguf = ROOT / "gguf"
    view = RUN / "view"
    shutil.rmtree(view, ignore_errors=True)
    (view / "token2wav-gguf").mkdir(parents=True)
    (view / model.name).symlink_to(model)
    for part in ("audio", "vision", "tts"):
        (view / part).symlink_to(gguf / part)
    for f in (gguf / "token2wav-gguf").glob("*.gguf"):
        (view / "token2wav-gguf" / f.name).symlink_to(f)
    if voice == BUNDLED:
        return view / model.name, None
    cache = view / "token2wav-gguf" / "prompt_cache.gguf"
    cache.unlink(missing_ok=True)
    cache.symlink_to(ROOT / "voices" / voice / "prompt_cache.gguf")
    return view / model.name, ROOT / "voices" / voice / "ref.wav"


def voice_ready(voice: str) -> bool:
    return voice == BUNDLED or (
        voice.replace("_", "").replace("-", "").isalnum()
        and (ROOT / "voices" / voice / "prompt_cache.gguf").is_file()
        and (ROOT / "voices" / voice / "ref.wav").is_file()
    )


class Supervisor:
    def __init__(self) -> None:
        saved: dict[str, str] = {}
        try:
            saved = json.loads(STATE.read_text())
        except (OSError, ValueError):
            pass
        self.quant = os.environ.get("MC55_QUANT", "Q4_K_M")
        self.ctx = int(os.environ.get("MC55_CTX", "131072"))
        self.voice = saved.get("voice") or os.environ.get("MC55_VOICE", "prentiss")
        self.mode = saved.get("mode") or os.environ.get("MC55_MODE", "tools")
        if self.mode not in MODES:
            self.mode = "tools"
        if not voice_ready(self.voice):
            log("mc55.engine.voice_missing", voice=self.voice, using=BUNDLED)
            self.voice = BUNDLED
        self.phase = "starting"
        self.detail = ""
        self.proc: asyncio.subprocess.Process | None = None
        self.changed = asyncio.Event()
        self.stopping = False
        self.vram = {"used_mb": -1, "peak_mb": -1, "total_mb": -1}
        self.load_s = -1.0
        self.restarts = 0

    def snapshot(self) -> dict[str, object]:
        return {
            "ok": True,
            "ready": self.phase == "ready",
            "phase": self.phase,
            "detail": self.detail[-400:],
            "voice": self.voice,
            "mode": self.mode,
            "quant": self.quant,
            "ctx": self.ctx,
            "vram_mb": self.vram,
            "load_s": self.load_s,
            "restarts": self.restarts,
        }

    # ---- one engine lifetime ---------------------------------------------------------------

    async def stop_engine(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), 20)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()

    def _tail(self, n: int = 25) -> str:
        try:
            return "\n".join((LOG_DIR / "engine.log").read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    async def start_engine(self, http: ClientSession) -> None:
        model = prepare.model_file(self.quant)
        if model is None:
            raise RuntimeError(f"{self.quant} is not prepared. Run scripts/mc55.sh setup")
        path, ref = build_view(model, self.voice)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        if (LOG_DIR / "engine.log").exists():
            (LOG_DIR / "engine.log").replace(LOG_DIR / "engine.previous.log")
        out = open(LOG_DIR / "engine.log", "wb")
        t0 = time.monotonic()
        try:
            self.proc = await asyncio.create_subprocess_exec(
                ENGINE, "-m", str(path), "-ngl", "99", "-c", str(self.ctx), "-b", "2048", "-ub", "512",
                "-t", os.environ.get("MC55_THREADS", "8"), "--host", "0.0.0.0", "--port", str(ENGINE_PORT),
                stdout=out, stderr=asyncio.subprocess.STDOUT, env=engine_env(self.ctx, ref), cwd=str(RUN),
            )  # fmt: skip
        finally:
            out.close()
        base = f"http://127.0.0.1:{ENGINE_PORT}"
        await self._until_http(http, base + "/health", 300)
        # /health answers before any weights are loaded. This call loads them, in the mode sessions
        # will use: a session in the other mode would silently reload the whole model.
        body = {
            "media_type": 2, "duplex_mode": True, "use_tts": True,
            "fc_mode": self.mode == "tools", "output_dir": str(RUN / "output"),
        }  # fmt: skip
        call = asyncio.create_task(self._post(http, base + "/v1/stream/omni_init", body))
        gone = asyncio.create_task(self.proc.wait())
        change = asyncio.create_task(self.changed.wait())
        done, _ = await asyncio.wait({call, gone, change}, timeout=LOAD_TIMEOUT_S, return_when=asyncio.FIRST_COMPLETED)
        for task in (call, gone, change):
            if task not in done:
                task.cancel()
        if change in done:
            return
        if call not in done:
            raise RuntimeError("the engine stopped while loading the model" if gone in done else "loading timed out")
        reply = call.result()
        if not reply.get("success"):
            raise RuntimeError(f"the model did not load: {json.dumps(reply)[:300]}")
        self.load_s = round(time.monotonic() - t0, 1)
        await self._read_vram()
        self.phase, self.detail = "ready", ""
        log(
            "mc55.engine.ready",
            voice=self.voice,
            mode=self.mode,
            quant=self.quant,
            ctx=self.ctx,
            load_s=self.load_s,
            vram_mb=self.vram.get("used_mb", -1),
            **self.vram,
        )

    async def _until_http(self, http: ClientSession, url: str, limit_s: float) -> None:
        end = time.monotonic() + limit_s
        while time.monotonic() < end and not self.changed.is_set():
            if self.proc is None or self.proc.returncode is not None:
                raise RuntimeError("the engine exited at start")
            try:
                async with http.get(url, timeout=ClientTimeout(total=3)) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            await asyncio.sleep(0.5)
        if not self.changed.is_set():
            raise RuntimeError("the engine did not answer /health")

    async def _post(self, http: ClientSession, url: str, body: dict) -> dict:
        async with http.post(url, json=body, timeout=ClientTimeout(total=LOAD_TIMEOUT_S)) as r:
            text = await r.text()
        try:
            return json.loads(text)
        except ValueError:
            return {"error": text[:300]}

    async def _read_vram(self) -> None:
        try:
            p = await asyncio.create_subprocess_exec(
                "nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )  # fmt: skip
            raw, _ = await asyncio.wait_for(p.communicate(), 10)
            used, total = (int(x) for x in raw.decode().splitlines()[0].split(","))
            self.vram = {"used_mb": used, "total_mb": total, "peak_mb": max(used, self.vram["peak_mb"])}
        except Exception:
            pass

    # ---- forever ---------------------------------------------------------------------------

    async def run(self) -> None:
        failures = 0
        async with ClientSession(trust_env=False) as http:
            while not self.stopping:
                self.changed.clear()
                self.phase, self.detail = "loading", f"voice {self.voice}, {self.mode} mode"
                log("mc55.engine.loading", voice=self.voice, mode=self.mode, quant=self.quant, ctx=self.ctx)
                started = time.monotonic()
                why = ""
                try:
                    await self.start_engine(http)
                    if self.phase == "ready":
                        why = await self._watch(http)
                except Exception as exc:
                    why = str(exc) or type(exc).__name__
                if self.phase == "ready" and not self.changed.is_set():
                    self.phase = "restarting"
                await self.stop_engine()
                if self.stopping:
                    return
                if self.changed.is_set():
                    failures = 0
                    continue
                self.restarts += 1
                failures = 1 if time.monotonic() - started > 600 else failures + 1
                log("mc55.engine.down", why=why[:300], failures=failures)
                print(self._tail(), file=sys.stderr, flush=True)
                self.detail = why
                if failures >= 4:
                    self.phase = "failed"
                    log("mc55.engine.failed", why=why[:300], hint="see models/minicpm55/logs/engine.log")
                    await self.changed.wait()  # a config change is the way to try again
                    failures = 0
                    continue
                self.phase = "restarting"
                try:
                    await asyncio.wait_for(self.changed.wait(), 5 * failures)
                except asyncio.TimeoutError:
                    pass

    async def _watch(self, http: ClientSession) -> str:
        stalled = 0
        while not self.changed.is_set() and not self.stopping:
            if self.proc is None or self.proc.returncode is not None:
                return f"engine exited with code {self.proc.returncode if self.proc else '?'}"
            await self._read_vram()
            try:
                async with http.get(f"http://127.0.0.1:{ENGINE_PORT}/live", timeout=ClientTimeout(total=5)) as r:
                    stalled = stalled + 1 if r.status == 503 else 0
            except Exception:
                stalled += 1
            if stalled >= 3:
                return "engine stopped answering"
            waits = [asyncio.create_task(self.changed.wait()), asyncio.create_task(self.proc.wait())]
            await asyncio.wait(waits, timeout=5, return_when=asyncio.FIRST_COMPLETED)
            for w in waits:
                w.cancel()
        return ""

    def configure(self, want: dict) -> tuple[int, dict[str, object]]:
        voice = str(want.get("voice") or self.voice).strip().lower()
        mode = str(want.get("mode") or self.mode).strip().lower()
        if mode not in MODES:
            return 400, {"ok": False, "error": f"mode must be one of {MODES}"}
        if not voice_ready(voice):
            return 400, {"ok": False, "error": f"voice '{voice}' is not prepared"}
        if (voice, mode) != (self.voice, self.mode) or self.phase == "failed":
            self.voice, self.mode = voice, mode
            self.phase, self.detail = "loading", f"voice {voice}, {mode} mode"
            try:
                STATE.write_text(json.dumps({"voice": voice, "mode": mode}))
            except OSError as exc:
                log("mc55.engine.state_not_saved", error=str(exc))
            self.changed.set()
        return 200, self.snapshot()


async def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    sup = Supervisor()

    async def health(_: web.Request) -> web.Response:
        return web.json_response(sup.snapshot())

    async def config(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "send a JSON object"}, status=400)
        status, reply = sup.configure(body)
        return web.json_response(reply, status=status)

    app = web.Application()
    app.add_routes([web.get("/health", health), web.post("/config", config)])
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", CONTROL_PORT).start()

    task = asyncio.create_task(sup.run())

    def stop() -> None:
        sup.stopping = True
        sup.changed.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop)
    await task
    await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
