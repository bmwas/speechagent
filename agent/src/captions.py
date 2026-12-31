"""The patient's words, for the tool chart and the visit memory.

MiniCPM-o hears sound and never writes down what it heard, so the first link of every chain
would be a bar without words. Whisper on the CPU (the ``captions`` container, the recogniser
msestream uses) writes each stretch down a moment later.

The model answers to the sound, never to these words, and nothing waits for them. It gets a few of
them back only when it looks something up, or in the summary of a long visit (``visit_memory.py``).
Without the container, or with MC55_CAPTIONS_URL empty, the chart shows that the patient spoke and
for how long, and only the model's own notes can be looked up.
"""

from __future__ import annotations

import asyncio
import io
import re
import time
import wave
from collections.abc import Callable
from typing import Any

import aiohttp
import numpy as np

from audio import MODEL_RATE

SECOND = MODEL_RATE * 2  # bytes
LEAD = int(0.3 * SECOND)  # kept from before the voice, so that the first sound is whole
QUIET = int(0.7 * SECOND)
LONG = 10 * SECOND  # a longer stretch goes out in parts, at the next short pause
LONGEST = 25 * SECOND
NOISE = re.compile(r"[\[(*][^\])*]*[\])*]|♪")  # [BLANK_AUDIO], (coughing), *sighs*


def as_wav(pcm: bytes) -> bytes:
    """Evened out in loudness and at least 1.2 s long: Whisper gives nothing for less than one second."""
    x = np.frombuffer(pcm, "<i2").astype(np.float32)
    top = float(np.abs(x).max()) if len(x) else 0.0
    if top > 300:
        x = x * (0.85 * 32767 / top)
    x = np.pad(x, (0, max(int(0.3 * MODEL_RATE), int(1.2 * MODEL_RATE) - len(x))))
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(MODEL_RATE)
        w.writeframes(x.astype("<i2").tobytes())
    return out.getvalue()


class Captions:
    def __init__(self, url: str, write: Callable[[int, str], None], note: Callable[..., None]) -> None:
        self.url = url.rstrip("/")
        self._write, self._note = write, note
        self._lead = bytearray()
        self._pcm = bytearray()
        self._n = 0  # the stretch on the chart these words belong to
        self._quiet = 0
        self._jobs: asyncio.Queue[tuple[int, bytes]] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._down = False
        self._open = 0  # stretches that are not written down yet

    @property
    def working(self) -> bool:
        return self._task is not None and not self._down

    @property
    def settled(self) -> bool:
        """Everything the patient has said so far is written down, so what they did not say is known too."""
        return not self._n and not self._open

    def start(self) -> None:
        if self.url and self._task is None:
            self._task = asyncio.create_task(self._work())

    def feed(self, pcm: bytes, n: int) -> None:
        """Every piece of the microphone; ``n`` is the stretch of voice it belongs to, 0 for a pause."""
        if self._task is None:
            return
        if n and n != self._n:
            self._send()
            self._n, self._pcm, self._quiet = n, self._lead[:], 0
        if not self._n:
            self._lead += pcm
            del self._lead[:-LEAD]
            return
        self._pcm += pcm
        self._quiet = 0 if n else self._quiet + len(pcm)
        if self._quiet >= QUIET:
            self._send()
            self._n = 0
        elif len(self._pcm) >= LONGEST or (len(self._pcm) >= LONG and self._quiet >= QUIET // 3):
            self._send()

    def _send(self) -> None:
        if self._n and len(self._pcm) - self._quiet > SECOND // 8:
            self._jobs.put_nowait((self._n, bytes(self._pcm)))
            self._open += 1
        self._lead = self._pcm[-LEAD:] if self._quiet >= LEAD else bytearray()
        self._pcm = bytearray()

    async def _work(self) -> None:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20, connect=1), trust_env=False) as http:
            while True:
                n, pcm = await self._jobs.get()
                try:
                    if self._jobs.qsize() < 6:  # far behind: the newest words matter more
                        self._write(n, await self._ask(http, pcm))
                    else:
                        self._write(n, "")
                finally:
                    self._open -= 1
                    self._jobs.task_done()

    async def _ask(self, http: aiohttp.ClientSession, pcm: bytes) -> str:
        form = aiohttp.FormData()
        form.add_field("file", as_wav(pcm), filename="clip.wav", content_type="audio/wav")
        for key, value in (("temperature", "0.0"), ("response_format", "json"), ("language", "en"), ("suppress_nst", "true")):
            form.add_field(key, value)
        t0 = time.monotonic()
        try:
            async with http.post(f"{self.url}/inference", data=form) as r:
                r.raise_for_status()
                got: Any = await r.json(content_type=None)
            text = " ".join(NOISE.sub(" ", str(got.get("text") or "")).split())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._down:  # said once, not for every sentence
                self._note("captions_down", error=f"{type(exc).__name__} {exc}"[:200], url=self.url)
            self._down = True
            return ""
        self._down = False
        self._note("caption", ms=int((time.monotonic() - t0) * 1000), seconds=round(len(pcm) / SECOND, 1), chars=len(text))
        return text

    async def close(self) -> None:
        """The last words are worth a short wait, no more."""
        task, self._task = self._task, None
        if task is None:
            return
        self._send()
        try:
            if not self._down:
                await asyncio.wait_for(self._jobs.join(), 3.0)
        except asyncio.TimeoutError:
            pass
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
