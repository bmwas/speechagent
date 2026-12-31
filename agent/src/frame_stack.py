"""Several camera frames per second for MiniCPM-o 5.5.

The engine takes exactly one picture per one-second unit, so more than one
frame per second has to travel inside that picture. OpenBMB does the same: a
grid of sub-second frames, oldest first, left to right and top to bottom, with
black joints (``concat_images`` in minicpmo-utils).

    VIDEO_STACK=1   newest frame only (1 per second, what SophonV2 gets)
    VIDEO_STACK=4   2 x 2 grid, 4 per second
    VIDEO_STACK=9   3 x 3 grid, 9 per second

Cells are cropped to 4:3. That is not cosmetic: with a 16:9 picture the engine
cuts a 2 x 2 grid into three tall strips. At 4:3 its cuts land on the joints, so
at "high" detail every frame gets a full 64 vision tokens of its own.

"low" can have a sharp second now and then (``MC55_SHARP_EVERY``): the same grid at "high" detail. All of it at
"high" would fill the model's memory four times as fast.

``focus`` is the model looking closer: for a few seconds it gets one frame, or one part
of it, large and in full detail instead of the grid. Needed for anything written.
"""

from __future__ import annotations

import io
import time
from collections import deque
from dataclasses import dataclass

from PIL import Image

STACKS = (1, 4, 9)
LINE = 6
# (frames, detail) -> (cell width, cell height, slices the engine may cut)
_PLAN = {
    (1, "low"): (640, 480, 1),
    (1, "high"): (896, 672, 4),
    (4, "low"): (320, 240, 1),
    (4, "high"): (640, 480, 4),
    (9, "low"): (224, 168, 1),
    (9, "high"): (512, 384, 9),
}
# Parts of the view that can be enlarged: left, top, right, bottom as shares of the picture.
PARTS = {
    "all": (0.0, 0.0, 1.0, 1.0),
    "middle": (0.25, 0.25, 0.75, 0.75),
    "left": (0.0, 0.2, 0.6, 0.8),
    "right": (0.4, 0.2, 1.0, 0.8),
    "top": (0.2, 0.0, 0.8, 0.6),
    "bottom": (0.2, 0.4, 0.8, 1.0),
}


@dataclass(frozen=True)
class Picture:
    jpeg: bytes
    frames: int  # frames placed in the grid
    distinct: int  # how many of them were different camera frames
    age_ms: int  # age of the newest one; -1 for a blank picture
    slices: int = 1  # how many detailed parts the engine may cut it into
    size: tuple[int, int] = (640, 480)


def crop_4_3(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w * 3 > h * 4:
        nw = max(1, h * 4 // 3)
        x = (w - nw) // 2
        return img.crop((x, 0, x + nw, h))
    if w * 3 < h * 4:
        nh = max(1, w * 3 // 4)
        y = (h - nh) // 2
        return img.crop((0, y, w, y + nh))
    return img


def grid(images: list[Image.Image], cell: tuple[int, int]) -> Image.Image:
    n = len(images)
    if n not in STACKS:
        raise ValueError(f"cannot place {n} frames; use one of {STACKS}")
    side = {1: 1, 4: 2, 9: 3}[n]
    cw, ch = cell
    canvas = Image.new(
        "RGB", (side * cw + (side - 1) * LINE, side * ch + (side - 1) * LINE), (0, 0, 0)
    )
    for i, img in enumerate(images):
        row, col = divmod(i, side)
        canvas.paste(
            crop_4_3(img).resize((cw, ch), Image.BILINEAR), (col * (cw + LINE), row * (ch + LINE))
        )
    return canvas


def to_jpeg(img: Image.Image, quality: int = 88) -> bytes:
    out = io.BytesIO()
    img.save(out, "JPEG", quality=quality)
    return out.getvalue()


class FrameStacker:
    """Keeps the last moment of camera frames; builds one picture on request."""

    def __init__(self, stack: int = 4, detail: str = "low", hold_s: float = 3.0) -> None:
        if (stack, detail) not in _PLAN:
            raise ValueError(f"VIDEO_STACK must be one of {STACKS} and detail low or high")
        self.stack = stack
        self.detail = detail
        self.cell = _PLAN[(stack, detail)][:2]
        self.max_slices = _PLAN[(stack, detail)][2]
        self.hold_s = hold_s
        self._frames: deque[tuple[float, bytes, tuple[int, int], str]] = deque()
        self._blank: bytes | None = None
        self.offered = 0
        self._part = "all"
        self._focus_until = 0.0

    def focus(self, part: str, seconds: float = 4.0, now: float | None = None) -> None:
        """Enlarge one part of the view for the next few pictures."""
        self._part = part if part in PARTS else "all"
        self._focus_until = (time.monotonic() if now is None else now) + seconds

    def offer(self, raw: bytes, size: tuple[int, int], fmt: str = "RGB", now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self.offered += 1
        self._frames.append((now, raw, size, fmt))
        while len(self._frames) > 1 and (now - self._frames[0][0] > 1.3 or len(self._frames) > 45):
            self._frames.popleft()

    def fresh(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return bool(self._frames) and now - self._frames[-1][0] <= self.hold_s

    def fps(self, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        return sum(1 for f in self._frames if now - f[0] <= 1.0)

    def pick(self, now: float) -> list[tuple[float, bytes, tuple[int, int], str]]:
        """Frames nearest to evenly spaced moments of the last second, oldest first."""
        frames = list(self._frames)
        out = []
        for k in range(self.stack):
            want = now - 1.0 + (k + 1) / self.stack
            out.append(min(frames, key=lambda f: abs(f[0] - want)))
        return out

    def compose(self, now: float | None = None, sharp: bool = False) -> Picture:
        """Slow part (resize + JPEG): call it from a worker thread. ``sharp``: this one at high detail."""
        now = time.monotonic() if now is None else now
        if not self.fresh(now):
            if self._blank is None:
                self._blank = to_jpeg(Image.new("RGB", self.cell, (127, 127, 127)))
            return Picture(self._blank, 1, 0, -1, self.max_slices, self.cell)
        if now < self._focus_until:
            t, raw, size, fmt = self._frames[-1]
            img = _decode(raw, size, fmt)
            if self._part != "all":
                x0, y0, x1, y1 = PARTS[self._part]
                w, h = img.size
                img = img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
            cw, ch, slices = _PLAN[(1, "high")]
            return Picture(to_jpeg(crop_4_3(img).resize((cw, ch), Image.LANCZOS), 92), 1, 1, int((now - t) * 1000), slices, (cw, ch))
        chosen = self.pick(now)
        cache: dict[float, Image.Image] = {}
        images = []
        for t, raw, size, fmt in chosen:
            if t not in cache:
                cache[t] = _decode(raw, size, fmt)
            images.append(cache[t])
        cw, ch, slices = _PLAN[(self.stack, "high" if sharp else self.detail)]
        picture = grid(images, (cw, ch))
        age = int((now - chosen[-1][0]) * 1000)
        return Picture(to_jpeg(picture), self.stack, len(cache), age, slices, picture.size)

    def prompt_line(self) -> str:
        if self.stack == 1:
            return "Each second you see one picture from the patient's camera."
        side = 2 if self.stack == 4 else 3
        return (
            f"Each second you see one picture holding {self.stack} camera frames from that second, "
            f"in a {side} by {side} grid. Read them left to right, top to bottom: the first is the oldest "
            "and the last is the newest. It is one person moving over time, not several people. "
            "Never mention the grid."
        )


def _decode(raw: bytes, size: tuple[int, int], fmt: str) -> Image.Image:
    if fmt.upper() == "JPEG":
        return Image.open(io.BytesIO(raw)).convert("RGB")
    mode = "RGBA" if fmt.upper() in ("RGBA", "BGRA") else "RGB"
    img = Image.frombuffer(mode, size, raw, "raw", fmt.upper() if mode == "RGBA" else "RGB", 0, 1)
    return img.convert("RGB")
