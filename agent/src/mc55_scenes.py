"""The drawn patient of the scripted tests: what the model sees while it listens and talks.

A drawing, so that nothing here is a picture of anybody. It can raise a hand, nod, cry, hold
something up, leave, or be joined by a second person. ``python mc55_scenes.py DIR`` writes
every picture to a folder, to see what the model was shown.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 960, 720  # 4:3, as wide as the page's camera
SKIN, SHIRT, HAIR = (222, 178, 146), (62, 92, 138), (58, 40, 30)
INK = (30, 30, 34)
PAPER = "NOBODY\nBELIEVES\nME"
SHOWS = ("calm", "hand", "three", "cup", "paper", "label", "drawing", "tears", "joins", "nod", "room")


def _face(d: ImageDraw.ImageDraw, x: int, y: int, skin: tuple, hair: tuple, tears: bool = False, s: float = 1.0) -> None:
    def box(x0: float, y0: float, x1: float, y1: float) -> tuple[int, ...]:
        return tuple(int(v) for v in (x + x0 * s, y + y0 * s, x + x1 * s, y + y1 * s))

    d.rectangle(box(-36, 110, 36, 200), fill=skin)
    d.ellipse(box(-112, -132, 112, 132), fill=skin)
    d.pieslice(box(-124, -158, 124, 80), 180, 360, fill=hair)
    for side in (-1, 1):
        e = 42 * side
        d.ellipse(box(e - 16, -18, e + 16, 4), fill=(255, 255, 255))
        d.ellipse(box(e - 7, -15 + 4 * tears, e + 7, 1 + 4 * tears), fill=INK)
        lift = 14 if tears else 0  # brows drawn up in the middle
        d.line(box(e - 22, -38 + (lift if side < 0 else -lift) // 2 * -1, e + 22, -38 + (lift if side < 0 else -lift) // 2), fill=hair, width=int(7 * s))
        if tears:
            for k in (0, 1, 2):
                d.ellipse(box(e - 6, 12 + 26 * k, e + 6, 34 + 26 * k), fill=(90, 160, 235))
    if tears:
        d.arc(box(-34, 66, 34, 110), 180, 360, fill=(150, 70, 70), width=int(8 * s))
    else:
        d.line(box(-32, 72, 32, 72), fill=(150, 70, 70), width=int(8 * s))


def _hand(d: ImageDraw.ImageDraw, x: int, y: int, fingers: int) -> None:
    d.ellipse((x - 50, y - 50, x + 50, y + 62), fill=SKIN)
    tips = {5: (-40, -14, 12, 38), 3: (-26, 4, 34)}[fingers]
    for k in tips:
        d.line((x + k, y - 20, x + int(k * 1.35), y - 128), fill=SKIN, width=22)
        d.ellipse((x + int(k * 1.35) - 11, y - 139, x + int(k * 1.35) + 11, y - 117), fill=SKIN)
    if fingers == 5:
        d.line((x + 40, y + 10, x + 96, y - 34), fill=SKIN, width=24)
    else:  # thumb and little finger folded over the palm
        d.line((x - 36, y + 12, x + 18, y + 24), fill=(196, 150, 120), width=20)


def _arm(d: ImageDraw.ImageDraw, x: int, y: int) -> None:
    d.line((610, 560, x + 10, y + 150), fill=SHIRT, width=78)
    d.line((x + 10, y + 150, x, y + 40), fill=SKIN, width=50)


def _clock(d: ImageDraw.ImageDraw, x: int, y: int, r: int) -> None:
    """Ten past eleven as it is often drawn wrongly: one hand on the ten, one on the eleven."""
    font = ImageFont.load_default(26)
    d.ellipse((x - r, y - r, x + r, y + r), outline=INK, width=5)
    for n in range(1, 13):
        a = math.radians(n * 30 - 90)
        d.text((x + math.cos(a) * r * 0.82, y + math.sin(a) * r * 0.82), str(n), fill=INK, font=font, anchor="mm")
    for n, share in ((10, 0.6), (11, 0.62)):
        a = math.radians(n * 30 - 90)
        d.line((x, y, x + math.cos(a) * r * share, y + math.sin(a) * r * share), fill=INK, width=6)


def draw(what: str, nod: float = 0.0) -> Image.Image:
    img = Image.new("RGB", (W, H), (206, 212, 214))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 610, W, H), fill=(150, 128, 104))
    d.rectangle((700, 70, 890, 300), fill=(236, 240, 242), outline=(120, 120, 120), width=6)
    if what == "room":
        return img
    if what == "joins":
        d.rounded_rectangle((640, 430, 900, 760), 80, fill=(140, 60, 60))
        _face(d, 770, 300, (170, 122, 92), (20, 20, 22), s=0.9)
    d.rounded_rectangle((290, 450, 650, 790), 100, fill=SHIRT)
    _face(d, 470, 300 + int(26 * nod), SKIN, HAIR, tears=what == "tears")
    if what in ("hand", "three"):
        x, y = 770, 250
        _arm(d, x, y)
        _hand(d, x, y, 5 if what == "hand" else 3)
    elif what == "cup":
        _arm(d, 770, 330)
        d.arc((800, 230, 900, 340), 270, 90, fill=(180, 40, 40), width=20)
        d.rounded_rectangle((700, 200, 850, 370), 16, fill=(200, 50, 50))
        d.ellipse((700, 185, 850, 222), fill=(90, 50, 30), outline=(230, 90, 90), width=6)
        d.ellipse((735, 320, 815, 400), fill=SKIN)
    elif what == "paper":
        d.rectangle((250, 400, 700, 690), fill=(252, 252, 248), outline=(170, 170, 170), width=4)
        d.multiline_text((475, 545), PAPER, fill=INK, font=ImageFont.load_default(74), anchor="mm", align="center", spacing=14)
        for x in (250, 700):
            d.ellipse((x - 34, 520, x + 34, 600), fill=SKIN)
    elif what == "label":
        _arm(d, 770, 420)
        d.rectangle((690, 190, 850, 240), fill=(245, 245, 245), outline=(150, 150, 150), width=3)
        d.rounded_rectangle((680, 235, 860, 500), 18, fill=(226, 128, 40))
        d.rectangle((684, 290, 856, 440), fill=(255, 255, 255))
        for y, text, size in ((316, "SERTRALINE", 24), (350, "50 mg tablets", 22), (384, "Take one tablet", 18), (408, "every morning", 18)):
            d.text((770, y), text, fill=INK, font=ImageFont.load_default(size), anchor="mm")
        d.ellipse((730, 455, 810, 530), fill=SKIN)
    elif what == "drawing":
        d.rectangle((280, 370, 660, 710), fill=(252, 252, 248), outline=(170, 170, 170), width=4)
        _clock(d, 470, 540, 150)
        for x in (280, 660):
            d.ellipse((x - 34, 510, x + 34, 590), fill=SKIN)
    return img


class Person:
    """Shows one thing for a while, then the calm patient again."""

    def __init__(self, empty: bool = False) -> None:
        self.empty = empty
        self.what = "calm"
        self.t0 = self.t1 = 0.0
        self.pictures: dict[str, Image.Image] = {}

    def show(self, what: str, hold_s: float) -> float:
        if what not in SHOWS:
            raise ValueError(f"nothing to show called {what}")
        self._picture(what)  # drawn before its time starts
        self.what, self.t0 = what, time.monotonic()
        self.t1 = self.t0 + hold_s
        return self.t0

    def _picture(self, what: str, step: int = 0) -> Image.Image:
        key = f"{what}{step}"
        if key not in self.pictures:
            self.pictures[key] = draw("calm" if what == "nod" else what, step / 4)
        return self.pictures[key]

    def __call__(self, t: float) -> Image.Image:
        what = self.what if self.t0 <= t < self.t1 else "room" if self.empty else "calm"
        # A nod: head down and up again, one and a half times a second.
        return self._picture(what, round(4 * abs(math.sin(math.pi * 1.5 * (t - self.t0)))) if what == "nod" else 0)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    for name in SHOWS:
        draw("calm" if name == "nod" else name, 1.0 if name == "nod" else 0.0).save(out / f"{name}.png")
    print(f"{len(SHOWS)} pictures in {out}")
