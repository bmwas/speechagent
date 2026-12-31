"""What was said in a visit, kept outside the model, for as long as the visit lasts.

MiniCPM-o 5.5 remembers by itself until its own memory is full. Then the engine drops the oldest
eighth: the patient's voice and face of those minutes are gone. It keeps the instructions and part
of what the model itself said and noted. This file keeps the whole visit, and gives it back twice:

    looked up   ``recall_visit_moments`` searches the notes, the patient's words and the question
                each of them answered (``search``)
    unasked     every few minutes, and after a dropped line, a short private summary goes in
                (``summary``, sent by ``minicpm55.py``)

The patient's words come from the recogniser beside the model (``captions.py``) and can be misheard,
so they are marked as such, and the model's own notes come first. No model runs here and nothing
waits: a search is a few milliseconds. Everything is in memory and gone when the visit ends.

``Gauge`` says how full the model's own memory is. The number the engine reports counts moments, and a
picture is one moment however many slots it fills, so that number alone is far too low.
"""

from __future__ import annotations

import math
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

BUDGET = 2400  # letters of a summary, about 600 tokens
STORY = 8  # words: a shorter answer is not worth a line of its own in the summary
SUMMARY = (
    "Private summary of this visit so far, for you alone. It is not from the patient. Do not reply to it and never "
    "mention it: go on with the conversation as it is now. Your own memory of the first part of a long visit fades, "
    "so do not ask again for what is written here. "
)
LOOK_UP = "Whatever else was said can be looked up with recall_visit_moments."
_STOP = frozenset(
    "a about after again all also am an and any are as ask asked at be been before but by can did do does doing done earlier "
    "ever for from get got had has have he her him his how i if in is it its just like me mention mentioned more my no not now "
    "of off on one or our out over patient really said say she so some tell than that the their them then there they thing "
    "things this those to told too up us very visit was we were what when where which who why will with would yes you your".split()
)


def words(text: str) -> list[str]:
    """The words that carry the meaning, without their endings."""
    out = []
    for w in re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", text.lower()):
        w = w.split("'")[0]
        if w in _STOP or (len(w) < 3 and not w.isdigit()):
            continue
        for end in ("ing", "ed", "es", "s"):
            if w.endswith(end) and not w.endswith("ss") and len(w) - len(end) >= 3:
                w = w[: -len(end)]
                break
        out.append(w)
    return out


def _same(a: str, b: str) -> bool:
    short, long = sorted((a, b), key=len)
    return a == b or (len(short) >= 4 and long.startswith(short))


def clip(text: str, room: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= room else text[: room - 3].rsplit(" ", 1)[0] + "..."


def spread(items: list, room: int, size: Callable) -> list:
    """As many as fit, taken evenly from the whole visit rather than from one end."""
    for keep in range(len(items), 0, -1):
        some = [items[i * len(items) // keep] for i in range(keep)]
        if sum(size(x) for x in some) <= room:
            return some
    return []


@dataclass
class Entry:
    at: float  # seconds into the visit
    kind: str  # note, alert, heard
    text: str
    asked: str = ""  # what the interviewer had just said


class VisitMemory:
    def __init__(self) -> None:
        t0 = time.monotonic()
        self.clock: Callable[[], float] = lambda: time.monotonic() - t0
        self.entries: list[Entry] = []
        self.said: list[tuple[float, str]] = []  # the interviewer's own words
        self.topics: list[str] = []  # what it marked with ask_item
        self.rev = 0

    # ---- written down as the visit goes ------------------------------------------------------------

    def spoke(self, text: str, at: float | None = None) -> None:
        self.said.append((self.clock() if at is None else at, " ".join(text.split())))

    def heard(self, text: str, at: float | None = None) -> None:
        """The patient's words. They arrive a moment later than they were said, so ``at`` says when that was."""
        text = " ".join(text.split())
        if not text:
            return
        at = self.clock() if at is None else at
        self._add(Entry(at, "heard", text, next((s for t, s in reversed(self.said) if t <= at), "")))

    def note(self, text: str) -> None:
        self._add(Entry(self.clock(), "note", " ".join(text.split())))

    def alert(self, text: str) -> None:
        self._add(Entry(self.clock(), "alert", " ".join(text.split())))

    def topic(self, name: str) -> None:
        if name and name not in self.topics:
            self.topics.append(name)
            self.rev += 1

    def _add(self, e: Entry) -> None:
        if e.text:
            self.entries.append(e)
            self.rev += 1

    # ---- looked up ---------------------------------------------------------------------------------

    def search(self, query: str, most: int = 3) -> list[Entry]:
        """The entries that fit best, in the order in which they were said. Rare words count for more."""
        want = list(dict.fromkeys(words(query)))
        rows = [(e, words(e.text), words(e.asked)) for e in self.entries]
        found: list[tuple[float, Entry]] = []
        rarity = {}
        for w in want:
            seen = sum(any(_same(w, x) for x in text + asked) for _, text, asked in rows)
            rarity[w] = math.log(1 + len(rows) / seen) if seen else 0.0
        for e, text, asked in rows:
            score = 0.0
            for w in want:
                if any(_same(w, x) for x in text):
                    score += rarity[w]
                elif any(_same(w, x) for x in asked):  # "No, never." answers a question that had the word
                    score += rarity[w] * 0.6
            if score:
                found.append((score * (1.2 if e.kind != "heard" else 1.0), e))
        if not found:
            return []
        top = max(s for s, _ in found)
        best = sorted((x for x in found if x[0] >= top * 0.5), key=lambda x: (-x[0], -x[1].at))[:most]
        return sorted((e for _, e in best), key=lambda e: e.at)

    def lookup(self, query: str) -> tuple[bool, str]:
        """For the model: was it found, and what to know."""
        hits = self.search(query)
        if hits:
            return True, " ".join(self._line(e) for e in hits)
        text = "There is no record of that."
        kept = spread(self._notes(), 500, lambda e: len(e.text) + 2)
        if kept:  # it may only have been put in other words
            text += " What you did note: " + "; ".join(e.text for e in kept) + ". If it is not among these, you"
        else:
            text += " You"
        return False, text + " do not know what they said about it."

    def _line(self, e: Entry) -> str:
        when = f"In minute {int(e.at // 60) + 1}"
        if e.kind != "heard":
            return f"{when} you noted: {clip(e.text, 160).rstrip('.')}."
        asked = f', after you said "{clip(e.asked, 80)}"' if e.asked else ""
        return f'{when}{asked}, they said: "{clip(e.text, 170)}" (a machine wrote this down; a word may be wrong).'

    # ---- unasked -----------------------------------------------------------------------------------

    def _notes(self) -> list[Entry]:
        """Its notes without repeats. Of two that say nearly the same, the later one counts."""
        out: list[Entry] = []
        for e in (e for e in self.entries if e.kind == "note"):
            now = set(words(e.text))
            for old in out[:]:
                before = set(words(old.text))
                if len(now & before) >= 0.6 * max(1, len(now | before)):
                    out.remove(old)
            out.append(e)
        return out

    def _unnoted(self) -> list[Entry]:
        """Longer answers during and after which the model noted nothing."""
        heard = [e for e in self.entries if e.kind == "heard"]
        marks = [e.at for e in self.entries if e.kind == "note"]
        out = []
        for i, e in enumerate(heard):
            until = heard[i + 1].at if i + 1 < len(heard) else float("inf")
            if len(e.text.split()) >= STORY and not any(e.at <= t < max(until, e.at + 15) for t in marks):
                out.append(e)
        return out

    def summary(self, look_up: bool = True, budget: int = BUDGET) -> str:
        """The visit so far in a few lines, or nothing. Alerts always, then notes, then answers it did not note."""
        alerts = [e for e in self.entries if e.kind == "alert"]
        room = budget - sum(len(e.text) + 8 for e in alerts)
        notes = spread(self._notes(), room, lambda e: len(clip(e.text, 160)) + 8)
        room -= sum(len(clip(e.text, 160)) + 8 for e in notes)
        rest = spread(self._unnoted(), room, lambda e: len(clip(e.text, 140)) + 8)
        if not (alerts or notes or rest):
            return ""

        def lines(some: list[Entry], room: int) -> str:
            return "; ".join(f"[min {int(e.at // 60) + 1}] {clip(e.text, room).rstrip('.')}" for e in some)

        parts = []
        if alerts:
            parts.append(f"You alerted the team about: {lines(alerts, 300)}.")
        if notes:
            parts.append(f"They told or showed you: {lines(notes, 160)}.")
        if rest:
            parts.append(f"Also said, as a machine wrote it down, so maybe misheard: {lines(rest, 140)}.")
        if self.topics:
            parts.append(f"Topics you have already opened: {', '.join(t.replace('_', ' ') for t in self.topics)}.")
        return " ".join([SUMMARY.strip(), *parts, *([LOOK_UP] if look_up else [])])


# ---- how full the model's own memory is --------------------------------------------------------------


def _fit(w: float, h: float, grow: bool) -> tuple[int, int]:
    """The size, in blocks of 56 points, at which the engine looks at a picture or a part of one."""
    if grow or w * h > 448 * 448:
        r = w / h
        h = int(448 / math.sqrt(r))
        w = int(h * r)
    return max(round(w / 56), 1), max(round(h / 56), 1)


def picture_slots(w: int, h: int, most: int) -> tuple[int, int]:
    """(slots a picture fills, moments it counts for), as llama.cpp-omni 0f7114f0 lays it out for 5.5."""
    many = min(math.ceil(w * h / (448 * 448)), most)
    if many <= 1:
        cols, rows = _fit(w, h, True)
        return cols * rows + 2, max(cols, rows) + 1
    grids = [(m, n // m) for n in (many - 1, many, many + 1) if 1 < n <= most for m in range(1, n + 1) if n % m == 0]
    gx, gy = min(grids, key=lambda g: abs(math.log(w / h) - math.log(g[0] / g[1])))
    cols, rows = _fit(w, h, False)
    sc, sr = _fit(round(w / gx), round(h / gy), True)
    return cols * rows + 2 + gx * gy * (sc * sr + 2) + gy - 1, max(gy * sr, gx * sc) + 1


class Gauge:
    """Counts the slots in use. ``minicpm55/supervisor.py`` sets the two marks: full at ctx - 4096, then an eighth goes."""

    def __init__(self, ctx: int = 0) -> None:
        self.ctx = ctx
        self.full = ctx - 4096
        self.low = max(2048, self.full - ctx // 8)
        self.drops = 0
        self.reset()

    def reset(self) -> None:
        self.used = 0.0
        self.units = 0
        self._moments = 0
        self._recent: deque[float] = deque(maxlen=60)

    def second(self, moments: int, extra: int, seconds: int = 1) -> int:
        """One more second. ``moments`` is the engine's number, ``extra`` what the picture fills beyond it.

        Returns how many seconds of the visit the engine has just forgotten, usually 0.
        """
        if moments <= 0:
            return 0
        grew, self._moments = moments - self._moments, moments
        self.units += seconds
        if grew < 0:  # the engine has made room
            gone = max(0.0, self.used - self.low)
            self.used = float(self.low)
            self.drops += 1
            return round(gone / self.rate) if self.rate else 0
        if self.units > seconds:  # the first one also holds the instructions
            self._recent.append((grew + extra) / seconds)
        self.used += grew + extra
        return 0

    @property
    def rate(self) -> float:
        """Slots a second, over the last minute."""
        return sum(self._recent) / len(self._recent) if self._recent else 0.0

    @property
    def percent(self) -> int:
        return min(100, round(100 * self.used / self.full)) if self.full > 0 and self.used else -1

    @property
    def left_s(self) -> int:
        """Seconds until it first has to forget something, or forgets again. -1: not known yet."""
        return max(0, round((self.full - self.used) / self.rate)) if self.full > 0 and self.rate and len(self._recent) >= 5 else -1

    @property
    def span_s(self) -> float:
        """How long a visit fits in all, at the present rate. 0: not known yet."""
        return self.full / self.rate if self.full > 0 and self.rate and len(self._recent) >= 5 else 0.0
