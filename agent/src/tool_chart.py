"""The tool chart of one visit: what led to every silent call, what came back, and what followed.

One row per call, changed in place. The page asks ``/api/tools/chart?after=<rev>`` a few times a
second and gets only the rows that changed since, so nothing is lost when a tab opens late or a
request fails, and a long visit costs no more than a short one.

Three lessons from msestream's chart are built in: a call and its result are one row, not two;
polls cannot push real calls out of view; nothing is still "running" after the visit has ended.

The chain of a call is built from facts, not from guesses:

* what had entered the model by the second in which it began to write, and had not been there at
  its last silent act: the patient's voice, results, findings, guidance;
* the thought it wrote just before, which is the only reason it ever states itself;
* the second in which the engine put the result into the model (``tool_events``);
* the words it said after that second, and the next thing it did with the result in front of it.

The order is exact. That one thing led to the next is what the order suggests, no more.
The same chain goes to Loki, one line a call: ``mc55.chain``, with the whole story in ``story``.

It only records. Nothing here is awaited, and the audio path does no more than move a number.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections import deque
from collections.abc import Callable
from typing import Any

KEEP = 600  # rows on the page; the counts go on beyond that
SPANS = 900  # stretches of speech
JOIN_S = 0.6  # a shorter gap does not end a stretch of speech
FRESH_S = 10.0  # a result that has lain there longer did not lead to the next act
ENTER_S = 3.0  # the engine says when a result went in; if it has not by now, go by when it was sent
QUIET_S = 20.0  # nothing said for this long after a result: nothing came of it aloud
OPEN = ("writing", "running")
NAME = re.compile(r'<function name="([\w.-]+)"')
HALF_TAG = re.compile(r"</?[a-z]*$")
FIELD = re.compile(r'<param name="([\w.-]+)">(.*?)(?:</param>|$)', re.S)

Row = dict[str, Any]


def _clip(value: Any, limit: int = 400) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[: limit - 1] + "…"
    if isinstance(value, dict):
        return {str(k)[:40]: _clip(v, limit) for k, v in list(value.items())[:12]}
    if isinstance(value, list):
        return [_clip(v, limit) for v in value[:12]]
    return value


def read_result(raw: str) -> tuple[str, str, bool]:
    """What a tool sent back, as status, text and whether it is for the model alone."""
    try:
        d = json.loads(raw)
    except ValueError:
        return "ok", raw, False
    if not isinstance(d, dict):
        return "ok", raw, False
    status = str(d.get("status") or ("failed" if "error" in d else "ok"))[:24]
    text = d.get("result", d.get("error"))
    return status, text if isinstance(text, str) else json.dumps(d, ensure_ascii=False), bool(d.get("silent"))


def tell(step: Row) -> str:
    """One step of a chain in words, for the log."""
    what, name, text = step["what"], step.get("name") or "", str(step.get("text") or "")
    said = f' "{text}"' if text else ""
    if what == "you":
        had = " had" if step.get("earlier") else ""
        words = f"you{had} said{said}" if text else f"you{had} spoke{'n' if had else ''} for {step['t1'] - step['t']:.1f} s"
    elif what == "call":
        words = f"it called {name or '?'} {json.dumps(step.get('args') or {}, ensure_ascii=False)}"
        words += f" while saying{said}" if text else ""
    elif what == "led":
        words = f"then it called {name}" if name else f"then it thought{said}"
    else:
        words = {
            "own": "nothing new had come in",
            "result": f"it had the result of {name}:{said}",
            "later": f"the late answer of {name} came in:{said}",
            "finding": f"a finding of {name or 'a colleague'} came in:{said}",
            "guidance": f"guidance came in:{said}",
            "called": f"it had called {name}",
            "thought": f"it thought{said}",
            "returned": f"{step.get('status')}:{said}",
            "in": "the model got it",
            "said": f"it said{said}",
            "quiet": "it had said nothing since",
        }.get(what, what)
    return f"{int(step['t'] // 60)}:{int(step['t'] % 60):02d} {words}"


class ToolChart:
    def __init__(self, specs: list[Row] | None = None, log: Callable[..., None] | None = None) -> None:
        self.visit = uuid.uuid4().hex[:10]
        self.started_at = time.time()
        self._t0 = time.monotonic()
        self._log = log or (lambda event, **fields: None)
        self.menu = [
            {"name": str(f.get("name") or ""), "about": str(f.get("description") or "")[:400]}
            for f in (t.get("function") or t for t in specs or [])
        ]
        self.captions = False  # somebody writes down what the patient says
        self.rev = 0
        self.rows: dict[int, Row] = {}
        self.spans: dict[int, Row] = {}
        self.counts: dict[str, int] = {}
        self.total = 0  # calls, also those that are no longer kept
        self.ended: float | None = None
        self._n = 0
        self._by_call: dict[str, Row] = {}
        self._thought: Row | None = None
        self._speech: dict[str, Row] = {}
        self._logged = 0  # the last stretch of the patient's voice that is in the log
        self._saying = ""  # the words of its present turn so far
        self._sent: dict[int, float] = {}  # second of the model's clock -> when it was sent
        self._inputs: deque[tuple[float, str, int]] = deque(maxlen=60)  # when, what, row
        self._last: dict[str, Row] = {}  # the last act in each lane: silent, spoken
        self._led: dict[int, list[int]] = {}  # call -> what it did next with the result in front of it
        self._owed: dict[int, int] = {}  # answered call -> how much of the present turn came before the answer
        self._untold: dict[int, float] = {}  # finished story -> how long its log line waits for the patient's words

    # ---- writing it down ---------------------------------------------------------------------

    def _now(self) -> float:
        return round(time.monotonic() - self._t0, 3)

    def _touch(self, row: Row) -> Row:
        self.rev += 1
        row["rev"] = self.rev
        return row

    def _add(self, kind: str, **fields: Any) -> Row:
        self._n += 1
        row = self.rows[self._n] = {"n": self._n, "kind": kind, "t": self._now(), **fields}
        while len(self.rows) > KEEP:
            gone = self.rows.pop(next(iter(self.rows)))
            self._owed.pop(gone["n"], None)
            self._led.pop(gone["n"], None)
            self._by_call = {k: r for k, r in self._by_call.items() if r is not gone}
        return self._touch(row)

    def tick(self, unit: int) -> None:
        """A second of sound and picture has gone to the model."""
        now = self._sent[unit] = self._now()
        while len(self._sent) > 120:
            del self._sent[next(iter(self._sent))]
        self._log_you(now - 2 * JOIN_S)
        for n in list(self._owed):
            row = self.rows[n]
            if now - row.get("t_in", row["t_done"]) > QUIET_S:
                if "t_heard" not in row:
                    row.update(quiet=now, between=self._between(row, now))
                self._close(n)
        self._tell_log()

    # ---- what led to an act -------------------------------------------------------------------

    def _act(self, lane: str, row: Row, unit: int) -> None:
        """The model begins something new. Note what had come in since it last did, in this lane."""
        now = row["t"]
        upto = self._sent.get(unit, now)  # later sound cannot have led to it: the model had not heard it
        last = self._last.get(lane)
        since, began = (last["upto"], last["row"]["t"]) if last else (-1.0, -1.0)
        voice = [s for s in list(self.spans.values())[-40:] if s["who"] == "you" and s["t"] < upto]
        you = [["you", s["n"]] for s in voice if s["t1"] > since]
        other = []
        for t, what, n in self._inputs:
            if lane == "silent" and self.rows.get(n, {}).get("name") == "opening":
                continue  # "greet the patient" is for its voice
            # The engine says itself when a result went in. The rest goes in with the second that follows it.
            if (began < t <= now and now - t < FRESH_S) if what == "result" else (since < t <= upto):
                other.append([what, n])
        came = you[-2:] + other[-4:]
        if lane == "silent" and last:
            before = last["row"]
            straight = before["kind"] == "thought" and now - before.get("t_done", now) <= ENTER_S
            if straight or not came:
                row["follows"] = before["n"]
                came = [c for c in came if c not in before["after"]]
        elif lane == "spoken":
            thoughts = [r["n"] for r in list(self.rows.values())[-12:] if r["kind"] == "thought" and r["t"] > began and "t_done" in r]
            came += [["thought", n] for n in thoughts[-1:]]
        row.update(after=came, unit=unit, voice=voice[-1]["n"] if voice else 0)
        self._last[lane] = {"row": row, "upto": upto}
        for what, n in came:
            if what == "result" and lane == "silent" and n in self.rows:
                self._led.setdefault(n, []).append(row["n"])
                self._touch(self.rows[n])  # its story goes on

    def _step(self, what: str, n: int) -> Row | None:
        row = self.spans.get(n) if what == "you" else self.rows.get(n)
        if row is None:
            return None
        if what == "you":
            return {"what": what, "n": n, "t": row["t"], "t1": row["t1"], "text": _clip(row["text"], 300)}
        when = {"result": row.get("t_in"), "later": row.get("t_later")}.get(what) or row["t"]
        text = {"result": row.get("result"), "later": row.get("later"), "called": ""}.get(what, row.get("text"))
        return {"what": what, "n": n, "t": when, "name": row.get("name", ""), "text": _clip(text or "", 300)}

    def causes(self, act: Row) -> list[Row]:
        """Back from an act to what came in before it, oldest first."""
        steps, seen, at = [], {act["n"]}, act
        while len(seen) < 8:
            steps += [self._step(what, n) for what, n in at.get("after", [])]
            before = self.rows.get(at.get("follows", 0))
            if before is None or before["n"] in seen:
                break
            seen.add(before["n"])
            steps.append(self._step("thought" if before["kind"] == "thought" else "called", before["n"]))
            at = before
        found = [s for s in steps if s]
        if all(s["what"] in ("thought", "called") for s in found):
            found.append({"what": "own", "t": min([act["t"], *(s["t"] for s in found)])})
        spoke = self._step("you", act.get("voice", 0)) if all(s["what"] != "you" for s in found) else None
        if spoke:  # no news to it, but the reader wants to know where the visit was
            found.append({**spoke, "earlier": True})
        order = {"you": 0, "own": 1}
        return sorted(found, key=lambda s: (s["t"], order.get(s["what"], 2)))

    def _between(self, row: Row, until: float) -> list[int]:
        """The patient's voice between a result and what followed. The next words may be about that instead."""
        got = row.get("t_in", row["t_done"])
        spans = [s for s in list(self.spans.values())[-40:] if s["who"] == "you" and s["t1"] > got and s["t"] < until]
        return [s["n"] for s in spans[-3:]]

    def chain(self, row: Row) -> list[Row]:
        """The whole story of a call, as steps in time."""
        steps = self.causes(row)
        call = {"what": "call", "n": row["n"], "t": row["t"], "name": row["name"], "args": row["args"], "text": row.get("saying", "")}
        if "t_done" not in row:
            return [*steps, call]
        after: list[Row | None] = [{"what": "returned", "t": row["t_done"], "status": row["status"], "text": _clip(row["result"], 600)}]
        if "t_in" in row:
            after.append({"what": "in", "t": row["t_in"]})
        known = {s.get("n") for s in steps}
        after += [self._step("you", n) for n in row.get("between") or self._between(row, self._now()) if n not in known]
        if "t_heard" in row:
            after.append({"what": "said", "n": row["heard_n"], "t": row["t_heard"], "text": row["heard"]})
        elif "quiet" in row:
            after.append({"what": "quiet", "t": row["quiet"]})
        if "t_later" in row:
            after.append(self._step("later", row["n"]))
        for n in self._led.get(row["n"], []):
            if n in self.rows:
                after.append({**self._step("led", n), "what": "led"})  # type: ignore[dict-item]
        return [*steps, call, *sorted((s for s in after if s), key=lambda s: s["t"])]

    # ---- calls ---------------------------------------------------------------------------------

    def writing(self, key: str, during: str, unit: int = -1) -> Row:
        """The first letters of a call."""
        saying = self._saying[-200:] if during == "talking" else ""
        row = self._by_call[key] = self._add("call", status="writing", name="", args={}, during=during, draft="", saying=saying)
        self._act("silent", row, unit)
        return row

    def wrote(self, key: str, text: str) -> None:
        row = self._by_call.get(key)
        if row is None or row["status"] != "writing" or not text:
            return
        row["draft"] = (row["draft"] + text)[:2000]
        found = NAME.search(row["draft"])
        row["name"] = found.group(1) if found else ""
        row["args"] = {k: _clip(HALF_TAG.sub("", v)) for k, v in FIELD.findall(row["draft"])}
        self._touch(row)

    def call(self, key: str, name: str, args: Any, during: str, write_ms: int, port: Row | None = None, unit: int = -1) -> Row:
        """The call is complete and the tool begins. ``port`` is the same call as msestream wants it."""
        row = self._by_call.get(key) or self.writing(key, during, unit)
        row.pop("draft", None)
        row.update(status="running", name=name, args=_clip(args), during=during, write_ms=write_ms, t_call=self._now())
        if port:
            row["port"] = _clip(port)
        self.total += 1
        self.counts[name] = self.counts.get(name, 0) + 1
        return self._touch(row)

    def rejected(self, key: str, error: str, raw: str, unit: int = -1) -> Row:
        """The model wrote something that is not a call. The engine has told it so."""
        row = self._by_call.get(key) or self.writing(key, "", unit)
        found = NAME.search(raw)
        row.pop("draft", None)
        row.update(status="malformed", name=found.group(1) if found else "", result=_clip(error), raw=_clip(raw, 600))
        self._done(row)
        return row

    def result(self, key: str, raw: str, delivered: bool) -> None:
        row = self._by_call.get(key)
        if row is None:
            return
        status, text, silent = read_result(raw)
        row.update(status=status if delivered else "not delivered", result=_clip(text, 1200), silent=silent, raw=_clip(raw, 1400))
        self._done(row)
        row["run_ms"] = int((row["t_done"] - row["t_call"]) * 1000)

    def _done(self, row: Row) -> None:
        row["t_done"] = self._now()
        self._owed[row["n"]] = len(self._saying)
        self._touch(row)

    def entered(self, key: str, unit: int) -> None:
        """The engine has put the result into the model. Words said before this cannot come from it."""
        row = self._by_call.get(key)
        if row is None or "t_in" in row or "t_done" not in row:
            return
        row.update(t_in=self._now(), unit_in=unit)
        self._inputs.append((row["t_in"], "result", row["n"]))
        if row["n"] in self._owed:
            self._owed[row["n"]] = len(self._saying)
            row.pop("heard", None)
            row.pop("t_heard", None)
        self._touch(row)
        wait = int((row["t_in"] - row["t_done"]) * 1000)
        self._log("tool_in", row=row["n"], call_id=key.partition(":")[2], name=row["name"], unit=unit, wait_ms=wait)

    def later(self, key: str, raw: str) -> None:
        """An answer that came after the tool had been given up on."""
        row = self._by_call.get(key)
        if row is not None:
            row.update(later=_clip(read_result(raw)[1], 1200), t_later=self._now())
            self._inputs.append((row["t_later"], "later", row["n"]))
            self._touch(row)

    # ---- thoughts, and what is sent in unasked ---------------------------------------------------

    def thinks(self, text: str, during: str, unit: int = -1) -> Row:
        if self._thought is None:
            self._thought = self._add("thought", text="", during=during)
            self._act("silent", self._thought, unit)
        self._thought["text"] = _clip(self._thought["text"] + text, 1200)
        return self._touch(self._thought)

    def thought(self, text: str, during: str, unit: int = -1) -> Row:
        row = self._thought or self.thinks("", during, unit)
        self._thought = None
        row.update(text=_clip(text, 1200), t_done=self._now())
        return self._touch(row)

    def add(self, kind: str, text: str, during: str = "", name: str = "") -> Row:
        """A finding or guidance that was sent in, or words that announced the silent work."""
        row = self._add(kind, text=_clip(text, 1200), during=during, name=name)
        if kind in ("finding", "guidance"):
            self._inputs.append((row["t"], kind, row["n"]))
        return row

    # ---- voices --------------------------------------------------------------------------------

    def speech(self, who: str, seconds: float, saying: str = "", unit: int = -1) -> int:
        """Somebody's voice, now and for this long: ``it`` or ``you``, and the words of this turn so far."""
        now = self._now()
        span = self._speech.get(who)
        if span is None or now - span["t1"] > JOIN_S:
            if who == "you":
                self._log_you(now)
            self._n += 1
            span = self._speech[who] = self.spans[self._n] = {"n": self._n, "who": who, "t": now, "t1": now, "text": "", "_said": ""}
            while len(self.spans) > SPANS:
                self.spans.pop(next(iter(self.spans)))
            if who == "it":
                self._act("spoken", span, unit)
        # Its audio arrives ahead of being heard, so stretches are laid end to end.
        span["t1"] = round(max(span["t1"], now) + seconds, 3)
        if saying:
            self._saying = saying.lstrip()
            span["text"] = _clip(f"{span['_said']} {saying}".strip(), 600)
            for n, before in self._owed.items():
                self._heard(self.rows[n], self._saying[before:].strip())
        self._touch(span)
        return span["n"]

    def _heard(self, row: Row, text: str) -> None:
        now = self._now()
        if not text or ("t_in" not in row and now - row["t_done"] < ENTER_S) or text == row.get("heard"):
            return
        if "t_heard" not in row:
            row.update(t_heard=now, heard_n=self._speech["it"]["n"], between=self._between(row, now))
        row["heard"] = _clip(text, 300)  # a silent call must leave no trace here
        self._touch(row)

    def said(self, text: str) -> None:
        """The words of a turn that is over: for its stretch of speech, and beside each call answered before them."""
        self._saying = ""
        span = self._speech.get("it")
        if span is None or not text:
            return
        span["_said"] = span["text"] = _clip(f"{span['_said']} {text}".strip(), 600)
        self._touch(span)
        for n, before in list(self._owed.items()):
            self._heard(self.rows[n], text[before:].strip())
            self._owed[n] = 0  # nothing yet: the next turn has it
            if "heard" in self.rows[n]:
                self._close(n)

    def cut(self) -> None:
        """The patient cut it off: what was still to be heard is not."""
        span = self._speech.get("it")
        if span is not None and span["t1"] > self._now():
            span["t1"] = max(span["t"], self._now())
            span["cut"] = True
            self._touch(span)

    def caption(self, n: int, text: str) -> None:
        """What the patient said in a stretch, from a recogniser beside the model. The model hears the sound itself."""
        span = self.spans.get(n)
        if span is None:
            return
        if text:
            span["text"] = _clip(f"{span['text']} {text}".strip(), 600)
            self._touch(span)
            for row in [*list(self.rows.values())[-60:], *list(self.spans.values())[-20:]]:
                if ["you", n] in row.get("after", []) or n in row.get("between", []) or row.get("kind") == "call" and any(
                    s.get("n") == n for s in self.causes(row)
                ):
                    self._touch(row)
        self._logged = n
        self._tell_log()
        self._log("you", row=n, at_s=span["t"], seconds=round(span["t1"] - span["t"], 1), text=span["text"])

    def _log_you(self, silent_since: float) -> None:
        """A stretch of the patient's voice has ended. With captions its line waits for the words."""
        span = self._speech.get("you")
        if span and not self.captions and span["n"] != self._logged and span["t1"] < silent_since:
            self.caption(span["n"], "")

    # ---- the end of a story ----------------------------------------------------------------------

    def _close(self, n: int) -> None:
        """Nothing more is expected of this call. Its chain goes to the log."""
        del self._owed[n]
        self._touch(self.rows[n])
        self._untold[n] = self._now() + (6.0 if self.captions else 0.0)
        self._tell_log()

    def _tell_log(self, now: float | None = None) -> None:
        for n, until in list(self._untold.items()):
            wordless = any(s["what"] == "you" and not s["text"] for s in self.chain(self.rows[n])) if n in self.rows else False
            if not wordless or (self._now() if now is None else now) >= until:
                del self._untold[n]
                if n in self.rows:
                    self._log_chain(self.rows[n])

    def _log_chain(self, row: Row) -> None:
        """One line: why, what, how long, and what came of it."""
        causes, steps = self.causes(row), self.chain(row)
        done, got = row["t_done"], row.get("t_in")
        self._log(
            "chain", row=row["n"], name=row["name"], status=row["status"], during=row["during"], unit=row["unit"],
            cause="; ".join(tell(s) for s in causes if s["what"] != "thought"),
            thought=" / ".join(s["text"] for s in causes if s["what"] == "thought"),
            args=json.dumps(row["args"], ensure_ascii=False), saying=row["saying"], result=row["result"],
            then_said=row.get("heard", ""), led_to=", ".join(s["name"] or "a thought" for s in steps if s["what"] == "led"),
            write_ms=int((row.get("t_call", done) - row["t"]) * 1000), run_ms=row.get("run_ms", 0),
            in_ms=int((got - done) * 1000) if got is not None else -1,
            said_ms=int((row["t_heard"] - (got if got is not None else done)) * 1000) if "t_heard" in row else -1,
            it_spoke_ms=self._voiced("it", row["t"], done), you_spoke_ms=self._voiced("you", row["t"], done),
            story=" > ".join(tell(s) for s in steps),
        )  # fmt: skip

    def _voiced(self, who: str, a: float, b: float) -> int:
        spans = (s for s in list(self.spans.values())[-40:] if s["who"] == who)
        return int(1000 * sum(max(0.0, min(s["t1"], b) - max(s["t"], a)) for s in spans))

    def lost(self, why: str) -> None:
        """Nothing that is still open will get an answer any more."""
        self._thought = None
        for row in self._by_call.values():
            if row["status"] in OPEN:
                row.pop("draft", None)
                row.update(status="cut off", result=why)
                self._done(row)
        for n in list(self._owed):
            self._close(n)
        self._tell_log(float("inf"))
        self._by_call.clear()
        # The model that comes back has a new clock and an empty memory.
        self._last.clear()
        self._inputs.clear()
        self._sent.clear()
        self._saying = ""

    def end(self) -> None:
        if self.ended is None:
            self.lost("The visit ended first.")
            self._log_you(float("inf"))
            self.ended = self._now()
            self.rev += 1

    # ---- reading it --------------------------------------------------------------------------

    def _out(self, row: Row) -> Row:
        out = {k: v for k, v in row.items() if k[0] != "_"}
        if row.get("kind") == "call":
            out["chain"] = self.chain(row)
        elif "after" in row:
            out["chain"] = self.causes(row)
        return out

    def since(self, visit: str = "", after: int = 0) -> Row:
        """Everything that changed after ``after``; all of it for a page that has another visit, or none."""
        if visit != self.visit or after > self.rev:
            after = 0
        out: Row = {
            "ok": True,
            "visit": self.visit,
            "rev": self.rev,
            "started_at": self.started_at,
            "now": self.ended if self.ended is not None else self._now(),
            "ended": self.ended is not None,
            "captions": self.captions,
            "total": self.total,
            "counts": dict(self.counts),
            "rows": [self._out(r) for r in self.rows.values() if r["rev"] > after],
            "spans": [self._out(s) for s in self.spans.values() if s["rev"] > after],
        }
        if not after:
            out["menu"] = self.menu
        return out
