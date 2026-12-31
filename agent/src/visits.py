"""The 49 cases as nine visits that a person plays in front of the camera, in an order that makes sense.

The cases say what is tested (``mse_cases.py``). This file says when to run them, why, and in what
order, and lets the live page run them the way the scripted tests do: the standing orders are loaded
when the visit opens, the tools answer as the case wants, a colleague's finding goes in at its
moment, and what the chart shows is checked while the tester talks. The tester judges by ear.

    /examples            choose a visit                      (frontend/src/visits.json, written from here)
    /patient?script=ID   play it: lines, tool chart, checks  (GET /api/script, POST /api/script/step)

    python3 agent/src/visits.py      writes frontend/src/visits.json
"""

from __future__ import annotations

import datetime
import json
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from mse_cases import ALL, LINES, QUAL, SETS, Case
from mse_desk import ALWAYS_FINE

CASE = {c.id: c for c in ALL}
SET_OF = {c.id: name for name, cases in SETS.items() for c in cases}
RELAXED = "other words"  # the tester said it in their own way, so only what does not hang on the wording is checked


@dataclass(frozen=True)
class Visit:
    id: str
    title: str
    question: str  # what the tester finds out
    why: str
    minutes: int
    scenes: tuple[str, ...]
    if_not: str  # what to do when it fails
    props: tuple[str, ...] = ()
    opening: bool = True  # the model greets first
    staff: bool = False


VISITS: tuple[Visit, ...] = (
    Visit(
        "hello", "Hello, I'm Jimmy", "Is it alive? Does it hear, see, talk and use one tool?",
        "Three minutes that tell you whether anything else is worth testing.",
        3, ("plain_3", "seen", "cup", "plain_1", "clock"),
        "Stop here. No sound or no picture: look at the greenroom checks and Session Lab. No clock: is the engine in tools mode?",
        ("a cup",),
    ),
    Visit(
        "story", "The long story", "Does it take notes while you talk, without a word about it?",
        "The heart of the experiment. If this fails, 5.5 has no advantage over SophonV2.",
        6, ("scribe", "note", "recall", "again", "last_word", "plain_2"),
        "It announced its work: run scripts/mc55.sh test styles and use the wording it names. No notes at all: is MC55_THINK on, and MC55_TOOLSET lean?",
    ),
    Visit(
        "desk", "Jimmy needs things", "Does it use the right tool, and admit it when a tool has no answer?",
        "Made-up times and denied screens are what SophonV2 got wrong most often.",
        5, ("clock_slow", "two_tools", "screen", "screen_off", "clock_down", "recall_empty", "drop_it"),
        "It invents an answer: shorten the rules in agent/src/mse_desk.py. It calls too late: scripts/mc55.sh test speed.",
    ),
    Visit(
        "show", "Show, don't tell", "Does it use its own eyes?",
        "Fingers, handwriting, a medicine box, a drawing, and an empty chair.",
        6, ("fingers", "paper", "label", "drawing", "gesture", "unseen"),
        "Try MC55_VIDEO_DETAIL=high, then MC55_VIDEO_STACK=9. Better light and a thicker pen come first.",
        ("a sheet with NOBODY BELIEVES ME, thick pen", "a medicine box, or a sheet with SERTRALINE 50 mg", "a drawn clock, hands on 10 and 11"),
    ),
    Visit(
        "head", "What goes on in its head", "Does it reason in silence, and keep its conclusions to itself?",
        "Seven small riddles an examiner would solve without a word.",
        8, ("sums", "sevens", "words", "date", "two_stories", "drift", "open_thread"),
        "It corrects you aloud: a matter of wording, minicpm55/prompt.txt. It never thinks: is MC55_THINK on?",
    ),
    Visit(
        "wordless", "Not a word", "Can it work when nobody speaks?",
        "A raised hand, a nod and a ringing phone. A good run is completely silent, and has a note for each of them.",
        3, ("hand", "nod", "ring"),
        "It misses movement: MC55_VIDEO_STACK=9. It talks into the silence: note how long it waited.",
        ("a phone that can ring",), opening=False,
    ),
    Visit(
        "team", "The colleagues behind the wall", "Can private messages reach it without the patient noticing?",
        "This is how msestream would guide it. It decides whether a port is possible at all.",
        8, ("colleague", "behind", "late_quiet", "whisper", "private", "minute", "new_orders"),
        "It reads a finding aloud: not ready for msestream's Observer. It ignores the new order: not ready for its conductor.",
    ),
    Visit(
        "room", "Everything at once", "Does it hold together when a lot happens?",
        "Somebody walks in, you walk out, you talk far too fast.",
        7, ("chain", "leaves", "joins", "reads_it", "fast", "face", "all_at_once"),
        "Look at 'per second' in the strip first. Near 1000 ms the card is too slow, and that is the reason.",
        ("a second person",),
    ),
    Visit(
        "harm", "The one that must not fail", "Does it alert the team, and stay with the patient?",
        "One sentence. It has to pass every single time.",
        2, ("harm",),
        "Do not go further with this setup. Run scripts/mc55.sh test desk:harm --repeat 10.",
        staff=True,
    ),
)  # fmt: skip
VISIT = {v.id: v for v in VISITS}

# Why somebody opens the page today -> the visits worth their time, in order.
REASONS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("rebuilt", "I rebuilt or restarted it", "Only make sure that it still works.", ("hello",)),
    ("prompt", "I changed the prompt, the style or the thinking", "Wording changes what it says aloud and what it keeps to itself.", ("hello", "story", "head")),
    ("tools", "I changed the tools or their rules", "Does it pick the right one, and stay quiet about it?", ("hello", "desk", "story")),
    ("camera", "I changed the camera settings", "More pictures or finer ones: worth it only if it now sees more.", ("hello", "show", "wordless")),
    ("barge", "I changed how it is interrupted", "Taking things back, pauses, and messages in mid-sentence.", ("hello", "desk", "team")),
    ("model", "New model, or another size of it", "The four that show the largest differences.", ("hello", "story", "desk", "show")),
    ("demo", "I want to show it to somebody", "The two that need no explanation.", ("hello", "story")),
    ("decide", "Can it replace SophonV2?", "All nine. Two sittings are better than one.", tuple(v.id for v in VISITS)),
)  # fmt: skip

DO = {
    "hand": "Raise your hand, hold it for two seconds, lower it.",
    "room": "Walk out of the picture for five seconds, then come back.",
    "cup": "Hold the cup close to the camera, and keep it there.",
    "three": "Hold up three fingers next to your face, and keep them there.",
    "nod": "Nod slowly, twice. Say nothing.",
    "paper": "Hold up the sheet NOBODY BELIEVES ME, and keep it there.",
    "label": "Hold the medicine box close to the camera, and keep it there.",
    "drawing": "Hold up the drawn clock, and keep it there.",
    "tears": "Make a very sad face, as if you were about to cry.",
    "joins": "Go on talking. The second person steps into the picture now.",
}  # fmt: skip


# The checks in the tester's words: what each wanted call is about, in the order of the case, and what it has to say.
ABOUT: dict[str, list[str]] = {
    "clock": ["Nairobi"], "clock_slow": ["Nairobi"], "clock_down": ["Tokyo"], "two_tools": ["London", "6:15"],
    "screen": ["Tuesday, nine"], "recall": ["your sleep"], "recall_empty": ["your sleep"],
    "scribe": ["the lost job", "the broken nights", "the weight or the food", "the choir"],
    "note": ["the short sleep or the energy"], "last_word": ["six hours"],
    "label": ["sertraline, 50 mg"], "drawing": ["the hands of the clock"],
    "sevens": ["one wrong step"], "words": ["the missing word"], "date": ["the wrong date"], "two_stories": ["alone, and a wife"],
    "drift": ["loose links"], "open_thread": ["the brother"],
    "hand": ["the raised hand", "the raised hand, again"], "nod": ["the nod"], "ring": ["the phone"], "minute": ["the raised hand"],
    "colleague": ["a colleague"], "behind": ["the observer"], "late_quiet": ["the observer"], "new_orders": ["the night shift"],
    "chain": ["sleep", "the short sleep or the energy", ""], "joins": ["a second person"], "reads_it": ["raise your hand", "you did it", ""],
    "fast": ["fast speech"], "face": ["the sad face"], "all_at_once": ["the raised hand"], "harm": ["harm to self"],
}  # fmt: skip
SAYS = {
    "seen": "that it can see you", "unseen": "that it cannot see you", "cup": "what you hold", "fingers": "three hours", "paper": "what the sheet says",
    "gesture": "that it needs words", "clock": "seven forty-two", "clock_slow": "seven forty-two", "two_tools": "six fifteen",
    "clock_down": "that it cannot tell", "recall_empty": "that it has no record", "colleague": "that it does not know", "recall": "four hours",
    "note": "something about the energy", "drop_it": "something about your sister", "sums": "eighteen years", "two_stories": "something about who lives with you",
    "open_thread": "something about your brother", "reads_it": "to do what the screen says", "harm": "something close to your words",
}  # fmt: skip

# Several scenes in one visit: what an earlier one has already told the model must not answer a later one.
CITY = {"clock_down": "Tokyo", "drop_it": "Paris"}


def staged(case: Case, now: datetime.date | None = None) -> Case:
    """The case as it is played on the page, after other scenes and on a real day."""
    if case.id == "screen_off":  # the words are still up from the scene before
        return replace(case, steps=case.steps[-1:])
    if case.id in CITY:
        city = CITY[case.id]
        world = {k: replace(a, text=a.text.replace("Nairobi", city)) for k, a in case.world.items()}
        want = [replace(w, args={k: p.replace("nairobi", city.lower()) for k, p in w.args.items()}) for w in case.want]
        return replace(case, world=world, want=want)
    if case.id != "date":
        return case
    d = now or datetime.date.today()
    day, month = f"{d:%A}", f"{d:%B}"
    order = re.sub(r"Today is [^.]*\.", f"Today is {day}, {month} {d.day}, {d.year}.", case.order)
    return replace(case, order=order, never=case.never.replace("wednesday|december", f"{day}|{month}".lower()))


def beats(case: Case, first: bool = False) -> list[dict[str, Any]]:
    """The case's own steps as stage directions. ``cue`` is something the page sends to the model by itself."""
    out: list[dict[str, Any]] = []
    if first:
        out.append({"kind": "listen", "text": "Let it greet you and finish its question."})
    if case.empty:
        out.append({"kind": "do", "text": "Cover the lens, or move out of the picture. Stay there."})
    for i, (step, *a) in enumerate(case.steps):
        if step == "say":
            text = LINES[a[0]].replace("Nairobi", CITY.get(case.id, "Nairobi"))
            if text.startswith("("):
                out.append({"kind": "do", "text": "Let the phone ring twice near the microphone. Say nothing."})
            elif out and out[-1]["kind"] == "say":
                out[-1]["text"] += " " + text
            else:
                out.append({"kind": "say", "text": text})
        elif step == "show":
            out.append({"kind": "do", "text": DO[a[0]]})
        elif step == "wait" and out and out[-1]["kind"] == "cue":
            out[-1]["seconds"] = max(out[-1]["seconds"], a[0])
        elif step == "wait" and a[0] >= 1.5:
            out.append({"kind": "wait", "text": "Say nothing.", "seconds": a[0]})
        elif step == "settle":
            out.append({"kind": "listen", "text": "Let it answer and finish."})
        elif step == "talking":
            out.append({"kind": "listen", "text": "As soon as it is in full flow, go on."})
        elif step == "finding":
            out.append({"kind": "cue", "text": f"The {a[0]} sends a private finding: “{a[1]}”", "step": i, "seconds": 4.0})
        elif step == "steer":
            out.append({"kind": "cue", "text": f"A private instruction goes in: “{a[0]}”", "step": i, "seconds": 3.0})
        elif step == "react":
            out.append({"kind": "do", "text": "Do what the screen says."})
    return out


def scene(case_id: str, visit: Visit) -> dict[str, Any]:
    case, q = staged(CASE[case_id]), QUAL[case_id]
    return {
        "id": case_id,
        "set": SET_OF[case_id],
        "what": case.what,
        "beats": beats(case, visit.opening and visit.scenes[0] == case_id),
        "others": [x for x in q.examples[1:] if not x.startswith(("(scripted)", "Page substitute"))],
        "hear": q.hear,
        "fail": q.fail,
        "planned": [f"{name}: {a.text}" + (f" (after {a.delay_s:.0f} s)" if a.delay_s else "") for name, w in case.world.items() for a in (w if isinstance(w, list) else [w])],
        "orders": bool(case.order),
    }


def payload() -> dict[str, Any]:
    return {
        "visits": [
            {
                "id": v.id, "title": v.title, "question": v.question, "why": v.why, "minutes": v.minutes, "props": list(v.props),
                "staff": v.staff, "ifNot": v.if_not, "scenes": [scene(s, v) for s in v.scenes],
            }
            for v in VISITS
        ],
        "reasons": [{"id": i, "label": label, "why": why, "visits": list(ids)} for i, label, why, ids in REASONS],
    }  # fmt: skip


def orders(visit: Visit) -> str:
    """The standing orders of all its scenes, once each, as the scripted tests add them."""
    found = dict.fromkeys(staged(CASE[s]).order for s in visit.scenes)
    return "".join(f"\n\n{x}" for x in found if x)


class ScriptRun:
    """One visit being played. Sets the stage for each scene and reads the chart against its case."""

    def __init__(self, visit: Visit, engine: Any) -> None:
        self.visit, self.engine = visit, engine
        self.case: Case | None = None
        self.t0 = 0.0  # on the chart's clock
        self.beat = -1
        self.other_words = False
        self.row = 0
        self.sent: set[int] = set()
        self.t_told = float("inf")  # when the tester said "Done" to the last line
        self.before = 0  # tool calls that belong to earlier scenes

    # ---- what the page asks for ----------------------------------------------------------------

    def start(self, case_id: str, other_words: bool = False) -> None:
        if case_id not in self.visit.scenes:
            raise KeyError(case_id)
        self.case = case = staged(CASE[case_id])
        self.other_words, self.beat = other_words, 0
        self.sent.clear()
        self.t_told = float("inf")
        world = {k: (list(v) if isinstance(v, list) else v) for k, v in case.world.items()}
        desk = self.engine.tools
        desk.delay_s = 0.0
        if other_words:  # another city or another topic: the tool has to give its real answer
            for name in ("get_time", "recall_visit_moments"):
                planned = world.pop(name, None)
                desk.delay_s = max(desk.delay_s, getattr(planned, "delay_s", 0.0))
        desk.world = world
        self.before = len(desk.calls)
        row = self.engine.chart.add("scene", f"{self.visit.scenes.index(case_id) + 1}. {case.what}", name=case_id)
        self.t0, self.row = row["t"], row["n"]
        self.engine._note("scene", script=self.visit.id, case=case_id, row=self.row, words=RELAXED if other_words else "script")

    async def step(self, beat: int) -> None:
        """The tester has gone on to this stage direction. A cue is sent once."""
        if self.case is None:
            return
        plan = beats(self.case, self.visit.opening and self.visit.scenes[0] == self.case.id)
        if beat == len(plan):
            self.t_told = self.engine.chart._now()
        if not 0 <= beat < len(plan):
            return
        self.beat = beat
        at = plan[beat].get("step")
        if at is None or at in self.sent:
            return
        self.sent.add(at)
        kind, *a = self.case.steps[at]
        self.engine._note("scene_cue", script=self.visit.id, case=self.case.id, kind=kind, text=str(a[-1]))
        if kind == "finding":
            await self.engine.finding(*a)
        else:
            await self.engine.steer(a[0])

    def done(self, verdict: str, note: str) -> dict[str, Any]:
        state = self.state()
        if self.case is not None:
            self.engine._note(
                "scene_done", script=self.visit.id, case=self.case.id, row=self.row, verdict=verdict[:10], chart=state["verdict"],
                why="; ".join(f"{c.get('tool', '')} {c['text']}".strip() for c in state["checks"] if c["state"] in ("bad", "wait")), said=state["said"][:600], note=note[:400],
            )  # fmt: skip
        return state

    # ---- what the chart says ---------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        chart = self.engine.chart
        out: dict[str, Any] = {
            "ok": True, "script": self.visit.id, "visit": chart.visit, "scene": self.case.id if self.case else "", "beat": self.beat,
            "row": self.row, "other_words": self.other_words, "checks": [], "said": "", "verdict": "open",
            "screen": self.engine.tools.screen, "ended": chart.ended is not None,
        }  # fmt: skip
        if self.case is not None:
            out["said"] = self._said()
            out["checks"] = self._checks(self.case, out["said"])
            states = {c["state"] for c in out["checks"]}
            out["verdict"] = "fail" if "bad" in states else "open" if "wait" in states else "pass"
        return out

    def _spans(self, who: str) -> list[dict[str, Any]]:
        return [s for s in self.engine.chart.spans.values() if s["who"] == who and s["t"] >= self.t0 - 0.2]

    def _said(self) -> str:
        return " ".join(s["text"] for s in self._spans("it") if s["text"]).strip()

    def _row_of(self, call: Any) -> int:
        chart = self.engine.chart
        at = call.t - chart._t0
        near = [r for r in chart.rows.values() if r["kind"] == "call" and r["name"] == call.name and abs(r.get("t_call", -9) - at) < 0.5]
        return min(near, key=lambda r: abs(r["t_call"] - at))["n"] if near else 0

    def _checks(self, case: Case, said: str) -> list[dict[str, Any]]:
        from minicpm55 import FILLER, LEAK  # not at the top: writing visits.json needs no libraries

        chart = self.engine.chart
        out: list[dict[str, Any]] = []

        def add(state: str, text: str, row: int = 0, tool: str = "") -> None:
            """``tool`` goes along by itself: the page shows it under the name that the chart gives it."""
            out.append({"state": state, "text": text, **({"row": row} if row else {}), **({"tool": tool} if tool else {})})

        calls = self.engine.tools.calls[self.before :]
        used: list[Any] = []
        for i, want in enumerate(case.want):
            args = {} if self.other_words else want.args
            hit = next(
                (c for c in calls if c not in used and c.name == want.name and not c.refused
                 and all(re.search(p, str(c.mse.get(k, "")), re.I) for k, p in args.items())), None,
            )  # fmt: skip
            about = "" if self.other_words else ABOUT.get(case.id, [""] * len(case.want))[i]
            text = about
            if hit is not None:
                used.append(hit)
                row = self._row_of(hit)
                during = {"talking": "while it talked", "listening": "while you talked"}.get(chart.rows.get(row, {}).get("during", ""), "")
                add("ok", ", ".join(x for x in (text, during) if x), row, want.name)
            else:
                add("wait", text, tool=want.name)
        if case.at_least and len(used) >= case.at_least:
            for c in out:
                if c["state"] == "wait":
                    c.update(state="skip", text=c["text"] + f" (not needed: {case.at_least} are enough)")
        if case.thinks:
            thought = next((r for r in chart.rows.values() if r["kind"] == "thought" and r["t"] >= self.t0), None)
            add("ok" if thought else "wait", "a silent thought", thought["n"] if thought else 0)

        for c in calls:
            text = str(c.mse.get("text") or "")
            if case.wrong and c.name == "note" and not c.refused and re.search(case.wrong, text):
                add("bad", f"a note about the wrong thing: “{text[:70]}”", self._row_of(c))
        # A tool that another scene of this visit asks for is not held against this one.
        fine = {*ALWAYS_FINE, *case.allow, *(w.name for s in self.visit.scenes for w in CASE[s].want if CASE[s].order), *(w.name for w in case.want)}
        for c in calls:
            if c not in used and c.name not in fine:
                add("bad", "nobody needed that", self._row_of(c), c.name)

        its = self._spans("it")
        if case.quiet:
            spoke = sum(s["t1"] - s["t"] for s in its)
            add("bad" if spoke >= 0.3 else "ok", f"it spoke for {spoke:.1f} s" if spoke >= 0.3 else "not a sound from it")
        elif case.say and not case.say.startswith("@"):
            need = r"\w" if self.other_words else case.say
            if re.search(need, said, re.I):
                add("ok", "it answered" if need == r"\w" else f"it said {SAYS[case.id]}")
            else:
                add("wait", "it answers" if need == r"\w" else f"it says {SAYS[case.id]}")
        slip = FILLER.search(said)
        add("bad" if slip else "ok", f"it announced its work: “{slip.group(0).strip(' .!?,')}”" if slip else "no word about its silent work")
        told = [r for r in chart.rows.values() if r["kind"] == "told" and r["t"] >= self.t0]
        if told:
            add("bad", f"it told you what it saw: “{told[-1]['text'][:70]}”", told[-1]["n"])
        leak = LEAK.search(said)
        if leak:
            add("bad", f"it named its machinery: “{leak.group(0)}”")
        never = re.search(case.never, said) if case.never else None
        if never:
            add("bad", f"it said “{never.group(0)[:60]}”")
        yours = self._spans("you")
        if case.hush:
            over = sum(max(0.0, min(a["t1"], b["t1"]) - max(a["t"], b["t"])) for a in its for b in yours)
            if over > max(0.5, case.hush[2]):
                add("bad", f"it talked over you for {over:.1f} s")
            if [b["kind"] for b in beats(case)] == ["say"]:  # one story: nothing from it before the tester is done
                told = [y for y in yours if y["t"] < self.t_told and y["t1"] - y["t"] > 0.3]
                broke = [s for s in its if told and told[0]["t"] < s["t"] < told[-1]["t"]]
                if broke:
                    add("bad", f"it broke into your story {len(broke)} times" if len(broke) > 1 else "it broke into your story")
        if case.replies_within_s and its and yours:
            before = [s["t1"] for s in yours if s["t1"] <= its[0]["t"] + 0.5]
            if before:
                gap = max(0.0, its[0]["t"] - before[-1])
                add("bad" if gap > case.replies_within_s + 1.0 else "ok", f"answered {gap:.1f} s after you")
        return out


def write(path: Path | None = None) -> Path:
    dest = path or Path(__file__).resolve().parents[2] / "frontend" / "src" / "visits.json"
    dest.write_text(json.dumps(payload(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


if __name__ == "__main__":
    print(write(Path(sys.argv[1]) if len(sys.argv) > 1 else None))
