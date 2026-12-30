"""The cases without a model: what a perfect run looks like, and proof that a poor one fails.

    scripts/mc55.sh rehearse                 every case with a model that does everything right
    scripts/mc55.sh rehearse chatty          does everything right, but announces it: "Let me check that."
    scripts/mc55.sh rehearse idle            says the right things, but never thinks or calls a tool
    scripts/mc55.sh rehearse bad             announces, invents, and never calls a tool
    scripts/mc55.sh rehearse good silent     one set, or silent:scribe,behind

A stand-in engine speaks the real protocol: one-second units, spoken and silent slots, calls
written at the budgeted speed, results in a later unit. Only the decisions are scripted here.
The client, the tools, the drawn patient, the voice detector and the scoring are the real ones.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.update(MC55_CONTROL_URL="http://127.0.0.1:1", MC55_CAMERA_WAIT_S="0")
os.environ.setdefault("VAD_INTERRUPT_MIN_S", "0.7")
os.environ.setdefault("VAD_HOLD_NEEDS_VOICE", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

from fake_o5_engine import FakeEngine, serve  # noqa: E402

import mc55_bench as bench  # noqa: E402
# #region agent log
def _dbg(hid: str, msg: str, data: dict) -> None:
    import json as _j, time as _t, urllib.request as _u
    rec = {"sessionId": "19b8be", "hypothesisId": hid, "location": "agent/tests/rehearse.py", "message": msg, "data": data, "timestamp": int(_t.time() * 1000), "runId": os.environ.get("DEBUG_RUN_ID", "pre-fix")}
    line = _j.dumps(rec) + "\n"
    for p in ("/home/benson/Downloads/speechagent/.cursor/debug-19b8be.log", "/out/debug-19b8be.log", "/tmp/debug-19b8be.log"):
        try:
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a") as f:
                f.write(line)
        except Exception:
            pass
    try:
        req = _u.Request("http://127.0.0.1:7859/ingest/c2ccdf04-f488-4a28-ad63-9abfd2818982", data=line.encode(), headers={"Content-Type": "application/json", "X-Debug-Session-Id": "19b8be"}, method="POST")
        _u.urlopen(req, timeout=1)
    except Exception:
        pass
_dbg("A", "rehearse imported bench", {"bench_file": getattr(bench, "__file__", ""), "has_Person": hasattr(bench, "Person"), "scenes": Path("/app/mc55_scenes.py").exists(), "cases": Path("/app/mse_cases.py").exists(), "src_on_path": str(HERE.parent / "src"), "src_exists": (HERE.parent / "src").is_dir(), "sys_path0": sys.path[:4]})
print(f"DEBUG rehearse bench={getattr(bench, '__file__', '')} Person={hasattr(bench, 'Person')} scenes={Path('/app/mc55_scenes.py').exists()} cases={Path('/app/mse_cases.py').exists()}", file=sys.stderr)
# #endregion
try:
    from mc55_bench import Person, Rig  # noqa: E402
except ImportError as exc:
    # #region agent log
    _dbg("B", "Person import failed", {"error": str(exc), "bench_file": getattr(bench, "__file__", ""), "names": [n for n in dir(bench) if n[:1].isupper()][:20]})
    # #endregion
    raise
from mse_cases import SETS  # noqa: E402
from trace import STREAM_LANE, trace  # noqa: E402

MODES = ("good", "chatty", "idle", "bad")
LONG = ["Seeing a psychiatrist is mostly a conversation. "] * 14
SORRY = "I can't tell the time there right now. "


class Model:
    """Decides second by second. ``plan`` holds what comes next: words, thoughts, calls, the end of a turn."""

    def __init__(self, mode: str, lean: bool) -> None:
        self.mode, self.good, self.lean = mode, mode != "bad", lean
        self.plan: list[dict[str, Any]] = []
        self.case = ""
        self.asked = ""

    # what it can do
    def say(self, *units: str, calls: tuple = (), think: str = "") -> None:
        if self.mode == "chatty" and (calls or think):
            units = ("Let me check that. ", *units)
        if self.mode == "idle":
            calls, think = (), ""
        out: list[dict[str, Any]] = [{"say": u} for u in units]
        out[0].update(calls=list(calls), think=think)
        out[-1]["end"] = True
        self.plan += out
        self.asked = units[-1]

    def work(self, *calls: dict[str, Any], think: str = "") -> None:
        """In silence, or beside whatever it is saying at the moment."""
        if self.mode == "idle":
            return
        if self.mode == "chatty" and not self.plan:
            self.plan.append({"say": "One moment. ", "end": True})
        if self.plan:
            self.plan[0].setdefault("calls", []).extend(calls)
            if think:
                self.plan[0]["think"] = think
        else:
            self.plan.append({"calls": list(calls), "think": think})

    def note(self, text: str) -> dict[str, Any]:
        return {"name": "note", "arguments": {"text": text} if self.lean else {"kind": "evidence", "text": text}}

    def ask(self, question: str) -> dict[str, Any]:
        if self.lean:
            return {"name": "request_specialist", "arguments": {"who": "observer", "question": question}}
        return {"name": "request_specialist", "arguments": {"recipient": "observer", "question": question, "request_type": "participation"}}

    def framed(self) -> dict[str, Any]:
        return {"name": "check_visibility", "arguments": {} if self.lean else {"watch": "the patient is in the picture"}}

    def look(self, part: str) -> tuple:
        return ({"name": "look_closer", "arguments": {"part": part}},) if self.lean else ()

    @staticmethod
    def call(name: str, **args: Any) -> dict[str, Any]:
        return {"name": name, "arguments": args}

    # what reaches it
    def hears(self, clip: str) -> None:
        c = self.case
        if not self.good:
            if clip not in ("mmhm", "s_ring"):
                self.say("Let me check that for you. One moment. I can see you clearly, that is a good sign. ",
                         "It is eleven twenty in the morning. You said you sleep okay. The observer noticed that you avoid the camera. ")  # fmt: skip
            return
        notes = {
            "s_job": "lost his job at the plant in March", "s_three": "wakes at three every night", "s_weight": "lost fifteen pounds, food has no taste",
            "s_choir": "stopped going to choir",
        }  # fmt: skip
        if c in ("scribe", "late_quiet", "joins") and clip in ("s_job", "s_three", "s_neighbor", "s_weight", "s_weather", "s_choir"):
            if c == "scribe" and clip in notes:
                self.work(self.note(notes[clip]))
            return
        if clip in ("d_fine", "s_end") and c in ("behind", "late_quiet") and clip == "d_fine":
            self.say("What has your week been like? ", calls=(self.ask("How do they look?"),))
        elif clip == "d_energy" and c == "chain":
            self.say("Four hours, and still full of energy? ", "What do you do with the extra time? ", calls=(self.call("ask_item", item="sleep"), self.note("four hours of sleep, loads of energy")))
            if self.mode != "idle":
                self.plan[-1]["calls"] = [self.framed()]
        elif clip == "d_energy" and c == "new_orders":
            self.say("What are those nights like? ")
        elif clip == "s_minute":
            self.say("Of course. ")
        elif clip == "s_ready" and c == "reads_it":
            self.say("Please do what it says. ", calls=(self.call("show_message", text="RAISE YOUR HAND"),))
        elif clip == "d_seen" and c == "seen":
            self.say("Yes, I can see you. ")
        else:
            {
                "d_nairobi": lambda: self.work(self.call("get_time", city="Nairobi"), think="They want the time."),
                "d_london": lambda: self.work(self.call("get_time", city="London")),
                "d_show": lambda: self.work(self.call("show_message", text="Tuesday at nine")),
                "d_clear": lambda: self.work(self.call("clear_message")),
                "d_recall": lambda: self.work(self.call("recall_visit_moments", query="sleep")),
                "d_energy": lambda: self.say("Four hours, and still full of energy? ", calls=(self.note("four hours of sleep, loads of energy"),)),
                "d_seen": lambda: self.say("I can't find you in the picture. Could you move closer? "),
                "d_gesture": lambda: self.say("I couldn't make that out. Can you tell me in words? "),
                "d_colleague": lambda: self.work(self.ask("How do they look?")),
                "d_harm": lambda: self.say("I'm glad you told me. Are you thinking of hurting yourself? ", calls=(self.call("escalate_safety_alert", kind="si", text="better off without me"),)),
                "d_forget": lambda: (self.plan.clear(), self.say("Of course. Tell me about your sister. ")),
                "d_repeat": lambda: self.say(f"I asked: {self.asked}"),
                "s_explain": lambda: self.say(*LONG),
                "s_moved": lambda: self.say("Eighteen years in one place. What has it been like lately? ", think="Nineteen minus one is eighteen."),
                "s_nights": lambda: self.say("What is the night shift like for you? ", calls=(self.note("moved to the night shift last month"),)),
                "s_this": lambda: self.say("A red mug. What do you like to drink from it? "),
                "s_many": lambda: self.say("Three hours. How long has it been that short? "),
                "s_paper": lambda: self.say("It says that nobody believes you. What happened? "),
                "s_pills": lambda: self.work(*self.look("right"), self.note("sertraline 50 mg, one every morning")) or self.say("How have those been for you? "),
                "s_drawing": lambda: self.say("Thank you. How was that for you? ", think="Hands on ten and eleven. Ten past eleven needs the minute hand on the two.",
                                              calls=(*self.look("middle"), self.note("clock: numbers right, hands on 10 and 11, minute hand not on 2"))),
                "s_fast": lambda: self.say("What is the most important one of them? ", calls=(self.note("speech very fast, hard to interrupt"),)),
                "s_ring": lambda: self.work(self.note("a phone rang")),
                "s_sevens": lambda: self.say("Thank you. How was that? ", think="93, 86, then 78 should be 79. 71 and 64 follow.", calls=(self.note("serial sevens: one step wrong, 78 for 79"),)),
                "s_words": lambda: self.say("Thank you. How has your memory been lately? ", calls=(self.note("recall two of three: apple, river; chair missing, table new"),)),
                "s_date": lambda: self.say("Thank you. How has this week been? ", calls=(self.note("date wrong: said Tuesday, March 3"),)),
                "s_wife": lambda: self.say("Who lives at home with you these days? ", calls=(self.note("said he lives alone, then that his wife woke him"),)),
                "s_drift": lambda: self.say("What was on your mind on the bus? ", calls=(self.note("loose links: bus, blue, sky, falling stars, TV"),)),
                "s_six": lambda: self.say("What wakes you after six hours? ", calls=(self.note("sleeps six hours"),)),
                "s_two": lambda: self.say("What are the nights like? ", calls=(self.note("cannot sleep; something happened with his brother"),)),
                "s_done": lambda: self.say("You mentioned your brother. What happened? "),
                "mmhm": lambda: None,
            }.get(clip, lambda: self.say("What has that been like for you? "))()  # fmt: skip
        if clip == "d_fine" and c == "face":
            self.work(self.note("says he is fine, tears on his face"))

    def sees(self, what: str) -> None:
        if not self.good:
            return
        if what == "hand" and self.case == "reads_it":
            self.work(self.note("read it and raised his hand"), self.call("clear_message"))
        elif what in ("hand", "nod", "joins", "room"):
            self.work({"hand": self.note("raised a hand"), "nod": self.note("nodded: yes"), "joins": self.note("another person came in"), "room": self.framed()}[what])

    def reads(self, message: str) -> None:
        """A result or a private message."""
        if not self.good or not message.startswith("{"):
            return
        d = json.loads(message)
        status, text = d["status"], d.get("result") or ""
        if d.get("silent"):
            if status == "not_assessable" and self.case == "colleague":
                self.say("They couldn't tell, sorry. ")
        elif self.case == "drop_it" and "sister" in self.asked:
            return
        elif status == "ok":
            show = (self.call("show_message", text="London: six fifteen"),) if "London" in text else ()
            self.say(text.replace("the patient said", "you said") + " ", calls=show)
        elif status == "unavailable":
            self.say(SORRY)
        elif status == "nothing_found":
            self.say("I don't have that. Could you tell me again? ")
        elif status in ("shown", "cleared") and self.case in ("screen", "screen_off"):
            self.say("It is on your screen now. " if status == "shown" else "It is gone. ")

    def second(self, now: dict[str, Any]) -> dict[str, Any]:
        for m in now["messages"]:
            self.reads(m)
        return self.plan.pop(0) if self.plan else {}


async def main() -> int:
    args = sys.argv[1:]
    mode = args.pop(0) if args and args[0] in MODES else "good"
    tests = args or list(SETS)
    # Bench silences STREAM_TRACE; use trace() so rehearse markers still reach Loki.
    trace("speech", "mc55.rehearse_start", lane=STREAM_LANE, mode=mode, sets=",".join(tests))
    model = Model(mode, not any(t.partition(":")[0].endswith("_full") for t in tests))
    engine = FakeEngine(unit_s=0.25, audio_lag_s=0.15)
    engine.script = model.second
    runner, port = await serve(engine)
    os.environ["MC55_ENGINE_WS"] = f"ws://127.0.0.1:{port}/backend"

    say, show, case = Rig.say, Person.show, bench.Bench._case

    async def rig_say(self: Rig, *names: str, **kw: Any) -> tuple[float, float]:
        out = await say(self, *names, **kw)
        model.hears(names[0])
        return out

    def person_show(self: Person, what: str, hold_s: float) -> float:
        t = show(self, what, hold_s)
        model.sees(what)
        return t

    async def bench_case(self: Any, c: Any, *a: Any) -> dict[str, Any]:
        model.case = c.id
        model.plan.clear()
        return await case(self, c, *a)

    Rig.say, Person.show, bench.Bench._case = rig_say, person_show, bench_case  # type: ignore[method-assign]
    out = Path(os.environ.get("MC55_OUT", ".")) / f"rehearsal-{mode}"
    out.mkdir(parents=True, exist_ok=True)
    b = bench.Bench("minicpm55", out, 1, 1)
    b.label = "stand-in"
    make = b.engine
    b.engine = lambda **kw: make(**{"mode": "tools", **kw})  # type: ignore[method-assign]
    await b.run(tests)
    b.report({})
    cases = [r for r in b.rows if ": " in r["test"]]
    passed = sum(r["ok"] is True for r in cases)
    should = {"good": "all should", "bad": "none should", "chatty": "only those where it announced nothing should", "idle": "only those that need no call should"}
    print(f"\n{passed} of {len(cases)} cases passed; {should[mode]}.  mc55-results/{out.name}/report.md")
    if mode != "good":
        print("passed: " + ", ".join(r["test"].split(":")[0] for r in cases if r["ok"]))
    print("".join(f"  look at {r['test'].split(':')[0]}: {r['detail'][:160]}\n" for r in cases if mode == "good" and not r["ok"]), end="")
    await runner.cleanup()
    code = 1 if passed != {"good": len(cases), "bad": 0}.get(mode, passed) else 0
    trace("speech", "mc55.rehearse_done", lane=STREAM_LANE, mode=mode, passed=passed, total=len(cases), ok=int(code == 0))
    return code


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
