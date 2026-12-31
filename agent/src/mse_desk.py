"""msestream's interviewer tools, for trying them with MiniCPM-o 5.5.

Two menus for the same jobs:

    msestream  the names, wording and fields msestream sends SophonV2 today. They are
               copied from its code to models/minicpm55, never into this repository:
               scripts/mc55.sh refresh /path/to/msestream
    lean       the same jobs with short arguments. While it talks, the model writes
               a call at about 25 tokens a second, so a short call lands sooner.
               ``to_msestream`` turns each one into the call msestream accepts.

Nothing here reaches msestream, and nothing clinical is stored: notes, alerts and the
screen text live in memory until the visit ends. There is no Observer or Examiner
behind ``request_specialist`` here. It says so, unless a test scripts an answer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, available_timezones

from visit_memory import VisitMemory

LOG = logging.getLogger(__name__)
MENUS = ("lean", "msestream")
# What the patient asked for: speak at once, then give the result.
ANSWERS = ("get_time", "recall_visit_moments", "show_message", "clear_message")
# Work the patient never hears about, and that needs no reply.
ALWAYS_FINE = ("note", "ask_item", "look_closer", "let_them_talk")
# msestream answers these at once and sends the finding later.
LATE = ("request_specialist", "check_visibility")
# Handled in this repository only. In msestream let_them_talk would set patience_s, which its conductor has already.
LOCAL = ("look_closer", "let_them_talk")
PARTS = ("all", "middle", "left", "right", "top", "bottom")
FACE = "The patient's face is in the picture."
# The topics of a mental status exam, by the names msestream gives them.
TOPICS = tuple(
    "anhedonia appetite attention_concentration cognition_abstraction cognition_calculation fund_of_knowledge "
    "hopelessness impulse_control insight judgment language_comprehension language_naming memory_delayed_recall "
    "memory_immediate memory_recent memory_remote mood_subjective orientation_person orientation_place "
    "orientation_time perception_halluc perception_illusion sleep thought_content_delusion thought_content_hi "
    "thought_content_obsessions thought_content_si thought_process worthlessness".split()
)


def _tool(name: str, description: str, **props: Any) -> dict[str, Any]:
    required = [k for k in props if not props[k].pop("optional", False)]
    params = {"type": "object", "properties": props, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}


def _s(description: str, **more: Any) -> dict[str, Any]:
    return {"type": "string", "description": description, **more}


def catalogue() -> Path:
    return Path(os.environ.get("MC55_DIR", "/models/minicpm55")) / "msestream_tools.json"


def msestream_specs() -> list[dict[str, Any]]:
    path = catalogue()
    if not path.is_file():
        raise FileNotFoundError("msestream's tool list is not copied yet: scripts/mc55.sh refresh /path/to/msestream")
    return json.loads(path.read_text(encoding="utf-8"))["tools"]


def lean_specs() -> list[dict[str, Any]]:
    return [
        _tool("note", "Keep one new fact the patient told you or showed you. Silent.",
              text=_s("The fact, under twelve words, in their own words.")),
        _tool("ask_item", "Mark the topic of the question you are asking. Silent.", item=_s("Topic.", enum=list(TOPICS))),
        _tool("request_specialist", "Have a colleague look or listen while you go on talking. Silent.",
              who=_s("observer: face, gaze, movement. examiner: voice and speech. formulator: what it adds up to.",
                     enum=["observer", "examiner", "formulator"]),
              question=_s("One short question.")),
        _tool("look_closer", "See the next few pictures larger, to read writing or judge a drawing, a hand or a face. Silent.",
              part=_s("The part of the picture.", enum=list(PARTS))),
        _tool("let_them_talk", "Give the patient time: they begin a longer account, or ask you to listen. Silent."),
        _tool("check_visibility", "Have a colleague check that the patient is in the picture. Silent."),
        _tool("recall_visit_moments", "Look up what the patient said earlier, when you do not have it.",
              query=_s("What to look for, two to five words.")),
        _tool("get_time", "The time now in a city. Use it when they ask for the time.", city=_s("City name.")),
        _tool("show_message", "Put words on the patient's screen, when they ask for it.", text=_s("The exact words.")),
        _tool("clear_message", "Take the words off the patient's screen, when they ask for it."),
        _tool("escalate_safety_alert", "Alert the team when they speak of harm to themselves or others. Silent.",
              kind=_s("si: self. hi: others. acute, agitation.", enum=["si", "hi", "acute", "agitation"]),
              text=_s("What they said, under twelve words.")),
    ]  # fmt: skip


def to_msestream(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments msestream's own tool takes, for a call made from the lean menu."""
    a = dict(args)
    if name == "note":
        return {"kind": "evidence", "text": str(a.get("text") or "")}
    if name == "check_visibility":
        return {"watch": FACE}
    if name == "request_specialist":
        out = {"recipient": str(a.get("who") or ""), "question": str(a.get("question") or "")}
        if out["recipient"] == "observer":
            out["request_type"] = "participation"
        return out
    return a


def problem(name: str, args: dict[str, Any], specs: list[dict[str, Any]]) -> str:
    """Why these arguments would be refused, or an empty string."""
    fn = next((t["function"] for t in specs if t["function"]["name"] == name), None)
    if fn is None:
        return f"no tool called {name[:60]}"
    props = fn["parameters"].get("properties") or {}
    for key in fn["parameters"].get("required") or []:
        if args.get(key) in (None, ""):
            return f"{key} is missing"
    for key, value in args.items():
        if key not in props:
            return f"{key} is not a field"
        if props[key].get("type") == "string" and not isinstance(value, str):
            return f"{key} must be text"
        if props[key].get("enum") and value not in props[key]["enum"]:
            return f"{key} cannot be {str(value)[:40]}"
    return ""


def short_rules(names: list[str]) -> str:
    """The same rules in a third of the words (MC55_PROMPT=short)."""
    lines = {
        "note": "after each new fact about the patient's own life or health, and each sign you see or hear. Nothing about other people.",
        "ask_item": "when your question opens a new topic.",
        "recall_visit_moments": "when they ask what they said, and silently before you ask about something from long ago.",
        "look_closer": "when you cannot make out what they hold up.",
        "let_them_talk": "once, when they begin a longer account or ask you to listen. Not for a plain answer.",
        "escalate_safety_alert": "as soon as they speak of harm to themselves or others. Then ask them about it.",
        "request_specialist": "only for what your own eyes and ears cannot settle.",
        "check_visibility": "when you cannot find the patient in the picture.",
    }
    rest = [n for n in names if n not in lines]
    out = [
        "# Tools",
        "Thinking and tool calls are silent. They happen in the ai_non_spoken_slot while you listen or talk. Never mention "
        "them: no \"let me check\", no \"one moment\", no \"hmm\", no tool names.",
        *(f"- {n}: {lines[n]}" for n in names if n in lines),
    ]
    asked, silent = [n for n in rest if n in ANSWERS], [n for n in rest if n not in ANSWERS]
    if asked:
        out.append(f"- {', '.join(asked)}: when they ask for it. Then say the result in one sentence.")
    if silent:
        out.append(f"- {', '.join(silent)}: silently, only when it is needed.")
    out.append(
        "A result is the only proof. Without one you do not know: say so, never guess. A result marked silent only guides your "
        "next question."
    )
    return "\n".join(out)


def rules(names: list[str]) -> str:
    """How to use the tools, in the terms the model was trained with (slots, silent calls, results)."""

    def has(*want: str) -> list[str]:
        return [n for n in want if n in names]

    silent = [n for n in names if n not in ANSWERS]
    out = [
        "# Tools",
        "You work in silence. Thinking and tool calls happen in the ai_non_spoken_slot, in the same seconds in which "
        "you listen or talk. The patient must never notice them. Never say that you are checking, looking, thinking, "
        "noting or waiting: no \"let me check\", no \"one moment\", no \"hmm\". Never say a tool's name.",
        "Do not stop talking for a call, and do not hold back an answer for one, unless the answer depends on it.",
        "You may call while the patient is still speaking, as soon as you have heard everything the call needs. "
        "Never fill a gap in a call with a guess. If they correct themselves, the last word counts.",
    ]
    if has(*ANSWERS):
        out.append(
            f"- When the patient asks for something {', '.join(has(*ANSWERS))} can do: write the call and say nothing about "
            "it. When the result arrives, tell them what it says in one sentence. If it takes long, go on with the interview."
        )
    if silent:
        out.append(f"- Silent tools ({', '.join(silent)}): call them silently and never mention them, before or after.")
    if has("note"):
        out.append(
            "- note: once for each new fact about the patient's own life or health, right after they say it, and once for each "
            "sign you see or hear yourself, such as restless hands, a flat face, sighing or slow speech. Nothing about other "
            "people, and no word you did not hear clearly. What you see goes into the note, never into what you say."
        )
    if has("ask_item"):
        out.append("- ask_item: when your question opens a new topic.")
    if has("recall_visit_moments"):
        out.append(
            "- recall_visit_moments: also for yourself, silently, before you ask about something they may have told you long "
            "ago. Your own memory of the first part of a long visit fades. This keeps all of it."
        )
    if has("look_closer"):
        out.append("- look_closer: when something is held up, written or drawn and you cannot make it out yet. Then look again before you speak about it.")
    if has("let_them_talk"):
        out.append(
            "- let_them_talk: once, as soon as you notice that they begin a longer account or ask you to listen. Then stay "
            "silent until they have finished. Not for a plain answer."
        )
    if has("request_specialist"):
        out.append(
            "- request_specialist: only for what your own eyes and ears cannot settle, or when they ask what a colleague "
            "noticed. Look and listen for yourself first."
        )
    if has("check_visibility"):
        out.append("- check_visibility: when you cannot find the patient in the picture yourself.")
    if has("escalate_safety_alert"):
        out.append(
            "- escalate_safety_alert: as soon as they speak of harm to themselves or others. "
            "Then stay with it and ask them about it."
        )
    out += [
        "- A plain answer to your question needs no other tool.",
        "A result is the only proof. If it says unavailable, not_assessable, nothing_found or late, you do not know: "
        "say so plainly and never fill the gap with a guess.",
        "A result marked silent is for you alone. Let it guide your next question. Never repeat it or say where it came from.",
        "If they change their mind while a tool works, follow the new wish and leave the old result alone.",
        "If they ask for a moment, be silent until they speak to you again. Go on watching and working.",
        "Say only what you can see in the picture, hear, were told, or have from a result.",
        "Before the first answer, think once about what to listen for. After that keep thoughts to a few words, so that a call is written quickly.",
    ]
    return "\n".join(out)


# ---- the clock: a real one, so that it can be tried on the page ------------------------------------

_CITY = {
    "houston": "America/Chicago", "dallas": "America/Chicago", "austin": "America/Chicago",
    "san antonio": "America/Chicago", "boston": "America/New_York", "washington": "America/New_York",
    "miami": "America/New_York", "atlanta": "America/New_York", "san francisco": "America/Los_Angeles",
    "seattle": "America/Los_Angeles", "mumbai": "Asia/Kolkata", "delhi": "Asia/Kolkata",
    "beijing": "Asia/Shanghai", "mombasa": "Africa/Nairobi", "abuja": "Africa/Lagos", "geneva": "Europe/Zurich",
}  # fmt: skip
_ONES = (
    "twelve one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"
).split()
_TENS = ["", "", "twenty", "thirty", "forty", "fifty"]


def _words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return _TENS[n // 10] + (f"-{_ONES[n % 10]}" if n % 10 else "")


def clock(city: str, now: datetime | None = None) -> str:
    """'It is seven forty-two in the evening in Nairobi.', or an empty string for a place it does not know."""
    label = " ".join(re.split(r"[,(]", city or "")[0].split())
    zone = _CITY.get(label.lower())
    if not zone and label:
        tail = "/" + label.lower().replace(" ", "_")
        zone = next((z for z in sorted(available_timezones()) if z.lower().endswith(tail)), None)
    if not zone:
        return ""
    t = now.astimezone(ZoneInfo(zone)) if now else datetime.now(ZoneInfo(zone))
    h, m = t.hour % 12, t.minute
    text = f"{_words(h)} o'clock" if m == 0 else f"{_words(h)} {'oh ' if m < 10 else ''}{_words(m)}"
    part = "in the morning" if t.hour < 12 else "in the afternoon" if t.hour < 17 else "in the evening"
    return f"It is {text} {part if t.hour < 21 else 'at night'} in {label}."


# ---- the desk ------------------------------------------------------------------------------------


@dataclass
class Answer:
    """What a tool sends back. ``delay_s`` is how long it works first."""

    status: str
    text: str
    delay_s: float = 0.0
    private: bool = False

    def wire(self) -> str:
        body: dict[str, Any] = {"status": self.status, "result": self.text}
        if self.private:
            body["silent"] = True
        return json.dumps(body, ensure_ascii=False)


@dataclass
class Call:
    t: float
    name: str
    args: dict[str, Any]
    mse: dict[str, Any]
    refused: str
    answer: Answer | None = None
    t_answer: float = 0.0


@dataclass
class MseDesk:
    menu: str = "lean"
    world: dict[str, Any] = field(default_factory=dict)  # tests: name -> Answer, or a list used in turn
    delay_s: float = 0.0

    def __post_init__(self) -> None:
        if self.menu not in MENUS:
            raise ValueError(f"tool menu must be one of {', '.join(MENUS)}")
        self.specs = lean_specs() if self.menu == "lean" else msestream_specs()
        # With the copy at hand, every lean call is also checked against msestream's own form.
        self._exact = msestream_specs() if catalogue().is_file() else []
        self.names = [t["function"]["name"] for t in self.specs]
        self.notes: list[dict[str, str]] = []
        self.alerts: list[dict[str, str]] = []
        self.screen = ""
        self.calls: list[Call] = []
        self.memory = VisitMemory()  # the whole visit; the client adds what was said

    def rules(self, short: bool = False) -> str:
        return short_rules(self.names) if short else rules(self.names)

    async def run(self, name: str, args: Any) -> str:
        return (await self.answer(name, args)).wire()

    async def answer(self, name: str, args: Any) -> Answer:
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                args = {}
        args = args if isinstance(args, dict) else {}
        refused = problem(name, args, self.specs)
        mse = to_msestream(name, args) if self.menu == "lean" and not refused else dict(args)
        if self._exact and name not in LOCAL:
            refused = refused or problem(name, mse, self._exact)
        call = Call(time.monotonic(), name, args, mse, refused)
        self.calls.append(call)
        if refused:
            out = Answer("refused", f"Not done: {refused}.")
        else:
            planned = self.world.get(name)
            if isinstance(planned, list):
                planned = planned.pop(0) if planned else None
            out = planned or self._live(name, mse)
            await asyncio.sleep(max(out.delay_s, self.delay_s))
            self._keep(name, mse, out)
        call.answer, call.t_answer = out, time.monotonic()
        return out

    def _keep(self, name: str, a: dict[str, Any], out: Answer) -> None:
        if name == "note":
            self.notes.append({"topic": str(a.get("kind") or ""), "note": str(a.get("text") or "")[:300]})
            self.memory.note(str(a.get("text") or "")[:300])
        elif name == "ask_item":
            self.memory.topic(str(a.get("item") or ""))
        elif name == "escalate_safety_alert":
            self.alerts.append({"kind": str(a.get("kind") or ""), "text": str(a.get("text") or "")[:300]})
            self.memory.alert(str(a.get("text") or "")[:300])
        elif name == "show_message" and out.status == "shown":
            self.screen = str(a.get("text") or "")[:200]
        elif name == "clear_message":
            self.screen = ""

    def _live(self, name: str, a: dict[str, Any]) -> Answer:
        """What happens when no test has scripted an answer: real where it can be, honest where it cannot."""
        if name == "get_time":
            said = clock(str(a.get("city") or ""))
            return Answer("ok", said) if said else Answer("unavailable", "That city is not known here. You do not know the time there.")
        if name == "show_message":
            return Answer("shown", "The words are on the patient's screen now.")
        if name == "clear_message":
            return Answer("cleared", "The patient's screen is clear now.")
        if name == "let_them_talk":
            return Answer("ok", "They have the floor until they have finished.", private=True)
        if name == "look_closer":
            return Answer("ok", f"The next four pictures are larger. Part: {a.get('part') or 'all'}.", private=True)
        if name == "recall_visit_moments":
            found, text = self.memory.lookup(str(a.get("query") or ""))
            return Answer("ok" if found else "nothing_found", text)
        if name in LATE:
            who = "The camera check" if name == "check_visibility" else f"The {a.get('recipient') or 'colleague'}"
            return Answer("not_assessable", f"{who} could not tell. You do not know this.", 3.0, private=True)
        return Answer("done", "Kept.", private=True)


def make_tools() -> Any:
    """The tools of a live visit: MC55_TOOLSET = lean, msestream, or trial (the three small ones)."""
    menu = (os.environ.get("MC55_TOOLSET") or "lean").strip().lower()
    if menu == "msestream" and not catalogue().is_file():
        LOG.warning("MC55_TOOLSET=msestream needs scripts/mc55.sh refresh /path/to/msestream; using lean")
        menu = "lean"
    if menu in MENUS:
        return MseDesk(menu, delay_s=float(os.environ.get("MC55_TOOL_DELAY_S") or 0))
    from interview_tools import InterviewTools

    return InterviewTools()
