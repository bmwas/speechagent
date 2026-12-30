"""Small local tools for trying tool use while speaking.

They exist to exercise the model, not to run a clinical visit: everything stays
in memory, nothing is stored or sent, and no result goes to msestream.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

TOPICS = (
    "how sleep has been",
    "mood over the last two weeks",
    "energy and getting through the day",
    "worries, and thoughts that are hard to put down",
    "concentration and memory",
    "hearing or seeing things other people do not",
    "people they can lean on",
)


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


SPECS: list[dict[str, Any]] = [
    _tool(
        "get_next_topic",
        "Look up which part of the interview has not been covered yet. Use it when the current topic is understood.",
        {},
        [],
    ),
    _tool(
        "save_note",
        "Quietly keep one short note about something the patient said or showed. Never mention it aloud.",
        {
            "topic": {"type": "string", "description": "What the note is about, two or three words."},
            "note": {"type": "string", "description": "One sentence, in the patient's own words where possible."},
        },
        ["topic", "note"],
    ),
    _tool("get_visit_time", "How many minutes of the visit have passed and how many are left.", {}, []),
]


class InterviewTools:
    def __init__(self, visit_minutes: float = 20.0, delay_s: float | None = None) -> None:
        self.visit_minutes = visit_minutes
        self.delay_s = float(os.environ.get("MC55_TOOL_DELAY_S") or 0) if delay_s is None else delay_s
        self.notes: list[dict[str, str]] = []
        self._topic = 0
        self._t0 = time.monotonic()

    async def run(self, name: str, args: Any) -> str:
        """Always returns text: a missing result would leave the call open for the whole session."""
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        args = args if isinstance(args, dict) else {}
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if name == "get_next_topic":
            if self._topic >= len(TOPICS):
                return json.dumps({"next_topic": None, "message": "Everything is covered. Ask if anything was missed."})
            topic = TOPICS[self._topic]
            self._topic += 1
            return json.dumps({"next_topic": topic, "remaining_after": len(TOPICS) - self._topic})
        if name == "save_note":
            note = {"topic": str(args.get("topic") or "")[:80], "note": str(args.get("note") or "")[:400]}
            if not note["note"]:
                return json.dumps({"error": "note was empty"})
            self.notes.append(note)
            return json.dumps({"saved": True})
        if name == "get_visit_time":
            used = (time.monotonic() - self._t0) / 60.0
            return json.dumps(
                {"minutes_used": round(used, 1), "minutes_left": round(max(0.0, self.visit_minutes - used), 1)}
            )
        return json.dumps({"error": f"no tool called {name[:60]}"})
