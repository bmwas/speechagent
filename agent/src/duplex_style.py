"""How MiniCPM-o 5.5 is told to use its two lanes: one for speech, one for silent work.

The model decides once a second, separately for each lane: speak or listen; think, call a
tool, or do nothing. OpenBMB trained it on a small set of switches for that (their
"foreground protocol"). Their desktop agent sets them like this for work that must stay
unheard, and so does ``quiet`` here:

    cautious spoken responses     no "let me check" while it thinks or calls
    fast tool calls               a call as soon as there is a reason for one
    early response, silent lane   it may think and call while the patient is still talking
    no early response, speech     it does not talk into the patient's sentence

``quick`` answers sooner; the rules alone have to keep it from announcing its calls. ``card``
is the shorter wording from the model card. ``mc55_bench.py styles`` runs all three.

The protocol text is OpenBMB's. ``scripts/mc55.sh refresh`` fetches it from a fixed commit of
their public demo and checks it; without it, the short version below stands in.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

STYLES = ("quiet", "quick", "card")
SOURCE = (
    "https://raw.githubusercontent.com/OpenBMB/MiniCPM-o-Demo/5e58b30ca495de2ac5809ee0c6fc3f7244cf9dd2/"
    "app/assets/scene-presets/subagent/subagent_en_think/preset.jsonl"
)
SOURCE_SHA256 = "f793d1726b14a90428e673b40baa7c76cad75d6e325f7e01f49930535ff97e06"

SHORT_PROTOCOL = """You are a full-duplex Agent. Time is organized into units of about one second. Take input continuously and decide speech and silent actions separately in every unit.

[Input and Output]
- user_audio_slot: the user's speech.
- input_event_slot: tool results or standalone events.
- ai_spoken_slot: speak(the text for this unit) or listen.
- ai_non_spoken_slot: think, tool_call or no_action.
Both lanes run in parallel. Listen when nothing needs to be said; no_action when nothing needs to be done.

[Spoken Responses]
- Fast: speak as soon as you can answer.
- Cautious: finish necessary thinking first. Say nothing about thinking or calling tools; listen when you have nothing of substance to say.

[Tool Call Responses]
- Fast: call as soon as there is a reason for it.

[Early Responses]
- No early response: wait until the user has finished.
- Early response allowed: you may act before the user has finished."""

VIDEO_LINE = "- user_video_slot: one picture of the user's video for this unit."
STATE = "[Current State] {think}, {speech} spoken responses, fast tool calls, no early response for ai_spoken, early response allowed for ai_non_spoken."

# The model card's wording, with and without thinking.
CARD = (
    "You are operating in duplex Agent mode. The timeline is organized into units of approximately "
    "one second. {video}In the user_audio_slot, you receive the user's speech for the current unit. "
    "When you need to speak, make a speak decision in the ai_spoken_slot and generate the text to be "
    "spoken during the current unit; otherwise, make a listen decision. {track}In the input_event_slot, you receive "
    "tool results or other independent event information.\n"
)
CARD_TRACK = {
    "on": "You may generate think or tool_call content in the ai_non_spoken_slot. If no additional action is "
    "needed, make a no_action decision. ",
    "off": "In the ai_non_spoken_slot, you may generate tool_call content, but you must not generate think "
    "content; if no additional action is needed, generate no_action. ",
}
CARD_VIDEO = "In the user_video_slot, you receive one frame of the user's video for the current unit. "


def _file() -> Path:
    return Path(os.environ.get("MC55_DIR", "/models/minicpm55")) / "protocol.txt"


def protocol() -> str:
    try:
        return _file().read_text(encoding="utf-8").strip() or SHORT_PROTOCOL
    except OSError:
        return SHORT_PROTOCOL


def framing(style: str, think: str, camera: bool) -> str:
    """The first part of the instructions: what the slots are and how to behave in them."""
    if style == "card":
        return CARD.format(video=CARD_VIDEO if camera else "", track=CARD_TRACK[think])
    text = protocol()
    if camera:
        text = text.replace("- input_event_slot:", VIDEO_LINE + "\n- input_event_slot:", 1)
    # Without thinking, "cautious" would make it wait for every tool before it speaks.
    speech = "cautious" if style == "quiet" and think == "on" else "fast"
    return text + "\n\n" + STATE.format(think="Thinking allowed" if think == "on" else "no_think", speech=speech) + "\n"


def extract(raw: bytes) -> str:
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("the file is not the one this was written for")
    text = json.loads(raw)["system"]["segments"][0]["text"]
    return text[text.index("You are a full-duplex Agent.") : text.index("[When to Use Tools]")].strip()


def main(out: str) -> int:
    try:
        with urllib.request.urlopen(SOURCE, timeout=20) as resp:  # noqa: S310
            text = extract(resp.read(1 << 20))
    except Exception as exc:
        print(f"copied nothing: OpenBMB's protocol text could not be fetched ({exc}); the short version is used")
        return 0
    Path(out).write_text(text + "\n", encoding="utf-8")
    print(f"copied OpenBMB's protocol text ({len(text)} characters)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1]))
