"""What the model saw is for itself. This notices when it is about to tell the patient.

In the visit of 30 December, 20:54, it did so five times: "You coughed and covered your mouth." Each time
it had written the same thing down a moment earlier, as a silent note. So nothing has to be guessed from
the wording: a sentence to the patient that repeats a private note in words the patient never used is the
note, read out. "You wake at three every night" repeats a note as well, but in the patient's own words, and
that is good interviewing.

No list of phrases, no model, no waiting: a comparison of a few words before the first sound is played.
"""

from __future__ import annotations

import re

from visit_memory import _same, words

FRESH_S = 6.0  # a note older than this is not what it is reading out
TO_THEM = ("you", "your", "i")  # a statement to the patient starts like this, a question does not


def reads_out(saying: str, private: list[str], heard: str) -> str:
    """The private note that ``saying`` tells the patient, or an empty string."""
    opening = re.findall(r"[a-z]+", saying.lower())
    if not opening or opening[0] not in TO_THEM or not {"you", "your"} & set(opening):
        return ""
    mine, theirs = words(saying), words(heard)
    for note in reversed(private):
        seen = words(note)
        both = [w for w in mine if any(_same(w, x) for x in seen)]
        if both and not any(_same(w, x) for w in both for x in theirs):
            return note
    return ""
