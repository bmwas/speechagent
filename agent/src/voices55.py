"""The SophonV2 voices, for MiniCPM-o 5.5.

The same seven recordings as msestream (mouth/cosyvoice/voices). They are copied
from your msestream checkout by ``scripts/mc55.sh voices`` into the git-ignored
models folder; this public repo holds only their names and checksums.

The engine takes its timbre from one prepared file per voice, loaded when it
starts. So a voice counts as available only once that file exists, and changing
voice restarts the engine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BUNDLED = "bundled"


class Voice55NotFound(ValueError):
    pass


@dataclass(frozen=True)
class Voice55:
    id: str
    name: str
    gender: str
    blurb: str


VOICES: tuple[Voice55, ...] = (
    Voice55("prentiss", "Prentiss", "female", "American, the SophonV2 default"),
    Voice55("topeka", "Topeka", "female", "American, calm"),
    Voice55("eyre", "Eyre", "female", "American"),
    Voice55("lyra", "Lyra", "female", "American"),
    Voice55("clara", "Clara", "female", "American"),
    Voice55("lawton", "Lawton", "male", "American"),
    Voice55("maddux", "Maddux", "male", "American"),
    Voice55("own", "Own", "original", "your own recording: models/minicpm55/voices/own/source.wav"),
    Voice55(BUNDLED, "Bundled", "original", "the voice that ships with MiniCPM-o 5.5"),
)
_BY_ID = {v.id: v for v in VOICES}


def voices_dir() -> Path:
    return Path(os.environ.get("MC55_DIR", "/models/minicpm55")) / "voices"


def available() -> list[Voice55]:
    root = voices_dir()
    return [v for v in VOICES if v.id == BUNDLED or (root / v.id / "prompt_cache.gguf").is_file()]


def default_voice_id() -> str:
    ids = [v.id for v in available()]
    wanted = (os.environ.get("MC55_VOICE") or "prentiss").strip().lower()
    return wanted if wanted in ids else ids[0]


def resolve(voice_id: str | None) -> Voice55:
    raw = (voice_id or "").strip().lower() or default_voice_id()
    if raw not in _BY_ID:
        raise Voice55NotFound(f"unknown voice '{raw}'")
    if raw not in {v.id for v in available()}:
        raise Voice55NotFound(f"voice '{raw}' is not prepared yet. Run scripts/mc55.sh voices")
    return _BY_ID[raw]


def catalog_public() -> list[dict[str, Any]]:
    return [
        {"id": v.id, "name": v.name, "gender": v.gender, "blurb": v.blurb, "featured": v.id != BUNDLED}
        for v in available()
    ]
