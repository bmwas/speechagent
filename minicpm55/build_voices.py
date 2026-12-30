"""Prepare the SophonV2 voices for MiniCPM-o 5.5: voices/ID/source.wav -> ref.wav + prompt_cache.gguf."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("MC55_DIR", "/models/minicpm55"))
CONVERT = Path(os.environ.get("MC55_CONVERT", "/src/tools/omni/convert"))
RATE = 16000
MAX_S = 10.0
STEPS = 5  # the published 4-bit voice files use five steps; a ten-step file will not load


def trim(audio: np.ndarray, max_s: float = MAX_S) -> np.ndarray:
    """Cut an over-long clip at the quietest moment of its last 1.5 s, never inside a word if avoidable."""
    limit = int(max_s * RATE)
    if len(audio) <= limit:
        return audio
    win = RATE // 25
    starts = range(limit - int(1.5 * RATE), limit - win, win // 4)
    best = min(starts, key=lambda i: float(np.mean(audio[i : i + win] ** 2)))
    return audio[: best + win // 2]


def main() -> int:
    import soundfile as sf

    todo = [
        d for d in sorted((ROOT / "voices").glob("*"))
        if (d / "source.wav").is_file() and not (d / "prompt_cache.gguf").is_file()
    ]  # fmt: skip
    if not todo:
        print("every imported voice is already prepared")
        return 0
    import torch
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available():
        print("no CUDA device in this container", file=sys.stderr)
        return 1
    sys.path.insert(0, str(CONVERT))
    from convert_o5_t2w import write_prompt
    from stepaudio2.token2wav import Token2wav

    assets = ROOT / "voice-assets"
    snapshot_download(
        "openbmb/MiniCPM-o-5_5", local_dir=str(assets), allow_patterns=["assets/token2wav_causal_vocoder/*"]
    )
    model = Token2wav(assets / "assets/token2wav_causal_vocoder", float16=False, n_timesteps=STEPS)
    for folder in todo:
        audio, rate = sf.read(str(folder / "source.wav"), dtype="float32", always_2d=True)
        if rate != RATE:
            print(f"{folder.name}: expected {RATE} Hz, found {rate}", file=sys.stderr)
            return 1
        audio = trim(audio.mean(axis=1))
        ref = folder / "ref.wav"
        sf.write(str(ref), audio, RATE, subtype="PCM_16")
        model.set_stream_cache(str(ref))
        speaker = model.cache[str(ref)][2]
        part = folder / "prompt_cache.part"
        write_prompt(part, model.stream_cache, speaker, steps=STEPS)
        part.rename(folder / "prompt_cache.gguf")
        print(f"{folder.name}: {len(audio) / RATE:.2f} s, done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
