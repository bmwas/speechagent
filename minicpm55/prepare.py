"""Download MiniCPM-o 5.5 (GGUF) and put it in a layout an NVIDIA card can load. Safe to run again."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "openbmb/MiniCPM-o-5_5-gguf"
QUANTS = {"Q4_K_M": 22, "Q8_0": 38}  # download size of the main file, GB
ROOT = Path(os.environ.get("MC55_DIR", "/models/minicpm55"))
TREE = Path(os.environ.get("MC55_TREE", "/opt/lco/tree"))
HERE = Path(__file__).resolve().parent


def names(quant: str) -> tuple[Path, Path]:
    return ROOT / "gguf" / f"MiniCPM-o-5_5-{quant}.gguf", ROOT / "gguf" / f"MiniCPM-o-5_5-{quant}-plain.gguf"


def model_file(quant: str) -> Path | None:
    """The file the engine should load, once prepare has finished with it."""
    src, plain = names(quant)
    if plain.is_file():
        return plain
    return src if src.is_file() and (ROOT / "gguf" / f".{quant}.standard").is_file() else None


def run(*cmd: object) -> str:
    return subprocess.run([str(c) for c in cmd], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def main() -> int:
    quant = os.environ.get("MC55_QUANT", "Q4_K_M")
    if quant not in QUANTS:
        print(f"MC55_QUANT must be one of {', '.join(QUANTS)}", file=sys.stderr)
        return 1
    if model_file(quant):
        print(f"{quant} is already prepared: {model_file(quant)}")
        return 0
    from huggingface_hub import HfApi, snapshot_download

    gguf = ROOT / "gguf"
    gguf.mkdir(parents=True, exist_ok=True)
    src, plain = names(quant)
    free = shutil.disk_usage(gguf).free / 1e9
    need = QUANTS[quant] * (1 if src.is_file() else 2) + 5
    if free < need:
        print(f"needs {need} GB free under models/, found {free:.0f} GB", file=sys.stderr)
        return 1
    sha = HfApi().model_info(REPO).sha
    print(f"Downloading {REPO} at {sha} ({quant})", flush=True)
    snapshot_download(
        REPO, revision=sha, local_dir=str(gguf),
        allow_patterns=[src.name, "audio/*", "vision/*", "tts/*", "token2wav-gguf/*"],
    )  # fmt: skip
    (ROOT / "REVISION").write_text(f"{REPO} {sha}\n")

    layout = run(sys.executable, HERE / "les_unpack.py", "check", TREE, src)
    print(f"file layout: {layout}", flush=True)
    if layout == "les":
        # Experts packed for streaming from disk on a Mac. The engine can also read this file as it
        # is, but the ordinary layout is the plain CUDA path, so rewrite it once and prove it byte for byte.
        part = plain.with_suffix(".part")
        part.unlink(missing_ok=True)
        run(sys.executable, HERE / "les_unpack.py", "unpack", TREE, src, part)
        print(run(sys.executable, TREE / "tools/moe/convert_les_gguf.py", "verify", "--model", part, "--packed", src))
        part.rename(plain)
    else:
        (gguf / f".{quant}.standard").touch()
    print(f"ready: {model_file(quant)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
