#!/usr/bin/env python3
"""Do the docs still match the code?  python3 docs/check.py   (no packages needed)

Fails on: a dead link or anchor; a setting, trace event, script, HTTP endpoint or mc55.sh command that is
in the code and on no page; a diagram that is broken, or that ignores "reduce motion".
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
TEXT = {p: p.read_text(encoding="utf-8") for p in PAGES}
ALL = "\n".join(TEXT.values())
# Set by Docker, Compose or the engine image, or only used inside a build. Nobody types them.
INTERNAL = {
    "AGENT_RECURSION_LIMIT", "HF_HOME", "HOSTNAME", "MC55_CONTROL_PORT", "MC55_CONVERT", "MC55_ENGINE_BIN",
    "MC55_ENGINE_PORT", "MC55_RUN", "MC55_TREE", "MSE_COMMIT", "NATIVE_WORKER_URL", "PORT",
}  # fmt: skip
bad: list[str] = []


def code(*patterns: str) -> dict[Path, str]:
    files = {f for pat in patterns for f in ROOT.glob(pat) if "node_modules" not in f.parts}
    return {f: f.read_text(encoding="utf-8", errors="ignore") for f in sorted(files)}


def missing(kind: str, names: set[str]) -> None:
    for name in sorted(names):
        if not re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", ALL):
            bad.append(f"{kind} on no page: {name}")


def anchor(title: str) -> str:
    title = re.sub(r"[`*]|\[([^]]*)\]\([^)]*\)", r"\1", title.strip().lower())
    return re.sub(r"[^\w\- ]", "", title).replace(" ", "-")


def anchors(page: Path) -> set[str]:
    body = re.sub(r"(?ms)^```.*?^```", "", page.read_text(encoding="utf-8"))
    return {anchor(t) for t in re.findall(r"(?m)^#+ (.+)$", body)}


for page, text in TEXT.items():
    for target in re.findall(r"\]\(([^)\s]+)\)", re.sub(r"(?ms)^```.*?^```", "", text)):
        if target.startswith(("http:", "https:", "mailto:")):
            continue
        name, _, part = target.partition("#")
        to = (page.parent / name).resolve() if name else page
        if not to.exists():
            bad.append(f"{page.name}: dead link {target}")
        elif part and to.suffix == ".md" and part not in anchors(to):
            bad.append(f"{page.name}: no such heading {target}")

py = code("agent/src/*.py", "minicpm55/*.py", "admin-ui/*.py", "obs/*.py")
env = {
    name for s in py.values()
    for name in re.findall(r"(?:environ(?:\.get|\.setdefault)?[\[(]|getenv\(|_env\w*\(|_flag\()\s*\"([A-Z][A-Z0-9_]+)\"", s)
}  # fmt: skip
for f in (".env", "minicpm55.env"):
    env |= set(re.findall(r"(?m)^([A-Z][A-Z0-9_]+)=", (ROOT / f).read_text(encoding="utf-8")))
missing("setting", env - INTERNAL)

events = {
    name for s in py.values()
    for name in re.findall(r"(?:trace\w*|_trace|_bench_trace|_sa_trace|_t|emit|StreamMeter)\(\s*(?:\"[\w-]+\",\s*)?\"([a-z0-9_]+(?:\.[a-z0-9_]+)+)\"", s)
}  # fmt: skip
for f in ("minicpm55.py", "captions.py", "tool_chart.py"):
    events |= {f"mc55.{n}" for n in re.findall(r"(?:_note|_log)\(\s*\"([a-z_]+)\"", py[ROOT / "agent/src" / f])}
missing("event", events)

missing("script", {f.name for f in (ROOT / "scripts").iterdir() if f.is_file()})
missing("endpoint", set(re.findall(r"@app\.(?:get|post)\(\"([^\"]+)\"", py[ROOT / "agent/src/token_server.py"])))
shell = (ROOT / "scripts/mc55.sh").read_text(encoding="utf-8")
for cmd in re.findall(r"(?m)^  ([a-z][a-z-]*)\)", shell[shell.index('case "$cmd"'):]):
    if not re.search(rf"mc55\.sh`?[^\n]*\b{cmd}\b", ALL):
        bad.append(f"command on no page: mc55.sh {cmd}")

for f in sorted((ROOT / "docs/diagrams").glob("*.svg")):
    s = f.read_text(encoding="utf-8")
    try:
        ET.fromstring(s)
    except ET.ParseError as exc:
        bad.append(f"{f.name}: {exc}")
    if "prefers-reduced-motion" not in s or "<title" not in s or "<desc" not in s:
        bad.append(f"{f.name}: needs a title, a description and a prefers-reduced-motion rule")
    if f.name not in ALL:
        bad.append(f"{f.name}: on no page")

print("\n".join(bad) or f"docs match the code: {len(PAGES)} pages, {len(env)} settings, {len(events)} events")
sys.exit(bool(bad))
