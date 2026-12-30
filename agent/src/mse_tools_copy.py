"""Copy the tool list of msestream's live interviewer, for the desk_full test.

    scripts/mc55.sh refresh /path/to/msestream      runs this inside the agent container

It asks msestream's own code for the menu, with the switches of its .env.example (chart reads
off, screen and clock on, rubric tools on). The copy lands in models/minicpm55, which git
ignores: msestream is private and this repository is public.
"""

import json
import os
import sys
from pathlib import Path

SWITCHES = {"SOPHON_SPINE_READS_LIVE": "0", "MSE_DEMO_TOOLS": "1", "SOPHON_HOUSE_SLOT_LIVE": "1"}


def main(root: str, out: str) -> int:
    os.environ.update(SWITCHES)
    sys.path[:0] = [root, f"{root}/mouth", f"{root}/services"]
    from voice.sophon_tools import tools_for_phase

    tools = []
    for t in tools_for_phase(phase="interview"):
        fn = t.get("function") or t
        tools.append({"type": "function", "function": {k: fn[k] for k in ("name", "description", "parameters")}})
    commit = os.environ.get("MSE_COMMIT") or "unknown"
    text = json.dumps({"commit": commit, "switches": SWITCHES, "tools": tools}, indent=1)
    Path(out).write_text(text + "\n", encoding="utf-8")
    print(f"copied {len(tools)} tools from msestream {commit}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
