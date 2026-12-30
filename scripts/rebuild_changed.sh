#!/usr/bin/env bash
# Rebuild or recreate only the speechagent services that a code change needs.
# Same as scripts/start_speechagent.sh rebuild. MiniCPM-o 5.5 stays the default;
# the engine stays loaded unless you pass --no-cache.
#
#   scripts/rebuild_changed.sh
#   scripts/rebuild_changed.sh --no-cache
#   scripts/rebuild_changed.sh --backend vllm
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/scripts/start_speechagent.sh" rebuild "$@"
