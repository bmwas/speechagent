#!/usr/bin/env bash
# MiniCPM-o 5.5 in speechagent.  Run on the GPU server, from anywhere.
#
#   scripts/mc55.sh check                      look, change nothing
#   scripts/mc55.sh setup  /path/to/msestream  build, download, copy the SophonV2 voices (once)
#   scripts/mc55.sh voices [/path/to/msestream] prepare the voices (once; needs 6 GB free on the Ada)
#   scripts/mc55.sh up                         start it; the page is the usual https://SERVER:6173/patient
#   scripts/mc55.sh refresh [/path/to/msestream] after a code change: rebuild agent and page, keep the model
#                                              loaded, fetch OpenBMB's instructions for silent work; with the
#                                              path, also copy msestream's tool list
#   scripts/mc55.sh mode tools|plain           with or without thinking and tools
#   scripts/mc55.sh voice NAME                 change voice (the page can do this too)
#   scripts/mc55.sh test [quick|all|NAME...]   scripted tests; close the page first
#   scripts/mc55.sh test silent senses mind desk   49 cases, see docs/MINICPM55_CASES.md; --repeat 1 is quicker
#   scripts/mc55.sh test silent:scribe,behind  only these; silent_full = with msestream's own tool list
#   scripts/mc55.sh test styles speed          which wording works best in silence; what thinking costs
#   scripts/mc55.sh rehearse [chatty|idle|bad] the cases with a scripted stand-in: what to expect, no GPU
#   scripts/mc55.sh test-sophon [NAME...]      the same tests against SophonV2, with msestream running
#   scripts/mc55.sh status | logs | down
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=models/minicpm55
CTL=http://127.0.0.1:22455

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
dc() { docker compose --env-file .env --env-file minicpm55.env -f docker-compose.yml -f docker-compose.minicpm55.yml "$@"; }
setup_dc() { COMPOSE_PROFILES=minicpm55,minicpm55-setup dc "$@"; }
setting() { local v; v="$(grep -hE "^$1=" .env minicpm55.env 2>/dev/null | tail -n1 | cut -d= -f2-)" || true; echo "${!1:-${v:-$2}}"; }
ctl() { curl -fsS --noproxy 127.0.0.1 -m 10 "$@"; }

gpu() { nvidia-smi -i "$(setting ADA_GPU_INDEX 1)" --query-gpu="$1" --format=csv,noheader,nounits | head -n1 | xargs; }
engine_up() { [ -n "$(docker ps -q --filter name=speechagent-minicpm55-engine)" ]; }
# #region agent log
_dbg() {
  python3 - "$1" "$2" "$3" <<'PY' || true
import json, os, sys, time, urllib.request
hid, msg, data = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    payload = json.loads(data)
except Exception:
    payload = {"raw": data}
rec = {"sessionId": "19b8be", "hypothesisId": hid, "location": "scripts/mc55.sh", "message": msg, "data": payload, "timestamp": int(time.time() * 1000), "runId": os.environ.get("DEBUG_RUN_ID", "pre-fix")}
line = json.dumps(rec) + "\n"
for p in ("/home/benson/Downloads/speechagent/.cursor/debug-19b8be.log", "/tmp/debug-19b8be.log"):
    try:
        open(p, "a").write(line)
    except Exception:
        pass
try:
    req = urllib.request.Request("http://127.0.0.1:7859/ingest/c2ccdf04-f488-4a28-ad63-9abfd2818982", data=line.encode(), headers={"Content-Type": "application/json", "X-Debug-Session-Id": "19b8be"}, method="POST")
    urllib.request.urlopen(req, timeout=1)
except Exception:
    pass
PY
}
_probe_agent_code() {
  local where="$1" out=""
  if [ "$where" = exec ]; then
    out="$(dc exec -T agent python -c 'import os,mc55_bench; print(mc55_bench.__file__); print("Person", hasattr(mc55_bench,"Person")); print("scenes", os.path.exists("/app/mc55_scenes.py")); print("cases", os.path.exists("/app/mse_cases.py")); print("silent", "silent" in open(mc55_bench.__file__).read())' 2>&1 || true)"
  else
    out="$(dc run --rm --no-deps -T agent python -c 'import os,mc55_bench; print(mc55_bench.__file__); print("Person", hasattr(mc55_bench,"Person")); print("scenes", os.path.exists("/app/mc55_scenes.py")); print("cases", os.path.exists("/app/mse_cases.py")); print("silent", "silent" in open(mc55_bench.__file__).read())' 2>&1 || true)"
  fi
  _dbg A "container bench probe" "$(python3 -c 'import json,sys; print(json.dumps({"where":sys.argv[1],"probe":sys.argv[2],"host_scenes":__import__("os").path.exists("agent/src/mc55_scenes.py"),"host_cases":__import__("os").path.exists("agent/src/mse_cases.py"),"host_silent":"silent senses mind desk" in open("agent/src/mc55_bench.py").read()}))' "$where" "$out")"
  printf 'DEBUG bench probe (%s):\n%s\n' "$where" "$out" >&2
}
# #endregion

check() {
  local bad=0 v
  for t in docker nvidia-smi curl sha256sum; do command -v "$t" >/dev/null || { echo "missing: $t"; bad=1; }; done
  [ "$bad" = 0 ] || die "install what is missing first"
  docker info >/dev/null 2>&1 || die "Docker is not reachable as this user"
  v="$(docker compose version --short 2>/dev/null | tr -d v)"
  [ "$(printf '%s\n' 2.24.0 "$v" | sort -V | head -n1)" = 2.24.0 ] || die "Docker Compose 2.24 or newer is needed, found '${v:-none}'"
  [ -f .env ] || die ".env is missing"
  dc config -q || die "the Compose files do not fit together (message above)"
  local name total free disk
  name="$(gpu name)"; total="$(gpu memory.total)"; free="$(gpu memory.free)"
  disk="$(df -Pk . | awk 'NR==2{print int($4/1048576)}')"
  echo "card  : $name, ${total} MB, ${free} MB free"
  echo "disk  : ${disk} GB free here"
  [ "$total" -ge 47000 ] || die "ADA_GPU_INDEX=$(setting ADA_GPU_INDEX 1) is not a 48 GB card. Run nvidia-smi -L and fix it in .env."
  if [ ! -d "$DIR/gguf" ] && [ "$disk" -lt 90 ]; then echo "note  : setup can need about 90 GB (images, download, one rewrite of the model)"; fi
  local held; held="$(docker ps --format '{{.Names}}' | grep -iE 'sophon|interviewer-engine|observer-engine|model-server|minicpm-worker' || true)"
  [ -z "$held" ] || printf 'running now, possibly on this card:\n%s\n' "$held"
}

import_voices() {
  local src="$1/mouth/cosyvoice/voices" sum f id
  [ -d "$src" ] || die "no voices at $src. Give the path of your msestream folder."
  while read -r sum f; do
    [ -f "$src/$f" ] || die "$src/$f is missing"
    [ "$(sha256sum "$src/$f" | cut -d' ' -f1)" = "$sum" ] || die "$f is not the recording SophonV2 was checked with"
    id="${f%.wav}"; mkdir -p "$DIR/voices/$id"
    cmp -s "$src/$f" "$DIR/voices/$id/source.wav" || { cp "$src/$f" "$DIR/voices/$id/source.wav"; rm -f "$DIR/voices/$id/prompt_cache.gguf"; }
  done < minicpm55/voices.sha256
  echo "copied and checked: $(cut -c67- minicpm55/voices.sha256 | tr '\n' ' ')"
}

# msestream is private and this repository is public, so its tool list goes to models/, which git ignores.
copy_tools() {
  local src; src="$(cd "$1" 2>/dev/null && pwd)" || die "no folder $1"
  [ -f "$src/mouth/voice/sophon_tools.py" ] || die "$src does not look like msestream"
  mkdir -p "$DIR"
  dc run --rm --no-deps -T -e MSE_COMMIT="$(git -C "$src" rev-parse --short HEAD 2>/dev/null || echo unknown)" \
    -v "$src:/msestream:ro" -v "$PWD/$DIR:/copy" agent python mse_tools_copy.py /msestream /copy/msestream_tools.json |
    grep -E '^copied' || die "msestream's tool list could not be copied"
}

# OpenBMB's own instructions for the silent lane, from a fixed commit of its public demo, checked by hash.
copy_protocol() {
  mkdir -p "$DIR"
  dc run --rm --no-deps -T -v "$PWD/$DIR:/copy" agent python duplex_style.py /copy/protocol.txt | grep -E '^copied' ||
    echo "copied nothing: the built-in short instructions are used"
}

wait_ready() {
  local i s last=""
  for ((i = 0; i < 600; i++)); do
    s="$(ctl "$CTL/health" 2>/dev/null || true)"
    case "$s" in
      *'"ready": true'*) echo "$s"; return 0 ;;
      *'"phase": "failed"'*) echo "$s"; tail -n 30 "$DIR/logs/engine.log" 2>/dev/null || true; die "the engine gave up. Full log: $DIR/logs/engine.log" ;;
    esac
    [ "$s" = "$last" ] || { echo "${s:-waiting for the engine container}"; last="$s"; }
    sleep 2
  done
  die "not ready after 20 minutes. Run: scripts/mc55.sh logs"
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  check) check ;;
  setup)
    [ $# -ge 1 ] || die "usage: scripts/mc55.sh setup /path/to/msestream"
    check
    mkdir -p "$DIR/voices" mc55-results
    import_voices "$1"
    say "Building the engine (first time 15 to 40 minutes)"; setup_dc build minicpm55-engine
    say "Building the voice tool and the agent";             setup_dc build minicpm55-voices agent frontend
    copy_protocol
    copy_tools "$1"
    say "Downloading the model (about 25 GB)";                setup_dc run --rm --no-deps minicpm55-prepare
    say "Setup finished. Next: scripts/mc55.sh voices"
    ;;
  voices)
    [ $# -eq 0 ] || { mkdir -p "$DIR/voices"; import_voices "$1"; }
    [ -d "$DIR/voices" ] || die "run setup first"
    if [ "$(gpu memory.free)" -lt 6500 ]; then
      die "$(gpu memory.free) MB free on the Ada; this needs about 6 GB for two minutes. Stop SophonV2 (or scripts/mc55.sh down) when no visit is open, then run this again."
    fi
    setup_dc run --rm --no-deps minicpm55-voices
    ;;
  up)
    check
    [ -d "$DIR/gguf" ] || die "run setup first"
    ls "$DIR"/voices/*/prompt_cache.gguf >/dev/null 2>&1 || echo "note  : no SophonV2 voice prepared yet; it will speak with its bundled voice"
    mkdir -p mc55-results
    if engine_up; then
      FREE_ADA_GPU=0 dc up -d   # already ours; do not clear the card under it
    else
      others="$(docker ps --format '{{.Names}}' | grep -vE '^speechagent-' | grep -iE 'sophon|engine|vllm|sglang' || true)"
      echo
      echo "This clears the Ada first: every other container using that card is stopped (SophonV2 too)."
      [ -z "$others" ] || printf 'Candidates running now:\n%s\n' "$others"
      if [ "${MC55_YES:-0}" != 1 ]; then read -r -p "No visit open, go ahead? [y/N] " a; [ "$a" = y ] || die "nothing was changed"; fi
      [ -f mc55-results/running-before.txt ] || docker ps --format '{{.Names}}' | sort > mc55-results/running-before.txt
      dc up -d --build
    fi
    wait_ready
    say "Ready: https://$(setting MSE_LAN_IP SERVER):$(setting FRONTEND_PORT 6173)/patient"
    ;;
  refresh)
    [ $# -eq 0 ] || [ -d "$1" ] || die "no folder $1"
    dc build agent frontend
    copy_protocol
    [ $# -eq 0 ] || copy_tools "$1"
    if engine_up; then
      dc up -d --no-deps agent frontend
      wait_ready
      say "Agent and page rebuilt; the model stayed loaded. Reload the page."
    else
      say "Agent and page rebuilt. 5.5 is not running: scripts/mc55.sh up"
    fi
    ;;
  mode)
    case "${1:-}" in tools|plain) ;; *) die "usage: scripts/mc55.sh mode tools|plain" ;; esac
    ctl -H 'Content-Type: application/json' -d "{\"mode\":\"$1\"}" "$CTL/config"; echo; wait_ready ;;
  voice)
    [[ "${1:-}" =~ ^[a-z0-9_-]+$ ]] || die "usage: scripts/mc55.sh voice NAME"
    ctl -H 'Content-Type: application/json' -d "{\"voice\":\"$1\"}" "$CTL/config" || die "that voice is not prepared"; echo; wait_ready ;;
  test) engine_up || die "start it first: scripts/mc55.sh up"; _probe_agent_code exec; dc exec -T agent python mc55_bench.py "${@:-quick}" ;;
  rehearse)
    mkdir -p mc55-results
    _probe_agent_code run
    dc run --rm --no-deps -T -v "$PWD/agent/tests:/app/tests:ro" agent python tests/rehearse.py "$@" ;;
  test-sophon)
    mkdir -p mc55-results
    dc run --rm --no-deps -T -e SOPHON_WS="${SOPHON_WS:-ws://127.0.0.1:8040/v1/realtime}" agent python mc55_bench.py --target sophon "${@:-quick}" ;;
  status) ctl "$CTL/health" || echo "engine not running"; echo; dc ps ;;
  logs) dc logs --tail 80 minicpm55-engine agent; echo "engine log: $DIR/logs/engine.log" ;;
  down)
    dc down
    echo "Stopped. Containers that were running before (docker start NAME to bring one back):"
    if [ -f mc55-results/running-before.txt ]; then
      comm -23 mc55-results/running-before.txt <(docker ps --format '{{.Names}}' | sort) | grep -v '^speechagent-' || echo "  none"
      rm -f mc55-results/running-before.txt
    fi
    ;;
  *) sed -n '2,19p' scripts/mc55.sh ;;
esac
