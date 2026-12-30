#!/usr/bin/env bash
# One command to start speechagent. MiniCPM-o 5.5 is the default backend.
#
#   scripts/start_speechagent.sh                 # up (5.5)
#   scripts/start_speechagent.sh all             # wipe stack+Ada, build, start 5.5
#   scripts/start_speechagent.sh rebuild         # agent + page; 5.5 model stays loaded
#   scripts/start_speechagent.sh rebuild --no-cache
#   scripts/start_speechagent.sh up --backend vllm
#   scripts/start_speechagent.sh down | status | logs
#
# Does not edit .env. 5.5 is layered via minicpm55.env the same way mc55.sh is.
set -euo pipefail
cd "$(dirname "$0")/.."

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

ACTION="up"
BACKEND="${BACKEND:-minicpm55}"
NO_CACHE=0
YES="${MC55_YES:-0}"
MSESTREAM=""
DIR=models/minicpm55
CTL=http://127.0.0.1:22455

usage() {
  cat <<'EOF'
Usage: scripts/start_speechagent.sh [all|up|rebuild|down|status|logs] [OPTIONS]

Default backend is MiniCPM-o 5.5 (minicpm55.env). .env is not edited.

Commands:
  all       Stop this stack, drain Ada, build, start, wait, print URLs
  up        Start or resume (default). Rebuilds images only if they are missing
  rebuild   Rebuild agent + page; keep the 5.5 engine loaded
            --no-cache also rebuilds the 5.5 engine, then recreates the stack
  down      Stop speechagent
  status    Engine /health (5.5) or compose ps
  logs      Recent engine + agent logs

Options:
  --backend minicpm55|vllm|native   default: minicpm55
  --msestream PATH                  voices + tool list (default: ./Downloads/msestream if it exists)
  --no-cache                        full image bake (with rebuild or all)
  --yes                             skip Ada-clear confirm (also MC55_YES=1)
  -h, --help

First visit on the GPU box:
  scripts/start_speechagent.sh all

After a code change (model stays loaded):
  scripts/start_speechagent.sh rebuild
  scripts/rebuild_changed.sh

Wipe without starting:
  scripts/wipe_speechagent.sh

5.5 tests and voices stay on scripts/mc55.sh (test, rehearse, voice, mode).
EOF
}

die() { printf "${RED}STOP: %s${NC}\n" "$*" >&2; exit 1; }
log() { printf "${GREEN}== %s${NC}\n" "$*"; }
info() { printf "${YELLOW}%s${NC}\n" "$*"; }

setting() {
  local v
  v="$(grep -hE "^$1=" .env minicpm55.env 2>/dev/null | tail -n1 | cut -d= -f2- || true)"
  echo "${!1:-${v:-$2}}"
}

default_msestream() {
  if [ -n "${MSESTREAM}" ]; then
    echo "$MSESTREAM"
    return
  fi
  if [ -d /home/benson/Downloads/msestream/mouth/cosyvoice/voices ]; then
    echo /home/benson/Downloads/msestream
    return
  fi
  echo ""
}

mc55() { MC55_YES="$YES" scripts/mc55.sh "$@"; }

dc55() {
  docker compose --env-file .env --env-file minicpm55.env \
    -f docker-compose.yml -f docker-compose.minicpm55.yml "$@"
}

dc_plain() {
  docker compose --env-file .env -f docker-compose.yml "$@"
}

engine_up() { [ -n "$(docker ps -q --filter name=speechagent-minicpm55-engine)" ]; }

print_urls() {
  local lan port
  lan="$(setting MSE_LAN_IP 127.0.0.1)"
  port="$(setting FRONTEND_PORT 6173)"
  echo
  log "Ready"
  echo "  patient  https://${lan}:${port}/patient"
  echo "  grafana  http://${lan}:$(setting GRAFANA_PORT 3300)"
  echo "  admin    http://${lan}:$(setting ADMIN_PORT 3390)"
  echo "  loki     http://${lan}:$(setting LOKI_PORT 3310)"
}

need_env() {
  [ -f .env ] || die ".env is missing"
  command -v docker >/dev/null 2>&1 || die "docker is not on PATH"
  docker info >/dev/null 2>&1 || die "Docker is not reachable as this user"
}

ensure_55_assets() {
  local mse
  mse="$(default_msestream)"
  if [ ! -d "$DIR/gguf" ]; then
    [ -n "$mse" ] || die "5.5 weights are missing. Run: scripts/mc55.sh setup /path/to/msestream"
    log "First-time 5.5 setup (build, download, copy voices)"
    mc55 setup "$mse"
  fi
  if ! ls "$DIR"/voices/*/prompt_cache.gguf >/dev/null 2>&1; then
    if [ -n "$mse" ]; then
      log "Preparing 5.5 voices (needs ~6 GB free on Ada)"
      mc55 voices "$mse"
    else
      info "no SophonV2 voice prepared; 5.5 will use its bundled voice"
    fi
  fi
}

do_wipe() {
  scripts/wipe_speechagent.sh --yes
}

do_down() {
  case "$BACKEND" in
    minicpm55) mc55 down ;;
    vllm|native) dc_plain down --remove-orphans ;;
    *) die "unknown backend $BACKEND" ;;
  esac
}

do_status() {
  case "$BACKEND" in
    minicpm55) mc55 status ;;
    vllm|native) dc_plain ps; curl -fsS --noproxy 127.0.0.1 -m 5 http://127.0.0.1:8860/health || true; echo ;;
    *) die "unknown backend $BACKEND" ;;
  esac
}

do_logs() {
  case "$BACKEND" in
    minicpm55) mc55 logs ;;
    vllm) dc_plain logs --tail 80 model-server agent ;;
    native) dc_plain logs --tail 80 minicpm-worker agent ;;
    *) die "unknown backend $BACKEND" ;;
  esac
}

do_rebuild_55() {
  local mse
  mse="$(default_msestream)"
  mkdir -p mc55-results
  if [ "$NO_CACHE" = 1 ]; then
    log "rebuild --no-cache: engine + agent + frontend"
    COMPOSE_PROFILES=minicpm55,minicpm55-setup dc55 build --no-cache minicpm55-engine agent frontend
    [ -z "$mse" ] || mc55 refresh "$mse"
    [ -n "$mse" ] || { dc55 build agent frontend; dc55 run --rm --no-deps -T -v "$PWD/$DIR:/copy" agent python duplex_style.py /copy/protocol.txt >/dev/null || true; }
    if engine_up; then
      dc55 up -d --no-deps --force-recreate minicpm55-engine agent frontend
      mc55 status >/dev/null || true
    fi
    return 0
  fi
  log "rebuild agent + frontend (5.5 engine stays loaded)"
  if [ -n "$mse" ]; then
    mc55 refresh "$mse"
  else
    mc55 refresh
  fi
}

do_up_55() {
  ensure_55_assets
  if [ "$NO_CACHE" = 1 ]; then
    do_rebuild_55
  fi
  log "up MiniCPM-o 5.5"
  mc55 up
  print_urls
}

do_all_55() {
  YES=1
  export MC55_YES=1
  log "all — wipe stack + Ada, then MiniCPM-o 5.5"
  do_wipe
  echo
  ensure_55_assets
  echo
  NO_CACHE=1 do_rebuild_55
  echo
  # Engine may already be up after a no-cache recreate; mc55 up will not drain Ada then.
  mc55 up
  print_urls
}

do_up_other() {
  local profile="$BACKEND"
  log "up backend=$BACKEND"
  if [ "$NO_CACHE" = 1 ]; then
    COMPOSE_PROFILES="$profile" dc_plain build --no-cache
  fi
  COMPOSE_PROFILES="$profile" dc_plain up -d --build
  print_urls
}

do_rebuild_other() {
  local profile="$BACKEND"
  if [ "$NO_CACHE" = 1 ]; then
    log "rebuild --no-cache backend=$BACKEND"
    COMPOSE_PROFILES="$profile" dc_plain build --no-cache
    COMPOSE_PROFILES="$profile" dc_plain up -d --force-recreate
  else
    log "rebuild agent + frontend backend=$BACKEND"
    COMPOSE_PROFILES="$profile" dc_plain build agent frontend
    COMPOSE_PROFILES="$profile" dc_plain up -d --no-deps --build agent frontend
  fi
  print_urls
}

do_all_other() {
  YES=1
  export MC55_YES=1
  log "all — wipe stack + Ada, then backend=$BACKEND"
  do_wipe
  echo
  NO_CACHE=1 do_up_other
}

# --- args ---
POSITIONAL=()
while (($#)); do
  case "$1" in
    all|up|rebuild|down|status|logs) POSITIONAL+=("$1") ;;
    --backend)
      [ $# -ge 2 ] || die "--backend needs minicpm55, vllm, or native"
      BACKEND="$2"
      shift
      ;;
    --msestream)
      [ $# -ge 2 ] || die "--msestream needs a path"
      MSESTREAM="$2"
      shift
      ;;
    --no-cache) NO_CACHE=1 ;;
    --yes) YES=1; export MC55_YES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument $1 (see --help)" ;;
  esac
  shift
done
if ((${#POSITIONAL[@]})); then
  ACTION="${POSITIONAL[0]}"
  ((${#POSITIONAL[@]} <= 1)) || die "one command only (got ${POSITIONAL[*]})"
fi

case "$BACKEND" in
  minicpm55|vllm|native) ;;
  *) die "unknown backend $BACKEND" ;;
esac

# .env names Qwen on vLLM. The native worker serves only MiniCPM-o 4.5, so point the agent at it.
if [ "$BACKEND" = native ]; then
  export MODEL_BACKEND=native MODEL_NAME=openbmb/MiniCPM-o-4_5 MODEL_BASE_URL=http://127.0.0.1:22400
fi

need_env
export MC55_YES="$YES"

case "$ACTION" in
  all)
    if [ "$BACKEND" = minicpm55 ]; then do_all_55; else do_all_other; fi
    ;;
  up)
    if [ "$BACKEND" = minicpm55 ]; then do_up_55; else do_up_other; fi
    ;;
  rebuild)
    if [ "$BACKEND" = minicpm55 ]; then
      do_rebuild_55
      if engine_up; then
        curl -fsS --noproxy 127.0.0.1 -m 10 "$CTL/health" || true
        echo
        print_urls
      else
        info "5.5 is not running. Start it with: scripts/start_speechagent.sh up"
      fi
    else
      do_rebuild_other
    fi
    ;;
  down) do_down ;;
  status) do_status ;;
  logs) do_logs ;;
  *) die "unknown command $ACTION" ;;
esac
