#!/usr/bin/env bash
# Stop this speechagent stack and drain the Ada GPU so a fresh start can load.
# Images, BuildKit cache, ./models, ./mc55-results, and other Docker projects
# (msestream included) stay on disk. ./logs is emptied by log-janitor. This is not wipe_docker_host.sh.

set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  cat <<'EOF'
Usage: scripts/wipe_speechagent.sh [--yes]

Stop speechagent Compose stacks (Qwen/4.5 and MiniCPM-o 5.5 overlay) and drain
the Ada GPU (index ADA_GPU_INDEX, default 1). Blackwell is left alone.

Kept:
  Docker images and BuildKit cache
  ./models  ./mc55-results
  every other Compose project on this daemon

Deleted:
  ./logs, Loki included (log-janitor empties it on every compose down)

Options:
  --yes      skip the confirm prompt (also accepted as MC55_YES=1)
  -h, --help
EOF
}

YES="${MC55_YES:-0}"
while (($#)); do
  case "$1" in
    --yes) YES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

command -v docker >/dev/null 2>&1 || { echo "docker is not on PATH" >&2; exit 1; }
docker info >/dev/null

ada_index() {
  local v
  v="$(grep -hE '^ADA_GPU_INDEX=' .env minicpm55.env 2>/dev/null | tail -n1 | cut -d= -f2- || true)"
  echo "${ADA_GPU_INDEX:-${v:-1}}"
}

ada_used() {
  local idx="$1"
  nvidia-smi -i "$idx" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -cd '0-9'
}

sa_containers() {
  docker ps -a --filter 'label=com.docker.compose.project=speechagent' --format '{{.Names}}' 2>/dev/null || true
}

IDX="$(ada_index)"
BEFORE_C="$(sa_containers | wc -l)"
BEFORE_USED="$(ada_used "$IDX" || true)"

cat <<EOF
speechagent wipe (stack + Ada only)
  Hostname:            $(hostname)
  Ada index:           ${IDX}
  speechagent boxes:   ${BEFORE_C}
  Ada memory.used:     ${BEFORE_USED:-?} MiB
  Images / cache:      kept
  models / results:    kept
  logs:                deleted (export first: http://SERVER:3390)
EOF

if [ "$YES" != 1 ]; then
  read -r -p "Stop speechagent and drain Ada? [y/N] " a
  [ "${a:-}" = y ] || { echo "nothing was changed"; exit 0; }
fi

echo
echo "== compose down (default stack)"
docker compose --env-file .env -f docker-compose.yml down --remove-orphans || true

echo
echo "== compose down (MiniCPM-o 5.5 overlay)"
if [ -f minicpm55.env ]; then
  docker compose --env-file .env --env-file minicpm55.env \
    -f docker-compose.yml -f docker-compose.minicpm55.yml down --remove-orphans || true
fi

left="$(sa_containers)"
if [ -n "$left" ]; then
  echo
  echo "== leftover speechagent containers"
  printf '%s\n' "$left"
  # shellcheck disable=SC2086
  docker rm -f $left || true
fi

echo
echo "== drain Ada (Blackwell untouched)"
if command -v nvidia-smi >/dev/null 2>&1; then
  KEEP_CONTAINER_REGEX='^$' ADA_GPU_INDEX="$IDX" FREE_ADA_GPU=1 sh scripts/free-ada.sh || {
    echo "Ada drain reported leftover memory; check nvidia-smi" >&2
  }
else
  echo "nvidia-smi not on PATH; skipped host drain (run this on the GPU box)"
fi

AFTER_C="$(sa_containers | wc -l)"
AFTER_USED="$(ada_used "$IDX" || true)"
cat <<EOF

speechagent wipe complete.
  speechagent boxes:   ${AFTER_C}
  Ada memory.used:     ${AFTER_USED:-?} MiB
  Images and cache were not deleted.
EOF
