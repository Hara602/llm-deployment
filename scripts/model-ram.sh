#!/usr/bin/env bash
# Manage the RAM (tmpfs) working copy of a profile's model weights.
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

usage() {
  cat <<'EOF'
Usage: LLM_PROFILE=<profile> bash scripts/model-ram.sh {sync|status|drop}

  sync    Copy the on-disk snapshot into MODEL_RAM_DIR (idempotent)
  status  Show RAM copy presence, size match and page residency (JSON)
  drop    Delete the RAM copy (disk weights stay untouched)

Requires MODEL_RAM_DIR in the profile (a tmpfs directory, e.g.
/dev/shm/llm-models). The disk copy under MODEL_ROOT stays authoritative.
EOF
}

if [[ -z "$MODEL_RAM_DIR" ]]; then
  echo "MODEL_RAM_DIR is not set for this profile; nothing to manage." >&2
  usage >&2
  exit 2
fi

ram_args=(
  --model-root "$MODEL_ROOT"
  --ram-root "$MODEL_RAM_DIR"
  --model-id "$MODEL_ID"
  --revision "$MODEL_REVISION"
)

case "${1:-}" in
  sync)
    python3 scripts/model_ram.py copy "${ram_args[@]}"
    ;;
  status)
    python3 scripts/model_ram.py status "${ram_args[@]}"
    ;;
  drop)
    running_containers="$(container_docker ps --format '{{.Names}}' 2>/dev/null || true)"
    if grep -Fxq "$LLM_CONTAINER_NAME" <<<"$running_containers"; then
      echo "Refusing to drop: $LLM_CONTAINER_NAME is running and may be using the RAM copy." >&2
      echo "Stop the instance first (scripts/profile.sh stop)." >&2
      exit 1
    fi
    python3 scripts/model_ram.py drop "${ram_args[@]}"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
