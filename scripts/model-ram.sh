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

notify_coldstart_guard() {
  local action="$1"
  local timeout_sec="$2"
  local host="${COLDSTART_HOST:-127.0.0.1}"
  local port="${COLDSTART_PORT:-18020}"
  if [[ "$host" == "0.0.0.0" || "$host" == "::" ]]; then
    host="127.0.0.1"
  fi
  python3 - "$host" "$port" "$action" "$MODEL_RAM_SNAPSHOT_DIR" "$timeout_sec" <<'PY' || true
import json
import sys
import urllib.error
import urllib.request

host, port, action, ram_snapshot, timeout_sec = sys.argv[1:]
url = f"http://{host}:{port}/coldstart/ram/{action}"
body = json.dumps({"ram_snapshot": ram_snapshot}).encode("utf-8")
req = urllib.request.Request(
    url,
    data=body,
    headers={"Content-Type": "application/json"},
    method="POST",
)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    with opener.open(req, timeout=float(timeout_sec)) as resp:
        resp.read()
except urllib.error.URLError:
    pass
except OSError as exc:
    print(f"model-ram: warning: coldstart-guard {action} notify failed: {exc}", file=sys.stderr)
PY
}

case "${1:-}" in
  sync)
    python3 scripts/model_ram.py copy "${ram_args[@]}"
    notify_coldstart_guard lock 3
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
    notify_coldstart_guard unlock 20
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
