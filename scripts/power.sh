#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

base_url="http://$LLM_API_HOST:$LLM_API_PORT"
action="${1:-status}"

case "$action" in
  status)
    curl -fsS --max-time 10 "$base_url/admission/stats"
    ;;
  sleep)
    level="${2:-$SLEEP_LEVEL}"
    curl -fsS --max-time "$SLEEP_TRANSITION_TIMEOUT_SECONDS" \
      -X POST -d '' "$base_url/admission/sleep?level=$level"
    ;;
  wake)
    curl -fsS --max-time "$((SLEEP_TRANSITION_TIMEOUT_SECONDS * 2))" \
      -X POST -d '' "$base_url/admission/wake"
    ;;
  *)
    echo "Usage: $0 {status|sleep [level]|wake}" >&2
    exit 2
    ;;
esac
echo