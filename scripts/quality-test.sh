#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

label="${1:-${INSTANCE_NAME}-fp8kv}"
cases="${2:-$PROJECT_DIR/tests/quality/core.json}"

if [[ "$(container_docker inspect --format '{{.State.Running}}' "$LLM_CONTAINER_NAME")" != "true" ]]; then
  echo "Container is not running: $LLM_CONTAINER_NAME" >&2
  exit 1
fi

exec python3 "$PROJECT_DIR/scripts/quality-test.py" \
  --cases "$cases" \
  --label "$label"
