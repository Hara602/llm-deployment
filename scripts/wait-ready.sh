#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

timeout_seconds="${1:-900}"
deadline=$((SECONDS + timeout_seconds))

while (( SECONDS < deadline )); do
  for required_container in "$LLM_CONTAINER_NAME" "$ADMISSION_CONTAINER_NAME"; do
    if ! container_docker container inspect "$required_container" >/dev/null 2>&1; then
      echo "Container does not exist: $required_container" >&2
      exit 1
    fi

    running="$(container_docker inspect --format '{{.State.Running}}' "$required_container")"
    if [[ "$running" != "true" ]]; then
      echo "Container exited before becoming ready: $required_container" >&2
      container_docker logs --tail 100 "$required_container" >&2 || true
      exit 1
    fi
  done

  if curl -fsS --max-time 3 "http://$LLM_API_HOST:$LLM_API_PORT/health" >/dev/null 2>&1; then
    echo "Service is healthy: http://$LLM_API_HOST:$LLM_API_PORT/health"
    exit 0
  fi

  sleep 5
done

echo "Service did not become healthy within ${timeout_seconds}s." >&2
container_docker logs --tail 100 "$LLM_CONTAINER_NAME" >&2 || true
container_docker logs --tail 100 "$ADMISSION_CONTAINER_NAME" >&2 || true
exit 1
