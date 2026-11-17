#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

for target_container in "$ADMISSION_CONTAINER_NAME" "$LLM_CONTAINER_NAME"; do
  if container_docker container inspect "$target_container" >/dev/null 2>&1; then
    container_docker stop --timeout 30 "$target_container"
    container_docker rm "$target_container"
    echo "Removed $target_container. Model files and caches were kept."
  else
    echo "Container not found: $target_container"
  fi
done

if container_docker network inspect "$DOCKER_NETWORK_NAME" >/dev/null 2>&1; then
  container_docker network rm "$DOCKER_NETWORK_NAME" >/dev/null || true
fi
