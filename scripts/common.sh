#!/usr/bin/env bash

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ ! -f .env ]]; then
  echo "Missing $PROJECT_DIR/.env; run scripts/init-env.sh first." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source .env
set +a

: "${VLLM_IMAGE:?VLLM_IMAGE is required}"
: "${MODEL_ID:?MODEL_ID is required}"
: "${MODEL_REVISION:?MODEL_REVISION is required}"
: "${DTYPE:?DTYPE is required}"
: "${KV_CACHE_DTYPE:?KV_CACHE_DTYPE is required}"
: "${GPU_IDS:?GPU_IDS is required}"
: "${TP_SIZE:?TP_SIZE is required}"
: "${LLM_API_HOST:?LLM_API_HOST is required}"
: "${LLM_API_PORT:?LLM_API_PORT is required}"
: "${LLM_SERVED_MODEL_NAME:?LLM_SERVED_MODEL_NAME is required}"
: "${LLM_CONTAINER_NAME:?LLM_CONTAINER_NAME is required}"
: "${ADMISSION_CONTAINER_NAME:?ADMISSION_CONTAINER_NAME is required}"
: "${DOCKER_NETWORK_NAME:?DOCKER_NETWORK_NAME is required}"
: "${LLM_API_KEY:?LLM_API_KEY is required}"
: "${LONG_REQUEST_THRESHOLD_TOKENS:?LONG_REQUEST_THRESHOLD_TOKENS is required}"
: "${MAX_CONCURRENT_LONG_REQUESTS:?MAX_CONCURRENT_LONG_REQUESTS is required}"
: "${LONG_REQUEST_QUEUE_CAPACITY:?LONG_REQUEST_QUEUE_CAPACITY is required}"
: "${LONG_REQUEST_QUEUE_TIMEOUT_SECONDS:?LONG_REQUEST_QUEUE_TIMEOUT_SECONDS is required}"
: "${ADMISSION_MAX_REQUEST_BYTES:?ADMISSION_MAX_REQUEST_BYTES is required}"
: "${ADMISSION_UPSTREAM_TIMEOUT_SECONDS:?ADMISSION_UPSTREAM_TIMEOUT_SECONDS is required}"
: "${ADMISSION_TOKENIZER_TIMEOUT_SECONDS:?ADMISSION_TOKENIZER_TIMEOUT_SECONDS is required}"
: "${SLEEP_MODE_ENABLED:=false}"
: "${IDLE_SLEEP_SECONDS:=0}"
: "${SLEEP_LEVEL:=1}"
: "${SLEEP_CHECK_INTERVAL_SECONDS:=30}"
: "${SLEEP_TRANSITION_TIMEOUT_SECONDS:=300}"
: "${WAKE_ON_REQUEST:=true}"
: "${MIN_FREE_MIB_PER_GPU:=0}"

IFS=',' read -r -a GPU_ID_ARRAY <<<"$GPU_IDS"
if (( ${#GPU_ID_ARRAY[@]} != TP_SIZE )); then
  echo "GPU_IDS count (${#GPU_ID_ARRAY[@]}) must equal TP_SIZE ($TP_SIZE)." >&2
  exit 1
fi

for gpu_id in "${GPU_ID_ARRAY[@]}"; do
  if [[ ! "$gpu_id" =~ ^[0-9]+$ ]]; then
    echo "GPU_IDS entry is not a numeric local index: $gpu_id" >&2
    exit 1
  fi
done
GPU_DOCKER_ARGS=(
  --runtime=nvidia
  --env "NVIDIA_VISIBLE_DEVICES=$GPU_IDS"
  --env NVIDIA_DRIVER_CAPABILITIES=compute,utility
)

MODEL_SNAPSHOT_NAME="${MODEL_ID##*/}"
MODEL_DIR="$PROJECT_DIR/models/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION"
MODEL_MOUNT="$PROJECT_DIR/models"
CACHE_MOUNT="$PROJECT_DIR/cache"

container_docker() {
  if docker info >/dev/null 2>&1; then
    docker "$@"
  elif id -nG | tr ' ' '\n' | grep -qx docker; then
    if command -v sg >/dev/null 2>&1; then
      sg docker -c "$(printf '%q ' docker "$@")"
    else
      echo "Docker socket is not accessible in this shell and sg is unavailable." >&2
      return 1
    fi
  else
    echo "Docker socket is not accessible. Join the docker group or use an existing docker-capable shell." >&2
    return 1
  fi
}
