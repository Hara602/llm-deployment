#!/usr/bin/env bash

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

# Determine which env file to load.
# Priority: LLM_PROFILE env var > LLM_ENV_FILE env var > .env (legacy)
if [[ -n "${LLM_PROFILE:-}" ]]; then
  if [[ ! "$LLM_PROFILE" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
    echo "Invalid profile name: $LLM_PROFILE" >&2
    echo "Use lowercase letters, digits, dots, underscores or dashes." >&2
    exit 1
  fi
  ENV_FILE="$PROJECT_DIR/profiles/${LLM_PROFILE}.env"
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "Profile not found: $ENV_FILE" >&2
    echo "Available profiles:" >&2
    ls -1 "$PROJECT_DIR/profiles/"*.env 2>/dev/null \
      | sed 's|.*/||; s|\.env$||' >&2 || true
    exit 1
  fi
  echo "Loading profile: $LLM_PROFILE" >&2
elif [[ -n "${LLM_ENV_FILE:-}" ]]; then
  ENV_FILE="$LLM_ENV_FILE"
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "Env file not found: $ENV_FILE" >&2
    exit 1
  fi
else
  ENV_FILE="$PROJECT_DIR/.env"
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "Missing $ENV_FILE; run scripts/init-env.sh first or set LLM_PROFILE." >&2
    exit 1
  fi
fi

set -a
# shellcheck disable=SC1091
source "$ENV_FILE"
set +a

# Load secrets if present (API keys, HF tokens, etc.). Empty values are
# skipped so a blank placeholder never overrides a real value from the
# profile or the legacy .env.
SECRETS_FILE="$PROJECT_DIR/.secrets.env"
if [[ -f "$SECRETS_FILE" ]]; then
  while IFS= read -r secret_line || [[ -n "$secret_line" ]]; do
    secret_line="${secret_line%$'\r'}"
    [[ -z "$secret_line" || "$secret_line" == \#* ]] && continue
    [[ "$secret_line" != *=* ]] && continue
    secret_key="${secret_line%%=*}"
    secret_value="${secret_line#*=}"
    [[ -z "$secret_value" ]] && continue
    if [[ "$secret_value" =~ ^\".*\"$ || "$secret_value" =~ ^\'.*\'$ ]]; then
      secret_value="${secret_value:1:${#secret_value}-2}"
    fi
    export "$secret_key=$secret_value"
  done < "$SECRETS_FILE"
fi

: "${ENGINE:=vllm}"
case "$ENGINE" in
  vllm)
    : "${VLLM_IMAGE:?VLLM_IMAGE is required}"
    ENGINE_IMAGE="$VLLM_IMAGE"
    ENGINE_IMAGE_DIGEST="${VLLM_IMAGE_DIGEST:-}"
    ENGINE_IMAGE_MIRROR="${VLLM_IMAGE_MIRROR:-docker.m.daocloud.io}"
    ;;
  sglang)
    : "${SGLANG_IMAGE:?SGLANG_IMAGE is required}"
    ENGINE_IMAGE="$SGLANG_IMAGE"
    ENGINE_IMAGE_DIGEST="${SGLANG_IMAGE_DIGEST:-}"
    ENGINE_IMAGE_MIRROR="${SGLANG_IMAGE_MIRROR:-docker.io}"
    ;;
  *)
    echo "Unsupported ENGINE: $ENGINE (use vllm or sglang)." >&2
    exit 2
    ;;
esac
export ENGINE ENGINE_IMAGE ENGINE_IMAGE_DIGEST ENGINE_IMAGE_MIRROR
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
# API key is only required for scripts that actually call the API
# Allow sourcing common.sh without it for read-only operations
if [[ -z "${LLM_API_KEY:-}" ]] && [[ -n "${REQUIRE_API_KEY:-}" ]]; then
  : "${LLM_API_KEY:?LLM_API_KEY is required (set in .secrets.env or .env)}"
fi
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

# Model-specific vLLM flags (defaults preserve legacy behavior)
: "${LANGUAGE_MODEL_ONLY:=true}"
: "${REASONING_PARSER:=qwen3}"
: "${ENABLE_AUTO_TOOL_CHOICE:=true}"
: "${TOOL_CALL_PARSER:=qwen3_coder}"
: "${VLLM_EXTRA_ARGS:=}"

# SGLang flags (defaults follow the official RTX 5090 NVFP4+MTP recipe)
: "${SGLANG_MAX_TOTAL_TOKENS:=16384}"
: "${SGLANG_MAX_QUEUED_REQUESTS:=0}"
: "${SGLANG_PLE_OFFLOAD_EMBEDDING:=true}"
: "${SGLANG_DISABLE_RADIX_CACHE:=true}"
: "${SGLANG_SPECULATIVE_ALGORITHM=NEXTN}"
: "${SGLANG_SPECULATIVE_NUM_STEPS:=3}"
: "${SGLANG_SPECULATIVE_EAGLE_TOPK:=1}"
: "${SGLANG_SPECULATIVE_NUM_DRAFT_TOKENS:=4}"
: "${SGLANG_QSA_INDEXER_DTYPE:=fp8_e4m3}"
: "${SGLANG_LINEAR_ATTN_PREFILL_BACKEND:=flashinfer}"
: "${SGLANG_LINEAR_ATTN_DECODE_BACKEND:=flashinfer}"
: "${SGLANG_MAMBA_SSM_DTYPE:=bfloat16}"
: "${SGLANG_CUDA_GRAPH_MAX_BS_DECODE:=4}"
: "${SGLANG_CUDA_GRAPH_BACKEND_PREFILL:=disabled}"
: "${SGLANG_EXTRA_ARGS:=}"

: "${INSTANCE_NAME:=$LLM_SERVED_MODEL_NAME}"
export INSTANCE_NAME
if [[ -n "${LLM_PROFILE:-}" ]]; then
  export LLM_PROFILE
fi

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
: "${MODEL_ROOT:=$PROJECT_DIR/models}"
: "${CACHE_ROOT:=$PROJECT_DIR/cache}"
MODEL_DIR="$MODEL_ROOT/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION"
MODEL_MOUNT="$MODEL_ROOT"
CACHE_MOUNT="$CACHE_ROOT"

# Optional RAM working copy of the weights: MODEL_RAM_DIR is a tmpfs
# directory holding a copy of the authoritative on-disk snapshot, so cold
# starts read weights from memory instead of the HDD. The disk copy stays
# authoritative for downloads; scripts/model-ram.sh manages the RAM copy.
: "${MODEL_RAM_DIR:=}"
if [[ -n "$MODEL_RAM_DIR" ]]; then
  if [[ "$MODEL_RAM_DIR" != /* ]]; then
    echo "MODEL_RAM_DIR must be an absolute path: $MODEL_RAM_DIR" >&2
    exit 2
  fi
  MODEL_RAM_SNAPSHOT_DIR="$MODEL_RAM_DIR/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION"
  if [[ -s "$MODEL_RAM_SNAPSHOT_DIR/download-complete.json" ]]; then
    MODEL_DIR="$MODEL_RAM_SNAPSHOT_DIR"
    MODEL_MOUNT="$MODEL_RAM_DIR"
  else
    echo "MODEL_RAM_DIR is set but the RAM copy is missing ($MODEL_RAM_SNAPSHOT_DIR);" >&2
    echo "using disk weights at $MODEL_DIR. Populate with: bash scripts/model-ram.sh sync" >&2
  fi
fi

container_docker() {
  if docker info >/dev/null 2>&1; then
    docker "$@"
  elif command -v sg >/dev/null 2>&1 \
      && sg docker -c 'docker info' >/dev/null 2>&1; then
    sg docker -c "$(printf '%q ' docker "$@")"
  else
    echo "Docker socket is not accessible. Join the docker group or verify 'sg docker' works." >&2
    return 1
  fi
}
