#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
REQUIRE_API_KEY=1
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

mode="full"
if (( $# > 0 )); then
  if [[ "$1" != "--proxy-only" || $# -ne 1 ]]; then
    echo "Usage: $0 [--proxy-only]" >&2
    exit 2
  fi
  mode="proxy-only"
fi

if [[ "$mode" == "full" ]]; then
  if ! container_docker info --format '{{json .Runtimes}}' | grep -q '"nvidia"'; then
    echo "The nvidia Docker runtime is not registered; run scripts/setup-nvidia-docker.sh first." >&2
    exit 1
  fi

  if [[ -n "$MODEL_RAM_DIR" ]]; then
    bash "$PROJECT_DIR/scripts/model-ram.sh" sync
  fi

  if [[ ! -s "$MODEL_DIR/config.json" ]]; then
    echo "Model is incomplete or missing: $MODEL_DIR" >&2
    exit 1
  fi

  for existing_container in "$LLM_CONTAINER_NAME" "$ADMISSION_CONTAINER_NAME"; do
    if container_docker container inspect "$existing_container" >/dev/null 2>&1; then
      echo "Container already exists: $existing_container" >&2
      echo "Use scripts/stop.sh before replacing it." >&2
      exit 1
    fi
  done
else
  backend_running="$(container_docker inspect --format '{{.State.Running}}' "$LLM_CONTAINER_NAME")"
  if [[ "$backend_running" != "true" ]]; then
    echo "Backend is not running: $LLM_CONTAINER_NAME" >&2
    exit 1
  fi

  if container_docker container inspect "$ADMISSION_CONTAINER_NAME" >/dev/null 2>&1; then
    container_docker stop --timeout 30 "$ADMISSION_CONTAINER_NAME"
    container_docker rm "$ADMISSION_CONTAINER_NAME"
    echo "Removed existing admission proxy: $ADMISSION_CONTAINER_NAME"
  fi
fi

if ss -ltn "( sport = :$LLM_API_PORT )" | tail -n +2 | grep -q .; then
  echo "Host port $LLM_API_PORT is already in use." >&2
  exit 1
fi

if ! container_docker network inspect "$DOCKER_NETWORK_NAME" >/dev/null 2>&1; then
  container_docker network create \
    --driver bridge \
    --label "com.docker.compose.project=llm-deployment" \
    "$DOCKER_NETWORK_NAME" >/dev/null
fi

extra_args=()
if [[ "$mode" == "full" ]]; then
  if [[ "${ENFORCE_EAGER:-false}" == "true" ]]; then
    extra_args+=(--enforce-eager)
  fi

  if [[ "${SLEEP_MODE_ENABLED:-false}" != "true" && "${IDLE_SLEEP_SECONDS:-0}" != "0" ]]; then
    echo "IDLE_SLEEP_SECONDS requires SLEEP_MODE_ENABLED=true." >&2
    exit 2
  fi
  if [[ "${SLEEP_LEVEL:-1}" != "1" ]]; then
    echo "SLEEP_LEVEL must be 1: level 2 discards weights that wake-up cannot restore." >&2
    exit 2
  fi

  backend_env=()
  backend_command=()
  if [[ "$ENGINE" == "sglang" ]]; then
    backend_env+=(
      -e "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false"
      -e "SGLANG_CACHE_DIR=/cache/sglang"
    )
    if [[ "${SLEEP_MODE_ENABLED:-false}" == "true" ]]; then
      if [[ -z "${SGLANG_ADMIN_API_KEY:-}" ]]; then
        echo "SGLANG_ADMIN_API_KEY is required in .secrets.env when sleep mode is enabled." >&2
        exit 2
      fi
      backend_env+=(-e "SGLANG_ADMIN_API_KEY=$SGLANG_ADMIN_API_KEY")
      echo "Sleep mode enabled: idle GPUs are released through the admission proxy."
    fi

    backend_command=(
      sglang serve
      --model-path "/models/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION"
      --served-model-name "$LLM_SERVED_MODEL_NAME"
      --api-key "$LLM_API_KEY"
      --trust-remote-code
      --tp "$TP_SIZE"
      --host 0.0.0.0
      --port 8000
      --context-length "$MAX_MODEL_LEN"
      --max-total-tokens "$SGLANG_MAX_TOTAL_TOKENS"
      --max-running-requests "$MAX_NUM_SEQS"
      --chunked-prefill-size "$MAX_NUM_BATCHED_TOKENS"
      --mem-fraction-static "$GPU_MEMORY_UTILIZATION"
      --qsa-indexer-dtype "$SGLANG_QSA_INDEXER_DTYPE"
      --linear-attn-prefill-backend "$SGLANG_LINEAR_ATTN_PREFILL_BACKEND"
      --linear-attn-decode-backend "$SGLANG_LINEAR_ATTN_DECODE_BACKEND"
      --mamba-ssm-dtype "$SGLANG_MAMBA_SSM_DTYPE"
      --cuda-graph-max-bs-decode "$SGLANG_CUDA_GRAPH_MAX_BS_DECODE"
      --cuda-graph-backend-prefill "$SGLANG_CUDA_GRAPH_BACKEND_PREFILL"
    )
    if [[ "${SGLANG_PLE_OFFLOAD_EMBEDDING:-true}" == "true" ]]; then
      backend_command+=(--ple-offload-embedding)
    fi
    if [[ "${SGLANG_MAX_QUEUED_REQUESTS:-0}" != "0" ]]; then
      backend_command+=(--max-queued-requests "$SGLANG_MAX_QUEUED_REQUESTS")
    fi
    if [[ "${SGLANG_DISABLE_RADIX_CACHE:-true}" == "true" ]]; then
      backend_command+=(--disable-radix-cache)
    fi
    if [[ -n "${SGLANG_SPECULATIVE_ALGORITHM:-}" ]]; then
      backend_command+=(
        --speculative-algorithm "$SGLANG_SPECULATIVE_ALGORITHM"
        --speculative-num-steps "$SGLANG_SPECULATIVE_NUM_STEPS"
        --speculative-eagle-topk "$SGLANG_SPECULATIVE_EAGLE_TOPK"
        --speculative-num-draft-tokens "$SGLANG_SPECULATIVE_NUM_DRAFT_TOKENS"
      )
    fi
    if [[ "${SLEEP_MODE_ENABLED:-false}" == "true" ]]; then
      backend_command+=(--enable-memory-saver --enable-weights-cpu-backup)
    fi
    if [[ -n "${REASONING_PARSER:-}" ]]; then
      backend_command+=(--reasoning-parser "$REASONING_PARSER")
    fi
    if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then
      backend_command+=(--tool-call-parser "$TOOL_CALL_PARSER")
    fi
    if [[ -n "${SGLANG_EXTRA_ARGS:-}" ]]; then
      read -r -a sglang_extra_args <<<"$SGLANG_EXTRA_ARGS"
      backend_command+=("${sglang_extra_args[@]}")
    fi
  else
  sleep_args=()
  if [[ "${SLEEP_MODE_ENABLED:-false}" == "true" ]]; then
    extra_args+=(--enable-sleep-mode)
    # /sleep and /wake_up are registered by vLLM's dev router and bypass the
    # API key. The backend is not published on the host and the admission
    # proxy rejects these routes, so they stay reachable only inside the
    # dedicated Docker network.
    sleep_args+=(-e VLLM_SERVER_DEV_MODE=1)
    echo "Sleep mode enabled: idle GPUs are released through the admission proxy."
  fi

  # Model-specific vLLM flags
  if [[ "${LANGUAGE_MODEL_ONLY:-true}" == "true" ]]; then
    extra_args+=(--language-model-only)
  fi
  if [[ -n "${REASONING_PARSER:-}" ]]; then
    extra_args+=(--reasoning-parser "$REASONING_PARSER")
  fi
  if [[ "${ENABLE_AUTO_TOOL_CHOICE:-true}" == "true" ]]; then
    extra_args+=(--enable-auto-tool-choice)
  fi
  if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then
    extra_args+=(--tool-call-parser "$TOOL_CALL_PARSER")
  fi
  if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
    read -r -a vllm_extra_args <<<"$VLLM_EXTRA_ARGS"
    extra_args+=("${vllm_extra_args[@]}")
  fi
  backend_env=("${sleep_args[@]}" -e "VLLM_API_KEY=$LLM_API_KEY")
  backend_command=(
    "/models/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION"
    --served-model-name "$LLM_SERVED_MODEL_NAME"
    --host 0.0.0.0
    --port 8000
    --tensor-parallel-size "$TP_SIZE"
    --pipeline-parallel-size 1
    --dtype "$DTYPE"
    --kv-cache-dtype "$KV_CACHE_DTYPE"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --enable-chunked-prefill
    --enable-prefix-caching
    "${extra_args[@]}"
  )
  fi

  echo "Starting $LLM_CONTAINER_NAME on GPU $GPU_IDS with TP=$TP_SIZE"
  container_docker run -d \
    --name "$LLM_CONTAINER_NAME" \
    --restart unless-stopped \
    --network "$DOCKER_NETWORK_NAME" \
    "${GPU_DOCKER_ARGS[@]}" \
    --user "$(id -u):$(id -g)" \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --health-cmd "python3 -c 'import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8000/health\", timeout=5)'" \
    --health-interval 30s \
    --health-timeout 10s \
    --health-start-period 10m \
    --health-retries 3 \
    --stop-timeout 120 \
    --log-driver json-file \
    --log-opt max-size=10m \
    --log-opt max-file=3 \
    --label "llm.instance=$INSTANCE_NAME" \
    --label "llm.profile=${LLM_PROFILE:-legacy}" \
    -e HOME=/cache/home \
    -e HF_HOME=/cache/huggingface \
    -e HF_HUB_OFFLINE=1 \
    -e VLLM_CACHE_ROOT=/cache/vllm \
    -e XDG_CACHE_HOME=/cache/xdg \
    -e TRITON_CACHE_DIR=/cache/triton \
    -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor \
    -e NCCL_ASYNC_ERROR_HANDLING=1 \
    "${backend_env[@]}" \
    -v "$MODEL_MOUNT:/models:ro" \
    -v "$CACHE_MOUNT:/cache" \
    "$ENGINE_IMAGE" \
    "${backend_command[@]}"
fi

# The proxy runs nvidia-smi only for the wake-up memory pre-flight. Grant it
# utility-only access (no CUDA context, no memory reservation) and only when
# that check is actually enabled. The container stays read-only.
PROXY_GPU_ARGS=()
if [[ "${SLEEP_MODE_ENABLED:-false}" == "true" \
      && "${MIN_FREE_MIB_PER_GPU:-0}" != "0" ]]; then
  PROXY_GPU_ARGS=(
    --runtime=nvidia
    --env "NVIDIA_VISIBLE_DEVICES=$GPU_IDS"
    --env NVIDIA_DRIVER_CAPABILITIES=utility
  )
fi

PROXY_ENGINE_ARGS=(
  -e "ENGINE=$ENGINE"
  -e "MAX_MODEL_LEN=$MAX_MODEL_LEN"
)
if [[ "$ENGINE" == "sglang" && "${SLEEP_MODE_ENABLED:-false}" == "true" ]]; then
  PROXY_ENGINE_ARGS+=(-e "SGLANG_ADMIN_API_KEY=$SGLANG_ADMIN_API_KEY")
fi

container_docker run -d \
  --name "$ADMISSION_CONTAINER_NAME" \
  --restart unless-stopped \
  --network "$DOCKER_NETWORK_NAME" \
  --user "$(id -u):$(id -g)" \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=16m \
  --ulimit nofile=4096:4096 \
  -p "$LLM_API_HOST:$LLM_API_PORT:8000" \
  "${PROXY_GPU_ARGS[@]}" \
  --health-cmd "python3 -c 'import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8000/admission/health\", timeout=5)'" \
  --health-interval 30s \
  --health-timeout 10s \
  --health-start-period 10s \
  --health-retries 3 \
  --log-driver json-file \
  --log-opt max-size=10m \
  --log-opt max-file=3 \
  --label "llm.instance=$INSTANCE_NAME" \
  --label "llm.profile=${LLM_PROFILE:-legacy}" \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e "ADMISSION_LISTEN_HOST=0.0.0.0" \
  -e "ADMISSION_LISTEN_PORT=8000" \
  -e "ADMISSION_UPSTREAM_URL=http://$LLM_CONTAINER_NAME:8000" \
  -e "LLM_SERVED_MODEL_NAME=$LLM_SERVED_MODEL_NAME" \
  -e "LONG_REQUEST_THRESHOLD_TOKENS=$LONG_REQUEST_THRESHOLD_TOKENS" \
  -e "MAX_CONCURRENT_LONG_REQUESTS=$MAX_CONCURRENT_LONG_REQUESTS" \
  -e "LONG_REQUEST_QUEUE_CAPACITY=$LONG_REQUEST_QUEUE_CAPACITY" \
  -e "LONG_REQUEST_QUEUE_TIMEOUT_SECONDS=$LONG_REQUEST_QUEUE_TIMEOUT_SECONDS" \
  -e "ADMISSION_MAX_REQUEST_BYTES=$ADMISSION_MAX_REQUEST_BYTES" \
  -e "ADMISSION_UPSTREAM_TIMEOUT_SECONDS=$ADMISSION_UPSTREAM_TIMEOUT_SECONDS" \
  -e "ADMISSION_TOKENIZER_TIMEOUT_SECONDS=$ADMISSION_TOKENIZER_TIMEOUT_SECONDS" \
  -e "SLEEP_MODE_ENABLED=$SLEEP_MODE_ENABLED" \
  -e "IDLE_SLEEP_SECONDS=$IDLE_SLEEP_SECONDS" \
  -e "SLEEP_LEVEL=$SLEEP_LEVEL" \
  -e "SLEEP_CHECK_INTERVAL_SECONDS=$SLEEP_CHECK_INTERVAL_SECONDS" \
  -e "SLEEP_TRANSITION_TIMEOUT_SECONDS=$SLEEP_TRANSITION_TIMEOUT_SECONDS" \
  -e "WAKE_ON_REQUEST=$WAKE_ON_REQUEST" \
  -e "MIN_FREE_MIB_PER_GPU=$MIN_FREE_MIB_PER_GPU" \
  "${PROXY_ENGINE_ARGS[@]}" \
  -v "$PROJECT_DIR/scripts/admission_proxy.py:/app/admission_proxy.py:ro" \
  --entrypoint python3 \
  "$ENGINE_IMAGE" \
  /app/admission_proxy.py

echo "Services created:"
echo "  backend: $LLM_CONTAINER_NAME"
echo "  admission proxy: $ADMISSION_CONTAINER_NAME"
echo "Public API: http://$LLM_API_HOST:$LLM_API_PORT/v1"
echo "Follow startup with:"
echo "  docker logs --tail 100 -f $ADMISSION_CONTAINER_NAME"
