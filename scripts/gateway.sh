#!/usr/bin/env bash
# Single-endpoint round-robin gateway for model replicas (2 by default,
# extend with GATEWAY_PROFILE_C / GATEWAY_PROFILE_D for 4-replica setups).
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

CONTAINER_NAME="${GATEWAY_CONTAINER_NAME:-llm-9b-gateway}"
GATEWAY_HOST="${GATEWAY_HOST:-127.0.0.1}"
GATEWAY_PORT="${GATEWAY_PORT:-18010}"
PROFILE_A="${GATEWAY_PROFILE_A:-qwen3.5-9b-a}"
# An explicit empty B selects a single upstream, e.g. a TP=2 instance.
PROFILE_B="${GATEWAY_PROFILE_B-qwen3.5-9b-b}"
PROFILE_C="${GATEWAY_PROFILE_C:-}"
PROFILE_D="${GATEWAY_PROFILE_D:-}"
HEALTH_INTERVAL="${GATEWAY_HEALTH_INTERVAL_SECONDS:-30}"
UPSTREAM_TIMEOUT="${GATEWAY_UPSTREAM_TIMEOUT_SECONDS:-1200}"
MAX_REQUEST_BYTES="${GATEWAY_MAX_REQUEST_BYTES:-16777216}"
COLDSTART_URL="${GATEWAY_COLDSTART_URL:-}"
COLDSTART_TIMEOUT="${GATEWAY_COLDSTART_TIMEOUT_SECONDS:-900}"
LONG_CONTEXT_THRESHOLD="${GATEWAY_LONG_CONTEXT_THRESHOLD:-0}"
MAX_CONTEXT_TOKENS="${GATEWAY_MAX_CONTEXT_TOKENS:-0}"
MAX_INFLIGHT="${GATEWAY_MAX_INFLIGHT:-0}"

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

profile_value() {
  local profile="$1" key="$2"
  awk -F= -v key="$key" '$1 == key { print substr($0, length(key) + 2); exit }' \
    "profiles/${profile}.env"
}

require_profile() {
  if [[ ! -f "profiles/${1}.env" ]]; then
    echo "Profile not found: profiles/${1}.env" >&2
    exit 1
  fi
}

load_settings() {
  PROFILES=("$PROFILE_A")
  [[ -n "$PROFILE_B" ]] && PROFILES+=("$PROFILE_B")
  [[ -n "$PROFILE_C" ]] && PROFILES+=("$PROFILE_C")
  [[ -n "$PROFILE_D" ]] && PROFILES+=("$PROFILE_D")
  ADMISSIONS=()
  NETWORKS=()
  PORTS=()
  CAPACITIES=()
  for profile in "${PROFILES[@]}"; do
    require_profile "$profile"
    ADMISSIONS+=("$(profile_value "$profile" ADMISSION_CONTAINER_NAME)")
    NETWORKS+=("$(profile_value "$profile" DOCKER_NETWORK_NAME)")
    PORTS+=("$(profile_value "$profile" LLM_API_PORT)")
    CAPACITIES+=("$(profile_value "$profile" MAX_MODEL_LEN)")
  done
  NETWORK_A="${NETWORKS[0]}"
  if [[ -z "${GATEWAY_IMAGE:-}" ]]; then
    local engine
    engine="$(profile_value "$PROFILE_A" ENGINE)"
    if [[ "$engine" == "sglang" ]]; then
      IMAGE="$(profile_value "$PROFILE_A" SGLANG_IMAGE)"
    else
      IMAGE="$(profile_value "$PROFILE_A" VLLM_IMAGE)"
    fi
  else
    IMAGE="$GATEWAY_IMAGE"
  fi
}

usage() {
  cat <<EOF
Usage: scripts/gateway.sh <command>

Commands:
  start     Start the gateway (all configured networks must exist)
  stop      Stop and remove the gateway container
  status    Show container state and upstream counters
  logs      Follow gateway logs

Endpoints:
  public:  http://$GATEWAY_HOST:$GATEWAY_PORT/v1
  stats:   http://$GATEWAY_HOST:$GATEWAY_PORT/gateway/stats
  health:  http://$GATEWAY_HOST:$GATEWAY_PORT/gateway/health

Replica profiles: $PROFILE_A${PROFILE_B:+, $PROFILE_B}${PROFILE_C:+, $PROFILE_C}${PROFILE_D:+, $PROFILE_D}
Overrides: GATEWAY_HOST, GATEWAY_PORT, GATEWAY_CONTAINER_NAME,
           GATEWAY_PROFILE_A, GATEWAY_PROFILE_B, GATEWAY_PROFILE_C,
           GATEWAY_PROFILE_D, GATEWAY_IMAGE
EOF
}

start_gateway() {
  load_settings

  if container_docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    echo "Gateway container already exists: $CONTAINER_NAME" >&2
    echo "Run scripts/gateway.sh stop first." >&2
    exit 1
  fi
  if ! container_docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Image is not loaded locally: $IMAGE" >&2
    exit 1
  fi
  for network in "${NETWORKS[@]}"; do
    if ! container_docker network inspect "$network" >/dev/null 2>&1; then
      echo "Docker network is missing: $network" >&2
      echo "Start all replicas first: scripts/profile.sh start <profile>" >&2
      exit 1
    fi
  done
  if ss -ltn "( sport = :$GATEWAY_PORT )" | tail -n +2 | grep -q .; then
    echo "Host port $GATEWAY_PORT is already in use." >&2
    exit 1
  fi

  echo "Starting $CONTAINER_NAME on $GATEWAY_HOST:$GATEWAY_PORT"
  upstream_args=()
  profile_args=()
  for index in "${!PROFILES[@]}"; do
    echo "  upstream ${PROFILES[$index]}: http://${ADMISSIONS[$index]}:8000 (host :${PORTS[$index]})"
    upstream_args+=(--upstream "http://${ADMISSIONS[$index]}:8000")
    profile_args+=(--upstream-profile "${PROFILES[$index]}")
  done
  coldstart_args=()
  if [[ -n "$COLDSTART_URL" ]]; then
    if [[ "$COLDSTART_URL" =~ ^http://(172\.[0-9]+\.[0-9]+\.1|127\.0\.0\.1|localhost): ]]; then
      local bridge_gateway
      bridge_gateway="$(container_docker network inspect "$NETWORK_A" \
        --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}' 2>/dev/null || true)"
      if [[ -n "$bridge_gateway" ]]; then
        COLDSTART_URL="http://$bridge_gateway:${COLDSTART_URL##*:}"
        echo "  coldstart guard via bridge gateway: $COLDSTART_URL"
      fi
    fi
    coldstart_args=(
      --coldstart-url "$COLDSTART_URL"
      --coldstart-timeout-seconds "$COLDSTART_TIMEOUT"
    )
  fi
  routing_args=()
  if [[ "$LONG_CONTEXT_THRESHOLD" != "0" ]]; then
    routing_args=(--long-context-threshold "$LONG_CONTEXT_THRESHOLD")
  fi
  if [[ "$LONG_CONTEXT_THRESHOLD" != "0" || "${#PROFILES[@]}" == 1 ]]; then
    for capacity in "${CAPACITIES[@]}"; do
      routing_args+=(--upstream-max-model-len "${capacity:-0}")
    done
  fi
  if [[ "$MAX_CONTEXT_TOKENS" != "0" ]]; then
    routing_args+=(--max-context-tokens "$MAX_CONTEXT_TOKENS")
  fi
  if [[ "$MAX_INFLIGHT" != "0" ]]; then
    routing_args+=(--max-inflight "$MAX_INFLIGHT")
  fi

  container_docker run -d \
    --name "$CONTAINER_NAME" \
    --restart unless-stopped \
    --network "$NETWORK_A" \
    --user "$(id -u):$(id -g)" \
    --read-only \
    --tmpfs /tmp:rw,noexec,nosuid,size=16m \
    --ulimit nofile=4096:4096 \
    -p "$GATEWAY_HOST:$GATEWAY_PORT:8000" \
    --health-cmd "python3 -c 'import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8000/gateway/health\", timeout=5)'" \
    --health-interval 30s \
    --health-timeout 10s \
    --health-start-period 5s \
    --health-retries 3 \
    --log-driver json-file \
    --log-opt max-size=10m \
    --log-opt max-file=3 \
    --label "llm.gateway=replicas" \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$PROJECT_DIR/scripts/replica_gateway.py:/app/replica_gateway.py:ro" \
    --entrypoint python3 \
    "$IMAGE" \
    /app/replica_gateway.py \
    --host 0.0.0.0 \
    --port 8000 \
    "${upstream_args[@]}" \
    "${profile_args[@]}" \
    "${coldstart_args[@]}" \
    "${routing_args[@]}" \
    --upstream-timeout-seconds "$UPSTREAM_TIMEOUT" \
    --health-interval-seconds "$HEALTH_INTERVAL" \
    --max-request-bytes "$MAX_REQUEST_BYTES"

  for network in "${NETWORKS[@]:1}"; do
    if ! container_docker network connect "$network" "$CONTAINER_NAME"; then
      container_docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
      echo "Failed to attach $CONTAINER_NAME to $network; removed the gateway." >&2
      exit 1
    fi
  done

  echo "Gateway started."
  echo "Public API: http://$GATEWAY_HOST:$GATEWAY_PORT/v1"
  echo "Follow startup with:"
  echo "  docker logs --tail 100 -f $CONTAINER_NAME"
}

stop_gateway() {
  if container_docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    container_docker stop --timeout 30 "$CONTAINER_NAME"
    container_docker rm "$CONTAINER_NAME"
    echo "Removed $CONTAINER_NAME."
  else
    echo "Gateway container not found: $CONTAINER_NAME"
  fi
}

status_gateway() {
  if container_docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    container_docker inspect \
      --format 'state={{.State.Status}} health={{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' \
      "$CONTAINER_NAME"
  else
    echo "Gateway container is not created."
  fi
  local probe_host="$GATEWAY_HOST"
  [[ "$probe_host" == "0.0.0.0" || "$probe_host" == "::" ]] && probe_host="127.0.0.1"
  if curl -fsS --max-time 5 "http://$probe_host:$GATEWAY_PORT/gateway/stats"; then
    echo
  else
    echo "Gateway stats endpoint is unreachable at http://$probe_host:$GATEWAY_PORT"
  fi
}

case "${1:-}" in
  start)
    start_gateway
    ;;
  stop)
    stop_gateway
    ;;
  status)
    load_settings
    status_gateway
    ;;
  logs)
    container_docker logs --tail 100 -f "$CONTAINER_NAME"
    ;;
  -h|--help|help|"")
    usage
    ;;
  *)
    echo "Unknown command: $1" >&2
    usage >&2
    exit 2
    ;;
esac
