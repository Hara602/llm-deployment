#!/usr/bin/env bash
# Multi-model profile helper: list, inspect and operate deployments.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PROFILES_DIR="$PROJECT_DIR/profiles"

usage() {
  cat <<'EOF'
Usage: scripts/profile.sh <command> [args]

Commands:
  list                    List available profiles (model, GPU, port)
  show <profile>          Print a profile's configuration
  current                 Show which configuration is active in this shell
  status [profile ...]    Show container/API status (default: profiles + legacy .env)
  start <profile>         Start a profile (download the model first)
  stop <profile>          Stop a profile
  power <profile> [status|sleep|wake]
                          Query or control a profile's sleep state

Other scripts accept a profile through the environment:
  LLM_PROFILE=<name> bash scripts/start.sh
  python3 scripts/call.py --profile <name> "你好"

Single endpoint for the 9B replicas:
  bash scripts/gateway.sh start
EOF
}

profile_names() {
  local file
  for file in "$PROFILES_DIR"/*.env; do
    [[ -e "$file" ]] || continue
    basename "$file" .env
  done
}

require_profile() {
  local name="$1"
  if [[ ! "$name" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
    echo "Invalid profile name: $name" >&2
    exit 2
  fi
  if [[ ! -f "$PROFILES_DIR/$name.env" ]]; then
    echo "Profile not found: $PROFILES_DIR/$name.env" >&2
    exit 1
  fi
}

profile_value() {
  local name="$1" key="$2"
  awk -F= -v key="$key" '$1 == key { print substr($0, length(key) + 2); exit }' \
    "$PROFILES_DIR/$name.env"
}

list_profiles() {
  local name
  printf '%-16s %-8s %-4s %-6s %s\n' "PROFILE" "GPU" "TP" "PORT" "MODEL"
  while read -r name; do
    printf '%-16s %-8s %-4s %-6s %s\n' \
      "$name" \
      "$(profile_value "$name" GPU_IDS)" \
      "$(profile_value "$name" TP_SIZE)" \
      "$(profile_value "$name" LLM_API_PORT)" \
      "$(profile_value "$name" MODEL_ID)"
  done < <(profile_names)
}

show_profile() {
  require_profile "$1"
  cat "$PROFILES_DIR/$1.env"
}

current_profile() {
  if [[ -n "${LLM_PROFILE:-}" ]]; then
    echo "LLM_PROFILE=$LLM_PROFILE"
  elif [[ -n "${LLM_ENV_FILE:-}" ]]; then
    echo "LLM_ENV_FILE=$LLM_ENV_FILE"
  elif [[ -f .env ]]; then
    echo ".env (legacy single-instance mode)"
  else
    echo "No active configuration; set LLM_PROFILE or run scripts/init-env.sh." >&2
    return 1
  fi
}

status_env() (
  local name="$1" label
  if [[ -n "$name" ]]; then
    export LLM_PROFILE="$name"
    label="profile: $name"
  else
    unset LLM_PROFILE LLM_ENV_FILE
    label="legacy .env"
  fi
  # shellcheck source=common.sh
  source scripts/common.sh

  echo "== $INSTANCE_NAME ($label) =="
  echo "   model:  $MODEL_ID @ ${MODEL_REVISION:0:12}"
  echo "   served: $LLM_SERVED_MODEL_NAME"
  echo "   api:    http://$LLM_API_HOST:$LLM_API_PORT/v1"
  echo "   gpus:   $GPU_IDS (TP=$TP_SIZE)"

  if ! container_docker info >/dev/null 2>&1; then
    echo "   docker: unavailable in this shell"
    return 0
  fi

  local container state health
  for container in "$LLM_CONTAINER_NAME" "$ADMISSION_CONTAINER_NAME"; do
    if state="$(container_docker inspect --format '{{.State.Status}}' "$container" 2>/dev/null)"; then
      health="$(container_docker inspect \
        --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' \
        "$container" 2>/dev/null || echo unknown)"
      printf '   %-36s %-9s health=%s\n' "$container" "$state" "$health"
    else
      printf '   %-36s %s\n' "$container" "not created"
    fi
  done

  if curl -fsS --max-time 3 "http://$LLM_API_HOST:$LLM_API_PORT/health" >/dev/null 2>&1; then
    echo "   endpoint: healthy"
  else
    echo "   endpoint: unreachable"
  fi
  echo
)

status_profiles() {
  local name
  local -a names=()
  if (( $# > 0 )); then
    for name in "$@"; do
      require_profile "$name"
      status_env "$name"
    done
    return
  fi

  mapfile -t names < <(profile_names)
  if (( ${#names[@]} == 0 )); then
    echo "No profiles found in $PROFILES_DIR." >&2
    return 1
  fi
  for name in "${names[@]}"; do
    status_env "$name"
  done
  if [[ -f .env ]]; then
    status_env ""
  fi
}

run_script_for_profile() {
  local name="$1"
  shift
  require_profile "$name"
  LLM_PROFILE="$name" bash "$@"
}

case "${1:-}" in
  list)
    list_profiles
    ;;
  show)
    if [[ $# -ne 2 ]]; then
      echo "Usage: $0 show <profile>" >&2
      exit 2
    fi
    show_profile "$2"
    ;;
  current)
    current_profile
    ;;
  status)
    shift
    status_profiles "$@"
    ;;
  start)
    if [[ $# -ne 2 ]]; then
      echo "Usage: $0 start <profile>" >&2
      exit 2
    fi
    run_script_for_profile "$2" scripts/start.sh
    ;;
  stop)
    if [[ $# -ne 2 ]]; then
      echo "Usage: $0 stop <profile>" >&2
      exit 2
    fi
    run_script_for_profile "$2" scripts/stop.sh
    ;;
  power)
    if [[ $# -lt 2 ]]; then
      echo "Usage: $0 power <profile> [status|sleep|wake]" >&2
      exit 2
    fi
    require_profile "$2"
    profile_name="$2"
    shift 2
    LLM_PROFILE="$profile_name" bash scripts/power.sh "$@"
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
