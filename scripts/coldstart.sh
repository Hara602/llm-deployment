#!/usr/bin/env bash
# Manage the coldstart guard (idle stop / on-demand cold start) for replicas.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

PID_FILE="$PROJECT_DIR/cache/coldstart-guard.pid"
LOG_FILE="$PROJECT_DIR/cache/coldstart-guard.log"
WATCHDOG_LOG="$PROJECT_DIR/cache/coldstart-watchdog.log"
GUARD_HOST="${COLDSTART_HOST:-127.0.0.1}"
GUARD_PORT="${COLDSTART_PORT:-18020}"
IDLE_SECONDS="${COLDSTART_IDLE_SECONDS:-1800}"
CHECK_INTERVAL="${COLDSTART_CHECK_INTERVAL_SECONDS:-30}"
READY_TIMEOUT="${COLDSTART_READY_TIMEOUT_SECONDS:-900}"
RAM_MLOCK="${COLDSTART_RAM_MLOCK:-true}"
PROFILES="${COLDSTART_PROFILES:-qwen4-35b-a3b-a qwen4-35b-a3b-b qwen4-35b-a3b-c qwen4-35b-a3b-d}"

mkdir -p "$PROJECT_DIR/cache"

guard_pid() {
  [[ -f "$PID_FILE" ]] || return 1
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null)" || return 1
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || return 1
  echo "$pid"
}

start_guard() {
  if pid="$(guard_pid)"; then
    echo "Coldstart guard already running (pid $pid)."
    return 0
  fi
  local profile_args=()
  for profile in $PROFILES; do
    if [[ ! -f "profiles/$profile.env" ]]; then
      echo "Profile not found: profiles/$profile.env" >&2
      exit 1
    fi
    profile_args+=(--profile "$profile")
  done
  local mlock_flag="--ram-mlock"
  case "${RAM_MLOCK,,}" in
    false|0|no|off) mlock_flag="--no-ram-mlock" ;;
  esac
  setsid nohup python3 scripts/coldstart_guard.py \
    "${profile_args[@]}" \
    --host "$GUARD_HOST" \
    --port "$GUARD_PORT" \
    --idle-seconds "$IDLE_SECONDS" \
    --check-interval-seconds "$CHECK_INTERVAL" \
    --ready-timeout-seconds "$READY_TIMEOUT" \
    "$mlock_flag" \
    >>"$LOG_FILE" 2>&1 < /dev/null &
  echo $! >"$PID_FILE"
  sleep 1
  if ! guard_pid >/dev/null; then
    echo "Guard failed to start; see $LOG_FILE" >&2
    tail -5 "$LOG_FILE" >&2
    exit 1
  fi
  echo "Coldstart guard started (pid $(cat "$PID_FILE"), idle=${IDLE_SECONDS}s)."
  echo "  stats: http://$GUARD_HOST:$GUARD_PORT/coldstart/stats"
  echo "  log:   $LOG_FILE"
}

stop_guard() {
  if pid="$(guard_pid)"; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.5
    done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
    echo "Coldstart guard stopped."
  else
    echo "Coldstart guard is not running."
    rm -f "$PID_FILE"
  fi
}

status_guard() {
  if pid="$(guard_pid)"; then
    echo "running (pid $pid)"
  else
    echo "stopped"
  fi
  curl -fsS --max-time 5 "http://$GUARD_HOST:$GUARD_PORT/coldstart/stats" || true
  echo
}

watchdog_guard() {
  if guard_pid >/dev/null; then
    return 0
  fi
  echo "$(date '+%F %T') guard not running; restarting" >>"$WATCHDOG_LOG"
  COLDSTART_HOST="${COLDSTART_HOST:-0.0.0.0}" bash "$PROJECT_DIR/scripts/coldstart.sh" start \
    >>"$WATCHDOG_LOG" 2>&1 || true
}

install_cron() {
  local entry="* * * * * COLDSTART_HOST=0.0.0.0 bash $PROJECT_DIR/scripts/coldstart.sh watchdog >/dev/null 2>&1"
  if crontab -l 2>/dev/null | grep -Fq "coldstart.sh watchdog"; then
    echo "Watchdog cron entry already installed."
    return 0
  fi
  (crontab -l 2>/dev/null; echo "$entry") | crontab -
  echo "Watchdog cron installed (every minute)."
}

remove_cron() {
  crontab -l 2>/dev/null | grep -Fv "coldstart.sh watchdog" | crontab -
  echo "Watchdog cron removed."
}

case "${1:-}" in
  start) start_guard ;;
  stop) stop_guard ;;
  restart) stop_guard; start_guard ;;
  status) status_guard ;;
  logs) tail -n 100 -f "$LOG_FILE" ;;
  watchdog) watchdog_guard ;;
  install-cron) install_cron ;;
  remove-cron) remove_cron ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs|watchdog|install-cron|remove-cron}" >&2
    echo "Env: COLDSTART_PROFILES, COLDSTART_IDLE_SECONDS (default 1800)," >&2
    echo "     COLDSTART_PORT (18020), COLDSTART_READY_TIMEOUT_SECONDS (900)," >&2
    echo "     COLDSTART_RAM_MLOCK (true)" >&2
    exit 2
    ;;
esac
