#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REPORT_DIR="$PROJECT_DIR/reports"
DAEMON_CONFIG="/etc/docker/daemon.json"
BACKUP_CONFIG="$REPORT_DIR/daemon.json.before-nvidia-$(date +%Y%m%d-%H%M%S)"
REPORT="$REPORT_DIR/nvidia-docker-setup-$(date +%Y-%m-%d-%H%M%S).log"

mkdir -p "$REPORT_DIR"
exec > >(tee -a "$REPORT") 2>&1

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed." >&2
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "Docker API is unavailable. Run this script from a shell with docker-group access, or prefix it with: sg docker -c 'bash scripts/setup-nvidia-docker.sh'" >&2
  exit 1
fi

mapfile -t RUNNING_BEFORE < <(docker ps --format '{{.Names}}')

echo "Containers running before restart: ${#RUNNING_BEFORE[@]}"
if (( ${#RUNNING_BEFORE[@]} > 0 )); then
  printf '  %s\n' "${RUNNING_BEFORE[@]}"
fi

if [[ -f "$DAEMON_CONFIG" ]]; then
  sudo cp --preserve=mode,ownership,timestamps "$DAEMON_CONFIG" "$BACKUP_CONFIG"
  echo "Docker daemon config backed up to: $BACKUP_CONFIG"
fi

sudo apt-get update
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo python3 - <<'PY'
import json
import pathlib

path = pathlib.Path("/etc/docker/daemon.json")
config = json.loads(path.read_text())
assert "nvidia" in config.get("runtimes", {}), config
print("daemon.json contains the nvidia runtime")
PY
sudo systemctl restart docker

for _ in {1..30}; do
  if docker info >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if ! docker info >/dev/null 2>&1; then
  echo "Docker did not become available after restart." >&2
  exit 1
fi

echo "Docker runtimes after configuration:"
docker info --format '{{range $name, $runtime := .Runtimes}}{{$name}} {{end}}
'

restore_failures=0
for container in "${RUNNING_BEFORE[@]}"; do
  if [[ "$(docker inspect --format '{{.State.Running}}' "$container" 2>/dev/null || true)" != "true" ]]; then
    echo "Restarting previously running container: $container"
    if ! docker start "$container" >/dev/null; then
      echo "Failed to restore container: $container" >&2
      ((restore_failures += 1))
    fi
  fi
done

echo "Container states after recovery:"
docker ps --format 'table {{.Names}}\t{{.Status}}'

echo "NVIDIA Container Toolkit version:"
nvidia-ctk --version
echo "Setup report: $REPORT"

if (( restore_failures > 0 )); then
  echo "${restore_failures} container(s) failed to restore." >&2
  exit 1
fi
